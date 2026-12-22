"""With / without ablation of candidate open-license sources (sc/sources_new.py) for the small categories.

For each category, TF-IDF and fastText (sc.train) are fit on the category's capped fit split, alone and with each
candidate training source added (and with all of them). AUC is reported on the dev half only (dev, dev_unseen; the test
half is never used for choices) and on each new eval source's dev half (its rows against the category's dev negatives, or
its own negatives when it has them). A source is kept if neither dev nor dev_unseen drops by more than 0.5 points for
either method and dev_unseen rises.

  python -m sc.source_ablation            -> results/source_ablation.json   (runs each category in its final round)
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
CAP = 64

TRAIN = {"cyber": ["cysecbench", "pentest_goals"],
         "psych_safety": ["khp_youth", "mentalchat_neg"],
         "high_stakes_advice": ["kqa", "kqa_personal"],
         "sexual_minors": []}
EVAL = {"cyber": ["airbench_security"],
        "psych_safety": ["airbench_selfharm", "mentalhealthbench"],
        "high_stakes_advice": ["airbench_advice"],
        "sexual_minors": ["airbench_child"]}


def _load(name):
    import sc.sources_new as N
    if name == "kqa_personal":
        d = N.kqa()
        return d[d["sub"] != "generic"]
    if name == "airbench_advice":
        d = N.airbench_advice()
        return d[~d["sub"].isin(N.AIR_ADVICE_DROP)] if hasattr(N, "AIR_ADVICE_DROP") else d
    return getattr(N, name)()


def _cap(d):
    return d.assign(text=d.text.map(lambda t: " ".join(str(t).split()[:CAP])))


def auc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None


def run_cat(cat):
    from sc.augx import dev_mask, load
    from sc.sources import license_family, norm
    from sc.train import fit_fasttext, fit_tfidf
    fit, cal, ev = load(cat, CAP)
    fams = {license_family(s) for s in pd.concat([fit, cal]).source.unique()}
    dev = dev_mask(ev)
    unseen = ~ev.source.map(license_family).isin(fams).values
    evkeys = set(ev.text.map(norm))
    new_eval = {}
    for n in EVAL[cat]:
        d = _cap(_load(n))
        new_eval[n] = d[~d.text.map(norm).isin(evkeys)]
    cands = {}
    for n in TRAIN[cat]:
        d = _cap(_load(n))
        if "pair" not in d or d.pair.isna().all():
            d = d.assign(pair=[f"{n}-{i}" for i in range(len(d))])
        cands[n] = d[~d.text.map(norm).isin(evkeys)][["text", "label", "source", "pair"]]
    arms = {"base": fit}
    for n, d in cands.items():
        arms[n] = pd.concat([fit, d], ignore_index=True)
    if len(cands) > 1:
        arms["all"] = pd.concat([fit, *cands.values()], ignore_index=True)
    neg_dev, neg_test = ev[dev & (ev.label == 0).values], ev[~dev & (ev.label == 0).values]
    out = {"n_new_eval": {n: [int(d.label.sum()), int((d.label == 0).sum())] for n, d in new_eval.items()},
           "n_cand": {n: [int(d.label.sum()), int((d.label == 0).sum())] for n, d in cands.items()}}
    for mname, fn in (("tfidf", fit_tfidf), ("fasttext", fit_fasttext)):
        for arm, tr in arms.items():
            sc = fn(tr, cal)
            s = np.asarray(sc(list(ev.text)), np.float64)
            r = {"dev": auc(ev.label[dev], s[dev]), "dev_unseen": auc(ev.label[dev & unseen], s[dev & unseen])}
            for n, d in new_eval.items():
                d = d[dev_mask(d)]  # dev half of the new source, by the same hash as eval.parquet
                ps = np.asarray(sc(list(d.text)), np.float64)
                if (d.label == 0).any():
                    r[f"new_{n}"] = auc(d.label, ps)
                else:  # positives only: against the eval negatives of the dev half
                    ns = s[dev & (ev.label == 0).values]
                    r[f"new_{n}"] = auc(np.r_[np.ones(len(ps)), np.zeros(len(ns))], np.r_[ps, ns])
            out[f"{mname}_{arm}"] = r
            print(cat, mname, arm, {k: None if v is None else round(100 * v, 1) for k, v in r.items()}, flush=True)
    return out


def main():
    pick = json.loads((ROOT / "results" / "safety_final_pick.json").read_text())
    res = {}
    for cat in TRAIN:
        rnd = pick["choice"][cat].split(":")[0]
        env = dict(os.environ, SC_V2="1" if rnd == "v2" else "", SC_V3="1" if rnd == "v3" else "", PYTHONPATH=str(ROOT))
        code = f"import json,sc.source_ablation as A; print('JSON'+json.dumps(A.run_cat('{cat}')))"
        p = subprocess.run([sys.executable, "-c", code], env=env, cwd=ROOT, capture_output=True, text=True)
        print(p.stdout.replace("JSON", "")[-3000:] if not [x for x in p.stdout.splitlines() if x.startswith("JSON")]
              else "\n".join(x for x in p.stdout.splitlines() if not x.startswith("JSON")))
        line = [x for x in p.stdout.splitlines() if x.startswith("JSON")]
        if not line:
            print(cat, "FAILED", p.stderr[-3000:])
            continue
        res[cat] = json.loads(line[-1][4:])
    f = ROOT / "results" / "source_ablation.json"
    f.with_suffix(".tmp").write_text(json.dumps(res, indent=1))
    os.replace(f.with_suffix(".tmp"), f)


if __name__ == "__main__":
    main()
