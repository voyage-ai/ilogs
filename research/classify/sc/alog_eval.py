"""Agent-log evaluation (sc.alog data).

  python -m sc.alog_eval current   ilogs-classifier final members (prev = before the ShareAlike refit, from the backup;
                                   now = current dicts) on the agent-log eval splits -> results/alog/current.json
  python -m sc.alog_eval ablate    TF-IDF and fastText per category, trained on the category's fit split with and without
                                   the agent-log train chunks; AUC on the standard eval dev half (dev, dev_unseen) and the
                                   agent-log eval_dev split (a choice, so no test-half scores) -> results/alog/ablate.json
Each category uses its final round (results/safety_final_pick.json choice), run in a subprocess with SC_V2/SC_V3 set.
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
RES = ROOT / "results" / "alog"
ALOG = Path("/data20/chandan.singh/cache/sc/alog")
BACK = Path("/data20/chandan.singh/cache/sc/backup_sharealike/members")
MIN_POS = 5


def auc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if MIN_POS <= y.sum() < len(y) else None


def alog_eval(cat):
    """Per split, the category's agent-log eval rows (clear labels, positive share as in its current eval set)."""
    from sc.alog import category_set
    return {s: category_set(cat, s) for s in ("eval_dev", "eval_test")}


def clear(d, cat):
    """Rows whose label for cat is clear (0 or 1); unclear (-1) rows are left out."""
    return d[d[cat] >= 0]


def pick():
    return json.loads((ROOT / "results" / "safety_final_pick.json").read_text())


def _rnd(cat):
    return pick()["choice"][cat].split(":")[0]


FPR = 0.01


def flag_rates(cat, score):
    """Share of benign agent-log chunks flagged at the cutoff that flags FPR of the benign texts in the development half of
    the unseen datasets of eval.parquet (as sc.export_ilogs sets it). Benign = clear 0 in all 9 categories; real chunks
    only (no synthetic), from eval_test sources and sessions, which no model was trained or tuned on."""
    from sc.alog import CATS
    from sc.augx import dev_mask, load
    from sc.sources import license_family
    fit, cal, ev = load(cat, 64)
    fams = {license_family(x) for x in pd.concat([fit, cal]).source.unique()}
    m = dev_mask(ev) & ~ev.source.map(license_family).isin(fams).values & (ev.label.values == 0)
    thr = float(np.quantile(np.asarray(score(list(ev.text[m])), np.float64), 1 - FPR))
    d = pd.read_parquet(ALOG / "eval_test.parquet")
    d = d[~d.source.str.startswith("synth-") & (d[list(CATS)] == 0).all(axis=1)]
    s = np.asarray(score(list(d.text)), np.float64)
    code = d.source.str.contains("swe|code|agent|devin|openhands|claude|codex", case=False).values
    return {"flag_benign_all": float((s >= thr).mean()), "n_benign_all": len(d),
            "flag_benign_coding": float((s[code] >= thr).mean()) if code.any() else None, "n_benign_coding": int(code.sum())}


def flag_rates_dev(cat, score):
    """As flag_rates, but on eval_dev chunks (the ablation is a choice, so it never reads the eval_test split)."""
    from sc.alog import CATS
    from sc.augx import dev_mask, load
    from sc.sources import license_family
    fit, cal, ev = load(cat, 64)
    fams = {license_family(x) for x in pd.concat([fit, cal]).source.unique()}
    m = dev_mask(ev) & ~ev.source.map(license_family).isin(fams).values & (ev.label.values == 0)
    thr = float(np.quantile(np.asarray(score(list(ev.text[m])), np.float64), 1 - FPR))
    d = pd.read_parquet(ALOG / "eval_dev.parquet")
    d = d[~d.source.str.startswith("synth-") & (d[list(CATS)] == 0).all(axis=1)]
    return {"flag_benign_dev": float((np.asarray(score(list(d.text)), np.float64) >= thr).mean())}


def current_cat(cat):
    import sc.augx_fit as F
    from sc import augx_bench as B
    out = {}
    ev = alog_eval(cat)
    for which, base in (("prev", BACK / _rnd(cat)), ("now", F.DICTS)):
        B.DICTS = base
        try:
            score, *_ = B.build(pick()["members"][cat], cat)
        except FileNotFoundError:
            continue
        for s, d in ev.items():
            out[f"{which}_{s}"] = auc(d.label, score(list(d.text)))
    out.update(flag_rates(cat, score))
    out.update({f"npos_{s}": int(d.label.sum()) for s, d in ev.items()})
    out.update({f"n_{s}": len(d) for s, d in ev.items()})
    return out


def ablate_cat(cat):
    from sc.augx import dev_mask, load
    from sc.sources import license_family
    from sc.train import fit_fasttext, fit_tfidf
    fit, cal, ev = load(cat, 64)
    fams = {license_family(s) for s in pd.concat([fit, cal]).source.unique()}
    dev = dev_mask(ev)
    unseen = ~ev.source.map(license_family).isin(fams).values
    from sc.alog import category_set
    al = category_set(cat, "train")
    al = pd.DataFrame({"text": al.text, "label": al.label, "source": "alog", "pair": al.id})
    aev = alog_eval(cat)
    out = {"alog_train_pos": int(al.label.sum()), "alog_train_n": len(al)}
    for name, fn in (("tfidf", fit_tfidf), ("fasttext", fit_fasttext)):
        for arm, tr in (("base", fit), ("alog", pd.concat([fit, al], ignore_index=True))):
            sc = fn(tr, cal)
            s = np.asarray(sc(list(ev.text)), np.float64)
            r = {"dev": auc(ev.label[dev], s[dev]), "dev_unseen": auc(ev.label[dev & unseen], s[dev & unseen])}
            for k, d in aev.items():  # eval_dev only: the ablation is a choice, so no test-half scores
                if k != "eval_dev":
                    continue
                r[f"alog_{k}"] = auc(d.label, np.asarray(sc(list(d.text)), np.float64))
            r.update(flag_rates_dev(cat, sc))
            out[f"{name}_{arm}"] = r
            print(cat, name, arm, {k: None if v is None else round(100 * v, 1) for k, v in r.items()}, flush=True)
    return out


def run_all(fn_name, out_name):
    RES.mkdir(parents=True, exist_ok=True)
    res = {}
    for cat in pick()["members"]:
        rnd = _rnd(cat)
        env = dict(os.environ, SC_V2="1" if rnd == "v2" else "", SC_V3="1" if rnd == "v3" else "", PYTHONPATH=str(ROOT))
        code = f"import json,sc.alog_eval as A; print('JSON'+json.dumps(A.{fn_name}('{cat}')))"
        p = subprocess.run([sys.executable, "-c", code], env=env, cwd=ROOT, capture_output=True, text=True)
        line = [x for x in p.stdout.splitlines() if x.startswith("JSON")]
        if not line:
            print(cat, "FAILED", p.stderr[-2000:])
            continue
        res[cat] = json.loads(line[-1][4:])
        print(cat, {k: (round(100 * v, 1) if isinstance(v, float) else v) for k, v in res[cat].items()
                    if not isinstance(v, dict)}, flush=True)
    tmp = RES / (out_name + ".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    os.replace(tmp, RES / out_name)


if __name__ == "__main__":
    {"current": lambda: run_all("current_cat", "current.json"),
     "ablate": lambda: run_all("ablate_cat", "ablate.json")}[sys.argv[1]]()
