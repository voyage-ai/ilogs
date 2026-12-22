"""Which new phishing sources help on datasets that are not in training? Leave-one-dataset-out over TRAINING datasets only (no unseen
test data is read): fit on the current sources (+ one candidate, or + all kept) minus a held-out dataset, score the held-out one.
Usage: python -m sc.phish_lodo [--procs 24]   -> results/phish_lodo.json
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

OUT = Path(__file__).resolve().parents[1] / "results" / "phish_lodo.json"
D = {}


def data():
    from sc import sources_phish as P
    from sc.sources import license_family
    tr = pd.read_parquet("/data20/chandan.singh/cache/sc/data_v2/phishing_scams/train.parquet")
    tr["ds"] = tr.source.map(license_family)
    new = pd.concat([f() for f in P.TRAIN])
    new["ds"] = new.source
    syn = pd.read_parquet("/data20/chandan.singh/cache/sc/hf_release/data/train.parquet")
    syn = syn[syn.category == "phishing_scams"][["text", "label"]].assign(source="synthetic", ds="synthetic", pair=None)
    new = pd.concat([new, syn])
    d = pd.concat([tr.assign(new=False), new.assign(new=True)], ignore_index=True)
    d["text"] = d.text.map(lambda t: " ".join(t.split()[:64]))
    return d.drop_duplicates("text").reset_index(drop=True)


def fit_score(job):
    model, add, held = job
    from sc.train import fit_fasttext, fit_tfidf
    d = D["d"]
    fit = d[(~d.new | d.ds.isin(add)) & (d.ds != held)]
    ev = d[d.ds == held]
    f = {"tfidf": fit_tfidf, "fasttext": fit_fasttext}[model]
    return model, "+".join(add), held, float(roc_auc_score(ev.label, f(fit, None)(ev.text)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--combos", action="store_true", help="only the combinations of the sources that helped both methods")
    a = ap.parse_args()
    D["d"] = d = data()
    g = d.groupby("ds").label.agg(["sum", "size"])
    held = [k for k, r in g.iterrows() if k != "synthetic" and r["sum"] >= 100 and r["size"] - r["sum"] >= 100]
    cand = sorted(d[d.new].ds.unique())
    sets = [()] + [(c,) for c in cand] + [tuple(cand)] + [tuple(x for x in cand if x != c) for c in cand]
    if a.combos:
        F = ("darkknight-phish", "davey-phish", "infosec4tc-phish", "job-scam")
        sets = [(), ("synthetic",), F, F + ("synthetic",), F + ("discord-scam", "persuasion4good"),
                F + ("discord-scam", "persuasion4good", "synthetic")]
    jobs = [(m, s, h) for m in ("tfidf", "fasttext") for s in sets for h in held]
    print(len(jobs), "fits; held out:", held, flush=True)
    with Pool(a.procs) as p:
        R = pd.DataFrame(p.imap_unordered(fit_score, jobs, chunksize=1), columns=["model", "add", "held", "auc"])
    T = R.pivot_table(index=["model", "add"], columns="held", values="auc") * 100
    out = {}
    for m in ("tfidf", "fasttext"):
        base = T.loc[(m, "")]
        print("==", m, "base", base.round(1).to_dict(), "mean %.1f" % base.mean())
        for s in sets[1:]:
            k = "+".join(s)
            keep = [h for h in held if h not in s] if len(s) == 1 else held
            diff = (T.loc[(m, k)] - base)[keep]
            name = k if len(s) == 1 or a.combos else "ALL" if len(s) == len(cand) else "ALL but " + next(c for c in cand if c not in s)
            out[f"{m}:{name}"] = dict(mean=round(diff.mean(), 2), per={h: round(v, 1) for h, v in diff.items()})
            print(f"{name:28} mean {diff.mean():+.2f}  ", {h: round(v, 1) for h, v in diff.items()}, flush=True)
    (OUT.with_name("phish_lodo_combos.json") if a.combos else OUT).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
