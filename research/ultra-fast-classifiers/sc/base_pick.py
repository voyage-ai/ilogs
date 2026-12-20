"""Baselines with the targeted synthetic pairs (sc.train --syn k): pick k in {0, 1, 5, 20} per method by the rule used for
ilogs-classifier (mean dev AUC + mean dev AUC on unseen-dataset rows; sc.augx_ens), and report dev / test AUC.

Reads cache/sc/base_scores{SUF}/<method>[-syn<k>]/<cat>.npy (pii has no synthetic pairs, so its -syn<k> score is the plain
method's). Writes results/safety{SUF}_base_pick.json. Usage: SC_V3=1 python -m sc.base_pick
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from sc.augx import CATS, SUF, dev_mask, load
from sc.sources import license_family

BASE = Path("/data20/chandan.singh/cache/sc/base_scores" + SUF)
OUT = Path(__file__).resolve().parents[1] / "results" / f"safety{SUF}_base_pick.json"
PARTS = ("dev", "dev_unseen", "test", "test_unseen")


def masks(cat):
    fit, _, ev = load(cat, 64)
    fams = {license_family(s) for s in fit.source.unique()}
    unseen = ~ev.source.map(license_family).isin(fams).values
    d = dev_mask(ev)
    return ev.label.values, {"dev": d, "dev_unseen": d & unseen, "test": ~d, "test_unseen": ~d & unseen}


def score(name, cat, y, M):
    f = BASE / name / f"{cat}.npy"
    if not f.exists() and "-syn" in name:
        f = BASE / name.split("-syn")[0] / f"{cat}.npy"
    s = np.load(f)
    return {p: (float(roc_auc_score(y[m], s[m])) if len(set(y[m])) == 2 else None) for p, m in M.items()}


def main():
    MK = {c: masks(c) for c in CATS}
    out = {}
    for method in ("tfidf", "fasttext", "luxical-two", "teacher-0.6b", "teacher-4b"):
        cands = {}
        for k in ((0, 1, 5, 20) if not method.startswith("teacher") else (0,)):
            name = method if k == 0 else f"{method}-syn{k}"
            try:
                per = {c: score(name, c, *MK[c]) for c in CATS}
            except FileNotFoundError:
                continue
            mean = {p: float(np.mean([per[c][p] for c in CATS if per[c][p] is not None])) for p in PARTS}
            cands[k] = {"name": name, **mean, "test_per_cat": {c: per[c]["test"] for c in CATS}, "per_cat": per}
        if not cands:  # e.g. no 4B teacher in this round
            continue
        k = max(cands, key=lambda k: cands[k]["dev"] + cands[k]["dev_unseen"])
        out[method] = {"picked_repeats": k, **{q: v for q, v in cands[k].items() if q != "per_cat"},
                       "candidates": {str(j): {p: v[p] for p in PARTS} for j, v in cands.items()},
                       "per_cat_all": {str(j): v["per_cat"] for j, v in cands.items()}}
        print(f"{method:14s} k={k:2d}  " + "  ".join(f"{p} {100 * cands[k][p]:.1f}" for p in PARTS), flush=True)
    OUT.write_text(json.dumps(out, indent=1))


def combine(rounds=("v2", "v3")):
    """Per category, the option (data round, repeats) with the best dev AUC + dev unseen AUC, as sc.pick_per_cat does for
    ilogs-classifier. Reads results/safety_<round>_base_pick.json; writes results/safety_final_base_pick.json."""
    R = {r: json.loads((OUT.parent / f"safety_{r}_base_pick.json").read_text()) for r in rounds}
    out = {}
    for method in R[rounds[0]]:
        opts = {(r, k): R[r][method]["per_cat_all"][k] for r in rounds if method in R[r] for k in R[r][method]["per_cat_all"]}
        cats = list(next(iter(opts.values())))
        ch = {c: max(opts, key=lambda o: opts[o][c]["dev"] + (opts[o][c]["dev_unseen"] or 0)) for c in cats}
        per = {c: opts[ch[c]][c] for c in cats}
        mean = {p: float(np.mean([per[c][p] for c in cats if per[c][p] is not None])) for p in PARTS}
        out[method] = {"choice": {c: f"{r}:syn{k}" for c, (r, k) in ch.items()}, "per_cat": per, **mean}
        print(f"{method:14s} " + "  ".join(f"{p} {100 * mean[p]:.1f}" for p in PARTS), flush=True)
    (OUT.parent / "safety_final_base_pick.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    import sys
    combine() if sys.argv[1:] == ["--combine"] else main()
