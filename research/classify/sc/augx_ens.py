"""Choose an equal-weight average of saved Aug-Linear member dictionaries (sc.augx_fit --save-dict) on the DEV half of the
eval sets (sc.augx.dev_mask; mean over categories of AUC) and report it on the TEST half. Members must share their
n-gram keys (same vocabulary) so the average is one dictionary lookup (one value column per distinct normalization).
Usage: python -m sc.augx_ens member1 member2 ... [--max 4]   (member = <variant>@<tag> under augx_dicts)
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from sc.augx import CATS, dev_mask, load
from sc.augx_fit import DICTS

from sc.augx import SUF
OUT = Path(__file__).resolve().parents[1] / "results" / ("safety_augx_ens" + SUF)


def main(members, kmax, name="best"):
    """Pick on dev AUC over all rows + dev AUC on unseen-dataset rows (datasets with no training split), so a member that
    only helps on the training datasets' own test splits does not win; report test (all rows and unseen rows)."""
    from sc.sources import license_family
    S, Y, M = {}, {}, {}
    for c in CATS:
        fit, _, ev = load(c, 64)
        fams = {license_family(x) for x in fit.source.unique()}
        unseen = ~ev.source.map(license_family).isin(fams).values
        d = dev_mask(ev)
        Y[c] = ev.label.values
        M[c] = {"dev": d, "test": ~d, "dev_unseen": d & unseen, "test_unseen": ~d & unseen}
        S[c] = {m: np.load(DICTS / m / f"{c}.npz", allow_pickle=True)["eval_scores"] for m in members}
    PARTS = ("dev", "dev_unseen", "test", "test_unseen")

    def score(combo, part):
        au = {}
        for c in CATS:
            k = M[c][part]
            if len(set(Y[c][k])) == 2:
                au[c] = float(roc_auc_score(Y[c][k], (sum(S[c][m] for m in combo) / len(combo))[k]))
        return float(np.mean(list(au.values()))), au
    parts = lambda combo: {p: score(combo, p)[0] for p in PARTS}
    base = {}
    for b in ("tfidf", "fasttext", "luxical-two", "teacher-0.6b"):  # baselines on the same parts
        f = [Path("/data20/chandan.singh/cache/sc/base_scores" + SUF) / b / f"{c}.npy" for c in CATS]
        if all(x.exists() for x in f):
            for c, x in zip(CATS, f):
                S[c][b] = np.load(x)
            base[b] = parts((b,))
            print(f"[baseline] {b:14s} " + "  ".join(f"{p} {100 * v:.1f}" for p, v in base[b].items()))
    singles = {m: parts((m,)) for m in members}
    rows = []
    for k in range(1, kmax + 1):
        for combo in itertools.combinations(members, k):
            p = parts(combo) if k > 1 else singles[combo[0]]
            rows.append((p["dev"] + p["dev_unseen"], combo, p))
    rows.sort(key=lambda r: -r[0])
    for _, combo, p in rows[:10]:
        print("  ".join(f"{q} {100 * v:.1f}" for q, v in p.items()) + "  " + " + ".join(combo))
    _, best, p = rows[0]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps({
        "members": list(best), "rule": "dev AUC + dev unseen AUC", **{f"{q}_auroc": v for q, v in p.items()},
        "test_auroc_per_cat": score(best, "test")[1], "candidates": members, "baselines": base, "singles": singles,
        "top": [{"members": list(c), **q} for _, c, q in rows[:10]]}, indent=1))
    print("picked on dev:", " + ".join(best), "-> " + "  ".join(f"{q} {100 * v:.1f}" for q, v in p.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("members", nargs="+")
    ap.add_argument("--max", type=int, default=4)
    ap.add_argument("--name", default="best", help="output file results/safety_augx_ens/<name>.json")
    a = ap.parse_args()
    main(a.members, a.max, a.name)
