"""Per-category member choice: each category is its own classifier, so pick its average of up to K members (one dictionary
lookup, at most 3 values per n-gram) by dev AUC + dev AUC on unseen-dataset rows, among one data round's candidates.
Same rule and candidates as sc.augx_ens, but chosen per category instead of one combination for all categories.

Usage: SC_V3=1 python -m sc.pick_combo_per_cat --name v3_combo member ...   (writes results/safety_augx_ens<SUF>/<name>.json)
"""
import argparse
import itertools
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from sc.augx import CATS, dev_mask, load
from sc.augx_ens import OUT
from sc.augx_fit import DICTS
from sc.sources import license_family

PARTS = ("dev", "dev_unseen", "test", "test_unseen")


def main(members, kmax, name):
    out = {"rule": "per category: max dev AUC + dev AUC on unseen-dataset rows over averages of up to "
                   f"{kmax} of {len(members)} candidates", "per_cat": {}, "members": {}}
    for c in CATS:
        fit, _, ev = load(c, 64)
        fams = {license_family(x) for x in fit.source.unique()}
        un = ~ev.source.map(license_family).isin(fams).values
        d, y = dev_mask(ev), ev.label.values
        M = {"dev": d, "dev_unseen": d & un, "test": ~d, "test_unseen": ~d & un}
        S = {m: np.load(DICTS / m / f"{c}.npz", allow_pickle=True)["eval_scores"] for m in members}
        two = {p: len(set(y[M[p]])) == 2 for p in PARTS}
        best = None
        for k in range(1, kmax + 1):
            for combo in itertools.combinations(members, k):
                s = sum(S[m] for m in combo) / k
                key = roc_auc_score(y[d], s[d]) + (roc_auc_score(y[M["dev_unseen"]], s[M["dev_unseen"]]) if two["dev_unseen"] else 0)
                if best is None or key > best[0]:
                    best = (key, combo, s)
        _, combo, s = best
        out["members"][c] = list(combo)
        out["per_cat"][c] = {p: (float(roc_auc_score(y[M[p]], s[M[p]])) if two[p] else None) for p in PARTS}
        print(c, "  ".join(f"{p} {100 * v:.1f}" for p, v in out["per_cat"][c].items() if v is not None), "|", " + ".join(combo), flush=True)
    for p in PARTS:
        v = [out["per_cat"][c][p] for c in CATS if out["per_cat"][c][p] is not None]
        out[f"{p}_auroc"] = float(np.mean(v))
    print("mean", "  ".join(f"{p} {100 * out[f'{p}_auroc']:.1f}" for p in PARTS), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(out, indent=1))


def combine(specs):
    """Per category, the round (v2 or v3) whose chosen average has the higher dev AUC + dev unseen AUC.
    specs: round:name of results/safety_augx_ens_<round>/<name>.json. Writes results/safety_final_pick.json."""
    root = OUT.parent
    P = {s: json.loads((root / f"safety_augx_ens_{s.split(':')[0]}" / f"{s.split(':')[1]}.json").read_text()) for s in specs}
    cats = list(next(iter(P.values()))["per_cat"])
    key = lambda s, c: P[s]["per_cat"][c]["dev"] + (P[s]["per_cat"][c]["dev_unseen"] or 0)
    choice = {c: max(P, key=lambda s: key(s, c)) for c in cats}
    per = {c: P[choice[c]]["per_cat"][c] for c in cats}
    out = {"rule": "per category: members and data round with the best dev AUC + dev AUC on unseen-dataset rows",
           "choice": choice, "members": {c: P[choice[c]]["members"][c] for c in cats}, "per_cat": per}
    for p in PARTS:
        v = [per[c][p] for c in cats if per[c][p] is not None]
        out[f"{p}_auroc"] = float(np.mean(v))
    (root / "safety_final_pick.json").write_text(json.dumps(out, indent=1))
    print({c: s.split(":")[0] for c, s in choice.items()})
    print("final", "  ".join(f"{p} {100 * out[f'{p}_auroc']:.1f}" for p in PARTS))


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "--combine":
        combine(sys.argv[2:])
        sys.exit()
    ap = argparse.ArgumentParser()
    ap.add_argument("members", nargs="+")
    ap.add_argument("--max", type=int, default=3)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    main(a.members, a.max, a.name)
