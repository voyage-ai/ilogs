"""Per-category choice between whole ilogs-classifier picks trained on different data rounds (each category is its own
classifier): for each category keep the pick with the higher dev AUC + dev AUC on unseen-dataset rows (dev only when a
category has no unseen rows on dev), by the rule of sc.augx_ens; the test half is never used to choose.

Each pick is scored with its own data round's masks (unseen = eval datasets with no training split in that round).
Usage: python -m sc.pick_per_cat v2:v2_syn2 v3:v3_final   (round:name of results/safety_augx_ens_<round>/<name>.json)
Writes results/safety_final_pick.json.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARTS = ("dev", "dev_unseen", "test", "test_unseen")

CHILD = """
import json, sys
import numpy as np
from sklearn.metrics import roc_auc_score
from sc.augx import CATS, dev_mask, load
from sc.augx_fit import DICTS
from sc.sources import license_family
members = json.loads(sys.argv[1])
out = {}
for c in CATS:
    fit, _, ev = load(c, 64)
    fams = {license_family(x) for x in fit.source.unique()}
    un = ~ev.source.map(license_family).isin(fams).values
    d = dev_mask(ev); y = ev.label.values
    s = sum(np.load(DICTS / m / f"{c}.npz", allow_pickle=True)["eval_scores"] for m in members) / len(members)
    M = {"dev": d, "dev_unseen": d & un, "test": ~d, "test_unseen": ~d & un}
    out[c] = {p: (float(roc_auc_score(y[m], s[m])) if len(set(y[m])) == 2 else None) for p, m in M.items()}
print(json.dumps(out))
"""


def per_cat(rnd, name):
    members = json.loads((ROOT / "results" / f"safety_augx_ens_{rnd}" / f"{name}.json").read_text())["members"]
    env = {**os.environ, "SC_V2": "1" if rnd == "v2" else "", "SC_V3": "1" if rnd == "v3" else "", "PYTHONPATH": str(ROOT)}
    r = subprocess.run([sys.executable, "-c", CHILD, json.dumps(members)], env=env, cwd=ROOT, capture_output=True, text=True, check=True)
    return members, json.loads(r.stdout.strip().splitlines()[-1])


def main(specs):
    picks = {s: per_cat(*s.split(":")) for s in specs}
    cats = list(next(iter(picks.values()))[1])
    choice, rows = {}, {}
    for c in cats:
        key = lambda s: picks[s][1][c]["dev"] + (picks[s][1][c]["dev_unseen"] or 0)
        choice[c] = max(picks, key=key)
        rows[c] = picks[choice[c]][1][c]
    mean = {p: sum(rows[c][p] for c in cats if rows[c][p] is not None) / sum(rows[c][p] is not None for c in cats) for p in PARTS}
    out = {"rule": "per category: max dev AUC + dev AUC on unseen-dataset rows", "choice": choice,
           "members": {c: picks[choice[c]][0] for c in cats}, "per_cat": rows, **{f"{p}_auroc": v for p, v in mean.items()},
           "picks": {s: {"members": m, "per_cat": pc} for s, (m, pc) in picks.items()}}
    (ROOT / "results" / "safety_final_pick.json").write_text(json.dumps(out, indent=1))
    for s in picks:
        pc = picks[s][1]
        print(s, "  ".join(f"{p} {100 * sum(pc[c][p] for c in cats if pc[c][p] is not None) / sum(pc[c][p] is not None for c in cats):.1f}" for p in PARTS))
    print("per-category choice:", choice)
    print("combined", "  ".join(f"{p} {100 * v:.1f}" for p, v in mean.items()))


if __name__ == "__main__":
    main(sys.argv[1:])
