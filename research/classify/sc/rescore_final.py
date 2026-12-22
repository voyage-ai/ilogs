"""Rescore results/safety_final_pick.json for its fixed members after a refit (same members, data round and rule; new
eval scores from the refitted dictionaries). Used when the training data changed without changing the recipe, e.g. the
removal of the ShareAlike sources on 2026-12-22. The old file is kept as safety_final_pick_prev.json.

Usage: python -m sc.rescore_final [--note "..."]
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARTS = ("dev", "dev_unseen", "test", "test_unseen")
F = ROOT / "results" / "safety_final_pick.json"

CHILD = """
import json, sys
import numpy as np
from sklearn.metrics import roc_auc_score
from sc.augx import dev_mask, load
from sc.augx_fit import DICTS
from sc.sources import license_family
out = {}
for c, members in json.loads(sys.argv[1]).items():
    fit, _, ev = load(c, 64)
    fams = {license_family(x) for x in fit.source.unique()}
    un = ~ev.source.map(license_family).isin(fams).values
    d = dev_mask(ev); y = ev.label.values
    s = sum(np.load(DICTS / m / f"{c}.npz", allow_pickle=True)["eval_scores"] for m in members) / len(members)
    M = {"dev": d, "dev_unseen": d & un, "test": ~d, "test_unseen": ~d & un}
    out[c] = {p: (float(roc_auc_score(y[m], s[m])) if len(set(y[m])) == 2 else None) for p, m in M.items()}
print(json.dumps(out))
"""


def main(note):
    old = json.loads(F.read_text())
    rnd = {c: ch.split(":")[0] for c, ch in old["choice"].items()}
    rows = {}
    for r in sorted(set(rnd.values())):
        mem = {c: old["members"][c] for c in old["members"] if rnd[c] == r}
        env = {**os.environ, "SC_V2": "1" if r == "v2" else "", "SC_V3": "1" if r == "v3" else "", "PYTHONPATH": str(ROOT)}
        p = subprocess.run([sys.executable, "-c", CHILD, json.dumps(mem)], env=env, cwd=ROOT, capture_output=True, text=True, check=True)
        rows |= json.loads(p.stdout.strip().splitlines()[-1])
    cats = list(old["members"])
    rows = {c: rows[c] for c in cats}
    mean = {q: sum(rows[c][q] for c in cats if rows[c][q] is not None) / sum(rows[c][q] is not None for c in cats) for q in PARTS}
    new = {**old, "per_cat": rows, **{f"{q}_auroc": v for q, v in mean.items()}}
    if note:
        new["note"] = note
    tmp = F.with_suffix(".tmp")
    tmp.write_text(json.dumps(new, indent=1))
    prev = F.with_name("safety_final_pick_prev.json")
    prev.write_text(F.read_text())
    os.replace(tmp, F)
    for c in cats:
        print(f"{c:20s}", "  ".join(f"{q} {100 * (old['per_cat'][c][q] or 0):.2f}->{100 * (rows[c][q] or 0):.2f}" for q in PARTS))
    print("mean", "  ".join(f"{q} {100 * old[f'{q}_auroc']:.2f}->{100 * v:.2f}" for q, v in mean.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--note", default="")
    main(ap.parse_args().note)
