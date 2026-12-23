"""v3 vs v4 (added training data) on identical seen rows: AUC on the dev half of the eval rows whose dataset is in the v3
training data (pii: the v3 calibration rows). Each method: the same recipe in both rounds (the v4 pick), and each round's
own pick. Reads no test-half and no unseen-dataset row.  Needs results/final_pick.json and results/final_pick_v4.json.
  python -m sc.compare_rounds -> results/compare_v3_v4.json
"""
import json
import os
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / "results"


def main():
    a, b = (json.loads((R / f).read_text()) for f in ("final_pick.json", "final_pick_v4.json"))
    out = {}
    for m in b["shared"]:
        rec = b["shared"][m]["recipe"]
        ch3, ch4 = a["frozen"]["picks"][m], b["shared"][m]["choice"]
        ch3 = ch3 if isinstance(ch3, dict) else {c: ch3 for c in ch4}
        new = lambda c, k: b["pii_auc_on_v3_cal_rows"][m][k] if c == "pii" else b["selection_scores"][m][c][k]
        old = lambda c, k: a["selection_scores"][m][c][k]
        rows = {c: {"v3_pick": old(c, ch3[c]), "v3_same_recipe": old(c, k), "v4": new(c, k)} for c, k in ch4.items()}
        rows["mean"] = {k: float(np.mean([r[k] for r in rows.values()])) for k in ("v3_pick", "v3_same_recipe", "v4")}
        out[m] = {"recipe_v4": rec, "per_category": rows}
        print(m, rec.split("@")[0])
        for c, r in rows.items():
            print(f"   {c:20s} v3 pick {100*r['v3_pick']:.2f}  v3 same recipe {100*r['v3_same_recipe']:.2f}  v4 {100*r['v4']:.2f}  change {100*(r['v4']-r['v3_same_recipe']):+.2f}")
    p = R / "compare_v3_v4.json"
    p.with_suffix(".tmp").write_text(json.dumps(out, indent=1))
    os.replace(p.with_suffix(".tmp"), p)


if __name__ == "__main__":
    main()
