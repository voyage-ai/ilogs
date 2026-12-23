"""Score the frozen picks (results/final_pick.json "frozen") on the TEST half, once (user decision 2026-12-22: the rule is
written down before test_unseen is scored; a second scoring is reported as such).

Per method and category: AUC on the test half (all rows) and on the test half's rows from unseen datasets (no training
split in v3: the main result), from the saved eval-row scores of the picked candidate. Means over categories (categories
whose part has both classes).

  SC_V3=1 python -m sc.final_score [--again "reason"]   -> results/final_score.json
  python -m sc.run_round v4 sc.final_score              -> results/final_score_v4.json (final_pick_v4.json "frozen"; v3's masks)
  python -m sc.run_round v3 sc.final_score --corrected  -> results/final_score_corrected.json: only the methods in
      final_pick.json "corrected" (picks changed by the averaging fix in sc.final_pick). final_score.json is not modified;
      for these methods this is a second scoring of the test half.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sc.augx import CATS, dev_mask, load
from sc.categories import V4
from sc.final_pick import eval_scores
from sc.seen import auc
from sc.sources import license_family

ROOT = Path(__file__).resolve().parents[1]
CORR = "--corrected" in sys.argv
assert not (V4 and CORR)
PICKF = ROOT / "results" / ("final_pick_v4.json" if V4 else "final_pick.json")
OUTF = ROOT / "results" / ("final_score_v4.json" if V4 else "final_score_corrected.json" if CORR else "final_score.json")


def main(again=None):
    if OUTF.exists() and not again:
        sys.exit(f"{OUTF} exists: the test half was already scored; pass --again \"reason\" to rescore")
    fr = json.loads(PICKF.read_text())["corrected" if CORR else "frozen"]
    out = {"frozen": fr, "per_method": {}, "rescored": [] if not OUTF.exists() else json.loads(OUTF.read_text()).get("rescored", []) + [again]}
    M = {}
    for c in CATS:
        fit, cal, ev = load(c, 64)
        fams = {license_family(x) for x in pd.concat([fit, cal]).source.unique()}
        un = ~ev.source.map(license_family).isin(fams).values
        t = ~dev_mask(ev)
        M[c] = (ev.label.values, {"test": t, "test_unseen": t & un})
    if V4 or CORR:  # same test rows as the first v3 scoring
        v3 = json.loads((ROOT / "results" / "final_score.json").read_text())["per_method"]["tfidf"]["per_cat"]
        for c in CATS:
            y, mk = M[c]
            assert int(y[mk["test_unseen"]].sum()) == v3[c]["n_test_unseen_pos"], c
    for m, picks in fr["picks"].items():
        per = {}
        for c in CATS:
            y, mk = M[c]
            s = eval_scores(m, picks[c], c)
            per[c] = {"pick": picks[c], **{p: auc(y[k], s[k]) for p, k in mk.items()},
                      "n_test_unseen_pos": int(y[mk["test_unseen"]].sum())}
        mean = {p: float(np.mean([per[c][p] for c in CATS if per[c][p] is not None])) for p in ("test", "test_unseen")}
        out["per_method"][m] = {**mean, "per_cat": per}
        print(f"{m:18s} test {100 * mean['test']:.1f}  test_unseen {100 * mean['test_unseen']:.1f}  | "
              + " ".join(f"{c[:6]} {100 * per[c]['test_unseen']:.1f}" if per[c]['test_unseen'] is not None else f"{c[:6]} -" for c in CATS), flush=True)
    OUTF.with_suffix(".tmp").write_text(json.dumps(out, indent=1))
    os.replace(OUTF.with_suffix(".tmp"), OUTF)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[a.index("--again") + 1] if "--again" in a else None)
