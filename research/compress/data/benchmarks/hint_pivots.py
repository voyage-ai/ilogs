"""Count reached first-miss forks on the existing gated traces. No model run."""

from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data/benchmarks"))
from selector_replay import prefix_len


def count(name):
    path = Path("/data20/chandan.singh/runs/selector") / f"{name}_log_2675077_0.npz"
    with np.load(path) as z:
        chain = z["full"]
        depth = chain.shape[-1]
        truth = z["truth"][..., :depth]
        cap = np.where(z["ok"], np.minimum(depth - z["mkl"], z["lim"]), 0)
        chosen = prefix_len(chain, truth, cap)
        # A disagreement eligible for rank two must have a valid alternate token.
        # Exclude a missing/padded main proposal as well as marker/tail limits.
        other = np.where(z["usec"][..., None], z["gfull"], z["ctk"])
        alt = prefix_len(other, truth, cap)
        column = np.minimum(chosen, depth - 1)[..., None]
        a = np.take_along_axis(chain, column, -1)[..., 0]
        b = np.take_along_axis(other, column, -1)[..., 0]
        budget = np.minimum(cap, np.maximum(z["d"] - z["mkl"], 0))
        taken_miss = (
            (chosen < budget) & (a != b) & (a >= 0) & (b >= 0) & (a != int(z["start"])) & (b != int(z["start"]))
        )
        # Require the alternate chain to share the actual prefix through the
        # pivot. suffix excludes the corrected pivot itself.
        second_wins = taken_miss & (alt > chosen)
        suffix = alt - chosen - 1
        paid_suffix = np.minimum(alt, budget) - chosen - 1
        return dict(
            dataset=name,
            live=int(z["ok"].sum()),
            reached_distinct=int(taken_miss.sum()),
            pivot_correct=int(second_wins.sum()),
            suffix_at_least={k: int((second_wins & (suffix >= k)).sum()) for k in (1, 2, 3, 4)},
            suffix_with_existing_rows={k: int((second_wins & (paid_suffix >= k)).sum()) for k in (1, 2, 3, 4)},
        )


if __name__ == "__main__":
    for name in ("rate_pairlogs", "rate_enwik8"):
        r = count(name)
        path = ROOT / "data/benchmarks/results/selector_hints" / f"pivot_{name}.json"
        path.write_text(json.dumps(r, indent=2) + "\n")
        print(json.dumps(r))
