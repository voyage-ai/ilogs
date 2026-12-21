"""specx task 3: throughput model = acceptance (accept/<set>.json) x verify cost (verify_cost.json).

Cost: step_ms = a + b * tiles + c * rows, fitted on the measured r <= 8 points (one tile of <= 8 rows per slot, decode
attention path); a draft tree of more than 7 nodes needs a second tile, so a fixed-B config with B > 8 is charged
ceil(B / 8) tiles per slot (the qt = 16 path measured 28-45% above the linear fit at r = 16, 32: no cheaper). Adaptive
(tau) configs are charged one tile per slot plus their mean rows (Bmax 8: exact; Bmax 16: a lower bound, noted).
tok/s = slots x tokens per slot-step / step_ms, for slots = 776 (a 1 GB archive's steady state) and 463 (the held-out agent
64 MB bench: 463 segments). Speedup vs gpu_chain B4 (today's spec 3) of the same set and slot count.
Writes data/benchmarks/results/specx/throughput.json.
"""
import json, math, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "data/benchmarks/results/specx"


def fit():
    d = json.load(open(RES / "verify_cost.json"))
    R = [r for r in d["rows"] if r["r"] <= 8 and "step_ms" in r]
    A = np.array([[1, r["slots"], r["rows"]] for r in R], float)
    y = np.array([r["step_ms"] for r in R])
    c = np.linalg.lstsq(A, y, rcond=None)[0]
    return dict(a=float(c[0]), b=float(c[1]), c=float(c[2]), max_err_ms=float(np.abs(A @ c - y).max()), points=len(R))


def model(f, slots, rows_per_slot, tiles_per_slot=1.0):
    return f["a"] + f["b"] * slots * tiles_per_slot + f["c"] * slots * rows_per_slot


def main():
    f = fit()
    out = dict(doc=__doc__, fit=f, sets={})
    for p in sorted((RES / "accept").glob("*.json")):
        d = json.load(open(p))
        rows = d["rows"]
        base = rows.get("gpu_chain B4")
        if base is None:
            continue
        S = {}
        for slots in (776, 463):
            tb = None
            res = []
            for name, r in rows.items():
                T = r["tokens_per_slot_step"]
                if name.startswith("oracle"):
                    rw, tiles = r["Bmax"], math.ceil(r["Bmax"] / 8)
                elif r.get("tau", 0) > 0:  # adaptive: ragged rows (mean), one tile per slot
                    rw, tiles = r["rows_per_slot_step"], 1.0
                else:  # fixed shape: every slot runs Bmax rows, as today's spec D + 1
                    B = r.get("Bmax", r.get("B"))
                    rw, tiles = B, math.ceil(B / 8)
                ms = model(f, slots, rw, tiles)
                tps = slots * T / ms * 1000
                res.append(dict(config=name, tokens_per_slot_step=T, rows_per_slot=round(rw, 3), tiles_per_slot=tiles, step_ms=round(ms, 2),
                                tok_s=round(tps)))
                if name == "gpu_chain B4":
                    tb = tps
            for r in res:
                r["speedup"] = round(r["tok_s"] / tb, 3)
            res.sort(key=lambda r: -r["tok_s"])
            S[str(slots)] = res
        out["sets"][d["set"]] = S
    json.dump(out, open(RES / "throughput.json", "w"), indent=1)
    for n, S in out["sets"].items():
        print(n, "776 slots: top 8")
        for r in S["776"][:8]:
            print("  ", r)
        print("   base", [r for r in S["776"] if r["config"] == "gpu_chain B4"][0])


if __name__ == "__main__":
    main()
