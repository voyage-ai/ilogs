"""Table of the held-out guard (Tuner.tune heldout_gain_pct, net_gain_pct) vs the real GB archive change (guard_lr.py JSONs)."""
import json
from pathlib import Path
D = Path(__file__).resolve().parent
print(f"{'set':15s} {'arm':22s} {'heldout%':>9s} {'net est%':>9s} {'real coded%':>11s} {'real total%':>11s} {'header B':>9s} {'tune s':>7s} {'guard s':>7s}  guard(-0.1) net-guard real")
for f in sorted(D.glob("heldout_*.json")):
    for r in json.load(open(f)):
        if r["arm"] == "nogains":
            print(f"{r['set']:15s} {'nogains':22s} ratio {r['ratio']:.3f}, {r['out_bytes']} B, zip {r['zip_s']:.0f}s, residual tokens {r['residual']}")
            continue
        i = r["info"]; h = i["heldout_gain_pct"]; n = r["net_est_pct"]
        dec = lambda v: "-" if v is None else ("keep" if v < -0.1 else "drop")  # noqa: E731
        print(f"{r['set']:15s} {r['arm']:22s} {h if h is not None else float('nan'):+9.3f} {n if n is not None else float('nan'):+9.3f} {r['real_coded_pct']:+11.3f} {r['real_total_pct']:+11.3f} "
              f"{r['header_bytes']:9d} {i['tune_seconds']:7.1f} {i['guard_seconds']:7.1f}  {dec(h):11s} {dec(n):9s} {'keep' if r['real_total_pct'] < 0 else 'drop'}")
