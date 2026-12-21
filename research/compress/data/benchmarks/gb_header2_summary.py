"""Summarize data/benchmarks/results/gb_header2/score.jsonl: per set and variant, the change against "base" of the same set
(latest line each) in ratio (side streams included), residual tokens, coded events, model bits, simulated steps, plus the side
bytes as a share of the archive and whether the round trip was exact. Writes results/gb_header2/summary.json.
Run: .venv/bin/python data/benchmarks/gb_header2_summary.py
"""
import json
from pathlib import Path

D = Path(__file__).resolve().parents[0] / "results/gb_header2"
rows = {}
for line in open(D / "score.jsonl"):
    r = json.loads(line)
    rows[(r["set"], r["variant"])] = r
out = []
for (s, v), r in sorted(rows.items()):
    b = rows.get((s, "base"))
    if b is None:
        continue
    pct = lambda k: round(100 * (r[k] - b[k]) / b[k], 2)
    out.append(dict(set=s, variant=v, ratio=round(r["ratio"], 4), ratio_pct=pct("ratio"), residual_pct=pct("residual"),
                    events_pct=pct("events"), bits_pct=pct("res_bits"), steps_pct=pct("sim_steps"),
                    side_pct_of_archive=round(100 * r["side_bytes"] / r["arch_bytes"], 2), zip_s=r["zip_s"], fields_s=r.get("fields_s"),
                    roundtrip=r.get("roundtrip"), job=r.get("job")))
json.dump(out, open(D / "summary.json", "w"), indent=1)
print(f"{'set':15s} {'variant':12s} {'ratio':>8s} {'d%':>6s} {'res%':>7s} {'ev%':>7s} {'bits%':>7s} {'steps%':>7s} {'side%':>6s} {'zip_s':>6s} rt")
for o in out:
    print(f"{o['set']:15s} {o['variant']:12s} {o['ratio']:8.3f} {o['ratio_pct']:6.2f} {o['residual_pct']:7.2f} {o['events_pct']:7.2f} {o['bits_pct']:7.2f} {o['steps_pct']:7.2f} {o['side_pct_of_archive']:6.2f} {o['zip_s']:6.1f} {o['roundtrip']}")
