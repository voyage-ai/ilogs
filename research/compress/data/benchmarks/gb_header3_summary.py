"""Round-3 score summary: per set, each variant's change against REF (default "lnum") in ratio, residual tokens, events,
model bits, simulated steps, and the side blob as % of the archive. Reads results/gb_header3/score.jsonl (last row per
set/variant), writes results/gb_header3/summary.json.  Run: .venv/bin/python data/benchmarks/gb_header3_summary.py [REF]
"""
import json, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2] / "data/benchmarks/results/gb_header3"
ref = sys.argv[1] if len(sys.argv) > 1 else "lnum"
rows = {}
for l in open(R / "score.jsonl"):
    r = json.loads(l); rows[(r["set"], r["variant"])] = r
out = []
pc = lambda a, b: round(100 * (a / b - 1), 2)  # noqa: E731
print(f"{'set':15s} {'variant':16s} {'ratio':>7s} {'ratio%':>7s} {'res%':>7s} {'ev%':>7s} {'bits%':>7s} {'steps%':>7s} {'side%':>6s} {'zip_s':>6s} rt")
for (s, v), r in sorted(rows.items()):
    b = rows.get((s, ref))
    if not b:
        continue
    o = dict(set=s, variant=v, ratio=round(r["ratio"], 4), ratio_pct=pc(r["ratio"], b["ratio"]), residual_pct=pc(r["residual"], b["residual"]),
             events_pct=pc(r["events"], b["events"]), bits_pct=pc(r["res_bits"], b["res_bits"]), steps_pct=pc(r["sim_steps"], b["sim_steps"]),
             side_pct_of_archive=round(100 * r["side_bytes"] / r["arch_bytes"], 2), zip_s=r["zip_s"], fields_s=r["fields_s"],
             roundtrip=r["roundtrip"], job=r["job"])
    out.append(o)
    print(f"{s:15s} {v:16s} {o['ratio']:7.3f} {o['ratio_pct']:+7.2f} {o['residual_pct']:+7.2f} {o['events_pct']:+7.2f} {o['bits_pct']:+7.2f} "
          f"{o['steps_pct']:+7.2f} {o['side_pct_of_archive']:6.2f} {o['zip_s']:6.1f} {o['roundtrip']}")
json.dump(out, open(R / "summary.json", "w"), indent=1)
