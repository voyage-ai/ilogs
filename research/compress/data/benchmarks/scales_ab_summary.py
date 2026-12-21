"""Summary of the v19 channel-scale A/B (gb_archive_bench rows in results/v15_gb/bench.jsonl; arms [none] and [sc-keep],
the scales kept whatever the tuner's estimate: ILOGS_GAINS_DROP_PCT=1000) and the reproducibility job ([sc-a], [sc-b],
[sc-det], [sc-det2]).
Per set: ratio with the scales header, ratio of the body alone (archive minus the scales blob), the body's change against
[none], the tuner's held-out estimate, zip / unzip s, round trip, epi3 / qkr32, and the ratio at 1 GB projected as
1e9 / (1e9 / ratio_none * (1 + body change) + scales header) (body change and header held fixed; flagged as a projection).
Run: .venv/bin/python data/benchmarks/scales_ab_summary.py JOB [JOB ...] [--det JOB] -> results/subset_tune/v19_ab.json"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
args = sys.argv[1:]
det = args[args.index("--det") + 1] if "--det" in args else None
jobs = [a for a in args if a != "--det" and a != det]
rows = [json.loads(line) for line in open(ROOT / "data/benchmarks/results/v15_gb/bench.jsonl") if line.strip()]
tag = lambda r: r["arm"].rsplit("[", 1)[-1].rstrip("]") if "[" in r["arm"] else r["arm"]  # noqa: E731
out = {"jobs": jobs, "sets": {}, "det": None}
print("| set | MB | ratio none | ratio sc (incl. hdr) | body change % | held-out est % | hdr KB | zip s none / sc | unzip s none / sc | round trip | epi3/qkr32 | ratio @1GB proj (change) |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for s in dict.fromkeys(r["set"] for r in rows if r.get("job") in jobs):
    a = {tag(r): r for r in rows if r.get("job") in jobs and r["set"] == s}
    if "none" not in a or "sc-keep" not in a:
        continue
    n, c = a["none"], a["sc-keep"]
    sb = c["stats"].get("scales_bytes") or 0
    body = c["out_bytes"] - sb - (1 if sb < 128 else 2 if sb < 16384 else 3)
    bch = 100 * (body - n["out_bytes"]) / n["out_bytes"]
    on = 1e9 / n["ratio"]
    r1 = 1e9 / (on * (1 + bch / 100) + sb)
    fl = c.get("scale_flags") or {}
    d = dict(mb=round(n["bytes"] / 2**20, 1), ratio_none=n["ratio"], ratio_sc=c["ratio"], ratio_sc_body=n["bytes"] / body, body_change_pct=bch,
             heldout_est_pct=(c.get("gains_info") or {}).get("heldout_gain_pct"), scales_bytes=sb, zip_s=(n["zip_s"], c["zip_s"]),
             unzip_s=(n["unzip_s"], c["unzip_s"]), tune_s=c["stats"].get("gains_s"), roundtrip=(n["roundtrip"], c["roundtrip"]), flags=fl,
             ratio_1gb_none=n["ratio"], ratio_1gb_sc=r1)
    out["sets"][s] = d
    print(f"| {s} | {d['mb']} | {n['ratio']:.3f} | {c['ratio']:.3f} | {bch:+.2f} | {d['heldout_est_pct']:+.2f} | {sb / 1000:.0f} | "
          f"{n['zip_s']:.0f} / {c['zip_s']:.0f} | {n['unzip_s']:.1f} / {c['unzip_s']:.1f} | {n['roundtrip'] and c['roundtrip']} | "
          f"{fl.get('epi3')}/{fl.get('qkr32')} of {fl.get('layers')} | {r1:.3f} ({100 * (r1 / n['ratio'] - 1):+.2f}%) |")
if det:
    d = [dict(tag=tag(r), sha=r["sha"], ratio=r["ratio"], zip_s=r["zip_s"], tune_s=r["stats"].get("gains_s"), roundtrip=r["roundtrip"])
         for r in rows if r.get("job") == det]
    out["det"] = d
    print("\nreproducibility (job %s): " % det + "; ".join(f"{x['tag']} sha {x['sha']} tune {x['tune_s']:.0f}s zip {x['zip_s']:.0f}s rt {x['roundtrip']}" for x in d))
(ROOT / "data/benchmarks/results/subset_tune/v19_ab.json").write_text(json.dumps(out, indent=1))
