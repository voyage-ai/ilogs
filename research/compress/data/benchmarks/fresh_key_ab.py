"""ILOGS_FRESH_KEY A/B (job 2679231, slurm_scripts/il01_fresh_key_ab.sh): unzip seconds per arm and set from
data/benchmarks/results/v15_gb/bench.jsonl, archive shas, round trips, and the change in v19.9's 8K per-GB unzip estimate on the
Fig. 2a weighting (long_bench_table.gb_estimate / wmean): the 8K drain scaled by fk1 / fk0 drain on 64 MB, the steady part by
fk1 / fk0 GPU seconds per steady token on 256 MB gb_enwik9 (capture included in both arms, since the old key booked the per-chunk
syncs as capture), capture by the 64 MB capture ratio. Run: .venv/bin/python data/benchmarks/fresh_key_ab.py [JOB]"""
import json, statistics as stt, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import long_bench_table as T  # noqa: E402

JOB = sys.argv[1] if len(sys.argv) > 1 else "2679231"
R = [json.loads(l) for l in open(ROOT / "data/benchmarks/results/v15_gb/bench.jsonl")]
rows = [r for r in R if r.get("job") == JOB and r.get("sha")]
tag = lambda r: r["arm"].rsplit("[", 1)[1].rstrip("]")  # noqa: E731
m = lambda xs: stt.mean(xs) if xs else float("nan")  # noqa: E731
res = {}
print(f"{'set':14s} {'arm':6s} n  unzip_s  gpu_s   drain_s  steady_s cap_s  zip_s  sha              exact")
for s in dict.fromkeys(r["set"] for r in rows):
    for a in ("fkold", "fk0", "fk1"):
        g = [r for r in rows if r["set"] == s and tag(r) == a]
        if not g:
            continue
        u = [r["unzip_stats"] for r in g]
        d = dict(n=len(g), unzip_s=m([r["unzip_s"] for r in g]), gpu_s=m([x["unzip_gpu_s"] for x in u]), drain_s=m([x["drain_s"] for x in u]),
                 steady_s=m([x["steady_s"] for x in u]), capture_s=m([x["capture_s"] for x in u]), zip_s=m([r["zip_s"] for r in g]),
                 shas=sorted({r["sha"] for r in g}), exact=all(r["roundtrip"] for r in g),
                 sec_per_steady_tok=m([(x["unzip_gpu_s"] - x["drain_s"]) / x["steady_tokens"] for x in u if x.get("steady_tokens")]) if s == "gb_enwik9" else None)
        res[(s, a)] = d
        print(f"{s:14s} {a:6s} {d['n']}  {d['unzip_s']:7.2f}  {d['gpu_s']:6.2f}  {d['drain_s']:7.2f}  {d['steady_s']:7.2f}  {d['capture_s']:.2f}   {d['zip_s']:5.1f}  {','.join(d['shas'])} {d['exact']}")
    if (s, "fk0") in res and (s, "fk1") in res:
        b, f = res[(s, "fk0")], res[(s, "fk1")]
        print(f"{'':14s} fk1 vs fk0: unzip {100 * (f['unzip_s'] / b['unzip_s'] - 1):+.2f}%  drain {100 * (f['drain_s'] / b['drain_s'] - 1):+.2f}%  "
              f"same archive bytes: {b['shas'] == f['shas']}")

# v19.9 8K per-GB unzip on the Fig. 2a weighting, then with the fk1 / fk0 factors
ver, out = "ilogs-gpu-v19.9", {}
kst = None
if ("gb_enwik9", "fk0") in res and ("gb_enwik9", "fk1") in res:
    kst = res[("gb_enwik9", "fk1")]["sec_per_steady_tok"] / res[("gb_enwik9", "fk0")]["sec_per_steady_tok"]
for part in T.PARTS:
    a = next((r for r in reversed(R) if r["set"] == f"t1_{part}" and r.get("version") == ver and r.get("segment") == 8192
              and " [" not in r["arm"] and r["arm"].startswith(T._varm(ver))), None)
    rate = a and next((x for x in reversed(R) if x["set"] == f"rate_{part}" and x.get("version") == ver and x.get("segment") == 8192
                       and x["arm"] == a["arm"] and x["bytes"] < 8e7), None)
    r4 = rate and next((x for x in reversed(R) if x["set"] == f"rate_{part}" and x.get("version") == ver and x.get("segment") == 4096
                        and x["arm"] == rate["arm"] and T.gb_steady(x)), None)
    if not (a and rate and r4):
        print("no v19.9 8K rows for", part); continue
    syn = dict(r4, stats=rate["stats"], unzip_stats=dict(r4["unzip_stats"], drain_s=rate["unzip_stats"].get("drain_s") or rate["unzip_stats"]["unzip_gpu_s"]))
    z, u, p = T.gb_estimate(a, syn)
    b, f = res.get((f"rate_{part}", "fk0")), res.get((f"rate_{part}", "fk1"))
    kd, kc = f["drain_s"] / b["drain_s"], f["capture_s"] / b["capture_s"]
    u2 = T.UNZIP_CAL * (p["load"] + p["capture"] * kc + p["unzip_cpu"] + p["unzip_steady"] * (kst or 1.0) + p["drain"] * kd)
    out[part] = ((a["ratio"], z, u), (a["ratio"], z, u2))
    print(f"{part}: unzip/GB {u / 60:.3f} -> {u2 / 60:.3f} min (drain x{kd:.4f}, steady x{(kst or 1):.4f}, capture x{kc:.3f}); "
          f"parts {({k: round(v, 1) for k, v in p.items() if isinstance(v, float)})}")
if len(out) == len(T.PARTS):
    _, z0, u0 = T.wmean({k: v[0] for k, v in out.items()})
    _, z1, u1 = T.wmean({k: v[1] for k, v in out.items()})
    print(f"Fig. 2a weighting: unzip {u0 / 60:.3f} -> {u1 / 60:.3f} min/GB ({100 * (u1 / u0 - 1):+.2f}%), "
          f"zip {z0 / 60:.2f} min/GB (unchanged); dJ = {(u1 - u0) / 60:+.3f} min/GB (J = 1.2 zip + unzip)")
