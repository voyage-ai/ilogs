"""Per-GB effect of an unzip-only arm (unzip step work 2026-12-12): long_bench_table.gb_estimate on the rows of one same-job A/B
(gb_archive_bench.py runs tagged GB_TAG=<arm>): the t1_<part> row at 8K, its 8K rate_<part> row for the drain and the 4K rate_<part>
row for the steady rate (as gb_points does for 8K and longer), per arm and part, and the change against the first arm.
J = 1.2 zip + unzip (min per GB); the mean over the two parts as well.
Run: .venv/bin/python data/benchmarks/unzip_step_est.py JOB ARM8:ARM4 [ARM8:ARM4 ...]  (e.g. 2678879 b8:b4 t8:t4)"""
import json, statistics as st, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import long_bench_table as L  # noqa: E402

job, arms = sys.argv[1], [a.split(":") for a in sys.argv[2:]]
R = [json.loads(l) for l in open(ROOT / "data/benchmarks/results/v15_gb/bench.jsonl")]
R = [r for r in R if r.get("job") == job]
tag = lambda r: r["arm"].split("[")[-1].rstrip("]")  # noqa: E731


def mean_row(rows):
    """One row with the unzip / zip times and unzip stats averaged over repeats (identical archives)."""
    r = dict(rows[0]); r["unzip_s"] = st.mean(x["unzip_s"] for x in rows); r["zip_s"] = st.mean(x["zip_s"] for x in rows)
    u = dict(r["unzip_stats"])
    for k in ("steady_s", "steady_tokens", "drain_s", "unzip_gpu_s", "capture_s"):
        u[k] = st.mean((x["unzip_stats"].get(k) or 0) for x in rows)
    r["unzip_stats"] = u
    r["roundtrip"] = all(x["roundtrip"] for x in rows)
    return r


out = {}
for a8, a4 in arms:
    for part in ("pairlogs", "enwik8"):
        pick = lambda s, a, sg: [r for r in R if r["set"] == s and tag(r) == a and r.get("segment") == sg]  # noqa: E731
        t1, r8, r4 = pick(f"t1_{part}", a8, 8192), pick(f"rate_{part}", a8, 8192), pick(f"rate_{part}", a4, 4096)
        if not (t1 and r8 and r4):
            continue
        t1, r8, r4 = mean_row(t1), mean_row(r8), mean_row(r4)
        u = r8["unzip_stats"]
        syn = dict(r4, stats=r8["stats"], unzip_stats=dict(r4["unzip_stats"], drain_s=u.get("drain_s") or u["unzip_gpu_s"]))
        z, uz, parts = L.gb_estimate(t1, syn)
        out[(a8, part)] = dict(zip=z / 60, unzip=uz / 60, J=1.2 * z / 60 + uz / 60, steady=L.gb_steady(r4), drain=parts["drain"],
                               unzip_steady=parts["unzip_steady"] / 60, rt=t1["roundtrip"] and r8["roundtrip"] and r4["roundtrip"])
ref = arms[0][0]
print(f"{'arm':6s} {'part':9s} {'zip':>6s} {'unzip':>14s} {'J':>14s} {'steady tok/s':>13s} {'drain s':>8s}  rt")
for (a, part), v in out.items():
    b = out.get((ref, part))
    d = lambda k: f"({v[k] - b[k]:+.2f})" if b and a != ref else ""  # noqa: E731
    print(f"{a:6s} {part:9s} {v['zip']:6.2f} {v['unzip']:6.2f}{d('unzip'):>8s} {v['J']:6.2f}{d('J'):>8s} {v['steady']:13.0f} {v['drain']:8.1f}  {v['rt']}")
for a, _ in arms:
    vs = [out[(a, p)] for p in ("pairlogs", "enwik8") if (a, p) in out]
    bs = [out[(ref, p)] for p in ("pairlogs", "enwik8") if (ref, p) in out]
    if len(vs) == 2:
        m = {k: st.mean(v[k] for v in vs) for k in ("zip", "unzip", "J")}
        mb = {k: st.mean(v[k] for v in bs) for k in ("zip", "unzip", "J")}
        print(f"{a:6s} mean      {m['zip']:6.2f} {m['unzip']:6.2f} ({m['unzip'] - mb['unzip']:+.2f}) {m['J']:6.2f} ({m['J'] - mb['J']:+.2f})")
json.dump({f"{a}|{p}": v for (a, p), v in out.items()}, open(ROOT / f"data/benchmarks/results/fk/unzip_est_{job}.json", "w"), indent=1)
