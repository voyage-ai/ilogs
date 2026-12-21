"""CPU-overlap A/B summary (report 01b CPU work): per set and arm, mean zip / unzip wall, the GPU parts, the CPU parts as
gb_estimate splits them (zip_cpu = zip - zip GPU - gains, unzip_cpu = unzip - unzip GPU), the CPU parts per GB (times
1e9 / bytes, minutes), same-archive (sha equal to the first arm) and round trip.
Run: .venv/bin/python data/benchmarks/cpuov_summary.py JOB [JOB ...]  -> data/benchmarks/results/cpuov/ab_<JOB>.json
"""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data/benchmarks/results/v15_gb/bench.jsonl"


def summarize(job):
    rows = [json.loads(l) for l in open(BENCH)]
    rows = [r for r in rows if r.get("job") == str(job)]
    by, order = defaultdict(lambda: defaultdict(list)), []
    for r in rows:
        tag = r["arm"].split("[")[-1].rstrip("]") if "[" in r["arm"] else r["arm"]
        order += [tag] if tag not in order else []
        by[(r["set"], r["mb"])][tag].append(r)
    out = {}
    for (s, mb), arms in by.items():
        print(f"\n{s} {mb:g} MB")
        print(f"{'arm':8s} {'n':>2s} {'zip':>7s} {'zipGPU':>7s} {'gains':>6s} {'zipCPU':>7s} {'unzip':>7s} {'uzGPU':>7s} {'uzCPU':>6s}"
              f" {'drain':>6s} {'zCPU/GB':>8s} {'uCPU/GB':>8s}  same  rt")
        ref = None
        for tag in order:
            rs = arms.get(tag)
            if not rs:
                continue
            m = lambda f: st.mean(f(r) for r in rs)  # noqa: E731
            per = 1e9 / rs[0]["bytes"] / 60
            d = dict(n=len(rs), zip=m(lambda r: r["zip_s"]), zip_gpu=m(lambda r: r["stats"].get("zip_gpu_s", 0)),
                     gains=m(lambda r: r["stats"].get("gains_s", 0)), unzip=m(lambda r: r["unzip_s"]),
                     unzip_gpu=m(lambda r: r["unzip_stats"]["unzip_gpu_s"]), drain=m(lambda r: r["unzip_stats"].get("drain_s") or 0),
                     prep=m(lambda r: r["stats"].get("prep_s") or 0), prep_wait=m(lambda r: r["stats"].get("prep_wait_s") or 0),
                     sha=sorted({r.get("sha") for r in rs}), rt=all(r["roundtrip"] for r in rs), bytes=rs[0]["bytes"],
                     ratio=m(lambda r: r["ratio"]))
            d["zip_cpu"] = d["zip"] - d["zip_gpu"] - d["gains"]
            d["unzip_cpu"] = d["unzip"] - d["unzip_gpu"]
            d["zip_cpu_min_gb"], d["unzip_cpu_min_gb"] = d["zip_cpu"] * per, d["unzip_cpu"] * per
            ref = ref or d
            same = "-" if ref is d else ("yes" if d["sha"] == ref["sha"] else "no")
            print(f"{tag:8s} {d['n']:2d} {d['zip']:7.1f} {d['zip_gpu']:7.1f} {d['gains']:6.1f} {d['zip_cpu']:7.2f} {d['unzip']:7.1f}"
                  f" {d['unzip_gpu']:7.1f} {d['unzip_cpu']:6.2f} {d['drain']:6.1f} {d['zip_cpu_min_gb']:8.2f} {d['unzip_cpu_min_gb']:8.2f}"
                  f"  {same:>4s}  {'ok' if d['rt'] else 'FAIL'}")
            out.setdefault(f"{s}_{mb:g}", {})[tag] = d
    p = ROOT / f"data/benchmarks/results/cpuov/ab_{job}.json"
    json.dump(out, open(p, "w"), indent=1)


if __name__ == "__main__":
    for j in sys.argv[1:]:
        summarize(j)
