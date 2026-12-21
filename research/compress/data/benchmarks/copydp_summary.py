"""Per set and arm of an A/B job (data/benchmarks/results/v15_gb/bench.jsonl): ratio, zip / unzip wall, steady tok/s, unzip
steps, round trip and the copy-hint zip decomposition (ilogs/archive/copy_dp.py dp_* stats), with changes against the first arm.
  .venv/bin/python data/benchmarks/copydp_summary.py JOB [JOB ...]  -> data/benchmarks/results/copydp/summary_JOB.json"""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data/benchmarks/results/v15_gb/bench.jsonl"
DP = ("dp_pass1_s", "dp_pass1_gpu_s", "dp_s", "dp_select_s", "dp_pass2_s", "dp_pass2_gpu_s", "dp_pass3_s", "dp_cmp_s", "dp_total_s",
      "dp_rescore_frac", "dp_selected", "dp_accepted", "dp_new_copies", "dp_bytes_saved", "dp_events_removed", "dp_fallback")


def summary(job):
    rows = [json.loads(l) for l in open(BENCH)]
    rows = [r for r in rows if r.get("job") == str(job)]
    by, order = defaultdict(lambda: defaultdict(list)), []
    for r in rows:
        tag = r["arm"].split("[")[-1].rstrip("]")
        order += [tag] if tag not in order else []
        by[r["set"]][tag].append(r)
    out = {}
    for s, arms in by.items():
        out[s] = {}
        for tag in order:
            rs = arms.get(tag)
            if not rs:
                continue
            u = [r["unzip_stats"] for r in rs]
            m = dict(n=len(rs), ratio=st.mean(r["ratio"] for r in rs), zip_s=st.mean(r["zip_s"] for r in rs),
                     unzip_s=st.mean(r["unzip_s"] for r in rs),
                     steady=st.mean(x["steady_tokens"] / x["steady_s"] for x in u if x.get("steady_s")) if any(x.get("steady_s") for x in u) else None,
                     steps=st.mean(x["unzip_steps"] for x in u), zip_gpu_s=st.mean(r["stats"].get("zip_gpu_s") or 0 for r in rs),
                     events=st.mean(r["stats"].get("events") or 0 for r in rs), roundtrip=all(r["roundtrip"] for r in rs),
                     sha=sorted({r["sha"] for r in rs}), zip_all=[round(r["zip_s"], 1) for r in rs], unzip_all=[round(r["unzip_s"], 1) for r in rs])
            m["dp"] = {k: st.mean(float(r["stats"][k]) for r in rs if k in r["stats"]) for k in DP if any(k in r["stats"] for r in rs)}
            out[s][tag] = m
        ref = out[s][order[0]]
        for tag, m in out[s].items():
            m["d"] = {k: (m[k] / ref[k] - 1) * 100 if ref.get(k) else None for k in ("ratio", "zip_s", "unzip_s", "steady", "steps", "events")}
    return out


if __name__ == "__main__":
    for job in sys.argv[1:]:
        o = summary(job)
        (ROOT / f"data/benchmarks/results/copydp/summary_{job}.json").write_text(json.dumps(o, indent=1) + "\n")
        for s, arms in o.items():
            print(f"\n{s}")
            for tag, m in arms.items():
                d = m["d"]
                print(f"  {tag:8s} n={m['n']} ratio {m['ratio']:.4f} ({d['ratio']:+.2f}%) zip {m['zip_s']:.1f} ({d['zip_s']:+.1f}%) "
                      f"unzip {m['unzip_s']:.1f} ({d['unzip_s']:+.1f}%) steady {m['steady'] or 0:.0f} ({(d['steady'] or 0):+.1f}%) "
                      f"steps {d['steps']:+.1f}% events {d['events']:+.1f}% rt={m['roundtrip']} {m['zip_all']} {m['unzip_all']}")
                if m["dp"]:
                    print("           " + " ".join(f"{k[3:]}={v:.3g}" for k, v in m["dp"].items()))
