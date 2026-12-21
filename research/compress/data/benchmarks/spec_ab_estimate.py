"""Per-GB effect of unzip-only speculation arms from one A/B job (slurm_scripts/il01b_spec_ab.sh), as Fig. 2a's estimator.

gb_estimate (long_bench_table.py) at 8K: zip and CPU parts from the t1 / 64 MB 8K runs, the GPU unzip at the version's 4K steady
rate (64 MB never fills every slot at 8K) plus the 8K run's own drain (once per GB). Each 8K arm here is paired with a 4K arm for
its steady rate (STEADY below: arm -> 4K arm; default base4k); every number is the mean over the job's repeats.
Prints per set: steps, drain s, steady tokens/s, unzip and zip min/GB, J = 1.2 zip + unzip, and the change against the base arm;
checks round trips and that every arm's archive is byte-identical to the base arm's.
Run: .venv/bin/python data/benchmarks/spec_ab_estimate.py JOBID [--steady all=agree4k] [--json out.json]
"""
import argparse
import json
import statistics as stt
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import long_bench_table as L  # noqa: E402


def tag(r):
    a = r["arm"]
    return a[a.index("[") + 1:-1] if "[" in a else "untagged"


def mean_row(rows):
    """One row whose numeric unzip_stats / top-level times are the means over repeats (stats taken from the first)."""
    r = dict(rows[0])
    for k in ("zip_s", "unzip_s"):
        r[k] = stt.mean(x[k] for x in rows)
    u = dict(r["unzip_stats"])
    for k in ("drain_s", "drain_steps", "unzip_steps", "unzip_gpu_s", "steady_s", "steady_tokens", "capture_s", "accepted_per_step"):
        if all(isinstance(x["unzip_stats"].get(k), (int, float)) for x in rows):
            u[k] = stt.mean(x["unzip_stats"][k] for x in rows)
    r["unzip_stats"] = u
    st = dict(r["stats"])
    st["zip_gpu_s"] = stt.mean(x["stats"]["zip_gpu_s"] for x in rows)
    r["stats"] = st
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("--base", default="base")
    ap.add_argument("--steady", default="", help="comma list arm=4Karm (default every arm uses base4k)")
    ap.add_argument("--json")
    a = ap.parse_args()
    steady = dict(x.split("=") for x in a.steady.split(",") if x)
    R = [json.loads(l) for l in open(L.GBRES)]
    R = [r for r in R if r.get("job") == str(a.job)]
    by = defaultdict(list)
    for r in R:
        by[(r["set"], tag(r), r.get("segment"))].append(r)
    out = {}
    for part in ("pairlogs", "enwik8"):
        arms = sorted({t for (s, t, g) in by if s == f"rate_{part}" and g == 8192}, key=lambda t: (t != a.base, t))
        base_sha = {s: by[(s, a.base, 8192)][0]["sha"] for s in (f"rate_{part}", f"t1_{part}") if (s, a.base, 8192) in by}
        res = {}
        for t in arms:
            rate, t1 = by.get((f"rate_{part}", t, 8192)), by.get((f"t1_{part}", t, 8192))
            r4 = by.get((f"rate_{part}", steady.get(t, "base4k"), 4096))
            if not rate or not r4:
                continue
            rate_m, r4_m = mean_row(rate), mean_row(r4)
            t1_m = mean_row(t1 or by[(f"t1_{part}", a.base, 8192)])
            syn = dict(r4_m, stats=rate_m["stats"], unzip_stats=dict(r4_m["unzip_stats"], drain_s=rate_m["unzip_stats"]["drain_s"]))
            e = L.gb_estimate(t1_m, syn)
            ok = all(x["roundtrip"] for x in rate + (t1 or []) + r4)
            same = all(x["sha"] == base_sha.get(x["set"]) for x in rate + (t1 or []))
            res[t] = dict(n=len(rate), steps=rate_m["unzip_stats"]["unzip_steps"], drain_s=rate_m["unzip_stats"]["drain_s"],
                          capture_s=rate_m["unzip_stats"]["capture_s"], acc_8k=rate_m["unzip_stats"]["accepted_per_step"],
                          steady_tok_s=L.gb_steady(r4_m), acc_4k=r4_m["unzip_stats"]["accepted_per_step"],
                          zip_min=e[0] / 60, unzip_min=e[1] / 60, J=1.2 * e[0] / 60 + e[1] / 60, roundtrip=ok, same_bytes=same,
                          drain_spread=[round(x["unzip_stats"]["drain_s"], 2) for x in rate])
        out[part] = res
        b = res.get(a.base)
        print(f"== {part} (job {a.job})")
        for t, v in res.items():
            d = (lambda k: f" ({v[k] - b[k]:+.3f})" if b and t != a.base else "")  # noqa: E731
            print(f"  {t:10s} n={v['n']} steps {v['steps']:7.0f}{d('steps')} drain {v['drain_s']:6.2f}{d('drain_s')} {v['drain_spread']} "
                  f"steady {v['steady_tok_s']:9.0f} acc8k {v['acc_8k']:.3f} acc4k {v['acc_4k']:.3f} unzip {v['unzip_min']:.3f}{d('unzip_min')} "
                  f"zip {v['zip_min']:.3f} J {v['J']:.3f}{d('J')} rt {v['roundtrip']} same {v['same_bytes']}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
