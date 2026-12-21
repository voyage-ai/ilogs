"""Per-GB zip effect of zip-only arms from one A/B job (slurm_scripts/il01b_spec_ab.sh at 8K): the zip part of
long_bench_table.gb_estimate (ZIP_CAL x (load + CPU per byte from the 64 MB rate run + t1's events per GB / the rate run's zip
GPU events per s)), means over the job's repeats; weighted enwik8 1/4, PairLogs 3/4 as Fig. 2a. The arms here do not touch
unzip, so J changes by 1.2 x the zip change. Also prints the measured zip_s / zip_gpu_s means, sha equality to the base arm and
round trips. Run: .venv/bin/python data/benchmarks/zip_ab_estimate.py JOBID [--base base] [--json out.json]"""
import argparse
import json
import statistics as stt
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import long_bench_table as L  # noqa: E402

W = {"pairlogs": 0.75, "enwik8": 0.25}


def tag(r):
    a = r["arm"]
    return a[a.index("[") + 1:-1] if "[" in a else "untagged"


def zip_gb(t1, rate):
    """zip s per 10^9 bytes (gb_estimate's zip formula) from lists of repeats of the t1 and rate runs."""
    ev = lambda d: d.get("events") or d["residual"]  # noqa: E731
    zs, zg = stt.mean(r["zip_s"] for r in rate), stt.mean(r["stats"]["zip_gpu_s"] for r in rate)
    load = stt.mean(r.get("load_s", 0.0) for r in rate)
    z_cpu = max(zs - zg, 0.0) * 1e9 / rate[0]["bytes"]
    tok = ev(t1[0]["stats"]) * 1e9 / t1[0]["bytes"]
    z_gpu = tok / (ev(rate[0]["stats"]) / zg)
    return L.ZIP_CAL * (load + z_cpu + z_gpu), dict(load=load, z_cpu=z_cpu, z_gpu=z_gpu, zip_s=zs, zip_gpu_s=zg,
                                                    t1_zip_s=stt.mean(r["zip_s"] for r in t1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job"); ap.add_argument("--base", default="base"); ap.add_argument("--json")
    a = ap.parse_args()
    R = [json.loads(l) for l in open(L.GBRES)]
    R = [r for r in R if r.get("job") == str(a.job)]
    by = defaultdict(list)
    for r in R:
        by[(r["set"], tag(r))].append(r)
    arms = sorted({t for (_, t) in by}, key=lambda t: (t != a.base, t))
    out = {}
    for t in arms:
        out[t] = {}
        for part in W:
            t1, rate = by.get((f"t1_{part}", t)), by.get((f"rate_{part}", t))
            if not t1 or not rate:
                continue
            z, parts = zip_gb(t1, rate)
            shas = {s: sorted({x["sha"] for x in by.get((s, t), [])}) for s in (f"t1_{part}", f"rate_{part}")}
            out[t][part] = dict(zip_min=z / 60, n=len(rate), roundtrip=all(x["roundtrip"] for x in t1 + rate), sha=shas,
                                unzip_s=stt.mean(x["unzip_s"] for x in rate), **{k: round(v, 3) for k, v in parts.items()})
        if all(p in out[t] for p in W):
            out[t]["weighted_zip_min"] = sum(W[p] * out[t][p]["zip_min"] for p in W)
    b = out.get(a.base, {})
    for t, v in out.items():
        for part in W:
            if part not in v:
                continue
            x, y = v[part], b.get(part)
            d = lambda k: f" ({x[k] - y[k]:+.3f}, {100 * (x[k] / y[k] - 1):+.1f}%)" if y and t != a.base else ""  # noqa: E731
            same = "-" if t == a.base or not y else ("yes" if x["sha"] == y["sha"] else "NO")
            print(f"{t:8s} {part:8s} n={x['n']} zip/GB {x['zip_min']:.3f} min{d('zip_min')}  rate zip_s {x['zip_s']:.2f}{d('zip_s')}"
                  f" zip_gpu_s {x['zip_gpu_s']:.2f}{d('zip_gpu_s')} t1 zip_s {x['t1_zip_s']:.2f}{d('t1_zip_s')} unzip_s {x['unzip_s']:.1f}"
                  f"  same {same} rt {x['roundtrip']} sha {x['sha']}")
        if "weighted_zip_min" in v:
            wz = v["weighted_zip_min"]
            dz = wz - b["weighted_zip_min"] if b.get("weighted_zip_min") else 0.0
            print(f"{t:8s} weighted zip/GB {wz:.3f} min ({dz:+.3f}); dJ = 1.2 x dzip = {1.2 * dz:+.3f} min/GB")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
