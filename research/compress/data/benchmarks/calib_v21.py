"""Calibration of the per-GB estimator (long_bench_table.ZIP_CAL / UNZIP_CAL) on the final release (2026-12-14, ilogs-reports).

For each real 1 GB archive of a v21-era version (data/benchmarks/results/real_gb_v202/gb_enwik9_<version>_s<segment>_r<rep>.json,
written by real_gb.py in slurm_scripts/il01b_real_gb.sh), the estimate of the same job's estimator inputs (bench.jsonl rows tagged
[rgb]: t1_enwik8 and rate_enwik8 at that segment, and rate_enwik8 at 4K whose steady rate a longer segment borrows, as
long_bench_table.loghub_points / gb_points do) is computed without calibration, and measured / estimated is printed for zip and
unzip. The calibration is the mean over the runs. Writes data/benchmarks/results/real_gb_v202/calib_v21.json.
Run from research/compress: .venv/bin/python data/benchmarks/calib_v21.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "data/benchmarks")
import long_bench_table as L  # noqa: E402

RES = Path("data/benchmarks/results/real_gb_v202")
VERS = ("ilogs-gpu-v21.1", "ilogs-gpu-v21-long-window")


def estimate(rows, job, ver, seg):
    """Uncalibrated (zip s, unzip s) per GB of enwik8 text from job's [rgb] estimator rows, or None."""
    pick = lambda s, g: next((r for r in reversed(rows) if r["job"] == job and r.get("version") == ver and r["set"] == s  # noqa: E731
                              and r.get("segment") == g and "[rgb]" in r["arm"]), None)
    a, rate = pick("t1_enwik8", seg), pick("rate_enwik8", seg)
    if not (a and rate):  # a resubmitted run (EST=0 after a preemption): the latest estimator rows of this version and segment
        job = next((r["job"] for r in reversed(rows) if r.get("version") == ver and r["set"] == "rate_enwik8" and r.get("segment") == seg
                    and any(x["job"] == r["job"] and x["set"] == "t1_enwik8" and x.get("segment") == seg for x in rows)), None)
        a, rate = pick("t1_enwik8", seg), pick("rate_enwik8", seg)
    if not (a and rate):
        return None
    e = L.gb_estimate(a, rate)
    if not e:  # the 64 MB run never filled the GPU: the 4K run's steady rate, this segment's own drain (as loghub_points)
        r4 = pick("rate_enwik8", 4096)
        if not (r4 and L.gb_steady(r4)):
            return None
        u = rate["unzip_stats"]
        e = L.gb_estimate(a, dict(r4, stats=rate["stats"], unzip_stats=dict(r4["unzip_stats"], drain_s=u.get("drain_s") or u["unzip_gpu_s"])))
    return e and (e[0] / L.ZIP_CAL, e[1] / L.UNZIP_CAL)


def main():
    rows = [json.loads(line) for line in open(L.GBRES) if "[rgb]" in line]
    out = []
    for f in sorted(RES.glob("gb_enwik9_*_r*.json")):
        m = json.loads(f.read_text())
        if m.get("version") not in VERS or not m.get("exact") or "unzip" not in m:
            continue
        zip_min, unzip_min = m["zip"]["total_s"] / 60, m["unzip"]["total_s"] / 60  # end to end in fresh processes (load included)
        e = estimate(rows, m["job"], m["version"], m["segment"])
        if not (e and zip_min and unzip_min):
            print("skip", f.name, "estimate" if not e else "minutes")
            continue
        o = dict(version=m["version"], segment=m["segment"], job=m["job"], ratio=m["ratio"], zip_min=zip_min, unzip_min=unzip_min,
                 est_zip_min=e[0] / 60, est_unzip_min=e[1] / 60, zip_cal=zip_min * 60 / e[0], unzip_cal=unzip_min * 60 / e[1])
        out.append(o)
        print(f"{o['version']:28} {o['segment']:>6} job {o['job']}: zip {zip_min:.2f} / est {o['est_zip_min']:.2f} = {o['zip_cal']:.3f};"
              f" unzip {unzip_min:.2f} / est {o['est_unzip_min']:.2f} = {o['unzip_cal']:.3f}")
    by = {}
    for v in VERS:  # per model: the long-window model's unzip calibrates far from the short-window one's at 1 GB
        o = [x for x in out if x["version"] == v]
        if o:
            by[v] = dict(zip_cal=sum(x["zip_cal"] for x in o) / len(o), unzip_cal=sum(x["unzip_cal"] for x in o) / len(o),
                         segments=sorted(x["segment"] for x in o))
            print(f"{v}: ZIP_CAL {by[v]['zip_cal']:.3f}, UNZIP_CAL {by[v]['unzip_cal']:.3f} over {by[v]['segments']} (now {L.ZIP_CAL}, {L.UNZIP_CAL})")
    (RES / "calib_v21.json").write_text(json.dumps(dict(runs=out, by_version=by, old=dict(zip_cal=L.ZIP_CAL, unzip_cal=L.UNZIP_CAL)), indent=1))


if __name__ == "__main__":
    main()
