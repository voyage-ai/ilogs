"""Classical compressors on the Loghub eval sets (data/loghub/make_sets.py), with Fig. 1's settings and per-GB convention
(data/benchmarks/long_bench.py --config classical --size 1m): gzip -9, xz -9e, brotli -q11 in process (median of 5),
zstd -19 --long and paq8px -8L / -8LT as command-line tools (one run, process start included); every input zipped and
unzipped, round trip checked; --workers inputs at once, one process each (8, as Fig. 1). PPMd is left out as at 1 MB.
Output: data/benchmarks/results/long_bench_loghub/<set>__classical.json, long_bench's schema (load_classical reads it).
Run: .venv/bin/python data/loghub/classical.py --set t1 [--no-paq] [--workers 8]
"""
import argparse, json, os, platform, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/benchmarks"))
LOGHUB = Path("/data20/chandan.singh/data/loghub")
OUT = ROOT / "data/benchmarks/results/long_bench_loghub"


def one(args):
    raw, paq = args
    import long_bench as L
    if paq:
        return L._classical_one(raw)
    import timing
    real = timing.cli
    timing.cli = lambda c, d, raw_, suf, dd: None if "paq8px" in suf else real(c, d, raw_, suf, dd)  # paq8px off (--no-paq)
    try:
        return {k: v for k, v in L._classical_one(raw).items() if v is not None}
    finally:
        timing.cli = real


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=("t1", "rate"), required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-paq", action="store_true")
    ap.add_argument("--outdir", help="result directory (default: results/long_bench_loghub)")
    ap.add_argument("--fill", action="store_true", help="repeat inputs so at least --workers processes run at once (times averaged)")
    a = ap.parse_args()
    x = {f.name: f.read_bytes() for f in sorted((LOGHUB / a.set).glob("*.log"))}
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    res = dict(part="loghub", set=f"{a.set}_loghub", size="loghub", config="classical", cpu=cpu, host=platform.node(), workers=a.workers,
               cores=len(os.sched_getaffinity(0)), slurm_jobs=[os.environ.get("SLURM_JOB_ID", "local")], paq8px=not a.no_paq, files={})
    out = (Path(a.outdir) if a.outdir else OUT) / f"{a.set}_loghub__classical.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    reps = -(-a.workers // len(x)) if a.fill else 1  # fill: each input run reps times at once, so every worker is busy
    res.update(reps=reps)
    names = [n for _ in range(reps) for n in x]
    runs = {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for name, r in zip(names, ex.map(one, [(x[n], not a.no_paq) for n in names])):
            runs.setdefault(name, []).append(r)
            if len(runs[name]) < reps:
                continue
            rs = runs[name]
            r = {m: dict(rs[0][m], zip_s=sum(q[m]["zip_s"] for q in rs) / reps, unzip_s=sum(q[m]["unzip_s"] for q in rs) / reps,
                         roundtrip=all(q[m]["roundtrip"] for q in rs)) for m in rs[0]}  # mean time over the repeats
            res["files"][name] = dict(bytes=len(x[name]), methods=r)
            print(time.strftime("%H:%M:%S"), name, {m: round(len(x[name]) / v["bytes"], 2) for m, v in r.items()}, flush=True)
            out.write_text(json.dumps(res, indent=1))
    res.update(wall_s=time.perf_counter() - t, done=True)
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out, "wall", round(res["wall_s"]), "s", flush=True)


if __name__ == "__main__":
    main()
