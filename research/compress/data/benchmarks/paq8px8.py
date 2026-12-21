"""paq8px -8 (level 8, no LSTM, no text pre-training): the classical paq8px point of Figs. 1 and 2d, with the classical rows' timing
(long_bench.py --config classical): one command-line run per input, process start included, zip and unzip timed separately, round
trip checked; --workers inputs at once, one single-threaded process each (8, as Fig. 1's classical rows, on a Xeon 8468V).
paq8px -8L / -8LT (online LSTM) sit with the language-model baselines; -8 is paq8px's context mixing alone.
Sets (one result file each, long_bench's schema, so long_bench_table.load_classical reads them):
  t1_enwik8, t1_pairlogs  Table 1's 1 MB inputs (long_bench.inputs(part, "1m")) -> results/long_bench_1m/<part>__paq8px8.json
  t1_loghub, rate_loghub  data/loghub/make_sets.py's sets                    -> results/long_bench_loghub/<set>__paq8px8.json
  rate_enwik8             the first 64 MiB of enwik9 in 1 MB inputs cut at line ends (gb_header_probe.docs' rate_enwik8 cut)
  rate_pairlogs           PairLogs sessions in name order up to 64 MiB, raw (not minified)   -> results/long_bench_1m/<set>__paq8px8.json
The rate sets give the per-GB times (per-byte cost / workers); the t1 sets give the ratios on Table 1's and Fig. 2d's inputs.
Run: .venv/bin/python data/benchmarks/paq8px8.py --set t1_enwik8 [--workers 8]
"""
import argparse, json, os, platform, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/benchmarks"))
R = ROOT / "data/benchmarks/results"
LOGHUB = Path("/data20/chandan.singh/data/loghub")
SETS = ("t1_enwik8", "t1_pairlogs", "t1_loghub", "rate_enwik8", "rate_pairlogs", "rate_loghub")
METHOD = "paq8px -8"
LIMIT = 64 << 20


def inputs(s):
    """{name: bytes} of one set."""
    if s in ("t1_enwik8", "t1_pairlogs"):
        import long_bench as L
        return L.inputs(s[3:], "1m")
    if s.endswith("_loghub"):
        return {f.name: f.read_bytes() for f in sorted((LOGHUB / s.split("_")[0]).glob("*.log"))}
    out, n = {}, 0
    if s == "rate_enwik8":
        raw = open("/data20/chandan.singh/hutter/enwik9/enwik9", "rb").read(LIMIT + (1 << 20))
        i = k = 0
        while n < LIMIT:
            j = raw.rfind(b"\n", i, i + (1 << 20)) + 1 or i + (1 << 20)
            out[f"enwik9_{k:03d}"] = raw[i:j]; n += j - i; i = j; k += 1
        return out
    for f in sorted(Path("/data20/chandan.singh/data/pairlogs/sessions").glob("*.jsonl")):
        out[f.name] = f.read_bytes(); n += len(out[f.name])
        if n >= LIMIT:
            return out
    return out


def one(raw):
    from timing import PAQ, cli
    with tempfile.TemporaryDirectory() as d:
        return {METHOD: cli(lambda i, o: [PAQ, "-8", str(i), str(o)], lambda o, b: [PAQ, "-d", str(o), str(b)], raw, ".paq8px217", d)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=SETS, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--outdir", help="result directory (default: results/long_bench_1m or results/long_bench_loghub)")
    a = ap.parse_args()
    from timing import PAQ
    part = a.set.split("_", 1)[1]
    out = (R / "long_bench_loghub" / f"{a.set}__paq8px8.json" if part == "loghub" else
           R / "long_bench_1m" / (f"{part}__paq8px8.json" if a.set.startswith("t1_") else f"{a.set}__paq8px8.json"))
    out = Path(a.outdir) / out.name if a.outdir else out
    if out.exists() and json.loads(out.read_text()).get("done"):
        print("skip", out); return
    x = inputs(a.set)
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    res = dict(part=part, set=a.set, size="1m" if part != "loghub" else "loghub", config="paq8px8", method=METHOD, paq8px=PAQ, cpu=cpu,
               host=platform.node(), workers=a.workers, cores=len(os.sched_getaffinity(0)),
               slurm_jobs=[os.environ.get("SLURM_JOB_ID", "local")], files={})
    out.parent.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for name, r in zip(x, ex.map(one, x.values())):
            res["files"][name] = dict(bytes=len(x[name]), methods=r)
            v = r[METHOD]
            print(time.strftime("%H:%M:%S"), name, round(len(x[name]) / v["bytes"], 3), round(v["zip_s"], 1), round(v["unzip_s"], 1),
                  v["roundtrip"], flush=True)
            out.write_text(json.dumps(res, indent=1))
    res.update(wall_s=time.perf_counter() - t, done=True)
    out.write_text(json.dumps(res, indent=1))
    fs = list(res["files"].values()); nb = sum(f["bytes"] for f in fs)
    print("wrote", out, "wall", round(res["wall_s"]), "s; pooled ratio", round(nb / sum(f["methods"][METHOD]["bytes"] for f in fs), 3),
          "all round trips", all(f["methods"][METHOD]["roundtrip"] for f in fs), flush=True)


if __name__ == "__main__":
    main()
