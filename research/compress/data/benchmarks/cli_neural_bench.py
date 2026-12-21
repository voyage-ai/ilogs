"""CPU command-line neural compressors as baselines (data/benchmarks/results/baseline_survey.json): StateSMix and lstm-compress.

Tools (cloned and built under /data20/chandan.singh/baselines/<tool>/src, each in its own directory; README in results/<tool>/):
  statesmix     StateSMix (arXiv 2605.02904, github.com/robtacconelli/StateSMix, Apache-2.0): Mamba SSM trained online + sparse
                n-gram logit bias + arithmetic coding, pure C. Built with its Makefile (gcc -O3 -march=native -ffast-math -fopenmp).
                Run as `ssm_best_version2 c in out` / `d out back` from its source dir (it reads tokenizer/tokenizer.bin from
                the working directory). OMP_NUM_THREADS=1: with 4 threads two zips of the same 20 KB gave different archives and
                its own verify mode failed the round trip (OpenMP float reductions); one thread is deterministic and was faster.
  lstmcompress  lstm-compress v3 (github.com/byronknoll/lstm-compress, GPL-3.0): cmix's LSTM alone, online, byte-level, with
                cmix's English dictionary preprocessing (README's recommendation): `lstm-compress -c dictionary/english.dic in out`.
                Built with its makefile's `all` flags (-Ofast -march=native), g++ 11. Single-threaded.
Both tools are single-stream; --workers inputs run at once, one process each (as the cmix / paq8px rows). The CPU is an Intel
Xeon Platinum 8468V (all cluster nodes; -march=native archives are tied to it).
Timing: wall clock of each process. load_zip_s / load_unzip_s = the same commands on a one-line input (process start, tokenizer
or dictionary load); zip_s / unzip_s in the file records have that load subtracted, so llm_baselines.merge gives
per GB = load + per byte x 1e9 for one stream; *_per_GB_workers divides the per-byte part by the worker count (cmix convention).
Round trip: decoded bytes compared with the input. Archives are deleted after the check.
Run: .venv/bin/python data/benchmarks/cli_neural_bench.py --tool statesmix --part enwik8 --workers 8 [--files N] [--max-bytes N] [--tag t]
Writes data/benchmarks/results/<tool>/<part>[_<tag>].json (records in /data20/chandan.singh/runs/llm_baselines/<tool>/)."""
import argparse, os, platform, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_baselines as LB  # noqa: E402

B = Path("/data20/chandan.singh/baselines")
SSM = B / "statesmix/src"
LSTM = B / "lstmcompress/src"
TOOLS = {
    "statesmix": dict(
        method="StateSMix (online Mamba SSM + sparse n-gram bias + arithmetic coding; authors' C code, CPU, one thread)",
        paper="arXiv 2605.02904", code=f"github.com/robtacconelli/StateSMix@{LB.git_head(SSM)} (Apache-2.0)",
        model="none pretrained: Mamba-style SSM (DM 32, DS 16, DI 64, 2 layers, ~120K params) trained online with Adam; GPT-NeoX BPE",
        config="ssm_best_version2 c|d (default --pp), OMP_NUM_THREADS=1 (multi-threaded runs are not deterministic)",
        cwd=SSM, env={"OMP_NUM_THREADS": "1"},
        zip=lambda i, o: [str(SSM / "ssm_best_version2"), "c", i, o],
        unzip=lambda o, b: [str(SSM / "ssm_best_version2"), "d", o, b]),
    "lstmcompress": dict(
        method="lstm-compress v3 (cmix's LSTM, online, byte-level, English dictionary preprocessing; CPU, one thread)",
        paper="none (Knoll 2017; NNCP and NNLCB baseline)", code=f"github.com/byronknoll/lstm-compress@{LB.git_head(LSTM)} (GPL-3.0)",
        model="none pretrained: cmix LSTM trained online", config="lstm-compress -c|-d dictionary/english.dic in out; g++ -Ofast -march=native",
        cwd=LSTM, env={},
        zip=lambda i, o: [str(LSTM / "lstm-compress"), "-c", str(LSTM / "dictionary/english.dic"), i, o],
        unzip=lambda o, b: [str(LSTM / "lstm-compress"), "-d", str(LSTM / "dictionary/english.dic"), o, b]),
}


def run(tl, cmd):
    t = time.perf_counter()
    r = subprocess.run(cmd, cwd=tl["cwd"], env={**os.environ, **tl["env"]}, capture_output=True)
    s = time.perf_counter() - t
    if r.returncode:
        raise RuntimeError(f"{cmd} failed ({r.returncode}): {r.stderr.decode()[-500:]} {r.stdout.decode()[-500:]}")
    return s


def zip_unzip(tl, data, d, stem):
    i, o, b = d / f"{stem}.in", d / f"{stem}.arc", d / f"{stem}.out"
    i.write_bytes(data)
    zs = run(tl, tl["zip"](str(i), str(o)))
    us = run(tl, tl["unzip"](str(o), str(b)))
    size, ok = o.stat().st_size, b.read_bytes() == data
    for p in (i, o, b):
        p.unlink()
    return zs, us, size, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", choices=TOOLS, required=True)
    ap.add_argument("--part", choices=LB.SETS, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--files", type=int, default=0)
    ap.add_argument("--max-bytes", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    tl = TOOLS[a.tool]
    files = LB.load_set(a.part)
    names = list(files)[:a.files or None]
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    scratch = Path(os.environ.get("TMPDIR", "/tmp")) / f"{a.tool}_{LB.job_id()}"
    scratch.mkdir(parents=True, exist_ok=True)
    first = next(iter(files.values()))
    line = first[:first.index(b"\n") + 1]
    lz, lu, _, ok = zip_unzip(tl, line, scratch, "load")
    assert ok, "one-line round trip failed"
    LB.save_load(a.tool, a.part, lz, a.tag)

    def work(n):
        if LB.done(a.tool, a.part, n, a.tag):
            return
        data = files[n]
        if a.max_bytes:
            data = data[:data.rindex(b"\n", 0, a.max_bytes) + 1]
        zs, us, size, ok = zip_unzip(tl, data, scratch, n)
        LB.record(a.tool, a.part, n, dict(mode="exact", bytes=len(data), size=size, ratio=len(data) / size,
                                         zip_s=zs - lz, unzip_s=us - lu, zip_wall_s=zs, unzip_wall_s=us, roundtrip=ok,
                                         slurm_job=LB.job_id(), cpu=cpu, host=platform.node()), a.tag)
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, names))
    meta = dict(method=tl["method"], paper=tl["paper"], code=tl["code"], commit=LB.git_head(LB.ROOT), model=tl["model"],
                config=tl["config"] + f"; {a.workers} inputs at once, one process each", hardware=f"{cpu} (one thread per input)",
                load_zip_s=lz, load_unzip_s=lu, workers=a.workers)
    res = LB.merge(a.tool, a.part, meta, a.tag)
    if res.get("zip_s_per_MB"):  # per-GB with the worker count (cmix convention), next to the one-stream numbers
        res["zip_s_per_GB_workers"] = lz + res["zip_s_per_MB"] * 1e3 / a.workers
        res["unzip_s_per_GB_workers"] = lu + res["unzip_s_per_MB"] * 1e3 / a.workers
        res["zip_s_per_GB"] = lz + res["zip_s_per_MB"] * 1e3
        res["unzip_s_per_GB"] = lu + res["unzip_s_per_MB"] * 1e3
        import json
        out = LB.RESULTS / a.tool / (f"{a.part}_{a.tag}.json" if a.tag else f"{a.part}.json")
        out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
