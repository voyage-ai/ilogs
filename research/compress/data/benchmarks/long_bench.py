"""Long-context benchmark for report 01 Sec. 1: every Sec. 1 ablation on two parts, SmolLM2-135M on CPU (fp32, window 8,192).

Parts (data/benchmarks/datasets.py):
  enwik8:     the 8 article-aligned slices of enwik8 (data/enwik8/make_sample.py), 99 to 100 KB each (set enwik8-100k)
  pairlogs:   PairLogsLong, the first 100,000 bytes of each of its 6 sessions (set pairlogs_long-100k), cut back to the last
              whole line so the JSON can be minified
Configs (CONFIGS; all lossless, all part of the container format):
  baseline   parallel_zip=True: zip scores each context window in one forward, unzip decodes token by token
  induction  induction_lookup=16 (Sec. 2.1-2.2): sequential zip and unzip, up to 15 guessed tokens checked per forward
  chunk      chunk=32 (Sec. 2.2): zip codes 32 tokens per forward, unzip re-runs a chunk after a wrong guess
  sink       parallel_zip=True, sink=4 (Sec. 2.3): keep the first 4 tokens in every rebuilt context
  minify     parallel_zip=True on the minified JSON (Sec. 2.4; pairlogs only), restored exactly by datasets.unminify
  match      parallel_zip=True, match=True (Sec. 2.5): token match model over the whole history
  shift      parallel_zip=True, shift=True: when the window fills, drop old entries from the KV cache and rotate the kept keys
             to their new positions instead of re-prefilling the kept tokens (ilogs/cpu/_cache.py PreallocLayer.shift)
  shift_sink the same with sink=4; shift_sink_k7: also keep 7/8 of the window (7,168 tokens) instead of 3/4
  classical  the classical compressors of report 01 Table 5 with timing.py's settings (gzip -9, xz -9e, brotli -q11, PPMd o32,
             paq8px -8L / -8LT), and zstd -19 --long without a dictionary (Table 5 trains one on the same file after the first
             10 KB, which here would overlap the input); in-process ones median of 5, CLIs one run with process start
Every input is zipped (ratio = stored bytes / compressed bytes, zip time); the first --unzip inputs of each part are also
unzipped (round-trip check and unzip time). One result file per part and config,
data/benchmarks/results/long_bench/<part>__<config>.json, saved after each input (a requeued job resumes; --force reruns).
--size 1m: the same parts at 1 MB per input (sets enwik8_long-1m, pairlogs_long-1m), results in results/long_bench_1m/;
induction and chunk are not run there. classical --workers 8: up to 8 inputs at once, one process each; wall_s = part wall time.
Run: .venv/bin/python data/benchmarks/long_bench.py --part enwik8 --config baseline [--threads 8] [--unzip 1] [--size 1m]
"""
import argparse, json, os, platform, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/benchmarks"))
from datasets import minify, texts, unminify  # noqa: E402
from ilogs_research.minify import minify_exact  # noqa: E402

REPO = "HuggingFaceTB/SmolLM2-135M"
WINDOW = 8192
OUT = ROOT / "data/benchmarks/results/long_bench"
PARTS = {"enwik8": "enwik8-100k", "pairlogs": "pairlogs_long-100k"}
# --size: the input length of the benchmark; 1m: the same parts at 10x (enwik8: 1 MB slices from the same starts)
SIZES = {"100k": PARTS, "1m": {"enwik8": "enwik8_long-1m", "pairlogs": "pairlogs_long-1m"},
         # held-out types (v9 decisions; not in the fine-tuning mix): 1 MB and 4 MB per input
         "ho1m": {"code": "code_long-1m", "mongo": "mongo_long-1m"}, "ho4m": {"code": "code_long-4m", "mongo": "mongo_long-4m"}}
OUTS = {"100k": OUT, "1m": ROOT / "data/benchmarks/results/long_bench_1m"}
# configs not run at 1 MB: induction lookup and chunked zip were already slower than the one-forward zip at 100 KB
SKIP = {"1m": {"induction", "chunk"}}
CONFIGS = {"baseline": dict(parallel_zip=True), "induction": dict(induction_lookup=16), "chunk": dict(chunk=32),
           "sink": dict(parallel_zip=True, sink=4), "minify": dict(parallel_zip=True), "match": dict(parallel_zip=True, match=True),
           "shift": dict(parallel_zip=True, shift=True), "shift_sink": dict(parallel_zip=True, shift=True, sink=4),
           "shift_sink_k7": dict(parallel_zip=True, shift=True, sink=4, keep=7 * WINDOW // 8),
           "cpu_v1": dict(parallel_zip=True, shift=True, sink=4)}  # ilogs-cpu-v1 (research/compress/ilogs_research/versions.py): shift_sink + minify_exact
AUTO_MINIFY = {"cpu_v1"}  # configs that code ilogs_research.minify.minify_exact(raw): JSONL minified when exactly reversible, else raw


def inputs(part, size="100k"):
    """{name: stored bytes}: the part's set at the given size, each input cut back to its last whole line."""
    return {k: v[:v.rindex(b"\n") + 1] for k, v in texts(SIZES[size][part]).items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=PARTS, required=True)
    ap.add_argument("--config", choices=list(CONFIGS) + ["classical"], required=True)
    ap.add_argument("--threads", type=int, default=8); ap.add_argument("--unzip", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--size", choices=SIZES, default="100k", help="input length: 100k (default) or 1m (10x)")
    ap.add_argument("--workers", type=int, default=8, help="classical: inputs compressed at once, one process each")
    ap.add_argument("--outdir", help="result directory (default: the size's results/long_bench* directory)")
    ap.add_argument("--fill", action="store_true", help="classical: repeat inputs so at least --workers processes run at once (times averaged)")
    a = ap.parse_args()
    if a.config in SKIP.get(a.size, ()):
        raise SystemExit(f"{a.config} is not run at {a.size} (slower than the one-forward zip at 100 KB)")
    OUT = Path(a.outdir) if a.outdir else OUTS[a.size]
    if a.config == "minify" and a.part != "pairlogs":
        raise SystemExit("minify applies to the JSONL part only")
    out = OUT / f"{a.part}__{a.config}.json"
    res = json.loads(out.read_text()) if out.exists() and not a.force else {}
    if res.get("done"):
        print("skip", out.name); return
    if a.config == "classical":
        return run_classical(a.part, out, a.size, a.workers, a.fill)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ilogs import ArithmeticCoder
    torch.set_num_threads(a.threads)
    t = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.float32).eval()
    tok = AutoTokenizer.from_pretrained(REPO)
    coder = ArithmeticCoder(model, tok, window=WINDOW, **CONFIGS[a.config])
    coder.compress("warm-up " * 50)
    load_s = time.perf_counter() - t
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    res.update(part=a.part, set=SIZES[a.size][a.part], size=a.size, config=a.config, codec=dict(CONFIGS[a.config], window=WINDOW), model=REPO,
               threads=a.threads, load_s=load_s, cpu=cpu, host=platform.node(),
               slurm_jobs=sorted(set(res.get("slurm_jobs", [])) | {os.environ.get("SLURM_JOB_ID", "local")}))
    res.setdefault("files", {})
    OUT.mkdir(parents=True, exist_ok=True)
    for i, (name, raw) in enumerate(inputs(a.part, a.size).items()):
        if name in res["files"]:
            continue
        coded, mini = (minify(raw), True) if a.config == "minify" else minify_exact(raw) if a.config in AUTO_MINIFY else (raw, False)
        if a.config == "minify":
            assert unminify(coded) == raw, "unminify does not restore the stored bytes"
        text = coded.decode("utf-8")
        n_tok = len(tok(text, add_special_tokens=False)["input_ids"])
        t = time.perf_counter(); blob = coder.compress(text); zs = time.perf_counter() - t
        r = dict(bytes=len(raw), coded_bytes=len(coded), minified=mini, tokens=n_tok, zipped=len(blob), ratio=len(raw) / len(blob), zip_s=zs)
        if i < a.unzip:
            t = time.perf_counter(); back = coder.decompress(blob); r["unzip_s"] = time.perf_counter() - t
            r["roundtrip"] = back == text and (unminify(back.encode()) == raw if mini else True)
        res["files"][name] = r
        out.write_text(json.dumps(res, indent=1))
        print(time.strftime("%H:%M:%S"), out.name, name, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    f = res["files"].values()
    res.update(done=True, bytes=sum(x["bytes"] for x in f), zipped=sum(x["zipped"] for x in f))
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out.name, flush=True)


def _classical_one(raw):
    """All classical compressors on one input (in a worker process): {method: {bytes, zip_s, unzip_s, roundtrip}}."""
    import tempfile
    from timing import classical, cli
    # PPMd is left out: pyppmd's raw Ppmd8 stream fails to decode some 1 MB inputs ("Corrupted input data" on 3 of the 8 enwik8
    # slices, also with the length given), and its Ppmd7 decoder returns only part of the output per call and segfaults when
    # called again; no other PPMd is installed here. The 100 KB results (results/long_bench/) include Ppmd8, which round-tripped.
    r = {k: v for k, v in classical(Path("none.txt"), raw, skip=("PPMd o32",)).items() if v is not None}  # .txt: no zstd dictionary
    with tempfile.TemporaryDirectory() as d:
        # -T8: zstd may use the job's 8 cores (it splits only inputs of several MB into parallel jobs)
        r["zstd -19 --long"] = cli(lambda i, o: ["zstd", "-q", "-19", "--long=27", "-T8", "--no-check", str(i), "-o", str(o)],
                                   lambda o, b: ["zstd", "-q", "-d", "--long=27", str(o), "-o", str(b)], raw, ".zst", d)
    return r


def run_classical(part, out, size="100k", workers=1, fill=False):
    """Every classical compressor on every input of the part, zip and unzip timed, round trip checked: one result file.
    workers > 1: up to that many inputs are compressed at once, one process each (the job's cores; the in-process
    compressors and paq8px are single-threaded), and wall_s records the wall time of the whole part."""
    from concurrent.futures import ProcessPoolExecutor
    from timing import PAQ
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    res = dict(part=part, set=SIZES[size][part], size=size, config="classical", cpu=cpu, host=platform.node(), workers=workers,
               cores=len(os.sched_getaffinity(0)), slurm_jobs=[os.environ.get("SLURM_JOB_ID", "local")], files={})
    x = inputs(part, size)
    out.parent.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    reps = -(-workers // len(x)) if fill else 1  # fill: each input run reps times at once, so every worker is busy (as on a full GB)
    res.update(reps=reps)
    names = [n for _ in range(reps) for n in x]
    runs = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for name, r in zip(names, ex.map(_classical_one, [x[n] for n in names])):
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
    print("wrote", out.name, "wall", round(res["wall_s"]), "s, paq8px", PAQ, flush=True)


if __name__ == "__main__":
    main()
