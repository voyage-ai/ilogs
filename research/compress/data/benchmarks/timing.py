"""Compression (zip) and decompression (unzip) wall time for every Table 1 method of report 01, on the same inputs.

Inputs come per dataset from data/benchmarks/datasets.py (sets loghub-10k, swe_chat-10k, pairlogs-10k: the first 10,000 bytes of
each sample file), and each set is written to its own file, data/benchmarks/results/timing/<set>.json; a set whose file exists
is skipped (--force reruns it), so adding a dataset runs only that dataset. For each file and method: compressed size, zip seconds, unzip seconds and a
round-trip check. In-process compressors (gzip, xz, brotli, PPMd) report the median of 5 runs; command-line ones (zstd, paq8px)
and the ilogs coders one run, process start included for the CLIs. ilogs times exclude model loading (recorded separately)
and follow one warm-up compress; they run with parallel_zip=True (zip: one forward per context window with the shape-invariant
kernels of ilogs/cpu/invariant; unzip: sequential decoding), one stream, CPU, torch threads = --threads.
--set fastzip times only ilogs on the same inputs: sequential, induction lookup K=16 and fast zip (chunk=16/32/64,
ilogs/cpu/parallel.py) for GPT-2 and SmolLM2-135M, and also counts model forwards per zip and unzip.
Preemption: results are checkpointed to OUT.partial.json after every run; a requeued slurm job (same job id) resumes from
it, so every result still comes from one job (env.hosts lists the nodes it ran on). A checkpoint of another job is ignored.
Usage: .venv/bin/python data/benchmarks/timing.py [--data loghub-10k swe_chat-10k ...] [--force] [--only classical|llm]
       [--set table1|fastzip] [--threads 4] [--files NAME ...] [--llm GPT-2 ...] [--outdir DIR]   (--set fastzip: Loghub only, written to --out)
Per-MB estimates for report 01 Table 6 use two more runs (slurm_scripts/il01_timing.sbatch with ONLY / OUTDIR / FILES):
  classical on the whole sample files, --only classical --data loghub-full swe_chat-full pairlogs-full --outdir results/timing_full
  (times only: the zstd dictionary is trained on bytes after the first 10,000, which are part of these inputs), and
  the LLMs past their context window, --only llm on one 100 KB input per dataset --outdir results/timing_long.
"""
import argparse, gzip, json, lzma, os, platform, statistics, subprocess, sys, tempfile, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets import N10K, SETS_10K, paths, texts  # noqa: E402

N = N10K  # the benchmarked prefix; zstd's dictionary is trained on the bytes after it
PAQ = os.environ.get("PAQ8PX", "/data20/chandan.singh/tools/paq8px/build/paq8px")  # v217, built from hxim/paq8px
GPT2, SMOL = "openai-community/gpt2", "HuggingFaceTB/SmolLM2-135M"
QWEN = "Qwen/Qwen3-0.6B"
LLM = [("GPT-2", GPT2, dict(parallel_zip=True)), ("GPT-2 + match", GPT2, dict(parallel_zip=True, match=True)),
       ("SmolLM2-135M", SMOL, dict(parallel_zip=True)), ("SmolLM2-135M + match", SMOL, dict(parallel_zip=True, match=True)),
       ("Qwen3-0.6B", QWEN, dict(parallel_zip=True))]
FASTZIP = [(f"{name} {label}", repo, kw) for name, repo in (("GPT-2", GPT2), ("SmolLM2-135M", SMOL))
           for label, kw in (("sequential", {}), ("induction lookup K=16", dict(induction_lookup=16)), ("chunk=16", dict(chunk=16)),
                             ("chunk=32", dict(chunk=32)), ("chunk=64", dict(chunk=64)))]


def files(set_id, only=None):
    t = texts(set_id)
    return [(f, t[f.name]) for f in paths(set_id) if not only or f.name in only]


def timed(fn, reps):
    ts, out = [], None
    for _ in range(reps):
        t = time.perf_counter(); out = fn(); ts.append(time.perf_counter() - t)
    return out, statistics.median(ts)


def inproc(comp, decomp, raw, reps=5):
    data, tz = timed(lambda: comp(raw), reps)
    back, tu = timed(lambda: decomp(data), reps)
    return {"bytes": len(data), "zip_s": tz, "unzip_s": tu, "roundtrip": back == raw}


def cli(comp, decomp, raw, suffix, d):
    """comp(src, out) / decomp(out, dst) return argv; times include process start."""
    src, out, dst = Path(d, "in.txt"), Path(d, "out" + suffix), Path(d, "back.txt")
    for p in (out, dst):
        p.unlink(missing_ok=True)
    src.write_bytes(raw)
    t = time.perf_counter(); subprocess.run(comp(src, out), cwd=d, check=True, capture_output=True); tz = time.perf_counter() - t
    t = time.perf_counter(); subprocess.run(decomp(out, dst), cwd=d, check=True, capture_output=True); tu = time.perf_counter() - t
    return {"bytes": out.stat().st_size, "zip_s": tz, "unzip_s": tu, "roundtrip": dst.read_bytes() == raw}


def zstd_dict(f, d):
    """16 KB dictionary trained on the same log after the benchmarked prefix (as data/benchmarks/classical.py); not timed."""
    if f.suffix not in (".log", ".jsonl", ".xml"):
        return None
    held = f.read_bytes()[N:]
    if len(held) < 8000:
        return None
    lines = held.splitlines(keepends=True)
    step = 1 if f.suffix == ".jsonl" else 20  # chat lines are long: one line per training sample
    paths = []
    for i in range(0, len(lines), step):
        p = Path(d, f"s{i}"); p.write_bytes(b"".join(lines[i:i + step])); paths.append(str(p))
    dic = Path(d, "dict")
    try:
        subprocess.run(["zstd", "-q", "--train", *paths, "-o", str(dic), "--maxdict=16384"], check=True, capture_output=True)
    except subprocess.CalledProcessError:
        return None  # too little held-out text to train a dictionary
    return dic


def classical(f, raw, skip=()):
    """skip: method names not to run (long_bench.py replaces "PPMd o32" at 1 MB, where this Ppmd8 stream fails to decode)."""
    import brotli, pyppmd
    fns = {"gzip -9": (lambda x: gzip.compress(x, 9, mtime=0), gzip.decompress),
           "xz -9e": (lambda x: lzma.compress(x, preset=9 | lzma.PRESET_EXTREME), lzma.decompress),
           "brotli -q11": (lambda x: brotli.compress(x, quality=11, lgwin=24), brotli.decompress),
           "PPMd o32": (lambda x: pyppmd.compress(x, max_order=32, mem_size=192 << 20),
                        lambda x: pyppmd.decompress(x, max_order=32, mem_size=192 << 20))}
    r = {k: inproc(c, d, raw) for k, (c, d) in fns.items() if k not in skip}
    with tempfile.TemporaryDirectory() as d:
        dic = zstd_dict(f, d)
        r["zstd -19 + dict"] = None if dic is None else cli(
            lambda i, o: ["zstd", "-q", "-19", "--no-check", "-D", str(dic), str(i), "-o", str(o)],
            lambda o, b: ["zstd", "-q", "-d", "-D", str(dic), str(o), "-o", str(b)], raw, ".zst", d)
        for flags in ("-8L", "-8LT"):
            r[f"paq8px {flags}"] = cli(lambda i, o: [PAQ, flags, str(i), str(o)],
                                       lambda o, b: [PAQ, "-d", str(o), str(b)], raw, ".paq8px217", d)
    return r


class Ckpt:
    """Per-job checkpoint: {slurm_job, hosts, load, rows: {file: row}}."""
    def __init__(self, out):
        self.path, job = Path(out).with_suffix(".partial.json"), os.environ.get("SLURM_JOB_ID")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        st = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.st = st if st.get("slurm_job") == job and job else {"slurm_job": job, "hosts": [], "load": {}, "rows": {}}
        if platform.node() not in self.st["hosts"]:
            self.st["hosts"].append(platform.node())
        if self.st["rows"]:
            print("resuming from", self.path, "with", sum(len(r) for r in self.st["rows"].values()), "results", flush=True)

    def save(self):
        self.path.write_text(json.dumps(self.st))


def llm(rows, threads, methods=LLM, ck=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ilogs import ArithmeticCoder
    torch.set_num_threads(threads)
    load = {}
    for name, repo, kw in methods:
        if all(name in row for _, _, row in rows):
            load[name] = ck.st["load"].get(name) if ck else None
            continue
        t = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()
        coder = ArithmeticCoder(model, AutoTokenizer.from_pretrained(repo), **kw)
        coder.compress("warm-up line 1\nwarm-up line 2\n")
        load[name] = time.perf_counter() - t
        if ck:
            ck.st["load"][name] = load[name]
        calls = [0]
        model.register_forward_hook(lambda *_: calls.__setitem__(0, calls[0] + 1))
        for f, raw, row in rows:
            if name in row:
                continue
            text = raw.decode()
            calls[0] = 0; t = time.perf_counter(); data = coder.compress(text); tz = time.perf_counter() - t; fz = calls[0]
            calls[0] = 0; t = time.perf_counter(); ok = coder.decompress(data) == text; tu = time.perf_counter() - t; fu = calls[0]
            row[name] = {"bytes": len(data), "zip_s": tz, "unzip_s": tu, "roundtrip": ok, "zip_forwards": fz,
                         "unzip_forwards": fu, "tokens": len(coder.tokenizer.encode(text, add_special_tokens=False))}
            print(name, f.name, row[name], flush=True)
            if ck:
                ck.save()
    return load


def run_set(set_id, out, a):
    ck = Ckpt(out)
    rows = [(f, raw, ck.st["rows"].setdefault(f.name, {})) for f, raw in files(set_id, a.files)]
    if a.only != "llm":
        for f, raw, row in rows:
            if "gzip -9" in row:
                continue
            row.update(classical(f, raw)); print(f.name, json.dumps(row), flush=True); ck.save()
    methods = FASTZIP if a.set == "fastzip" else [m for m in LLM if not a.llm or m[0] in a.llm]
    load = llm(rows, a.threads, methods, ck) if a.only != "classical" else {}
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    res = {"data": set_id,
           "env": {"host": platform.node(), "cpu": cpu, "cores_allowed": len(os.sched_getaffinity(0)), "torch_threads": a.threads, "hosts": ck.st["hosts"],
                   "slurm_job": os.environ.get("SLURM_JOB_ID"), "set": a.set, "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
           "llm_load_s": load, "rows": [{"file": f.name, "bytes": len(raw), **row} for f, raw, row in rows]}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    ck.path.unlink(missing_ok=True)
    bad = [(r["file"], k) for r in res["rows"] for k, v in r.items() if isinstance(v, dict) and not v["roundtrip"]]
    print("wrote", out, "round-trip failures:", bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["classical", "llm"]); ap.add_argument("--set", choices=["table1", "fastzip"], default="table1"); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--data", nargs="+", default=SETS_10K, help="set ids from data/benchmarks/datasets.py")
    ap.add_argument("--force", action="store_true", help="rerun sets whose result file exists")
    ap.add_argument("--outdir", default="data/benchmarks/results/timing")
    ap.add_argument("--files", nargs="+", help="time only these file names of each set")
    ap.add_argument("--llm", nargs="+", help="run only these ilogs methods (names as in LLM, e.g. GPT-2)")
    ap.add_argument("--out", default="data/benchmarks/results/chunked/timing.json", help="output of --set fastzip")
    a = ap.parse_args()
    if a.set == "fastzip":
        a.only = "llm"
        return run_set("loghub-10k", a.out, a)
    for s in a.data:
        out = Path(a.outdir) / f"{s}.json"
        if out.exists() and not a.force:
            print("skip", s, "(", out, "exists; --force reruns it)"); continue
        run_set(s, out, a)


if __name__ == "__main__":
    main()
