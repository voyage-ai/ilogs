"""Nacrith (arXiv 2602.19626, Tacconelli 2026) as a Fig. 1 baseline on one H100, run with the official code.

Nacrith GPU (github.com/robtacconelli/Nacrith-GPU, Apache-2.0, cloned to /data20/chandan.singh/baselines/nacrith/src) codes
SmolLM2-135M's next-token distribution (F32 GGUF in llama.cpp, context 2,048 tokens, sliding by 512 via KV-cache shift) mixed
with an online token 4-gram (orders 1-4, interpolated, 64-bit context hash) by a log-weight context mixer (lr 0.5, LLM 0.85 at
the start, 100-token LLM-only warmup), plus an online log-space bias over the vocabulary (SGD lr 1e-3) on the LLM output; when
the 4-gram's entropy is below 1.5 bits the LLM forward is skipped and the 4-gram codes the token alone. Probabilities are
quantized to an integer CDF at 2^24 (floor 1 count) and coded by a 32-bit arithmetic coder. The input is cut at newlines into
up to 8 chunks, each coded by its own llama.cpp instance in its own thread on the same GPU (NC05 format). These are the CLI's
defaults (LZP model off, as in the paper); nothing is changed in the official code.

The GGUF is converted from HuggingFaceTB/SmolLM2-135M (safetensors) with llama.cpp's convert_hf_to_gguf.py --outtype f32, as the
README asks (the repo ships no weights); llama-cpp-python 0.3.38 is built with CUDA for sm_90.

Per file: zip = ParallelNeuralCompressor.compress (tokenize + coding), unzip = .decompress (decoding + detokenize); the round
trip is checked byte for byte. Loading the 8 llama.cpp instances is timed once as load_s (as for the other baselines' model load).
Inputs that are not valid UTF-8 would go through the official binary path (compress_bytes, NC06), as the CLI does.
Ratio = input bytes / archive bytes (NC05 header and chunk table included; the model is not charged, as no method's model is).
Run: /data20/chandan.singh/baselines/nacrith/venv/bin/python data/benchmarks/nacrith_bench.py --part enwik8 [--files N]
     [--max-bytes N] [--tag smoke]
Writes data/benchmarks/results/nacrith/<part>[_<tag>].json."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAC = Path("/data20/chandan.singh/baselines/nacrith")
GGUF = NAC / "smollm2-135m-f32.gguf"
OUT = ROOT / "data/benchmarks/results/nacrith"
sys.path.insert(0, str(ROOT / "data/benchmarks"))
from long_bench import inputs  # noqa: E402
sys.path.insert(0, str(NAC / "src"))


def gpu_name():
    r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", "0"], capture_output=True, text=True)
    return r.stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["enwik8", "pairlogs"], required=True)
    ap.add_argument("--files", type=int, default=0, help="first N files only (smoke test)")
    ap.add_argument("--max-bytes", type=int, default=0, help="cut each input to its first N bytes, at a newline (smoke test)")
    ap.add_argument("--workers", type=int, default=0, help="0 = the official auto count from free VRAM (8 on an H100)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--shard", default="", help="K/N: code every N-th input from the K-th (N processes on one GPU; merge with concurrent_merge.py)")
    a = ap.parse_args()
    from parallel import ParallelNeuralCompressor
    import numpy as np
    out = OUT / (f"{a.part}_{a.tag}.json" if a.tag else f"{a.part}.json")
    job = os.environ.get("SLURM_JOB_ID", "local")
    t = time.perf_counter()
    pc = ParallelNeuralCompressor(n_workers=a.workers, gguf_path=str(GGUF), verbose=False)  # CLI defaults otherwise
    load_s = time.perf_counter() - t
    files = inputs(a.part, "1m")
    names = sorted(files)[:a.files or None]
    if a.shard:  # audit tweak: several processes on one GPU, each on its own inputs (data/benchmarks/results/baseline_audit.md)
        k, n = map(int, a.shard.split("/")); names = names[k::n]
    git = lambda d: subprocess.run(["git", "-C", str(d), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    import llama_cpp
    res = dict(method="Nacrith GPU (official code, one GPU)", paper="arXiv 2602.19626", code=f"github.com/robtacconelli/Nacrith-GPU@{git(NAC / 'src')}",
               commit=git(ROOT), model="SmolLM2-135M, F32 GGUF in llama.cpp (llama-cpp-python " + llama_cpp.__version__ + ")",
               config="CLI defaults: 4-gram + mixer (lr 0.5) + adaptive head (lr 1e-3) + LLM skip at 1.5 bits, warmup 100, CDF 2^24, ctx 2048 slide 512",
               workers=pc.n_workers, hardware=gpu_name(), slurm_job=job, files={})
    if out.exists():  # resume after a preemption: keep the files already done (each record names its job)
        old = json.loads(out.read_text())
        res["files"], res["load_s_jobs"] = old["files"], old.get("load_s_jobs", {})
    res.setdefault("load_s_jobs", {})[job] = load_s
    for name in names:
        if name in res["files"]:
            continue
        data = files[name]
        if a.max_bytes:
            data = data[:data.rindex(b"\n", 0, a.max_bytes) + 1]
        try:
            text, binary = data.decode("utf-8"), False
        except UnicodeDecodeError:
            text, binary = None, True
        t0 = time.time(); t = time.perf_counter()
        arc = pc.compress_bytes(data) if binary else pc.compress(text)
        zip_s = time.perf_counter() - t
        t = time.perf_counter()
        dec = pc.decompress(arc)
        unzip_s = time.perf_counter() - t
        dec = dec.encode("utf-8") if isinstance(dec, str) else dec
        ntok = sum(len(pc._tokenizer.encode(c)) for c in [text]) if not binary else None
        res["files"][name] = dict(bytes=len(data), tokens=ntok, size=len(arc), ratio=len(data) / len(arc), zip_s=zip_s, unzip_s=unzip_s,
                                  binary=binary, roundtrip=dec == data, slurm_job=job, gpu=res["hardware"], t0=t0, t1=time.time())
        OUT.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(res, done=False), indent=1))
        print(name, res["files"][name], flush=True)
    fs = [res["files"][n] for n in names]
    if a.shard:
        res["shard"] = a.shard
    nb = sum(f["bytes"] for f in fs)
    res["load_s"] = float(np.median(list(res["load_s_jobs"].values())))
    res["slurm_job"] = sorted({f["slurm_job"] for f in fs})
    res["ratio_gm"] = float(np.exp(np.mean([np.log(f["ratio"]) for f in fs])))
    res["zip_s_per_MB"] = sum(f["zip_s"] for f in fs) / nb * 1e6
    res["unzip_s_per_MB"] = sum(f["unzip_s"] for f in fs) / nb * 1e6
    res["zip_s_per_GB"] = res["load_s"] + sum(f["zip_s"] for f in fs) / nb * 1e9
    res["unzip_s_per_GB"] = res["load_s"] + sum(f["unzip_s"] for f in fs) / nb * 1e9
    res["roundtrip"] = all(f["roundtrip"] for f in fs)
    if all(f["tokens"] for f in fs):
        res["tok_per_s_zip"] = sum(f["tokens"] for f in fs) / sum(f["zip_s"] for f in fs)
    res["done"] = len(fs) == len(files) and not a.max_bytes
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "files"}, indent=1))


if __name__ == "__main__":
    main()
