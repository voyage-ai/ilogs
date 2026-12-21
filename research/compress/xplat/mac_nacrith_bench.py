"""Nacrith (arXiv 2602.19626) on the Mac (Apple M5 Max, Metal), the Mac twin of data/benchmarks/nacrith_bench.py.

Official code (github.com/robtacconelli/Nacrith-GPU @ ff29c42, copied unmodified to ~/ilogs-xplat/baselines/nacrith/src), the same
SmolLM2-135M F32 GGUF as the H100 run, llama-cpp-python 0.3.38 (as on Linux) built with GGML_METAL=on, all layers on the GPU
(the code's n_gpu_layers=-1). CLI defaults otherwise. --workers 8 = the 8 llama.cpp instances the H100 run used (its auto count
reads nvidia-smi, which the Mac lacks).
Per file: zip = ParallelNeuralCompressor.compress, unzip = .decompress, round trip checked byte for byte. load_s = loading the
instances. Schema as llm_baselines.merge (ratio_gm, *_per_MB, *_per_GB, roundtrip, files{...}) plus ratio, platform, hardware.
Run (Mac): baselines/nacrith/venv/bin/python mac_nacrith_bench.py --part enwik8 [--max-bytes N --tag smoke]
Writes results/mac_baselines/nacrith/<part>[_<tag>].json."""
import argparse, json, platform, subprocess, sys, time
from pathlib import Path

HOME = Path.home() / "ilogs-xplat"
NAC = HOME / "baselines/nacrith"
INP = HOME / "macinputs/lb1m"
OUT = Path(__file__).resolve().parent / "results/mac_baselines/nacrith"
sys.path.insert(0, str(NAC / "src"))


def main():
    import numpy as np
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["enwik8", "pairlogs"], required=True)
    ap.add_argument("--files", type=int, default=0)
    ap.add_argument("--max-bytes", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    from parallel import ParallelNeuralCompressor
    import llama_cpp
    out = OUT / (f"{a.part}_{a.tag}.json" if a.tag else f"{a.part}.json")
    t = time.perf_counter()
    pc = ParallelNeuralCompressor(n_workers=a.workers, gguf_path=str(NAC / "smollm2-135m-f32.gguf"), verbose=False)
    load_s = time.perf_counter() - t
    files = {p.name: p.read_bytes() for p in sorted((INP / a.part).iterdir()) if not p.name.startswith(".")}
    names = sorted(files)[:a.files or None]
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    res = dict(method="Nacrith GPU (official code, one GPU)", paper="arXiv 2602.19626", code="github.com/robtacconelli/Nacrith-GPU@ff29c42",
               model=f"SmolLM2-135M, F32 GGUF in llama.cpp (llama-cpp-python {llama_cpp.__version__}, Metal)",
               config="CLI defaults: 4-gram + mixer (lr 0.5) + adaptive head (lr 1e-3) + LLM skip at 1.5 bits, warmup 100, CDF 2^24, ctx 2048 slide 512",
               workers=pc.n_workers, hardware=f"{chip} GPU (Metal), {pc.n_workers} llama.cpp instances, macOS {platform.mac_ver()[0]}",
               platform="mac", decode_path_only=False, files={})
    if out.exists():
        res["files"] = json.loads(out.read_text())["files"]
    res["load_s"] = load_s
    OUT.mkdir(parents=True, exist_ok=True)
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
        t = time.perf_counter()
        arc = pc.compress_bytes(data) if binary else pc.compress(text)
        zip_s = time.perf_counter() - t
        t = time.perf_counter()
        dec = pc.decompress(arc)
        unzip_s = time.perf_counter() - t
        dec = dec.encode("utf-8") if isinstance(dec, str) else dec
        ntok = len(pc._tokenizer.encode(text)) if not binary else None
        res["files"][name] = dict(mode="exact", bytes=len(data), tokens=ntok, size=len(arc), ratio=len(data) / len(arc), zip_s=zip_s,
                                  unzip_s=unzip_s, binary=binary, roundtrip=dec == data, host=platform.node())
        out.write_text(json.dumps(dict(res, done=False), indent=1))
        print(name, {k: res["files"][name][k] for k in ("ratio", "zip_s", "unzip_s", "roundtrip")}, flush=True)
    fs = [res["files"][n] for n in names]
    nb = sum(f["bytes"] for f in fs)
    res["ratio_gm"] = res["ratio"] = float(np.exp(np.mean([np.log(f["ratio"]) for f in fs])))
    res["ratio_pooled"] = nb / sum(f["size"] for f in fs)
    res["n_files"], res["n_files_set"] = len(fs), len(files)
    ex = [f for f in fs if f["roundtrip"]]
    res["n_exact"] = len(ex)
    res["ratio_from"] = "all files" if len(fs) == len(files) else f"subset: {len(fs)} of {len(files)} files"
    res["zip_s_per_MB"] = sum(f["zip_s"] for f in fs) / nb * 1e6
    res["unzip_s_per_MB"] = sum(f["unzip_s"] for f in fs) / nb * 1e6
    res["zip_s_per_GB"] = load_s + sum(f["zip_s"] for f in fs) / nb * 1e9
    res["unzip_s_per_GB"] = load_s + sum(f["unzip_s"] for f in fs) / nb * 1e9
    res["roundtrip"] = len(ex) == len(fs)
    if all(f["tokens"] for f in fs):
        res["tok_per_s_zip"] = sum(f["tokens"] for f in fs) / sum(f["zip_s"] for f in fs)
        res["tok_per_s_unzip"] = sum(f["tokens"] for f in fs) / sum(f["unzip_s"] for f in fs)
    res["done"] = len(fs) == len(files) and not a.max_bytes
    out.write_text(json.dumps(res, indent=1))
    print("MAC_NAC_DONE", json.dumps({k: v for k, v in res.items() if k != "files"})[:500], flush=True)


if __name__ == "__main__":
    main()
