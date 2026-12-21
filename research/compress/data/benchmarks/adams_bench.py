"""Adams et al. 2026 (arXiv 2610.17586, "High-Throughput LLM-Based Compression and What It Takes", VLDB ADMS) as a baseline on
one H100, run with the authors' code: github.com/utndatasystems/compression-economics (MIT), branch tensorrtv3 (the branch with
the paper's vLLM / TensorRT-LLM paths and the O1-O3 optimizations; main has none of them), cloned and run unmodified from
/data20/chandan.singh/baselines/adams/src.

Configuration: the paper's fastest engine and its default operating point (Sec. 4, Tables 2-5): Transformers engine with KV
cache, Qwen/Qwen2.5-0.5B (dtype "auto" = bf16 as their code loads it), batch 256 contiguous rows, context 256 with 100 retained
tokens when the context is full, global vocabulary mask (bitmap stored), "+ O2 + O3": --encoding AC_TARGET_INTERVAL
--encode_backend numba_packed --pipeline_encoding (on the Transformers engine their code has no interval-capture hook, so this
runs the multistream pipelined coder; the paper reports the same speed for O2+O3 and O3 there). vLLM and TensorRT-LLM were
1.85-2.2x faster than their own baselines but 2.7-5x slower than Transformers + O3 in the paper's Table 2, so they are not run.

Adjustments: torch's cuDNN SDPA backend is disabled (torch.backends.cuda.enable_cudnn_sdp(False), set in this wrapper; torch
then uses its flash / memory-efficient kernels). With it on (torch 2.15's default choice here), every file failed the round trip:
the decoder's tokens diverged from the encoder's at about step 130 of each row, with or without context truncation (first run, kept
as <set>_cudnnsdp.json). The input is passed as text_input (their CLI reads files in text mode, which would turn \r\n into \n) and
first_n_tokens = None (their CLI default 10001 truncates the input); nothing in their code is changed.
Per file: zip = run_global_mask_compression + save_global_mask_file; unzip = load_global_mask_file + run_global_mask_decompression
(+ UTF-8 encode). Their functions load the model on every call; that load is timed by wrapping their get_token_predictor and
subtracted (zip_s / unzip_s exclude it). load_s = one warm-up compression of 200 KB per job (model load + numba JIT compile),
as the other baselines' load_s includes a warm-up. Round trip checked byte for byte.
Archive = their .bin file (JSON header + row seeds + AC streams + vocabulary bitmap).
Run: /data20/chandan.singh/baselines/adams/venv/bin/python data/benchmarks/adams_bench.py --part enwik8 [--files N] [--tag t]
Writes data/benchmarks/results/adams/<part>.json (records in /data20/chandan.singh/runs/llm_baselines/adams/)."""
import argparse, copy, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_baselines as LB  # noqa: E402

SRC = Path("/data20/chandan.singh/baselines/adams/src")
MODEL = "/data20/chandan.singh/models/Qwen2.5-0.5B"
METHOD = "adams"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=LB.SETS, required=True)
    ap.add_argument("--files", type=int, default=0)
    ap.add_argument("--max-bytes", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--context", type=int, default=256)
    ap.add_argument("--retain", type=int, default=100)
    ap.add_argument("--cudnn-sdp", action="store_true", help="leave torch's cuDNN SDPA backend on (default off: not exact)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    files = LB.load_set(a.part)  # before chdir / sys.path changes
    gpu = LB.gpu_name()
    sys.path.insert(0, str(SRC))
    os.chdir(SRC)  # their get_main_args reads ./models.json
    import torch
    if not a.cudnn_sdp:  # torch picks cuDNN attention by default here; it broke every round trip past ~128 cached tokens
        torch.backends.cuda.enable_cudnn_sdp(False)
    import src.global_mask_compressor as G
    from src.config import get_main_args
    from src.utils import save_global_mask_file, load_global_mask_file
    sys.argv = ["main.py", "--mode", "compress", "--model_name", "Qwen/Qwen2.5-0.5B", "--engine", "transformer",
                "--encoding", "AC_TARGET_INTERVAL", "--encode_backend", "numba_packed", "--pipeline_encoding",
                "--batch_size", str(a.batch_size), "--context_length", str(a.context), "--retain_tokens", str(a.retain),
                "--use_kv_cache", "--reduce_tokens"]
    base = get_main_args()
    base.model_name, base.first_n_tokens, base.input_path = MODEL, None, None
    work = LB.RUNS / METHOD / "work" / LB.job_id()
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)  # their HF cache_dir is ./.cache (unused: the model is a local path)

    loads = []
    orig = G.get_token_predictor

    def timed_predictor(*args, **kw):
        t = time.perf_counter()
        p = orig(*args, **kw)
        torch.cuda.synchronize()
        loads.append(time.perf_counter() - t)
        return p
    G.get_token_predictor = timed_predictor

    # warm-up (not timed per file): compiles their numba coder kernels once per process; charged to load_s
    t = time.perf_counter()
    w = copy.deepcopy(base)
    w.text_input = next(iter(files.values()))[:200000].decode("utf-8", "ignore")
    G.run_global_mask_compression(w)
    warm_s = time.perf_counter() - t

    names = list(files)[:a.files or None]
    for name in names:
        if LB.done(METHOD, a.part, name, a.tag):
            continue
        data = files[name]
        if a.max_bytes:
            data = data[:data.rindex(b"\n", 0, a.max_bytes) + 1]
        arc = work / (name + ".bin")
        args = copy.deepcopy(base)
        args.text_input = data.decode("utf-8")
        loads.clear()
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = G.run_global_mask_compression(args)
        first_token, bit_string, bitmask_data, comp_stats, args = out[:5]
        args.input_path, args.output_path = name, str(arc)
        save_global_mask_file(args, first_token=first_token, bit_string=bit_string, bitmask_data=bitmask_data)
        zip_wall = time.perf_counter() - t
        zip_load = sum(loads)
        ntok = args.first_n_tokens
        loads.clear()
        dargs = copy.deepcopy(base)
        dargs.mode, dargs.input_path, dargs.output_path, dargs.spec_k = "decompress", str(arc), str(work / (name + ".out")), None
        torch.cuda.synchronize()
        t = time.perf_counter()
        dargs, ft, bs, bm = load_global_mask_file(dargs)
        dargs.spec_k = None
        _, text, dstats = G.run_global_mask_decompression(args=dargs, first_tokens=ft, bit_string=bs, bitmap=bm)
        dec = text.encode("utf-8")
        unzip_wall = time.perf_counter() - t
        unzip_load = sum(loads)
        size = arc.stat().st_size
        LB.save_load(METHOD, a.part, warm_s, a.tag)
        LB.record(METHOD, a.part, name, dict(mode="exact", bytes=len(data), tokens=ntok, size=size, ratio=len(data) / size,
                                             zip_s=zip_wall - zip_load, unzip_s=unzip_wall - unzip_load, zip_wall_s=zip_wall,
                                             unzip_wall_s=unzip_wall, model_load_s=[zip_load, unzip_load], roundtrip=dec == data,
                                             their_comp_time_s=comp_stats.get("compression_time"),
                                             their_decomp_time_s=dstats.get("decompression_time_sec"),
                                             slurm_job=LB.job_id(), gpu=gpu, peak_gpu_gb=torch.cuda.max_memory_reserved() / 1e9), a.tag)
        arc.unlink()
    meta = dict(method="Adams et al. 2026, Transformers engine + O2 + O3 (multistream pipelined numba AC, target-interval encoding; authors' code, one GPU)",
                paper="arXiv 2610.17586", code=f"github.com/utndatasystems/compression-economics@{LB.git_head(SRC)} (branch tensorrtv3, MIT)",
                commit=LB.git_head(LB.ROOT), model="Qwen/Qwen2.5-0.5B, bf16 (dtype auto; paper's model)",
                config=f"engine transformer + KV cache, batch {a.batch_size}, context {a.context} retain {a.retain}, global vocab mask, "
                       "AC_TARGET_INTERVAL, numba_packed, pipeline_encoding" + ("" if a.cudnn_sdp else "; torch cuDNN SDPA backend disabled"),
                hardware=gpu, torch=torch.__version__)
    if not a.max_bytes:
        LB.merge(METHOD, a.part, meta, a.tag)


if __name__ == "__main__":
    main()
