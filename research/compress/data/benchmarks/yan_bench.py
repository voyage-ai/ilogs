"""Yan et al. 2026 (arXiv 2611.05871, "The Invocation Bottleneck in LLM-Based Lossless Compression") as a baseline on one H100,
run with the authors' code (github.com/Angie-Yan/LLM-based-Data-Compression, no licence file: cloned and run unmodified from
/data20/chandan.singh/baselines/yan/src, never copied into this repo).

Configuration: the paper's lossless operating point with the best ratio, "MSMC + AC (n=1)" = their GPU-resident pipeline with
arithmetic coding and no prediction heads (Table 1 / Table 3 "Our pipeline, AC"): Qwen/Qwen2.5-0.5B-Instruct in FP16, eager
attention with their batch-invariant Triton attention and fixed-tile linear kernels (--batch_invariant_attention
--batch_invariant_linear, the README's COMMON flags), B = 256 streams, context 1024 truncated to the last 512 KV entries, T = 2^24,
teacher-forced encode over 8 rounds per call, one backbone call per token on decode. The n > 1 rows need domain heads trained
for 3.5-17 GPU-h on in-domain text and give up ratio (bpb 0.88 -> 1.2-1.8 on their Wiki), so they are not run. n = 1 never
touches a head; their loader still wants a heads directory, so an empty one (num_heads 0, no weights) is written.

Per file: zip = MedusaACEncoder.encode_file (read, tokenize, GPU coding, CPU AC thread, file write); unzip =
MedusaACDecoder.decode_file (parse, decoding, detokenize, file write); the round trip is checked byte for byte here and by their
own verify(). load_s = model load + one 100 KB warm-up zip and unzip (Triton compile), once per job. Archive = their file (JSON header + per-stream AC payloads + raw tail).
Run: /data20/chandan.singh/baselines/yan/venv/bin/python data/benchmarks/yan_bench.py --part enwik8 [--files N] [--tag t]
Writes data/benchmarks/results/yan/<part>.json (records in /data20/chandan.singh/runs/llm_baselines/yan/)."""
import argparse, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_baselines as LB  # noqa: E402

SRC = Path("/data20/chandan.singh/baselines/yan/src")
MODEL = "/data20/chandan.singh/models/Qwen2.5-0.5B-Instruct"
METHOD = "yan"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=LB.SETS, required=True)
    ap.add_argument("--files", type=int, default=0)
    ap.add_argument("--max-bytes", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--model", default=MODEL, help="local model dir (default: the paper's Qwen2.5-0.5B-Instruct)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    sys.path.insert(0, str(SRC / "Compression"))
    import torch
    import MSMC_AC as M
    from transformers import AutoModelForCausalLM

    args = argparse.Namespace(model_name=a.model, lora_path="", dtype="fp16", batch_size=a.batch_size, context_length=1024,
                              window_length=512, round_size=1, total_bits=24, kv_sink=0, encode_rounds_per_batch=8,
                              attn_implementation="eager", batch_invariant_attention=True, fixed_tile_attention=False,
                              batch_invariant_linear=True, profile=False)
    work = LB.RUNS / METHOD / "work" / LB.job_id()
    heads_dir = work / "heads_n1"
    heads_dir.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    M.MC.KV_SINK = 0
    device, dtype = "cuda", M.DTYPE_MAP["fp16"]
    M.apply_precision_guards()
    M.register_attention_patch(M.fp32_batch_invariant_attention_forward, "batch_invariant_attention")
    tok = M.load_tokenizer(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype, device_map=device, attn_implementation="eager").eval()
    cfg = model.config
    (heads_dir / "medusa_config.json").write_text(json.dumps(dict(hidden_size=cfg.hidden_size, vocab_size=cfg.vocab_size, num_heads=0,
                                                                  head_offset_start=2)))
    torch.save({}, heads_dir / "medusa_heads.pt")
    heads = M.MedusaHeadCollection.load(str(heads_dir), device, dtype=dtype).eval()
    files = LB.load_set(a.part)
    names = list(files)[:a.files or None]
    gpu = LB.gpu_name()
    with M.batch_invariant_linear_mode():
        # warm-up (charged to load_s): one 100 KB zip + unzip compiles their Triton kernels once per process
        w = next(iter(files.values()))[:100000].decode("utf-8", "ignore").encode("utf-8")
        (work / "warm").write_bytes(w)
        M.MedusaACEncoder(model, heads, tok, device, args).encode_file(str(work / "warm"), str(work / "warm.yan"))
        M.MedusaACDecoder(model, heads, tok, device, args).decode_file(str(work / "warm.yan"), str(work / "warm.out"))
        torch.cuda.synchronize()
        load_s = time.perf_counter() - t
        LB.save_load(METHOD, a.part, load_s, a.tag)
        for name in names:
            if LB.done(METHOD, a.part, name, a.tag):
                continue
            data = files[name]
            if a.max_bytes:
                data = data[:data.rindex(b"\n", 0, a.max_bytes) + 1]
            src, arc, dec = work / name, work / (name + ".yan"), work / (name + ".out")
            src.write_bytes(data)
            torch.cuda.synchronize()
            with LB.Timer() as tz:
                ref = M.MedusaACEncoder(model, heads, tok, device, args).encode_file(str(src), str(arc))
                torch.cuda.synchronize()
            with LB.Timer() as tu:
                out_tokens = M.MedusaACDecoder(model, heads, tok, device, args).decode_file(str(arc), str(dec))
                torch.cuda.synchronize()
            ok = dec.read_bytes() == data
            their_ok = M.verify(tok, str(src), str(dec), out_tokens, ref)
            size = arc.stat().st_size
            LB.record(METHOD, a.part, name, dict(mode="exact", bytes=len(data), tokens=len(ref), size=size, ratio=len(data) / size,
                                                 zip_s=tz.s, unzip_s=tu.s, roundtrip=bool(ok and their_ok), slurm_job=LB.job_id(),
                                                 gpu=gpu, peak_gpu_gb=torch.cuda.max_memory_reserved() / 1e9), a.tag)
            for p in (src, arc, dec):
                p.unlink()
    meta = dict(method="Yan et al. 2026, MSMC + AC (n=1): GPU-resident AC pipeline, batch-invariant kernels (authors' code, one GPU)",
                paper="arXiv 2611.05871", code=f"github.com/Angie-Yan/LLM-based-Data-Compression@{LB.git_head(SRC)} (no licence file; run unmodified)",
                commit=LB.git_head(LB.ROOT), model=("Qwen/Qwen2.5-0.5B-Instruct, FP16 (paper's model)" if a.model == MODEL else f"{Path(a.model).name}, FP16"),
                config=f"round_size 1 (no heads), B {a.batch_size}, ctx 1024 -> keep 512, T 2^24, encode 8 rounds/call, eager attention "
                       "+ batch_invariant_attention + batch_invariant_linear",
                hardware=gpu, torch=torch.__version__)
    if not a.max_bytes:
        LB.merge(METHOD, a.part, meta, a.tag)


if __name__ == "__main__":
    main()
