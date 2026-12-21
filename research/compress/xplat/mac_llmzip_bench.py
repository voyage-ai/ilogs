"""LLMZip on the Mac (Apple M5 Max, PyTorch MPS): the Mac twin of data/benchmarks/llmzip_bench.py. The authors' code (@ 39b4b7a)
is copied unmodified; Mac changes, all in this wrapper: torch.distributed on gloo (world size 1) + fairscale model parallel 1
instead of their NCCL setup_model_parallel; their load() redone with the same steps but the fp16 model built on the CPU, loaded
and moved to "mps" (their torch.cuda.HalfTensor default); Tensor.cuda / Module.cuda mapped to .to("mps") for their .cuda()
calls; torch.mps.synchronize; Mac inputs / results (mac_lb). --prefix-bytes codes each file's first N bytes (cut at a newline).
Linux docstring follows.
LLMZip (Valmeekam et al. 2023, arXiv 2306.04050) as a baseline on one H100, run with the authors' code:
github.com/vcskaushik/LLMzip (GPL-3.0), cloned and run unmodified from /data20/chandan.singh/baselines/llmzip/src.

Method (their llama/LLMzip.py): LLaMA-7B in fp16 (Meta's original model code, no KV-cache reuse across steps) predicts every
token from a sliding window of the previous win_len = 511 tokens (the first 511 tokens from a growing prefix after BOS); the
next-token softmax is turned into counts p * 1e7 + 1 and coded by a 32-bit arithmetic coder (DeepZip's port of Nayuki's coder,
pure Python), one token per model call on both sides (their exact path: batched_encode=False, which the README says decoding
needs). This is the README's "Compression and Decompression" command (--win_len 511, ArithmeticCoding, encode_decode 2).

Adjustments: model = meta-llama/Llama-2-7b (Meta's original consolidated checkpoint, Llama 2 Community Licence) instead of
LLaMA-7B (v1), whose official download (a request form) is closed; same architecture (32 layers, d 4096) and the same 32K
SentencePiece tokenizer, loaded by their loader unchanged. The text is passed in-process (their CLI reads it in text mode,
which would turn \r\n into \n). Archive = their _AC.txt bitstream + 4 bytes for the token count (their decoder reads it from
the _metrics.json side file).
Modes: --mode exact zips with their exact path and really unzips (byte-compare); --mode ratio zips only, with their
batched_encode=True (32 windows per call; the same model, coder and window, only the call batch differs, which changes the
logits' last bits so that archive cannot be decoded; their own paper numbers were made this way). Per-MB / per-GB times come
from exact files only. Model load timed once per job (load_s).
Run: /data20/chandan.singh/baselines/llmzip/venv/bin/python data/benchmarks/llmzip_bench.py --part enwik8 --mode exact --names a,b
Writes data/benchmarks/results/llmzip/<part>.json (records in /data20/chandan.singh/runs/llm_baselines/llmzip/)."""
import argparse, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mac_lb as LB  # noqa: E402

SRC = Path.home() / "ilogs-xplat/baselines/llmzip/src"
CKPT = Path.home() / "ilogs-xplat/models/Llama-2-7b"
METHOD = "llmzip"
WIN = 511


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=LB.SETS, required=True)
    ap.add_argument("--mode", choices=["exact", "ratio"], required=True)
    ap.add_argument("--names", default="", help="comma-separated file names (default: all files of the set)")
    ap.add_argument("--max-bytes", type=int, default=0)
    ap.add_argument("--prefix-bytes", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    files = LB.load_set(a.part)
    gpu = LB.gpu_name()
    for k, v in dict(LOCAL_RANK="0", RANK="0", WORLD_SIZE="1", MASTER_ADDR="127.0.0.1",
                     MASTER_PORT="29611").items():
        os.environ.setdefault(k, v)
    sys.path.insert(0, str(SRC))
    import numpy as np
    import torch
    torch.Tensor.cuda = lambda self, *a, **k: self.to("mps")  # Mac: their .cuda() calls go to MPS
    torch.nn.Module.cuda = lambda self, *a, **k: self.to("mps")
    import json
    import LLMzip_run as R
    from fairscale.nn.model_parallel.initialize import initialize_model_parallel
    from llama import ModelArgs, Transformer, Tokenizer, LLMzip_encode, LLMzip_decode
    t = time.perf_counter()
    torch.distributed.init_process_group("gloo", rank=0, world_size=1)
    initialize_model_parallel(1)
    torch.manual_seed(1)
    checkpoint = torch.load(CKPT / "consolidated.00.pth", map_location="cpu")
    params = json.loads((CKPT / "params.json").read_text())
    margs = ModelArgs(max_seq_len=512, max_batch_size=32, **params)
    tokenizer = Tokenizer(model_path=str(CKPT / "tokenizer.model"))
    margs.vocab_size = tokenizer.n_words
    torch.set_default_dtype(torch.float16)  # their torch.cuda.HalfTensor default, on the CPU, then moved
    model = Transformer(margs)
    torch.set_default_dtype(torch.float32)
    model.load_state_dict(checkpoint, strict=False)
    del checkpoint
    model = model.to("mps")
    enc, dec = LLMzip_encode(model, tokenizer), LLMzip_decode(model, tokenizer)
    torch.mps.synchronize()
    LB.save_load(METHOD, a.part, time.perf_counter() - t, a.tag)
    work = LB.RUNS / METHOD / "work" / LB.job_id()
    work.mkdir(parents=True, exist_ok=True)
    names = a.names.split(",") if a.names else list(files)
    want = "exact" if a.mode == "exact" else "ratio_only"
    for name in names:
        if LB.done(METHOD, a.part, name, a.tag, mode=want):
            continue
        data = files[name]
        cut = a.max_bytes or a.prefix_bytes
        if cut and len(data) > cut:
            data = data[:data.rindex(b"\n", 0, cut) + 1]
        text = data.decode("utf-8")
        base = str(work / f"{name}_LLMzip_{WIN}")
        torch.mps.synchronize()
        with LB.Timer() as tz:
            toks = np.array(enc.tokenizer.encode(text, bos=False, eos=False))
            enc.encode_from_tokens(WIN, "ArithmeticCoding", base, tokens_full=toks, batched_encode=a.mode == "ratio",
                                   with_context_start=False)
        size = os.path.getsize(base + "_AC.txt") + 4
        rec = dict(mode=want, bytes=len(data), tokens=int(toks.size), size=size, ratio=len(data) / size, zip_s=tz.s,
                   slurm_job=LB.job_id(), gpu=gpu, peak_gpu_gb=torch.mps.driver_allocated_memory() / 1e9)
        if a.mode == "exact":
            with LB.Timer() as tu:
                out = dec.decode_AC(WIN, None, int(toks.size), base + "_AC.txt")
            rec.update(unzip_s=tu.s, roundtrip=out.encode("utf-8") == data)
        else:
            rec.update(batched_encode=True, note="zip-only (batched_encode, not decodable); zip_s not used for per-GB times")
        LB.record(METHOD, a.part, name, rec, a.tag)
        for suf in ("_AC.txt", "_metrics.json"):
            if os.path.exists(base + suf):
                os.unlink(base + suf)
    meta = dict(method="LLMZip (LLaMA + arithmetic coding, sliding window 511; authors' code, one GPU)", paper="arXiv 2306.04050",
                code="github.com/vcskaushik/LLMzip@39b4b7a (GPL-3.0)", commit=LB.git_head(LB.HERE),
                model="meta-llama/Llama-2-7b (original consolidated fp16 checkpoint) in place of LLaMA-7B v1",
                config=f"win_len {WIN}, max_seq_len 512, ArithmeticCoding (32-bit, counts p*1e7+1), fp16, no KV reuse; exact files "
                       "batched_encode=False, ratio-only files batched_encode=True (bsz 32)",
                hardware=gpu, torch=torch.__version__, prefix_bytes=a.prefix_bytes or None,
                subset=(f"each file's first {a.prefix_bytes:,} bytes (cut at a newline)" if a.prefix_bytes else "whole files") + (f", files {', '.join(names)}" if a.names else ""))
    if not a.max_bytes:
        LB.merge(METHOD, a.part, meta, a.tag)


if __name__ == "__main__":
    main()
