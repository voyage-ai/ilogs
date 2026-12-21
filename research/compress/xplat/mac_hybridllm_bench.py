"""Hybrid-LLM on the Mac (Apple M5 Max, PyTorch MPS): the Mac twin of data/benchmarks/hybridllm_bench.py. Mac changes, all in
this wrapper: device "mps" (their constructor takes it), torch.compile replaced by the identity before their module loads
(Inductor does not target MPS here; their try/except would not catch the lazy failure), torch.mps.synchronize, Mac inputs and
results (mac_lb). The author's code (@ the Linux clone's commit) is copied unmodified. Linux docstring follows.
Hybrid-LLM (Armstrong 2026, arXiv 2603.25526, "Investigating the Fundamental Limit: A Feasibility Study of Hybrid-Neural
Archival") as a baseline on one H100, run with the author's code: github.com/marcarmstrong1/llm-hybrid-compressor, cloned and
run unmodified from /data20/chandan.singh/baselines/hybridllm/src. The repo has NO licence: research use only, the code is not
copied into this tree.

Method (llm_compressor/hybrid.py + core.py): the UTF-8 bytes are cut into fixed-size blocks. A zstd-1 "scout" compresses each
block; blocks with ratio > 3.0 go to zstd-19, the others to the LLM (blocks that are not valid UTF-8 on their own, e.g. cut inside
a character, fall back to zstd-19). An LLM block is tokenized alone (no context across blocks); the first token is stored raw
(4 bytes), and every next token is coded by a constriction range coder from Llama-3.1-8B-Instruct's next-token softmax
(fp16, SDPA, StaticCache, torch.compile default mode, batch 1, one token per forward on both sides) after rounding the logits to
3 decimals ("grid snap"). Each block has a 9-byte header (flag, length, token count).

Configuration (the authors' recommended settings, generous where code and paper differ): meta-llama/Llama-3.1-8B-Instruct (the
code's default; paper: Llama-3-8B-Instruct), scout threshold 3.0 (code and paper Table 4), blocks of --block-bytes 8,192 bytes:
the paper's segments are 2,048 tokens (Sec. 3, Table 4), about 8 KB of English, while the code's default block is 2,048 bytes
(--block-bytes 2048 reproduces the code default; tag b2k). Not available in the code, so not used: the paper's lower threshold
(ratio <= 1.05 to zstd; no text block of ours is that incompressible) and the distributed version's context grafting.
Adjustments: the text is passed in-process (the CLI reads files in text mode, which would turn \r\n into \n); the tokenizer's
clean_up_tokenization_spaces is set to False on the loaded tokenizer (their decode left it at Llama-3.1's default True, which
drops spaces before punctuation: Loghub HealthApp failed the round trip by 2 bytes with it). Decode joins the blocks as bytes
(decompress_bytes): their decompress() decodes zstd blocks with errors='replace', which breaks blocks cut inside a character.
Per file: zip = HybridCompressor.compress, unzip = decompress_bytes (their per-block calls, joined as bytes), byte-compared. The model load
and torch.compile warm-up (one compress + decompress of a 2 KB block) are timed once per job as load_s.
Run: /data20/chandan.singh/baselines/hybridllm/venv/bin/python data/benchmarks/hybridllm_bench.py --part enwik8 --names a,b
Writes data/benchmarks/results/hybridllm/<part>.json (records in /data20/chandan.singh/runs/llm_baselines/hybridllm/)."""
import argparse, contextlib, io, struct, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mac_lb as LB  # noqa: E402

SRC = Path.home() / "ilogs-xplat/baselines/hybridllm/src"
MODEL = str(Path.home() / "ilogs-xplat/models/Llama-3.1-8B-Instruct")
METHOD = "hybridllm"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=LB.SETS, required=True)
    ap.add_argument("--names", default="", help="comma-separated file names (default: all files of the set)")
    ap.add_argument("--max-bytes", type=int, default=0, help="smoke test: cut inputs, no merge")
    ap.add_argument("--prefix-bytes", type=int, default=0, help="code only each file's first N bytes (cut at a newline); "
                    "blocks are coded independently, so a prefix samples the per-block ratio and speed")
    ap.add_argument("--block-bytes", type=int, default=8192, help="scout/LLM block size in bytes (code default 2048; the "
                    "paper's segments are 2,048 tokens, about 8 KB of English)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    files = LB.load_set(a.part)
    gpu = LB.gpu_name()
    sys.path.insert(0, str(SRC))
    import torch
    torch.compile = lambda f, *a, **k: f  # Mac: eager (see docstring)
    from llm_compressor.core import OptimizedLLMCompressor
    from llm_compressor.hybrid import HybridCompressor
    t = time.perf_counter()
    engine = OptimizedLLMCompressor(model_name=MODEL, device="mps")
    # their decode() uses the tokenizer's default clean_up_tokenization_spaces (True for Llama-3.1), which drops spaces
    # before punctuation and broke the round trip (Loghub HealthApp, 2 bytes short); we turn it off on the tokenizer object
    engine.tokenizer.clean_up_tokenization_spaces = False
    hybrid = HybridCompressor(engine, threshold=3.0, scout_block_size=a.block_bytes)

    def decompress_bytes(data):
        """Their decompress() decodes each zstd block to str with errors='replace' and joins strings; a block cut inside a
        UTF-8 character (such blocks fall back to zstd at zip time) then gains U+FFFD characters (enwik8_4, job 2680103:
        4 bytes too many at byte 122,879). Same archive and the same calls, joined as bytes; zip is unchanged."""
        out, off = [], 0
        while off < len(data):
            flag, ln, aux = struct.unpack_from(hybrid.HEADER_FORMAT, data, off)
            chunk = data[off + hybrid.HEADER_SIZE:off + hybrid.HEADER_SIZE + ln]
            off += hybrid.HEADER_SIZE + ln
            out.append(__import__("zstd").decompress(chunk) if flag == hybrid.FLAG_ZSTD else engine.decompress(chunk, aux).encode("utf-8"))
        return b"".join(out)
    warm = next(iter(files.values()))[:2048].decode("utf-8", "ignore")
    c, n = engine.compress(warm)
    engine.decompress(c, n)
    torch.mps.synchronize()
    LB.save_load(METHOD, a.part, time.perf_counter() - t, a.tag)
    names = a.names.replace("+", ",").split(",") if a.names else list(files)  # "+" also separates (sbatch --export splits on commas)
    for name in names:
        if LB.done(METHOD, a.part, name, a.tag):
            continue
        data = files[name]
        full = len(data)
        cut = a.max_bytes or a.prefix_bytes
        if cut and len(data) > cut:
            data = data[:data.rindex(b"\n", 0, cut) + 1]
        text = data.decode("utf-8")
        quiet = io.StringIO()
        torch.mps.synchronize()
        with LB.Timer() as tz, contextlib.redirect_stderr(quiet):
            comp, stats = hybrid.compress(text)
        with LB.Timer() as tu, contextlib.redirect_stderr(quiet):
            back = decompress_bytes(comp)
        # token count: sum of the LLM blocks' header token fields (format '>BII': flag, length, tokens)
        off, ntok = 0, 0
        while off < len(comp):
            flag, ln, aux = struct.unpack_from(">BII", comp, off)
            ntok += aux if flag == 1 else 0
            off += 9 + ln
        first_diff = next((i for i, (x, y) in enumerate(zip(back, data)) if x != y), None if len(back) == len(data) else min(len(back), len(data)))
        LB.record(METHOD, a.part, name, dict(
            mode="exact", bytes=len(data), tokens=ntok, size=len(comp), ratio=len(data) / len(comp), zip_s=tz.s, unzip_s=tu.s,
            roundtrip=back == data, first_diff_byte=first_diff, file_bytes=full, decoded_bytes=len(back), blocks_llm=stats["llm"],
            blocks_zstd=stats["zstd"], slurm_job=LB.job_id(), gpu=gpu, peak_gpu_gb=torch.mps.driver_allocated_memory() / 1e9), a.tag)
    meta = dict(method=f"Hybrid-LLM (zstd scout routing + Llama-3.1-8B-Instruct range coding of {a.block_bytes // 1024} KB blocks; author's code, one GPU)",
                paper="arXiv 2603.25526", code="github.com/marcarmstrong1/llm-hybrid-compressor@a372a5b (no licence; research use)",
                commit=LB.git_head(LB.HERE), model="meta-llama/Llama-3.1-8B-Instruct, fp16 (the code's default model)",
                config=f"threshold 3.0 (zstd-1 ratio), {a.block_bytes:,}-byte blocks coded independently, tokenizer clean_up_tokenization_spaces off, decode joined as bytes, logits rounded to 1e-3, constriction "
                       "RangeEncoder, StaticCache, eager (Mac: no torch.compile), batch 1"
                       + (f"; each file's first {a.prefix_bytes:,} bytes only (cut at a newline): the blocks are coded "
                          "independently, so the prefix samples per-block ratio and speed" if a.prefix_bytes else ""), hardware=gpu, torch=torch.__version__, prefix_bytes=a.prefix_bytes or None,
                subset=(f"each file's first {a.prefix_bytes:,} bytes (cut at a newline)" if a.prefix_bytes else "whole files")
                       + (f", files {', '.join(names)}" if a.names else ", all files of the set"),
                extrapolation="per GB = load_s + (seconds / bytes coded) x 1e9 over the exact records")
    if not a.max_bytes:
        LB.merge(METHOD, a.part, meta, a.tag)


if __name__ == "__main__":
    main()
