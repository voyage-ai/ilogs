"""llama-zip on the Mac (Apple M5 Max, llama.cpp Metal): the Mac twin of data/benchmarks/llamazip_bench.py. Same author code
(copied unmodified), same detokenize buffer fix, llama-cpp-python 0.3.29 built with GGML_METAL=on, all layers on the GPU;
Mac inputs / results (mac_lb). Files: llamazip/<part>.json (Qwen3.5-35B-A3B), <part>_phi.json, <part>_llama8b.json.
Linux docstring follows.
llama-zip (AlexBuz, github.com/AlexBuz/llama-zip, MIT) as a baseline on one H100, run with the author's code, cloned and
imported unmodified from /data20/chandan.singh/baselines/llamazip/src (llama-cpp-python 0.3.29 as its requirements.txt pins, built
with CUDA for sm_90).

Method (llama_zip.py): the input bytes are mapped to UTF-8 (invalid bytes to private-use code points), tokenized by the model,
and an EOS is appended. llama.cpp's generate() runs the model one token at a time (temperature 0) with a logits processor that
turns the next-token distribution into integer frequencies (round(p * 2^32), floor 1) for a 64-bit arithmetic coder (pure
Python) and then forces the true token. When the context (n_ctx) fills, a new window starts from BOS + the last
window_overlap tokens. Unzip mirrors this, decoding each token from the same frequencies.

Configuration: --model qwen (default): the README's best model, Qwen3.5-35B-A3B-Base in Q8_0 (mradermacher GGUF); --model phi /
llama8b: the README's other two, Phi-3.1-mini-128k-instruct and Meta-Llama-3.1-8B in Q4_K_M; all layers on the GPU
(n_gpu_layers -1), n_ctx --ctx (README: 8192 or 32768) and window overlap 25% of the context (the README's benchmark setting;
overlap = int(0.25 * (n_ctx - 1)) as the CLI computes it). Nothing in their code is changed; we call LlamaZip.compress /
decompress in-process (the CLI does the same on stdin bytes).
Per file: zip = compress(), unzip = decompress(), byte-compared; model load + one 2 KB warm-up round trip = load_s, once per job.
Run: /data20/chandan.singh/baselines/llamazip/venv/bin/python data/benchmarks/llamazip_bench.py --part enwik8 --names a,b --ctx 8192
Writes data/benchmarks/results/llamazip/<part>[_<tag>].json (non-Qwen models: <part>__<model>[_<tag>].json) (records in /data20/chandan.singh/runs/llm_baselines/llamazip/)."""
import argparse
import ctypes, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mac_lb as LB  # noqa: E402

SRC = Path.home() / "ilogs-xplat/baselines/llamazip/src"
M = Path.home() / "ilogs-xplat/models"
# the README's three benchmarked models: GGUF path, description; results of a non-Qwen model go to <part>__<model>.json
MODELS = {
    "qwen": (M / "Qwen3.5-35B-A3B-Base-GGUF/Qwen3.5-35B-A3B-Base.Q8_0.gguf",
             "Qwen3.5-35B-A3B-Base Q8_0 GGUF (mradermacher), the README's best model"),
    "phi": (M / "Phi-3.1-mini-128k-instruct-GGUF/Phi-3.1-mini-128k-instruct-Q4_K_M.gguf",
            "Phi-3.1-mini-128k-instruct Q4_K_M GGUF (bartowski), one of the README's three models"),
    "llama8b": (M / "Meta-Llama-3.1-8B-GGUF/Meta-Llama-3.1-8B.Q4_K_M.gguf",
                "Meta-Llama-3.1-8B Q4_K_M GGUF (QuantFactory), one of the README's three models"),
}
METHOD = "llamazip"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=LB.SETS, required=True)
    ap.add_argument("--names", default="", help="comma-separated file names (default: all files of the set)")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--overlap", type=float, default=25.0, help="window overlap, percent of the context")
    ap.add_argument("--zip-only", action="store_true", help="ratio only (no unzip; times not used)")
    ap.add_argument("--max-bytes", type=int, default=0, help="smoke test: cut inputs, no merge")
    ap.add_argument("--prefix-bytes", type=int, default=0, help="code only each file's first N bytes (cut at a newline), merged")
    ap.add_argument("--tag", default="")
    ap.add_argument("--model", choices=list(MODELS), default="qwen")
    a = ap.parse_args()
    gguf, model_desc = MODELS[a.model]
    if a.model != "qwen":
        a.tag = a.model + (f"_{a.tag}" if a.tag else "")  # Mac -> <part>_<model>[_<tag>].json (ilogs-reports naming)
    files = LB.load_set(a.part)
    gpu = LB.gpu_name()
    sys.path.insert(0, str(SRC))
    import llama_cpp
    import llama_cpp._internals as LCI
    from llama_zip import LlamaZip

    def detokenize(self, tokens, special=False):
        """llama-cpp-python's LlamaModel.detokenize uses a 32-byte buffer per token and keeps a garbage slice when
        llama_token_to_piece returns -needed; Qwen3.5 has longer tokens (runs of spaces / dashes), which their decompress
        then drops (round trip failed on 6 of 10 of our 256 KB prefixes). Same call, buffer grown to fit; zip is unchanged."""
        out = b""
        for t in tokens:
            size = 64
            while True:
                buf = (ctypes.c_char * size)()
                n = llama_cpp.llama_token_to_piece(self.vocab, llama_cpp.llama_token(t), buf, size, 0, special)
                if n >= 0:
                    out += bytes(buf[:n])
                    break
                size = -n + 1
        return out
    LCI.LlamaModel.detokenize = detokenize
    t = time.perf_counter()
    lz = LlamaZip(model_path=str(gguf), n_ctx=a.ctx, n_gpu_layers=-1)
    ov = int(a.overlap / 100 * (lz.model.n_ctx() - 1))
    w = next(iter(files.values()))[:2048]
    assert lz.decompress(lz.compress(w, ov), ov) == w
    LB.save_load(METHOD, a.part, time.perf_counter() - t, a.tag)
    names = a.names.replace("+", ",").split(",") if a.names else list(files)  # "+" also separates (sbatch --export splits on commas)
    want = "ratio_only" if a.zip_only else "exact"
    for name in names:
        if LB.done(METHOD, a.part, name, a.tag, mode=want):
            continue
        data = files[name]
        full = len(data)
        cut = a.max_bytes or a.prefix_bytes
        if cut and len(data) > cut:
            data = data[:data.rindex(b"\n", 0, cut) + 1]
        ntok = len(lz.model.tokenize(data, add_bos=False)) + 1  # approximate (their PUA mapping only changes invalid UTF-8)
        with LB.Timer() as tz:
            comp = bytes(lz.compress(data, ov))
        rec = dict(mode=want, bytes=len(data), tokens=ntok, size=len(comp), ratio=len(data) / len(comp), zip_s=tz.s,
                   file_bytes=full, slurm_job=LB.job_id(), gpu=gpu)
        if not a.zip_only:
            with LB.Timer() as tu:
                back = bytes(lz.decompress(comp, ov))
            rec.update(unzip_s=tu.s, roundtrip=back == data,
                       first_diff_byte=next((i for i, (x, y) in enumerate(zip(back, data)) if x != y), min(len(back), len(data))) if back != data else None)
        LB.record(METHOD, a.part, name, rec, a.tag)
    meta = dict(method="llama-zip (llama.cpp next-token distribution + 64-bit arithmetic coder, sliding window; author's code, one GPU)",
                paper="none (github.com/AlexBuz/llama-zip README)", code="github.com/AlexBuz/llama-zip@d682e5e (MIT)",
                commit=LB.git_head(LB.HERE), model=model_desc, model_key=a.model,
                config=f"llama-cpp-python detokenize buffer fix (see detokenize()); n_ctx {a.ctx}, window overlap {a.overlap:g}% ({ov} tokens), n_gpu_layers -1, llama-cpp-python {llama_cpp.__version__}"
                       + (f"; each file's first {a.prefix_bytes:,} bytes only (cut at a newline)" if a.prefix_bytes else ""),
                prefix_bytes=a.prefix_bytes or None, files_per_part=len(names),
                subset=(f"each file's first {a.prefix_bytes:,} bytes (cut at a newline)" if a.prefix_bytes else "whole files")
                       + (f", {len(names)} of {len(files)} files ({', '.join(names)})" if a.names else ", all files of the set"),
                extrapolation="per GB = load_s + (seconds / bytes coded) x 1e9 over the exact records",
                hardware=gpu)
    if not a.max_bytes:
        res = LB.merge(METHOD, a.part, meta, a.tag)
        recs = res.get("files", {})
        res["subset_complete"] = all(n in recs and recs[n].get("mode") == want for n in names)
        out = LB.RESULTS / METHOD / (f"{a.part}_{a.tag}.json" if a.tag else f"{a.part}.json")
        import json
        out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
