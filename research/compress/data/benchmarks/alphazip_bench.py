"""AlphaZip (Narashiman & Chandrachoodan 2024, arXiv 2409.15046) as a baseline on one H100, with the authors' encoder:
github.com/BaristaBandits/AlphaZip (MIT; the paper's link github.com/Swathi-Shree-Narashiman/AlphaZip redirects there), cloned
to /data20/chandan.singh/baselines/alphazip/src.

Method (their compress.py, run_test + extensive_test): GPT-2 (124M, TensorFlow, the model called through an XLA-compiled
tf.function) predicts each token from the last 100 characters of text (context_size = 100); the rank of the true token in the
sorted logits is written as "rank." into a string, and the string is compressed with Brotli (quality 11; their best variant,
next to gzip and adaptive Huffman). The first 100 characters are the initial context.

What is theirs and what is ours:
- Encoder: their run_test(), executed from their compress.py source (only the function and its globals are exec'd: the file
  runs a demo on test.txt at import time). Unchanged.
- Decoder: NOT in their repo. Ours mirrors their encoder step by step: the same tokenizer call on the same 100-character
  context, the same XLA-compiled model call and the same tf.argsort; the token at the stored rank is appended to the context,
  exactly as the encoder does. Labelled as our mirror decoder in every result.
- Archive (ours; their code only measures sizes): the first 100 characters (UTF-8) + 4-byte length + Brotli(rank string).
  Their size measure, sys.getsizeof, adds Python object overhead; we use the byte length.
- Input: the whole file or a prefix (their default input_length reads the first 10,000 characters).
- Initial context (generous fix): their run_test codes tokenizer.encode(text)[len(tokenizer.encode(context)):], and their
  extensive_test passes context = text[:100]; where a BPE token of the full text crosses character 100 this drops or repeats
  text (our first smoke test failed by 1 byte at byte 100). We pass as context the longest whole-token prefix of at most 100
  characters (token_aligned_context), so the stored context + the coded tokens are exactly the input.
Model: openai-community/gpt2-xl (1.5B; the paper's Table 8 shows compression improving with GPT-2 size, xl best; their code's
default is gpt2), TF weights (tf_model.h5), context 100 characters (the paper's setting; larger was slower), Brotli 11 (the
paper's best rank compressor; their code has gzip and Brotli only). Not used: per-file fine-tuning / distillation on the test
text (paper Sec. 4.5-4.6), which trains on the data being compressed. TensorFlow 2.17.1 + tf-keras (their pin 2.11 has no H100 kernels), transformers 4.44.2 (pin 4.38.2 lacks tf-keras)
Per file: zip = run_test + brotli; unzip = our decoder + detokenize (clean_up_tokenization_spaces=False: with the GPT-2 default,
True, " ." became "." and enwik8_2 failed the round trip in job 2680408 although every token id matched); byte-compared.
Run: /data20/chandan.singh/baselines/alphazip/venv/bin/python data/benchmarks/alphazip_bench.py --part enwik8 --names a,b
Writes data/benchmarks/results/alphazip/<part>[_<tag>].json (records in /data20/chandan.singh/runs/llm_baselines/alphazip/)."""
import argparse, ast, contextlib, io, os, struct, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_baselines as LB  # noqa: E402

# TF 2.17 wheels carry PTX only for Hopper (compute_90): the driver JIT-compiles the kernels once; keep them in a persistent cache
os.environ.setdefault("CUDA_CACHE_PATH", "/data20/chandan.singh/cache/nvcache")
os.environ.setdefault("CUDA_CACHE_MAXSIZE", str(4 << 30))
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")  # transformers' TF models need Keras 2 (tf-keras)

SRC = Path("/data20/chandan.singh/baselines/alphazip/src")
MODELS = {"gpt2": "/data20/chandan.singh/models/gpt2", "gpt2-xl": "/data20/chandan.singh/models/gpt2-xl"}
METHOD = "alphazip"


def their_run_test():
    """run_test and the globals it reads, exec'd from their compress.py without its import-time demo."""
    import tensorflow as tf
    tree = ast.parse((SRC / "compress.py").read_text())
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name == "run_test")
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in ("input_length", "context_size") for t in n.targets))]
    ns = {"tf": tf}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(SRC / "compress.py"), "exec"), ns)
    return ns


def token_aligned_context(tokenizer, text, csize):
    """Their extensive_test passes context = text[:100]; run_test then skips len(encode(context)) tokens of encode(text), which
    drops or repeats text when a BPE token of the full text crosses character 100 (our first smoke test lost 1 byte there).
    We pass the longest prefix of whole tokens of encode(text) that is at most 100 characters and re-encodes to the same ids."""
    ids = tokenizer.encode(text[:4 * csize + 64])
    for m in range(len(ids), 0, -1):
        c = tokenizer.decode(ids[:m])
        if len(c) <= csize and text.startswith(c) and tokenizer.encode(c) == ids[:m]:
            return c
    return ""


def mirror_decode(model, tokenizer, ranks, context, context_size):
    """Our decoder: the inverse of their run_test, step by step."""
    import tensorflow as tf
    model.config.pad_token_id = model.config.eos_token_id
    xla_generate = tf.function(model, jit_compile=True)
    ids = []
    for r in ranks:
        inputs = tokenizer(f"{context}", return_tensors="tf")
        logits = xla_generate(**inputs).logits[:, -1, :]
        topk = tf.argsort(logits, axis=-1, direction="DESCENDING", stable=False).numpy().reshape(-1).tolist()
        tok = topk[r]
        ids.append(tok)
        context += tokenizer.decode(tok)
        context = context[-context_size:]
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=LB.SETS, required=True)
    ap.add_argument("--names", default="")
    ap.add_argument("--model", choices=MODELS, default="gpt2-xl", help="paper Table 8: larger GPT-2 compresses better; xl is best")
    ap.add_argument("--max-bytes", type=int, default=0, help="smoke test: cut inputs, no merge")
    ap.add_argument("--prefix-bytes", type=int, default=0, help="code only each file's first N bytes (cut at a newline), merged; "
                    "the model sees only 100 characters, so a prefix samples ratio and speed")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    files = LB.load_set(a.part)
    gpu = LB.gpu_name()
    import brotli
    import tensorflow as tf
    import transformers
    from transformers import TFAutoModelForCausalLM, AutoTokenizer
    ns = their_run_test()
    run_test, csize = ns["run_test"], ns["context_size"]
    t = time.perf_counter()
    with tf.device("/gpu:0"):
        model = TFAutoModelForCausalLM.from_pretrained(MODELS[a.model])
        tokenizer = AutoTokenizer.from_pretrained(MODELS[a.model])
    w = next(iter(files.values()))[:600].decode("utf-8", "ignore")
    with contextlib.redirect_stdout(io.StringIO()):
        run_test(model, tokenizer, w, w[:csize])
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
        with LB.Timer() as tz, contextlib.redirect_stdout(io.StringIO()):
            context = token_aligned_context(tokenizer, text, csize)
            encoded = run_test(model, tokenizer, text, context)
            pre = context.encode("utf-8")
            arc = struct.pack(">I", len(pre)) + pre + brotli.compress(encoded.encode("utf-8"), quality=11)
        ntok = encoded.count(".")
        with LB.Timer() as tu:
            n = struct.unpack(">I", arc[:4])[0]
            ctx = arc[4:4 + n].decode("utf-8")
            ranks = [int(r) for r in brotli.decompress(arc[4 + n:]).decode().split(".")[:-1]]
            ids = mirror_decode(model, tokenizer, ranks, ctx, csize)
            back = (ctx + tokenizer.decode(ids, clean_up_tokenization_spaces=False)).encode("utf-8")  # GPT-2 default True drops spaces before "."
        first_diff = next((i for i, (x, y) in enumerate(zip(back, data)) if x != y),
                          None if len(back) == len(data) else min(len(back), len(data)))
        LB.record(METHOD, a.part, name, dict(mode="exact", bytes=len(data), tokens=ntok, size=len(arc), ratio=len(data) / len(arc),
                                             zip_s=tz.s, unzip_s=tu.s, roundtrip=back == data, file_bytes=full, first_diff_byte=first_diff,
                                             decoded_bytes=len(back), rank_string_bytes=len(encoded),
                                             gzip_size=len(pre) + 4 + len(__import__("gzip").compress(encoded.encode())),
                                             slurm_job=LB.job_id(), gpu=gpu), a.tag)
    meta = dict(method="AlphaZip (GPT-2 rank of the true token, 100-character context, ranks + Brotli-11; authors' encoder, OUR mirror decoder; one GPU)",
                paper="arXiv 2409.15046", code=f"github.com/BaristaBandits/AlphaZip@{LB.git_head(SRC)} (MIT); decoder written by us (their repo has none)",
                commit=LB.git_head(LB.ROOT), model=f"openai-community/{a.model} (" + {"gpt2": "124M", "gpt2-xl": "1.5B"}[a.model] + "), TensorFlow + XLA",
                config=f"context_size {csize} characters (the paper's setting), rank string compressed with Brotli quality 11 (the paper's best "
                       "compressor; it beat gzip by about 20%)" + (f"; each file's first {a.prefix_bytes:,} bytes (cut at a newline)" if a.prefix_bytes
                       else "; whole file (their default reads 10,000 chars)"),
                prefix_bytes=a.prefix_bytes or None, files_per_part=len(names),
                subset=(f"each file's first {a.prefix_bytes:,} bytes (cut at a newline)" if a.prefix_bytes else "whole files")
                       + (f", {len(names)} of {len(files)} files ({', '.join(names)})" if a.names else ", all files of the set"),
                extrapolation="per GB = load_s + (seconds / bytes coded) x 1e9 over the exact records",
                hardware=gpu, tensorflow=tf.__version__, transformers=transformers.__version__)
    if not a.max_bytes:
        LB.merge(METHOD, a.part, meta, a.tag)


if __name__ == "__main__":
    main()
