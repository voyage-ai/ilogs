"""LMIC on the Mac (Apple M5 Max): the Mac twin of data/benchmarks/lmic_bench.py, JAX on the CPU (jax-metal is unmaintained),
the 6.4M model trained on Linux (work/6.4M/params.npz + train.json copied, not retrained), Mac inputs / results (mac_lb).
--roundtrip-check: zip one 2,048-byte chunk with the slow path and decode it with their decompress() (byte-compare), stored
as roundtrip_check in <part>.json. Linux docstring follows.
Deletang et al. 2023, "Language Modeling Is Compression" (arXiv 2309.10668, ICLR 2024) as a baseline on one H100, run with the
authors' code: github.com/google-deepmind/language_modeling_is_compression (Apache-2.0), cloned unmodified to
/data20/chandan.singh/baselines/lmic/src (imported as the package `language_modeling_is_compression` through a symlink).

Method (their transformer.py / train.py / compressors/language_model.py): a byte-level decoder-only Transformer (alphabet 256,
default TransformerConfig: embedding 64, 4 layers, 8 heads, widening 4) trained from scratch with their
train_transformer_decoder (Adam 1e-4, random 2,048-byte chunks of the first 100 MB of the file ./enwik9). Each input
is cut into 2,048-byte chunks (constants.CHUNK_SIZE_BYTES) coded independently by their 32-bit binary arithmetic coder
(arithmetic_coder.py, pure Python) with their normalize_pdf_for_arithmetic_coding.

Adjustments:
- Training data: their loader reads the first 100 MB of ./enwik9, i.e. enwik8, which contains Table 1's enwik8 slices. We run
  it in a work dir whose ./enwik9 is the real enwik9 from byte 100,000,000 on, so the model trains on enwik9 bytes
  100M-200M (main-session decision); the wrapper checks that no eval file's first 256 bytes occur in that slice.
- Batch: their default batch 128 (full 2,048 x 2,048 attention, 4 layers) ran out of memory on one 80 GB H100 (JAX 0.12);
  we use --train-batch 32.
- Training length: their train.py main() runs 100 steps (a placeholder); the paper does not give the step count. We train
  --train-steps steps (see the result JSON).
- No ASCII masking: their compress.py zeroes the top bit of non-ASCII bytes before coding (lossy) and rescales the size; the
  model has all 256 symbols, so we code the raw bytes, which keeps the round trip exact.
- The tensorflow_datasets import in their data_loaders.py (used only for image / audio sets) is stubbed in sys.modules.
Modes per chunk: their compress() has a fast path (all pdfs from one forward of the whole chunk; their compress.py uses it for
the paper's numbers) and a slow path use_slow_lossless_compression=True (one forward per prefix, what the decoder computes). Every
chunk of every file is zipped with the fast path (ratio and zip time). The first --exact-chunks chunks of the first --exact-files files are also
zipped with the slow path and unzipped with their decompress() (byte-compare); we also try to decode the fast-path archive
of those chunks. Unzip per byte is extrapolated from those chunks (decode is O(n^2) per chunk: one forward per byte).
Archive = per chunk the coded bytes + 1 byte (padding-bit count); the chunk length is implied (2,048 except the last).
Run: /data20/chandan.singh/baselines/lmic/venv/bin/python data/benchmarks/lmic_bench.py --train-steps N
     /data20/chandan.singh/baselines/lmic/venv/bin/python data/benchmarks/lmic_bench.py --part enwik8 [--exact-chunks 2]
     --exact-files 0: no exact chunks (job 2680476 timed out on them: the eager slow path and decoder compile once per prefix
     length); unzip is then estimated by unzip_estimate() and labelled unzip_measured false.
Writes data/benchmarks/results/lmic/<part>.json (records in /data20/chandan.singh/runs/llm_baselines/lmic/)."""
import argparse, json, os, sys, time, types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mac_lb as LB  # noqa: E402

LMIC = Path.home() / "ilogs-xplat/baselines/lmic"
WORK = LMIC / "work"  # holds ./enwik9 (enwik9 from byte 1e8) and params.npz
ENWIK9 = Path("/data20/chandan.singh/hutter/enwik9/enwik9")
OFFSET = 100_000_000
METHOD = "lmic"


SIZES = {"200K": (64, 4), "800K": (128, 4), "3.2M": (256, 4), "6.4M": (256, 8), "38M": (512, 12)}  # (embedding_dim, num_layers)


def setup(size):
    """Their train.py and language_model.py build transformer.TransformerConfig(vocab_size=256) with the class defaults
    (d 64, 4 layers = their 200K model); the paper's larger models (Tables 1-2) differ in width / depth, so we rebind the
    module attribute to the class with other defaults (no source change). Each size has its own work dir."""
    global WORK
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(Path.home() / "ilogs-xplat/cache/jax_lmic"))  # persistent compile cache across parts
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
    sys.modules.setdefault("tensorflow_datasets", types.ModuleType("tensorflow_datasets"))
    sys.path.insert(0, str(LMIC))
    import functools
    from language_modeling_is_compression import transformer as TR
    d, n = SIZES[size]
    TR.TransformerConfig = functools.partial(TR.TransformerConfig, embedding_dim=d, num_layers=n)
    WORK = LMIC / "work" / size
    WORK.mkdir(parents=True, exist_ok=True)
    os.chdir(WORK)


def make_train_file():
    f = WORK / "enwik9"
    shared = LMIC / "work" / "enwik9_from_1e8"
    if not shared.exists() or shared.stat().st_size != ENWIK9.stat().st_size - OFFSET:
        with open(ENWIK9, "rb") as src, open(shared, "wb") as dst:
            src.seek(OFFSET)
            while b := src.read(1 << 24):
                dst.write(b)
    if not f.exists():
        f.symlink_to(shared)
    train = f.read_bytes()[:100_000_000]
    for part in ("enwik8", "pairlogs"):
        for n, d in LB.load_set(part).items():
            assert train.find(d[:256]) < 0, f"{part}/{n} overlaps the training slice"
    return f


def train(steps, batch):
    make_train_file()
    import numpy as np
    from language_modeling_is_compression import train as T
    t = time.perf_counter()
    params, loss = T.train_transformer_decoder(training_steps=steps, batch_size=batch, log_every=1000, sequence_length=2048)
    s = time.perf_counter() - t
    np.savez("params.npz", **params)
    nparams = sum(int(np.prod(v.shape)) for m in params.values() for v in m.values())
    (WORK / "train.json").write_text(json.dumps(dict(steps=steps, final_loss_nats=float(loss), train_s=s, params=nparams,
                                                     data="enwik9 bytes 100,000,000-199,999,999", batch=batch, seq=2048,
                                                     slurm_job=LB.job_id(), gpu=LB.gpu_name()), indent=1))
    print("trained", steps, "loss", loss, "s", s, "params", nparams)


def unzip_estimate(LM, sample):
    """Their decompress() runs one eager forward per decoded byte on the prefix so far (lengths 1..2,048 per chunk) plus the
    arithmetic decoder. With no exact chunks (--exact-files 0) we estimate the steady-state decode time of one 2,048-byte chunk:
    forward time at a few lengths (each compiled first, then the median of 3 timed calls), integrated over lengths 1..2,048 by
    linear interpolation, plus one parameter reload (their decompress() loads params.npz once per call) and the arithmetic
    coding time of the chunk (their encoder on the fast-path pdfs, as a proxy for the decoder's). Excludes the per-length
    compiles their eager code pays in each new process (about 1 s per new length): not a measured unzip."""
    import numpy as np
    from language_modeling_is_compression import arithmetic_coder, constants, utils
    t = time.perf_counter()
    params = LM._retrieve_model_params()
    reload_s = time.perf_counter() - t
    predict = LM._retrieve_predict_fn(params)
    seq = np.frombuffer(sample[:2048].ljust(2048, b" "), dtype=np.uint8)
    lens, fwd = [1, 64, 256, 512, 1024, 1536, 2048], []
    for n in lens:
        np.asarray(predict(seq[None, :n]))
        ts = []
        for _ in range(3):
            t = time.perf_counter()
            np.asarray(predict(seq[None, :n]))
            ts.append(time.perf_counter() - t)
        fwd.append(float(np.median(ts)))
    fwd_sum = float(np.interp(np.arange(1, 2049), lens, fwd).sum())
    probs = np.exp(np.asarray(predict(seq[None]))[0])
    out = []
    t = time.perf_counter()
    enc = arithmetic_coder.Encoder(base=constants.ARITHMETIC_CODER_BASE, precision=constants.ARITHMETIC_CODER_PRECISION, output_fn=out.append)
    for pdf, sym in zip(probs, seq):
        enc.encode(utils.normalize_pdf_for_arithmetic_coding(pdf), sym)
    enc.terminate()
    ac_s = time.perf_counter() - t
    chunk_s = fwd_sum + reload_s + ac_s
    return dict(forward_s_at_length=dict(zip(map(str, lens), fwd)), forward_sum_s=fwd_sum, param_reload_s=reload_s,
                arithmetic_coding_s=ac_s, chunk_s=chunk_s, s_per_byte=chunk_s / 2048)


def bench(part, exact_chunks, exact_files, max_bytes, size):
    import jax
    from language_modeling_is_compression.compressors import language_model as LM
    tr = json.loads((WORK / "train.json").read_text())
    files = LB.load_set(part)
    gpu = LB.gpu_name().replace(" GPU (MPS/Metal)", " CPU (JAX CPU backend, all cores)")
    LM.compress(b"warm-up " * 256)  # first call compiles / initialises the backend
    load_s = None
    t = time.perf_counter()
    LM._retrieve_predict_fn(LM._retrieve_model_params())
    load_s = time.perf_counter() - t
    tag = "smoke" if max_bytes else ""
    LB.save_load(METHOD, part, load_s, tag)
    for fi, (name, data) in enumerate(files.items()):
        if LB.done(METHOD, part, name, tag):
            continue
        if max_bytes:
            data = data[:max_bytes]
        chunks = [data[i:i + 2048] for i in range(0, len(data), 2048)]
        asize, zs = 0, 0.0
        for c in chunks:
            t = time.perf_counter()
            comp, pad = LM.compress(c, return_num_padded_bits=True)
            zs += time.perf_counter() - t
            asize += len(comp) + 1
        ex = []
        for c in (chunks[:exact_chunks] if fi < exact_files else []):
            t = time.perf_counter()
            comp, pad = LM.compress(c, return_num_padded_bits=True, use_slow_lossless_compression=True)
            zslow = time.perf_counter() - t
            t = time.perf_counter()
            back = LM.decompress(comp, num_padded_bits=pad, uncompressed_length=len(c))
            us = time.perf_counter() - t
            fcomp, fpad = LM.compress(c, return_num_padded_bits=True)
            # the fast-path archive needs its own decode only if it differs from the slow-path one
            fast_ok = (back == c) if fcomp == comp else LM.decompress(fcomp, num_padded_bits=fpad, uncompressed_length=len(c)) == c
            ex.append(dict(bytes=len(c), size=len(comp) + 1, zip_slow_s=zslow, unzip_s=us, roundtrip=back == c,
                           fast_archive_decodes=fast_ok, same_archive=comp == fcomp))
        nb = sum(e["bytes"] for e in ex)
        LB.record(METHOD, part, name, dict(
            mode="ratio_only", bytes=len(data), size=asize, ratio=len(data) / asize, chunks=len(chunks), zip_s=zs,
            exact_chunks=ex, unzip_s_per_byte_exact=sum(e["unzip_s"] for e in ex) / nb if nb else None,
            zip_slow_s_per_byte_exact=sum(e["zip_slow_s"] for e in ex) / nb if nb else None,
            roundtrip_exact_chunks=all(e["roundtrip"] for e in ex), slurm_job=LB.job_id(), gpu=gpu), tag)
    meta = dict(method="Deletang et al. 2023 byte Transformer + arithmetic coding, 2,048-byte chunks (authors' code, one GPU)",
                paper="arXiv 2309.10668", code="github.com/google-deepmind/language_modeling_is_compression@b5c8f8a (Apache-2.0)",
                commit=LB.git_head(LB.HERE),
                model=f"Transformer {size} (d {SIZES[size][0]}, {SIZES[size][1]} layers, 8 heads, widening 4; {tr['params']:,} params), trained {tr['steps']:,} steps "
                      f"(batch {tr['batch']} x 2,048 bytes, Adam 1e-4) on enwik9 bytes 100M-200M (not enwik8); final loss {tr['final_loss_nats'] / tr['seq']:.3f} nats/byte "
                      "(their loss is summed over the 2,048-byte sequence)",
                config="2,048-byte chunks coded independently, 32-bit binary arithmetic coder (pure Python), raw bytes (no ASCII masking)",
                hardware=gpu, jax=jax.__version__, train=tr)
    est = unzip_estimate(LM, next(iter(files.values()))) if exact_files == 0 else None
    if est:
        print("unzip estimate", json.dumps(est), flush=True)
    if max_bytes:
        return
    res = LB.merge(METHOD, part, meta)  # (smoke runs, --max-bytes, stay in the _smoke record dir)
    recs = res["files"].values()
    nb = sum(r["bytes"] for r in recs)
    ex = [e for r in recs for e in r["exact_chunks"]]
    enb = sum(e["bytes"] for e in ex)
    res["zip_s_per_MB"] = sum(r["zip_s"] for r in recs) / nb * 1e6
    res["zip_s_per_GB"] = res["load_s"] + sum(r["zip_s"] for r in recs) / nb * 1e9
    if enb:
        res["unzip_s_per_MB"] = sum(e["unzip_s"] for e in ex) / enb * 1e6
        res["unzip_s_per_GB"] = res["load_s"] + sum(e["unzip_s"] for e in ex) / enb * 1e9
        res["zip_slow_s_per_GB"] = res["load_s"] + sum(e["zip_slow_s"] for e in ex) / enb * 1e9
        res["roundtrip"] = all(e["roundtrip"] for e in ex)
        res["fast_archives_decode"] = all(e["fast_archive_decodes"] for e in ex)
        res["n_exact_chunks"] = len(ex)
        res["times_from"] = (f"zip: fast path (their paper mode) on every chunk of every file; unzip: their decompress() on the first "
                             f"chunks of each file ({len(ex)} chunks, {enb:,} bytes), extrapolated per byte; those chunks were zipped with "
                             "the slow path and decoded exactly (roundtrip); fast_archives_decode says whether the fast-path archives of "
                             "the same chunks also decode")
    elif est:
        res["unzip_estimate"] = est
        res["unzip_s_per_MB"] = est["s_per_byte"] * 1e6
        res["unzip_s_per_GB"] = res["load_s"] + est["s_per_byte"] * 1e9
        res["unzip_measured"] = False
        res["roundtrip"] = None
        res["times_from"] = ("zip: measured, fast path (their paper mode) on every chunk of every file; unzip: NOT measured (no exact "
                             "chunks, --exact-files 0), estimated per byte by unzip_estimate (steady-state forward times at 7 lengths "
                             "integrated over the 2,048 decode steps of a chunk + parameter reload + arithmetic coding; excludes the "
                             "per-length compiles of their eager code); roundtrip not checked in this run")
    res["subset"] = "all files of the set, whole files, every 2,048-byte chunk"
    res["exact_files"], res["exact_chunks_per_file"] = exact_files, (exact_chunks if exact_files else 0)
    res["extrapolation"] = ("per GB = load_s + (seconds / bytes) x 1e9; zip over every chunk; unzip " +
                            ("from the exact chunks" if enb else "estimated (unzip_estimate)" if est else "not available"))
    res["ratio"] = res["ratio_gm"]
    out = LB.RESULTS / METHOD / f"{part}.json"
    out.write_text(json.dumps(res, indent=1))
    print("MAC_LMIC_DONE", json.dumps({k: v for k, v in res.items() if k != "files"}, indent=1))


def roundtrip_check(part):
    """One 2,048-byte chunk of the part's first file: slow-path zip + their decompress(), byte-compared (a tiny-slice exactness check)."""
    from language_modeling_is_compression.compressors import language_model as LM
    c = next(iter(LB.load_set(part).values()))[:2048]
    t = time.perf_counter(); comp, pad = LM.compress(c, return_num_padded_bits=True, use_slow_lossless_compression=True); zs = time.perf_counter() - t
    t = time.perf_counter(); back = LM.decompress(comp, num_padded_bits=pad, uncompressed_length=len(c)); us = time.perf_counter() - t
    fcomp, _ = LM.compress(c, return_num_padded_bits=True)
    chk = dict(bytes=len(c), size=len(comp) + 1, roundtrip=back == c, same_archive_as_fast_path=comp == fcomp, zip_slow_s=zs,
               unzip_s_incl_compiles=us, note="first 2,048 bytes of the first file; unzip time includes their per-length compiles")
    out = LB.RESULTS / METHOD / f"{part}.json"
    res = json.loads(out.read_text())
    res["roundtrip_check"] = chk
    out.write_text(json.dumps(res, indent=1))
    print("LMIC_RT", part, json.dumps(chk), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", choices=SIZES, default="3.2M", help="paper model size (their default config is 200K)")
    ap.add_argument("--train-steps", type=int, default=0)
    ap.add_argument("--train-batch", type=int, default=32, help="their default 128 runs out of memory on one 80 GB H100")
    ap.add_argument("--part", choices=LB.SETS)
    ap.add_argument("--exact-chunks", type=int, default=1, help="chunks per exact file zipped (slow path) and unzipped")
    ap.add_argument("--exact-files", type=int, default=2, help="the first N files of the set get exact chunks")
    ap.add_argument("--max-bytes", type=int, default=0)
    ap.add_argument("--roundtrip-check", action="store_true")
    a = ap.parse_args()
    setup(a.size)
    if a.train_steps:
        train(a.train_steps, a.train_batch)
    if a.part and a.roundtrip_check:
        roundtrip_check(a.part)
    elif a.part:
        bench(a.part, a.exact_chunks, a.exact_files, a.max_bytes, a.size)


if __name__ == "__main__":
    main()
