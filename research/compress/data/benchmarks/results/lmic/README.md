# Deletang et al. 2023, "Language Modeling Is Compression" (arXiv 2309.10668, ICLR 2024)

- **Code**: official, github.com/google-deepmind/language_modeling_is_compression @ b5c8f8a (Apache-2.0), cloned to /data20/chandan.singh/baselines/lmic/src and imported unmodified as the package `language_modeling_is_compression` (symlink). Wrapper: `data/benchmarks/lmic_bench.py`. JAX 0.12.1 + dm-haiku 0.0.17 on one H100.
- **Method**: a byte-level decoder-only Transformer (alphabet 256) trained from scratch with their `train_transformer_decoder` (Adam 1e-4, random 2,048-byte chunks). Each input is cut into 2,048-byte chunks, coded independently by their 32-bit binary arithmetic coder (pure Python) with their `normalize_pdf_for_arithmetic_coding`.
- **Model size (authors' best that fits)**: **6.4M parameters** (embedding 256, 8 layers, 8 heads, widening 4).
  - The repo's default `TransformerConfig` is their smallest model (200K: d 64, 4 layers).
  - Paper Table 1 lists 200K / 800K / 3.2M and Table 2 200K / 6.4M / 38M, with rates improving with size.
  - The 38M model ran out of memory at batch 32 on one 80 GB H100 (2,048 x 2,048 attention, job 2680109), so 6.4M is the largest that trains here.
  - Width and depth are set by rebinding `transformer.TransformerConfig` to the same class with other defaults (their train.py and language_model.py both build `TransformerConfig(vocab_size=256)`); no source change. Size-to-shape mapping (12 x layers x d^2 params): 3.2M = d 256 x 4, 6.4M = d 256 x 8, 38M = d 512 x 12.
- **Training data (adjustment, main-session decision)**: their loader reads the first 100 MB of `./enwik9`, i.e. enwik8, which contains Table 1's enwik8 slices. We run it in a work dir whose `./enwik9` is the real enwik9 from byte 100,000,000 on, so the model trains on enwik9 bytes 100M-200M. The wrapper asserts that no eval file's first 256 bytes occur in that slice.
- **Training length**: their train.py `main()` runs 100 steps, a placeholder, and the paper gives no step count. We train 18,000 steps at batch 32 x 2,048 bytes = 1.18 GB of bytes (about 12 passes over the 100 MB slice), about 55 min on one H100. Their default batch 128 ran out of memory (JAX 0.12).
- **No ASCII masking**: their compress.py zeroes the top bit of non-ASCII bytes before coding (lossy) and rescales the size. The model has all 256 symbols, so we code the raw bytes and the round trip stays exact.
- **Zip / unzip**:
  - Zip: every chunk of every file uses their fast path (all pdfs from one forward of the chunk), which is what their compress.py uses for the paper's numbers.
  - Unzip: their `decompress()` makes one forward per decoded byte (no cache, eager), so a full decode would take days. Planned (job 2680476, which timed out; the final run uses `--exact-files 0` and an estimate, see Results): The first chunk of the first file of each part is zipped with their slow path (`use_slow_lossless_compression=True`, one forward per prefix, the decoder's computation) and decoded exactly (byte-compare). We also check whether the fast-path archive of that chunk decodes (`fast_archives_decode`). Unzip per byte is extrapolated from those chunks (labelled `times_from`).
- **Archive**: per chunk, the coded bytes + 1 byte (padding-bit count); the chunk length is implied.
- **Ratio**: input bytes / archive bytes over all files of each set.
- **Hardware / timing**: one H100 80GB. load_s = loading the parameters and building the predict function. The training time is reported separately, in `train` inside each JSON.
- **Results** (job 2682582, `--size 6.4M --exact-files 0`, 43 min on one H100 80GB; all files of every set, whole files, every 2,048-byte chunk; ratio = geometric mean over files):

  | Set (file) | Ratio | Zip per GB (measured) | Unzip per GB (estimated, not measured) | Exact |
  |---|---|---|---|---|
  | enwik8 (`enwik8.json`) | 4.67 | 35.8 GPU-h | about 25,500 GPU-h | not checked |
  | PairLogs (`pairlogs.json`) | 2.15 | 36.2 GPU-h | about 23,400 GPU-h | not checked |
  | Loghub (`t1_loghub.json`) | 4.12 | 36.6 GPU-h | about 22,900 GPU-h | not checked |

  - Zip: their fast path on every chunk (one forward per chunk, the mode their compress.py uses for the paper's numbers), about 130 s per MB, most of it their per-call parameter reload and eager (un-jitted) forward plus the pure-Python coder. Per GB = load_s (parameter load, 0.04 s) + per byte x 1e9.
  - Unzip is **not measured** (`unzip_measured: false`, `roundtrip: null`). `unzip_estimate` in each JSON: steady-state forward time at 7 prefix lengths (60 ms at length 1 to 135 ms at 2,048, Python dispatch bound), integrated over the 2,048 decode steps of a chunk, plus one parameter reload and the arithmetic coding, about 0.08-0.09 s per byte. It leaves out the per-length compiles their eager code pays in each new process (about 1 s per new length), so the real decode would be slower.
  - The ratio on enwik8 matches the training loss (1.69 bits/byte implies about 4.7). The model was trained only on Wikipedia text (enwik9 bytes 100M-200M), so PairLogs (2.15) and Loghub (4.12) are out of domain.
  - The first attempt (job 2680476, 3 h limit) also coded one chunk per file with the slow path and decoded it exactly; it timed out after 3.0 GPU-h without a record, because their eager model compiles again for every prefix length (about 2,048 compiles per exact chunk, about 1.1 s each on CPU). The wrapper now has `--exact-files 0` (no exact chunks, labelled unzip estimate) and a JAX persistent compilation cache (`JAX_COMPILATION_CACHE_DIR`). It also fixes a variable that overwrote the model size and would have crashed the merge.
  - Training (job 2680176, 55 min): final training loss 2,396.7 nats per 2,048-byte sequence = 1.170 nats/byte = 1.69 bits/byte, which implies a ratio near 4.7 on text like enwik9 before the per-chunk overhead (`train.json` in the work dir stores the per-sequence value as `final_loss_nats`; the wrapper's model string now divides by 2,048).

