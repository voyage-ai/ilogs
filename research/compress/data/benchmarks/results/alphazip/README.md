# AlphaZip baseline (Narashiman & Chandrachoodan 2024, arXiv 2409.15046)

- **Code**: the authors' encoder, github.com/BaristaBandits/AlphaZip @ 303cd6e (MIT). The paper links github.com/Swathi-Shree-Narashiman/AlphaZip, which redirects there. Cloned to /data20/chandan.singh/baselines/alphazip/src. Wrapper: `data/benchmarks/alphazip_bench.py`.
- **Method** (their compress.py, `run_test` + `extensive_test`): GPT-2 (TensorFlow, the model called through an XLA-compiled `tf.function`) predicts each token from the last 100 characters of text. The rank of the true token in the sorted logits is written as "rank." into a string, and the string is compressed with Brotli at quality 11.
- **Theirs vs ours**:
  - **Encoder: theirs**, unchanged. `run_test` and its globals are exec'd from their compress.py; the file runs a demo on test.txt at import time, so it is not imported whole.
  - **Decoder: OURS.** Their repo has none. `mirror_decode` repeats their encoder step by step: the same tokenizer call on the same 100-character context, the same XLA model call, the same `tf.argsort`. The token at the stored rank is appended to the context, exactly as the encoder does.
  - **Archive: ours.** Their code only measures sizes, with `sys.getsizeof`, which adds Python object overhead. Ours is 4-byte length + initial context (UTF-8) + Brotli(rank string); the byte length is counted.
  - **Initial context (generous fix)**: their `extensive_test` passes `context = text[:100]`, and `run_test` then skips `len(encode(context))` tokens of `encode(text)`. When a BPE token of the full text crosses character 100, this drops or repeats text: our first smoke test lost 1 byte at byte 100. We pass the longest whole-token prefix of at most 100 characters (`token_aligned_context`), so context + coded tokens = input.
- **Settings (paper's best)**:
  - Model: **gpt2-xl** (1.5B). Paper Table 8: compression improves with GPT-2 size and xl is best; their code's default is gpt2.
  - Context: 100 characters, the paper's setting. It notes larger contexts are slower, and XLA needs the context fixed.
  - Rank compressor: **Brotli 11**, the paper's best (about 20% better than gzip). Their code has gzip and Brotli only, no zstd. The gzip size is also recorded (`gzip_size`).
  - Not used: per-file fine-tuning and distillation on the text being compressed (paper Sec. 4.5-4.6), which train on the evaluation data.
  - Software: TensorFlow 2.17.1 + tf-keras and transformers 4.44.2. Their pins (TF 2.11, transformers 4.38.2) have no H100 kernels, and TF 2.15 has only compute_80 PTX, whose first JIT took over 30 min. Kernels JIT-compiled from TF 2.17's compute_90 PTX are cached in /data20/chandan.singh/cache/nvcache.
- **Subset**: the model sees only 100 characters, so each file's first 64 KB (`--prefix-bytes 65536`, cut at a newline) samples the per-token ratio and speed. **2 files per part**, the LLMZip baseline's pair: enwik8_2 / enwik8_7, PairLogs 9eb0 / e389 (their long JSONL lines cut the prefixes to 21.8 and 29.6 KB), Loghub Mac / HPC. Each prefix is zipped and unzipped by our decoder (byte-compare). Per GB = load_s + per byte x 1e9 over the prefixes.
- **Results** (one H100 80GB; ratio = geometric mean over the 2 prefixes; per GB = load_s + per byte x 1e9):

  | Set (file) | Ratio | Zip / unzip per GB | Exact | Jobs |
  |---|---|---|---|---|
  | enwik8 (`enwik8.json`) | 5.40 | 4,037 / 3,908 GPU-h | n as run; y with the decode fix (CPU replay) | 2680408 |
  | PairLogs (`pairlogs.json`) | 4.68 | 10,447 / 10,384 GPU-h | y | 2680408, 2681463 |
  | Loghub (`t1_loghub.json`) | 4.26 | 2,556 / 2,483 GPU-h | y | 2681463 |

  - Speed: 17-38 tokens/s, except about 7 tokens/s on PairLogs. XLA retraces once per distinct context length in tokens, and their `run_test` builds a fresh `tf.function` per call, so short prefixes (PairLogs) pay the compiles over fewer tokens; the PairLogs per-GB time is pessimistic.
  - **enwik8 round trip**: both files failed the byte compare in job 2680408 (6 and 1 bytes short), although every decoded token id matched the encoder's. Our final `tokenizer.decode(ids)` used GPT-2's default `clean_up_tokenization_spaces=True`, which turns " ." into ".". A CPU replay of the encoder's ids reproduces the job's decoded length and first diff with the default, and is exact with it off. The wrapper decodes with it off from job 2681463 on (PairLogs e389, Loghub: exact). The GPU re-decode of enwik8 did not fit in the GPU budget, so `roundtrip` stays false there, with `roundtrip_note` and `roundtrip_no_cleanup_decode: true`.
  - Job 2680408 was preempted after enwik8 and PairLogs 9eb0; job 2681463 ran the rest.
- **Hardware / timing**: one H100 80GB per job. Wall clock per file. load_s = model load + XLA warm-up on 600 bytes. XLA retraces once per distinct context length in tokens (about 20-40 shapes); those compiles fall inside the first file's zip and unzip times.
