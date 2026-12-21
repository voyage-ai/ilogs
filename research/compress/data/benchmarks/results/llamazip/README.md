# llama-zip baseline (AlexBuz, github.com/AlexBuz/llama-zip)

- **Code**: official, github.com/AlexBuz/llama-zip @ d682e5e (MIT), cloned to /data20/chandan.singh/baselines/llamazip/src and imported unmodified (`LlamaZip.compress` / `decompress`; the CLI calls the same functions on stdin bytes). Wrapper: `data/benchmarks/llamazip_bench.py`.
- **Method**: the input bytes are mapped to UTF-8, with invalid bytes sent to private-use code points, then tokenized, with EOS appended. llama.cpp's `generate()` runs the model one token at a time on both sides. A logits processor turns the next-token distribution into integer frequencies (`round(p * 2^32)`, floor 1) for a 64-bit arithmetic coder in pure Python, then forces the true token. When the context fills, a new window starts from BOS + the last `window_overlap` tokens.
- **Settings (the README's best)**:
  - Model: Qwen3.5-35B-A3B-Base, Q8_0 GGUF (mradermacher/Qwen3.5-35B-A3B-Base-GGUF, 36.9 GB, in /data20/chandan.singh/models/Qwen3.5-35B-A3B-Base-GGUF). It is the best model in the README's benchmark table.
  - Context and overlap: `n_ctx 32768` with window overlap 25% (8,191 tokens), the README's "qwen-32k" column, its best ratio on every file. Overlap = `int(0.25 * (n_ctx - 1))`, as the CLI computes it.
  - Other: `n_gpu_layers -1` (all layers on the GPU); llama-cpp-python 0.3.29 (the version requirements.txt pins), built with CUDA for sm_90 (`/data20/chandan.singh/baselines/llamazip/build.sh`, job 2680013).
- **Subset**: llama-zip decodes one token per forward at batch 1 (about 130 tok/s for zip and for unzip on one H100 in the smoke tests), so a full run of our sets would take about 25 GPU-h. We run the same 2 files per part as the LLMZip baseline, and only each file's first 256 KB (cut at a newline; `--prefix-bytes 262144`):
  - enwik8_2 / enwik8_7
  - PairLogs 9eb0 / e389
  - Loghub Mac / HPC

  Each prefix is zipped and really unzipped (byte-compare). The ratio covers these prefixes only; per GB = load_s + per byte x 1e9 over them.
- **All three README models** (added 2026-12-13; Fig. 1 and Fig. 2d draw llama-zip as one line through them, small to large): the README benchmarks three models, each at 8K and 32K context. We run each at the context with the better average ratio in the README's table (the "authors' best settings" rule of `../baseline_audit.md`):
  - Phi-3.1-mini-128k-instruct, Q4_K_M GGUF (bartowski/Phi-3.1-mini-128k-instruct-GGUF, 2.4 GB, in /data20/chandan.singh/models/Phi-3.1-mini-128k-instruct-GGUF): **32K** (`n_ctx 32768`, overlap 8,191 tokens). The README's phi-32k column beats phi-8k on every file (geometric mean 11.66 vs 11.05).
  - Meta-Llama-3.1-8B, Q4_K_M GGUF (QuantFactory/Meta-Llama-3.1-8B-GGUF, 4.9 GB, in /data20/chandan.singh/models/Meta-Llama-3.1-8B-GGUF): **8K** (`n_ctx 8192`, overlap 2,047 tokens). The README's llama-8k column has the better average ratio (15.20 vs 15.19 for llama-32k; geometric mean 14.33 vs 14.23). The README notes this itself.
  - Qwen3.5-35B-A3B-Base Q8_0 at 32K: as above.

  Same wrapper (`--model phi|llama8b`), subset, timing and JSON fields. The results go to `<set>__phi.json` and `<set>__llama8b.json`; the Qwen files keep their names.
- **Results** (one H100 80GB, each prefix zipped and unzipped exactly; ratio = geometric mean over the 2 prefixes; per GB = load_s + per byte x 1e9):

  | Set (file) | Ratio | Zip / unzip per GB | Exact | Jobs |
  |---|---|---|---|---|
  | enwik8 (`enwik8.json`) | 14.77 | 652 / 651 GPU-h | y | 2680246, 2680491 |
  | PairLogs (`pairlogs.json`) | 19.02 | 622 / 625 GPU-h | y | 2680374 |
  | Loghub (`t1_loghub.json`) | 51.36 | 1,126 / 1,095 GPU-h | y | 2680375 |
  | enwik8, Phi-3.1-mini 32K (`enwik8__phi.json`) | 11.52 | 535 / 537 GPU-h | y | 2686568 |
  | PairLogs, Phi-3.1-mini 32K (`pairlogs__phi.json`) | 14.07 | 614 / 616 GPU-h | y | 2686569 |
  | Loghub, Phi-3.1-mini 32K (`t1_loghub__phi.json`) | 42.49 | 887 / 889 GPU-h | y | 2686570 |
  | enwik8, Llama-3.1-8B 8K (`enwik8__llama8b.json`) | 13.91 | 429 / 431 GPU-h | y | 2686572 |
  | PairLogs, Llama-3.1-8B 8K (`pairlogs__llama8b.json`) | 15.32 | 467 / 468 GPU-h | y | 2686573 |
  | Loghub, Llama-3.1-8B 8K (`t1_loghub__llama8b.json`) | 36.87 | 581 / 543 GPU-h | y | 2686574 |

  Phi and Llama run at about 155-170 tokens/s each way. The three jobs of each model ran at once, on 3 GPUs of one node. On Loghub, Llama-3.1-8B at 8K (36.9) is below Phi at 32K (42.5), although it is above Phi on enwik8 and PairLogs. Its 8K window probably holds too little of the earlier log lines. The two models together took 3.7 GPU-h, smoke test included.

  About 113-132 tokens/s on both sides. Loghub is slower per byte because Qwen3.5 tokens are shorter there (2.1-2.3 bytes per token on HPC and Mac, vs 3.8 on enwik8). enwik8_2 failed its round trip in job 2680246 before the detokenize fix (the record is kept in `old_detok_bug/`) and was rerun exactly in job 2680491 (same ratio). Each JSON states the subset (`subset`, `prefix_bytes`, `files_per_part`) and how the times were extrapolated (`extrapolation`); `done` is false because only 2 files per set were run, `subset_complete` is true.
- **Hardware / timing**: one H100 80GB per job (Xeon 8468V host). Wall clock per file. load_s = model load + one 2 KB warm-up round trip, once per job. Single run.
- **Smoke tests** (first 20 KB, exact; Phi and Llama-3.1-8B in job 2686532: enwik8_2 ratio 11.4 / 13.8, Loghub Mac 34.5 / 39.2) (Qwen, job 2680050): enwik8_2 ratio 13.5 at 8K and at 32K context (same speed, 131 tok/s), Loghub Mac ratio 41.3; exact round trips (`*_smoke8k`, `*_smoke32k` record dirs).
- **Command**: `sbatch -J il01-llmb-llamazip ... --export=ALL,METHOD=llamazip,ARGS="--part enwik8 --names enwik8_2.xml+enwik8_7.xml --ctx 32768 --prefix-bytes 262144" slurm_scripts/il01_llmbase.sh` (add `--model phi --ctx 32768` or `--model llama8b --ctx 8192` for the other models). Use "+" between names, because sbatch --export splits on commas.
