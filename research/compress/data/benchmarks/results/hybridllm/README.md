# Hybrid-LLM baseline (Armstrong 2026, arXiv 2603.25526)

- **Code**: the author's, github.com/marcarmstrong1/llm-hybrid-compressor @ a372a5b. The repo has **no licence**: research use only, and the code is kept under /data20/chandan.singh/baselines/hybridllm/src, not copied into this tree. It is imported unmodified (`OptimizedLLMCompressor`, `HybridCompressor`). Wrapper: `data/benchmarks/hybridllm_bench.py`.
- **Method**: the UTF-8 bytes are cut into fixed-size blocks.
  - Routing: a zstd-1 "scout" sends blocks with ratio > 3.0 to zstd-19 and the rest to the LLM. Blocks that are not valid UTF-8 alone, e.g. cut inside a character, also go to zstd.
  - LLM blocks: each is tokenized alone, with no context across blocks. The first token is stored raw. Llama-3.1-8B-Instruct (fp16, SDPA, StaticCache, torch.compile, batch 1) gives each next-token softmax after the logits are rounded to 3 decimals ("grid snap"), and a constriction range coder codes the token.
  - Each block gets a 9-byte header.
- **Settings (authors' recommended, generous where code and paper differ)**:
  - Model: meta-llama/Llama-3.1-8B-Instruct, the code's default; the paper says Llama-3-8B-Instruct. We already had access through our HF token with no new licence step.
  - Scout threshold: 3.0, in both the code and paper Table 4.
  - Blocks: **8,192 bytes** (`--block-bytes 8192`). The paper processes "independent segments of L = 2048 tokens" (Sec. 3, Table 4: context window 2048 tokens), which is about 8 KB of English. The code's `scout_block_size` default is 2,048 *bytes*; we set the constructor argument, with no code change.
  - Tokenizer fix: `clean_up_tokenization_spaces = False` on the loaded tokenizer. Their decode left it at Llama-3.1's default (True), which removes spaces before punctuation. With it, Loghub HealthApp, Mac and Thunderbird failed the round trip in the 2 KB run (`t1_loghub_b2k.json`).
  - Not in the code, so not used: the paper's lower threshold (ratio <= 1.05 goes to zstd; none of our text blocks are that incompressible) and the distributed version's "context grafting" (the previous block's last K tokens as a prefix).
- **Input**: passed in-process as text, since the CLI's text-mode read would turn \r\n into \n. Round trip: decoded text, UTF-8 encoded, byte-compared.
- **Subset**: blocks are coded independently, so each file's first 128 KB (`--prefix-bytes 131072`, cut at a newline) samples the per-block ratio and speed. All files of each set are covered this way: enwik8 8, PairLogsLong 6, Loghub 14 files. Per GB = load_s + per byte x 1e9 over those prefixes. load_s = model load + torch.compile warm-up (one 2 KB block zipped and unzipped).
- **Loghub**: with 8 KB blocks every Loghub block has a zstd-1 ratio above 3, so all Loghub blocks go to zstd-19 and no LLM runs (zip and unzip take milliseconds). With 2 KB blocks (`t1_loghub_b2k.json`, code defaults) 6 of 14 files sent some blocks to the LLM.
- **Results** (one H100 80GB; each file's first 128 KB, all files of each set; ratio = geometric mean over files; per GB = load_s + per byte x 1e9). PairLogs and Loghub are reported separately because the router treats them very differently:

  | Set (file) | Ratio | Zip / unzip per GB | Exact | LLM blocks | Job |
  |---|---|---|---|---|---|
  | enwik8 (`enwik8.json`) | 11.39 (slices 0, 1: 12.8) | 909 / 893 GPU-h | y (enwik8_4 after the decode fix) | 124 of 128 | 2680103, 2682583 |
  | PairLogs (`pairlogs.json`) | 8.50 | 873 / 861 GPU-h | y | 72 of 87 | 2680104 |
  | Loghub (`t1_loghub.json`) | 9.95 | 519 s / 71 s | y | 0 of 224 (all zstd-19) | 2680181 |
  | Loghub, code-default 2 KB blocks (`t1_loghub_b2k.json`) | 5.80 | 58 / 53 GPU-h | n (3 of 14 failed, tokenizer cleanup on) | 45 of 896 | 2680079 |

  - **enwik8 may be memorized**: enwik8 is the start of English Wikipedia (2006 dump), and Llama-3.1 was trained on Wikipedia, so the enwik8 ratio (about 12.8 on the cleanest slices, 11.4 mean) may be inflated by memorization. PairLogs (8.50, LLM on most blocks) is the fairer LLM number; on Loghub no block reaches the LLM at 8 KB, so its 9.95 is zstd-19 on independent 8 KB blocks.
  - **enwik8_4 round trip**: in job 2680103 their `decompress()` decoded 4 bytes too many at byte 122,879. Blocks 14 and 15 of that prefix are cut inside a UTF-8 character, so zip sent them to zstd-19 (the code's fallback), and `decompress()` decodes zstd blocks to text with `errors='replace'`, which writes U+FFFD. The wrapper now joins the decoded blocks as bytes (`decompress_bytes`, same archive and calls); enwik8_4 rerun with it in job 2682583 is exact with the same archive size, so all 8 enwik8 files are exact.
  - About 76-77 tokens/s on both sides (batch 1, one forward per token).
- **Hardware / timing**: one H100 80GB per job. Wall clock per file (zip includes torch.compile recompiles for new cache sizes, as in their code). Single run.
- **Smoke** (job 2680049, 2 KB blocks): enwik8_2 first 11 KB ratio 10.8, about 9.5 ms/token unzip; exact.
- **Command**: `sbatch -J il01-llmb-hybridllm ... --export=ALL,METHOD=hybridllm,ARGS="--part enwik8 --prefix-bytes 131072 --block-bytes 8192" slurm_scripts/il01_llmbase.sh`
