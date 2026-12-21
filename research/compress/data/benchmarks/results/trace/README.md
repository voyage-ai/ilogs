# TRACE baseline

- Code: github.com/mynotwo/A-Fast-Transformer-based-General-Purpose-LosslessCompressor @ 328cd7e (Mao et al., WWW 2022, arXiv 2203.16114). The repo has no licence file, so its code is run unmodified from its clone at /data20/chandan.singh/tools/trace/src and not copied here.
- Environment: uv venv at /data20/chandan.singh/tools/trace/venv: Python 3.10, torch 2.5.1+cu124, numpy 1.22.4 (the code uses `np.asscalar`, which numpy 1.23 removed), absl-py.
- Settings: the README's example command (`--batch_size 512 --hidden_dim 256 --ffn_dim 4096 --seq_len 8 --learning_rate 1e-3 --vocab_dim 64`; 1 layer, 8 heads, sqr features). The model starts untrained and is trained online while coding, with 512 parallel byte streams, each with its own arithmetic coder (in Python).
- Runner: `data/benchmarks/trace_bench.py --set <enwik8|pairlogs|loghub>` via `slurm_scripts/il01_trace.sh` (one H100). It calls the official `encode()` / `decode()` with the official `main()`'s file handling, timed separately (zip = encode + combine the streams into one archive; unzip = split + decode).
- Change for a lossless round trip: the official decoder writes `chr(max(32, byte))` as text, which turns newlines into spaces; `utils.decode_token` is replaced by `chr(byte)` and the text is read back as Latin-1 bytes. The coded bitstream is unchanged.
- Timing: `load_s` = Python + torch import, CUDA init and a warm-up zip / unzip of 20 KB; per-file times exclude it; per GB = load + per-byte time x 1e9.
