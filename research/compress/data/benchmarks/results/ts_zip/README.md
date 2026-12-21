# ts_zip baseline

- Code: ts_zip 2024-03-02 (https://bellard.org/ts_zip/, ts_zip-2024-03-02.tar.gz): binary only, RWKV 169M v4 with 8-bit weights (rwkv_169M_q8.bin), bf16 evaluation. The readme grants MIT-style permission to use and redistribute.
- GPU: `ts_zip --cuda c` does not compress on our H100s (driver 580): every block is stored raw (ratio 1.00). compute-sanitizer finds out-of-bounds shared-memory reads in LibNC's `cu_reduce_sum_i32`. Details and the workarounds tried are in `status.json`; the GPU smoke test (job 2679421) is summarized there.
- CPU (the measured numbers): `ts_zip -q -T 16 c <in> <out>` / `ts_zip -q -T 16 d <out> <back>` on the first 100,000 bytes (cut at a line end) of every input, 4 processes at once in a 64-core CPU-only job (Xeon Platinum 8468V). About 0.5 KB/s per process, so full 1 MB inputs were not run.
- Runner: `TSZ_THREADS=16 data/benchmarks/bellard_bench.py --tool ts_zip_cpu --set <set> --workers 4 --max-bytes 100000 --tag cpu100k` via `slurm_scripts/il01_bellard.sh`.
- Timing: wall clock of each process; per GB = load + per-byte time x 1e9 / 4 processes. This extrapolates from 100 KB slices, and the ratio is measured on 100 KB slices (lower than on 1 MB inputs).
- Exactness claim (Bellard): results do not depend on the GPU or CPU model or on the thread count, so archives decode on other hardware. `<set>_cpu100k_xdec.json` (if present): archives decoded on another node with a different thread count.

## Audit 2026-12-13: GPU retry, CPU process layout, full inputs (`<set>_cpu1m_64p.json`, `status_gpu_probe2.json`)

- GPU retry (`slurm_scripts/il01_tszgpu_probe.sh`, job 2680156): every `--cuda` variant still stores the block raw. That covers default, `-b`/`-l`/`-T`, `CUDA_CACHE_DISABLE`, `CUDA_MODULE_LOADING=EAGER/LAZY` and pip cuBLAS 12.9 (status.json already covered 12.1/12.2). `CUDA_FORCE_PTX_JIT=1` cannot load the module at all: LibNC ships SASS only, so the driver JIT is not the cause. The readme needs only CUDA >= 12 and a Hopper GPU, and both are met. An older driver cannot be installed on the cluster.
- Setting check: ts_zip has no model or quality flags (only `-l` context, `-b` batch, `-T`, `-m`). It picks context 1024 tokens and a batch that grows with the input (8 at 20 KB, 32 at 100 KB, 128 at 400 KB), so the defaults are the authors' intended setting.
- CPU layout (`slurm_scripts/il01_tszcpu_probe.sh`, job 2680161, 50 KB enwik8 slice on 64 cores): wall time per process is ~128 s whether it has 4, 8 or 16 threads, so threads barely help. Aggregate zip speed is 1.6 KB/s with 4 processes x 16 threads (the plotted layout), 3.1 with 8 x 8, 6.2 with 16 x 4, 8.6 with 32 x 2 and 11.6 with 64 x 1. Archives are identical for every thread count.
- Full inputs: `TSZ_THREADS=1 bellard_bench.py --tool ts_zip_cpu --set <set> --workers W --copies K --tag cpu1m_64p` on Table 1's real inputs (1 MB; Loghub 384 KiB), not 100 KB slices. Each input runs K times at once to fill 64 cores (enwik8 8 x 8 = 64, pairlogs 6 x 10 = 60, loghub 14 x 4 = 56 processes; archives identical). Per GB = load + per-byte x 1e9 / processes. Every round trip is exact.
  | set | plotted (100 KB slices, 4 x 16 threads) | audit (full inputs, 1-thread processes) |
  |---|---|---|
  | enwik8 | 7.02, 514k / 512k s/GB | 6.88, 59.4k / 53.5k (64 procs) |
  | pairlogs | 5.97, 549k / 524k | 5.72, 69.5k / 62.3k (60) |
  | loghub | 9.42, 646k / 637k | 9.18, 84.0k / 73.9k (56) |
  (ratio_gm, zip / unzip s per GB). The ratio on the full inputs is a little lower than on the first 100 KB. Per-process speed was 3.4-4.7 ks per MB with the node loaded: the pairlogs and loghub jobs shared voyage-gpu-42, and enwik8 shared voyage-gpu-4 with other jobs.
