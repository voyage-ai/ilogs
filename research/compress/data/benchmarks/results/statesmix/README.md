# StateSMix baseline (Tacconelli 2026, arXiv 2605.02904)

- **Code**: official, github.com/robtacconelli/StateSMix @ 1661773 (Apache-2.0), cloned to /data20/chandan.singh/baselines/statesmix/src and run unmodified.
- **Method**: a Mamba-style SSM (DM 32, DS 16, DI 64, 2 layers, about 120K parameters) trained online with Adam, plus sparse n-gram logit bias (2- to 32-grams) and a 32-bit range coder over GPT-NeoX BPE tokens (compact vocabulary remap). There are no pretrained weights. Pure C with AVX2, CPU only.
- **Build**: its Makefile (`gcc -O3 -march=native -mavx2 -mfma -ffast-math -fopenmp`), gcc 11, on an Intel Xeon Platinum 8468V (all cluster nodes have this CPU).
- **Settings**: `ssm_best_version2 c <in> <out>` / `d <out> <back>`, the default preprocessing (`--pp=none`, as in the paper's results; the paper names BWT preprocessing only as future work). Run from its source dir, since it reads `tokenizer/tokenizer.bin` from the working directory.
- **Adjustment**: `OMP_NUM_THREADS=1`. With 4 threads, two zips of the same 20 KB gave different archives, and the tool's own `v` (verify) mode failed the round trip, because OpenMP float reductions are not deterministic. One thread is deterministic and was faster on 20 KB (13.0K vs 8.8K tok/s).
- **Runner**: `data/benchmarks/cli_neural_bench.py --tool statesmix --part <enwik8|pairlogs|t1_loghub> --workers 8` via `slurm_scripts/il01_cpuneural.sh`. This is a CPU-only slurm job with 8 cores and 96 GB, 8 inputs at once, one process each.
- **Timing**: wall clock per process, minus the one-line-input load (`load_zip_s` / `load_unzip_s`, about 3.5 s, mostly tokenizer load).
  - `*_per_GB` = one stream.
  - `*_per_GB_workers` = per-byte part divided by 8 workers, the cmix convention.
- **Round trip**: byte-compare. All 28 files are exact.
- **Sets**: all files of enwik8 (8 x 1 MB), PairLogsLong (6) and t1_loghub (14 x 384 KiB).
- **Job**: 2680014 (25.3 min on 8 cores, about 3.4 CPU-h). Smoke: the first 30 KB of 2 files (records in /data20/chandan.singh/runs/llm_baselines/statesmix/t1_loghub_smoke).
