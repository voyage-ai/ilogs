# lstm-compress baseline (Byron Knoll, 2017)

- **Code**: official, github.com/byronknoll/lstm-compress @ bbbbff0 (GPL-3.0; v3), cloned to /data20/chandan.singh/baselines/lstmcompress/src and run unmodified. It is cmix's LSTM and preprocessing with no other cmix models. NNCP and NNLCB use it as a baseline.
- **Build**: the makefile's `all` flags (`-std=c++11 -Ofast -march=native`), built with g++ 11 (`make CC=g++`; the makefile names clang++, which is not installed) on an Intel Xeon Platinum 8468V. All cluster nodes have this CPU, and `-march=native` archives are tied to it.
- **Settings**: `lstm-compress -c dictionary/english.dic <in> <out>` and `-d dictionary/english.dic <out> <back>`, i.e. with cmix's English dictionary preprocessing, which the README recommends. There is no pretrained model: the LSTM learns online while it codes.
- **Runner**: `data/benchmarks/cli_neural_bench.py --tool lstmcompress --part <enwik8|pairlogs|t1_loghub> --workers 8` via `slurm_scripts/il01_cpuneural.sh`. This is a CPU-only slurm job with 8 cores and 96 GB. Each input runs single-threaded, 8 inputs at once, as in the cmix / paq8px rows.
- **Timing**: wall clock of each process. `load_zip_s` / `load_unzip_s` time the same commands on a one-line input. The file records' `zip_s` / `unzip_s` have that load subtracted.
  - `zip_s_per_GB` / `unzip_s_per_GB` = load + per byte x 1e9 for one stream.
  - `*_per_GB_workers` divides the per-byte part by the 8 workers, the cmix convention.
- **Round trip**: decoded bytes compared with the input. All 28 files are exact.
- **Sets**: Table 1's enwik8 (8 x 1 MB) and PairLogsLong (6 x ~1 MB) inputs, plus t1_loghub (14 x 384 KiB). All files were run in full.
- **Job**: 2680015 (22.6 min on 8 cores, about 3 CPU-h).
- Smoke: the first 30 KB of 2 files (records in /data20/chandan.singh/runs/llm_baselines/lstmcompress/t1_loghub_smoke).
