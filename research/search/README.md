# Fast corpus search

Search a large text corpus for any byte string and return its count and the text around each match, as
[infini-gram mini](https://infini-gram-mini.io/) does. This folder runs infini-gram mini from its code on FineWeb text
(1 GB to 1 TB) and compares it with fsx, an FM-index written here for faster builds (GPU suffix arrays) and faster
queries (cache-line rank, raw text for snippets, early verification, interleaved searches).
Results: `reports/01_infinigram_mini_fsx.html` (rendered by `report_01.py`).

## Layout
- `fsx/`: the engine. `fsx.hpp` (index format, search, locate, snippets), `build.cpp` (v1 builder, libsais),
  `build2.cpp` (v2/v3 builder: CPU libsais or GPU libcubwt, shards of at most 2.2 GB), `cubwt_ext.cu` (BWT and SA
  samples on the GPU), `py.cpp` (Python module `fsx.Index`), `prepare.py` (jsonl/parquet to text, offsets, metadata),
  `Makefile` (`make -C fsx B=build_dev2`).
- `scripts/`: data download and conversion, benchmarks (`bench_query.py`, `bench_throughput.py`), the build driver
  `fsx_build.py`, and Slurm jobs: `run_set.sbatch` (infini-gram mini + fsx v1, CPU), `run_v2.sbatch` (fsx v2, GPU),
  `run_v3.sbatch` (fsx v3 at 1 TB, in phases), `run_cmp.sbatch` (both engines in one job). `job_costs.py` records
  node-hours from sacct.
- `tests/test_fsx.py`: fsx against brute force (sets up to 2 GB) and against the stored text.
- `results/`: JSON per engine and set (`build/`, `query/`, `throughput/`), `queries.json`, `jobs.json`.
- `data_root` -> `/data20/chandan.singh/fast-search` (sources of infini-gram mini, libsais, libcubwt; data; saved
  infini-gram mini indexes; venv). `.venv` and `slurm_logs` link into it. Indexes are built on node-local `/scratch`.
