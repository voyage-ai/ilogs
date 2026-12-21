#!/bin/bash
# 01c release gate: v19.9 at 8K on the real 10^9-byte Loghub archive (data/loghub/make_gb.py), one fresh process, then the
# estimator inputs from the same data in the same job (t1_loghubgb 6 MB at 8K, rate_loghubgb 64 MiB at 8K and 4K: the 4K run
# lends its steady unzip rate, as Fig. 2a does at 8K). Frozen code: /data20/chandan.singh/runs/ab_snap/c01c_20261212_223205 (ilogs at b09e1b2).
cd /data20/chandan.singh/runs/ab_snap/c01c_20261212_223205
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
export GB_VERSION=ilogs-gpu-v19.9 GB_FMT0=1 GB_TAG=01c
GB_SEGMENT=8192 GB_RSHA=1 $PY data/benchmarks/gb_archive_bench.py gb_loghub 1000 48/128/mk --no-base
GB_SEGMENT=8192 $PY data/benchmarks/gb_archive_bench.py t1_loghubgb 64 48/128/mk --no-base
GB_SEGMENT=8192 $PY data/benchmarks/gb_archive_bench.py rate_loghubgb 64 48/128/mk --no-base
GB_SEGMENT=4096 $PY data/benchmarks/gb_archive_bench.py rate_loghubgb 64 48/128/mk --no-base
