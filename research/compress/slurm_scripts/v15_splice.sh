#!/bin/bash
# Splice marker test, one job per set: v15.1 (v14.1 model) vs the splice-B probe without and with the marker, GB archive 64/192.
# One process per model (two engines in one process run out of memory). SET=.. MB=.. sbatch ...
set -x
cd /data/chandan.singh/misc/ilogs/research/compress
R=/data20/chandan.singh/runs/lp03_ft; M=/data20/chandan.singh/models
/data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/gb_archive_bench.py $SET $MB 64/192 --no-base
GB_MODEL=$R/v15_splice_B/merged GB_INT=$M/ilogs-int-v3-splice-B-probe/model.safetensors GB_TAG=spliceB \
  /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/gb_archive_bench.py $SET $MB 64/192 64/192/mk --no-base
