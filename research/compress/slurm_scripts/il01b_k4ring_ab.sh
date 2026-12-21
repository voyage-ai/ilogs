#!/bin/bash
# K4 keys on the windowed global layers (stored 3, 10 of v24w): v17.4-s4k with and without GB_K4, interleaved ABAB per set,
# one H100, 64 MB round trips (gb_archive_bench.py). First the exactness check (k4_ring_check.py) with the same kernels.
# Usage: sbatch ... il01b_k4ring_ab.sh [sets...]; env K4V (ILOGS_K4V of the K4 arm, default 2,1), GB_INT / GB_MODEL / TAG.
SETS=${@:-rate_pairlogs rate_enwik8}
K4V=${K4V:-2,1}
cd /data/chandan.singh/misc/ilogs/research/compress
ILOGS_K4V=$K4V /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/k4_ring_check.py --k4 3,10 --out data/benchmarks/results/v14_int/k4_ring_check_v24w_k4v${K4V/,/_}.json 2>&1 | grep -E "all exact|Error:"
for S in $SETS; do
  for rep in $(seq ${REPS:-2}); do
    GB_VERSION=ilogs-gpu-v17.4-s4k GB_SEGMENT=4096 GB_TAG=k8${TAG:+-$TAG} /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/gb_archive_bench.py $S 64 64/192/mk/g0 --no-base 2>&1 | grep -E '^\{"arm"|Error:'
    ILOGS_K4V=$K4V GB_VERSION=ilogs-gpu-v17.4-s4k GB_SEGMENT=4096 GB_TAG=k4-3-10-k4v${K4V/,/_}${TAG:+-$TAG} GB_K4=3,10 /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/gb_archive_bench.py $S 64 64/192/mk/g0 --no-base 2>&1 | grep -E '^\{"arm"|Error:'
  done
done
