#!/bin/bash
# Corpus n-gram index A/B (research/compress/ilogs_research/specx/ngram_gpu.py): v17.1p-s4k with and without ILOGS_NGRAM_INDEX, interleaved ABAB per set,
# one H100. Usage: sbatch ... slurm_scripts/il01b_ngidx_ab.sh <index dir> <tag> [sets...]
IX=$1; TAG=$2; shift 2
SETS=${@:-rate_pairlogs rate_enwik8}
cd /data/chandan.singh/misc/ilogs/research/compress
for S in $SETS; do
  for rep in $(seq ${REPS:-2}); do
    GB_VERSION=ilogs-gpu-v17.1p-s4k GB_SEGMENT=4096 GB_TAG=ngidx-off ILOGS_NGRAM_INDEX=0 /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/gb_archive_bench.py $S 64 64/192/mk/g0 --no-base 2>&1 | grep -E '^\{"arm"|Error:'
    GB_VERSION=ilogs-gpu-v17.1p-s4k GB_SEGMENT=4096 GB_TAG=$TAG ILOGS_NGRAM_INDEX=$IX /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/gb_archive_bench.py $S 64 64/192/mk/g0 --no-base 2>&1 | grep -E '^\{"arm"|Error:'
  done
done
