#!/bin/bash
# v25k4 (healed K4 keys on stored 3, 10; int meta k4_layers) against v17.4-s4k, ABAB per set, one H100, 64 MB round trips.
SETS=${@:-rate_pairlogs rate_enwik8}
cd /data/chandan.singh/misc/ilogs/research/compress
for S in $SETS; do
  for rep in $(seq ${REPS:-2}); do
    GB_VERSION=ilogs-gpu-v17.4-s4k GB_SEGMENT=4096 GB_TAG=v17.4 /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/gb_archive_bench.py $S 64 64/192/mk/g0 --no-base 2>&1 | grep -E '^\{"arm"|^[A-Z][a-zA-Z]*Error: [^'"'"']'
    GB_VERSION=ilogs-gpu-v17.4-s4k GB_SEGMENT=4096 GB_TAG=v25k4 GB_MODEL=/data20/chandan.singh/runs/lp03_ft/v25k4_heal/merged \
      GB_INT=/data20/chandan.singh/models/ilogs-int-v3-v25k4/model.safetensors /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/gb_archive_bench.py $S 64 64/192/mk/g0 --no-base 2>&1 | grep -E '^\{"arm"|^[A-Z][a-zA-Z]*Error: [^'"'"']'
  done
done
