#!/bin/bash
# Zip CPU prep speed A/B part 2 (2026-12-12): ilogs-gpu-v19.3 at 16K, 48/128/mk, same job, one GPU, ABAB order.
# Arms: base; nbseg (ILOGS_FIELDS_SCAN=nb ILOGS_TOK_SEG=1); all (+ ILOGS_HOIST_LEAN=1). 2 MB sha checks first.
# Usage: SNAP=<clean HEAD snapshot> sbatch ... il01_prep_ab2.sh
set -x
cd "$SNAP"
taskset -pc $$
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
B="data/benchmarks/gb_archive_bench.py"
common="GB_VERSION=ilogs-gpu-v19.3 GB_SEGMENT=16384"
run() { env $common GB_TAG=$2 $3 $PY $B $1 $4 48/128/mk --no-base; }
ILOGS_FIELDS_SCAN=nb $PY -c "from ilogs import fields_scan as f; f.warm()"
ALL="ILOGS_FIELDS_SCAN=nb ILOGS_TOK_SEG=1 ILOGS_HOIST_LEAN=1"
for s in rate_pairlogs rate_enwik8; do
  run $s prep-base "" 2
  run $s prep-all "$ALL" 2
done
for r in 1 2; do
  for s in rate_pairlogs rate_enwik8; do
    run $s prep-base "" 64
    run $s prep-nbseg "ILOGS_FIELDS_SCAN=nb ILOGS_TOK_SEG=1" 64
    run $s prep-all "$ALL" 64
  done
done
