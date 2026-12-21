#!/bin/bash
# Zip CPU prep speed A/B (2026-12-12): ilogs-gpu-v19.3 at 16K segments, 48/128/mk, same job, one GPU, ABAB order.
# Arms: base; nb (ILOGS_FIELDS_SCAN=nb: numba field scan); nbseg (+ ILOGS_TOK_SEG=1: segment-cached tokenization).
# Archives must be sha-identical across arms. Usage: SNAP=<clean HEAD snapshot> sbatch ... il01_prep_ab.sh
set -x
cd "$SNAP"
nproc; taskset -pc $$; for c in $(taskset -pc $$ | awk '{print $NF}' | tr ',' ' '); do echo "cpus $c"; done
for c in 0 1 2 3; do cat /sys/devices/system/cpu/cpu$c/topology/thread_siblings_list; done
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
B="data/benchmarks/gb_archive_bench.py"
common="GB_VERSION=ilogs-gpu-v19.3 GB_SEGMENT=16384"
run() { env $common GB_TAG=$2 $3 $PY $B $1 $4 48/128/mk --no-base; }
# warm the numba cache of this snapshot once (compile), outside the timed runs
ILOGS_FIELDS_SCAN=nb $PY -c "from ilogs import fields_scan as f; f.warm()"
for r in 1 2; do
  for s in rate_pairlogs rate_enwik8; do
    run $s prep-base "" 64
    run $s prep-nb "ILOGS_FIELDS_SCAN=nb" 64
    run $s prep-nbseg "ILOGS_FIELDS_SCAN=nb ILOGS_TOK_SEG=1" 64
  done
done
for r in 1 2; do
  run gb_enwik9 prep-base "" 256
  run gb_enwik9 prep-nbseg "ILOGS_FIELDS_SCAN=nb ILOGS_TOK_SEG=1" 256
done
