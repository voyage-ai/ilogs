#!/bin/bash
# Zip tokenizing with tiktoken A/B (2026-12-12): ilogs-gpu-v19.4 at 16K, 48/128/mk, same job, one GPU, ABAB order.
# Arms: base (v19.4: HF tokenizer); tt (ILOGS_TOK_TIKTOKEN=1). 2 MB sha checks first, then 64 MB x2, 256 MB enwik9 x2.
# Usage: SNAP=<clean HEAD snapshot> sbatch ... il01_prep_tt.sh
set -x
cd "$SNAP"
taskset -pc $$
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
B="data/benchmarks/gb_archive_bench.py"
common="GB_VERSION=ilogs-gpu-v19.4 GB_SEGMENT=16384"
run() { env $common GB_TAG=$2 $3 $PY $B $1 $4 48/128/mk --no-base; }
$PY -c "from ilogs import fields_scan as f; f.warm()"
for s in rate_pairlogs rate_enwik8; do
  run $s tt-base "" 2
  run $s tt-on "ILOGS_TOK_TIKTOKEN=1" 2
done
for r in 1 2; do
  for s in rate_pairlogs rate_enwik8; do
    run $s tt-base "" 64
    run $s tt-on "ILOGS_TOK_TIKTOKEN=1" 64
  done
done
for r in 1 2; do
  run gb_enwik9 tt-base "" 256
  run gb_enwik9 tt-on "ILOGS_TOK_TIKTOKEN=1" 256
done
