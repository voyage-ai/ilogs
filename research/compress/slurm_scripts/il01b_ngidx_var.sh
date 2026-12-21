#!/bin/bash
# Corpus index variants (one pair each, same job): off, index A, index B, index B at gate_k G. Usage: il01b_ngidx_var.sh <ixA> <ixB> <G> [sets]
A=$1; B=$2; G=$3; shift 3
SETS=${@:-rate_pairlogs rate_enwik8}
cd /data/chandan.singh/misc/ilogs/research/compress
run() { GB_VERSION=ilogs-gpu-v17.1p-s4k GB_SEGMENT=4096 "$@" /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/gb_archive_bench.py $S 64 64/192/mk/g0 --no-base 2>&1 | grep -E '^\{"arm"|Error:' | grep -v KeyError; }
for S in $SETS; do
  run env GB_TAG=ngidx-off ILOGS_NGRAM_INDEX=0
  run env GB_TAG=ngidx-$(basename $A) ILOGS_NGRAM_INDEX=$A
  run env GB_TAG=ngidx-$(basename $B) ILOGS_NGRAM_INDEX=$B
  run env GB_TAG=ngidx-$(basename $B)-gk$G ILOGS_NGRAM_INDEX=$B ILOGS_GATE_K=$G
done
