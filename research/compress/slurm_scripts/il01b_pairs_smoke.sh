#!/bin/bash
# Smoke test of token-pair packing (ilogs/archive/pairs.py) on v17.4-s4k, 8 MB rate_pairlogs, arm 64/192/mk/g0, untrained pair rows
# (rule a). Rows tagged [pairs-smoke-*] -> data/benchmarks/results/v15_gb/bench.jsonl.
cd /data/chandan.singh/misc/ilogs/research/compress
export GB_SEGMENT=4096 GB_VERSION=ilogs-gpu-v17.4-s4k ILOGS_NGRAM_INDEX=0
F="grep -v -e psm_ -e resource_tracker -e cache.rtype -e USDT -e UserWarning -e warn_once"
D=/data20/chandan.singh/models/ilogs-pairs/p4096_a1bg/pairs.npy
for A in "base:" "sh4k-tok:dict=$D,n=4096,seg=tokens,rule=a" "ar4k-ev:dict=archive,n=4096,seg=events,rule=mean"; do
  T=${A%%:*}; P=${A#*:}
  GB_TAG=smoke-$T GB_PAIRS=$P /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/gb_archive_bench.py rate_pairlogs ${MB:-8} 64/192/mk/g0 --no-base 2>&1 | $F | cut -c1-2500
done
