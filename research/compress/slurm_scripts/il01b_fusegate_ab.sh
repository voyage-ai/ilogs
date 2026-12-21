#!/bin/bash
# A/B of the fused gated step (ILOGS_FUSE_GATE 0 vs 1, interleaved ABAB in one process; data/benchmarks/fuse_gate_ab.py) for
# v17.4-s4k on rate_pairlogs and rate_enwik8 64 MB, 4K segments, arm 64/192/mk/g0. Rows -> data/benchmarks/results/v15_gb/bench.jsonl.
cd /data/chandan.singh/misc/ilogs/research/compress
export GB_SEGMENT=4096 GB_VERSION=${GB_VERSION:-ilogs-gpu-v17.4-s4k}
F="grep -v -e psm_ -e resource_tracker -e cache.rtype -e ^Traceback -e USDT -e UserWarning -e warn_once"
for S in rate_pairlogs rate_enwik8; do
  /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/fuse_gate_ab.py $S 64 ${PAIRS:-2} 2>&1 | $F
done
