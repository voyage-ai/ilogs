#!/bin/bash
# MoE feasibility (one GPU): steady unzip step breakdown of ilogs-gpu-v17.6-s4k on rate_pairlogs and rate_enwik8 (64 MB, 4K
# segments), then the grouped int8 GEMM bench at the step's rows. Results in data/benchmarks/results/moe/.
cd /data/chandan.singh/misc/ilogs/research/compress
export GB_SEGMENT=4096
F="grep -v -e psm_ -e resource_tracker -e cache.rtype -e USDT -e UserWarning -e warn_once"
/data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/moe_grouped_gemm_bench.py 4014 8028 2>&1 | $F
for S in rate_pairlogs rate_enwik8; do
  [ -f data/benchmarks/results/moe/step_$S.json ] || ILOGS_ENGINE_PROF=1 /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/moe_step_prof.py ilogs-gpu-v17.6-s4k $S 64 2>&1 | $F
done
