#!/bin/bash
# MoE feasibility (one GPU): MoEfication of the v17.6-s4k float model (data/benchmarks/moe_fication.py); a 2-segment smoke run
# (written to $CLAUDE_JOB_DIR-free scratch) first, then the full run into data/benchmarks/results/moe/moefication.json.
cd /data/chandan.singh/misc/ilogs/research/compress
F="grep -v -e psm_ -e resource_tracker -e cache.rtype -e USDT -e UserWarning -e warn_once"
mkdir -p /scratch/$USER
MOE_OUT=/scratch/$USER/moe_smoke_$SLURM_JOB_ID.json timeout 900 /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/moe_fication.py --ne 1 --nf 2 --sets pairlogs 2>&1 | $F | tail -40
/data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/moe_fication.py --ne 32 --nf 8 2>&1 | $F
