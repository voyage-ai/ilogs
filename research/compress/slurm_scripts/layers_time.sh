#!/bin/bash
# Fewer-layer engine timing: build the int-v3 file of a finetune checkpoint (if missing), then time it against v14.1 in the same job,
# one process per (segment, model) (a second engine in one process runs out of memory: module globals keep the first alive).
# LYR=l16 STEP=2000 sbatch ... (checkpoint /data20/chandan.singh/runs/lp03_ft/lyr_$LYR/merged_step$STEP)
set -ex
cd /data/chandan.singh/misc/ilogs/research/compress
R=/data20/chandan.singh/runs/lp03_ft; M=/data20/chandan.singh/models
SRC=$R/lyr_$LYR/merged_step$STEP; INT=$M/ilogs-int-v3-$LYR-s$STEP
[ -f $INT/model.safetensors ] || /data/chandan.singh/misc/ilogs/.venv/bin/python -m ilogs_research.finetune.intv3_tools build --src $SRC --out $INT --vocab 151669 --note "speed timing of lyr_$LYR step $STEP"
for SEG in ${SEGS:-8192 32768}; do
  for MOD in v14.1=$R/v141_heal/merged:$M/ilogs-int-v3-l20h-full/model.safetensors $LYR-s$STEP=$SRC:$INT/model.safetensors; do
    /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/layers_time.py $MOD --seg $SEG --mb ${MB:-16} --job $SLURM_JOB_ID
  done
done
