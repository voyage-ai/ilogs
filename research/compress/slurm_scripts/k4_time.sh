#!/bin/bash
# K4 global keys on the H100 engine: v14.1 vs v14.1 with K4 (the engine quantizes the global layers' keys to 4 bits at run time),
# same job, one process per (segment, model). INT=.. MERGED=.. NAME=.. to time another K4 model.
set -ex
cd /data/chandan.singh/misc/ilogs/research/compress
R=/data20/chandan.singh/runs/lp03_ft; M=/data20/chandan.singh/models
B=$R/v141_heal/merged:$M/ilogs-int-v3-l20h-full/model.safetensors
for SEG in ${SEGS:-8192 32768}; do
  /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/layers_time.py v14.1=$B --seg $SEG --mb ${MB:-16} --job $SLURM_JOB_ID
  /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/layers_time.py ${NAME:-v14.1-k4}=${MERGED:-$R/v141_heal/merged}:${INT:-$M/ilogs-int-v3-l20h-full/model.safetensors}:k4 --seg $SEG --mb ${MB:-16} --job $SLURM_JOB_ID
done
