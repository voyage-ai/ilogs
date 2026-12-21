#!/usr/bin/env bash
# Zip / unzip wall time for every report-01 Table 1 method on its inputs (data/benchmarks/timing.py), one CPU job so all
# methods run on the same node, one at a time. No GPU: the ilogs codec is CPU-only. Submit from research/compress:
#   sbatch slurm_scripts/il01_timing.sbatch
#SBATCH --job-name=il01-timing
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -euo pipefail
cd /data/chandan.singh/misc/ilogs
export HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset HF_HUB_CACHE
echo "start $(TZ=America/New_York date) on $(hostname)"
.venv/bin/python data/benchmarks/timing.py --threads 4 ${DATA:+--data $DATA} ${FORCE:+--force} ${ONLY:+--only $ONLY} ${OUTDIR:+--outdir $OUTDIR} ${FILES:+--files $FILES} ${LLM:+--llm $LLM}  # one results/timing/<set>.json per dataset; DATA="loghub-8k ..." to pick sets
echo "end $(TZ=America/New_York date)"
