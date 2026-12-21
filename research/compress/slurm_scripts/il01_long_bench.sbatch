#!/usr/bin/env bash
# Long-context benchmark (data/benchmarks/long_bench.py): one (part, config) per job, SmolLM2-135M on CPU. Submit from research/compress:
#   [SIZE=1m] PART=enwik8 CONFIG=baseline sbatch --job-name=il01-long-enwik8-baseline slurm_scripts/il01_long_bench.sbatch
#SBATCH --job-name=il01-long
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -euo pipefail
cd /data/chandan.singh/misc/ilogs
export HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset HF_HUB_CACHE
echo "start $(TZ=America/New_York date) on $(hostname)"
.venv/bin/python data/benchmarks/long_bench.py --part $PART --config $CONFIG --threads ${THREADS:-8} --size ${SIZE:-100k} ${FORCE:+--force}
echo "end $(TZ=America/New_York date)"
