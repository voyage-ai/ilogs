#!/usr/bin/env bash
# Held-out raw input sets for engine timing (data/benchmarks/heldout_engine.py): sbatch slurm_scripts/il02_heldout_engine.sbatch
#SBATCH --job-name=il02-heldout-engine
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=96
#SBATCH --mem=400G
#SBATCH --time=03:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -euo pipefail
LC=/data/chandan.singh/misc/ilogs
export PYTHONPATH=$LC HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
$LC/.venv/bin/python data/benchmarks/heldout_engine.py --procs 96 ${ARGS:-}
echo "end $(TZ=America/New_York date)"
