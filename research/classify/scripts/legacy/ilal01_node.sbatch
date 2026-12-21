#!/bin/bash
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --cpus-per-task=176
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-13,voyage-gpu-19,voyage-gpu-31,voyage-gpu-41,voyage-gpu-42
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
# Whole 8-GPU node running the quoted shell commands given as arguments, in order (see ilal01_gpus.sbatch for partial nodes).
# Submit from research/classify:  sbatch -J ilal01-<what> --time=HH:MM:SS scripts/legacy/ilal01_node.sbatch "cmd1" "cmd2"
cd ~/misc/ilogs/research/classify
TZ=America/New_York date
for c in "$@"; do echo "=== $c"; t0=$(date +%s); bash -c "$c"; echo "=== done in $(( $(date +%s) - t0 ))s"; done
TZ=America/New_York date
