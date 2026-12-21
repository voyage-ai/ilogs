#!/bin/bash
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --mem=400G
#SBATCH --cpus-per-task=40
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-13,voyage-gpu-19,voyage-gpu-31,voyage-gpu-41,voyage-gpu-42
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
# Partial node (--gres=gpu:N, default 2) running the quoted shell commands given as arguments, in order; NGPU is exported.
# Submit from research/classify:  sbatch -J ilal01-<what> --time=HH:MM:SS scripts/legacy/ilal01_node.sbatch "cmd1" "cmd2"
cd ~/misc/ilogs/research/classify
export NGPU=$(echo $CUDA_VISIBLE_DEVICES | tr , "\n" | wc -l)
TZ=America/New_York date
for c in "$@"; do echo "=== $c"; t0=$(date +%s); bash -c "$c"; echo "=== done in $(( $(date +%s) - t0 ))s"; done
TZ=America/New_York date
