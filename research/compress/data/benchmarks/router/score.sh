#!/bin/bash
# One-GPU scoring job of router.py: sbatch data/benchmarks/router/score.sh TAG MODEL [--drop i,j] [SET ...]
#SBATCH -p P4
#SBATCH --qos=p4_qos
#SBATCH --gres=gpu:1
#SBATCH -N1 -n1 -c16
#SBATCH --mem=160G
#SBATCH --time=3:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-34,voyage-gpu-41
#SBATCH -o slurm_scripts/slurm_logs/%x_%j.out
cd /data/chandan.singh/misc/ilogs/research/compress
export HF_HOME=/data20/chandan.singh/cache/hf
TAG=$1; MODEL=$2; shift 2
/data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/router/router.py score "$TAG" "$MODEL" "$@"
