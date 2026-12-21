#!/bin/bash
#SBATCH --job-name=il02-vec-l14s
#SBATCH --partition=P4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/lp03_ft/lyr_l14s/vec_%j.log
cd /data/chandan.singh/misc/ilogs
.venv/bin/python -m ilogs.finetune.intv3_ref vector --model /data20/chandan.singh/models/ilogs-int-v3-l14s/model.safetensors \
  --out data/agent_logs/results/v11/int_v3_l14s_test_vector.json --devices cpu cuda
