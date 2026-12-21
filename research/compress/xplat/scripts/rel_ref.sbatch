#!/bin/bash
#SBATCH --job-name=il03-relref
#SBATCH --partition=P4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-8,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/relref/%x_%j.log
# Release-code reference archives (main HEAD snapshot $S, released model files) for the Mac backend check (ilogs/mac):
# API archive config (fmt 1, compact, size tiers) on x1_code / x2_multiling, and the bench layout (--fmt0, 8K) on rate_pairlogs_64.
S=/data20/chandan.singh/runs/relref/snap_efb756e3
LC=/data/chandan.singh/misc/ilogs
H=/data20/chandan.singh/data/h100eval
R=/data20/chandan.singh/runs/relref
I=/data20/chandan.singh/xplat_h100eval_index
cd $S
export PYTHONPATH=$S
PY=$LC/.venv/bin/python
L="--version ilogs-gpu-v21-long-window --model /data20/chandan.singh/runs/lp03_ft/v7l_lr6/merged --int-model /data20/chandan.singh/models/ilogs-lm-long/model.safetensors"
$PY rel_ref.py --api --files $H/x1_code --ref $I/v21_api_x1_code --out $R/v21_api_x1_code
$PY rel_ref.py --api --files $H/x2_multiling --out $R/v21_api_x2_multiling
$PY rel_ref.py --api $L --files $H/x1_code --out $R/v21l_api_x1_code
$PY rel_ref.py --files $H/rate_pairlogs_64 --ref $I/v21_s8k_rate_pairlogs_64 --out $R/v21_s8k_rate_pairlogs_64
echo RELREF_DONE
