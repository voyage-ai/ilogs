#!/usr/bin/env bash
# heldout_code2 (non-Python held-out code from stackv2 shard 763), CPU only: cut and overlap-check the files
# (data/agent_logs/heldout_code2.py, needs code_python built), then freeze the new set in heldout_sets.json (only that set).
# Submit from research/compress:  sbatch slurm_scripts/il02_data_heldout_code2.sbatch
#SBATCH --job-name=il02-data-heldout-code2
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=96
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -euo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
sha1sum data/agent_logs/results/heldout_sets.json
$PY data/agent_logs/heldout_code2.py --procs 96
$PY -m ilogs.finetune.heldout_eval --build-only --only heldout_code2 --procs 96
sha1sum data/agent_logs/results/heldout_sets.json
echo "done $(TZ=America/New_York date)"
