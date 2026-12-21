#!/usr/bin/env bash
# code_python (catalog.GENERAL2, general2.PY_SHARDS), CPU only: build the session shards from the 20 raw stackv2 shards
# (build.py: .py files, licence / generated / vendored / held-out / Wikimedia / code_permissive-copy filters, then
# general2.xfilter drops every file with any eval or held-out fingerprint) and tokenize them into tokens/qwen3_min (prepare.py).
# Submit from research/compress:  sbatch slurm_scripts/il02_data_code_python.sbatch
#SBATCH --job-name=il02-data-code-python
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=96
#SBATCH --mem=200G
#SBATCH --time=03:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -euo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd $LC; echo "start code_python $(TZ=America/New_York date) on $(hostname)"
$PY data/agent_logs/build.py code_python --procs 32
$PY -m ilogs.finetune.prepare --sources code_python --procs 96
echo "done code_python $(TZ=America/New_York date)"
