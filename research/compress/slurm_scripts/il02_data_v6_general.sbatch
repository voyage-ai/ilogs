#!/usr/bin/env bash
# Mix v6 general data (2026-12-13): code_python2 (more permissive stackv2 Python, general2.PY2_SHARDS, shard 763 held out) and
# multiling_fw2b (more FineWeb-2 row groups, none of multiling_fw2's). One array task per source: build.py (licence / Wikipedia /
# held-out / canary filters and eval fingerprints; general2.xfilter drops any matched document) and prepare.py (tokens/qwen3_min).
# New source directories only. CPU only. Submit from research/compress:  sbatch slurm_scripts/il02_data_v6_general.sbatch
#SBATCH --job-name=il02-corp6-gen
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=96
#SBATCH --mem=640G
#SBATCH --time=04:00:00
#SBATCH --array=0-1
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41,voyage-gpu-8
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%A_%a.out
set -euo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
SRCS=(code_python2 multiling_fw2b)
SRC=${SRCS[$SLURM_ARRAY_TASK_ID]}
[ "$SRC" = multiling_fw2b ] && until [ -s /data20/chandan.singh/data/agent_logs/raw/multiling_fw2b/_download_log.json ]; do sleep 60; done  # download (login node) finished
cd $LC; echo "start $SRC $(TZ=America/New_York date) on $(hostname)"
$PY data/agent_logs/build.py $SRC --procs 96
$PY -m ilogs.finetune.prepare --sources $SRC --procs ${PREP_PROCS:-96} --keep-workers
echo "done $SRC $(TZ=America/New_York date)"
