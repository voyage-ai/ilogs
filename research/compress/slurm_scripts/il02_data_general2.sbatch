#!/usr/bin/env bash
# catalog.GENERAL2 sources (data/agent_logs/general2.py), CPU only: one array task per source builds the session shards from raw
# (build.py; resumes from the per-file .done markers, then general2.xfilter drops fingerprint matches) and tokenizes them (prepare.py).
# Submit from research/compress:  sbatch slurm_scripts/il02_data_general2.sbatch
# A task waits for $GO (created once no other build of these sources is running), so two builds never write one source.
#SBATCH --job-name=il02-data-general2
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH --array=0-4
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%A_%a.out
set -euo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
SRCS=(code_permissive struct_csv struct_json struct_yaml struct_xml)
SRC=${SRCS[$SLURM_ARRAY_TASK_ID]}
GO=${GO:-/data20/chandan.singh/data/agent_logs/logs/general2_go}
cd $LC; echo "start $SRC $(TZ=America/New_York date) on $(hostname)"
until [ -f "$GO" ]; do sleep 30; done
$PY data/agent_logs/build.py $SRC --procs 96
$PY -m ilogs.finetune.prepare --sources $SRC --procs 96
echo "done $SRC $(TZ=America/New_York date)"
