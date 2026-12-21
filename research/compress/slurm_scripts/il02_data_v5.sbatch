#!/usr/bin/env bash
# Mix v5 data (2026-12-12, corpus ~2x): strict eval / held-out filter of the promoted tokenizer-only agent sources
# (heldout_eval.AGENT_TRAIN_V5; data/agent_logs/agent_train_xfilter.py), then their qwen3_zip32 shards (prepare_zip
# --tokonly-train: same long-segment table and 600M minified-token budget as the 40 catalog.SOURCES, 20M validation tokens,
# Wikipedia / canary documents dropped). CPU only. Submit from research/compress:  sbatch slurm_scripts/il02_data_v5.sbatch
#SBATCH --job-name=il02-corp-v5
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=96
#SBATCH --mem=640G
#SBATCH --time=03:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41,voyage-gpu-8
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -euo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd $LC; echo "start v5 data $(TZ=America/New_York date) on $(hostname)"
[ -s /data20/chandan.singh/data/agent_logs/agent_train_v5_exclude.json ] || $PY data/agent_logs/agent_train_xfilter.py --procs 88  # rerun: delete the json
echo "xfilter done $(TZ=America/New_York date)"
$PY -m ilogs.finetune.prepare_zip --tokonly-train --exclude /data20/chandan.singh/data/agent_logs/agent_train_v5_exclude.json \
    --settings long --out-name qwen3_zip32 --budget 600000000 --val-budget 20000000 --procs 88
echo "done v5 data $(TZ=America/New_York date)"
