#!/usr/bin/env bash
# Mix v6 agent data (2026-12-13, corpus 2x v5): strict eval / held-out filter of the 48 promoted tokenizer-only agent sources
# heldout_eval.AGENT_TRAIN_V6 (data/agent_logs/agent_train_xfilter.py --version v6: the v5 targets + all of researcharena), then their
# qwen3_zip32 shards (prepare_zip --tokonly-train --train-set v6, 300M minified training tokens and 20M validation tokens per
# source, Wikipedia / canary documents dropped). New source directories only. CPU only. Two halves of the source list on two
# jobs (PART=0 runs the filter first; PART=1 waits for its output). Submit from research/compress:
#   (PROCS=24 when a worker runs out of memory on the largest documents; the build resumes)
#   sbatch --export=ALL,PART=0 slurm_scripts/il02_data_v6_agent.sbatch; sbatch --export=ALL,PART=1 slurm_scripts/il02_data_v6_agent.sbatch
#SBATCH --job-name=il02-corp6-agent
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=96
#SBATCH --mem=640G
#SBATCH --time=04:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41,voyage-gpu-8
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -euo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
EX=/data20/chandan.singh/data/agent_logs/agent_train_v6_exclude.json
cd $LC; echo "start v6 agent data part ${PART} $(TZ=America/New_York date) on $(hostname)"
if [ "${PART}" = 0 ]; then
  [ -s $EX ] || $PY data/agent_logs/agent_train_xfilter.py --version v6 --procs 88  # rerun: delete the json
  echo "xfilter done $(TZ=America/New_York date)"
else
  until [ -s $EX ]; do sleep 60; done
fi
SRCS=$($PY -c "
import sys; sys.path.insert(0, 'data/agent_logs'); import catalog
s = list(catalog.TRAIN_V6); print(' '.join(s[${PART}::2]))")
$PY -m ilogs.finetune.prepare_zip --tokonly-train --train-set v6 --exclude $EX --sources $SRCS \
    --settings long --out-name qwen3_zip32 --budget 300000000 --val-budget 20000000 --procs ${PROCS:-88}
echo "done v6 agent data part ${PART} $(TZ=America/New_York date)"
