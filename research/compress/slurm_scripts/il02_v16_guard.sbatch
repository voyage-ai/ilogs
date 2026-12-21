#!/usr/bin/env bash
# v16 zip-time gains guard (held-back slice decides gains on/off, and the lr in {2e-3, 4e-3}), int-exact:
#   CHUNKS="syslog src:syslog/nezha_rca" sbatch --job-name=il02-v16guard-a slurm_scripts/il02_v16_guard.sbatch
# Results: data/agent_logs/results/v16_gains/guard/chunks/<chunk>.json (script: .../guard/v16_guard_eval.py)
#SBATCH --job-name=il02-v16guard
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
umask 022
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false TRITON_DEFAULT_FP_FUSION=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       TORCHINDUCTOR_COMPILE_THREADS=1
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
R=$LC/data/agent_logs/results/v16_gains/guard
$PY -P $R/v16_guard_eval.py $R/chunks ${CHUNKS:?} 2>&1 | grep -vE "Token indices|^\s*$"
chmod a+r $R/chunks/*.json 2>/dev/null
echo "end $(TZ=America/New_York date)"
