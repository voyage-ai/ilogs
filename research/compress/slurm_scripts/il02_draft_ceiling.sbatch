#!/usr/bin/env bash
# Draft ceiling (data/benchmarks/results/draft_ceiling/draft_ceiling.py, gpu stage): int v15b argmax / p_max / bits per position
# of the held-out GB streams (agent, syslog; S = 8K, 32K). Then on CPU: python draft_ceiling.py sim
#SBATCH --job-name=il02-draft-ceiling
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
umask 022
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false TRITON_DEFAULT_FP_FUSION=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
for SET in agent syslog; do for S in ${SS:-8192 32768}; do
  $PY -P data/benchmarks/results/draft_ceiling/draft_ceiling.py gpu $SET $S 2>&1 | grep -vE "Token indices|^\s*$"
done; done
chmod a+r /data20/chandan.singh/runs/draft_ceiling/* 2>/dev/null
echo "end $(TZ=America/New_York date)"
