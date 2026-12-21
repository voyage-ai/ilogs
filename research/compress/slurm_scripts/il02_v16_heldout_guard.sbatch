#!/usr/bin/env bash
# Held-out guard of archive_gains.Tuner.tune vs the real GB archive outcome (data/agent_logs/results/v16_gains/heldout_guard):
#   SET=heldout_agent ARMS="16384:3e-3 16384:6e-3 16384:1.2e-2" sbatch --job-name=il02-v16guard-agent slurm_scripts/il02_v16_heldout_guard.sbatch
#   TEST=1 sbatch --job-name=il02-v16guard-test slurm_scripts/il02_v16_heldout_guard.sbatch     (tests/test_archive_gains.py)
#SBATCH --job-name=il02-v16guard
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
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
if [ -n "${TEST:-}" ]; then
  $PY -m pytest -q -p no:warnings --tb=short --show-capture=no ${PYTEST_ARGS:-} tests/test_archive_gains.py 2>&1 | grep -vE "Warning|^\s+(from|assert isinstance|and |mlir|tensormap|tot \+=)|^Consider" | tail -40
else
  R=$LC/data/agent_logs/results/v16_gains/heldout_guard
  $PY -P $R/guard_lr.py ${SET:?} $R/${SET}_${TAG:-lr}.json ${ARMS:?} 2>&1 | grep -vE "Token indices|^\s*$"
  chmod a+r $R/*.json 2>/dev/null
fi
echo "end $(TZ=America/New_York date)"
