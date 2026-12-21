#!/usr/bin/env bash
# v16 per-archive norm gains (ilogs/finetune/archive_gains.py), int-exact sweep on the held-out engine sets:
#   SET=syslog ARMS="4:1 8:1" sbatch --job-name=il02-v16g-syslog-4 slurm_scripts/il02_v16_gains.sbatch
#   TEST=1 sbatch --job-name=il02-v16g-test slurm_scripts/il02_v16_gains.sbatch      (tests/test_archive_gains.py on a GPU)
# Results: data/agent_logs/results/v16_gains/<SET>_<TAG>.json (TAG defaults to the arms joined by "_").
#SBATCH --job-name=il02-v16g
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=02:00:00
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
  $PY -m pytest -q tests/test_archive_gains.py 2>&1 | tail -20
else
  R=$LC/data/agent_logs/results/v16_gains
  TAG=${TAG:-$(echo ${ARMS:?} | tr ' :' '_e')}
  $PY -P $R/v16_gains_sweep.py ${SET:?} $R/${SET}_${TAG}.json $ARMS 2>&1 | grep -vE "Token indices|^\s*$"
  chmod a+r $R/${SET}_${TAG}.json /data20/chandan.singh/runs/v16_gains/* 2>/dev/null
fi
echo "end $(TZ=America/New_York date)"
