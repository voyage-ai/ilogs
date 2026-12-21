#!/usr/bin/env bash
# specx task 4 (data/benchmarks/specx/proto.py SET MB): CPU-drafter prototype vs today's unzip on one GB archive, exactness by sha
#SBATCH --job-name=il02-specx-proto
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
umask 022
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false TRITON_DEFAULT_FP_FUSION=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"; nvidia-smi --query-gpu=name --format=csv,noheader
$PY -P data/benchmarks/specx/proto.py "$@" 2>&1 | grep -vE "Token indices|^\s*$|DivmodMigration"
echo "end $(TZ=America/New_York date)"
