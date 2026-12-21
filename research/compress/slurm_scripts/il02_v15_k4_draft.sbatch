#!/usr/bin/env bash
# v15 int-v4 K4 draft (ilogs/finetune/intv4_k4_draft.py): CMD="vector --model M --out J --devices cpu cuda" or CMD="compare --model M --out J"
# Submit from research/compress: CMD="..." sbatch --job-name=il02-v15-k4<tag> slurm_scripts/il02_v15_k4_draft.sbatch
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_COMPILE_THREADS=1
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
$PY -m ilogs.finetune.intv4_k4_draft $CMD 2>&1 | grep -vE "Token indices|Warning|^\s+from|cutlass" | tail -30
echo "end $(TZ=America/New_York date)"
