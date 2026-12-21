#!/usr/bin/env bash
# Far-attention mass of Qwen3-0.6B-Base at 32K per layer/head plus single-layer windowing NLL cost (ilogs/finetune/attn_mass.py).
# Submit from research/compress: sbatch slurm_scripts/il02_attnmass.sbatch   (smoke: --time 0:20:00 with ARGS="--per-type 1 --abl-layers 2 --out /tmp/x.json")
#SBATCH --job-name=il02-attnmass
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --exclude=voyage-gpu-[1-2]
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
$PY -m ilogs.finetune.attn_mass ${ARGS:-}
echo "end $(TZ=America/New_York date)"
