#!/usr/bin/env bash
# v15 exploration: long segments (32K / 64K / 128K) with capped global attention (ilogs/finetune/longseg_eval.py).
# Docs frozen in data/agent_logs/results/longseg_sets.json (run `longseg_eval --build` first, CPU).
# Submit from research/compress:  ARGS="--arm a b_g8k_s4 --S 131072" sbatch --job-name=il02-v15-<tag> slurm_scripts/il02_v15_longseg.sbatch
#SBATCH --job-name=il02-v15
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false TRITON_DEFAULT_FP_FUSION=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       TORCHINDUCTOR_COMPILE_THREADS=1
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
$PY -m ilogs.finetune.longseg_eval ${ARGS:?ARGS="--arm ... --S ..."} 2>&1 | grep -vE "Token indices|^\s*$" | tail -40
echo "end $(TZ=America/New_York date)"
