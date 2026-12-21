#!/usr/bin/env bash
# E8: attention-free MLP draft head on frozen v10 (s2_main_h), train then stepping eval (ilogs/finetune/draft_mlp.py).
# First (CPU, login node): python -m ilogs.finetune.draft_mlp prep --out $OUT
# Submit from research/compress:  OUT=<run dir> MINUTES=15 [EXTRA="--max-steps 30"] sbatch slurm_scripts/il02_e8_draft_mlp.sbatch
#SBATCH --job-name=il02-e8-draft-mlp
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       TORCHINDUCTOR_COMPILE_THREADS=1
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
OUT=${OUT:-/data20/chandan.singh/runs/lp03_ft/e8_mlp}
$PY -m ilogs.finetune.draft_mlp train --out $OUT --minutes ${MINUTES:-15} ${EXTRA:-} 2>&1 | tee -a $OUT/train.out | grep --line-buffered -vE 'Warning|warn'
echo "end $(TZ=America/New_York date)"
