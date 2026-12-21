#!/usr/bin/env bash
# v15b draft head eval (ilogs/finetune/draft_eval_v15b.py): float vs int-engine hidden, held-out agent / syslog GB streams,
# PairLogsLong, enwik8 at 8K.  HEAD=<head.pt> OUT=<json> [SEGS=128] sbatch slurm_scripts/il02_draft_eval.sbatch
#SBATCH --job-name=il02-draft-eval
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
umask 022
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false TRITON_DEFAULT_FP_FUSION=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_COMPILE_THREADS=1
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
$PY -P -m ilogs.finetune.draft_eval_v15b --head ${HEAD:?} --out ${OUT:?} --segs ${SEGS:-128} --seg ${SEG:-8192} ${EXTRA:-} 2>&1 | grep -vE "Token indices|DeprecationWarning|_compile=True|^\s*$"
echo "end $(TZ=America/New_York date)"
