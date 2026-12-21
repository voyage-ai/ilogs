#!/usr/bin/env bash
# Token pairs: post job of a heal run (il02_resubmit.sh POST=...; MERGED=<run>/merged): packed eval of the final merge (pair_eval.py, tok and ev segments).
#SBATCH --job-name=il02-pair-post
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41,voyage-gpu-8
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_COMPILE_THREADS=1
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
TAG=$(basename $(dirname $MERGED))$( [ "$(basename $MERGED)" = merged ] || echo _$(basename $MERGED | sed 's/merged_//'))
$PY data/benchmarks/pair_eval.py --model $MERGED --name $TAG ${PERSET:+--perset $PERSET} ${SAVE_DICTS:+--save-dicts $SAVE_DICTS} --mode tok $([ -z "${PERSET:-}" ] || [ -n "${PERSET_EV:-}" ] && echo ev) 2>&1 | grep -vE "Token indices|Warning|warn|^\s+from|cutlass" | tail -30
echo "end $(TZ=America/New_York date)"
