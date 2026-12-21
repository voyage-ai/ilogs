#!/usr/bin/env bash
# Token pairs: packed eval (data/benchmarks/pair_eval.py), bits per original byte on enwik8 / PairLogs / heldout agent / syslog residual streams.
# Submit from research/compress: MODEL=<merged dir> NAME=<tag> [EXTRA="--mode tok ev" | "--pairs <dict dir> --init untied"] sbatch --job-name=il02-pair-eval-<tag> slurm_scripts/il02_pair_eval.sbatch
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
$PY data/benchmarks/pair_eval.py --model $MODEL --name $NAME ${EXTRA:-} 2>&1 | grep -vE "Token indices|Warning|warn|^\s+from|cutlass" | tail -30
echo "end $(TZ=America/New_York date)"
