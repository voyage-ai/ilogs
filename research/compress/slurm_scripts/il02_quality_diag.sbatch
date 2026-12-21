#!/usr/bin/env bash
# Quality diagnostics (data/benchmarks/quality_diag.py): one 1-GPU job runs the quality_diag.py argument lines in $RUNS (one per line).
# Submit from research/compress: RUNS=$'score --model DIR --name TAG --seg 4096 8192\nint ...' sbatch --job-name=il02-qdiag-<tag> slurm_scripts/il02_quality_diag.sbatch
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41,voyage-gpu-8
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_COMPILE_THREADS=1
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
while IFS= read -r line; do
  [ -z "$line" ] && continue
  echo ">> $line ($(TZ=America/New_York date +%H:%M:%S))"
  $PY data/benchmarks/quality_diag.py $line 2>&1 | grep -vE "Token indices|Warning|warn|^\s+from|cutlass" | tail -30
done <<< "$RUNS"
echo "end $(TZ=America/New_York date)"
