#!/usr/bin/env bash
# p == 0 V-skip probe (data/benchmarks/zero_skip.py): kernel check on a short segment, then the counts at 8K event segments.
# Submit from research/compress: sbatch --job-name=il02-zero-skip slurm_scripts/il02_zero_skip.sbatch
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41,voyage-gpu-8
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
[ -f data/benchmarks/results/zero_skip/check.json ] || $PY data/benchmarks/zero_skip.py check --T 1024
$PY data/benchmarks/zero_skip.py run --seg 8192 --segs 6
$PY data/benchmarks/zero_skip.py run --seg 16384 --segs 3
$PY data/benchmarks/zero_skip.py summary --seg 8192
$PY data/benchmarks/zero_skip.py summary --seg 16384
echo "end $(TZ=America/New_York date)"
