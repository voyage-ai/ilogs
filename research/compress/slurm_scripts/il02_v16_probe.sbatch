#!/usr/bin/env bash
# v16 probes (data/benchmarks/v16_probes.py): graded windows (A) and logit lens (C) on v15b, 1 GPU, no training.
# Submit from research/compress: CMD="window lo8_512 --engine" sbatch --job-name=il02-v16-<tag> slurm_scripts/il02_v16_probe.sbatch
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_COMPILE_THREADS=1
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
$PY data/benchmarks/v16_probes.py $CMD 2>&1 | grep -vE "Token indices|Warning|warn|^\s+from|cutlass|mlir_func|AddressSpace" | tail -40
echo "end $(TZ=America/New_York date)"
