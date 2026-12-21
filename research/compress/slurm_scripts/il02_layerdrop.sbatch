#!/usr/bin/env bash
# Untrained layer-drop probes on v18wc (data/benchmarks/layerdrop_probes.py): splice damage (marker B, S 16K / 32K) per arm, arms run in turn.
# Submit from research/compress: ARMS="ref d0 d2" sbatch --job-name=il02-ldrop-<n> slurm_scripts/il02_layerdrop.sbatch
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
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_COMPILE_THREADS=1
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
$PY data/benchmarks/layerdrop_probes.py run $ARMS 2>&1 | grep -vE "Token indices|Warning|warn|^\s+from|cutlass|mlir|AddressSpace|element_type"
echo "end $(TZ=America/New_York date)"
