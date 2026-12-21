#!/usr/bin/env bash
# v26s10 after the heal (submitted by drive_v26.sh with MERGED=<run>/merged): 4K bits vs v24w, int build (meta k4_layers),
# test vector (short / long / 8,192-token wrap), engine ring check. data/benchmarks/v26_package.py. PKG_ARGS="--k8-eval NAME": K8 eval of MERGED only
#SBATCH --job-name=il02-v26p-post
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41,voyage-gpu-8
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_COMPILE_THREADS=1
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
$LC/.venv/bin/python data/benchmarks/v26_package.py --merged ${MERGED:-/data20/chandan.singh/runs/lp03_ft/v26s10_heal/merged} ${PKG_STEPS:+--steps $PKG_STEPS} ${PKG_ARGS:-} 2>&1 | grep -vE "Token indices|Warning|warn|^\s+from|cutlass|mlir|AddressSpace|memspace"
echo "end $(TZ=America/New_York date)"
