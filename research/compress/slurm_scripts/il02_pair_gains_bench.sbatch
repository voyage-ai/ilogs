#!/bin/bash
# Per-archive gains on a pair version (archive_gains.py pair-aware tuner): gb_archive_bench SET MB with the version's gains
# (64/192/mk) and without (/g0), exact round trip. Submit: VER=<version> SET=<set> MB=16 sbatch slurm_scripts/il02_pair_gains_bench.sbatch
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=01:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41,voyage-gpu-8
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
cd /data/chandan.singh/misc/ilogs
export PYTHONPATH=$PWD HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
       TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID
echo "start $(TZ=America/New_York date) on $(hostname)"
GB_VERSION=$VER GB_SEGMENT=4096 .venv/bin/python data/benchmarks/gb_archive_bench.py $SET ${MB:-16} 64/192/mk 64/192/mk/g0 --no-base 2>&1 | grep -vE "Warn|warn|Token indices|cutlass|^\s+from" | tail -40
echo "end $(TZ=America/New_York date)"
