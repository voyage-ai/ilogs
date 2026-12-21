#!/usr/bin/env bash
# il02-kvw (2026-12-12): data/benchmarks/kvw_probe.py on 1 H100: per-KV-head windows in the training forward vs report 01c's
# head-split rate diagnostic on v27g, then an unhealed re-rank of the kept full heads on v28q. Submit: sbatch slurm_scripts/il02_kvw_probe.sbatch [v27g v28q]
#SBATCH --job-name=il02-kvw-probe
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
$PY data/benchmarks/kvw_probe.py "$@" 2>&1 | grep -vE "Token indices|Warning|warn|^\s+from|cutlass|mlir|cute\.|AddressSpace|element_type"
echo "end $(TZ=America/New_York date)"
