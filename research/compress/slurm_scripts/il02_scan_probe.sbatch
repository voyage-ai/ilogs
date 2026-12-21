#!/usr/bin/env bash
# il02-scan (2026-12-12, report 01c Sec. 4): one GPU; ARGS are data/benchmarks/scan_probe.py's (drop / init / score), e.g.
#   ARGS="drop --model $R/kvw16_B/merged" sbatch slurm_scripts/il02_scan_probe.sbatch
#   ARGS="init --model $R/kvw16_B/merged --layers 13 --name S1 --out $R/scan_S1_start" sbatch --job-name=il02-scan-init slurm_scripts/il02_scan_probe.sbatch
#SBATCH --job-name=il02-scan-probe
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
$PY data/benchmarks/scan_probe.py $ARGS 2>&1 | grep -vE "Token indices|Warning|warn|^\s+from|cutlass|mlir|cute\.|AddressSpace|element_type"
echo "end $(TZ=America/New_York date)"
