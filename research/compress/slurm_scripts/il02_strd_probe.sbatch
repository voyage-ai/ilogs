#!/usr/bin/env bash
# il02-strd (2026-12-12): strd_probe.py check (stride off = committed code, Arm S / L rules exact) and the unhealed costs of Arm S / L
# on v19 (kvw16_B) at 8,192 and 16,384 events (quality_diag.py score of strd_probe.py dirs' $R/strd_<arm>_unhealed/merged), then v28q_table.py.
# SNAP: `git archive HEAD` of the code before the stride change (check (a)). Submit: SNAP=<dir> sbatch slurm_scripts/il02_strd_probe.sbatch
#SBATCH --job-name=il02-strd-probe
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41,voyage-gpu-8
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python; R=/data20/chandan.singh/runs/lp03_ft
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_COMPILE_THREADS=1
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
F="Token indices|Warning|warn|^\s+from|cutlass|mlir|cute\.|AddressSpace|element_type"
$PY data/benchmarks/strd_probe.py check ${SNAP:+--snap $SNAP} 2>&1 | grep -vE "$F" | tail -60
for ARM in ${ARMS:-S L}; do
    $PY data/benchmarks/quality_diag.py score --model $R/strd_${ARM}_unhealed/merged --name strd_${ARM}_unhealed --seg 8192 16384 2>&1 | grep -vE "$F" | tail -10
done
$PY data/benchmarks/v28q_table.py $(for ARM in ${ARMS:-S L}; do echo strd_${ARM}_unhealed; done)
echo "end $(TZ=America/New_York date)"
