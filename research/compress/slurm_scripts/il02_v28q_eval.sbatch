#!/usr/bin/env bash
# v28q merge eval (1 GPU): quality_diag.py score at 4,096 and 8,192 events + pair_eval.py --mode ev (ev4096 per set), then
# data/benchmarks/v28q_table.py (% vs v27g and pair_v26p4096). Submit: MERGED=$R/v28q_heal/merged_step5000 sbatch --job-name=il02-v28q-eval-5k slurm_scripts/il02_v28q_eval.sbatch
# (il02_resubmit.sh POST= runs it on the final merge.) Tag: v28q (merged) or v28q_step<N>.
#SBATCH --job-name=il02-v28q-eval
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
B=$(basename $MERGED); TAG=v28q$([ "$B" = merged ] || echo _${B#merged_})
F="Token indices|Warning|warn|^\s+from|cutlass|mlir|cute\.|AddressSpace|element_type"
$PY data/benchmarks/quality_diag.py score --model $MERGED --name $TAG --seg 4096 8192 2>&1 | grep -vE "$F" | tail -12
$PY data/benchmarks/pair_eval.py --model $MERGED --name $TAG --mode ev 2>&1 | grep -vE "$F" | tail -8
$PY data/benchmarks/v28q_table.py $TAG
echo "end $(TZ=America/New_York date)"
