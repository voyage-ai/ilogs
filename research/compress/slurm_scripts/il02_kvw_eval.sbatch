#!/usr/bin/env bash
# il02-kvw arm eval (1 GPU, 2026-12-12): quality_diag.py score at 4,096 and 8,192 events + pair_eval.py --mode ev (ev4096 per set),
# then data/benchmarks/v28q_table.py (% vs v27g, pair_v26p4096, v28q and the native control kvw_C). Submit: MERGED=$R/kvw_A/merged sbatch slurm_scripts/il02_kvw_eval.sbatch
# (il02_kvw.sh POST= runs it on each arm's final merge.) SEGS (default "4096 8192"): quality_diag segment lengths, e.g. "8192 16384" (kvw16). Tag: the run dir name (kvw_A), or kvw_A_step<N> for merged_step<N>.
#SBATCH --job-name=il02-kvw-eval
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
B=$(basename $MERGED); RUNN=$(basename $(dirname $MERGED)); TAG=$RUNN$([ "$B" = merged ] || echo _${B#merged_})
F="Token indices|Warning|warn|^\s+from|cutlass|mlir|cute\.|AddressSpace|element_type"
$PY data/benchmarks/quality_diag.py score --model $MERGED --name $TAG --seg ${SEGS:-4096 8192} ${QD_EXTRA:-} 2>&1 | grep -vE "$F" | tail -12
[ "${NO_PAIR_EVAL:-0}" = 1 ] || $PY data/benchmarks/pair_eval.py --model $MERGED --name $TAG --mode ev 2>&1 | grep -vE "$F" | tail -8   # NO_PAIR_EVAL=1 (il02-sink): quality_diag only; QD_EXTRA: extra quality_diag args (--save-bits)
$PY data/benchmarks/v28q_table.py $TAG
echo "end $(TZ=America/New_York date)"
