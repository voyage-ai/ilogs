#!/usr/bin/env bash
# il02-gen (1 GPU, 2026-12-13): generalization panel (data/benchmarks/gen_panel.py score) of one model, then quality_diag score on pairlogs / enwik8 (Fig. 2a context) on the frozen held-out
# sample (results/gen_panel/manifest.json). Submit: MODEL=DIR NAME=TAG [INT_TAG=tag] [SEGS="16384 32768"] [QD=0] sbatch slurm_scripts/il02_gen_panel.sbatch
#SBATCH --job-name=il02-gen
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41,voyage-gpu-8
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
F="Token indices|Warning|warn|^\s+from|cutlass|mlir|cute\.|AddressSpace|element_type|^\s*$"
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname) model $MODEL name $NAME"
$PY data/benchmarks/gen_panel.py score --model $MODEL --name $NAME ${INT_TAG:+--int-tag $INT_TAG} ${SEGS:+--seg $SEGS} 2>&1 | grep -vE "$F"
# in-distribution context for the table: quality_diag score (Fig. 2a sets) at 4K events, skipped when present (QD=0: skip)
[ "${QD:-1}" = 1 ] && $PY data/benchmarks/quality_diag.py score --model $MODEL --name $NAME --sets pairlogs enwik8 2>&1 | grep -vE "$F"
echo "end $(TZ=America/New_York date)"
