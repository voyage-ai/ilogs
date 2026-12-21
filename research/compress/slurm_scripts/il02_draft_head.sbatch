#!/usr/bin/env bash
# Report 02 Sec. 6.2.4 / 6.6: general speculative draft head (recurrent + slim attention memory) on a frozen trunk
# (ilogs/finetune/draft_head.py), trained on about 60% agent-log + 40% FineWeb-Edu tokens.
# Submit from research/compress:  TRUNK=<merged dir> STEPS=N [MAXMIN=minutes] [EXTRA="--frac 0.25 ..."] sbatch slurm_scripts/il02_draft_head.sbatch
# OUT=<earlier run dir> resumes (head_last.pt). Smoke test: sbatch --gres=gpu:1 --time=0:30:00 with NPROC=1 STEPS=60 EXTRA="--eval-scale 0.1".
#SBATCH --job-name=il02-draft-head
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=800G
#SBATCH --time=02:30:00
#SBATCH --requeue
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false TRITON_DEFAULT_FP_FUSION=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       TORCHINDUCTOR_COMPILE_THREADS=1
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
TRUNK=${TRUNK:-/data20/chandan.singh/runs/lp03_ft/heal_drop8_kd/merged}
OUT=${OUT:-/data20/chandan.singh/runs/lp03_ft/draft_head_$SLURM_JOB_ID}; mkdir -p $OUT   # same OUT after a requeue: resumes
echo "trunk $TRUNK out $OUT steps ${STEPS:-3000} extra ${EXTRA:-}"
$PY -m torch.distributed.run --standalone --nproc_per_node ${NPROC:-8} -m ilogs.finetune.draft_head --out $OUT --trunk $TRUNK \
  --steps ${STEPS:-3000} --max-minutes ${MAXMIN:-0} --eval-every ${EVAL_EVERY:-500} --save-every ${SAVE_EVERY:-250} \
  --log-every ${LOG_EVERY:-20} --B ${B:-4} ${EXTRA:-} 2>&1 | tee -a $OUT/train.out | grep -E '"(eval|data|model|vocab|done|time_budget_stop)"|"step": [0-9]*00,|Error|error|Traceback' | tail -60
echo "end $(TZ=America/New_York date)"
