#!/usr/bin/env bash
# Report 02 Sec. 7 (ilogs-lm-0.03) smoke test on 1 GPU of the coder-pipeline training path (tokens/qwen3_zip_smoke from
# `prepare_zip --out-name qwen3_zip_smoke --budget 3000000 --sources hermes_traces mast swe_chat termgrade`):
# 1) --eval-only of ilogs-lm-0.02 (legacy bench_* must match its run log; new zbench_* sets),
# 2) teacher mode: 28-layer full FT from the base, agent rows CE, "general" rows (mast as a stand-in) distilled from the base,
# 3) student mode: 18 layers (keep_drop10) healed with KD from the pilot. Peak memory and tokens/s are in the train lines.
# Submit from research/compress:  sbatch slurm_scripts/il02_zip_smoke.sbatch
#SBATCH --job-name=il02-zip-smoke
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false TRITON_DEFAULT_FP_FUSION=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       TORCHINDUCTOR_COMPILE_THREADS=1
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
RUNS=/data20/chandan.singh/runs/lp03_ft; PILOT=$RUNS/pilot_2656665/merged
BASE=$(ls -d /data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/ | head -1)
SRC="hermes_traces mast termgrade"; O=$RUNS/smoke_zip_$SLURM_JOB_ID
RUN="$PY -m torch.distributed.run --standalone --nproc_per_node 1 -m ilogs.finetune.train --tok-root qwen3_zip_smoke --sources $SRC --attn fa4 --rank 0"
FILT='"event": "(data|model|eval|train|done)|Error|error|Traceback'
[ "${SKIP_EVAL:-0}" = 1 ] || $RUN --out $O/eval --model ${EVAL_MODEL:-/data20/chandan.singh/models/ilogs-lm-0.02} --eval-only --eval-tokens 300000 2>&1 | grep -E "$FILT" | cut -c1-6000
TR="--general mast --general-share 0.45 --cuts 0.33 --steps ${STEPS:-40} --warmup 5 --log-every 10 --eval-every 0 --save-every 0 --full-ft --B ${B:-3}"
$RUN --out $O/teacher --model $BASE --general-teacher $BASE --lr 3e-5 $TR 2>&1 | grep -E "$FILT" | cut -c1-1500
$RUN --out $O/student --model $PILOT --teacher $PILOT --keep-layers $RUNS/prune_scan_2659815/keep_drop10.json --lr 1e-4 $TR 2>&1 | grep -E "$FILT" | cut -c1-1500
echo "end $(TZ=America/New_York date)"
