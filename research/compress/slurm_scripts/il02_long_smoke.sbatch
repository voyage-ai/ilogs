#!/usr/bin/env bash
# Report 02 Sec. 7 smoke test on 1 GPU of long-context training (units up to 32,768 tokens; tokens/qwen3_zip32_smoke from
# `prepare_zip --settings long --out-name qwen3_zip32_smoke --budget 6000000 --val-budget 1000000 --sources hermes_traces mast termgrade swe_rebench_lb`):
# 1) --eval-only --long-eval of ilogs-lm-0.02 (bits per token by position at S = 32,768),
# 2) teacher mode (28 layers, full FT from the base): agent rows KD from the base at alpha 0.2, general rows (mast as a stand-in) at 0.5,
# 3) the same with plain CE on agent rows, 4) student mode: 18 layers (keep_drop10), KD from the pilot.
# Long rows are B x T tokens (one per micro-batch). Peak memory and tokens/s are in the train lines.
# Submit from research/compress:  sbatch slurm_scripts/il02_long_smoke.sbatch   (CODE=<dir> runs another copy of the package)
#SBATCH --job-name=il02-long-smoke
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python; CODE=${CODE:-$LC}
export PYTHONPATH=$CODE TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false TRITON_DEFAULT_FP_FUSION=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       TORCHINDUCTOR_COMPILE_THREADS=1
cd $CODE; echo "start $(TZ=America/New_York date) on $(hostname), code $CODE"
RUNS=/data20/chandan.singh/runs/lp03_ft; PILOT=$RUNS/pilot_2656665/merged
BASE=$(ls -d /data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/ | head -1)
SRC="hermes_traces mast termgrade swe_rebench_lb"; O=$RUNS/smoke_long_$SLURM_JOB_ID
RUN="$PY -m torch.distributed.run --standalone --nproc_per_node 1 -m ilogs.finetune.train --tok-root qwen3_zip32_smoke --sources $SRC --attn fa4 --rank 0"
FILT='"event": "(data|model|eval|train|done)|Error|error|Traceback'
show() { grep -E "$FILT" | sed -E 's/"(sources|tokens_per_source|ratios|kept_layers|caps)": (\[[^]]*\]|\{[^}]*\}), //g' | cut -c1-2600; }
[ "${SKIP_EVAL:-0}" = 1 ] || $RUN --out $O/eval --model ${EVAL_MODEL:-/data20/chandan.singh/models/ilogs-lm-0.02} --eval-only --long-eval --eval-tokens 300000 --B 2 2>&1 | show
TR="--general mast --general-share 0.3 --cuts 0.33 --steps ${STEPS:-60} --warmup 5 --log-every 10 --eval-every 0 --save-every 0 --full-ft"
$RUN --out $O/teacher_kd --model $BASE --teacher $BASE --kd-alpha 0.2 --general-teacher $BASE --general-kd-alpha 0.5 --lr 3e-5 --B 2 $TR 2>&1 | show
$RUN --out $O/teacher_ce --model $BASE --general-teacher $BASE --lr 3e-5 --B 2 $TR 2>&1 | show
$RUN --out $O/student --model $PILOT --teacher $PILOT --keep-layers $RUNS/prune_scan_2659815/keep_drop10.json --lr 1e-4 --B ${SB:-3} $TR 2>&1 | show
echo "end $(TZ=America/New_York date)"
