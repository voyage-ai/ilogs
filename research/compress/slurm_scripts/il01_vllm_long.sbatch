#!/usr/bin/env bash
# Long-context benchmark on GPU (data/benchmarks/vllm_long_bench.py): Qwen3-0.6B vLLM coder on the two long-benchmark parts,
# one segment length per job (SEGMENT), all inputs of a part in one batch. One H100, vLLM 0.31.0
# enroot image. Submit from research/compress:
#   SEGMENT=2048 sbatch --job-name=il01-vllm-long-seg2048 slurm_scripts/il01_vllm_long.sbatch
# One results file per part and segment length; existing ones are skipped unless FORCE=1.
#SBATCH --job-name=il01-vllm-long
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -euo pipefail
LC=/data/chandan.singh/misc/ilogs
SQSH=/data19/chengchengpei/vllm-openai-v0.31.0.sqsh
HF=/data20/chandan.singh/.cache/huggingface
ENROOT_BASE=""
for d in /scratch /tmp; do
  if [ -d "$d" ] && [ "$(df --output=avail -B1G "$d" | tail -1)" -ge 45 ]; then ENROOT_BASE=$d/$USER; break; fi
done
[ -n "$ENROOT_BASE" ] || { echo "no node-local disk with 45 GB free on $(hostname)"; exit 3; }
ENROOT_LOCAL="$ENROOT_BASE/lp_enroot/$SLURM_JOB_ID"
export ENROOT_DATA_PATH="$ENROOT_LOCAL/data" ENROOT_CACHE_PATH="$ENROOT_LOCAL/cache" ENROOT_TEMP_PATH="$ENROOT_LOCAL/tmp" \
       ENROOT_RUNTIME_PATH="$ENROOT_LOCAL/run" TMPDIR="$ENROOT_LOCAL/tmpdir"
mkdir -p "$ENROOT_DATA_PATH" "$ENROOT_CACHE_PATH" "$ENROOT_TEMP_PATH" "$ENROOT_RUNTIME_PATH" "$TMPDIR"
CONT="lp_${USER}_${SLURM_JOB_ID}"
cleanup() { enroot remove -f "$CONT" >/dev/null 2>&1 || true; rm -rf -- "$ENROOT_LOCAL"; }
trap cleanup EXIT
echo "start $(TZ=America/New_York date) on $(hostname), $(lscpu | grep 'Model name' | sed 's/ \+/ /g')"
enroot create -n "$CONT" "$SQSH"
# MODEL_DIR: a local checkpoint directory (e.g. /data20/chandan.singh/models/ilogs-lm-0.01) instead of the HF cache snapshot of MODEL_ID
MODEL=${MODEL_DIR:-$(ls -d $HF/hub/models--$(echo ${MODEL_ID:-Qwen/Qwen3-0.6B} | sed "s#/#--#")/snapshots/*/ | head -1)}
# ATTN: optional vLLM attention backend (VLLM_ATTENTION_BACKEND, e.g. TRITON_ATTN, FLEX_ATTENTION).
# RUNS: several variants in one job (same GPU), separated by "|"; each is appended to EXTRA, e.g.
#   RUNS="--spec 0|--spec 8|--spec 8 --spec-scope local"
IFS="|" read -ra VARIANTS <<< "${RUNS:- }"
for V in "${VARIANTS[@]}"; do
enroot start --rw --rc /data19/chengchengpei/enroot_exec.rc \
  --env NVIDIA_VISIBLE_DEVICES=all --env HF_HOME=$HF --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
  --env VLLM_CACHE_ROOT=/data20/chandan.singh/.cache/vllm-0.31.0 --env VLLM_BATCH_INVARIANT=${BI:-1} \
  --env VLLM_ENABLE_V1_MULTIPROCESSING=0 ${ATTN:+--env VLLM_ATTENTION_BACKEND=$ATTN} --env ILOGS_PROFILE=${ILOGS_PROFILE:-0} --env ILOGS_DEBUG=${ILOGS_DEBUG:-0} ${ILOGS_DUMP_BITS:+--env ILOGS_DUMP_BITS=$ILOGS_DUMP_BITS} ${ILOGS_TRACE:+--env ILOGS_TRACE=$ILOGS_TRACE --env ILOGS_TRACE_AT=${ILOGS_TRACE_AT:-300} --env ILOGS_TRACE_N=${ILOGS_TRACE_N:-40}} --env PYTHONPATH=$LC --env SLURM_JOB_ID=$SLURM_JOB_ID \
  --mount /data20:/data20 --mount /data19:/data19 --mount $LC:$LC --mount /dev/shm:/dev/shm \
  "$CONT" python3 $LC/data/benchmarks/${SCRIPT:-vllm_long_bench.py} --model "$MODEL" --segment ${SEGMENT:-0} ${BUDGET:+--budget $BUDGET} ${MAXSEQS:+--max-seqs $MAXSEQS} ${OUT:+--out $OUT} ${PRIME:+--prime $PRIME} ${SIZE:+--size $SIZE} ${QUANT:+--quantization $QUANT} ${EXTRA:-} $V \
  ${FORCE:+--force} || echo "variant failed (exit $?): $V"
done
# ENGINE_RUNS: variants of data/benchmarks/engine_bench.py (ilogs/engine/coder.py, no vLLM; the repo .venv on the host,
# same GPU), separated by "|", run after RUNS with the same SEGMENT, SIZE, OUT and EXTRA; ENGINE_MODEL overrides the model
IFS="|" read -ra EVARIANTS <<< "${ENGINE_RUNS:-}"
for V in "${EVARIANTS[@]}"; do
  [ -n "${V// }" ] || continue
  HF_HOME=$HF HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TRITON_CACHE_DIR=$ENROOT_LOCAL/triton SLURM_JOB_ID=$SLURM_JOB_ID \
    $LC/.venv/bin/python $LC/data/benchmarks/engine_bench.py --model "${ENGINE_MODEL:-$MODEL}" --segment ${SEGMENT:-0} \
    ${OUT:+--out $OUT} ${SIZE:+--size $SIZE} ${EXTRA:-} $V ${FORCE:+--force} || echo "variant failed (exit $?): engine $V"
done
echo "end $(TZ=America/New_York date)"
