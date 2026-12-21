#!/usr/bin/env bash
# Parallel zip on GPU, step 1: are vLLM's prefill and decode logprobs bitwise identical (VLLM_BATCH_INVARIANT=1 vs
# stock, with and without chunked prefill)? Qwen3-0.6B and Qwen3.5-0.8B, one H100, vLLM 0.31.0 enroot image, one engine
# per run (data/benchmarks/vllm_bitwise.py), then a comparison. Submit from research/compress:
#   sbatch slurm_scripts/il01_vllm_bitwise.sbatch
#SBATCH --job-name=il01-vllm-bitwise
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -euo pipefail
LC=/data/chandan.singh/misc/ilogs
SQSH=/data19/chengchengpei/vllm-openai-v0.31.0.sqsh
HF=/data20/chandan.singh/.cache/huggingface
OUT=$LC/data/benchmarks/results/vllm_bitwise
RUN_DIR=/data20/chandan.singh/runs/lp01_vllm_bitwise/$SLURM_JOB_ID
mkdir -p "$OUT" "$RUN_DIR"
# Container rootfs needs a node-local disk with room (/data20 rejects some file names in the image, e.g. a backslash).
ENROOT_BASE=""
for d in /scratch /tmp; do
  if [ -d "$d" ] && [ "$(df --output=avail -B1G "$d" | tail -1)" -ge 45 ]; then ENROOT_BASE=$d/$USER; break; fi
done
[ -n "$ENROOT_BASE" ] || { echo "no node-local disk with 45 GB free on $(hostname): $(df -h /scratch /tmp | tr '\n' ' ')"; exit 3; }
ENROOT_LOCAL="$ENROOT_BASE/lp_enroot/$SLURM_JOB_ID"
export ENROOT_DATA_PATH="$ENROOT_LOCAL/data" ENROOT_CACHE_PATH="$ENROOT_LOCAL/cache" ENROOT_TEMP_PATH="$ENROOT_LOCAL/tmp" \
       ENROOT_RUNTIME_PATH="$ENROOT_LOCAL/run" TMPDIR="$ENROOT_LOCAL/tmpdir"
mkdir -p "$ENROOT_DATA_PATH" "$ENROOT_CACHE_PATH" "$ENROOT_TEMP_PATH" "$ENROOT_RUNTIME_PATH" "$TMPDIR"
CONT="lp_${USER}_${SLURM_JOB_ID}"
cleanup() { enroot remove -f "$CONT" >/dev/null 2>&1 || true; rm -rf -- "$ENROOT_LOCAL"; }
trap cleanup EXIT
echo "start $(TZ=America/New_York date) on $(hostname)"
enroot create -n "$CONT" "$SQSH"
snap() { ls -d $HF/hub/models--${2:-Qwen}--$1/snapshots/*/ | head -1; }
run() {  # name model-dir args...
  local name=$1 model=$2; shift 2
  echo "=== $name $* $(TZ=America/New_York date +%T)"
  enroot start --rw --rc /data19/chengchengpei/enroot_exec.rc \
    --env NVIDIA_VISIBLE_DEVICES=all --env HF_HOME=$HF --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
    --env VLLM_CACHE_ROOT=/data20/chandan.singh/.cache/vllm-0.31.0 \
    --mount /data20:/data20 --mount /data19:/data19 --mount $LC:$LC --mount /dev/shm:/dev/shm \
    "$CONT" python3 $LC/data/benchmarks/vllm_bitwise.py --model "$model" --name "$name" --out "$OUT" --rescore-dir "$RUN_DIR" "$@" \
    > "$RUN_DIR/${name}_$(echo "$*" | tr ' -' '__').log" 2>&1 || echo "FAILED: $name $* (log in $RUN_DIR)"
}
# STAGE=1 (job 2648808): short prompts, both models. STAGE=2: Qwen3-0.6B only (vLLM 0.31 refuses batch invariance for
# Qwen3.5's Gated DeltaNet layers), 1,500-token prompts, prefill alone vs batched, three token budgets.
# STAGE=3: SmolLM2-135M and gpt2, batch-invariant, short prompts (why their GPU-coder round trip fails).
if [ "${STAGE:-2}" = 1 ]; then
  for m in Qwen3-0.6B; do  # Qwen3.5-0.8B was also run here (job 2648808); not rerun
    name=$(echo $m | tr 'A-Z' 'a-z'); dir=$(snap $m)
    run $name "$dir" --config bi
    run $name "$dir" --config bi --chunk 256
    run $name "$dir" --config default
  done
elif [ "$STAGE" = 3 ]; then  # models whose GPU-coder round trip failed (data/benchmarks/vllm_models.py)
  run smollm2-135m "$(snap SmolLM2-135M HuggingFaceTB)" --config bi
  run gpt2 "$(snap gpt2 openai-community)" --config bi
else
  dir=$(snap Qwen3-0.6B)
  run qwen3-0.6b "$dir" --config bi --prompt 1500 --budget 16384
  run qwen3-0.6b "$dir" --config bi --prompt 1500 --chunk 1024
  run qwen3-0.6b "$dir" --config bi --prompt 1500 --chunk 256
  run qwen3-0.6b "$dir" --config default --prompt 1500 --budget 16384
fi
enroot start --rw --rc /data19/chengchengpei/enroot_exec.rc --mount $LC:$LC --mount /data20:/data20 "$CONT" \
  python3 $LC/data/benchmarks/vllm_bitwise.py --compare "$OUT" --rescore-dir "$RUN_DIR" || true
echo "end $(TZ=America/New_York date)"
