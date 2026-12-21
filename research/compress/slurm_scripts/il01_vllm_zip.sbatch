#!/usr/bin/env bash
# Parallel-forward zip on GPU (ilogs/engine/vllm_coder.py): zip in one batch-invariant prefill per segment, unzip by forced
# decoding; size, zip / unzip time and round trip (data/benchmarks/vllm_zip.py). Qwen3-0.6B, one H100, vLLM 0.31.0
# enroot image. Submit from research/compress:
#   sbatch slurm_scripts/il01_vllm_zip.sbatch            # default sets: loghub-8k swe_chat-8k pairlogs-8k loghub-full
#   SETS="swe_chat-sessions pairlogs-sessions" sbatch slurm_scripts/il01_vllm_zip.sbatch   # 20-session chat samples
# One results file per set (data/benchmarks/datasets.py); existing sets are skipped unless FORCE=1.
#SBATCH --job-name=il01-vllm-zip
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
MODEL=$(ls -d $HF/hub/models--Qwen--Qwen3-0.6B/snapshots/*/ | head -1)
enroot start --rw --rc /data19/chengchengpei/enroot_exec.rc \
  --env NVIDIA_VISIBLE_DEVICES=all --env HF_HOME=$HF --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
  --env VLLM_CACHE_ROOT=/data20/chandan.singh/.cache/vllm-0.31.0 --env VLLM_BATCH_INVARIANT=1 \
  --env VLLM_ENABLE_V1_MULTIPROCESSING=0 --env PYTHONPATH=$LC --env SLURM_JOB_ID=$SLURM_JOB_ID \
  --mount /data20:/data20 --mount /data19:/data19 --mount $LC:$LC --mount /dev/shm:/dev/shm \
  "$CONT" python3 $LC/data/benchmarks/vllm_zip.py --model "$MODEL" --name qwen3-0.6b --segment ${SEGMENT:-8192} \
  ${SETS:+--sets $SETS} ${FORCE:+--force}
echo "end $(TZ=America/New_York date)"
