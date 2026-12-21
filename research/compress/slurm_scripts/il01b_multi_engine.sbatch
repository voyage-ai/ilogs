#!/usr/bin/env bash
# Several vLLM engines on one GPU (report 01b v6): N copies of the same vllm_long_bench.py run at once, each its own process
# (own Python host thread, gpu memory share MEM), to test whether unzip is host-bound per process. Submit from research/compress:
#   NPROC="1 2 4" MODEL_DIR=... SEGMENT=2048 EXTRA="..." sbatch slurm_scripts/il01b_multi_engine.sbatch
#SBATCH --job-name=il01b-v6-multi
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=01:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-34,voyage-gpu-41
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
echo "start $(TZ=America/New_York date) on $(hostname)"
enroot create -n "$CONT" "$SQSH"
for N in ${NPROC:-1 2 4}; do
  MEM=$(python3 -c "print(round(0.85 / $N - 0.01, 3))")
  echo "== N=$N engines, gpu memory $MEM each, start $(TZ=America/New_York date +%T)"
  pids=()
  for i in $(seq 1 $N); do
    enroot start --rw --rc /data19/chengchengpei/enroot_exec.rc \
      --env NVIDIA_VISIBLE_DEVICES=all --env HF_HOME=$HF --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
      --env VLLM_CACHE_ROOT=/data20/chandan.singh/.cache/vllm-0.31.0 --env VLLM_BATCH_INVARIANT=1 \
      --env VLLM_ENABLE_V1_MULTIPROCESSING=0 --env PYTHONPATH=$LC --env SLURM_JOB_ID=$SLURM_JOB_ID \
      --mount /data20:/data20 --mount /data19:/data19 --mount $LC:$LC --mount /dev/shm:/dev/shm \
      "$CONT" python3 $LC/data/benchmarks/vllm_long_bench.py --model "$MODEL_DIR" --segment $SEGMENT --gpu-mem $MEM \
      --out ${OUT}/n${N}_p${i} --force ${EXTRA} > $ENROOT_LOCAL/log_n${N}_p${i}.txt 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p || echo "process failed"; done
  for i in $(seq 1 $N); do echo "-- N=$N p$i"; grep -E "^wrote|Error" $ENROOT_LOCAL/log_n${N}_p${i}.txt | cut -c1-220; done
done
echo "end $(TZ=America/New_York date)"
