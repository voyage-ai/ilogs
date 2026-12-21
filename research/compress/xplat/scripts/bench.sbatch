#!/bin/bash
# bench_xplat.py on a Linux node: DEV=cuda (1 H100) or DEV=cpu (CPU only, submit with --gres=gpu:0 --cpus-per-task=16).
#   sbatch --export=ALL,DEV=cuda xplat/scripts/bench.sbatch
#   sbatch --export=ALL,DEV=cpu --gres=gpu:0 --cpus-per-task=16 --job-name=il03-bench-cpu --time=06:00:00 xplat/scripts/bench.sbatch
# STEPS (default "env run cross") selects the bench_xplat.py subcommands; ARGS is appended to each (e.g. "--S 256 512").
# PRE: commands run first in the repo (e.g. "python3 xplat/selfcheck.py --device cuda --force"). XPLAT_CACHE is
# job-local (the container's home may not be writable), so the self-check runs in every job.
# Results: xplat/results/bench/linux_$DEV/. CPU at 16 cores is slow (loghub-10k S=512 unzip 3,045 s): use 64.
#SBATCH --job-name=il03-bench-cuda
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --exclude=voyage-gpu-[1-2]
#SBATCH --output=/data/chandan.singh/misc/ilogs/research/compress/slurm_scripts/slurm_logs/%x_%j.out
set -euo pipefail
DEV=${DEV:-cuda}; STEPS=${STEPS:-env run cross}
SQSH=/data19/chengchengpei/vllm-openai-v0.31.0.sqsh
for d in /scratch /tmp; do [ -d "$d" ] && [ "$(df --output=avail -B1G "$d" | tail -1)" -ge 45 ] && { B=$d/$USER; break; }; done
L="$B/lp_enroot/$SLURM_JOB_ID"; export ENROOT_DATA_PATH="$L/data" ENROOT_CACHE_PATH="$L/cache" ENROOT_TEMP_PATH="$L/tmp" ENROOT_RUNTIME_PATH="$L/run" TMPDIR="$L/tmpdir"
mkdir -p "$ENROOT_DATA_PATH" "$ENROOT_CACHE_PATH" "$ENROOT_TEMP_PATH" "$ENROOT_RUNTIME_PATH" "$TMPDIR"
C="ilx_${USER}_${SLURM_JOB_ID}"; trap 'enroot remove -f "$C" >/dev/null 2>&1 || true; rm -rf -- "$L"' EXIT
enroot create -n "$C" "$SQSH"
RUN=""
for s in $STEPS; do RUN="$RUN python3 xplat/bench_xplat.py $s --machine linux --device $DEV ${ARGS:-} &&"; done
enroot start --rw --rc /data19/chengchengpei/enroot_exec.rc --env NVIDIA_VISIBLE_DEVICES=all --mount /data20:/data20 "$C" \
  bash -c "cd /data20/chandan.singh/worktrees/ilogs-xplat && export ILOGS_INT_MODEL=/data20/chandan.singh/models/ilogs-int-v1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK XPLAT_CACHE=$L/xcache && nproc && python3 -c 'import torch, tokenizers, platform; print(\"torch\", torch.__version__, \"tokenizers\", tokenizers.__version__, platform.python_version())' && ${PRE:-true} && $RUN true"
