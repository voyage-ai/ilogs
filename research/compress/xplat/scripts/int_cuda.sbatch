#!/bin/bash
# H100 check of the integer model: gemm exactness, logits/bounds hash, tests (incl. deferred redo), and xzip round
# trips of xplat/results/t8k.txt at S = 512 and 1024 (zip + unzip timed, sha256 printed for cross-device comparison).
#SBATCH --job-name=il03-int-cuda
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --exclude=voyage-gpu-[1-2]
#SBATCH --output=/data/chandan.singh/misc/ilogs/research/compress/slurm_scripts/slurm_logs/%x_%j.out
set -euo pipefail
SQSH=/data19/chengchengpei/vllm-openai-v0.31.0.sqsh
for d in /scratch /tmp; do [ -d "$d" ] && [ "$(df --output=avail -B1G "$d" | tail -1)" -ge 45 ] && { B=$d/$USER; break; }; done
L="$B/lp_enroot/$SLURM_JOB_ID"; export ENROOT_DATA_PATH="$L/data" ENROOT_CACHE_PATH="$L/cache" ENROOT_TEMP_PATH="$L/tmp" ENROOT_RUNTIME_PATH="$L/run" TMPDIR="$L/tmpdir"
mkdir -p "$ENROOT_DATA_PATH" "$ENROOT_CACHE_PATH" "$ENROOT_TEMP_PATH" "$ENROOT_RUNTIME_PATH" "$TMPDIR"
C="ilx_${USER}_${SLURM_JOB_ID}"; trap 'enroot remove -f "$C" >/dev/null 2>&1 || true; rm -rf -- "$L"' EXIT
enroot create -n "$C" "$SQSH"
OUT=/data20/chandan.singh/runs/il03/cuda_$SLURM_JOB_ID; mkdir -p "$OUT"
CMD=${CMD:-"python3 xplat/gemm_exact_check.py && python3 xplat/test_int.py hash --device cuda && python3 xplat/test_int.py tests --device cuda && for S in 512 1024; do python3 xplat/xzip.py zip xplat/results/t8k.txt $OUT/t8k.\$S.ilx --segment \$S --device cuda && python3 xplat/xzip.py unzip $OUT/t8k.\$S.ilx $OUT/t8k.\$S.out --device cuda && cmp xplat/results/t8k.txt $OUT/t8k.\$S.out && echo roundtrip ok S=\$S && sha256sum $OUT/t8k.\$S.ilx; done"}
enroot start --rw --rc /data19/chengchengpei/enroot_exec.rc --env NVIDIA_VISIBLE_DEVICES=all --mount /data20:/data20 "$C" \
  bash -c "cd /data20/chandan.singh/worktrees/ilogs-xplat && export ILOGS_INT_MODEL=/data20/chandan.singh/models/ilogs-int-v1 && nvidia-smi -L && $CMD"
