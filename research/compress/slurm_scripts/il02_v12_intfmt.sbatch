#!/usr/bin/env bash
# v12 static-scale gate: the int-v2 formats with static calibrated scales and the polynomial P (intfmt.py), every 5th packed row,
# main view (S 8,192) and by-position view (S 32,768). v11 (s2_l20h) unquantized, v12 (v12_intqat) unquantized and with the full
# int-v2 candidate (kc8+qc16+v8+ppoly+x8+a8+d8). Gate: v12 full against v11 ref at most +0.5% on every set at 8K and 32K.
#SBATCH --job-name=il02-v12-intfmt
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=02:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python; R=/data20/chandan.singh/runs/lp03_ft
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false TORCHINDUCTOR_COMPILE_THREADS=1
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
# v12 full goes first so the static scales are calibrated on v12 (intfmt calibrates on the first model it loads). About 1.5 h on
# 1 GPU; the reported run was three jobs (2665278 for v11, 2665282 and 2665283 for v12), each calibrating on its own first model.
ILOGS_INTFMT=kc8+qc16+v8+ppoly+x8+a8+d8,ref,ref ILOGS_INTFMT_EVERY=5 $PY -m ilogs.finetune.intfmt --no-sens --no-seg \
  --models v12g_full=$R/v12_intqat/merged v12g_ref=$R/v12_intqat/merged v12g_v11ref=$R/s2_l20h/merged 2>&1 | grep -vE "Token indices|^\s*$" | tail -40
echo "end $(TZ=America/New_York date)"
