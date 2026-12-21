#!/usr/bin/env bash
# v11 E4 eval-time check: the int-v2 formats with static calibrated scales and the polynomial P (intfmt.py), on both E4 arms,
# every 5th packed row, main view. Each arm is scored unquantized (ref) and with the full int-v2 candidate (kc8+qc16+v8+ppoly+x8+a8+d8).
#SBATCH --job-name=il02-v11-e4-intfmt
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python; R=/data20/chandan.singh/runs/lp03_ft
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false TORCHINDUCTOR_COMPILE_THREADS=1
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
ILOGS_INTFMT=ref,kc8+qc16+v8+ppoly+x8+a8+d8,ref,kc8+qc16+v8+ppoly+x8+a8+d8 ILOGS_INTFMT_EVERY=5 $PY -m ilogs.finetune.intfmt --main-only \
  --models e4i_ref=$R/e4_qat_int/merged e4i_full=$R/e4_qat_int/merged e4f_ref=$R/e4_qat_fp8/merged e4f_full=$R/e4_qat_fp8/merged 2>&1 | grep -vE "Token indices|^\s*$" | tail -40
echo "end $(TZ=America/New_York date)"
