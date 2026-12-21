#!/usr/bin/env bash
# v15w512 checks before the heal (1 GPU): the per-layer window kernel tests (tests/test_window_mask.py), the training path vs the eval
# override and a backward pass (data/benchmarks/layer_windows_check.py), and the v15b int-v3 rebuild with no new flags from ISO (a copy of
# HEAD plus only the window change; sha must stay 6beb9bde...). Submit from research/compress: ISO=<tree> sbatch slurm_scripts/il02_v16_win_check.sbatch
#SBATCH --job-name=il02-v16-wincheck
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python; R=/data20/chandan.singh/runs/lp03_ft
export TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_COMPILE_THREADS=1
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
PYTHONPATH=$LC $PY -m pytest -q tests/test_window_mask.py 2>&1 | tail -3
PYTHONPATH=$LC $PY data/benchmarks/layer_windows_check.py 2>&1 | grep -vE "Token indices|Warning|warn|^\s+from|cutlass|mlir_func|AddressSpace" | tail -8
if [ -n "${ISO:-}" ]; then
  O=/data20/chandan.singh/tmp/v15b_rebuild; rm -rf $O
  (cd $ISO && PYTHONPATH=$ISO $PY -m ilogs.finetune.intv3_ref build --src $R/v15b_heal/merged --out $O --vocab 151669 --input-rows 151669 2>&1 | tail -2)
  sha256sum $O/model.safetensors 2>/dev/null || ls $O
fi
echo "end $(TZ=America/New_York date)"
