#!/usr/bin/env bash
# Report 02 Sec. 4: smoke test and throughput / MFU of the LoRA fine-tune of Qwen3-0.6B-Base (ilogs/finetune).
# 1) parity check vs transformers (check_model.py), 2) short training runs on 1 GPU and on all GPUs of the node.
# Submit from research/compress:  sbatch slurm_scripts/il02_ft_smoke.sbatch   (GPUS=8 by default via --gres)
#SBATCH --job-name=il02-ft-smoke
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --time=01:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -euo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1
RUNS=/data20/chandan.singh/runs/lp03_ft
[ "${SKIP_CHECK:-0}" = 1 ] || $PY -m ilogs.finetune.check_model 2>&1 | grep -E "CHECK|Error|error" | tail -5
SRC=${SRC:-"hermes_traces swarmeval nemotron_search bcp_search"}
COMMON="--sources $SRC --steps ${STEPS:-60} --log-every 10 --eval-every 100000 --eval-tokens 300000 --save-every 0 --warmup 10 ${EXTRA:-}"
rm -rf $RUNS/smoke_1gpu $RUNS/smoke_8gpu
$PY -m torch.distributed.run --standalone --nproc_per_node 1 -m ilogs.finetune.train --out $RUNS/smoke_1gpu $COMMON 2>&1 | grep -vE "^\s*$" | tail -12
$PY -m torch.distributed.run --standalone --nproc_per_node 8 -m ilogs.finetune.train --out $RUNS/smoke_8gpu $COMMON 2>&1 | grep -vE "^\s*$" | tail -12
echo "end $(TZ=America/New_York date)"
