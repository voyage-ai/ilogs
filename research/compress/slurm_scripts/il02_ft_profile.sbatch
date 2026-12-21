#!/usr/bin/env bash
# Report 02 Sec. 4: CUDA-time breakdown of the LoRA fine-tune step (train.py --profile), stock varlen and FA4, 1 GPU each.
#SBATCH --job-name=il02-ft-profile
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=00:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false TRITON_DEFAULT_FP_FUSION=1 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $LC; RUNS=/data20/chandan.singh/runs/lp03_ft/profile_$SLURM_JOB_ID; mkdir -p $RUNS
COMMON="--sources hermes_traces swarmeval nemotron_search bcp_search --steps 40 --log-every 10 --eval-every 0 --save-every 0 --warmup 10 --attn varlen --B 3 --profile 30"
CUDA_VISIBLE_DEVICES=0 $PY -m torch.distributed.run --standalone --master-port 29500 --nproc_per_node 1 -m ilogs.finetune.train --out $RUNS/varlen $COMMON > $RUNS/varlen.out 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY -m torch.distributed.run --standalone --master-port 29501 --nproc_per_node 1 -m ilogs.finetune.train --out $RUNS/fa4 $COMMON --fa4 > $RUNS/fa4.out 2>&1 &
wait
for v in varlen fa4; do echo "== $v"; head -60 $RUNS/$v/profile.txt | cut -c1-200; done
