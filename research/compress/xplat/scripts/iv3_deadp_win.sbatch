#!/usr/bin/env bash
# v15 GB archive (version 2, vocabulary mask) of 24 MB of CLP logs with ilogs-gpu-v14.1 for the Mac decoder.
#SBATCH --job-name=il03-iv3-deadp
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data/chandan.singh/misc/ilogs/research/compress/slurm_scripts/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; X=/data20/chandan.singh/worktrees/ilogs-xplat; O=/data20/chandan.singh/runs/iv3
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname) main $(git -C $LC rev-parse --short HEAD)"
COM="--base ilogs-gpu-v14.1"
DEADP_WIN=1 $LC/.venv/bin/python $X/xplat/probes/iv_deadp.py /data20/chandan.singh/models/ilogs-int-v3-l20h-full/model.safetensors /data20/chandan.singh/runs/lp03_ft/v141_heal/merged/tokenizer.json cuda > $X/xplat/results/iv3/ab/deadp_win.json
echo "end $(TZ=America/New_York date)"
