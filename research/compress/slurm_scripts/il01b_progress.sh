#!/bin/bash
# EngineCoder.progress hook: same bytes with a callback set, callback sane, one H100.
# sbatch -J il01b-progress -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=200G --time=00:30:00 \
#   --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41 \
#   -o slurm_scripts/slurm_logs/%x_%j.out slurm_scripts/il01b_progress.sh
set -u
cd /data/chandan.singh/misc/ilogs/research/compress
export HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
       TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_${SLURM_JOB_ID:-x}
nvidia-smi -L
/data/chandan.singh/misc/ilogs/.venv/bin/python -P tests/progress_hook_check.py ${CODERS:-ilogs-gpu-v20.2 ilogs-gpu-v20.3}
