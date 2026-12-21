#!/usr/bin/env bash
# Group model pilot (report 01c Sec. 2.1; ilogs/finetune/group_model.py). ARGS: the group_model arguments; NPROC > 1 runs torchrun.
#   1-GPU check:  sbatch --gres=gpu:1 --cpus-per-task=12 --mem=160G --time=00:30:00 --job-name=il02-group-check --export=ALL,ARGS="check --B 16 [--local-prev]" slurm_scripts/il02_group.sbatch
#   train:        sbatch --gres=gpu:8 --cpus-per-task=96 --mem=800G --job-name=il02-group-b16 --export=ALL,NPROC=8,ARGS="train --B 16 --out /data20/chandan.singh/runs/lp03_ft/group_b16" ...
#   eval (1 GPU): ARGS="eval --run /data20/chandan.singh/runs/lp03_ft/group_b16"
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       TORCHINDUCTOR_COMPILE_THREADS=1 TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID
mkdir -p $TORCHINDUCTOR_CACHE_DIR $TRITON_CACHE_DIR
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname) args: $ARGS"
if [ "${NPROC:-1}" -gt 1 ]; then $PY -m torch.distributed.run --standalone --nproc_per_node $NPROC -m ilogs.finetune.group_model $ARGS
else $PY -m ilogs.finetune.group_model $ARGS; fi
echo "end $(TZ=America/New_York date)"
