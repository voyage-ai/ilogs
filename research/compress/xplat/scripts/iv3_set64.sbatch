#!/usr/bin/env bash
# Fig. 2b common set (64 AgentTrove files, 1 MB each): ilogs-gpu-v14.1 GB archive (no marker) and ilogs-gpu-v15.3 per-input containers for the Mac decoder.
#SBATCH --job-name=il03-iv3-set64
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
FILES=$(ls /data20/chandan.singh/data/agenttrove64/at_*.txt)
$LC/.venv/bin/python $X/xplat/iv2_make_gb.py --version ilogs-gpu-v14.1 --files $FILES --kb 1000 --out $O/ilogs-gpu-v14.1_at64gb 2>&1 | grep -vE "Token indices|^\s*$|arn" | tail -2
$LC/.venv/bin/python $X/xplat/iv2_make_v12.py --base ilogs-gpu-v15.3 --out $O/ilogs-gpu-v15.3_at64pi --kb 1000 --files $FILES 2>&1 | grep -vE "Token indices|^\s*$|arn" | tail -3
echo "end $(TZ=America/New_York date)"
