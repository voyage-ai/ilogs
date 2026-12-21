#!/usr/bin/env bash
# ilogs-gpu-v12 containers for the Mac int-v2 decoder (xplat/iv2_make_v12.py), main checkout's venv and code read-only.
#SBATCH --job-name=il03-iv2-v12L
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data/chandan.singh/misc/ilogs/research/compress/slurm_scripts/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; X=/data20/chandan.singh/worktrees/ilogs-xplat
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
$LC/.venv/bin/python $X/xplat/iv2_make_v12.py --out /data20/chandan.singh/runs/iv2/v12_large --kb 300 --files enwik8_1.xml enwik8_2.xml enwik8_3.xml enwik8_4.xml enwik8_5.xml enwik8_6.xml enwik8_7.xml Linux_2k.log OpenSSH_2k.log HDFS_2k.log 2>&1 | grep -vE "Token indices|^\s*$" | tail -60
echo "end $(TZ=America/New_York date)"
