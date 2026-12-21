#!/usr/bin/env bash
# v15 GB archive (version 2, vocabulary mask) of 24 MB of CLP logs with ilogs-gpu-v14.1 for the Mac decoder.
#SBATCH --job-name=il03-iv3-l14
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
for VER in ilogs-gpu-v15.3 ilogs-gpu-v15-l14; do $LC/.venv/bin/python $X/xplat/iv2_make_gb.py --version $VER --files  /data20/chandan.singh/data/agenttrove64/at_00.txt /data20/chandan.singh/data/agenttrove64/at_01.txt /data20/chandan.singh/data/agenttrove64/at_02.txt /data20/chandan.singh/data/agenttrove64/at_03.txt /data20/chandan.singh/data/agenttrove64/at_04.txt /data20/chandan.singh/data/agenttrove64/at_05.txt /data20/chandan.singh/data/agenttrove64/at_06.txt /data20/chandan.singh/data/agenttrove64/at_07.txt /data20/chandan.singh/data/agenttrove64/at_08.txt /data20/chandan.singh/data/agenttrove64/at_09.txt /data20/chandan.singh/data/agenttrove64/at_10.txt /data20/chandan.singh/data/agenttrove64/at_11.txt /data20/chandan.singh/data/agenttrove64/at_12.txt /data20/chandan.singh/data/agenttrove64/at_15.txt --kb 1000 --marker 151669 --out $O/${VER}_at14 2>&1 | grep -vE "Token indices|^\s*$|arn" | tail -2; done
echo "end $(TZ=America/New_York date)"
