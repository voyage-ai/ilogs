#!/usr/bin/env bash
# v14-probe containers (v13's coder + ilogs-int-v3-probe, segments 8K and 32K) for the Mac int-v3 decoder; main checkout read-only.
#SBATCH --job-name=il03-iv3-v14p
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data/chandan.singh/misc/ilogs/research/compress/slurm_scripts/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; X=/data20/chandan.singh/worktrees/ilogs-xplat; O=/data20/chandan.singh/runs/iv3
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname) main $(git -C $LC rev-parse --short HEAD)"
COM="--base ilogs-gpu-v13 --model-dir /data20/chandan.singh/runs/lp03_ft/v14_p1_v12 --int-model /data20/chandan.singh/models/ilogs-int-v3-probe/model.safetensors --label v14-probe"
LARGE="enwik8_1.xml enwik8_2.xml enwik8_3.xml enwik8_4.xml enwik8_5.xml enwik8_6.xml enwik8_7.xml Linux_2k.log OpenSSH_2k.log HDFS_2k.log"
for S in 8192 32768; do
  $LC/.venv/bin/python $X/xplat/iv2_make_v12.py $COM --segment $S --out $O/v14p_small_S$S --kb 10 100 2>&1 | grep -vE "Token indices|^\s*$" | tail -4
  $LC/.venv/bin/python $X/xplat/iv2_make_v12.py $COM --segment $S --out $O/v14p_large_S$S --kb 300 --files $LARGE 2>&1 | grep -vE "Token indices|^\s*$" | tail -4
done
echo "end $(TZ=America/New_York date)"
