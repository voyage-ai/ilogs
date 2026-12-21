#!/usr/bin/env bash
# ilogs-gpu-v14.1 containers (full vocabulary) (segments 8K and 32K = the version default) for the Mac int-v3 decoder; main checkout read-only.
#SBATCH --job-name=il03-iv3-v141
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
COM="--base ilogs-gpu-v14.1"
LARGE="enwik8_1.xml enwik8_2.xml enwik8_3.xml enwik8_4.xml enwik8_5.xml enwik8_6.xml enwik8_7.xml Linux_2k.log OpenSSH_2k.log HDFS_2k.log"
for S in 8192 32768; do
  SEG=$([ $S = 32768 ] && echo "" || echo "--segment $S")      # 32K: the version's own build
  $LC/.venv/bin/python $X/xplat/iv2_make_v12.py $COM $SEG --out $O/v141_small_S$S --kb 10 100 2>&1 | grep -vE "Token indices|^\s*$" | tail -4
  $LC/.venv/bin/python $X/xplat/iv2_make_v12.py $COM $SEG --out $O/v141_large_S$S --kb 300 --files $LARGE 2>&1 | grep -vE "Token indices|^\s*$" | tail -4
done
echo "end $(TZ=America/New_York date)"
