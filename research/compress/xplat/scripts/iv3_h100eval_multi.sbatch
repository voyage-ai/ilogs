#!/usr/bin/env bash
# H100 reference archives for the Mac (v21 protocol): several sets of one config in one job (one GPU), each written as
# iv3_h100eval.sbatch would (iv2_make_gb.py --archive-config). Env: SNAP, VER, SEG (or empty), TAG, SETS (space separated),
# FMT0=1 (--fmt0: the per-GB bench's layout, --segment applies at any size). Output dirs $O/${TAG}_$SET.
#SBATCH --job-name=il03-iv3-h100multi
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-8,voyage-gpu-41
#SBATCH --output=/data/chandan.singh/misc/ilogs/research/compress/slurm_scripts/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; X=/data20/chandan.singh/worktrees/ilogs-xplat; O=/data20/chandan.singh/runs/iv3/h100eval
export PYTHONPATH=$SNAP TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false ILOGS_GAINS_DROP_PCT=100
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname) code $SNAP ($(head -1 $SNAP/SNAPSHOT)) VER=$VER SEG=$SEG TAG=$TAG FMT0=${FMT0:-0}"
for SET in $SETS; do
  echo "== $SET $(TZ=America/New_York date)"
  $LC/.venv/bin/python $X/xplat/iv2_make_gb.py --version $VER ${SEG:+--segment $SEG} --archive-config ${FMT0:+--fmt0} --kb 0 --set $SET \
      $( [ -d /data20/chandan.singh/data/h100eval/$SET ] && echo --files /data20/chandan.singh/data/h100eval/$SET/*.txt || echo --mb 64 ) --out $O/${TAG}_$SET 2>&1 | grep -vE "Token indices|^\s*$|arn" | tail -6
done
echo "end $(TZ=America/New_York date)"
