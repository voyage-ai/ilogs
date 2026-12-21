#!/usr/bin/env bash
# Segment-cut policies for the Mac decoder (Fable round 3 idea 1): v13's coder + the final int-v3 model (ilogs-int-v3-l20h-p1),
# uniform S = 8192 / 32768 vs balanced S = 32768 cuts vs a 32-stream budget (floor 4,096 tokens), on the small set (10 files,
# 10 and 100 KB) and a 1 MB set (PairLogs OpenCode session + enwik8_0, 1 MB each). Cut policy: xplat/iv2_make_v12.py --cuts.
#SBATCH --job-name=il03-iv3-cuts
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data/chandan.singh/misc/ilogs/research/compress/slurm_scripts/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; X=/data20/chandan.singh/worktrees/ilogs-xplat; O=/data20/chandan.singh/runs/iv3/cuts
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname) main $(git -C $LC rev-parse --short HEAD)"
COM="--base ilogs-gpu-v13 --model-dir /data20/chandan.singh/runs/lp03_ft/v14_heal/merged --int-model /data20/chandan.singh/models/ilogs-int-v3-l20h-p1/model.safetensors --label v14-final"
M1="--kb 1000 --files /data20/chandan.singh/data/pairlogs/sessions/entire-97a8457ea218b225.jsonl /data20/chandan.singh/data/enwik8/enwik8_0.xml"
run() {  # tag set-args...
  t=$1; shift
  $LC/.venv/bin/python $X/xplat/iv2_make_v12.py $COM --out $O/$t "$@" 2>&1 | grep -vE "Token indices|^\s*$" | tail -2 | cut -c1-300
}
for SET in small m1; do
  if [ $SET = small ]; then A="--kb 10 100"; else A="$M1"; fi
  run ${SET}_S8192_uniform   --segment 8192 $A
  run ${SET}_S32768_uniform  --segment 32768 $A
  run ${SET}_S32768_balanced --segment 32768 --cuts balanced $A
  run ${SET}_S32768_budget32 --segment 32768 --cuts budget --streams 32 --floor 4096 $A
done
echo "end $(TZ=America/New_York date)"
