#!/usr/bin/env bash
# Report 02: fewer-layer arms from v14.1 (20 layers; user request 2026-12-09: "try a smaller model with less layers, maybe 14").
# Start: v14.1 (v141_heal/merged) with the layers of a keep list removed (KEEP = stored indices of v14.1, from the greedy multi-domain
# scan lyr_scan_v141 with all 4 global layers pinned: base 1, 6, 11, 21 = stored 1, 6, 8, 14). Teacher (agent and general rows) = v14.1,
# KD 0.5; mix v3, SEED=4 (fresh documents; v14.1 was seed 3); v14.1's integer QAT spec from step 0; lr 1e-4 (report 02 Table 24: 1e-4
# beats 3e-5 for large cuts), warmup 300, 5,000 steps = 1.98B tokens; merged saves every 2,000 steps (early checkpoints for engine timing).
# Step 1 builds the data cache CPU-only, step 2 trains one 1-node P4 job per arm after it. Run from the repo root:
#   ARMS="l18:<keep.json> l16:<keep.json> l14:<keep.json>" bash slurm_scripts/il02_lyr_heal.sh
# 14L extension (ilogs-main 2026-12-09): 10,000 more steps from lyr_l14/merged, seed 5, warmup 100, new cosine from lr 5e-5:
#   START=/data20/chandan.singh/runs/lp03_ft/lyr_l14/merged ARMS="l14x:" SEED=5 STEPS=10000 LR=5e-5 WARMUP=100 SAVE_EVERY=2500 TIME=05:00:00 bash slurm_scripts/il02_lyr_heal.sh
set -euo pipefail
cd /data/chandan.singh/misc/ilogs/research/compress
R=/data20/chandan.singh/runs/lp03_ft
V141=$R/v141_heal/merged
eval "$(/data/chandan.singh/misc/ilogs/.venv/bin/python -m ilogs_research.finetune.mix --tokens 4.76e9 --version v3 | grep -v '^#')"
export SOURCES GENERAL TOKONLY CAP_UNITS CAPS
X="--exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41"
COMMON="MODEL=${START:-$V141} WINDOW_GLOBAL=1,6,11,21 TEACHER=$V141 GEN_TEACHER=$V141 KD_ALPHA=0.5 GEN_KD_ALPHA=0.5 SEED=${SEED:-4}
    TOK_ROOT=qwen3_zip32 CUTS=logu:512:32768 B=3 STEPS=${STEPS:-5000} WARMUP=${WARMUP:-300} LR=${LR:-1e-4}
    QAT=k=c8,q=r8,v=s8,x=int8,w=int8,h=int8,e=m63,a=s8 QAT_START=0 PRIVATE_CACHE=1 ONE_LAYOUT=1 BALANCE_STEPS=64 STEP_STATS=1 LOG_EVERY=64
    MERGE_SAVES=1 SAVE_EVERY=${SAVE_EVERY:-2000} EVAL_EVERY=${STEPS:-5000} DATA_CACHE=$R/data_cache"
DEP=""
if [ "${NO_CACHE:-0}" != 1 ]; then
  C=$(env $COMMON OUT=$R/lyr_cache DATA_CACHE_ONLY=1 sbatch --parsable $X --job-name=il02-lyr-cache --partition=P4 --gres=gpu:0 --cpus-per-task=32 --mem=200G --time=00:30:00 slurm_scripts/il02_heal.sbatch)
  echo "cache $C"; DEP="--dependency=afterok:$C"
fi
for arm in ${ARMS:?ARMS=\"name:keep.json ...\"}; do
  n=${arm%%:*}; k=${arm#*:}; KK=""; [ -n "$k" ] && KK="KEEP=$k"   # "name:" = no layer drop (continue START)
  echo "$n $(env $COMMON $KK OUT=$R/lyr_$n sbatch --parsable $X $DEP --job-name=il02-lyr-$n --partition=P4 --time=${TIME:-02:00:00} slurm_scripts/il02_heal.sbatch)"
done
