#!/usr/bin/env bash
# v15 item 2 probe: 500 steps from v14.1 with spliced training rows (research/compress/ilogs_research/finetune/splice.py): SPLICE=A (plain), B (marker), and a
# control with unspliced rows (none), each 1 node P4, in parallel. v14.1's recipe (mix v3, QAT from step 0, KD 0.5 to the base,
# lr 3e-5, B 3) with SEED=4 (documents v14.1's 5,000 steps did not draw first) and no in-run evals (held-out evals after).
# Run from the repo root: bash slurm_scripts/il02_v15_splice_probe.sh
set -euo pipefail
cd /data/chandan.singh/misc/ilogs/research/compress
R=/data20/chandan.singh/runs/lp03_ft
BASE=/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/
eval "$(/data/chandan.singh/misc/ilogs/.venv/bin/python -m ilogs_research.finetune.mix --tokens 4.76e9 --version v3 | grep -v '^#')"
export SOURCES GENERAL TOKONLY CAP_UNITS CAPS
X="--exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41"
COMMON="MODEL=$R/v141_heal/merged WINDOW_GLOBAL=1,6,11,21 TEACHER=$BASE GEN_TEACHER=$BASE KD_ALPHA=0.5 GEN_KD_ALPHA=0.5 SEED=4
    TOK_ROOT=qwen3_zip32 CUTS=logu:512:32768 B=3 STEPS=${STEPS:-500} WARMUP=50 LR=3e-5
    QAT=k=c8,q=r8,v=s8,x=int8,w=int8,h=int8,e=m63,a=s8 QAT_START=0 PRIVATE_CACHE=1 ONE_LAYOUT=1 BALANCE_STEPS=64 STEP_STATS=1 LOG_EVERY=50
    SAVE_EVERY=${STEPS:-500} EVAL_EVERY=1000000 DATA_CACHE=$R/data_cache"
C=$(env $COMMON OUT=$R/v15_splice_cache DATA_CACHE_ONLY=1 sbatch --parsable $X --job-name=il02-v15-splice-cache --partition=P4 --gres=gpu:0 --cpus-per-task=32 --mem=200G --time=00:30:00 slurm_scripts/il02_heal.sbatch)
echo "cache $C"
for S in ${VARIANTS:-A B none}; do
  SP=""; [ "$S" != none ] && SP="SPLICE=$S"
  env $COMMON $SP OUT=$R/v15_splice_$S sbatch --parsable $X --dependency=afterok:$C --job-name=il02-v15-splice-$S --partition=P4 --time=${TIME:-01:00:00} slurm_scripts/il02_heal.sbatch
done
