#!/usr/bin/env bash
# Report 02 Sec. 7: v14 (ilogs-int-v3) heal and its probe arms. Start: v12 (v12_intqat/merged) with its embedding rows cut to the pruned
# vocabulary p1 (research/compress/ilogs_research/vocab_prune.py remap_model -> $R/v14_p1_v12, static steps calibrated by research/compress/ilogs_research/finetune/static_steps.py); v12 because
# it already carries the int-v2 QAT and is 0.2-0.5% better than v11 unquantized. Teacher: the base model with the same rows ($R/v14_p1_base).
# Data: mix v2 on the p1 token roots (mix.py --tok-prefix p1), SEED=2 (seed 0 = v11's pass, seed 1 = v12's), KD 0.5, lr 3e-5, QAT from step 0.
# Arms (the --qat spec on top of v12's k=c8,v=s8,x=int8,w=int8):
#   base  nothing more (the pruned vocabulary alone)      head  h=int8,e=m63 (int8 LM head, tied int8 embedding)
#   n     n=s8 (static norm8)   a  a=s8 (static A8)   d  d=s8 (static D8)   q8  q=r8 (int8 q x c per query row)
#   any other name is taken as the extra keys themselves, e.g. h=int8,e=m63,n=s8,a=s8
# Usage: STEPS=500 bash slurm_scripts/il02_v14_heal.sh cache            # CPU-only data cache for this STEPS-independent spec
#        STEPS=500 AFTER=<cache job> bash slurm_scripts/il02_v14_heal.sh base head n a d q8
#        STEPS=10000 TIME=03:15:00 NAME=v14 bash slurm_scripts/il02_v14_heal.sh <keys>     # the long heal -> $R/v14_<NAME>
set -euo pipefail
cd /data/chandan.singh/misc/ilogs/research/compress
R=/data20/chandan.singh/runs/lp03_ft
eval "$(/data/chandan.singh/misc/ilogs/.venv/bin/python -m ilogs_research.finetune.mix --tokens 4.76e9 --version v2 --tok-prefix p1 | grep -v '^#')"
export SOURCES GENERAL TOKONLY CAP_UNITS CAPS
X="--exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41"
STEPS=${STEPS:-500}
COMMON="MODEL=$R/v14_p1_v12 WINDOW_GLOBAL=1,6,11,21 TEACHER=$R/v14_p1_base GEN_TEACHER=$R/v14_p1_base KD_ALPHA=0.5 GEN_KD_ALPHA=0.5 SEED=2
    TOK_ROOT=p1_zip32 CUTS=logu:512:32768 B=3 STEPS=$STEPS WARMUP=${WARMUP:-50} LR=${LR:-3e-5}
    QAT_START=0 PRIVATE_CACHE=1 ONE_LAYOUT=1 BALANCE_STEPS=64 STEP_STATS=1 LOG_EVERY=64 SAVE_EVERY=${SAVE_EVERY:-$STEPS} EVAL_EVERY=$STEPS DATA_CACHE=$R/data_cache"
V12=k=c8,v=s8,x=int8,w=int8
for arm in "$@"; do
    case $arm in
        cache) env $COMMON QAT=$V12 OUT=$R/v14_cache DATA_CACHE_ONLY=1 sbatch --parsable $X --job-name=il02-v14-cache --partition=P4 --gres=gpu:0 --cpus-per-task=32 --mem=200G --time=00:30:00 slurm_scripts/il02_heal.sbatch; continue;;
        base) K="";; head) K=,h=int8,e=m63;; n) K=,n=s8;; a) K=,a=s8;; d) K=,d=s8;; q8) K=,q=r8;; *) K=,$arm;;
    esac
    N=${NAME:-probe_$(echo "$arm" | tr -d '=,')}
    env $COMMON QAT=$V12$K OUT=$R/v14_$N sbatch --parsable $X ${AFTER:+--dependency=afterok:$AFTER} --job-name=il02-v14-$N --partition=${PART:-P4} --time=${TIME:-00:40:00} slurm_scripts/il02_heal.sbatch
done
