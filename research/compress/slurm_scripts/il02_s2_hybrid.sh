#!/usr/bin/env bash
# Report 02 Sec. 7: hybrid heal of ilogs-lm-0.03 (approved by ilogs-main 2026-12-07): from the final s2_main merged checkpoint (18 layers,
# 8 KV heads), every layer except base layers 1, 6, 11, 21 windowed (1,024 + 4 sinks), KD 0.5 to the base, 3,000 steps on the same
# six-domain mix (the cached order, so the first 3,000 steps of s2_main's data again), QAT from 75%. Usage: bash il02_s2_hybrid.sh [DEPENDENCY_JOB]
set -euo pipefail
cd /data/chandan.singh/misc/ilogs/research/compress
R=/data20/chandan.singh/runs/lp03_ft
BASE=/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/
eval "$(/data/chandan.singh/misc/ilogs/.venv/bin/python -m ilogs_research.finetune.mix --tokens 5.94e9 | grep -v '^#')"
export SOURCES GENERAL TOKONLY CAP_UNITS CAPS
DEP=${1:+--dependency=afterok:$1}
env MODEL=$R/s2_main/merged WINDOW_GLOBAL=1,6,11,21 TEACHER=$BASE GEN_TEACHER=$BASE KD_ALPHA=0.5 GEN_KD_ALPHA=0.5 \
    TOK_ROOT=qwen3_zip32 CUTS=logu:512:32768 B=3 STEPS=3000 WARMUP=100 LR=1e-4 \
    QAT=k=fp8,v=fp8,w=int8 QAT_START=0.75 ONE_LAYOUT=1 BALANCE_STEPS=64 STEP_STATS=1 LOG_EVERY=64 \
    SAVE_EVERY=1000 EVAL_EVERY=3000 DATA_CACHE=$R/data_cache OUT=$R/s2_main_h \
    sbatch --parsable $DEP --job-name=il02-s2-main-h --partition=P4 --time=01:30:00 slurm_scripts/il02_heal.sbatch
