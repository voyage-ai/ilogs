#!/usr/bin/env bash
# Report 02 Sec. 7: next-version candidate (approved by ilogs-main 2026-12-08): 20-layer hybrid healed from the 20-layer arm
# (s2_kv8_l20, base layers keep_drop8, 2,000 steps). Global base layers 1, 6, 11, 21; the other 16 W=1,024 + 4 sinks. 8 KV heads,
# KD 0.5 to the base, QAT (K, V fp8 e4m3, int8 weights per row) from 75%. Mix v2 (code split over code_python + code_permissive),
# 12,000 steps = 4.76B tokens (v9 had 15,000; 12,000 fits the 4 node-hour cap), merged save + held-out eval at the 6,000 midpoint.
# Step 1 builds the data cache CPU-only; step 2 trains after it. Run from the repo root: bash slurm_scripts/il02_s2_l20h.sh
set -euo pipefail
cd /data/chandan.singh/misc/ilogs/research/compress
R=/data20/chandan.singh/runs/lp03_ft
BASE=/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/
eval "$(/data/chandan.singh/misc/ilogs/.venv/bin/python -m ilogs_research.finetune.mix --tokens 4.76e9 --version v2 | grep -v '^#')"
export SOURCES GENERAL TOKONLY CAP_UNITS CAPS
X="--exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41"
COMMON="MODEL=$R/s2_kv8_l20/merged WINDOW_GLOBAL=1,6,11,21 TEACHER=$BASE GEN_TEACHER=$BASE KD_ALPHA=0.5 GEN_KD_ALPHA=0.5
    TOK_ROOT=qwen3_zip32 CUTS=logu:512:32768 B=3 STEPS=12000 WARMUP=300 LR=1e-4
    QAT=k=fp8,v=fp8,w=int8 QAT_START=0.75 ONE_LAYOUT=1 BALANCE_STEPS=64 STEP_STATS=1 LOG_EVERY=64
    SAVE_EVERY=6000 MERGE_SAVES=1 EVAL_EVERY=12000 DATA_CACHE=$R/data_cache OUT=$R/s2_l20h"
C=$(env $COMMON DATA_CACHE_ONLY=1 sbatch --parsable $X --job-name=il02-s2-l20h-cache --partition=P4 --gres=gpu:0 --cpus-per-task=32 --mem=200G --time=00:30:00 slurm_scripts/il02_heal.sbatch)
echo "cache $C"
env $COMMON sbatch --parsable $X --dependency=afterok:$C --job-name=il02-s2-l20h --partition=P4 --time=04:00:00 slurm_scripts/il02_heal.sbatch
