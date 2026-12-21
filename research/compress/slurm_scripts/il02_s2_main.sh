#!/usr/bin/env bash
# Report 02 Sec. 7: main heal of ilogs-lm-0.03 (approved by ilogs-main 2026-12-07): 18 layers (base-weight six-domain cut), 8 KV heads,
# no windowed layers, KD 0.5 to the base (the only teacher), 15,000 steps on the 5.94B-token six-domain mix (one pass), QAT (K, V fp8 e4m3,
# int8 weights per row) from 75%, merged saves at 5k / 10k for held-out evals. Run from the repo root: bash slurm_scripts/il02_s2_main.sh
set -euo pipefail
cd /data/chandan.singh/misc/ilogs/research/compress
R=/data20/chandan.singh/runs/lp03_ft
BASE=/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/
eval "$(/data/chandan.singh/misc/ilogs/.venv/bin/python -m ilogs_research.finetune.mix --tokens 5.94e9 | grep -v '^#')"
export SOURCES GENERAL TOKONLY CAP_UNITS CAPS
env KEEP=$R/prune_scan_base_multi/keep_drop10.json MODEL=$BASE TEACHER=$BASE GEN_TEACHER=$BASE KD_ALPHA=0.5 GEN_KD_ALPHA=0.5 \
    TOK_ROOT=qwen3_zip32 CUTS=logu:512:32768 B=3 STEPS=15000 WARMUP=300 LR=1e-4 \
    QAT=k=fp8,v=fp8,w=int8 QAT_START=0.75 ONE_LAYOUT=1 BALANCE_STEPS=64 STEP_STATS=1 LOG_EVERY=64 \
    SAVE_EVERY=5000 MERGE_SAVES=1 EVAL_EVERY=15000 DATA_CACHE=$R/data_cache OUT=$R/s2_main \
    sbatch --parsable --job-name=il02-s2-main --partition=P4 --time=04:00:00 slurm_scripts/il02_heal.sbatch
