#!/usr/bin/env bash
# v11 plan E9: quality pilot of 2 KV heads in v10's 4 global layers (stored layers 1, 6, 8, 13 = base 1, 6, 11, 21; the 14 windowed
# layers keep 8). Start: /data20/chandan.singh/runs/lp03_ft/e9_init, made from v10 by
#   python -m ilogs_research.finetune.kv_merge --model $R/s2_main_h/merged --out $R/e9_init --kv 2 --layers 1,6,8,13
# (k_proj / v_proj rows mean-pooled over groups of 4 heads, config "ilogs_kv_heads"). Same run as the E4 fp8 arm, its control
# (il02_e4_intqat.sh fp8 -> heldout/e4_qat_fp8.json): 2,000 steps, B=3, lr 1e-4, warmup 100, KD 0.5, the cached 5.94e9 mix order,
# --qat k=fp8,v=fp8,w=int8 from step 0. 1 node, P4. Then: MODELS="e9_gkv2=$R/e9_gkv2/merged" EXTRA="--qat k=fp8,v=fp8,w=int8"
# sbatch slurm_scripts/il02_heldout_eval.sbatch. Gate against e4_qat_fp8: agent 0.1% and PairLogsLong at most +0.3% at 8K
# and 32K, no set worse than +0.5%.
set -euo pipefail
cd /data/chandan.singh/misc/ilogs/research/compress
R=/data20/chandan.singh/runs/lp03_ft
BASE=/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/
eval "$(/data/chandan.singh/misc/ilogs/.venv/bin/python -m ilogs_research.finetune.mix --tokens 5.94e9 | grep -v '^#')"
export SOURCES GENERAL TOKONLY CAP_UNITS CAPS
env MODEL=$R/e9_init WINDOW_GLOBAL=1,6,11,21 TEACHER=$BASE GEN_TEACHER=$BASE KD_ALPHA=0.5 GEN_KD_ALPHA=0.5 \
    TOK_ROOT=qwen3_zip32 CUTS=logu:512:32768 B=3 STEPS=2000 WARMUP=100 LR=1e-4 \
    QAT=k=fp8,v=fp8,w=int8 QAT_START=0 ONE_LAYOUT=1 BALANCE_STEPS=64 STEP_STATS=1 LOG_EVERY=64 \
    SAVE_EVERY=1000 EVAL_EVERY=2000 DATA_CACHE=$R/data_cache OUT=$R/e9_gkv2 \
    sbatch --parsable --job-name=il02-v11-e9 --partition=P4 --time=01:00:00 slurm_scripts/il02_heal.sbatch
