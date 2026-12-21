#!/usr/bin/env bash
# Report 02 Sec. 7: v12 candidate (approved by ilogs-main 2026-12-08): int-v2 QAT continued from v11 (s2_l20h/merged: 20 layers,
# global base layers 1, 6, 11, 21, the other 16 W=1,024 + 4 sinks, 8 KV heads). --qat k=c8,v=s8,x=int8,w=int8 (q x c int16, as
# E4's int arm) from step 0, KD 0.5 to the base, lr 3e-5 cosine, warmup 100. Data: mix v2 at the same 4.76e9 spec with SEED=1
# (v11's 12,000 steps were one full pass of the seed-0 order, so seed 1 is the unseen continuation: fresh docs from every capped
# source, new cuts and packing). 5,000 steps = 1.98B tokens, about 1.1 h on 1 node (cap 1.5 node-hours). Step 1 builds the
# data cache CPU-only; step 2 trains after it. Run from the repo root: bash slurm_scripts/il02_v12_intqat.sh
set -euo pipefail
cd /data/chandan.singh/misc/ilogs/research/compress
R=/data20/chandan.singh/runs/lp03_ft
BASE=/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/
eval "$(/data/chandan.singh/misc/ilogs/.venv/bin/python -m ilogs_research.finetune.mix --tokens 4.76e9 --version v2 | grep -v '^#')"
export SOURCES GENERAL TOKONLY CAP_UNITS CAPS
X="--exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41"
COMMON="MODEL=$R/s2_l20h/merged WINDOW_GLOBAL=1,6,11,21 TEACHER=$BASE GEN_TEACHER=$BASE KD_ALPHA=0.5 GEN_KD_ALPHA=0.5 SEED=1
    TOK_ROOT=qwen3_zip32 CUTS=logu:512:32768 B=3 STEPS=5000 WARMUP=100 LR=3e-5
    QAT=k=c8,v=s8,x=int8,w=int8 QAT_START=0 ONE_LAYOUT=1 BALANCE_STEPS=64 STEP_STATS=1 LOG_EVERY=64
    SAVE_EVERY=2500 EVAL_EVERY=5000 DATA_CACHE=$R/data_cache OUT=$R/v12_intqat"
C=$(env $COMMON DATA_CACHE_ONLY=1 sbatch --parsable $X --job-name=il02-v12-cache --partition=P4 --gres=gpu:0 --cpus-per-task=32 --mem=200G --time=00:30:00 slurm_scripts/il02_heal.sbatch)
echo "cache $C"
env $COMMON sbatch --parsable $X --dependency=afterok:$C --job-name=il02-v12-intqat --partition=P4 --time=01:45:00 slurm_scripts/il02_heal.sbatch
