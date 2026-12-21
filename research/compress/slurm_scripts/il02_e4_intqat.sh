#!/usr/bin/env bash
# v11 plan E4: is integer QAT (ilogs-int-v2 formats) as good as the fp8 QAT of the shipped coders? Two arms from v10 (s2_main_h/merged:
# 18 layers, 8 KV heads, global base layers 1, 6, 11, 21, the rest 1,024 + 4 sinks), 2,000 steps each on the cached six-domain mix
# (the first 2,000 steps of s2_main's order again), KD 0.5 to the base, lr 1e-4, fake quantization on from step 0. The only difference
# is the --qat spec:  int  k=c8,v=s8,x=int8,w=int8 (q x c int16) (qwen3.set_qat)   fp8  k=fp8,v=fp8,w=int8 (the v9 / v10 spec).
# q x c stays int16 (two int8 halves in the kernel); q=r8 dropped by ilogs-main 2026-12-08 (saves only 2.5% of attention time).
# 1 node per arm, P4. Gate: the integer arm within 0.5% of the fp8 arm on every held-out set (heldout_eval of both merged
# checkpoints with --qat <its spec>; intfmt.py adds the integer attention weights for the integer arm).
# Usage: bash slurm_scripts/il02_e4_intqat.sh [int|fp8 ...]   (default: both)
set -euo pipefail
cd /data/chandan.singh/misc/ilogs/research/compress
R=/data20/chandan.singh/runs/lp03_ft
BASE=/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/
eval "$(/data/chandan.singh/misc/ilogs/.venv/bin/python -m ilogs_research.finetune.mix --tokens 5.94e9 | grep -v '^#')"
export SOURCES GENERAL TOKONLY CAP_UNITS CAPS
for arm in "${@:-int fp8}"; do for a in $arm; do
    case $a in int) Q=k=c8,v=s8,x=int8,w=int8;; fp8) Q=k=fp8,v=fp8,w=int8;; *) echo "unknown arm $a"; exit 1;; esac
    env MODEL=$R/s2_main_h/merged WINDOW_GLOBAL=1,6,11,21 TEACHER=$BASE GEN_TEACHER=$BASE KD_ALPHA=0.5 GEN_KD_ALPHA=0.5 \
        TOK_ROOT=qwen3_zip32 CUTS=logu:512:32768 B=3 STEPS=${STEPS:-2000} WARMUP=100 LR=1e-4 \
        QAT=$Q QAT_START=0 ONE_LAYOUT=1 BALANCE_STEPS=64 STEP_STATS=1 LOG_EVERY=64 \
        SAVE_EVERY=1000 EVAL_EVERY=${STEPS:-2000} DATA_CACHE=$R/data_cache OUT=${OUT_ROOT:-$R}/e4_qat_$a \
        sbatch --parsable --job-name=il02-v11-e4-$a --partition=P4 --time=01:00:00 slurm_scripts/il02_heal.sbatch
done; done
