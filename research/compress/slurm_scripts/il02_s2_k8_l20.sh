#!/usr/bin/env bash
# Report 02 Sec. 7: keep-more-layers arm (approved by ilogs-main 2026-12-07): 20 layers (keep_drop8 of the base six-domain scan), 8 KV heads,
# no windowing, otherwise identical to the 2,000-step K8 arm s2_kv8 (same 0.8B-token mix and cache, KD 0.5 to the base, no step balancing),
# so the two compare directly. Usage: bash il02_s2_k8_l20.sh [DEPENDENCY_JOB]
set -euo pipefail
cd /data/chandan.singh/misc/ilogs/research/compress
R=/data20/chandan.singh/runs/lp03_ft
BASE=/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/
eval "$(/data/chandan.singh/misc/ilogs/.venv/bin/python -m ilogs_research.finetune.mix --tokens 0.8e9 | grep -v '^#')"
export SOURCES GENERAL TOKONLY CAP_UNITS CAPS
DEP=${1:+--dependency=afterany:$1}
env KEEP=$R/prune_scan_base_multi/keep_drop8.json MODEL=$BASE TEACHER=$BASE GEN_TEACHER=$BASE KD_ALPHA=0.5 GEN_KD_ALPHA=0.5 \
    TOK_ROOT=qwen3_zip32 CUTS=logu:512:32768 B=3 STEPS=2000 WARMUP=100 LR=1e-4 ONE_LAYOUT=1 \
    SAVE_EVERY=500 EVAL_EVERY=2000 DATA_CACHE=$R/data_cache OUT=$R/s2_kv8_l20 \
    sbatch --parsable $DEP --job-name=il02-s2-kv8-l20 --partition=P4 --time=01:15:00 slurm_scripts/il02_heal.sbatch
