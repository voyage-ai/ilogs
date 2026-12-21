#!/usr/bin/env bash
# v28q (2026-12-11): quality heal of the short-window pair model, continued training from v27g (windows kept:
# '0,2,4,6,7,8,9,11,13:64;1,5,12:128;3:512;10:1024'), pair_v26p4096's / v27g's recipe (p4096_a1bg dict, 4,096-event segments in
# 5,120-token units, QAT k=c8,...,n=s8,d=b128, K8 keys, no g=k4, KD 0.5 from v15c, splice B 8K context) with three changes:
#   seed 41 (every earlier heal of this line used seed 40, so the same cuts and order); mix v4 (mix.py: agent 50%, syslog 20%,
#   general 30%, v3's sources and held-out exclusions) at 5.9e9 tokens so one pass covers the 15,000 steps (no repeats);
#   15,000 steps, merges every 5,000, cosine 3e-5 -> 3e-6 (v27g's peak).
# Run on the login node (driver resubmits on preemption; SKIP_CACHE=1 on resubmits is in il02_resubmit.sh):
#   nohup bash slurm_scripts/il02_v28q.sh > slurm_scripts/slurm_logs/il02-v28q-driver.out 2>&1 &
# CACHE_ONLY=1 bash slurm_scripts/il02_v28q.sh: submit only the data cache job. SMOKE=1: a 1-GPU 100-step smoke from
# pair_v26p4096 (its windows) into $R/v28q_smoke (needs the cache).
set -euo pipefail
cd /data/chandan.singh/misc/ilogs/research/compress
R=/data20/chandan.singh/runs/lp03_ft
export MIX_VERSION=v4 MIX_TOKENS=5.9e9 TEACHER_MODEL=$R/v15c_heal/merged K4=0 QAT_EXTRA=n=s8,d=b128 SPLICE_RATE=1.0 SPLICE_CTX=8192 \
       CUTS=logu:5120:5120 SEED=41 PAIRS=/data20/chandan.singh/models/ilogs-pairs/p4096_a1bg PAIR_INIT=untied PAIR_LR_MULT=3 \
       PAIR_SEG_EVENTS=4096 SAVE_EVERY=250 LR=3e-5 WARMUP=100
if [ "${SMOKE:-0}" = 1 ]; then
    export START=$R/pair_v26p4096/merged PAIR_INIT_FROM=$R/pair_v26p4096/merged LAYER_WINDOWS='0,2,4,6,7,8,9,11,13:64;1,5,12:128;3:1024;10:2048' \
           NAME=v28q_smoke JOB=il02-v28q-smoke STEPS=${SMOKE_STEPS:-100} SAVE_EVERY=100 MERGE_EVERY=100 SKIP_CACHE=1 TIME=00:45:00 \
           NPROC=1 SB_EXTRA="--gres=gpu:1 --cpus-per-task=12 --mem=160G"
    exec bash slurm_scripts/il02_v15_heal.sh
fi
export START=$R/v27g_heal/merged PAIR_INIT_FROM=$R/v27g_heal/merged LAYER_WINDOWS='0,2,4,6,7,8,9,11,13:64;1,5,12:128;3:512;10:1024' \
       NAME=v28q_heal JOB=il02-v28q STEPS=15000 MERGE_EVERY=5000 TIME=${TIME:-05:00:00} POST=${POST-slurm_scripts/il02_v28q_eval.sbatch}
[ "${CACHE_ONLY:-0}" = 1 ] && exec bash slurm_scripts/il02_v15_heal.sh
exec bash slurm_scripts/il02_resubmit.sh
