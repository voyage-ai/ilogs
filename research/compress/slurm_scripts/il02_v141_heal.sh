#!/usr/bin/env bash
# Report 02 Sec. 7: the heal after v14 (cut by ilogs-main as v15 or v14.1; approved 2026-12-08). Start: the v14 body with the full Qwen3
# vocabulary restored from v12 on the int8 m63 grid ($R/v14_fullvocab; data/agent_logs/results/v11/v14_probes/v14_restore_vocab.py). The
# restore itself needs no steps (unhealed: every held-out set equal to v14 or better, multilingual +1.6% vs v12 instead of +9.3%;
# results/v11/v14_fullvocab_restore.json); the steps are for the six new system-log sources of mix v3 (syslog 14% / agent 31%).
# v14's QAT spec from step 0, teacher = the base model, KD 0.5, lr 3e-5 cosine, warmup 100, SEED=3 (0 = v11's pass, 1 = v12's, 2 on the
# p1 roots = v14's: the same documents), 5,000 steps = 1.98B tokens, about 1.15 node-hours, merged midpoint at 2,500.
# Sources: 4 of the 6 approved new syslog sources are built (clp_openstack, pkgforge_logs, witfoo_syslog, beats_fixtures); CAM-LDS and
# Multi-source OpenStack were blocked by Zenodo (403) at launch, 2026-12-08, and mix v3 skips unbuilt sources: 17 syslog sources.
# Step 1 builds the data cache CPU-only, step 2 trains after it. Run from the repo root AFTER the v3 roots exist and are overlap-filtered:
#   bash slurm_scripts/il02_v141_heal.sh            (PART=P3 if P4 queues: 1 node)
set -euo pipefail
cd /data/chandan.singh/misc/ilogs/research/compress
R=/data20/chandan.singh/runs/lp03_ft
BASE=/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/
eval "$(/data/chandan.singh/misc/ilogs/.venv/bin/python -m ilogs_research.finetune.mix --tokens 4.76e9 --version v3 | grep -v '^#')"
export SOURCES GENERAL TOKONLY CAP_UNITS CAPS
X="--exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41"
COMMON="MODEL=$R/v14_fullvocab WINDOW_GLOBAL=1,6,11,21 TEACHER=$BASE GEN_TEACHER=$BASE KD_ALPHA=0.5 GEN_KD_ALPHA=0.5 SEED=3
    TOK_ROOT=qwen3_zip32 CUTS=logu:512:32768 B=3 STEPS=${STEPS:-5000} WARMUP=100 LR=3e-5
    QAT=k=c8,q=r8,v=s8,x=int8,w=int8,h=int8,e=m63,a=s8 QAT_START=0 PRIVATE_CACHE=1 ONE_LAYOUT=1 BALANCE_STEPS=64 STEP_STATS=1 LOG_EVERY=64
    MERGE_SAVES=1 SAVE_EVERY=${SAVE_EVERY:-2500} EVAL_EVERY=${STEPS:-5000} DATA_CACHE=$R/data_cache OUT=$R/v141_heal"
C=$(env $COMMON DATA_CACHE_ONLY=1 sbatch --parsable $X --job-name=il02-v141-cache --partition=P4 --gres=gpu:0 --cpus-per-task=32 --mem=200G --time=00:30:00 slurm_scripts/il02_heal.sbatch)
echo "cache $C"
env $COMMON sbatch --parsable $X --dependency=afterok:$C --job-name=il02-v141-heal --partition=${PART:-P4} --time=${TIME:-02:00:00} slurm_scripts/il02_heal.sbatch
