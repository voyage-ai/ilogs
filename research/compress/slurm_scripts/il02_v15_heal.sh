#!/usr/bin/env bash
# Report 02: v15 = v14.1 + splice-robust rows (marker) + the K4 key cache of the global layers (ilogs-int-v4 draft, research/compress/ilogs_research/finetune/intv4_k4_draft.py; ilogs-main's
# queue, 2026-12-09). Start: v14.1 ($R/v141_heal/merged, full Qwen3 vocabulary). Spec: v14.1's QAT keys plus g=k4 (qwen3.set_qat: K4 fake
# quantization of the keys of the global layers only, the draft's integer rounding, straight-through gradient) from step 0.
# Teacher = the base model, KD 0.5, lr 3e-5 cosine, mix v3 on the qwen3 token roots, SEED=4 (0 = v11's pass, 1 = v12's, 2 = v14's, 3 = v14.1's).
# Resumable state (lora_last.pt, 3.8 GB) every 1,000 steps, merged checkpoints every 2,500 (since 2026-12-09, after a P4 preemption lost 2,350
# steps; the two runs launched before that saved both every 2,500). Resubmitting the same command resumes from the last save.
# v15c (ilogs-main's queue, 2026-12-09): a longer splice heal on top of v15.3 (= v15b), KD from v15b itself, more agent data (40%):
#   MIX_SHARES='{"agent": 0.40, "syslog": 0.14, "code": 0.14, "structured": 0.10, "prose": 0.15, "multilingual": 0.07}' START=$R/v15b_heal/merged \
#   TEACHER_MODEL=$R/v15b_heal/merged K4=0 SPLICE_RATE=1.0 SPLICE_CTX=16384 SEED=7 LR=2e-5 NAME=v15c_heal STEPS=7500 TIME=03:15:00 bash slurm_scripts/il02_v15_heal.sh
# Step 1 builds the data cache on CPUs (about 2 min on 32 CPUs), step 2 trains after it.
#   STEPS=500 WARMUP=50 NAME=v15_probe TIME=00:40:00 bash slurm_scripts/il02_v15_heal.sh     # probe
#   STEPS=10000 TIME=04:00:00 bash slurm_scripts/il02_v15_heal.sh                         # the heal (launched 2026-12-09): about 2.7 node-hours, merged midpoints every 2,500
#   (PART=P3 if P4 queues: 1 node)
# Fallback (c) of ilogs-main, 2026-12-09 (prepared, not launched; a follow-up only if v15b regresses on plain sets): splice rate 0.5
# and no K4, a fresh seed, from v14.1:
#   K4=0 SPLICE_RATE=0.5 SEED=5 NAME=v15b_heal STEPS=5000 TIME=02:00:00 bash slurm_scripts/il02_v15_heal.sh      (about 1.35 node-hours)
# v15b (ilogs-main, launched 2026-12-09 in parallel with the K4 heal): the B probe's arm scaled up, i.e. no K4, rate 1.0, the probe's 16K
# splice context, plus the trained marker row, 5,000 steps:
#   K4=0 SPLICE_RATE=1.0 SPLICE_CTX=16384 SEED=5 NAME=v15b_heal STEPS=5000 TIME=02:00:00 bash slurm_scripts/il02_v15_heal.sh
# 14L splice heal (ilogs-main, 2026-12-09; START / TEACHER_MODEL overrides, defaults unchanged): from the 14-layer l14x, teacher v14.1, seed 6, 2,500 steps:
#   START=$R/lyr_l14x/merged TEACHER_MODEL=$R/v141_heal/merged K4=0 SPLICE_RATE=1.0 SPLICE_CTX=16384 SEED=6 NAME=lyr_l14s STEPS=2500 TIME=01:15:00 bash slurm_scripts/il02_v15_heal.sh
# v15w512 (ilogs-main, 2026-12-09; v16 probe A): graded windows, 512 keys on the lower 8 of v15b's 16 windowed layers (stored 0,2,3,4,5,7,9,10),
# 1,024 elsewhere (LAYER_WINDOWS: train.py --layer-windows, real FA4 training path; config "ilogs_windows"), from v15b, KD from v15b, seed 10:
#   START=$R/v15b_heal/merged TEACHER_MODEL=$R/v15b_heal/merged K4=0 SPLICE_RATE=1.0 SPLICE_CTX=16384 SEED=10 LAYER_WINDOWS=0,2,3,4,5,7,9,10:512 \
#   NAME=v15w512_heal STEPS=2500 SAVE_EVERY=1000 MERGE_EVERY=2500 TIME=01:30:00 bash slurm_scripts/il02_v15_heal.sh
# Probe B 5K heal (ilogs-main, 2026-12-09; v15g4 = globals at 4 KV heads): from the 500-step probe, KD from v15b, seed 9, 5,000 steps
# (job 2667670, 1:07 on 1 node; jobs renamed il02-v15g-gkv4-h5k[-cache]):
#   START=$R/v15_gkv4_probe/merged TEACHER_MODEL=$R/v15b_heal/merged K4=0 SPLICE_RATE=1.0 SPLICE_CTX=16384 SEED=9 NAME=v15_gkv4_h5k STEPS=5000 TIME=02:00:00 bash slurm_scripts/il02_v15_heal.sh
# v18w (KV-read cuts, 2026-12-09; data/benchmarks/kv_probes.py): LAYER_WINDOWS takes several groups ("a,b:256;c:512") and windows on
# global layers (qwen3.set_layer_windows turns the global into a windowed layer). JOB: job name (default il02-$NAME); SB_EXTRA: extra
# sbatch args of the train job; KV_SHARE: cross-layer KV sharing "8:1,14:6" (train.py --kv-share); e.g. a 1-GPU smoke: NPROC=1 SB_EXTRA="--gres=gpu:1 --cpus-per-task=12 --mem=160G" STEPS=64.
# v18w1 / v18w2 (launched 2026-12-09, one node each, 0.7 node-h each): from v17w, KD from v17w, global 1 (v18w1) or globals 1 and 8 (v18w2) at 8,192:
#   START=$R/v17w_heal/merged TEACHER_MODEL=$R/v17w_heal/merged K4=0 SPLICE_RATE=1.0 SPLICE_CTX=16384 SEED=15 LAYER_WINDOWS='0,2,3,4,5,7,9,10:512;1:8192' \
#   NAME=v18w1_heal JOB=il02-kv-v18w1 STEPS=2500 SAVE_EVERY=1000 MERGE_EVERY=2500 TIME=01:15:00 bash slurm_scripts/il02_v15_heal.sh   (v18w2: SEED=16, '...;1,8:8192')
# v18w3 / v18w2q (2026-12-09): from v18w2, KD from v18w2, SEED=17 '0,2,3,4,5,7,9,10:512;1,6,8:8192' (v18w3) / SEED=18 '0,2,3,4,5,7,9,10:512;1,8:4096' (v18w2q), same flags
# v18wa / v18wc (round 3, 2026-12-09): from v18w2q, KD from v18w2q, SEED=19 '0,2,3,4,5,7,9,10:512;1,8:2048' (v18wa) / SEED=20 '0,2,3,4,5,7,9,10:256;1,8:2048' (v18wc)
# v18wf (round 4): START=$R/v18wa_kv4f (kv_merge --kv 4 --init mean --layers 14 of v18wa) TEACHER_MODEL=$R/v18wa_heal/merged SEED=21 '0,2,3,4,5,7,9,10:512;1,8:2048;6:8192'
# v18wc_long (2026-12-10): START=$R/v18wc_heal/merged TEACHER_MODEL=$R/v15c_heal/merged SEED=22 '0,2,3,4,5,7,9,10:256;1,8:2048' STEPS=7500 MERGE_EVERY=2500 TIME=03:30:00
# v18wd (layer drop, 2026-12-10): KEEP=0,1,2,4,...,15,17,18,19 (stored 3 and 16 out; train.py --keep-layers, qwen3.load(keep=) subsets ilogs_windows)
#   START/TEACHER $R/v18wc_heal/merged SEED=23 LAYER_WINDOWS='0,2,3,4,6,8,9:256;1,7:2048' (new stored indices) STEPS=5000 TIME=02:15:00
# v18wd_long (2026-12-10): START=$R/v18wd_heal/merged TEACHER_MODEL=$R/v15c_heal/merged SEED=24 (same LAYER_WINDOWS, no KEEP) STEPS=7500 TIME=03:30:00
# v18wg (global 6 at 8192 on v18wc_long, 2026-12-10): START/TEACHER $R/v18wc_long/merged SEED=25 LAYER_WINDOWS='0,2,3,4,5,7,9,10:256;1,8:2048;6:8192' STEPS=2500
# v18w8k (8K-shaped heal, 2026-12-10): START=$R/v18wc_long/merged TEACHER_MODEL=$R/v15c_heal/merged SEED=28 CUTS=logu:512:8192 (units <= 8,192: no long rows; same T, B, LR) SPLICE_CTX=8192
# v7l (2026-12-13, long-window model on mix v7, cache 1d0489bab3632d78): START=$R/v18wc_long/merged TEACHER_MODEL=$R/v15c_heal/merged SEED=62 MIX_VERSION=v7 MIX_TOKENS=11.8e9 CUTS=logu:512:32768 SPLICE_CTX=16384 LAYER_WINDOWS='0,2,3,4,5,7,9,10:256;1,8:2048' K4=0 STEPS=15000 MERGE_EVERY=5000 LR=<3e-5|6e-5> SKIP_CACHE=1 SB_EXTRA=--nodes=2 POST=slurm_scripts/il02_long_post.sbatch via il02_resubmit.sh; DEV 16K clean vs v18wc_long: lr6 -1.02 (picked; int c4fe32c5), lr3 -0.87
#   LAYER_WINDOWS='0,2,3,4,5,7,9,10:256;1,8:1024' STEPS=7500 TIME=03:30:00
# v18wd8k (18-layer 8K heal, 2026-12-10): START=$R/v18wd_long/merged TEACHER_MODEL=$R/v15c_heal/merged SEED=29 CUTS=logu:512:8192 SPLICE_CTX=8192
#   LAYER_WINDOWS='0,2,3,4,6,8,9:256;1,7:1024' (18L 1,7 = stored 1,8 = base 1,11; 18L 5,13 = base 6,21 stay full) STEPS=7500 TIME=03:30:00 (same NAME again resumes from lora_last.pt)
# v19l14_8k (14 layers, 2026-12-10): START=$R/v18wd_long/merged KEEP=0,1,2,4,5,7,8,10,11,12,13,14,16,17 (18L 3,6,9,15 out = base 4,10,17,25; untrained 8K +62.0/+50.9 vs v18wd_long,
#   the cheapest of 3 non-adjacent sets) TEACHER_MODEL=$R/v15c_heal/merged SEED=30 CUTS=logu:512:8192 SPLICE_CTX=8192 LAYER_WINDOWS='0,2,3,6:256;1,5:1024' (14L 4,10 = base 6,21 full) STEPS=7500 TIME=03:00:00
# v19s8 (static n/d probe, 2026-12-10): START=$R/v19s8_start (v18wd_long/merged + static_steps.py's ilogs_static_steps) QAT_EXTRA=n=s8,d=s8 SEED=31,
#   v18wd8k's shape and windows, STEPS=2500 SAVE_EVERY=500 TIME=01:45:00. d=b128 (block-scaled d, qwen3.block_grid): QAT_EXTRA=n=s8,d=b128
# v20l14 (14L 8K line from l14a, prepared 2026-12-10, launch on ilogs-main's go): START=$R/v20l14_start (lyr_l14a/merged + static_steps.py)
#   stored->base [0,1,2,6,10,11,16,18,19,20,21,22,26,27]; globals stored 1,3,5,10 = base 1,6,11,21; LAYER_WINDOWS='0,2,4,6:256;1,5:1024'
#   (lower = base <= 16 at 256, base 1/11 globals at 1024, base 6/21 full, upper base >= 18 at 1024) QAT_EXTRA=n=s8,d=b128 SEED=33
#   TEACHER_MODEL=$R/v15c_heal/merged CUTS=logu:512:8192 SPLICE_CTX=8192 STEPS=7500 TIME=03:30:00
# v21l12 (12L from v20l14's 7.5K merge, 2026-12-10): START=$R/v21l12_start (layerdrop_probes.py write <v20l14 merged> 4,6 + static_steps.py;
#   14L stored 4, 6 = base 10, 16 out, untrained +28.7% mean of agent/syslog 4K/8K on the 2.5K merge, the cheapest pair) base [0,1,2,6,11,18,19,20,21,22,26,27]
#   LAYER_WINDOWS='0,2:256;1,4:1024' (12L 3, 8 = base 6, 21 full) QAT_EXTRA=n=s8,d=b128 SEED=34 TEACHER_MODEL=$R/v15c_heal/merged CUTS=logu:512:8192 SPLICE_CTX=8192 STEPS=7500 TIME=03:30:00
# width probe (2026-12-10, data/benchmarks/width_project.py write f768: hidden 768, 12 / 6 heads, MLP 2,304), KD from v18wd_long, 8K-shaped, 500 steps (job 2669767, 17 min on 1 node):
#   START=$R/w768f_start TEACHER_MODEL=$R/v18wd_long/merged K4=0 SPLICE_RATE=1.0 SPLICE_CTX=8192 CUTS=logu:512:8192 SEED=30 LAYER_WINDOWS='0,2,3,4,6,8,9:256;1,7:2048' \
#   NAME=w768f_probe JOB=il02-width-heal STEPS=500 WARMUP=50 SAVE_EVERY=250 MERGE_EVERY=250 TIME=00:40:00 bash slurm_scripts/il02_v15_heal.sh
# KV-sharing short heal: START/TEACHER v17f, LAYER_WINDOWS='0,2,3,4,5,7,9,10:512' KV_SHARE=8:1,14:6 SEED=14 NAME=v18s_share400 STEPS=400 WARMUP=40 SAVE_EVERY=100 MERGE_EVERY=100
# v25k4 (2026-12-11, ilogs-main): K4 keys on v24w's two 2048-window globals (stored 3, 10), K4_LAYERS (train.py --k4-layers); unhealed +0.21% at 4K
#   (data/benchmarks/glob_grid.py). From v24w, KD from v15c as v24w, v24w's windows and cuts; driven by slurm_scripts/il02_resubmit.sh:
#   START=$R/v24w_heal/merged TEACHER_MODEL=$R/v15c_heal/merged K4=0 QAT_EXTRA=n=s8,d=b128,g=k4 K4_LAYERS=3,10 SPLICE_RATE=1.0 SPLICE_CTX=8192
#   CUTS=logu:512:8192 SEED=39 LAYER_WINDOWS='0,2,4,6,9,13:128;1,5,7,8,11,12:256;3,10:2048' NAME=v25k4_heal JOB=il02-glob-v25k4 STEPS=2500 MERGE_EVERY=2500
set -euo pipefail
cd /data/chandan.singh/misc/ilogs/research/compress
R=/data20/chandan.singh/runs/lp03_ft
BASE=/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/
# MIX_SHARES: domain shares of mix v3 as JSON (mix.py --shares; default v3's: agent 31%, syslog 14%, prose 20%, code 15%, structured 10%, multilingual 10%)
# MIX_VERSION (default v3) / MIX_TOKENS (default 4.76e9 = one pass of 12,186 steps): v28q uses v4 at 5.9e9 (one pass >= 15,000 steps)
eval "$(/data/chandan.singh/misc/ilogs/.venv/bin/python -m ilogs_research.finetune.mix --tokens ${MIX_TOKENS:-4.76e9} --version ${MIX_VERSION:-v3} ${MIX_SHARES:+--shares "$MIX_SHARES"} | grep -v '^#')"
export SOURCES GENERAL TOKONLY CAP_UNITS CAPS
X="--exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41,voyage-gpu-8"
STEPS=${STEPS:-5000}
[ "${CACHE_ONLY:-0}" = 1 ] && [ -z "${NAME:-}" ] && NAME=cache_only_${JOB:-il02-v15_heal}   # CACHE_ONLY=1 without NAME (2026-12-13): a fresh OUT dir, not a run's (train.py writes args.json / train.out there)
NAME=${NAME:-v15_heal}
# Splice B (ilogs-main, 2026-12-09; research/compress/ilogs_research/finetune/splice.py): every eligible long repeat of a training unit is replaced by one input-only
# marker token (id 151669, label masked), the parse seeing 65,536 tokens of shard context (the GB parse's hole density); the marker's
# input embedding row trains (qwen3.enable_marker; merged onto the m63 grid). SPLICE=none: the plain K4 heal (the 500-step K4 probe).
SPL="SPLICE=B SPLICE_RATE=${SPLICE_RATE:-1.0} SPLICE_CTX=${SPLICE_CTX:-65536} TRAIN_MARKER=1${SPLICE_MIN:+ SPLICE_MIN=$SPLICE_MIN}"; [ "${SPLICE:-B}" = none ] && SPL=""
G=,g=k4; [ "${K4:-1}" = 0 ] && G=""   # K4=0: v14.1's spec (int8 keys everywhere)
RUN=""; [ -n "${DRY:-}" ] && RUN=echo   # DRY=1: print the two sbatch commands only
TCH=${TEACHER_MODEL:-$BASE}   # TEACHER_MODEL: KD teacher of both row kinds (default the base model)
COMMON="MODEL=${START:-$R/v141_heal/merged} WINDOW_GLOBAL=${WINDOW_GLOBAL-1,6,11,21} TEACHER=$TCH GEN_TEACHER=$TCH KD_ALPHA=${KD_ALPHA:-0.5} GEN_KD_ALPHA=${GEN_KD_ALPHA:-0.5} SEED=${SEED:-4}
    TOK_ROOT=qwen3_zip32 CUTS=${CUTS:-logu:512:32768} B=${ROWS_B:-3} STEPS=$STEPS WARMUP=${WARMUP:-100} LR=${LR:-3e-5}
    QAT=k=c8,q=r8,v=s8,x=int8,w=int8,h=int8,e=m63,a=s8$G${QAT_EXTRA:+,$QAT_EXTRA} QAT_START=0 PRIVATE_CACHE=1 ONE_LAYOUT=1 BALANCE_STEPS=64 STEP_STATS=1 LOG_EVERY=64
    MERGE_SAVES=1 SAVE_EVERY=${SAVE_EVERY:-1000} MERGE_EVERY=${MERGE_EVERY:-2500} EVAL_EVERY=$STEPS DATA_CACHE=$R/data_cache OUT=$R/$NAME $SPL${LAYER_WINDOWS:+ LAYER_WINDOWS=$LAYER_WINDOWS}${KV_SHARE:+ KV_SHARE=$KV_SHARE}${K4_LAYERS:+ K4_LAYERS=$K4_LAYERS}${HEAD_WINDOWS:+ HEAD_WINDOWS=$HEAD_WINDOWS}${STRIDE_HEADS:+ STRIDE_HEADS=$STRIDE_HEADS}${TRAIN_EMBED:+ TRAIN_EMBED=1}${PAIRS:+ PAIRS=$PAIRS}${PAIR_INIT:+ PAIR_INIT=$PAIR_INIT}${PAIR_LR_MULT:+ PAIR_LR_MULT=$PAIR_LR_MULT}${PAIR_COMPOSE:+ PAIR_COMPOSE=$PAIR_COMPOSE}${PAIR_FREEZE:+ PAIR_FREEZE=1}${PAIR_SEG_EVENTS:+ PAIR_SEG_EVENTS=$PAIR_SEG_EVENTS}${PAIR_INIT_FROM:+ PAIR_INIT_FROM=$PAIR_INIT_FROM}${PAIR_COMPOSE_INIT:+ PAIR_COMPOSE_INIT=$PAIR_COMPOSE_INIT}${TEACHER_PACKED:+ TEACHER_PACKED=$TEACHER_PACKED}${ROW_T:+ ROW_T=$ROW_T}"
# ROWS_B / ROW_T (2026-12-12, kvw16): rows per micro-batch (default 3) and row length (train.py --T, default 16,512), e.g. 16K-event units
# WINDOW_GLOBAL (2026-12-12, il02-prn): base-layer globals for train.py --window-global (default 1,6,11,21); a layer-dropped start
# that lacks one of them passes the kept subset (empty: none, the start config's windows stand)
# KD_ALPHA / GEN_KD_ALPHA (2026-12-12, il02-hp): KD weight of the agent / general rows (default 0.5 both, as before)
# CACHE_MEM / CACHE_TIME (2026-12-13, mix v6): memory / time limit of the cache job (default 200G / 00:30:00)
# SKIP_CACHE=1: no cache job (resubmits of a run whose data cache exists; il02_resubmit.sh)
[ "${SKIP_CACHE:-0}" = 1 ] && C=none || C=$($RUN env $COMMON DATA_CACHE_ONLY=1 sbatch --parsable $X --job-name=${JOB:-il02-$NAME}-cache --partition=P4 --gres=gpu:0 --cpus-per-task=32 --mem=${CACHE_MEM:-200G} --time=${CACHE_TIME:-00:30:00} slurm_scripts/il02_heal.sbatch)
echo "cache $C"
[ "${CACHE_ONLY:-0}" = 1 ] && exit 0   # CACHE_ONLY=1: submit the data cache job only (prepare a run's cache ahead of its launch)
$RUN env $COMMON sbatch --parsable $X $([ "$C" = none ] || echo --dependency=afterok:${C%% *}) --job-name=${JOB:-il02-$NAME} --partition=${PART:-P4} --time=${TIME:-02:00:00} ${SB_EXTRA:-} slurm_scripts/il02_heal.sbatch
