#!/usr/bin/env bash
# il02-kvw (2026-12-12): per-KV-head window heals from v28q (report 01c Sec. 8 head split). v28q's recipe (il02_v28q.sh: mix v4 at
# 5.9e9 tokens, p4096_a1bg pairs, 4,096-event segments in 5,120-token units, QAT k=c8,...,n=s8,d=b128, KD 0.5 from v15c, splice B
# 8K context, cosine 3e-5 -> 3e-6) with seed 42, 2,500 steps (STEPS), one merge at the end. Arms (ARM):
#   C   native control: v28q's windows, no head split (the same extra training without the split)
#   A   locals re-fit 64 -> 53, 128 -> 117 (LAYER_WINDOWS) + short KV heads 117 (stored layer 3) / 181 (layer 10), 4 sinks (HEAD_WINDOWS)
#   B   as A with short heads at 245 in both layers (256-column tile minus 7 lookahead minus 4 sinks)
# Kept full heads (KEEP3 / KEEP10): report 01c's ranking (codesign_routes.json) unless overridden after kvw_probe.py's re-rank.
# Run on the login node (resubmit driver, SKIP_CACHE=1 after CACHE_ONLY=1 built the seed-42 cache):
#   CACHE_ONLY=1 bash slurm_scripts/il02_kvw.sh
# kvw2 (2026-12-12, ilogs-main): ARM=A2 / B2 = A / B's masks, 5,000 steps (merges at 2,500 and 5,000), seed 43, KD 0.5 from v28q itself
# on the packed rows (train.py --teacher-packed: the pair teacher reads the student's packed row, KD over the full head [embed; pair rows]):
#   ARM=B2 CACHE_ONLY=1 bash slurm_scripts/il02_kvw.sh   (seed-43 cache, once)
#   ARM=B2 nohup bash slurm_scripts/il02_kvw.sh > slurm_scripts/slurm_logs/il02-kvw2-B-driver.out 2>&1 &
#   ARM=A nohup bash slurm_scripts/il02_kvw.sh > slurm_scripts/slurm_logs/il02-kvw-A-driver.out 2>&1 &
set -euo pipefail
cd /data/chandan.singh/misc/ilogs/research/compress
R=/data20/chandan.singh/runs/lp03_ft
ARM=${ARM:-C}
KEEP3=${KEEP3:-5,7,3,6}; KEEP10=${KEEP10:-4,6,7,5}
short() { /data/chandan.singh/misc/ilogs/.venv/bin/python -c "import sys; k={int(x) for x in sys.argv[1].split(',')}; print(','.join(str(h) for h in range(8) if h not in k))" $1; }
# kvw2 defaults (ARM=A2 / B2): v28q as the packed teacher, 5,000 steps, seed 43; A / B / C as before (v15c teacher, 2,500 steps, seed 42)
TCH=$R/v15c_heal/merged SD=42 ST=2500 TM=01:30:00
case $ARM in A2|B2) TCH=$R/v28q_heal/merged SD=43 ST=5000 TM=02:45:00; export TEACHER_PACKED=1 NAME=${NAME:-kvw2_${ARM%2}} JOB=${JOB:-il02-kvw2-${ARM%2}} ;;
    A16|B16) TCH=${TEACHER16:-$R/v28q_heal/merged} SD=${SEED16:-44} ST=2500 TM=01:30:00; export TEACHER_PACKED=${TEACHER_PACKED16:-1} NAME=${NAME:-kvw16_${ARM%16}} JOB=${JOB:-il02-kvw16-${ARM%16}} ;; esac
# kvw16b (2026-12-12, ilogs-main): 5K more 16K steps from kvw16_B with the long-context token teacher v18wc_long on the unpacked rows (pair_kd), seed 45:
#   ARM=B16 FROM16=$R/kvw16_B/merged TEACHER16=$R/v18wc_long/merged TEACHER_PACKED16=0 SEED16=45 STEPS=4500 TIME=02:00:00 NAME=kvw16b_B JOB=il02-kvw16b-B SEGS="8192 16384"
# il02-scan (2026-12-12, report 01c Sec. 4): ARM=S1 / S2 heal v19 (kvw16_B/merged) with qwen3.ScanAttn in place of 1 / 2 local layers' softmax
# attention (START = scan_probe.py init's start dir $R/scan_<ARM>_start, config ilogs_scan_layers); ARM=N16 = the native control (v19, no swap).
# Teacher v19 packed, KD 0.5, seed 46, 2,500 steps, B's windows and the 16K knobs below; post eval at 8K and 16K events:
#   ARM=S1 CACHE_ONLY=1 bash slurm_scripts/il02_kvw.sh   (seed-46 cache, once)
#   ARM=S1 nohup bash slurm_scripts/il02_kvw.sh > slurm_scripts/slurm_logs/il02-scan-S1-driver.out 2>&1 &
case $ARM in S1|S2|N16) V19=$R/kvw16_B/merged; TCH=$V19 SD=46 ST=2500 TM=01:00:00
    export TEACHER_PACKED=1 NAME=${NAME:-scan16_${ARM%16}} JOB=${JOB:-il02-scan-$ARM} SEGS=${SEGS:-8192 16384} ;; esac
# kvw3 (2026-12-12, ilogs-main): ARM=K3A / K3B heal v19 (kvw16_B/merged) with the next head-window cut, v19 packed as teacher, KD 0.5,
# 2,500 16K-event steps (N16's knobs), seeds 47 / 48; unhealed costs and the A head choice in data/benchmarks/kvw3_probe.py
# (kvw3_probe.json). K3A: layers 3 and 10 with 6 of 8 KV heads at 245 (KEEP3 / KEEP10 = the 2 full heads each, from the probe).
# K3B: layer 10's window 1024 -> 512, its short heads 0-3 kept at 245, layer 3 as v19.
#   ARM=K3A KEEP3=a,b KEEP10=c,d CACHE_ONLY=1 bash slurm_scripts/il02_kvw.sh   (seed cache, once per arm)
#   1-GPU smoke: ARM=K3A ... NAME=kvw3_A_smoke JOB=il02-kvw3A-smoke STEPS=32 NPROC=1 SB_EXTRA="--gres=gpu:1 --cpus-per-task=12 --mem=160G" TIME=00:30:00 POST= bash slurm_scripts/il02_v15_heal.sh
#   ARM=K3A KEEP3=a,b KEEP10=c,d nohup bash slurm_scripts/il02_kvw.sh > slurm_scripts/slurm_logs/il02-kvw3-A-driver.out 2>&1 &
case $ARM in K3A|K3B) V19=$R/kvw16_B/merged; TCH=$V19 ST=2500 TM=01:00:00; [ $ARM = K3A ] && SD=47 || SD=48
    export TEACHER_PACKED=1 NAME=${NAME:-kvw3_${ARM#K3}} JOB=${JOB:-il02-kvw3-${ARM#K3}} SEGS=${SEGS:-8192 16384} ;; esac
# il02-strd (2026-12-12, ilogs-main decode-speed review): ARM=STR heals v19 (kvw16_B/merged) with stride-2 long heads (Arm S): the
# full-window KV heads of stored layers 3 (3,5,6,7) and 10 (4,5,6,7) compute attention at even in-unit positions only, odd p reuses
# p - 1's output (qwen3.set_stride_heads, STRIDE_HEADS, config ilogs_stride_heads); ARM=STRL = lag 1 (Arm L, not launched).
# Teacher v19 packed, KD 0.5, seed 49, 2,500 steps, N16's 16K knobs and B's windows; unhealed rows: data/benchmarks/strd_probe.py.
#   ARM=STR CACHE_ONLY=1 bash slurm_scripts/il02_kvw.sh   (seed-49 cache, once)
#   1-GPU smoke (SMOKE=1: one train job via il02_v15_heal.sh, no driver): ARM=STR SMOKE=1 NAME=strd_S_smoke JOB=il02-strd-smoke STEPS=30 MERGE_EVERY=30 NPROC=1 SB_EXTRA="--gres=gpu:1 --cpus-per-task=12 --mem=160G" TIME=00:30:00 POST= bash slurm_scripts/il02_kvw.sh
#   ARM=STR nohup bash slurm_scripts/il02_kvw.sh > slurm_scripts/slurm_logs/il02-strd-S-driver.out 2>&1 &
# Result (job 2678574, 35 min on 8 GPUs): healed Fig. 2a +5.63% (8K) / +5.70% (16K) vs v19 (unhealed +37.1 / +38.2%): STOP.
case $ARM in STR|STRL) V19=$R/kvw16_B/merged; TCH=$V19 SD=49 ST=2500 TM=01:00:00; [ $ARM = STR ] && LAG=0 SN=S || LAG=1 SN=L
    export STRIDE_HEADS="3:3,5,6,7:2:$LAG;10:4,5,6,7:2:$LAG" TEACHER_PACKED=1 NAME=${NAME:-strd_$SN} JOB=${JOB:-il02-strd-$ARM} SEGS=${SEGS:-8192 16384} ;; esac
# il02-sink (2026-12-12, ilogs-main): cold-start cuts at 4K-event segments from v19 (kvw16_B/merged), v19 packed as teacher, KD 0.5,
# seed 50, the kvw2 4K knobs (B2: PAIR_SEG_EVENTS 4096, CUTS logu:5120:5120, SPLICE_CTX 8192) with B's windows and head windows,
# STEPS (default 1,000; the arms share the seed-50 cache and data order). Arms: SC = control (no change); SP16 / SP8 = learned KV
# prefix of 16 / 8 entries per layer (qwen3.KVPrefix; start dir $R/kvp_P<n>_start from data/benchmarks/kv_prefix_init.py init);
# SP16W = SP16 + cold-start loss weights (train.py --cold-weights 64:2,256:1.5, mean 1 per micro-batch). Post eval: quality_diag
# at 4K and 8K events with per-event bits (no pair_eval); table data/benchmarks/kvp_table.py.
#   ARM=SC CACHE_ONLY=1 bash slurm_scripts/il02_kvw.sh   (seed-50 cache, once)
#   1-GPU smoke: ARM=SP16W SMOKE=1 NAME=sink_smoke JOB=il02-sink-smoke STEPS=30 MERGE_EVERY=30 NPROC=1 SB_EXTRA="--gres=gpu:1 --cpus-per-task=12 --mem=160G" TIME=00:30:00 POST= bash slurm_scripts/il02_kvw.sh
#   ARM=SP16 nohup bash slurm_scripts/il02_kvw.sh > slurm_scripts/slurm_logs/il02-sink-P16-driver.out 2>&1 &
case $ARM in SC|SP16|SP16W|SP8) V19=$R/kvw16_B/merged; TCH=$V19 SD=50 ST=1000 TM=00:40:00
    export TEACHER_PACKED=1 NAME=${NAME:-sink_${ARM#S}} JOB=${JOB:-il02-sink-${ARM#S}} SEGS=${SEGS:-4096 8192} ILOGS_WARMUP_QAT_ONLY=1 NO_PAIR_EVAL=1 QD_EXTRA=--save-bits SBATCH_JOB_NAME=il02-sink-eval-${ARM#S} ;; esac
export MIX_VERSION=v4 MIX_TOKENS=5.9e9 TEACHER_MODEL=$TCH K4=0 QAT_EXTRA=n=s8,d=b128 SPLICE_RATE=1.0 SPLICE_CTX=8192 \
       CUTS=logu:5120:5120 SEED=$SD PAIRS=/data20/chandan.singh/models/ilogs-pairs/p4096_a1bg PAIR_INIT=untied PAIR_LR_MULT=3 \
       PAIR_SEG_EVENTS=4096 SAVE_EVERY=250 LR=3e-5 WARMUP=100 START=$R/v28q_heal/merged PAIR_INIT_FROM=$R/v28q_heal/merged \
       STEPS=${STEPS:-$ST} MERGE_EVERY=${MERGE_EVERY:-2500} TIME=${TIME:-$TM} SKIP_CACHE=1
# kvw16 (2026-12-12, ilogs-main): ARM=A16 / B16 heal kvw2_<arm>/merged (FROM16 overrides) at 16K-event units: CUTS 20,480 tokens,
# PAIR_SEG_EVENTS 16,384, splice context 16,384, rows of 24,704 tokens x 2 per micro-batch (49,408 tokens, as 3 x 16,512), seed 44, packed v28q teacher
case $ARM in A16|B16) F16=${FROM16:-$R/kvw2_${ARM%16}/merged}
    export START=$F16 PAIR_INIT_FROM=$F16 CUTS=logu:20480:20480 PAIR_SEG_EVENTS=16384 SPLICE_CTX=16384 ROW_T=24704 ROWS_B=2 ;; esac
case $ARM in S1|S2|N16) F16=$V19; [ $ARM = N16 ] || F16=$R/scan_${ARM}_start
    export START=$F16 PAIR_INIT_FROM=$V19 CUTS=logu:20480:20480 PAIR_SEG_EVENTS=16384 SPLICE_CTX=16384 ROW_T=24704 ROWS_B=2 ;; esac
case $ARM in STR|STRL) export START=$V19 PAIR_INIT_FROM=$V19 CUTS=logu:20480:20480 PAIR_SEG_EVENTS=16384 SPLICE_CTX=16384 ROW_T=24704 ROWS_B=2 ;; esac
case $ARM in K3A|K3B) export START=$V19 PAIR_INIT_FROM=$V19 CUTS=logu:20480:20480 PAIR_SEG_EVENTS=16384 SPLICE_CTX=16384 ROW_T=24704 ROWS_B=2 ;; esac
case $ARM in SC|SP16|SP16W|SP8) F16=$V19; case $ARM in SP16|SP16W) F16=$R/kvp_P16_start ;; SP8) F16=$R/kvp_P8_start ;; esac
    export START=$F16 PAIR_INIT_FROM=$V19 SAVE_EVERY=${SAVE_EVERY_SINK:-500} MERGE_EVERY=${MERGE_EVERY:-$STEPS}; [ $ARM = SP16W ] && export COLD_WEIGHTS=${COLD_WEIGHTS:-64:2,256:1.5} ;; esac
WK=${ARM%%[0-9]*}; case $ARM in K3A|K3B) WK=$ARM ;; STR|STRL) WK=B ;; SC|SP16|SP16W|SP8) WK=B ;; esac
case $WK in
    C) export LAYER_WINDOWS='0,2,4,6,7,8,9,11,13:64;1,5,12:128;3:512;10:1024' ;;
    A) export LAYER_WINDOWS='0,2,4,6,7,8,9,11,13:53;1,5,12:117;3:512;10:1024' HEAD_WINDOWS="3:$(short $KEEP3):117;10:$(short $KEEP10):181" ;;
    B|S|N) export LAYER_WINDOWS='0,2,4,6,7,8,9,11,13:53;1,5,12:117;3:512;10:1024' HEAD_WINDOWS="3:$(short $KEEP3):245;10:$(short $KEEP10):245" ;;
    K3A) export LAYER_WINDOWS='0,2,4,6,7,8,9,11,13:53;1,5,12:117;3:512;10:1024' HEAD_WINDOWS="3:$(short $KEEP3):245;10:$(short $KEEP10):245" ;;
    K3B) export LAYER_WINDOWS='0,2,4,6,7,8,9,11,13:53;1,5,12:117;3,10:512' HEAD_WINDOWS="3:$(short $KEEP3):245;10:$(short $KEEP10):245" ;;
    *) echo "unknown ARM $ARM"; exit 1 ;;
esac
export NAME=${NAME:-kvw_$ARM} JOB=${JOB:-il02-kvw-$ARM} POST=${POST-slurm_scripts/il02_kvw_eval.sbatch}
echo "ARM=$ARM NAME=$NAME LAYER_WINDOWS=$LAYER_WINDOWS HEAD_WINDOWS=${HEAD_WINDOWS:-}"
if [ "${CACHE_ONLY:-0}" = 1 ]; then SKIP_CACHE=0 exec bash slurm_scripts/il02_v15_heal.sh; fi
if [ "${SMOKE:-0}" = 1 ]; then exec bash slurm_scripts/il02_v15_heal.sh; fi   # SMOKE=1: submit the train job only (SKIP_CACHE=1), no resubmit driver
exec bash slurm_scripts/il02_resubmit.sh
