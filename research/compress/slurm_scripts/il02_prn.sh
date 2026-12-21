#!/usr/bin/env bash
# il02-prn (2026-12-12): KD heal of the depth cuts of v19 (kvw16_B/merged, 14 layers) to 13 / 12 layers. Start dirs
# $R/prn13_start / $R/prn12_start come from data/benchmarks/prn_probe.py (unhealed ranking at 4K / 8K events, exact tensor copies,
# head_windows renumbered); their config's windows, per-KV-head windows and base-layer globals are passed back to train.py here.
# Recipe = v28q's (il02_v28q.sh: p4096_a1bg pairs, 4,096-event segments in 5,120-token units, QAT k=c8,...,n=s8,d=b128, KD 0.5,
# splice B 8K context, cosine 3e-5 -> 3e-6, warmup 100) with: teacher v19 on the packed rows (TEACHER_PACKED=1, as kvw2 / sink),
# data MIX (default v5 at MIX_TOKENS 11.8e9 = one pass of 30,000 1-node steps of 396,288 tokens), seed 51 for both arms (same
# cache, same data order), STEPS (default 30,000), merges every MERGE_EVERY (default 10,000), NODES (default 2; il02_heal.sbatch
# runs srun + torch.distributed.run with a c10d rendezvous when sbatch --nodes > 1).
# Tokens per step = 3 rows x 16,512 x 8 GPUs x NODES: at NODES=2, 30,000 steps read 23.8e9 tokens = 2 passes of v5 at 11.8e9.
# STEPS=15000 NODES=2 reads the same tokens as STEPS=30000 NODES=1.
# Start dirs (prn_probe.py, job 2679001): prn13 = v19 without stored 5 (base 11; unhealed Fig. 2a +12.7% 4K / +13.8% 8K),
# prn12 = without stored 4, 5 (base 10, 11; +29.1% / +31.3%). Timing smoke (job 2679026, prn12, 1 node, v5 seed-51 cache
# c5a0d497b0d756e2): 1.33 s/step over the first 50 steps (the first log window, as 14L runs' 1.2-1.5 s/step over their first 64,
# whose steady state is 0.55-0.62 s/step); steady prn12 estimate 0.50-0.58 s/step on 1 node.
# Launch (login node; resubmit driver, POST = eval + int package of the final merge):
#   ARM=12 CACHE_ONLY=1 bash slurm_scripts/il02_prn.sh        (seed-51 v5 cache, once, CPU job; the timing smoke built it)
#   ARM=12 nohup bash slurm_scripts/il02_prn.sh > slurm_scripts/slurm_logs/il02-prn12-driver.out 2>&1 &
#   ARM=13 nohup bash slurm_scripts/il02_prn.sh > slurm_scripts/slurm_logs/il02-prn13-driver.out 2>&1 &
#   midpoint evals: ARM=12 nohup bash slurm_scripts/il02_prn_watch.sh > slurm_scripts/slurm_logs/il02-prn12-watch.out 2>&1 &
# Smoke (SMOKE=1: one train job via il02_v15_heal.sh, no driver, no post), e.g. the 2-node 30-step check:
#   ARM=12 SMOKE=1 NAME=prn12_smoke2n STEPS=30 MERGE_EVERY=30 TIME=00:30:00 bash slurm_scripts/il02_prn.sh
#   1-GPU: add NODES=1 NPROC=1 SB_EXTRA="--gres=gpu:1 --cpus-per-task=12 --mem=160G"
# il02-hp (2026-12-12): LR (default 3e-5) and KD_ALPHA / GEN_KD_ALPHA (default 0.5, il02_v15_heal.sh) are env overrides; 5K-step 1-node
# hyperparameter arms from prn12_start, seed 52: SMOKE=1 ARM=12 NODES=1 SEED=52 STEPS=5000 MERGE_EVERY=5000 TIME=02:00:00 NAME=hp_<arm> JOB=il02-hp-<arm> [LR=..] [KD_ALPHA=.. GEN_KD_ALPHA=..]
# il02-lc (2026-12-13): which layer to drop for 13L, 5K-step 1-node heals, seed 53, LR 1.2e-4 (POST = eval only):
#   ARM=13 NAME=lc13_d5 JOB=il02-lc-d5 NODES=1 SEED=53 STEPS=5000 MERGE_EVERY=5000 TIME=02:00:00 LR=1.2e-4 POST=slurm_scripts/il02_kvw_eval.sbatch NO_PAIR_EVAL=1
#   ARM=13 START=$R/prn13d7_start NAME=lc13_d7 JOB=il02-lc-d7 (same flags); seed-53 cache once with CACHE_ONLY=1 JOB=il02-lc
#   12L pairs (control hp_lr4 = prn12_start, seed 52): ARM=12 SEED=52 START=$R/prn12d57_start NAME=lc12_p57 JOB=il02-lc-p57 (and prn12d47_start / lc12_p47), other flags as above
# il02-v7 (2026-12-13, user-approved last FT round; selection = best final DEV clean macro, fixed before engine numbers): mix v7 (v6 + decontam,
#   seed-60 cache d4bf3411b65ff3e6), from w53b, 15K steps, 2 nodes, merges every 5K, POST = il02_prn_post:
#   ARM=13 START=$R/v6_13l_w53b/merged MIX=v7 MIX_TOKENS=11.8e9 SEED=60 STEPS=15000 MERGE_EVERY=5000 LR=<3e-5|6e-5|1.2e-4> TIME=06:00:00 NAME=v7s_lr<3|6|12> JOB=il02-v7s-lr<..>
#   (v7s_lr3 at P2: PART=P2 SB_EXTRA=--qos=p2_qos). DEV 4K finals, clean macro vs v20: lr3 -0.90, lr6 -0.91, lr12 -0.94 (picked; int eed7f465)
set -euo pipefail
cd /data/chandan.singh/misc/ilogs/research/compress
R=/data20/chandan.singh/runs/lp03_ft
V19=$R/kvw16_B/merged
ARM=${ARM:?ARM=12 or ARM=13}
case $ARM in 12|13) ;; *) echo "unknown ARM $ARM"; exit 1 ;; esac
S=${START:-$R/prn${ARM}_start}   # START: another start dir (il02-lc, 2026-12-13: $R/prn13d7_start = v19 without stored 7, prn_probe.py write1)
[ -f $S/config.json ] || { echo "missing $S (data/benchmarks/prn_probe.py write)"; exit 1; }
# windows from the start dir: LAYER_WINDOWS 'i,j:W;...', HEAD_WINDOWS 'L:h,h:W;...', WINDOW_GLOBAL = kept base layers of v19's 1,6,11,21
eval "$(/data/chandan.singh/misc/ilogs/.venv/bin/python - $S <<'EOF'
import json, sys
from collections import defaultdict
c = json.load(open(sys.argv[1] + "/config.json"))
lw = defaultdict(list)
for i, w in enumerate(c["ilogs_windows"]):
    lw[w].append(i)
hw = defaultdict(list)
for L, h, w, s in c["ilogs_head_windows"]:
    hw[(L, w)].append(h)
print("LW='%s'" % ";".join(",".join(map(str, v)) + ":%d" % w for w, v in sorted(lw.items())))
print("HW='%s'" % ";".join("%d:%s:%d" % (L, ",".join(map(str, sorted(v))), w) for (L, w), v in sorted(hw.items())))
print("WG='%s'" % ",".join(str(b) for b in (1, 6, 11, 21) if b in c["ilogs_kept_layers"]))
EOF
)"
NODES=${NODES:-2}
# CACHE_ONLY=1 without NAME (2026-12-13): OUT = a fresh cache_only_<job> dir, never the run's (train.py writes args.json / train.out
# to OUT even for --data-cache-only; a v7 cache job overwrote prn13_heal/args.json, since rebuilt)
[ "${CACHE_ONLY:-0}" = 1 ] && [ -z "${NAME:-}" ] && NAME=cache_only_${JOB:-il02-prn$ARM}
export MIX_VERSION=${MIX:-v5} MIX_TOKENS=${MIX_TOKENS:-11.8e9} TEACHER_MODEL=$V19 TEACHER_PACKED=1 K4=0 QAT_EXTRA=n=s8,d=b128 \
       SPLICE_RATE=1.0 SPLICE_CTX=8192 CUTS=logu:5120:5120 SEED=${SEED:-51} PAIRS=/data20/chandan.singh/models/ilogs-pairs/p4096_a1bg \
       PAIR_INIT=untied PAIR_LR_MULT=3 PAIR_SEG_EVENTS=4096 SAVE_EVERY=${SAVE_EVERY:-500} LR=${LR:-3e-5} WARMUP=100 \
       START=$S PAIR_INIT_FROM=$S LAYER_WINDOWS="$LW" HEAD_WINDOWS="$HW" WINDOW_GLOBAL="$WG" \
       STEPS=${STEPS:-30000} MERGE_EVERY=${MERGE_EVERY:-10000} TIME=${TIME:-12:00:00} SKIP_CACHE=${SKIP_CACHE:-1} \
       NAME=${NAME:-prn${ARM}_heal} JOB=${JOB:-il02-prn$ARM} POST=${POST-slurm_scripts/il02_prn_post.sbatch}
[ "$NODES" -gt 1 ] && export SB_EXTRA="--nodes=$NODES ${SB_EXTRA:-}"
echo "ARM=$ARM NAME=$NAME START=$S NODES=$NODES MIX=$MIX_VERSION@$MIX_TOKENS STEPS=$STEPS LAYER_WINDOWS=$LAYER_WINDOWS HEAD_WINDOWS=$HEAD_WINDOWS WINDOW_GLOBAL=$WINDOW_GLOBAL"
if [ "${CACHE_ONLY:-0}" = 1 ]; then SKIP_CACHE=0 exec bash slurm_scripts/il02_v15_heal.sh; fi
if [ "${SMOKE:-0}" = 1 ]; then exec bash slurm_scripts/il02_v15_heal.sh; fi
exec bash slurm_scripts/il02_resubmit.sh
