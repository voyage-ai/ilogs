#!/usr/bin/env bash
# Report 02 Sec. 6: heal a layer-pruned coder by full fine-tuning (fp32 master weights, frozen tied embedding), optionally distilling
# from the unpruned round 3 pilot (TEACHER; fused KD loss, soft target (1-KD_ALPHA) onehot + KD_ALPHA teacher softmax).
# The student starts from the pilot's merged weights with only the layers in KEEP (JSON from prune_scan.py or a comma list).
# Submit from research/compress:  KEEP=<keep_dropK.json> TEACHER=<merged|none> CAPS='{...}' STEPS=N sbatch slurm_scripts/il02_heal.sbatch
# Report 02 Sec. 7 (ilogs-lm-0.03) options, all off by default: TOK_ROOT=qwen3_zip (the coder's LM input, prepare_zip.py),
# GEN_TEACHER=<checkpoint|none> (teacher of the general-text rows; default TEACHER), GEN_SHARE=0.45 (general share of the selected
# tokens), CUTS=0.33 (docs cut at random segment lengths), KEEP unset = all layers (the 28-layer teacher), EVAL_ONLY=1 (evaluate
# MODEL on every eval set and exit; OUT gets only log.jsonl). The four runs and their commands: report 02 Sec. 7.
# Long context: TOK_ROOT=qwen3_zip32 (documents with S up to 32,768), CUTS=logu:512:32768 (segment lengths log-uniform, any root),
# LONG_EVAL=1, GEN_KD_ALPHA (KD weight of the general rows; KD_ALPHA is the agent rows'). Long rows are B x T tokens: B >= 2.
#SBATCH --job-name=il02-heal
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=800G
#SBATCH --time=04:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41,voyage-gpu-8
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false TRITON_DEFAULT_FP_FUSION=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       TORCHINDUCTOR_COMPILE_THREADS=1
# PRIVATE_CACHE=1: this job compiles into its own inductor / triton cache directories (parallel jobs writing the shared NFS
# cache at once died with "OSError: Stale file handle", 2026-12-08). Costs one cold compile per job.
[ "${PRIVATE_CACHE:-0}" = 1 ] && { export TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID; mkdir -p $TORCHINDUCTOR_CACHE_DIR $TRITON_CACHE_DIR; }
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
PILOT=/data20/chandan.singh/runs/lp03_ft/pilot_2656665/merged
MODEL=${MODEL:-$PILOT}; TEACHER=${TEACHER:-$PILOT}
OUT=${OUT:-/data20/chandan.singh/runs/lp03_ft/heal_$SLURM_JOB_ID}; mkdir -p $OUT   # OUT=<earlier run dir> resumes
DEFCAPS='{"*": 25000000, "fineweb_edu": 600000000}'; CAPS=${CAPS:-$DEFCAPS}; echo "caps $CAPS keep ${KEEP:-all} teacher $TEACHER"
TARGS=""; [ "$TEACHER" != none ] && TARGS="--teacher $TEACHER --kd-alpha ${KD_ALPHA:-0.5}"
[ -n "${GEN_TEACHER:-}" ] && TARGS="$TARGS --general-teacher $GEN_TEACHER --kd-alpha ${KD_ALPHA:-0.5} --general-kd-alpha ${GEN_KD_ALPHA:-0.5}"
ZARGS="--tok-root ${TOK_ROOT:-qwen3_min} --general-share ${GEN_SHARE:-0} --cuts ${CUTS:-0}"
[ -n "${SOURCES:-}" ] && ZARGS="$ZARGS --sources $SOURCES"   # default: every catalog source in the token root (plus catalog.GENERAL)
[ -n "${GENERAL:-}" ] && ZARGS="$ZARGS --general $GENERAL"   # which of the sources are general text (own rows, GEN_TEACHER, GEN_SHARE)
[ -n "${DATA_CACHE:-}" ] && ZARGS="$ZARGS --data-cache $DATA_CACHE"   # reuse the selected units of an identical data spec (saves the 2-3 min corpus load; 15 min before 2026-12-08)
[ "${DATA_CACHE_ONLY:-0}" = 1 ] && ZARGS="$ZARGS --data-cache-only"   # build that entry and exit, CPU-only: sbatch --gres=gpu:0 --cpus-per-task=32 (threaded load, ILOGS_DATA_PROCS; 2 min for mix v3, 64 CPUs no faster)
[ "${CAP_UNITS:-0}" = 1 ] && ZARGS="$ZARGS --cap-units"   # CAPS count units, not whole docs (exact domain shares; mix.py sets it)
[ -n "${TOKONLY:-}" ] && ZARGS="$ZARGS --tokonly-sources $TOKONLY"   # sources read from tokens/qwen3_min_tokonly (mix.py prints all four lists)
[ "${LONG_EVAL:-0}" = 1 ] && ZARGS="$ZARGS --long-eval"   # enwik8 / PairLogsLong at S = 32,768 with bits per token by position
[ -n "${SPLICE_CTX:-}" ] && ZARGS="$ZARGS --splice-ctx $SPLICE_CTX"   # tokens before the unit the splice parse sees (default 16384)
[ -n "${SPLICE_MIN:-}" ] && ZARGS="$ZARGS --splice-min $SPLICE_MIN"   # minimum copy length of the splice parse (default 64 = the GB archive's m_far)
[ -n "${TRAIN_EMBED:-}" ] && ZARGS="$ZARGS --train-embed"   # with --full-ft: the tied embedding / head trains too (width_project.py students)
[ -n "${TRAIN_MARKER:-}" ] && ZARGS="$ZARGS --train-marker"   # SPLICE=B: the marker's input embedding row trains (qwen3.enable_marker)
[ -n "${SPLICE:-}" ] && ZARGS="$ZARGS --splice $SPLICE --splice-rate ${SPLICE_RATE:-1.0}"   # v15: training rows with long repeats cut out (splice.py; A plain, B marker); not part of the data cache
[ "${EVAL_ONLY:-0}" = 1 ] && { ZARGS="$ZARGS --eval-only"; TARGS=""; }
KARGS=""; [ -n "${KEEP:-}" ] && KARGS="--keep-layers $KEEP"
[ -n "${QAT:-}" ] && KARGS="$KARGS --qat $QAT --qat-start ${QAT_START:-0.75}"   # fake quantization for the last steps, e.g. QAT=k=fp8,v=fp8,w=int8
[ -n "${BALANCE_STEPS:-}" ] && KARGS="$KARGS --balance-steps $BALANCE_STEPS"   # steps per window in which ranks get micro-batches of similar cost
[ "${STEP_STATS:-0}" = 1 ] && KARGS="$KARGS --step-stats"   # per-step loss and unit-length spread in the train log lines
[ -n "${MERGE_EVERY:-}" ] && KARGS="$KARGS --merge-every $MERGE_EVERY"   # merged_step<N> only at multiples of this; lora_last.pt at every SAVE_EVERY
[ "${MERGE_SAVES:-0}" = 1 ] && KARGS="$KARGS --merge-saves"   # OUT/merged_step<N> at every save (held-out evals during the run)
[ "${PHASE_TIMES:-0}" = 1 ] && KARGS="$KARGS --phase-times"   # seconds per step by phase, over ranks
[ "${ONE_LAYOUT:-0}" = 1 ] && KARGS="$KARGS --one-layout"   # one compiled graph for every batch layout (same units, masks and kernel arguments)
[ -n "${WINDOW_GLOBAL:-}" ] && KARGS="$KARGS --window-global $WINDOW_GLOBAL"   # hybrid: base layers with full attention (others: 1,024 + 4 sinks)
[ -n "${LAYER_WINDOWS:-}" ] && KARGS="$KARGS --layer-windows $LAYER_WINDOWS"   # per-layer windows on top of the hybrid, e.g. 0,2,3,4,5,7,9,10:512 (stored layers; config ilogs_windows)
[ -n "${K4_LAYERS:-}" ] && KARGS="$KARGS --k4-layers $K4_LAYERS"   # K4 keys (QAT g=k4) on these stored layers, windowed or not, e.g. 3,10 (config ilogs_k4_layers)
[ -n "${HEAD_WINDOWS:-}" ] && KARGS="$KARGS --head-windows $HEAD_WINDOWS"   # per-KV-head windows L:h,h:W[;...] (config ilogs_head_windows)
[ -n "${STRIDE_HEADS:-}" ] && KARGS="$KARGS --stride-heads $STRIDE_HEADS"   # strided long heads L:h,h:S[:LAG][;...] (config ilogs_stride_heads)
[ -n "${KV_SHARE:-}" ] && KARGS="$KARGS --kv-share $KV_SHARE"   # cross-layer KV sharing, e.g. 8:1,14:6 (reader:source, stored layers; config ilogs_kv_share)
[ -n "${STRIDE:-}" ] && KARGS="$KARGS --stride $STRIDE"   # strided global memory in the non-windowed layers (saved as ilogs_stride)
[ -n "${PAIRS:-}" ] && KARGS="$KARGS --pairs $PAIRS --pair-init ${PAIR_INIT:-untied} --pair-lr-mult ${PAIR_LR_MULT:-1}${PAIR_COMPOSE:+ --pair-compose $PAIR_COMPOSE}${PAIR_FREEZE:+ --pair-freeze-trunk}${PAIR_SEG_EVENTS:+ --pair-seg-events $PAIR_SEG_EVENTS}${PAIR_INIT_FROM:+ --pair-init-from $PAIR_INIT_FROM}${PAIR_COMPOSE_INIT:+ --pair-compose-init $PAIR_COMPOSE_INIT}"   # token pairs (pairs.py): dict dir or none (literal control, same loss path)
[ -n "${ROW_T:-}" ] && KARGS="$KARGS --T $ROW_T"   # row length (default 16,512); a pair unit (n + 1 tokens) must fit one row
[ "${TEACHER_PACKED:-0}" = 1 ] && KARGS="$KARGS --teacher-packed"   # PAIRS: pair-model teacher (same dictionary) on the packed student rows, KD over the full head (il02-kvw2)
[ -n "${COLD_WEIGHTS:-}" ] && KARGS="$KARGS --cold-weights $COLD_WEIGHTS"   # il02-sink: cold-start loss weights by in-unit position, e.g. 64:2,256:1.5 (--teacher-packed rows)
[ -n "${SEED:-}" ] && KARGS="$KARGS --seed $SEED"   # data order / doc selection seed (default 0); SEED=1 draws fresh docs from the capped sources
LAUNCH="-m torch.distributed.run --standalone --nproc_per_node ${NPROC:-8}"
[ "${DATA_CACHE_ONLY:-0}" = 1 ] && [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && LAUNCH=""   # CPU-only cache build: sbatch --gres=gpu:0
# Multi-node (il02-prn, 2026-12-12): sbatch --nodes=N (N > 1) runs one torch.distributed.run per node through srun (static
# rendezvous on the first node, --node-rank from SLURM_NODEID, port 24000 + job id mod 1000: the voyage-4.5 00_train.slurm launch);
# per-node compile caches (<cache dir>/n<node id>); world = N x NPROC; train.py reads RANK / LOCAL_RANK, rank 0 alone writes, the data cache is shared. The global batch is
# B x T x world: N nodes give N x the tokens per step of one node.
SRUN=""
if [ "${SLURM_NNODES:-1}" -gt 1 ] && [ -n "$LAUNCH" ]; then
    MA=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1); PORT=$(( 24000 + SLURM_JOB_ID % 1000 ))
    LAUNCH="-m torch.distributed.run --nnodes $SLURM_NNODES --nproc_per_node ${NPROC:-8} --master-addr $MA --master-port $PORT"
    SRUN="srun --nodes=$SLURM_NNODES --ntasks=$SLURM_NNODES --ntasks-per-node=1 --cpus-per-task=${SLURM_CPUS_PER_TASK:-96} --kill-on-bad-exit=1 bash -c"
    echo "multi-node: $SLURM_NNODES nodes ($SLURM_JOB_NODELIST), master $MA:$PORT"
fi
run_train() { if [ -n "$SRUN" ]; then $SRUN "export TORCHINDUCTOR_CACHE_DIR=\$TORCHINDUCTOR_CACHE_DIR/n\$SLURM_NODEID TRITON_CACHE_DIR=\$TRITON_CACHE_DIR/n\$SLURM_NODEID; mkdir -p \$TORCHINDUCTOR_CACHE_DIR \$TRITON_CACHE_DIR; exec $PY $LAUNCH --node-rank \$SLURM_NODEID $(printf '%q ' "$@")"; else $PY $LAUNCH "$@"; fi; }
run_train -m ilogs.finetune.train --out $OUT --model $MODEL \
  --caps "$CAPS" --steps ${STEPS:-4000} --warmup ${WARMUP:-100} --lr ${LR:-3e-5} --rank 0 --full-ft $KARGS $TARGS $ZARGS \
  --eval-every ${EVAL_EVERY:-1000} --eval-tokens ${EVAL_TOKENS:-2000000} --save-every ${SAVE_EVERY:-500} --log-every ${LOG_EVERY:-50} \
  --profile ${PROFILE:-300} --attn fa4 --B ${B:-3} 2>&1 | tee $OUT/train.out | grep -E '"eval|Error|error|Traceback' | tail -40
echo "end $(TZ=America/New_York date)"
