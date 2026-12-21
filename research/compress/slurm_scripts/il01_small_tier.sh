#!/bin/bash
# il01-small-tier (1 GPU each, 2026-12-12): small-input speed probe, data/benchmarks/small_tier_probe.py, on a frozen code snapshot
# (data/benchmarks/ab.py snapshot()). Usage:
#   slurm_scripts/il01_small_tier.sh NAME TIME sweep "cfg1 cfg2 .." "set1 set2 .."
#   slurm_scripts/il01_small_tier.sh NAME TIME fresh "cfg1 cfg2 .." "set1 set2 .." REPS [cold]
# fresh: per rep, per set, per cfg (interleaved): one zip process then one unzip process, each timed from launch; cold = an empty
# Triton cache dir per process pair (else one job-wide cache, warmed by an untimed first pair).
set -e
cd /data/chandan.singh/misc/ilogs/research/compress
NAME=$1; TIME=$2; MODE=$3; CFGS=$4; SETS=$5; REPS=${6:-1}; COLD=${7:-}
SNAP=$(/data/chandan.singh/misc/ilogs/.venv/bin/python -c "import sys; sys.path.insert(0, 'data/benchmarks'); import ab; print(ab.snapshot('tier_$NAME'))")
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
L="cd $SNAP; cat SNAPSHOT | head -3; export PYTHONPATH=$SNAP HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
L="$L TIER_DIR=/scratch/\$USER/tier_\$SLURM_JOB_ID TRITON_CACHE_DIR=/scratch/\$USER/tier_\$SLURM_JOB_ID/triton TORCHINDUCTOR_CACHE_DIR=/scratch/\$USER/tier_\$SLURM_JOB_ID/inductor ILOGS_CACHE_DIR=/scratch/\$USER/tier_\$SLURM_JOB_ID/ilogs_cache"
[ -n "${EXTRA:-}" ] && L="$L; export $EXTRA"  # EXTRA="ENV=V ...": job-wide env
L="$L; mkdir -p /scratch/\$USER/tier_\$SLURM_JOB_ID; echo start \$(TZ=America/New_York date) \$(hostname)"
F="2>&1 | grep -vE 'psm_|resource_tracker|cache\[rtype\]|^Traceback \(most recent call last\):$' | cut -c1-600"
if [ "$MODE" = sweep ]; then
  L="$L; $PY data/benchmarks/small_tier_probe.py sweep $CFGS -- $SETS $F"
else
  S0=${SETS%% *}; C0=${CFGS%% *}
  # warm cache: one untimed pass over every set and config first (Triton JIT of each shape, the tokenizer cache), results deleted
  [ -z "$COLD" ] && L="$L; for s in $SETS; do for c in $CFGS; do for r in zip unzip; do $PY data/benchmarks/small_tier_probe.py fresh \$r \$s \$c >/dev/null 2>&1; done; done; done; rm -f data/benchmarks/results/small_tier/fresh_*_\${SLURM_JOB_ID}_*.json"
  for r in $(seq $REPS); do for S in $SETS; do
    CL=$CFGS; [ $((r % 2)) = 0 ] && CL=$(echo $CFGS | tr ' ' '\n' | tac | tr '\n' ' ')  # even reps: arms in reverse order
    for C in $CL; do
    if [ -n "$COLD" ]; then E="TIER_COLD=1 ILOGS_CACHE_DIR=/scratch/\$USER/tier_\$SLURM_JOB_ID/coldc_${r}_${S}_${C} TRITON_CACHE_DIR=/scratch/\$USER/tier_\$SLURM_JOB_ID/cold_${r}_${S}_${C} TORCHINDUCTOR_CACHE_DIR=/scratch/\$USER/tier_\$SLURM_JOB_ID/coldi_${r}_${S}_${C}"; else E=""; fi
    for R in zip unzip; do
      [ -n "$COLD" ] && [ $R = unzip ] && E="$E TRITON_CACHE_DIR=/scratch/\$USER/tier_\$SLURM_JOB_ID/coldu_${r}_${S}_${C}"
      L="$L; env $E TIER_T0=\$(date +%s.%N) $PY data/benchmarks/small_tier_probe.py fresh $R $S $C $F"
    done
  done; done; done
  # cold + WARMAFTER=1: one warm rep per set and arm, each process on the cache its own rep-1 cold run filled (same policy for every arm)
  if [ -n "$COLD" ] && [ -n "${WARMAFTER:-}" ]; then for S in $SETS; do for C in $CFGS; do
    L="$L; env ILOGS_CACHE_DIR=/scratch/\$USER/tier_\$SLURM_JOB_ID/coldc_1_${S}_${C} TRITON_CACHE_DIR=/scratch/\$USER/tier_\$SLURM_JOB_ID/cold_1_${S}_${C} TORCHINDUCTOR_CACHE_DIR=/scratch/\$USER/tier_\$SLURM_JOB_ID/coldi_1_${S}_${C} TIER_T0=\$(date +%s.%N) $PY data/benchmarks/small_tier_probe.py fresh zip $S $C $F"
    L="$L; env ILOGS_CACHE_DIR=/scratch/\$USER/tier_\$SLURM_JOB_ID/coldc_1_${S}_${C} TRITON_CACHE_DIR=/scratch/\$USER/tier_\$SLURM_JOB_ID/coldu_1_${S}_${C} TORCHINDUCTOR_CACHE_DIR=/scratch/\$USER/tier_\$SLURM_JOB_ID/coldi_1_${S}_${C} TIER_T0=\$(date +%s.%N) $PY data/benchmarks/small_tier_probe.py fresh unzip $S $C $F"
  done; done; fi
fi
L="$L; rm -rf /scratch/\$USER/tier_\$SLURM_JOB_ID; echo end \$(TZ=America/New_York date)"
sbatch --parsable -J il01-tier-$NAME --time $TIME -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=200G \
  --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41 \
  -o slurm_scripts/slurm_logs/%x_%j.out --wrap "$L"
