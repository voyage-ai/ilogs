#!/bin/bash
# Report 00 Fig. 3 & ablation table relative to the final release ilogs-gpu-v21.1 (2026-12-14): one H100 per (job, set), a frozen
# code snapshot (data/benchmarks/ab.py), the v21.1 control first and last in the same job. Arms: research/compress/ilogs_research/versions.py
# "ilogs-gpu-v21.1-abl-<knob>". Rows -> data/benchmarks/results/v15_gb/bench.jsonl tagged "abl21-<knob>" / "abl21-ref".
# Usage: slurm_scripts/il00_ablate21.sh NAME "sets" "segments" "arm arm ..." [TIME]
#   arm: knob[:copyarm] (copy arm default 48/128/mk); knobs noengine / basemodel-noengine also get the CPU-pipeline env switches
set -e
cd /data/chandan.singh/misc/ilogs/research/compress
NAME=$1; SETS=$2; SEGS=$3; ARMS=$4; TIME=${5:-3:00:00}; MB=${MB:-64}
SNAP=$(/data/chandan.singh/misc/ilogs/.venv/bin/python -c "import sys; sys.path.insert(0, 'data/benchmarks'); import ab; print(ab.snapshot('abl21-$NAME'))")
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
NOENV="GB_SPEC=0 ILOGS_CPU_DRAFT=0 ILOGS_PAR_HOIST=0 ILOGS_PREP_PROC=0 ILOGS_FIELDS_PAR=0 ILOGS_PARSE_FAST=0 ILOGS_TOK_NATIVE=0 ILOGS_UNZIP_PIPE=0 ILOGS_DP_SPLIT=0"
for S in $SETS; do
  L="set -x; cd $SNAP; cat SNAPSHOT; export TMPDIR=/scratch/\$USER/il00_abl21_\$SLURM_JOB_ID; mkdir -p \$TMPDIR"
  L="$L; $PY setup.py build_ext --inplace --build-temp \$TMPDIR/build >/dev/null"
  for G in $SEGS; do
    REF="env GB_VERSION=ilogs-gpu-v21.1 GB_SEGMENT=$G GB_TAG=abl21-ref $PY data/benchmarks/gb_archive_bench.py $S $MB 48/128/mk --no-base"
    L="$L; $REF"
    for A in $ARMS; do
      K=${A%%:*}; C=48/128/mk; [ "$A" != "$K" ] && C=${A#*:}
      E=""; case $K in noengine|basemodel-noengine) E=$NOENV;; nospec|nospec-*) E="GB_SPEC=0";; esac
      L="$L; env GB_VERSION=ilogs-gpu-v21.1-abl-$K GB_SEGMENT=$G GB_TAG=abl21-$K $E $PY data/benchmarks/gb_archive_bench.py $S $MB $C --no-base || echo ARM_FAILED $K"
    done
    L="$L; $REF"
  done
  sbatch --parsable -J il00-abl21-$NAME-$S --time $TIME -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=240G \
    --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41 \
    -o slurm_scripts/slurm_logs/%x_%j.out --wrap "$L"
done
