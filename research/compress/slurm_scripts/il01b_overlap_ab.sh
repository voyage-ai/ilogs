#!/bin/bash
# Overlap levers A/B (report 01b, 2026-12-13; plan data/benchmarks/results/fable_linux_overlap_plan.md): ilogs-gpu-v20 (GB_VERSION) with
# env-flag arms in ONE job on one H100, from a snapshot of git HEAD's ilogs/ (C extensions built in the snapshot).
# ARMS="off=;fast2=ILOGS_CPU_FAST=2;..." (tag=VAR=val+VAR=val; not commas: sbatch --export splits on them; the first arm is the reference). Per segment in SEGS:
#   warm-up t1_pairlogs per arm (first one cold JIT; sha), t1_enwik8 and xcode (held-out code, 28 MB) per arm,
#   the 64 MB rate sets in order A B .. then reversed (warm replicate), at 4K also rate_pairlogs 128 (98 MiB, tagged t128-ov-<tag>).
# Rows: data/benchmarks/results/v15_gb/bench.jsonl with arm "gb48/128/marker [ov-<tag>]"; table: data/benchmarks/overlap_ab_table.py JOB.
# sbatch -J il01b-ovab -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=240G --time=1:30:00 \
#   --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41 \
#   -o slurm_scripts/slurm_logs/%x_%j.out --export=ALL,ARMS="off=;fast2=ILOGS_CPU_FAST=2",SEGS="4096 16384" slurm_scripts/il01b_overlap_ab.sh
set -eu
cd /data/chandan.singh/misc/ilogs/research/compress
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
SNAP=$($PY -c "import sys;sys.path.insert(0,'data/benchmarks');import ab;print(ab.snapshot('ovab_'+__import__('os').environ.get('SLURM_JOB_ID','x')))" | tail -1)
[ -d "$SNAP" ] || exit 1
R=/data/chandan.singh/misc/ilogs; rm -rf $SNAP/ilogs $SNAP/ilogs_research; git -C $R archive HEAD ilogs | tar -x -C $SNAP; git -C $R archive HEAD:research/compress ilogs_research | tar -x -C $SNAP
for f in ilogs/*.so ilogs/cpu/invariant/*.so; do cp -p /data/chandan.singh/misc/ilogs/$f $SNAP/$f 2>/dev/null || true; done
cd $SNAP
rm -f setup.py pyproject.toml; cp /data/chandan.singh/misc/ilogs/setup.py /data/chandan.singh/misc/ilogs/pyproject.toml . ; $PY setup.py build_ext --inplace > build_ext.log 2>&1 || (tail build_ext.log; exit 1)
cat SNAPSHOT
export PYTHONPATH=$PWD HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
       TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID \
       GB_FMT0=1 GB_VERSION=${GB_VERSION:-ilogs-gpu-v20}
B=data/benchmarks/gb_archive_bench.py
IFS=';' read -ra AR <<< "$ARMS"
TAGS=(); for a in "${AR[@]}"; do TAGS+=("${a%%=*}"); done
REV=(); for ((i=${#TAGS[@]}-1; i>=0; i--)); do REV+=("${TAGS[$i]}"); done
envof() { for a in "${AR[@]}"; do [ "${a%%=*}" = "$1" ] && echo "${a#*=}" | tr '+' ' '; done; }
# run TAG SET MB [TAGPREFIX]
mkdir -p runlogs; echo "full run logs: $PWD/runlogs"
run() { ( export GB_TAG=${4:-}ov-$1; for kv in $(envof $1); do export "$kv"; done
          lg=runlogs/${4:-}$1_$2_$3_s${GB_SEGMENT}_$(date +%s).log
          $PY $B $2 $3 48/128/mk --no-base > $lg 2>&1; grep -E '^\{|Error|error|Traceback' $lg | cut -c1-400 ) || echo "FAILED $1 $2"; }
echo "start $(TZ=America/New_York date) on $(hostname) ARMS=$ARMS SEGS=$SEGS"; nvidia-smi --query-gpu=name --format=csv,noheader | head -1
for SEG in $SEGS; do
  export GB_SEGMENT=$SEG
  for t in "${TAGS[@]}"; do run $t t1_pairlogs 64; done
  for s in t1_enwik8 xcode; do for t in "${TAGS[@]}"; do run $t $s 64; done; done
  for s in rate_pairlogs rate_enwik8; do for t in "${TAGS[@]}"; do run $t $s 64; done; done
  for s in rate_pairlogs rate_enwik8; do for t in "${REV[@]}"; do run $t $s 64; done; done
  if [ "$SEG" = 4096 ]; then
    for t in "${TAGS[@]}" "${REV[@]}"; do run $t rate_pairlogs 128 t128-; done
  fi
done
echo "end $(TZ=America/New_York date)"
