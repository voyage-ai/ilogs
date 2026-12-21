#!/bin/bash
# Speculation A/B (unzip drafts only; archives must be byte-identical across arms): one GPU, a frozen code snapshot
# (data/benchmarks/ab.py snapshot()) with the C extensions rebuilt in it, arms interleaved per set.
# Usage: slurm_scripts/il01b_spec_ab.sh NAME "set1 set2" "arm1:ENV=V,ENV2=V arm2:..." [REPS] [TIME]
# Each arm runs gb_archive_bench.py <set> 64 48/128/mk --no-base with GB_VERSION=ilogs-gpu-v19.7 (override per arm),
# GB_TAG=<arm>; GB_SEGMENT per arm (default 8192). Rows -> data/benchmarks/results/v15_gb/bench.jsonl (tagged arms).
set -e
cd /data/chandan.singh/misc/ilogs/research/compress
NAME=$1; SETS=$2; ARMS=$3; REPS=${4:-1}; TIME=${5:-1:00:00}
SNAP=$(/data/chandan.singh/misc/ilogs/.venv/bin/python -c "import sys; sys.path.insert(0, 'data/benchmarks'); import ab; print(ab.snapshot('$NAME'))")
L="set -x; cd $SNAP; cat SNAPSHOT; export TMPDIR=/scratch/\$USER/il_spec_\$SLURM_JOB_ID; mkdir -p \$TMPDIR"
L="$L; /data/chandan.singh/misc/ilogs/.venv/bin/python setup.py build_ext --inplace --build-temp \$TMPDIR/build >/dev/null"
for S in $SETS; do
  for r in $(seq $REPS); do
    for A in $ARMS; do
      N=${A%%:*}; E=${A#*:}; [ "$E" = "$A" ] && E=""
      ENV="GB_VERSION=ilogs-gpu-v19.7 GB_SEGMENT=8192 GB_TAG=$N ${E//,/ }"
      L="$L; env $ENV /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/gb_archive_bench.py $S 64 48/128/mk --no-base"
    done
  done
done
sbatch --parsable -J il01b-$NAME --time $TIME -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=240G \
  --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41 \
  -o slurm_scripts/slurm_logs/%x_%j.out --wrap "$L"
