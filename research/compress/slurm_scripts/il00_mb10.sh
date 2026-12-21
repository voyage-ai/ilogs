#!/bin/bash
# Report 00's 10 MB view, measured (2026-12-14, ilogs-reports): one real 10 MB archive (the first 10 MB of the rate set: enwik9 /
# PairLogs sessions) per (version, segment), zipped and unzipped end to end, in place of the interpolation between the small t1
# run and the 64 MB run (long_bench_table.mb10_estimate). Each (version, segment) runs twice; the second (warm JIT) is used.
# Rows -> data/benchmarks/results/v15_gb/bench.jsonl tagged "mb10m" (mb = 10). One H100 per set, frozen snapshot.
# Usage: slurm_scripts/il00_mb10.sh "sets" "version:segment ..." [TIME]
set -e
cd /data/chandan.singh/misc/ilogs/research/compress
SETS=$1; ARMS=$2; TIME=${3:-3:00:00}
SNAP=$(/data/chandan.singh/misc/ilogs/.venv/bin/python -c "import sys; sys.path.insert(0, 'data/benchmarks'); import ab; print(ab.snapshot('mb10m'))")
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
for S in $SETS; do
  L="set -x; cd $SNAP; cat SNAPSHOT; export TMPDIR=/scratch/\$USER/il00_mb10_\$SLURM_JOB_ID; mkdir -p \$TMPDIR"
  L="$L; $PY setup.py build_ext --inplace --build-temp \$TMPDIR/build >/dev/null"
  for A in $ARMS; do
    V=${A%%:*}; G=${A##*:}
    for rep in 1 2; do
      L="$L; env GB_VERSION=$V GB_SEGMENT=$G GB_TAG=mb10m $PY data/benchmarks/gb_archive_bench.py $S 10 48/128/mk --no-base || echo ARM_FAILED $A"
    done
  done
  sbatch --parsable -J il00-mb10m-$S --time $TIME -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=240G \
    --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41 \
    -o slurm_scripts/slurm_logs/%x_%j.out --wrap "$L"
done
