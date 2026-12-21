#!/bin/bash
# Copy of il00_ablate.sh for ablation A (base model): the snapshot takes ilogs/ from git HEAD (plus the live research/compress/ilogs_research/versions.py for
# the new entries), so uncommitted engine / archive edits of other sessions stay out. Report 00 Fig. 3 ablations, measured: one H100 per set, a frozen code snapshot (data/benchmarks/ab.py), each segment length run
# for the v19.7 reference arm and the ablation arm in the same job (same machine). Rows -> data/benchmarks/results/v15_gb/bench.jsonl,
# tagged "abl-<NAME>-ref" / "abl-<NAME>".
# Usage: slurm_scripts/il00_ablate.sh NAME "set1 set2" "segments" "ARM_ENV" ARM_COPY [TIME]
#   ARM_ENV: space-separated env for the ablation arm (GB_VERSION=..., GB_SPEC=0, ...); ARM_COPY: its bench arm (e.g. 1000000000/1000000000/mk)
set -e
cd /data/chandan.singh/misc/ilogs/research/compress
NAME=$1; SETS=$2; SEGS=$3; AENV=$4; ACOPY=$5; TIME=${6:-4:00:00}
SNAP=$(/data/chandan.singh/misc/ilogs/.venv/bin/python -c "import sys; sys.path.insert(0, 'data/benchmarks'); import ab; print(ab.snapshot('abl-$NAME'))")
R=/data/chandan.singh/misc/ilogs; rm -rf $SNAP/ilogs $SNAP/ilogs_research; git -C $R archive HEAD ilogs | tar -x -C $SNAP; git -C $R archive HEAD:research/compress ilogs_research | tar -x -C $SNAP; cp research/compress/ilogs_research/versions.py $SNAP/ilogs/versions.py
echo "ilogs/ = git HEAD $(git rev-parse --short HEAD) + live versions.py" >> $SNAP/SNAPSHOT
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
for S in $SETS; do
  L="set -x; cd $SNAP; cat SNAPSHOT; export TMPDIR=/scratch/\$USER/il00_abl_\$SLURM_JOB_ID; mkdir -p \$TMPDIR"
  L="$L; $PY setup.py build_ext --inplace --build-temp \$TMPDIR/build >/dev/null"
  for G in $SEGS; do
    L="$L; env GB_VERSION=ilogs-gpu-v19.7 GB_SEGMENT=$G GB_TAG=abl-$NAME-ref $PY data/benchmarks/gb_archive_bench.py $S 64 48/128/mk --no-base"  # reference arm: v19.7 as shipped
    L="$L; env GB_VERSION=ilogs-gpu-v19.7 GB_SEGMENT=$G GB_TAG=abl-$NAME $AENV $PY data/benchmarks/gb_archive_bench.py $S 64 $ACOPY --no-base"
  done
  sbatch --parsable -J il00-abl-$NAME-$S --time $TIME -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=240G \
    --exclude=voyage-gpu-[1-2],voyage-gpu-41 -o slurm_scripts/slurm_logs/%x_%j.out --wrap "$L"
done
