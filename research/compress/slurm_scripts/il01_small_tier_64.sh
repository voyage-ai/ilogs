#!/bin/bash
# il01-tier-64 (1 GPU, 2026-12-12): the 64 MB rate pair is unchanged by the small-input work. Two frozen snapshots (data/benchmarks/ab.py):
# "ref" = the working tree with ilogs/engine/coder.py and ilogs/archive/gb.py from git HEAD, "new" = the working tree; arms interleaved,
# gb_archive_bench.py SET 64 48/128/mk --no-base, GB_FMT0=1, 8K. Rows -> data/benchmarks/results/v15_gb/bench.jsonl (GB_TAG tier64_ref / tier64_new).
# Usage: slurm_scripts/il01_small_tier_64.sh NEWVERSION [REPS] [TIME]
set -e
cd /data/chandan.singh/misc/ilogs/research/compress
NV=${1:-ilogs-gpu-v19.9}; REPS=${2:-2}; TIME=${3:-1:00:00}
mk() { /data/chandan.singh/misc/ilogs/.venv/bin/python -c "import sys; sys.path.insert(0, 'data/benchmarks'); import ab; print(ab.snapshot('$1'))"; }
NEW=$(mk tier64_new); REF=$(mk tier64_ref)
for f in ilogs/engine/coder.py ilogs/archive/gb.py; do git show HEAD:$f > $REF/$f; done
echo "ref: HEAD engine_coder.py gb_archive.py" >> $REF/SNAPSHOT
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
L="set -x; export TMPDIR=/scratch/\$USER/il_t64_\$SLURM_JOB_ID; mkdir -p \$TMPDIR"
for S in rate_pairlogs rate_enwik8; do for r in $(seq $REPS); do
  for A in ref new; do
    D=$REF; V=ilogs-gpu-v19.9; [ $A = new ] && D=$NEW && V=$NV
    L="$L; cd $D; env PYTHONPATH=$D ILOGS_CACHE_DIR=/data20/chandan.singh/cache/ilogs GB_VERSION=$V GB_SEGMENT=8192 GB_FMT0=1 GB_TAG=tier64_$A $PY data/benchmarks/gb_archive_bench.py $S 64 48/128/mk --no-base 2>&1 | grep -vE 'psm_|resource_tracker|rtype|^Traceback|warn' | tail -n 3 | cut -c1-400"
  done
done; done
sbatch --parsable -J il01-tier-64 --time $TIME -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=240G \
  --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41 \
  -o slurm_scripts/slurm_logs/%x_%j.out --wrap "$L"
