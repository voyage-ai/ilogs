#!/bin/bash
# Unzip step work (2026-12-12, report 01b): full-batch step profile and unzip-only knob sweeps of ilogs-gpu-v19.7, from a snapshot
# of git HEAD's ilogs/ plus PATCH (unified diff, optional), C extensions built in the snapshot.
# sbatch -J il01-uzs-NAME -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=240G --time=.. --exclude=.. \
#   -o slurm_scripts/slurm_logs/%x_%j.out --export=ALL,PATCH=..,MODE=prof|drain|steady|cmd slurm_scripts/il01_unzip_step.sh
set -e
cd /data/chandan.singh/misc/ilogs/research/compress
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
SNAP=$($PY -c "import sys;sys.path.insert(0,'data/benchmarks');import ab;print(ab.snapshot('uzs_'+__import__('os').environ.get('SLURM_JOB_ID','x')))" | tail -1)
[ -d "$SNAP" ] || exit 1
R=/data/chandan.singh/misc/ilogs; rm -rf $SNAP/ilogs $SNAP/ilogs_research; git -C $R archive HEAD ilogs | tar -x -C $SNAP; git -C $R archive HEAD:research/compress ilogs_research | tar -x -C $SNAP
for f in ilogs/*.so ilogs/cpu/invariant/*.so; do cp -p /data/chandan.singh/misc/ilogs/$f $SNAP/$f 2>/dev/null || true; done
cd $SNAP
if [ -n "$PATCH" ]; then patch -p1 < $PATCH; echo "applied $PATCH"; fi
rm -f setup.py pyproject.toml; cp /data/chandan.singh/misc/ilogs/setup.py /data/chandan.singh/misc/ilogs/pyproject.toml . ; $PY setup.py build_ext --inplace > build_ext.log 2>&1 || (tail build_ext.log; exit 1)
cat SNAPSHOT; git -C /data/chandan.singh/misc/ilogs rev-parse HEAD
export UNZIP_KNOB_CACHE=/scratch/$USER/uzs_cache; mkdir -p $UNZIP_KNOB_CACHE
export GB_VERSION=${GB_VERSION:-ilogs-gpu-v19.7}
K="$PY data/benchmarks/unzip_knobs.py"
case "$MODE" in
  prof)
    ILOGS_ENGINE_PROF=1 ILOGS_ENGINE_PROF_EVERY=8 $PY data/benchmarks/fk_step_prof.py $GB_VERSION gb_enwik9 128 v197 ;;
  drain)  # 8K, 64 MB: every segment starts at once, the whole decode is the drain (the per-GB estimate's drain)
    for s in rate_pairlogs rate_enwik8; do GB_SEGMENT=8192 $K $s 64 drain base: dr2k:DRAIN_ROWS=2048 dr3k:DRAIN_ROWS=3072 dr4k:DRAIN_ROWS=4096,GATE_CAP=1; done ;;
  steady)  # 4K, 64 MB: the steady rate the per-GB estimate uses at 8K
    # then more slots (kv_gb; the archive from the cache, zip does not depend on the slot count)
    for s in rate_pairlogs rate_enwik8; do
      GB_SEGMENT=4096 $K $s 64 steady base: pipe0:UNZIP_PIPE=0 pipe8:UNZIP_PIPE=8 --reps 2
      for kv in 48 56 64; do GB_KVGB=$kv GB_SEGMENT=4096 $K $s 64 kv$kv gcap:GATE_CAP=1; done
    done ;;
  cmd) eval "$CMD" ;;
esac
