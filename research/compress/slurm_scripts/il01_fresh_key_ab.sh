#!/bin/bash
# Gate-key fix and CPU-drafter fix, one H100 (2026-12-12, report 01b). Two snapshots of git BASE's ilogs/ (C extensions built in
# each): OLD = BASE, NEW = BASE + PATCH (ILOGS_FRESH_KEY flag, CPU drafter reuse / threshold / no attach by name).
#  1. loop check (data/benchmarks/cpu_draft_loop.py loop): OLD (to reproduce the reported hang; hard timeout), then NEW
#  2. drafter threshold timing (cpu_draft_loop.py min) on NEW
#  3. A/B, 8K, 64 MB rate_pairlogs / rate_enwik8 interleaved x2: NEW flag off (fk0) / on (fk1), OLD once (fkold); then 256 MB
#     gb_enwik9 fk0 / fk1 once (data/benchmarks/gb_archive_bench.py, GB_FMT0=1, 64 48/128/mk --no-base)
# sbatch -J il01-fkab -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=240G --time=1:30:00 --exclude=.. \
#   -o slurm_scripts/slurm_logs/%x_%j.out --export=ALL,BASE=<commit>,PATCH=<diff> slurm_scripts/il01_fresh_key_ab.sh
set -e
cd /data/chandan.singh/misc/ilogs/research/compress
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
mk() {  # $1 name, $2 patch or empty -> prints the snapshot dir
  local S
  S=$($PY -c "import sys;sys.path.insert(0,'data/benchmarks');import ab;print(ab.snapshot('$1_'+__import__('os').environ.get('SLURM_JOB_ID','x')))" | tail -1)
  rm -rf $S/ilogs; git archive $BASE ilogs | tar -x -C $S
  for f in ilogs/*.so ilogs/cpu/invariant/*.so; do cp -p $f $S/$f 2>/dev/null || true; done
  if [ -n "$2" ]; then (cd $S && patch -s -p1 < $2) >&2; fi
  (cd $S && rm -f setup.py && cp /data/chandan.singh/misc/ilogs/setup.py . && $PY setup.py build_ext --inplace > build_ext.log 2>&1) >&2
  echo $S
}
OLD=$(mk fkold ""); NEW=$(mk fknew "$PATCH")
echo "BASE $BASE OLD $OLD NEW $NEW"; nvidia-smi --query-gpu=name --format=csv,noheader
V=ilogs-gpu-v19.9
echo "== loop OLD"; (cd $OLD && DEADLINE=90 timeout 420 $PY data/benchmarks/cpu_draft_loop.py loop $V 50 2>&1 | tail -n 400; echo "exit ${PIPESTATUS[0]}") || true
pkill -u $USER -f "cpu_draft_loop.py" || true; sleep 2
echo "== loop NEW"; (cd $NEW && DEADLINE=90 timeout 600 $PY data/benchmarks/cpu_draft_loop.py loop $V 50 2>&1 | tail -n 400; echo "exit ${PIPESTATUS[0]}") || true
echo "== min NEW"; (cd $NEW && DEADLINE=120 timeout 900 $PY data/benchmarks/cpu_draft_loop.py min ilogs-gpu-v19.10 2; echo "exit $?") || true
echo "== A/B"
export GB_VERSION=$V GB_FMT0=1 GB_SEGMENT=8192
B=data/benchmarks/gb_archive_bench.py
for s in rate_pairlogs rate_enwik8; do
  (cd $OLD && GB_TAG=fkold $PY $B $s 64 48/128/mk --no-base)
  (cd $NEW && GB_TAG=fk0 $PY $B $s 64 48/128/mk --no-base)
  (cd $NEW && GB_TAG=fk1 ILOGS_FRESH_KEY=1 $PY $B $s 64 48/128/mk --no-base)
  (cd $NEW && GB_TAG=fk1 ILOGS_FRESH_KEY=1 $PY $B $s 64 48/128/mk --no-base)
  (cd $NEW && GB_TAG=fk0 $PY $B $s 64 48/128/mk --no-base)
done
(cd $NEW && GB_TAG=fk0 $PY $B gb_enwik9 256 48/128/mk --no-base)
(cd $NEW && GB_TAG=fk1 ILOGS_FRESH_KEY=1 $PY $B gb_enwik9 256 48/128/mk --no-base)
echo done
