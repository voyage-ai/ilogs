#!/bin/bash
# Real 1 GB archives end to end (plan step 1, data/benchmarks/results/fable_overfit_critique.md Sec. 4), one H100, one input SET
# per job: every arm in ARMS ("version:segment ...", run in this order) zipped in one fresh process and unzipped in another
# (data/benchmarks/real_gb.py; archives on /data20), after the estimator inputs of the same job (data/benchmarks/gb_archive_bench.py,
# GB_FMT0=1, tagged [rgb]: Table 1 cut T1 at each arm's segment, and with EST=1 also the 64 MB rate cut RATE at each segment
# and at 4K, whose steady rate the estimator borrows when a long-segment rate run never fills the GPU). The estimator runs also
# compile the kernels of every (version, segment), so no timed arm pays first-use JIT. Code: a snapshot of git HEAD's ilogs/.
# sbatch -J il01b-rgb-<set>-r<rep> -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=240G --time=.. --exclude=.. \
#   -o slurm_scripts/slurm_logs/%x_%j.out --export=ALL,SET=gb_enwik9,T1=t1_enwik8,RATE=rate_enwik8,REP=1,EST=1,ARMS="..." \
#   slurm_scripts/il01b_real_gb.sh
# UNZIP_ONLY=1 skips the zip and unzips the archive an earlier job left on /data20 (e.g. after a time-out in unzip).
set -eu
cd /data/chandan.singh/misc/ilogs/research/compress
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
SNAP=$($PY -c "import sys;sys.path.insert(0,'data/benchmarks');import ab;print(ab.snapshot('rgb_'+__import__('os').environ.get('SLURM_JOB_ID','x')))" | tail -1)
[ -d "$SNAP" ] || exit 1
R=/data/chandan.singh/misc/ilogs; rm -rf $SNAP/ilogs $SNAP/ilogs_research; git -C $R archive HEAD ilogs | tar -x -C $SNAP; git -C $R archive HEAD:research/compress ilogs_research | tar -x -C $SNAP
for f in ilogs/*.so ilogs/cpu/invariant/*.so; do cp -p /data/chandan.singh/misc/ilogs/$f $SNAP/$f 2>/dev/null || true; done
cd $SNAP
rm -f setup.py pyproject.toml; cp /data/chandan.singh/misc/ilogs/setup.py /data/chandan.singh/misc/ilogs/pyproject.toml . ; $PY setup.py build_ext --inplace > build_ext.log 2>&1 || (tail build_ext.log; exit 1)
cat SNAPSHOT
export PYTHONPATH=$PWD HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
       TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID \
       GB_FMT0=1 GB_TAG=rgb
B=data/benchmarks/gb_archive_bench.py
run() { GB_VERSION=$1 GB_SEGMENT=$2 $PY $B $3 64 48/128/mk --no-base 2>&1 | tee -a $SNAP/full.log | grep -E '^\{|Error|error' | cut -c1-300; }
if [ "${SMOKE:-0}" = 1 ]; then for a in $ARMS; do v=${a%%:*}; s=${a##*:}; for m in zip unzip; do RGB_MB=4 ARCH_DIR=/data20/chandan.singh/runs/real_gb_v202/smoke $PY data/benchmarks/real_gb.py $m $T1 $v $s 0 2>&1 | tail -3; done; done; rm -f data/benchmarks/results/real_gb_v202/${T1}_*_r0.json; exit 0; fi
echo "start $(TZ=America/New_York date) on $(hostname) SET=$SET REP=$REP EST=${EST:-0} ARMS=$ARMS"
declare -A seen
for a in $ARMS; do
  v=${a%%:*}; s=${a##*:}
  run $v $s $T1
  if [ "${EST:-0}" = 1 ]; then
    run $v $s $RATE
    [ -n "${seen[$v]:-}" ] || { run $v 4096 $RATE; seen[$v]=1; }
  fi
done
echo "estimator inputs done $(TZ=America/New_York date)"
for a in $ARMS; do
  v=${a%%:*}; s=${a##*:}
  [ "${UNZIP_ONLY:-0}" = 1 ] || $PY data/benchmarks/real_gb.py zip $SET $v $s $REP 2>&1 | tee -a $SNAP/full.log | grep -E '^\{|Error|error' | cut -c1-400
  $PY data/benchmarks/real_gb.py unzip $SET $v $s $REP 2>&1 | tee -a $SNAP/full.log | grep -E '^\{|Error|error' | cut -c1-400
  echo "arm $a done $(TZ=America/New_York date)"
done
echo "end $(TZ=America/New_York date)"
