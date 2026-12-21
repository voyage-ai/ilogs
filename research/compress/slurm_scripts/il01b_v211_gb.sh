#!/bin/bash
# ilogs-gpu-v21.1 (batched n-gram mixture probe, 2026-12-13) against a same-job ilogs-gpu-v21 control, one H100, at segment $SEG,
# from a snapshot of the working tree's ilogs/ (data/benchmarks/ab.py snapshot; C extensions built in the snapshot).
# MODE=bench: as il01b_prn_gb.sh MODE=r2 (the v21 final curve, jobs 2687225-31): t1_pairlogs zipped twice per version (determinism),
#   then t1_enwik8 t1_pairlogs rate_pairlogs rate_enwik8 with the control first, the rate sets again with v21.1 first (both
#   orders), then t1_loghub rate_loghub (as r2's HELD); at 4K the 128 MB PairLogs runs ("[t128-<v>]") in both orders. Table: prn_gb_table.py --v211 --r128.
# MODE=dev: data/benchmarks/v211_check.py dev (DEV type panel files, zip time at 1K / 2K / 4K / 8K, same-sha check);
# MODE=fix: the lazy encoder child check (tiny inputs, API tiers, 2K / 8K shas and timing, daemon fallback).
# MODE=api: data/benchmarks/v211_check.py api (API inputs in each size tier, same frames), then tests/daemon_fallback_check.py
#   ilogs-gpu-v21.1 (no-fork fallback: same shas and round trips).
# sbatch -J il01b-v211-gb-sSEG -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=240G --time=.. \
#   --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41 \
#   -o slurm_scripts/slurm_logs/%x_%j.out --export=ALL,SEG=2048,MODE=bench slurm_scripts/il01b_v211_gb.sh
set -eu
cd /data/chandan.singh/misc/ilogs/research/compress
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
SNAP=$($PY -c "import sys;sys.path.insert(0,'data/benchmarks');import ab;print(ab.snapshot('v211_'+__import__('os').environ.get('SLURM_JOB_ID','x')))" | tail -1)
[ -d "$SNAP" ] || exit 1
for f in ilogs/*.so ilogs/cpu/invariant/*.so; do cp -p /data/chandan.singh/misc/ilogs/$f $SNAP/$f 2>/dev/null || true; done
cd $SNAP
rm -f setup.py pyproject.toml; cp /data/chandan.singh/misc/ilogs/setup.py /data/chandan.singh/misc/ilogs/pyproject.toml . ; $PY setup.py build_ext --inplace > build_ext.log 2>&1 || (tail build_ext.log; exit 1)
head -1 SNAPSHOT
export PYTHONPATH=$PWD HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
       TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID
echo "start $(TZ=America/New_York date) on $(hostname) SEG=${SEG:-} MODE=$MODE"
if [ "$MODE" = fix ] || [ "$MODE" = fixbench ]; then  # (fixbench: the 2K / 8K bench part only) lazy encoder child (2026-12-14): v21.1 with the fix (lazy) against the child started with the first
  # batch (eager: ILOGS_NMIX_FORK_AFTER_S=0, the round-2 behaviour; a research flag, so ILOGS_RESEARCH=1): tiny-input loop in both
  # orders, API tier shas, t1_pairlogs shas and rate_enwik8 zip at 2K / 8K, then the daemon fallback check (lazy)
  N=ilogs-gpu-v21.1; EAGER="env ILOGS_RESEARCH=1 ILOGS_NMIX_FORK_AFTER_S=0"
  if [ "$MODE" = fix ]; then
    $PY data/benchmarks/v211_tiny.py $N; $EAGER $PY data/benchmarks/v211_tiny.py $N; $EAGER $PY data/benchmarks/v211_tiny.py $N; $PY data/benchmarks/v211_tiny.py $N
    V211_CODERS=$N V211_OUT=v211_api_sha_lazy.json $PY data/benchmarks/v211_check.py api || echo "V211 CHECK FAILED"
    $EAGER V211_CODERS=$N V211_OUT=v211_api_sha_eager.json $PY data/benchmarks/v211_check.py api || echo "V211 CHECK FAILED"
    $PY -P tests/daemon_fallback_check.py $N || echo "DAEMON FALLBACK FAILED"
  fi
  for S in 2048 8192; do for s in t1_pairlogs rate_enwik8; do for e in lazy eager; do
    v="GB_FMT0=1"; [ $e = eager ] && v="$v ILOGS_RESEARCH=1 ILOGS_NMIX_FORK_AFTER_S=0 GB_TAG=eager"
    env $v GB_SEGMENT=$S GB_VERSION=$N $PY data/benchmarks/gb_archive_bench.py $s 64 48/128/mk --no-base 2>&1 | grep -E '^\{|Error' | cut -c1-500
  done; done; done
  echo "end $(TZ=America/New_York date)"; exit 0
fi
if [ "$MODE" = dev ] || [ "$MODE" = api ]; then
  if [ "$MODE" = dev ]; then  # one process per segment (one coder per process: a second coder's KV cache does not fit)
    for S in ${SEGS:-1024 2048 4096 8192}; do SEGS=$S $PY data/benchmarks/v211_check.py dev || echo "V211 CHECK FAILED"; done
  else
    $PY data/benchmarks/v211_check.py api || echo "V211 CHECK FAILED"
  fi
  if [ "$MODE" = api ]; then $PY -P tests/daemon_fallback_check.py ilogs-gpu-v21.1 || echo "DAEMON FALLBACK FAILED"; fi
  echo "end $(TZ=America/New_York date)"; exit 0
fi
export GB_FMT0=1 GB_SEGMENT=$SEG
B=data/benchmarks/gb_archive_bench.py
run() { GB_VERSION=$1 $PY $B $2 64 48/128/mk --no-base 2>&1 | grep -E '^\{|Error|error' | cut -c1-400; }
C=ilogs-gpu-v21; N=ilogs-gpu-v21.1
for v in $C $N; do
  out=$(run $v t1_pairlogs; run $v t1_pairlogs); echo "$out"
  echo "$out" | $PY -c "import re,sys; L=[l for l in sys.stdin if l.startswith('{')]; s=[re.search(r'\"sha\": \"(\w+)\"',l)[1] for l in L]; print('SMOKE', '$v', 'OK' if len(L)==2 and all('\"roundtrip\": true' in l for l in L) and s[0]==s[1] else 'FAIL', s)"
done
for s in t1_enwik8 t1_pairlogs rate_pairlogs rate_enwik8; do run $C $s; run $N $s; done
for s in rate_pairlogs rate_enwik8; do run $N $s; run $C $s; done
[ -z "${NOLOGHUB:-}" ] && for s in t1_loghub rate_loghub; do run $C $s; run $N $s; done  # NOLOGHUB=1: skip (round 2)
if [ "$SEG" = 4096 ]; then
  for v in $C $N $N $C; do (export GB_VERSION=$v GB_TAG=t128-${v#ilogs-gpu-}; $PY $B rate_pairlogs 128 48/128/mk --no-base 2>&1 | grep -E '^\{|Error' | cut -c1-400); done
fi
echo "end $(TZ=America/New_York date)"
