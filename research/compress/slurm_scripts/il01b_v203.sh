#!/bin/bash
# ilogs-gpu-v20.3 (type panel fixes) on one H100, from a snapshot of the WORKING TREE's ilogs/ (ab.snapshot; not git HEAD, so
# the candidate code runs before it is committed; the snapshot's SNAPSHOT file lists the dirty files).
#   MODE=smoke : data/benchmarks/type_panel/v203_smoke.py $FILES (self-test hashes, a few panel files, same sha twice)
#   MODE=panel : DEV type panel, v20.3 vs a same-job v20.2 control (bench.py, TYPES), v20.3 archives zipped twice
#   MODE=t1    : Table 1 sets t1_enwik8 / t1_pairlogs (gb_archive_bench.py, GB_FMT0=1, 64 MB, 48/128/mk) at segment $SEG,
#                v20.2 control then v20.3; v20.3 t1_pairlogs zipped twice first (SMOKE line: exact + same sha)
# sbatch -J il01b-v203-<mode> -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=200G --time=.. \
#   --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41 \
#   -o slurm_scripts/slurm_logs/%x_%j.out --export=ALL,MODE=panel,TYPES="code json" slurm_scripts/il01b_v203.sh
set -eu
cd /data/chandan.singh/misc/ilogs/research/compress
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
SNAP=$($PY -c "import sys;sys.path.insert(0,'data/benchmarks');import ab;print(ab.snapshot('v203_'+__import__('os').environ.get('SLURM_JOB_ID','x')))" | tail -1)
[ -d "$SNAP" ] || exit 1
cd $SNAP
rm -f setup.py pyproject.toml; cp /data/chandan.singh/misc/ilogs/setup.py /data/chandan.singh/misc/ilogs/pyproject.toml . ; $PY setup.py build_ext --inplace > build_ext.log 2>&1 || (tail build_ext.log; exit 1)
cat SNAPSHOT
export PYTHONPATH=$PWD HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
       TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID \
       ILOGS_HOME=/data20/chandan.singh/cache/ilogs_v203_$SLURM_JOB_ID TP_SCRATCH=/scratch/$USER/v203_$SLURM_JOB_ID
echo "start $(TZ=America/New_York date) on $(hostname) MODE=$MODE"
if [ "$MODE" = smoke ]; then
  $PY data/benchmarks/type_panel/v203_smoke.py $FILES
elif [ "$MODE" = panel ]; then
  ARMS="${ARMS:-ilogs-gpu-v20.3 ilogs-gpu-v20.2}" CLI_ARMS=0 TP_PREFIX=${TP_PREFIX:-v203_} TP_TWICE=${TP_TWICE:-ilogs-gpu-v20.3} TP_WARM3=1 $PY data/benchmarks/type_panel/bench.py $TYPES
elif [ "$MODE" = t1 ]; then
  export GB_FMT0=1 GB_SEGMENT=$SEG
  B=data/benchmarks/gb_archive_bench.py
  run() { GB_VERSION=$1 $PY $B $2 64 48/128/mk --no-base 2>&1 | grep -E '^\{|Error|error' | cut -c1-400; }
  out=$(run ilogs-gpu-v20.3 t1_pairlogs; run ilogs-gpu-v20.3 t1_pairlogs); echo "$out"
  echo "$out" | $PY -c "import re,sys; L=[l for l in sys.stdin if l.startswith('{')]; s=[re.search(r'\"sha\": \"(\w+)\"',l)[1] for l in L]; print('SMOKE v20.3', 'OK' if len(L)==2 and all('\"roundtrip\": true' in l for l in L) and s[0]==s[1] else 'FAIL', s)"
  for s in t1_enwik8 t1_pairlogs; do run ilogs-gpu-v20.2 $s; run ilogs-gpu-v20.3 $s; done
fi
rm -rf /data20/chandan.singh/cache/ilogs_v203_$SLURM_JOB_ID
echo "end $(TZ=America/New_York date)"
