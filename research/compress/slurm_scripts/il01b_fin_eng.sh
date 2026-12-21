#!/bin/bash
# Last-round lever arms on DEV type panel files (data/benchmarks/type_panel/fin_bench.py), one H100. Code: a snapshot of the
# working tree's ilogs/ (ab.snapshot; SNAPSHOT lists the uncommitted files).
# sbatch -J il01b-fin-<n> -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=200G --time=01:00:00 \
#   --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41 \
#   -o slurm_scripts/slurm_logs/%x_%j.out --export=ALL,FIN_ARMS="...",FIN_FILES="...",FIN_OUT=fin_x.json slurm_scripts/il01b_fin_eng.sh
# MODE=t1: --export=ALL,MODE=t1,SEG=16384,T1_ARMS="control arm" (Table 1 sets through gb_archive_bench.py; rows in its bench.jsonl)
set -eu
cd /data/chandan.singh/misc/ilogs/research/compress
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
SNAP=$($PY -c "import sys;sys.path.insert(0,'data/benchmarks');import ab;print(ab.snapshot('fin_'+__import__('os').environ.get('SLURM_JOB_ID','x')))" | tail -1)
[ -d "$SNAP" ] || exit 1
cd $SNAP
rm -f setup.py pyproject.toml; cp /data/chandan.singh/misc/ilogs/setup.py /data/chandan.singh/misc/ilogs/pyproject.toml . ; $PY setup.py build_ext --inplace > build_ext.log 2>&1 || (tail build_ext.log; exit 1)
cat SNAPSHOT
export PYTHONPATH=$PWD HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
       TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID \
       ILOGS_HOME=/data20/chandan.singh/cache/ilogs_fin_$SLURM_JOB_ID TP_SCRATCH=/scratch/$USER/fin_$SLURM_JOB_ID
if [ "${MODE:-panel}" = t1 ]; then  # Table 1 sets (gb_archive_bench.py, GB_FMT0=1, 64 MB, 48/128/mk) at segment $SEG, each arm of T1_ARMS
  export GB_FMT0=1 GB_SEGMENT=$SEG
  echo "start $(TZ=America/New_York date) on $(hostname) MODE=t1 SEG=$SEG T1_ARMS=$T1_ARMS"
  for s in t1_enwik8 t1_pairlogs; do for v in $T1_ARMS; do
    GB_VERSION=$v $PY data/benchmarks/gb_archive_bench.py $s 64 48/128/mk --no-base 2>&1 | grep -E '^\{|Error|error' | cut -c1-600
  done; done
else
echo "start $(TZ=America/New_York date) on $(hostname) FIN_ARMS=$FIN_ARMS FIN_FILES=$FIN_FILES FIN_OUT=$FIN_OUT"
$PY data/benchmarks/type_panel/fin_bench.py
fi
rm -rf /data20/chandan.singh/cache/ilogs_fin_$SLURM_JOB_ID
echo "end $(TZ=America/New_York date)"
