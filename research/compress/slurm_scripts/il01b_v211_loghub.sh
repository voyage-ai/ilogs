#!/bin/bash
# Loghub per-GB inputs for ilogs-gpu-v21.1, round 2 (the committed code: git HEAD's ilogs/, as il01b_real_gb.sh), one H100:
# t1_loghub + rate_loghub at each segment in SEGS, exactly as il01b_v211_gb.sh MODE=bench ran them in round 1 (GB_FMT0=1,
# 48/128/mk, --no-base). No v21 control (its Loghub archives are the round-1 rows: rate_loghub shas 2ee16c / 388ebc / efad67 /
# f47288 at 2K-16K). Table: prn_gb_table.py --v211 <round-2 jobs> <this job> (the `loghub` key of prn_gb_table_v21_1.json).
# sbatch -J il01b-v211-loghub -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=240G --time=1:00:00 \
#   --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41 \
#   -o slurm_scripts/slurm_logs/%x_%j.out slurm_scripts/il01b_v211_loghub.sh
set -eu
cd /data/chandan.singh/misc/ilogs/research/compress
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
SNAP=$($PY -c "import sys;sys.path.insert(0,'data/benchmarks');import ab;print(ab.snapshot('v211lh_'+__import__('os').environ.get('SLURM_JOB_ID','x')))" | tail -1)
[ -d "$SNAP" ] || exit 1
R=/data/chandan.singh/misc/ilogs; rm -rf $SNAP/ilogs $SNAP/ilogs_research; git -C $R archive HEAD ilogs | tar -x -C $SNAP; git -C $R archive HEAD:research/compress ilogs_research | tar -x -C $SNAP
for f in ilogs/*.so ilogs/cpu/invariant/*.so; do cp -p /data/chandan.singh/misc/ilogs/$f $SNAP/$f 2>/dev/null || true; done
cd $SNAP
rm -f setup.py pyproject.toml; cp /data/chandan.singh/misc/ilogs/setup.py /data/chandan.singh/misc/ilogs/pyproject.toml . ; $PY setup.py build_ext --inplace > build_ext.log 2>&1 || (tail build_ext.log; exit 1)
head -1 SNAPSHOT
export PYTHONPATH=$PWD HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
       TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID \
       GB_FMT0=1 GB_VERSION=ilogs-gpu-v21.1
echo "start $(TZ=America/New_York date) on $(hostname)"
for S in ${SEGS:-2048 4096 8192 16384}; do for s in t1_loghub rate_loghub; do
  GB_SEGMENT=$S $PY data/benchmarks/gb_archive_bench.py $s 64 48/128/mk --no-base 2>&1 | grep -E '^\{|Error|error' | cut -c1-400
done; done
echo "end $(TZ=America/New_York date)"
