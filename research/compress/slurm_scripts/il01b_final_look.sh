#!/bin/bash
# FINAL v1 look (data/benchmarks/final_ledger.md): data/benchmarks/type_panel/final_look.py on one H100, code = git HEAD's ilogs/.
#   A: ARMS="ilogs-gpu-v21-cand-w53b-v203 ilogs-gpu-v20.3 ilogs-gpu-v20.2" ZIP_ONLY=ilogs-gpu-v20.2 SKIP=ilogs-gpu-v20.2:gb_agent LABEL=A
#   B: ARMS="ilogs-gpu-v20.3 ilogs-gpu-v21-cand-w53b-v203" LABEL=B
# sbatch -J il01b-final-v1-A -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=200G --time=01:15:00 \
#   --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41 \
#   -o slurm_scripts/slurm_logs/%x_%j.out --export=ALL,LABEL=A,ARMS="...",ZIP_ONLY=... slurm_scripts/il01b_final_look.sh
set -eu
cd /data/chandan.singh/misc/ilogs/research/compress
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
SNAP=$($PY -c "import sys;sys.path.insert(0,'data/benchmarks');import ab;print(ab.snapshot('final_'+__import__('os').environ.get('SLURM_JOB_ID','x')))" | tail -1)
[ -d "$SNAP" ] || exit 1
R=/data/chandan.singh/misc/ilogs; rm -rf $SNAP/ilogs $SNAP/ilogs_research; git -C $R archive HEAD ilogs | tar -x -C $SNAP; git -C $R archive HEAD:research/compress ilogs_research | tar -x -C $SNAP
for f in ilogs/*.so ilogs/cpu/invariant/*.so; do cp -p /data/chandan.singh/misc/ilogs/$f $SNAP/$f 2>/dev/null || true; done
cd $SNAP
rm -f setup.py pyproject.toml; cp /data/chandan.singh/misc/ilogs/setup.py /data/chandan.singh/misc/ilogs/pyproject.toml . ; $PY setup.py build_ext --inplace > build_ext.log 2>&1 || (tail build_ext.log; exit 1)
cat SNAPSHOT
export PYTHONPATH=$PWD HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
       TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID \
       ILOGS_HOME=/data20/chandan.singh/cache/ilogs_final_$SLURM_JOB_ID TP_SCRATCH=/scratch/$USER/final_$SLURM_JOB_ID
echo "start $(TZ=America/New_York date) on $(hostname) LABEL=$LABEL ARMS=$ARMS ZIP_ONLY=${ZIP_ONLY:-} SKIP=${SKIP:-}"
$PY data/benchmarks/type_panel/final_look.py run $LABEL
rm -rf /data20/chandan.singh/cache/ilogs_final_$SLURM_JOB_ID
echo "end $(TZ=America/New_York date)"
