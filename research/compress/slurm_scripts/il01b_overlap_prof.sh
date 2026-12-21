#!/bin/bash
# GPU idle map of ilogs-gpu-v20 zip and unzip (Fable overlap review, report 01b, 2026-12-13), one H100, from a snapshot of git
# HEAD's ilogs/ (C extensions built in the snapshot): data/benchmarks/overlap_prof.py on (1) gb_enwik9 256 MiB at 16K (a steady
# phase and a drain of the 1 GB shape), (2) rate_pairlogs (all, ~104 MB) at 16K with a plain run first (hook overhead), (3)
# rate_pairlogs at 4K (steady phase). Results: data/benchmarks/results/overlap_prof/, plan: results/fable_linux_overlap_plan.md.
# sbatch -J il01b-overlap-prof -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=240G --time=45:00 \
#   --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41 \
#   -o slurm_scripts/slurm_logs/%x_%j.out slurm_scripts/il01b_overlap_prof.sh
set -eu
cd /data/chandan.singh/misc/ilogs/research/compress
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
SNAP=$($PY -c "import sys;sys.path.insert(0,'data/benchmarks');import ab;print(ab.snapshot('ovprof_'+__import__('os').environ.get('SLURM_JOB_ID','x')))" | tail -1)
[ -d "$SNAP" ] || exit 1
R=/data/chandan.singh/misc/ilogs; rm -rf $SNAP/ilogs $SNAP/ilogs_research; git -C $R archive HEAD ilogs | tar -x -C $SNAP; git -C $R archive HEAD:research/compress ilogs_research | tar -x -C $SNAP
for f in ilogs/*.so ilogs/cpu/invariant/*.so; do cp -p /data/chandan.singh/misc/ilogs/$f $SNAP/$f 2>/dev/null || true; done
cd $SNAP
rm -f setup.py pyproject.toml; cp /data/chandan.singh/misc/ilogs/setup.py /data/chandan.singh/misc/ilogs/pyproject.toml . ; $PY setup.py build_ext --inplace > build_ext.log 2>&1 || (tail build_ext.log; exit 1)
git -C /data/chandan.singh/misc/ilogs rev-parse HEAD
export PYTHONPATH=$PWD HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
       TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID \
       GB_VERSION=ilogs-gpu-v20
P=data/benchmarks/overlap_prof.py
echo "start $(TZ=America/New_York date) on $(hostname)"; nvidia-smi --query-gpu=name --format=csv,noheader | head -1
$PY $P rate_pairlogs 128 --plain || echo "FAILED pairlogs 16K"
GB_SEGMENT=4096 $PY $P rate_pairlogs 128 || echo "FAILED pairlogs 4K"
$PY $P gb_enwik9 256 || echo "FAILED enwik9 256"
echo "end $(TZ=America/New_York date)"
