#!/bin/bash
# Engine tuning of ilogs-gpu-v20-p13-cand (report 01b, 2026-12-12), one H100, segment $SEG: speed-only knobs on the 64 MB rate
# sets (gb_archive_bench.py, GB_FMT0=1, 64 48/128/mk --no-base), each arm a fresh process tagged "[tune-<arm>]" (kept out of
# Fig. 2a). Arms: slots (GB_KVGB), zip rows (ILOGS_ZIP_ROWS), gate budget (ILOGS_GATE_K), draft depth (GB_SPEC). A warm-up run
# first (cold JIT), base twice (noise). Bytes must equal base (sha); table: data/benchmarks/prn_tune_table.py.
# MODE=r128: rate_pairlogs at 128 MB (more slots leave no steady phase at 64 MB / 4K) for v19.10, P13, P12 and P13 with more slots,
# tagged "[t128-<arm>]", GB_VERSION per arm.
# sbatch -J il01b-prntune-sSEG -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=240G --time=.. --exclude=.. \
#   -o slurm_scripts/slurm_logs/%x_%j.out --export=ALL,SEG=4096 slurm_scripts/il01b_prn_tune.sh
set -eu
cd /data/chandan.singh/misc/ilogs/research/compress
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
SNAP=$($PY -c "import sys;sys.path.insert(0,'data/benchmarks');import ab;print(ab.snapshot('prnt_'+__import__('os').environ.get('SLURM_JOB_ID','x')))" | tail -1)
[ -d "$SNAP" ] || exit 1
R=/data/chandan.singh/misc/ilogs; rm -rf $SNAP/ilogs $SNAP/ilogs_research; git -C $R archive HEAD ilogs | tar -x -C $SNAP; git -C $R archive HEAD:research/compress ilogs_research | tar -x -C $SNAP
for f in ilogs/*.so ilogs/cpu/invariant/*.so; do cp -p /data/chandan.singh/misc/ilogs/$f $SNAP/$f 2>/dev/null || true; done
cd $SNAP
rm -f setup.py pyproject.toml; cp /data/chandan.singh/misc/ilogs/setup.py /data/chandan.singh/misc/ilogs/pyproject.toml . ; $PY setup.py build_ext --inplace > build_ext.log 2>&1 || (tail build_ext.log; exit 1)
git -C /data/chandan.singh/misc/ilogs rev-parse HEAD
export PYTHONPATH=$PWD HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
       TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID \
       GB_FMT0=1 GB_SEGMENT=$SEG GB_VERSION=ilogs-gpu-v20-p13-cand
B=data/benchmarks/gb_archive_bench.py
run() { (export GB_TAG=tune-$1; [ -n "$2" ] && export $2; $PY $B $3 64 48/128/mk --no-base 2>&1 | grep -E '^\{|Error' | cut -c1-200); }
echo "start $(TZ=America/New_York date) on $(hostname) SEG=$SEG"
if [ "${MODE:-}" = r128 ]; then
  r() { (export GB_TAG=t128-$1 GB_VERSION=$2; [ -n "$3" ] && export $3; $PY $B rate_pairlogs 128 48/128/mk --no-base 2>&1 | grep -E '^\{|Error' | cut -c1-200); }
  P13=ilogs-gpu-v20-p13-cand
  r warm $P13 ""; r c ilogs-gpu-v19.10 ""; r p13 $P13 ""; r p12 ilogs-gpu-v20-p12-cand ""; r p13kv42 $P13 GB_KVGB=42; r p13kv50 $P13 GB_KVGB=50
  r p13b $P13 ""; r cb ilogs-gpu-v19.10 ""
  echo "end $(TZ=America/New_York date)"; exit 0
fi
run warm "" rate_pairlogs
ARMS="base: kv42:GB_KVGB=42 kv50:GB_KVGB=50 kv58:GB_KVGB=58 zr8k:ILOGS_ZIP_ROWS=8192 zr24k:ILOGS_ZIP_ROWS=24576 gk15:ILOGS_GATE_K=0.15 gk35:ILOGS_GATE_K=0.35 sp5:GB_SPEC=5 sp9:GB_SPEC=9 base2:"
for s in rate_pairlogs rate_enwik8; do for a in $ARMS; do run ${a%%:*} "${a#*:}" $s; done; done
echo "end $(TZ=America/New_York date)"
