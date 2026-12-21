#!/bin/bash
# ngram-mix per-GB bench (report 01b), one H100: ilogs-gpu-v19.10 vs ilogs-gpu-v20.0-cand (= v19.10 + nmix table 1) at segment
# $SEG on Table 1's t1_enwik8 / t1_pairlogs and the 64 MB rate sets (data/benchmarks/gb_archive_bench.py, GB_FMT0=1,
# 64 48/128/mk --no-base); the rate sets twice in alternating order (time noise). Rows land in data/benchmarks/results/v15_gb/bench.jsonl.
# sbatch -J il01b-nmixgb -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=240G --time=1:30:00 --exclude=.. \
#   -o slurm_scripts/slurm_logs/%x_%j.out --export=ALL,SEG=4096 slurm_scripts/il01b_nmix_gb.sh
set -u
cd /data/chandan.singh/misc/ilogs/research/compress
export PYTHONPATH=$PWD HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
       TRITON_CACHE_DIR=${TRITON_DIR:-/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID} TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID \
       GB_FMT0=1 GB_SEGMENT=$SEG
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python; B=data/benchmarks/gb_archive_bench.py
run() { GB_VERSION=$1 $PY $B $2 64 48/128/mk --no-base 2>&1 | grep -E '^\{' | cut -c1-400; }
echo "start $(TZ=America/New_York date) on $(hostname) SEG=$SEG"
# round 2 (ROUND=2): a warm-up of both versions on t1_pairlogs first (kernels compiled into TRITON_DIR, rows tagged by GB_TAG),
# then the arms in alternating order, rate sets three times
if [ "${ROUND:-1}" = 2 ]; then
  GB_TAG=warm run ilogs-gpu-v19.10 t1_pairlogs; GB_TAG=warm run ilogs-gpu-v20.0-cand t1_pairlogs
  for s in t1_enwik8 t1_pairlogs; do run ilogs-gpu-v20.0-cand $s; run ilogs-gpu-v19.10 $s; done
  for s in rate_pairlogs rate_enwik8; do run ilogs-gpu-v19.10 $s; run ilogs-gpu-v20.0-cand $s; run ilogs-gpu-v20.0-cand $s; run ilogs-gpu-v19.10 $s; run ilogs-gpu-v19.10 $s; run ilogs-gpu-v20.0-cand $s; done
else
  for s in t1_enwik8 t1_pairlogs rate_pairlogs rate_enwik8; do run ilogs-gpu-v19.10 $s; run ilogs-gpu-v20.0-cand $s; done
  for s in rate_pairlogs rate_enwik8; do run ilogs-gpu-v20.0-cand $s; run ilogs-gpu-v19.10 $s; done
fi
echo "end $(TZ=America/New_York date)"
