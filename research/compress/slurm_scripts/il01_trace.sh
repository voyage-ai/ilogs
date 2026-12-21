#!/bin/bash
# TRACE (arXiv 2203.16114) baseline, official code on one H100 (data/benchmarks/trace_bench.py). SET=enwik8|pairlogs|loghub; ARGS: extra flags.
# sbatch -J il01-trace -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c8 --mem=64G --time=.. --exclude=.. \
#   -o slurm_scripts/slurm_logs/%x_%j.out --export=ALL,SET=enwik8,ARGS= slurm_scripts/il01_trace.sh
set -eu
cd /data/chandan.singh/misc/ilogs/research/compress
echo "start $(TZ=America/New_York date) on $(hostname) SET=$SET ARGS=${ARGS:-}"
nvidia-smi --query-gpu=name,memory.free --format=csv,noheader
/data20/chandan.singh/tools/trace/venv/bin/python data/benchmarks/trace_bench.py --set $SET ${ARGS:-} 2>&1 | grep -E "^[0-9]{2}:[0-9]{2}:[0-9]{2} |^wrote|Error|Traceback|error|File \""
echo "end $(TZ=America/New_York date)"
