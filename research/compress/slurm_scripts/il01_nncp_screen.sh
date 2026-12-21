#!/bin/bash
# NNCP setting screen on one input (zip only, one H100): archive size and zip wall time per NNCP option set.
# Used to pick a small-input setting before full runs with data/benchmarks/bellard_bench.py (results/nncp/README.md).
# sbatch -J il01-nncp-screen -p P4 --qos=p4_qos --gres=gpu:1 -c16 --mem=64G --time=1:30:00 --exclude=.. \
#   -o slurm_scripts/slurm_logs/%x_%j.out slurm_scripts/il01_nncp_screen.sh <input> "<opts 1>" "<opts 2>" ...
set -u
NNCP=/data20/chandan.singh/tools/nncp/dl/nncp-2024-06-05/nncp
IN=$1; shift
W=$(mktemp -d /scratch/$USER/nncpscr.XXXX 2>/dev/null || mktemp -d)
echo "start $(TZ=America/New_York date) on $(hostname) input $IN ($(stat -c %s $IN) bytes)"; nvidia-smi --query-gpu=name --format=csv,noheader
for opts in "$@"; do
  t0=$(date +%s.%N)
  timeout 1500 $NNCP -q --cuda $opts c $IN $W/o.bin > $W/log 2>&1; rc=$?
  t1=$(date +%s.%N)
  sz=$(stat -c %s $W/o.bin 2>/dev/null || echo 0)
  echo "opts=[$opts] rc=$rc size=$sz ratio=$(echo "scale=3; $(stat -c %s $IN)/($sz+0.0001)"|bc) zip_s=$(echo "$t1-$t0"|bc) $(tail -c 300 $W/log | tr '\n' ' ')"
  rm -f $W/o.bin
done
rm -rf $W
echo "end $(TZ=America/New_York date)"
