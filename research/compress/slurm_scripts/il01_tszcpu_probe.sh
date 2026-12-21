#!/bin/bash
# ts_zip CPU layout probe (64-core CPU-only job): aggregate throughput of P processes x T threads (P x T = 64) on one
# 50 KB enwik8 slice each, plus -v to show the context length and batch size ts_zip picks for 50 KB / 100 KB / 400 KB inputs.
# sbatch -J il01-tszcpu-probe -p P4 --qos=p4_qos -c64 --mem=128G --time=1:00:00 --exclude=.. \
#   -o slurm_scripts/slurm_logs/%x_%j.out slurm_scripts/il01_tszcpu_probe.sh <enwik8 1 MB file>
set -u
TSZ=/data20/chandan.singh/tools/ts_zip/dl/ts_zip-2024-03-02/ts_zip
SRC=$1
W=$(mktemp -d /scratch/$USER/tszcpu.XXXX 2>/dev/null || mktemp -d)
echo "start $(TZ=America/New_York date) on $(hostname), $(nproc) cores"
for n in 50000 100000 400000; do head -c $n $SRC > $W/in$n; done
for n in 50000 100000 400000; do echo "== -v on $n bytes (-T 64, first block line only; killed after 20 s)"; timeout 20 $TSZ -v -T 64 c $W/in$n $W/v.bin 2>&1 | head -5; done
for PT in "4 16" "8 8" "16 4" "32 2" "64 1"; do
  set -- $PT; P=$1; T=$2
  t0=$(date +%s.%N)
  for i in $(seq $P); do $TSZ -q -T $T c $W/in50000 $W/o$i.bin & done; wait
  t1=$(date +%s.%N)
  for i in $(seq $P); do $TSZ -q -T $T d $W/o$i.bin $W/b$i & done; wait
  t2=$(date +%s.%N)
  ok=1; for i in $(seq $P); do cmp -s $W/b$i $W/in50000 || ok=0; done
  echo "P=$P T=$T zip_wall=$(echo "$t1-$t0"|bc) unzip_wall=$(echo "$t2-$t1"|bc) agg_zip_KBps=$(echo "scale=2; $P*50/($t1-$t0)"|bc) agg_unzip_KBps=$(echo "scale=2; $P*50/($t2-$t1)"|bc) size=$(stat -c %s $W/o1.bin) roundtrip=$ok"
done
rm -rf $W
echo "end $(TZ=America/New_York date)"
