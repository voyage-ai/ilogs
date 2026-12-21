#!/bin/bash
# NNCP LSTM profiles on the CPU (100 KB enwik8 slice, zip only, -T 1/4/8): is the CPU path a faster way to run the small LSTM? CPU-only job.
# sbatch -J il01-nncp-cpu -p P4 --qos=p4_qos -c8 --mem=32G --time=1:00:00 -o slurm_scripts/slurm_logs/%x_%j.out slurm_scripts/il01_nncp_cpu_probe.sh <enwik8 1 MB file>
N=/data20/chandan.singh/tools/nncp/dl/nncp-2024-06-05/nncp; IN=$1; W=$(mktemp -d /scratch/$USER/nncpcpu.XXXX 2>/dev/null || mktemp -d)
head -c 100000 $IN > $W/in
echo "start $(TZ=America/New_York date) $(hostname) $(nproc) cores; input 100,000 bytes of $IN"
for T in 1 4 8; do t0=$(date +%s.%N); timeout 900 $N -q -T $T --profile lstm c $W/in $W/o$T.bin; t1=$(date +%s.%N); echo "cpu lstm -T $T size=$(stat -c %s $W/o$T.bin) zip_s=$(echo "$t1-$t0"|bc)"; done
for prof in lstm_fast; do t0=$(date +%s.%N); timeout 900 $N -q -T 8 --profile $prof c $W/in $W/f.bin; t1=$(date +%s.%N); echo "cpu $prof -T 8 size=$(stat -c %s $W/f.bin) zip_s=$(echo "$t1-$t0"|bc)"; done
rm -rf $W; echo end
