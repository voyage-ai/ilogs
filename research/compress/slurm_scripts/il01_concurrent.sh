#!/bin/bash
# Audit tweak "procs N" (data/benchmarks/results/baseline_audit.md): N processes of one baseline at once on one GPU, each on its
# own inputs (--shard k/N), then data/benchmarks/concurrent_merge.py. CMD: the bench command without --shard/--tag;
# RESDIR: its results dir; PART; TAG; N; TWEAK; NOTE.
#   sbatch -J il01-conc-nacrith -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c48 --mem=128G --time=.. --exclude=.. \
#     -o slurm_scripts/slurm_logs/%x_%j.out --export=ALL,CMD="...",RESDIR=..,PART=enwik8,TAG=procs4,N=4 slurm_scripts/il01_concurrent.sh
set -u
cd /data/chandan.singh/misc/ilogs/research/compress
echo "start $(TZ=America/New_York date) on $(hostname) N=$N PART=$PART TAG=$TAG CMD=$CMD"
nvidia-smi --query-gpu=name,memory.free --format=csv,noheader
PIDS=()
for k in $(seq 0 $((N-1))); do
  $CMD --shard $k/$N --tag ${TAG}_s${k}of${N} > slurm_scripts/slurm_logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}_s$k.log 2>&1 &
  PIDS+=($!)
done
( while sleep 120; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; done ) &
MON=$!
wait "${PIDS[@]}"; kill $MON 2>/dev/null
for k in $(seq 0 $((N-1))); do tail -3 slurm_scripts/slurm_logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}_s$k.log; done
/data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/concurrent_merge.py $RESDIR $PART $TAG $N --tweak "${TWEAK:-procs$N}" --note "${NOTE:-}"
echo "end $(TZ=America/New_York date)"
