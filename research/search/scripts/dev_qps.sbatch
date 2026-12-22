#!/usr/bin/env bash
# Agent logs: counts per second timed inside the engine (no Python conversions): one process over both sockets, one process on one
# socket, and two processes with a copy of the index each, one per socket, measured at the same time. CPU only.
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 1:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python
D=$ROOT/data/alog; K=$ROOT/index/fsx_alog; W=/scratch/$USER/fast-search/devqps; R=$FS/results/agent
export FSX_BUILD=build_bat2 OMP_WAIT_POLICY=active
mkdir -p "$W/sync"; trap 'rm -rf "$W"' EXIT
cp -r "$K/prep" "$K/index_alog" "$W/"; I=$W/index_alog; find "$I" -name parts.txt -exec sed -i "s#$K/prep#$W/prep#g" {} +
echo "copied $(hostname -s) $(TZ=America/New_York date)"; numactl -H | grep cpus | cut -c1-60; echo "allowed cpus per node: $(numactl --cpunodebind=0 nproc) $(numactl --cpunodebind=1 nproc)"
q() { $PY "$FS/scripts/bench_qps.py" "$I" "$D/queries_qps.json" "$@"; }
echo "--- both sockets, memory interleaved"; numactl --interleave=all "$PY" "$FS/scripts/bench_qps.py" "$I" "$D/queries_qps.json" "$R/qps_interleave.json" 1 16 32 64 128
echo "--- socket 0"; numactl --cpunodebind=0 --membind=0 "$PY" "$FS/scripts/bench_qps.py" "$I" "$D/queries_qps.json" "$R/qps_socket0.json" 16 32 64
echo "--- one copy per socket, at the same time"
export BENCH_SYNC=$W/sync BENCH_N=2
numactl --cpunodebind=0 --membind=0 "$PY" "$FS/scripts/bench_qps.py" "$I" "$D/queries_qps.json" "$R/qps_pair0.json" 32 64 & A=$!
numactl --cpunodebind=1 --membind=1 "$PY" "$FS/scripts/bench_qps.py" "$I" "$D/queries_qps.json" "$R/qps_pair1.json" 32 64 & B=$!
wait $A; wait $B
echo "all done $(TZ=America/New_York date)"
