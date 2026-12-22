#!/usr/bin/env bash
# Agent logs: counts per second with one query at a time per thread (count_many) and with G in flight (count_batch), on the kept
# one-segment index and on six segments built here; 460,000 distinct queries; every setting's counts are compared. CPU only.
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 1:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python
D=$ROOT/data/alog; K=$ROOT/index/fsx_alog; W=/scratch/$USER/fast-search/devbat; R=$FS/results/agent; X=$FS/fsx/build_seg
export FSX_BUILD=build_bat
mkdir -p "$W"; trap 'rm -rf "$W"' EXIT
cp -r "$K/prep" "$K/index_alog" "$W/"; I1=$W/index_alog; find "$I1" -name parts.txt -exec sed -i "s#$K/prep#$W/prep#g" {} +
echo "copied $(hostname -s) $(TZ=America/New_York date)"
OMP_WAIT_POLICY=active numactl --interleave=all $PY "$FS/scripts/bench_qps.py" "$I1" "$D/queries_qps.json" "$R/one_batch.json" 1 16 64 128
echo "--- one socket"; OMP_WAIT_POLICY=active numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_qps.py" "$I1" "$D/queries_qps.json" "$R/one_batch_bound.json" 64
rm -rf "$I1"; mkdir "$W/fsx"; mv "$W/prep" "$W/fsx/prep"
$PY "$FS/scripts/fsx_build.py" --set alog --data_dir "$D/chunks" --work "$W/fsx" --builder v2 --backend cpu --threads 128 --concurrent 6 \
    --chunk_bytes 2.5e8 --shard_bytes 8.6e9 --textref --mode 1 --sample 32 --arity 16 --tag _bseg --fsx_build_dir build_seg > "$W/b.log"
rm -f "$FS/results/build/fsx_bseg_alog.json"; I=$W/fsx/index_bseg; P=()
for s in "$I"/shard_*; do ( set -e; FSX_Q8_T=256 "$X/fsx_qtab" "$s" 21; "$X/fsx_kgram" "$s" 21 24; "$X/fsx_heavy" "$s" 21 256 4096 write ) > /dev/null & P+=($!); done
for p in "${P[@]}"; do wait $p; done
echo "--- six segments $(TZ=America/New_York date)"
OMP_WAIT_POLICY=active numactl --interleave=all $PY "$FS/scripts/bench_qps.py" "$I" "$D/queries_qps.json" "$R/seg_batch.json" 1 64 128
echo "all done $(TZ=America/New_York date)"
