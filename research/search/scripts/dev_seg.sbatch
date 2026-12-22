#!/usr/bin/env bash
# Agent logs: six 9 GB segments built at once (each with its own FM-index and tables) against the one-segment index: fit time, size,
# latency with the segments searched in turn or on parallel threads; and counts per second of both on 480,000 queries. CPU only.
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 2:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python
D=$ROOT/data/alog; K=$ROOT/index/fsx_alog; W=/scratch/$USER/fast-search/devseg; R=$FS/results/agent; B=build_seg; X=$FS/fsx/$B
export OMP_WAIT_POLICY=active FSX_SNIP_SCAN=4096 FSX_BUILD=$B
mkdir -p "$W" "$R/tune"; trap 'rm -rf "$W"' EXIT
cp -r "$D/chunks" "$W/chunks"
[ -f "$D/queries_qps.json" ] || $PY "$FS/scripts/agent_queries.py" --chunks "$W/chunks" --out "$D/queries_qps.json" --n 40000 --seed 3
echo "copied $(hostname -s) $(TZ=America/New_York date)"
t0=$(date +%s.%N)
$PY "$FS/scripts/fsx_build.py" --set alog --data_dir "$W/chunks" --work "$W/fsx" --builder v2 --backend cpu --threads 128 --concurrent 6 \
    --chunk_bytes 2.5e8 --shard_bytes 8.6e9 --textref --mode 1 --sample 32 --arity 16 --tag _seg --fsx_build_dir $B > "$R/seg_build.log"
I6=$W/fsx/index_seg; t1=$(date +%s.%N)
FSX_Q8_T=256 "$X/fsx_qtab" "$I6" 128 > "$R/seg_qtab.jsonl"; "$X/fsx_kgram" "$I6" 128 24 > "$R/seg_kgram.jsonl"
for s in "$I6"/shard_*; do "$X/fsx_heavy" "$s" 128 256 4096 write | tail -n 1; done > "$R/seg_htree.jsonl"
t2=$(date +%s.%N); echo "{\"index_s\": $(echo "$t1-$t0"|bc), \"tables_s\": $(echo "$t2-$t1"|bc), \"segments\": $(ls -d "$I6"/shard_* | wc -l)}" | tee "$R/seg_fit.json"
mv "$FS/results/build/fsx_seg_alog.json" "$R/seg_build.json"
b() { local i=$1 q=$2 out=$3 m=$4; shift 4; echo "== $out $* $(TZ=America/New_York date +%T)"; env "$@" numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_agent.py" --engine fsx \
    --index "$i" --queries "$D/$q.json" --mode $m --out "$R/$out.json" $([ $m = cold ] && echo --per 50); }
for T in 1 2 6; do b "$I6" queries_tune tune/seg_t$T ram FSX_SEG_THREADS=$T; done
numactl --interleave=all $PY "$FS/scripts/bench_qps.py" "$I6" "$D/queries_qps.json" "$R/seg_qps.json" 1 64 128
cp -r "$K/prep" "$K/index_alog" "$W/"; I1=$W/index_alog; find "$I1" -name parts.txt -exec sed -i "s#$K/prep#$W/prep#g" {} +
b "$I1" queries_tune tune/one ram X=1
numactl --interleave=all $PY "$FS/scripts/bench_qps.py" "$I1" "$D/queries_qps.json" "$R/one_qps.json" 1 16 64 128
numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_qps.py" "$I1" "$D/queries_qps.json" "$R/one_qps_bound.json" 1 64
$PY - "$R/tune" <<'PYEOF'
import json, sys
a, b = (json.load(open(f"{sys.argv[1]}/{e}.json"))["rows"] for e in ("one", "seg_t1"))
print("COUNTS compared", len(a), "differ", sum(x["count"] != y["count"] for x, y in zip(a, b)))
PYEOF
echo "all done $(TZ=America/New_York date)"
