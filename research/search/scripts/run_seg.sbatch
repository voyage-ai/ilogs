#!/usr/bin/env bash
# Agent logs: segments with their tables also built side by side. 6 and 12 segments: fit time and latency on queries_tune.json; the
# 6-segment index (chosen before this run) then answers queries_report.json, RAM and cold. CPU only.
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 2:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python
D=$ROOT/data/alog; W=/scratch/$USER/fast-search/runseg; R=$FS/results/agent; B=build_seg; X=$FS/fsx/$B
export OMP_WAIT_POLICY=active FSX_SNIP_SCAN=4096 FSX_BUILD=$B
mkdir -p "$W" "$R/tune"; trap 'rm -rf "$W"' EXIT
cp -r "$D/chunks" "$W/chunks"; echo "copied $(hostname -s) $(TZ=America/New_York date)"
b() { local i=$1 q=$2 out=$3 m=$4; shift 4; echo "== $out $*"; env "$@" numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_agent.py" --engine fsx \
    --index "$i" --queries "$D/$q.json" --mode $m --out "$R/$out.json" $([ $m = cold ] && echo --per 50); }
for C in 12:4.3e9 6:8.6e9; do
    N=${C%:*}; rm -rf "$W/fsx"; t0=$(date +%s.%N)
    $PY "$FS/scripts/fsx_build.py" --set alog --data_dir "$W/chunks" --work "$W/fsx" --builder v2 --backend cpu --threads 128 --concurrent $N \
        --chunk_bytes 2.5e8 --shard_bytes ${C#*:} --textref --mode 1 --sample 32 --arity 16 --tag _pseg$N --fsx_build_dir $B > "$R/pseg${N}_build.log"
    I=$W/fsx/index_pseg$N; t1=$(date +%s.%N); P=()
    for s in "$I"/shard_*; do
        ( set -e; n=$((128 / N)); export OMP_WAIT_POLICY=passive
          FSX_Q8_T=256 "$X/fsx_qtab" "$s" $n; "$X/fsx_kgram" "$s" $n 24; "$X/fsx_heavy" "$s" $n 256 4096 write | tail -n 1 ) > "$s.tables.log" & P+=($!)
    done
    for p in "${P[@]}"; do wait $p; done
    t2=$(date +%s.%N); cat "$I"/*.tables.log > "$R/pseg${N}_tables.jsonl"; rm "$I"/*.tables.log
    echo "{\"index_s\": $(echo "$t1-$t0"|bc), \"tables_s\": $(echo "$t2-$t1"|bc), \"segments\": $(ls -d "$I"/shard_* | wc -l)}" | tee "$R/pseg${N}_fit.json"
    mv "$FS/results/build/fsx_pseg${N}_alog.json" "$R/pseg${N}_build.json"
    b "$I" queries_tune tune/pseg$N ram FSX_SEG_THREADS=$N
done
TEST_MMAP_ONLY=1 FSX_SEG_THREADS=6 $PY "$FS/tests/test_fsx.py" "$I" 200 | tail -n 1
b "$I" queries_report report_seg ram FSX_SEG_THREADS=6
b "$I" queries_report report_seg_cold cold FSX_SEG_THREADS=6 FSX_HT=2 FSX_WILLNEED=1
$PY - "$R" <<'PYEOF'
import json, sys
a, b = (json.load(open(f"{sys.argv[1]}/{e}.json"))["rows"] for e in ("report_ht", "report_seg"))
print("COUNTS compared", len(a), "differ", sum(x["count"] != y["count"] for x, y in zip(a, b)))
PYEOF
echo "all done $(TZ=America/New_York date)"
