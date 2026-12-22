#!/usr/bin/env bash
# Agent logs, smaller index. small1: the kept index with compact tables (6-byte k-gram entries, 75% full hash tables) and metadata in 4 KB zstd
# blocks. rl1 / rl6: also the BWT stored as runs (FSX_ARITY=1) and 4-byte samples, built from scratch as one index / six segments.
# queries_tune.json, then queries_report.json once per version; counts compared with report_ht.json. CPU only.
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 3:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python
D=$ROOT/data/alog; K=$ROOT/index/fsx_alog; W=/scratch/$USER/fast-search/runsm; R=$FS/results/agent; B=build_sm; X=$FS/fsx/$B
export OMP_WAIT_POLICY=active FSX_SNIP_SCAN=4096 FSX_BUILD=$B
mkdir -p "$W" "$R/tune"; trap 'rm -rf "$W"' EXIT
sec() { date +%s.%N; }
b() { local i=$1 q=$2 out=$3 m=$4; shift 4; echo "== $out $* $(TZ=America/New_York date +%T)"; env "$@" numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_agent.py" --engine fsx \
    --index "$i" --queries "$D/$q.json" --mode $m --out "$R/$out.json" $([ $m = cold ] && echo --per 50); }
tables() { # index dir, segments: tables of every segment side by side
    local I=$1 N=$2 n=$((128 / $2)) P=() s; local L; [ $N = 1 ] && L=("$I") || L=("$I"/shard_*)
    for s in "${L[@]}"; do ( set -e; export OMP_WAIT_POLICY=passive; FSX_Q8_T=256 "$X/fsx_qtab" "$s" $n; "$X/fsx_kgram" "$s" $n 24; "$X/fsx_heavy" "$s" $n 256 4096 write | tail -n 1; "$X/fsx_ztext" "$s" 9 4096 0 $n meta ) > "$W/t.$(basename $s).log" & P+=($!); done
    for s in "${P[@]}"; do wait $s; done; cat "$W"/t.*.log; rm "$W"/t.*.log; }
all() { # index, name, segments
    local E="FSX_SEG_THREADS=$3"
    TEST_MMAP_ONLY=1 env $E $PY "$FS/tests/test_fsx.py" "$1" 200 | tail -n 1
    b "$1" queries_tune tune/$2 ram $E; b "$1" queries_report report_$2 ram $E; b "$1" queries_report report_$2_cold cold $E FSX_HT=2 FSX_WILLNEED=1
    $PY - "$R" $2 <<'PYEOF'
import json, sys
a, b = (json.load(open(f"{sys.argv[1]}/{e}.json"))["rows"] for e in ("report_ht", "report_" + sys.argv[2]))
print("COUNTS compared", len(a), "differ", sum(x["count"] != y["count"] for x, y in zip(a, b)))
PYEOF
}
cp -r "$K/prep" "$K/index_alog" "$W/"; I=$W/index_alog; find "$I" -name parts.txt -exec sed -i "s#$K/prep#$W/prep#g" {} +
echo "copied $(hostname -s) $(TZ=America/New_York date)"
b "$I" queries_tune tune/sm_ref ram X=1
rm "$I/ht.bin" "$I/q8.bin" "$I/q3.bin" "$I/kg.bin"; tables "$I" 1 > "$R/small1_tables.jsonl"; all "$I" small1 1; ls -l "$I" | awk 'NR>1{print $9,$5}' > "$R/small1_files.txt"
rm -rf "$I" "$W/prep"; cp -r "$D/chunks" "$W/chunks"
for C in 6:8.6e9 1:6e10; do
    N=${C%:*}; rm -rf "$W/fsx"; t0=$(sec)
    $PY "$FS/scripts/fsx_build.py" --set alog --data_dir "$W/chunks" --work "$W/fsx" --builder v2 --backend cpu --threads 128 --concurrent $N \
        --chunk_bytes 2.5e8 --shard_bytes ${C#*:} --textref --mode 1 --sample 32 --arity 1 --tag _rl$N --fsx_build_dir $B > "$R/rl${N}_build.log"
    I=$W/fsx/index_rl$N; t1=$(sec); tables "$I" $N > "$R/rl${N}_tables.jsonl"; t2=$(sec)
    echo "{\"index_s\": $(echo "$t1-$t0"|bc), \"tables_s\": $(echo "$t2-$t1"|bc), \"segments\": $N}" | tee "$R/rl${N}_fit.json"
    mv "$FS/results/build/fsx_rl${N}_alog.json" "$R/rl${N}_build.json"
    find "$I" -type f | xargs ls -l | awk '{n=split($9,a,"/"); s[a[n]]+=$5} END{for(k in s) print k,s[k]}' | sort > "$R/rl${N}_files.txt"
    all "$I" rl$N $N
done
K2=$ROOT/index/fsx_alog_rl; mkdir -p "$K2"; cp -r "$W/fsx/prep" "$I" "$K2/"; find "$K2" -name parts.txt -exec sed -i "s#$W/fsx/prep#$K2/prep#g" {} +; touch "$K2/.done"
echo "all done $(TZ=America/New_York date)"
