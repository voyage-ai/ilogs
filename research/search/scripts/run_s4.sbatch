#!/usr/bin/env bash
# Agent logs: the small index built from scratch (fit time measured end to end), as six segments and as one index: BWT as runs (2,048 rows per
# block), 24-byte table with sorted entries and the second-block filter, tree of strings with >= 1,024 and table of short strings with >= 4,096
# occurrences, coded text with pointers, samples every 128 bytes, zstd metadata. queries_tune.json, then queries_report.json once each. CPU only.
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 3:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python
D=$ROOT/data/alog; W=/scratch/$USER/fast-search/runs4; R=$FS/results/agent; B=build_s4; X=$FS/fsx/$B
export OMP_WAIT_POLICY=active FSX_SNIP_SCAN=4096 FSX_BUILD=$B
mkdir -p "$W" "$R/tune"; trap 'rm -rf "$W"' EXIT
sec() { date +%s.%N; }
b() { local i=$1 q=$2 out=$3 m=$4; shift 4; echo "== $out $* $(TZ=America/New_York date +%T)"; env "$@" numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_agent.py" --engine fsx \
    --index "$i" --queries "$D/$q.json" --mode $m --out "$R/$out.json" $([ $m = cold ] && echo --per 50); }
tables() { local I=$1 N=$2 n=$((128 / $2)) P=() s; local L; [ $N = 1 ] && L=("$I") || L=("$I"/shard_*)
    for s in "${L[@]}"; do ( set -e; export OMP_WAIT_POLICY=passive; FSX_Q8_T=4096 "$X/fsx_qtab" "$s" $n; "$X/fsx_kgram" "$s" $n 24; "$X/fsx_heavy" "$s" $n 1024 4096 write | tail -n 1
        "$X/fsx_tdict" "$s" $n 40 512 1 1 2>/dev/null; "$X/fsx_compact" "$s" $n 128; "$X/fsx_ztext" "$s" 9 4096 0 $n meta ) > "$W/t.$(basename $s).log" & P+=($!); done
    for s in "${P[@]}"; do wait $s; done; cat "$W"/t.*.log; rm "$W"/t.*.log; }
cp -r "$D/chunks" "$W/chunks"; echo "copied $(hostname -s) $(TZ=America/New_York date)"
for C in 6:8.6e9 1:6e10; do
    N=${C%:*}; T=s4_$N; rm -rf "$W/fsx"; t0=$(sec)
    FSX_RL_ROWS=2048 $PY "$FS/scripts/fsx_build.py" --set alog --data_dir "$W/chunks" --work "$W/fsx" --builder v2 --backend cpu --threads 128 --concurrent $N \
        --chunk_bytes 2.5e8 --shard_bytes ${C#*:} --textref --mode 1 --sample 32 --arity 1 --tag _$T --fsx_build_dir $B > "$R/${T}_build.log"
    I=$W/fsx/index_$T; t1=$(sec); tables "$I" $N > "$R/${T}_tables.jsonl"; t2=$(sec)
    echo "{\"index_s\": $(echo "$t1-$t0"|bc), \"tables_s\": $(echo "$t2-$t1"|bc), \"segments\": $N}" | tee "$R/${T}_fit.json"
    rm -f "$FS/results/build/fsx_${T}_alog.json"
    find "$I" -type f | xargs ls -l | awk '{n=split($9,a,"/"); s[a[n]]+=$5} END{for(k in s) print k,s[k]}' | sort > "$R/${T}_files.txt"
    E="FSX_SEG_THREADS=$N"
    TEST_MMAP_ONLY=1 env $E $PY "$FS/tests/test_fsx.py" "$I" 200 | tail -n 1
    b "$I" queries_tune tune/$T ram $E; b "$I" queries_tune tune/${T}_nofilter ram $E FSX_KG_FILTER=0; b "$I" queries_tune tune/${T}_raw ram $E FSX_RAW_TEXT=1; b "$I" queries_tune tune/${T}_again ram $E
    b "$I" queries_report report_$T ram $E; b "$I" queries_report report_${T}_cold cold $E FSX_HT=2 FSX_WILLNEED=1
    $PY - "$R" $T <<'PYEOF'
import json, sys
a, b = (json.load(open(f"{sys.argv[1]}/{e}.json"))["rows"] for e in ("report_ht", "report_" + sys.argv[2]))
print("COUNTS compared", len(a), "differ", sum(x["count"] != y["count"] for x, y in zip(a, b)))
PYEOF
done
echo "--- throughput"; mkdir -p "$W/sync"; numactl --interleave=all $PY "$FS/scripts/bench_qps.py" "$I" "$D/queries_qps.json" "$R/s4_qps.json" 1 64 128
K2=$ROOT/index/fsx_alog_s4; mkdir -p "$K2"; cp -r "$W/fsx/prep" "$I" "$K2/"; find "$K2" -name parts.txt -exec sed -i "s#$W/fsx/prep#$K2/prep#g" {} +; touch "$K2/.done"
echo "all done $(TZ=America/New_York date)"
