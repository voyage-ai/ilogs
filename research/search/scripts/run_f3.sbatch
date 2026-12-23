#!/usr/bin/env bash
# Agent logs: the index of run_f2.sbatch with samples every 16 bytes stored inside the blocks of the BWT and the newest document of every 64 rows, built from scratch as
# six segments and as one index. The document of every row is kept in memory from the suffix array to the tree (FSX_DA_DIR). Heavy-string tree from 256,
# marks, zstd metadata. queries_tune.json, then queries_report.json; events on the strings of run_base.sbatch. CPU only.
#SBATCH -p P3
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 3:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python
D=$ROOT/data/alog; W=/scratch/$USER/fast-search/runf3; R=$FS/results/agent; B=build_r6; X=$FS/fsx/$B; P0=$ROOT/index/fsx_alog
export OMP_WAIT_POLICY=active FSX_SNIP_SCAN=4096 FSX_DA_DIR=/dev/shm
mkdir -p "$W" "$R/tune"; trap 'rm -rf "$W"; find /dev/shm -maxdepth 1 -user $USER -name "fsx_da*" -delete' EXIT
sec() { date +%s.%N; }
b() { local bd=$1 i=$2 q=$3 out=$4 m=$5; shift 5; echo "== $out $* $(TZ=America/New_York date +%T)"; env "$@" FSX_BUILD=$bd numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_agent.py" --engine fsx \
    --index "$i" --queries "$D/$q.json" --mode $m --out "$R/$out.json" $([ $m = cold ] && echo --per 50); }
tables() { local I=$1 N=$2 n=$((128 / $2)) P=() s; local L; [ $N = 1 ] && L=("$I") || L=("$I"/shard_*)
    for s in "${L[@]}"; do ( set -e; export OMP_WAIT_POLICY=passive; FSX_Q8_T=4096 "$X/fsx_qtab" "$s" $n; "$X/fsx_anchor" "$s" $n 24 24; "$X/fsx_heavy" "$s" $n 256 4096 write | tail -n 1
        "$X/fsx_compact" "$s" $n 32; "$X/fsx_embed" "$s" $n 16; "$X/fsx_ztext" "$s" 9 4096 0 $n meta ) > "$W/t.$(basename $s).log" & P+=($!); done
    for s in "${P[@]}"; do wait $s; done; cat "$W"/t.*.log; rm "$W"/t.*.log; }
cp -r "$D/chunks" "$W/chunks"; echo "copied $(hostname -s) $(TZ=America/New_York date)"
for C in 6:8.6e9 1:6e10; do
    N=${C%:*}; T=f3_$N; rm -rf "$W/fsx"; t0=$(sec)
    FSX_BUILD=$B $PY "$FS/scripts/fsx_build.py" --set alog --data_dir "$W/chunks" --work "$W/fsx" --builder v2 --backend cpu --threads 128 --concurrent $N \
        --chunk_bytes 2.5e8 --shard_bytes ${C#*:} --textref --mode 1 --sample 32 --arity 1 --tag _$T --fsx_build_dir $B > "$R/${T}_build.log"
    I=$W/fsx/index_$T; t1=$(sec); tables "$I" $N > "$R/${T}_tables.jsonl"; t2=$(sec)
    echo "{\"index_s\": $(echo "$t1-$t0"|bc), \"tables_s\": $(echo "$t2-$t1"|bc), \"segments\": $N}" | tee "$R/${T}_fit.json"
    rm -f "$FS/results/build/fsx_${T}_alog.json"
    find "$I" -type f | xargs ls -l | awk '{n=split($9,a,"/"); s[a[n]]+=$5} END{for(k in s) print k,s[k]}' | sort > "$R/${T}_files.txt"
    E="FSX_SEG_THREADS=$N"
    TEST_MMAP_ONLY=1 FSX_BUILD=$B env $E $PY "$FS/tests/test_fsx.py" "$I" 200 | tail -n 1
    b $B "$I" queries_tune tune/$T ram $E; b $B "$I" queries_report report_$T ram $E; b $B "$I" queries_report report_${T}_cold cold $E FSX_HT=2 FSX_WILLNEED=1
    $PY "$FS/scripts/bench_base.py" queries "$W"; FSX_BUILD=$B env $E numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_base.py" fsx "$I" "$W" "$R/base/fsx_${T}.json"
done
echo "--- throughput"; for h in interleave bind; do FSX_BUILD=$B numactl $([ $h = bind ] && echo --cpunodebind=0 --membind=0 || echo --interleave=all) $PY "$FS/scripts/bench_qps.py" "$I" "$D/queries_qps.json" "$R/f3_qps_$h.json" $([ $h = bind ] && echo 64 || echo 1 64 128); done
$PY - "$R" <<'PYEOF'
import json, sys
c = lambda f: [x["count"] for x in json.load(open(f"{sys.argv[1]}/{f}.json"))["rows"]]
a = c("report_ht")
for f in ("report_f3_1", "report_f3_6"): print("COUNTS", f, len(a), "differ", sum(x != y for x, y in zip(a, c(f))))
PYEOF
FSX_BUILD=$B numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_pages.py" "$I" "$W" "$R/pages_f3.json"
FSX_BUILD=$B numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_alts.py" "$I" "$D/queries_grep.json" "$R/alts_f3.json" 1 2 4
echo "all done $(TZ=America/New_York date)"
