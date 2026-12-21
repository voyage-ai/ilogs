#!/usr/bin/env bash
# Report 01 final measurements, one CPU node (no GPU), one job: every row of Table 1 / Table 2 built and measured here.
#   igm      infini-gram mini: build from the FineWeb-Edu jsonl, then queries (ram, cold)
#   start    fsx before the iterations (code build_dev4 = commit c00c26d5: binary tree, SA-order samples, early check at once),
#            2.2 GB shards, 6 processes
#   it1      same index, query fixes (code build_final: early check delayed 4 bytes; OMP_WAIT_POLICY=active)
#   it2      8 GB shards and text-order samples (mode 1, every 32 positions)
#   it3      4-ary wavelet tree
#   it4      one 46 GB shard
#   it5      same index + q3.bin (fsx_qtab: ranges of all 2/3-byte suffixes; its seconds are added to the fit time)
# Queries: results/queries_fwe.json, 100 per length in RAM, 20 cold. Results: results/build|query/<engine>_fwe*.json.
# Usage: sbatch -J ilfs01-final scripts/run_final.sbatch   (SKIP="igm start" to skip rows)
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
SET=fwe; CPUS=${SLURM_CPUS_PER_TASK:-128}
ROOT=/data20/chandan.singh/fast-search
FS=$HOME/misc/ilogs/research/search
IGM=$ROOT/src/infini-gram-mini
PY=$ROOT/.venv/bin/python
DATA=$ROOT/data/fwe_jsonl/chunks
Q=$FS/results/queries_$SET.json
QS=$FS/results/queries_${SET}_snip.json  # snippets are timed on other queries than counts
W=/scratch/$USER/fast-search/final
SKIP=${SKIP:-}
export LD_LIBRARY_PATH=$ROOT/deps/gcc5/lib CILK_NWORKERS=$CPUS
mkdir -p "$W"
trap 'rm -rf "$W"' EXIT
echo "host $(hostname -s) cpus $CPUS $(TZ=America/New_York date)"; lscpu | grep "Model name"; free -g | head -2; df -h /scratch | tail -1
skip() { [[ " $SKIP " == *" $1 "* ]]; }
bench() {  # engine index tag build_dir [extra env]
    for MODE in ram cold; do
        NQ=100; [ $MODE = cold ] && NQ=20
        env FSX_BUILD=$4 ${5:-} $PY "$FS/scripts/bench_query.py" --engine $1 --index "$2" --set $SET --mode $MODE --tag "$3" --nq $NQ --queries "$Q" --snip_queries "$QS" $([ $1 = fsx ] && echo --fast)
    done
}
fsxb() {  # tag build_dir shard_bytes concurrent mode arity
    FSX_BUILD=$2 $PY "$FS/scripts/fsx_build.py" --set $SET --data_dir "$DATA" --work "$W/fsx" --builder v2 --backend cpu --threads $CPUS \
        --concurrent $4 --chunk_bytes 2.5e8 --shard_bytes $3 --textref --mode $5 --sample 32 --arity $6 --tag "$1" --fsx_build_dir $2 | tail -n 3
    TEST_MMAP_ONLY=1 FSX_BUILD=$2 $PY "$FS/tests/test_fsx.py" "$W/fsx/index$1" 200 | tail -n 1
}

if ! skip igm; then
    G=$W/igm; mkdir -p "$G"; LOG=$FS/results/build/igm_fin_${SET}.log
    ( while true; do echo "$(date +%s) $(du -sb "$G" | cut -f1) $(stat -c %s "$G/text_data.sdsl" 2>/dev/null || echo 0)"; sleep 5; done ) > "$W/igm.du" &
    DU=$!
    /usr/bin/time -v -o "$W/igm.time" $PY "$IGM/src/indexing.py" --data_dir "$DATA" --save_dir "$G" --mem 300 --cpus $CPUS --ulimit "$(ulimit -Hn)" > "$LOG" 2>&1
    kill $DU
    $PY "$FS/scripts/parse_build.py" --engine igm_fin --set $SET --log "$LOG" --time "$W/igm.time" --du "$W/igm.du" --index "$G" --cpus $CPUS
    bench igm "$G" _fin x
    rm -rf "$G"; echo "igm done $(TZ=America/New_York date)"
fi
if ! skip start; then
    fsxb _start build_dev4 2.2e9 6 0 2
    bench fsx "$W/fsx/index_start" _start build_dev4
    echo "start done $(TZ=America/New_York date)"
fi
if ! skip it1; then  # same index as start, new query code
    [ -d "$W/fsx/index_start" ] || fsxb _start build_dev4 2.2e9 6 0 2
    cp "$FS/results/build/fsx_start_${SET}.json" "$FS/results/build/fsx_it1_${SET}.json"
    bench fsx "$W/fsx/index_start" _it1 build_final OMP_WAIT_POLICY=active
    echo "it1 done $(TZ=America/New_York date)"
fi
rm -rf "$W/fsx/index_start"
for C in "it2:9e9:6:1:2" "it3:9e9:6:1:4" "it4:6e10:1:1:4"; do
    IFS=: read -r T SB J M A <<< "$C"
    skip $T && continue
    fsxb _$T build_final $SB $J $M $A
    bench fsx "$W/fsx/index_$T" _$T build_final OMP_WAIT_POLICY=active
    du -sb "$W/fsx/index_$T"
    if [ $T = it4 ] && ! skip it5; then
        t0=$(date +%s.%N); "$FS/fsx/build_final/fsx_qtab" "$W/fsx/index_$T" $CPUS; t1=$(date +%s.%N)
        $PY -c "import json,sys;d=json.load(open(sys.argv[1]));q=float(sys.argv[3])-float(sys.argv[2]);d.update(engine='fsx_it5',qtab_s=q,wall_s=d['wall_s']+q,build_s=d['build_s']+q);json.dump(d,open(sys.argv[4],'w'),indent=1)" \
            "$FS/results/build/fsx_it4_${SET}.json" $t0 $t1 "$FS/results/build/fsx_it5_${SET}.json"
        TEST_MMAP_ONLY=1 FSX_BUILD=build_final $PY "$FS/tests/test_fsx.py" "$W/fsx/index_$T" 200 | tail -n 1
        bench fsx "$W/fsx/index_$T" _it5 build_final OMP_WAIT_POLICY=active
        echo "it5 done $(TZ=America/New_York date)"
    fi
    rm -rf "$W/fsx/index_$T"
    echo "$T done $(TZ=America/New_York date)"
done
echo "all done $(TZ=America/New_York date)"
