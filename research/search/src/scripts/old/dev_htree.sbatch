#!/usr/bin/env bash
# Agent logs: heavy-string tree (ilogs_heavy ... write: ht.bin) on the kept index, T = 1024 and 256. Settings on queries_tune.json, then
# queries_report.json once per final setting; counts compared with those of the earlier code (report_new.json). CPU only.
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 2:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python
D=$ROOT/data/alog; K=$ROOT/index/fsx_alog; W=/scratch/$USER/fast-search/devht; R=$FS/results/agent; B=build_ht
export OMP_WAIT_POLICY=active ILOGS_SNIP_SCAN=4096 ILOGS_BUILD=$B
mkdir -p "$W" "$R/tune"; trap 'rm -rf "$W"' EXIT
cp -r "$K/prep" "$K/index_alog" "$W/"; IDX=$W/index_alog
find "$IDX" -name parts.txt -exec sed -i "s#$K/prep#$W/prep#g" {} +
echo "copied $(hostname -s) $(TZ=America/New_York date)"
b() { local q=$1 out=$2 m=$3; shift 3; echo "== $out $*"; env "$@" numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_agent.py" --engine ilogs \
    --index "$IDX" --queries "$D/$q.json" --mode $m --out "$R/$out.json" $([ $m = cold ] && echo --per 50); }
b queries_tune tune/noht ram ILOGS_HT=0
for T in 1024 256; do
    numactl --interleave=all "$FS/ilogs_search/$B/ilogs_heavy" "$IDX" 128 $T 4096 write | tail -n 1 | tee "$R/htree_$T.json"
    b queries_tune tune/ht$T ram ILOGS_HT=1
done
b queries_tune tune/noht_again ram ILOGS_HT=0
b queries_tune tune/ht256_cold1 cold ILOGS_HT=1 ILOGS_WILLNEED=1
b queries_tune tune/ht256_cold2 cold ILOGS_HT=2 ILOGS_WILLNEED=1
b queries_report report_ht ram ILOGS_HT=1
b queries_report report_ht_cold cold ILOGS_HT=2 ILOGS_WILLNEED=1
$PY - "$R" <<'PYEOF'
import json, sys
a, b = (json.load(open(f"{sys.argv[1]}/{e}.json"))["rows"] for e in ("report_new", "report_ht"))
print("COUNTS compared", len(a), "differ", sum(x["count"] != y["count"] for x, y in zip(a, b)))
PYEOF
cp "$IDX/ht.bin" "$K/index_alog/ht.bin.tmp" && mv "$K/index_alog/ht.bin.tmp" "$K/index_alog/ht.bin"
echo "all done $(TZ=America/New_York date)"
