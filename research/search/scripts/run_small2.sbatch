#!/usr/bin/env bash
# Agent logs, second round of size work on the run-length index of run_small.sbatch: 24-byte table without entries of blocks over 1,024
# occurrences, compact marks with samples every 64 or 128 bytes, coded text with the dictionary in memory, with and without pointers to earlier
# copies. Each step on queries_tune.json; the final setting (stride 64, pointers; chosen before this run) on queries_report.json. CPU only.
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 2:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python
D=$ROOT/data/alog; K=$ROOT/index/fsx_alog_rl; W=/scratch/$USER/fast-search/runsm2; R=$FS/results/agent; B=build_mk; X=$FS/fsx/$B
export OMP_WAIT_POLICY=active FSX_SNIP_SCAN=4096 FSX_BUILD=$B
mkdir -p "$W" "$R/tune"; trap 'rm -rf "$W"' EXIT
cp -r "$K/prep" "$K/index_rl1" "$W/"; I=$W/index_rl1; find "$I" -name parts.txt -exec sed -i "s#$K/prep#$W/prep#g" {} +
echo "copied $(hostname -s) $(TZ=America/New_York date)"
b() { local q=$1 out=$2 m=$3; shift 3; echo "== $out $* $(TZ=America/New_York date +%T)"; env "$@" numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_agent.py" --engine fsx \
    --index "$I" --queries "$D/$q.json" --mode $m --out "$R/$out.json" $([ $m = cold ] && echo --per 50); }
b queries_tune tune/s2_raw ram FSX_RAW_TEXT=1
b queries_tune tune/s2_tc ram X=1; b queries_tune tune/s2_tc_cold cold FSX_HT=2 FSX_WILLNEED=1
rm "$I/kg.bin"; "$X/fsx_kgram" "$I" 128 24 | tee "$R/s2_kgram.json"
b queries_tune tune/s2_kg ram X=1
"$X/fsx_compact" "$I" 128 64 | tee "$R/s2_compact.json"
b queries_tune tune/s2_mk64 ram X=1
rm "$I/text.tc"; "$X/fsx_tdict" "$I" 128 40 512 1 1 | tee "$R/s2_tdict.json"
b queries_tune tune/s2_ref ram X=1; b queries_tune tune/s2_ref_cold cold FSX_HT=2 FSX_WILLNEED=1
TEST_MMAP_ONLY=1 $PY "$FS/tests/test_fsx.py" "$I" 200 | tail -n 1
b queries_report report_s2 ram X=1; b queries_report report_s2_cold cold FSX_HT=2 FSX_WILLNEED=1
$PY - "$R" <<'PYEOF'
import json, sys
a, b = (json.load(open(f"{sys.argv[1]}/{e}.json"))["rows"] for e in ("report_ht", "report_s2"))
print("COUNTS compared", len(a), "differ", sum(x["count"] != y["count"] for x, y in zip(a, b)))
PYEOF
ls -l "$I" | awk 'NR>1{print $9,$5}' > "$R/s2_files.txt"
K2=$ROOT/index/fsx_alog_s2; mkdir -p "$K2"; cp -r "$I" "$K2/"; touch "$K2/.done"  # its parts.txt still names the raw text of $K/prep
sed -i "s#$W/prep#$K/prep#g" "$K2/index_rl1/parts.txt"
echo "all done $(TZ=America/New_York date)"
