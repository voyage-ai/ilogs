#!/usr/bin/env bash
# Agent logs: how much speed the table for long strings (an.bin) buys: none, windows of 24 (as in v6), 72 and 168 strings; the queries of the report and the
# agents' own searches. CPU only.
#SBATCH -p P3
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 1:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python; K=$ROOT/index/fsx_alog_f3; W=/scratch/$USER/fast-search/diet; R=$FS/results/agent/diet; D=$ROOT/data/alog; B=build_g10
export PATH=$ROOT/bin:$PATH OMP_WAIT_POLICY=active ILOGS_SNIP_SCAN=4096
mkdir -p "$W/ilogs_search" "$R"; trap 'rm -rf "$W"' EXIT; cp -r "$FS/ilogs_search/$B" "$W/ilogs_search/"; cp -r "$K/prep" "$K/index_f3_1" "$W/"; cp -r "$D/chunks" "$W/chunks"; I=$W/index_f3_1; sed -i "s#$K/prep#$W/prep#g" "$I/parts.txt"; echo "copied $(hostname -s) $(TZ=America/New_York date)"
$PY "$FS/scripts/bench_base.py" queries "$W"
for V in w24 w24l256 w36 w48 w72 w128; do
    E=ILOGS_AN=1; L=1024; [ $V = w24l256 ] && L=256; if [ $V != w24 ]; then X=${V%l256}; ILOGS_AN_LIM=$L OMP_WAIT_POLICY=passive "$W/ilogs_search/$B/ilogs_anchor" "$I" 128 24 ${X#w} | tee "$R/$V.build.json"; fi
    for Q in queries_tune queries_report; do env $E ILOGS_BUILD=$B numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_agent.py" --engine ilogs --index "$I" --queries "$D/$Q.json" --mode ram --out "$R/$V.$Q.json" | tail -n 3; done
    env $E ILOGS_BUILD=$B numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_base.py" ilogs "$I" "$W" "$R/$V.agents.json" | tail -n 2; echo "== $V $(TZ=America/New_York date +%T)"
done
echo "all done $(TZ=America/New_York date)"
