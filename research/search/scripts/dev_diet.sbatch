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
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python; K=$ROOT/index/fsx_alog_f3; W=/scratch/$USER/fast-search/diet; R=$FS/results/agent/diet; D=$ROOT/data/alog; B=build_g8
export PATH=$ROOT/bin:$PATH OMP_WAIT_POLICY=active FSX_SNIP_SCAN=4096
mkdir -p "$W/fsx" "$R"; trap 'rm -rf "$W"' EXIT; cp -r "$FS/fsx/$B" "$W/fsx/"; cp -r "$K/prep" "$K/index_f3_1" "$W/"; cp -r "$D/chunks" "$W/chunks"; I=$W/index_f3_1; sed -i "s#$K/prep#$W/prep#g" "$I/parts.txt"; echo "copied $(hostname -s) $(TZ=America/New_York date)"
$PY "$FS/scripts/bench_base.py" queries "$W"
for V in w24 none w72 w168 w24again; do
    E=FSX_AN=1; case $V in none) E=FSX_AN=0;; w72|w168) OMP_WAIT_POLICY=passive "$W/fsx/$B/fsx_anchor" "$I" 128 24 ${V#w} | tee "$R/$V.build.json";; w24again) cp "$K/index_f3_1/an.bin" "$I/";; esac
    for Q in queries_tune queries_report; do env $E FSX_BUILD=$B numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_agent.py" --engine fsx --index "$I" --queries "$D/$Q.json" --mode ram --out "$R/$V.$Q.json" | tail -n 3; done
    env $E FSX_BUILD=$B numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_base.py" fsx "$I" "$W" "$R/$V.agents.json" | tail -n 2; echo "== $V $(TZ=America/New_York date +%T)"
done
echo "all done $(TZ=America/New_York date)"
