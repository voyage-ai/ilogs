#!/bin/bash
# CPU neural baselines (data/benchmarks/cli_neural_bench.py): TOOL=statesmix|lstmcompress; ARGS: runs separated by ';'
# (e.g. ARGS="--part enwik8 --workers 8;--part pairlogs --workers 8").
# sbatch -J il01-cpun-<tool> -p P4 --qos=p4_qos -N1 -n1 -c8 --mem=64G --time=.. \
#   --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41 \
#   -o slurm_scripts/slurm_logs/%x_%j.out --export=ALL,TOOL=statesmix,ARGS="..." slurm_scripts/il01_cpuneural.sh
set -eu
cd /data/chandan.singh/misc/ilogs/research/compress
export TMPDIR=/scratch/$USER/cpun_$SLURM_JOB_ID; mkdir -p $TMPDIR
echo "start $(TZ=America/New_York date) on $(hostname) TOOL=$TOOL ARGS=$ARGS"
IFS=';' read -ra RUNS <<< "$ARGS"
for r in "${RUNS[@]}"; do
  echo "== $r $(TZ=America/New_York date +%T)"
  /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/cli_neural_bench.py --tool $TOOL $r
done
rm -rf $TMPDIR
echo "end $(TZ=America/New_York date)"
