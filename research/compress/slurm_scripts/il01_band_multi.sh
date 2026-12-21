#!/bin/bash
# report 01c Sec. 3 overlap half: chunked GB archives (gb_multi) serial vs pipelined zip, one H100. Args: SET MB ARMS
set -e
cd /data/chandan.singh/misc/ilogs/research/compress
SNAP=$(/data/chandan.singh/misc/ilogs/.venv/bin/python -c "import sys;sys.path.insert(0,'data/benchmarks');import ab;print(ab.snapshot('band_$SLURM_JOB_ID'))" | tail -1); rm -rf $SNAP/ilogs; git archive a72e79c ilogs ':(glob)data/benchmarks/*.py' | tar -x -C $SNAP
cd $SNAP && nvidia-smi --query-gpu=name --format=csv,noheader && lscpu | grep "Model name"
/data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/band_multi_bench.py "$1" "$2" "$3" 2>&1 | grep -v Warning
