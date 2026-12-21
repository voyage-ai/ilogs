#!/bin/bash
# prep-speed flags A/B (ABAB) on ilogs-gpu-v19.6 8K, one H100. Args: COMMIT ["SET MB,SET MB,..."] (default t1 / rate sets and gb_enwik9 256 MB)
set -e
cd /data/chandan.singh/misc/ilogs/research/compress
SNAP=$(/data/chandan.singh/misc/ilogs/.venv/bin/python -c "import sys;sys.path.insert(0,'data/benchmarks');import ab;print(ab.snapshot('prepab_$SLURM_JOB_ID'))" | tail -1); rm -rf $SNAP/ilogs; git archive $1 ilogs ':(glob)data/benchmarks/*.py' | tar -x -C $SNAP
cp ilogs/_dedupf*.so $SNAP/ilogs/
cd $SNAP && nvidia-smi --query-gpu=name --format=csv,noheader && lscpu | grep "Model name" && nproc
IFS=, read -ra SETS <<< "${2:-t1_enwik8 1024,t1_pairlogs 1024,rate_enwik8 1024,rate_pairlogs 1024,gb_enwik9 244}"
for a in "${SETS[@]}"; do
  /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/prep_speed_ab.py $a ABAB 2>&1 | grep -v Warning
done
