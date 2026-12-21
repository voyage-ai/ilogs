#!/bin/bash
# report 01c Sec. 3 smoke: default path byte-identical to the parent commit (a082fe6) and pipelined zip == serial zip, 16 MB rate_pairlogs at 8 MB chunks
set -e
cd /data/chandan.singh/misc/ilogs/research/compress
mk() { SNAP=$(/data/chandan.singh/misc/ilogs/.venv/bin/python -c "import sys;sys.path.insert(0,'data/benchmarks');import ab;print(ab.snapshot('$1'))" | tail -1); rm -rf $SNAP/ilogs; git archive $2 ilogs ':(glob)data/benchmarks/*.py' | tar -x -C $SNAP; echo $SNAP; }
OLD=$(mk band_old_$SLURM_JOB_ID a082fe6); NEW=$(mk band_new_$SLURM_JOB_ID a72e79c)
cd $OLD && GB_VERSION=ilogs-gpu-v19.5 /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/gb_multi_check.py rate_pairlogs 16 8 2>&1 | grep '^{'
cd $NEW && /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/band_multi_bench.py rate_pairlogs 16 8:s,8:p,1000:s 2>&1 | grep '^{'
