#!/bin/bash
# Same-job A/B of engine switches on a frozen copy of the ilogs package:
#   v17_ab.sh PART SEG "TAG1:ENV1=..,ENV2=.." "TAG2:..." ...
cd /data/chandan.singh/misc/ilogs/research/compress
CODE=/scratch/$USER/ab_${SLURM_JOB_ID:-$$}; mkdir -p $CODE && cp -r ${AB_SRC:-ilogs} $CODE/ && export AB_CODE=$CODE
/data/chandan.singh/misc/ilogs/.venv/bin/python -c "import sys; sys.path.insert(0, '$CODE'); import ilogs, os; print('code', os.path.dirname(ilogs.__file__))"
P=$1; S=$2; shift 2
for arm in "$@"; do
  tag=${arm%%:*}; envs=${arm#*:}
  env $(echo "$envs" | tr ',' ' ') TAG=$tag /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/engine_ab_env.py $P 1m $S 1 || echo "FAILED $tag"
done
rm -rf $CODE
