# truth.sh NODE JOB SEGMENT..: ripgrep on one node
cd /data20/chandan.singh/fast-search/exp/tb; n=$1 j=$2; shift 2
srun --overlap --cpu-bind=none --quiet --jobid $j -n1 -c 112 bash -c "export PATH=/data20/chandan.singh/fast-search/bin:\$PATH; /data20/chandan.singh/fast-search/.venv/bin/python truth.py $n /scratch/\$USER/fast-search/${TB:-tb} ${QF:-q/q.json} 50 $*" < /dev/null
