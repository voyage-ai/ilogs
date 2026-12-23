#!/bin/bash
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=900G
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-13,voyage-gpu-19,voyage-gpu-31,voyage-gpu-41,voyage-gpu-42
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
# Runs the commands of $CMDS (a file, one python -m ... per line) on one lane per allocated GPU: a free lane takes the
# next command in the file (so list the longest first) and runs it on its own GPU, pinned to its own share of the CPUs. Logs: /data20/.../runs/aug-linear/lanes/<job>/
# Submit from research/classify:  CMDS=scripts/cmds/<name>.txt sbatch -J ilal01-<name> --time=... scripts/ilal01_lanes.sbatch
cd ~/misc/ilogs/research/classify
export HF_HOME=/data20/chandan.singh/cache/aug-linear/hf_cache IMODELSX_CACHE=/data20/chandan.singh/cache/imodelsx PYTHONPATH=.:$EXTRA_PYTHONPATH
export TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
LOG=/data20/chandan.singh/runs/aug-linear/lanes/$SLURM_JOB_ID; mkdir -p $LOG
mapfile -t C < <(grep -v '^\s*#' "$CMDS" | grep -v '^\s*$')
NG=$(nvidia-smi -L | wc -l)
echo 0 > $LOG/.next
next() { ( flock 9; n=$(cat $LOG/.next); echo $((n + 1)) > $LOG/.next; echo $n ) 9> $LOG/.lock; }
for ((g=0; g<NG; g++)); do
  CPUS=$(python3 -c "import os; c=sorted(os.sched_getaffinity(0)); n=len(c)//$NG; print(','.join(map(str, c[$g*n:($g+1)*n])))")
  (while i=$(next); [ "$i" -lt ${#C[@]} ]; do  # shared queue: a free GPU takes the next command (list the longest first)
     full=$(echo "${C[$i]}" | tr -c 'A-Za-z0-9._-' '_'); name="${full:0:60}_${full: -50}_$i"  # head + tail + index: unique
     CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=12 NUMBA_NUM_THREADS=12 RAYON_NUM_THREADS=12 \
       taskset -c $CPUS .venv/bin/python -W ignore -m ${C[$i]} > $LOG/$name.log 2>&1
     echo "lane $g done ($?): ${C[$i]} $(TZ=America/New_York date +%H:%M)"
   done) &
done
wait
grep -l -E "Traceback|Error" $LOG/*.log | sed 's/^/FAILED: /'
echo "=== done $(TZ=America/New_York date)"
