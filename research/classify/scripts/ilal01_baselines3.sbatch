#!/bin/bash
#SBATCH --job-name=ilal01-base3
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=900G
#SBATCH --time=03:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-13,voyage-gpu-19,voyage-gpu-31,voyage-gpu-41,voyage-gpu-42
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
# More baselines on the 8 Luxical 2.0 tasks (user, 2026-12-23): blink-8M and shimmer with the MLP head, blink-8M with its
# embeddings trained. 8 lanes take runs from one list; the two
# small tasks come first, and the job stops there if any of their runs fails. Finished runs are skipped, so it can be resubmitted.
# Submit from research/classify:  sbatch scripts/ilal01_baselines3.sbatch
cd ~/misc/ilogs/research/classify
export HF_HOME=/data20/chandan.singh/cache/aug-linear/hf_cache OMP_NUM_THREADS=11 RAYON_NUM_THREADS=11 TOKENIZERS_PARALLELISM=true
export PY="env PYTHONPATH=/data20/chandan.singh/venvs/cls_extra .venv/bin/python" L=/data20/chandan.singh/runs/aug-linear/baselines
export P=results/probe S=/data20/chandan.singh/cache/aug-linear/baselines2_seeds TMPDIR=/scratch/$USER; mkdir -p $L $TMPDIR
mapfile -t G < <(echo ${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7} | tr , '\n')
one() {  # method task [seed]
  local m=$1 t=$2 s=$3 log=$L/$1_$2$3.log
  if [ -n "$s" ]; then [ -f $S/${t}__$m.$s.json ] && return; else [ -f $P/$m/${t}__$m.json ] && return; fi
  $PY -m al.baselines2 --method $m --task $t ${s:+--seed $s} > $log 2>&1 && echo "ok $m $t $s $(date +%T)" || echo "FAILED $m $t $s"; }
lanes() {  # run the list on stdin, 8 at a time, one GPU each
  local f=$TMPDIR/list.$SLURM_JOB_ID.$RANDOM; cat > $f; : > $f.lock
  for g in "${G[@]}"; do ( export CUDA_VISIBLE_DEVICES=$g
    while :; do exec 9<$f.lock; flock 9; r=$(head -1 $f); sed -i 1d $f; exec 9<&-; [ -z "$r" ] && break; one $r; done ) & done; wait; }
list() { for t in "$@"; do for m in blink-8m-ft shimmer blink-8m; do echo $m $t; done; done; }
list goemotions book_genres | lanes | tee $TMPDIR/first.$SLURM_JOB_ID
grep -q FAILED $TMPDIR/first.$SLURM_JOB_ID && { echo "stopping: a small task failed"; exit 1; }
list language_id programming_language_id amazon_products fineweb_edu arxiv_subject stackoverflow_tags | lanes
echo "=== done $(TZ=America/New_York date)"
