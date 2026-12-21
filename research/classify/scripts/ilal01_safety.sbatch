#!/bin/bash
#SBATCH --job-name=ilal01-safety
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=900G
#SBATCH --time=01:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-13,voyage-gpu-19,voyage-gpu-31,voyage-gpu-41,voyage-gpu-42
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
# Safety classifiers (sc/): Aug-Linear for each category, one category per GPU (9 categories on 8 GPUs: the 9th starts
# when the first finishes). Results: results/safety/<METHOD>/<category>.json
# Submit from research/classify:  sbatch scripts/ilal01_safety.sbatch
cd ~/misc/ilogs/research/classify
export HF_HOME=/data20/chandan.singh/cache/aug-linear/hf_cache IMODELSX_CACHE=/data20/chandan.singh/cache/imodelsx PYTHONPATH=.
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
METHOD=${METHOD:-auglinear-0.6b}
CATS=${CATS:-"cyber phishing_scams jailbreak toxicity psych_safety high_stakes_advice prompt_injection pii sexual_minors"}
LOG=/data20/chandan.singh/runs/aug-linear/safety; mkdir -p $LOG
i=0
for c in $CATS; do
  g=$((i % 8)); [ $i -ge 8 ] && wait -n
  CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=12 NUMBA_NUM_THREADS=12 .venv/bin/python -W ignore -m sc.train $METHOD $c > $LOG/${METHOD}_$c.log 2>&1 &
  i=$((i+1))
done
wait
for c in $CATS; do tail -1 $LOG/${METHOD}_$c.log | cut -c1-200; done
echo "=== done $(TZ=America/New_York date)"
