#!/bin/bash
#SBATCH --job-name=ilal01-speed
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-13,voyage-gpu-19,voyage-gpu-31,voyage-gpu-41,voyage-gpu-42
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
# Throughput of every method of report 01 Table 1 on the Luxical 2.0 paper's speed corpus (first 100,000 FineWeb sample-10BT documents; al/fineweb_sample.py).
# Whole node (--exclusive: no other job shares memory bandwidth, caches or turbo budget). CPU methods are pinned to
# 12 distinct physical cores of one socket with their SMT siblings left idle, matching the Luxical 2.0 paper's
# "12 physical cores (SMT disabled)"; 1-core runs use one of them. Default OpenMP settings (OMP_WAIT_POLICY=PASSIVE
# cut 12-thread PyTorch matmul from about 1,240 to 160 GFLOP/s on this CPU).
# SPEED_OUT=<folder> writes the results there instead of results/speed, so a rerun replaces them only once all methods are timed.
# Submit from research/classify:  sbatch scripts/ilal01_speed.sbatch
cd ~/misc/ilogs/research/classify
lscpu | grep -E "Model name|Thread|Core|Socket|NUMA node[0-9]"; uptime
C12=$(lscpu -p=CPU,CORE,SOCKET | grep -v '^#' | python3 -c "
import sys
seen=set(); out=[]
for l in sys.stdin:
    c,core,s=map(int,l.split(','))
    if s==0 and core not in seen and core>=4: seen.add(core); out.append(c)
print(','.join(map(str,out[:12])))"); C1=${C12%%,*}
echo "12 physical cores: $C12 (siblings idle); 1 core: $C1"
export HF_HOME=/data20/chandan.singh/cache/aug-linear/hf_cache
T12="RAYON_NUM_THREADS=12 NUMBA_NUM_THREADS=12 OMP_NUM_THREADS=12"; T1="RAYON_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1"
run() { echo "== $*"; env "$@" 2>&1 | grep -E '^\{|Error|Traceback|GFLOP' | cut -c1-400; }
mm='import torch,time;a=torch.randn(4096,2128);w=torch.randn(2128,2048);[a@w for _ in range(2)];t=time.perf_counter();[a@w for _ in range(5)];print(f"torch matmul {2*4096*2128*2048*5/(time.perf_counter()-t)/1e9:.0f} GFLOP/s")'
run $T1 taskset -c $C1 .venv/bin/python -c "$mm"
run $T12 taskset -c $C12 .venv/bin/python -c "$mm"
# Luxical-Two: its own threads (the API default) and 12 single-thread processes (al.speed run_procs; its per-document
# Numba calls from a Python thread pool scale about 3x on this Xeon, processes about 7x)
run $T12 taskset -c $C12 .venv/bin/python -m al.speed luxical --threads 12
run $T1 taskset -c $C12 .venv/bin/python -m al.speed luxical --procs
run $T1 taskset -c $C1 .venv/bin/python -m al.speed luxical --threads 1
run $T12 taskset -c $C12 .venv/bin/python -m al.speed dict --threads 12
run $T1 taskset -c $C1 .venv/bin/python -m al.speed dict --threads 1
# the dictionary of every train n-gram (min_frequency 1, the earlier default)
run $T12 taskset -c $C12 .venv/bin/python -m al.speed dict --threads 12 --min-frequency 1
run $T1 taskset -c $C1 .venv/bin/python -m al.speed dict --threads 1 --min-frequency 1
# baselines (fit on train first, not timed); sklearn transform and fastText predict have no threads, so 12 cores = 12 processes
run $T1 taskset -c $C12 .venv/bin/python -m al.speed tfidf --procs
run $T1 taskset -c $C1 .venv/bin/python -m al.speed tfidf --threads 1
run $T1 taskset -c $C12 .venv/bin/python -m al.speed fasttext --procs
run $T1 taskset -c $C1 .venv/bin/python -m al.speed fasttext --threads 1
# the paper's fastText speed row: 256-d document vectors, no classifier (a check against its Table 9)
run $T1 taskset -c $C12 .venv/bin/python -m al.speed fasttext --procs --ft-dim 256
run $T1 taskset -c $C1 .venv/bin/python -m al.speed fasttext --threads 1 --ft-dim 256
run $T12 taskset -c $C12 .venv/bin/python -m al.speed qwen --threads 12 --n 1000
run $T1 taskset -c $C1 .venv/bin/python -m al.speed qwen --threads 1 --n 100
# more baselines (al.baselines2); packages in a separate folder
export PYTHONPATH=/data20/chandan.singh/venvs/cls_extra
for m in model2vec blink-8m shimmer vw naive-bayes xgboost; do
  run $T1 taskset -c $C12 .venv/bin/python -m al.speed $m --procs
  run $T12 taskset -c $C12 .venv/bin/python -m al.speed $m --threads 12
  run $T1 RAYON_NUM_THREADS=1 taskset -c $C1 .venv/bin/python -m al.speed $m --threads 1
done
run $T1 taskset -c $C12 .venv/bin/python -m al.speed minilm --procs --n 20000
run $T12 taskset -c $C12 .venv/bin/python -m al.speed minilm --threads 12 --n 20000
run $T1 taskset -c $C1 .venv/bin/python -m al.speed minilm --threads 1 --n 2000
uptime
