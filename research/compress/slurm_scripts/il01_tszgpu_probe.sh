#!/bin/bash
# ts_zip --cuda probe (results/ts_zip/status.json): does any documented option or environment make the GPU path compress?
# Each variant zips a 20 KB Loghub slice with -v and prints the archive size (20,013 bytes = stored raw).
# sbatch -J il01-tszgpu-probe -p P4 --qos=p4_qos --gres=gpu:1 -c8 --mem=32G --time=0:20:00 --exclude=.. \
#   -o slurm_scripts/slurm_logs/%x_%j.out slurm_scripts/il01_tszgpu_probe.sh <input>
set -u
TSZ=/data20/chandan.singh/tools/ts_zip/dl/ts_zip-2024-03-02
IN=$1
W=$(mktemp -d /scratch/$USER/tszprobe.XXXX 2>/dev/null || mktemp -d)
echo "start $(TZ=America/New_York date) on $(hostname)"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
v() {  # name, env..., -- , ts_zip args
  local name=$1; shift; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  local t0=$(date +%s.%N)
  env "${envs[@]}" timeout 300 $TSZ/ts_zip -v "$@" c $IN $W/o.bin > $W/log 2>&1; local rc=$?
  local t1=$(date +%s.%N)
  printf "%-28s rc=%d in=%d out=%s t=%.1fs | %s\n" "$name" $rc $(stat -c %s $IN) "$(stat -c %s $W/o.bin 2>/dev/null)" $(echo "$t1-$t0" | bc) "$(tr '\n' ' ' < $W/log | cut -c1-400)"
}
v cpu_T8              X=1 -- -T 8
v cuda_default        X=1 -- --cuda
v cuda_force_ptx_jit  CUDA_FORCE_PTX_JIT=1 -- --cuda
v cuda_cache_off      CUDA_CACHE_DISABLE=1 -- --cuda
v cuda_eager          CUDA_MODULE_LOADING=EAGER -- --cuda
v cuda_lazy           CUDA_MODULE_LOADING=LAZY -- --cuda
v cuda_b1_l64         X=1 -- --cuda -b 1 -l 64
v cuda_b64_l512       X=1 -- --cuda -b 64 -l 512
v cuda_T1             X=1 -- --cuda -T 1
v cuda_cublas129      LD_LIBRARY_PATH=/data20/chandan.singh/tools/ts_zip/cuvenv/lib/python3.11/site-packages/nvidia/cublas/lib -- --cuda
v cuda_sync_ptx       CUDA_LAUNCH_BLOCKING=1 CUDA_FORCE_PTX_JIT=1 CUDA_CACHE_DISABLE=1 -- --cuda
rm -rf $W
echo "end $(TZ=America/New_York date)"
