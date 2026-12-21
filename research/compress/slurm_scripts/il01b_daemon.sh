#!/bin/bash
# No-fork fallback (ilogs/procs.py): byte identity of the fallback on both coders, then ilogs in spawn Pool workers, one H100.
# sbatch -J il01b-daemon -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=200G --time=00:40:00 \
#   --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41 \
#   -o slurm_scripts/slurm_logs/%x_%j.out slurm_scripts/il01b_daemon.sh
set -u
cd /data/chandan.singh/misc/ilogs/research/compress
export HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
       TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_${SLURM_JOB_ID:-x}
nvidia-smi -L; nproc
rc=0
/data/chandan.singh/misc/ilogs/.venv/bin/python -P tests/daemon_fallback_check.py ${CODERS:-ilogs-gpu-v20.2 ilogs-gpu-v20.3} || rc=1
/data/chandan.singh/misc/ilogs/.venv/bin/python -P tests/pool_spawn_check.py ${POOL_CODER:-ilogs-gpu-v20.2} || rc=1
exit $rc
