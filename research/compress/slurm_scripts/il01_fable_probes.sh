#!/bin/bash
# Fable timing probes (2026-12-12) on ilogs-gpu-v19.9, from il01_unzip_step.sh's HEAD snapshot: PART=ad (default) runs
# data/benchmarks/fable_probes.py (probe B local attention alias / no-V, probe D final residual) and fk_step_prof.py base vs
# ILOGS_PROBE_STATIC_D=1 (probe A) on gb_enwik9 128 MB and rate_pairlogs 64 MB at 8K.
#SBATCH -p P4
#SBATCH --qos=p4_qos
#SBATCH --gres=gpu:1
#SBATCH -N1 -n1 -c16 --mem=240G
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41
#SBATCH -o slurm_scripts/slurm_logs/%x_%j.out
#SBATCH --time=1:00:00
export GB_VERSION=ilogs-gpu-v19.9 MODE=cmd
SD=${SD:-1}  # ILOGS_PROBE_STATIC_D arm (2: tuned gu kernel at a fixed shift); MICRO=0 skips fable_probes.py
export CMD="$([ "${MICRO:-1}" = 1 ] && echo '$PY data/benchmarks/fable_probes.py 3200')"'
for sm in "gb_enwik9 128" "rate_pairlogs 64"; do
  set -- $sm
  ILOGS_ENGINE_PROF=1 ILOGS_ENGINE_PROF_EVERY=8 $PY data/benchmarks/fk_step_prof.py $GB_VERSION $1 $2 v199base'$SD'
  ILOGS_PROBE_STATIC_D='$SD' ILOGS_ENGINE_PROF=1 ILOGS_ENGINE_PROF_EVERY=8 $PY data/benchmarks/fk_step_prof.py $GB_VERSION $1 $2 v199sd'$SD'
done'
bash /data/chandan.singh/misc/ilogs/research/compress/slurm_scripts/il01_unzip_step.sh
