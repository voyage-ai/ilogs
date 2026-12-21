#!/bin/bash
# Packing A/B on ilogs-gpu-v19 at 16K (data/benchmarks/pack_ab.py) or the step profile (MODE=prof), from a clean HEAD snapshot.
# sbatch -J il01-pack-NAME -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=240G --time=.. --exclude=.. -o slurm_scripts/slurm_logs/%x_%j.out \
#   slurm_scripts/il01_pack_ab.sh SET [SET ..]
set -e
cd /data/chandan.singh/misc/ilogs/research/compress
SNAP=$(/data/chandan.singh/misc/ilogs/.venv/bin/python -c "import sys;sys.path.insert(0,'data/benchmarks');import ab;print(ab.snapshot('pack_'+__import__('os').environ.get('SLURM_JOB_ID','x')))" | tail -1)
[ -d "$SNAP" ] || exit 1; R=/data/chandan.singh/misc/ilogs; rm -rf $SNAP/ilogs $SNAP/ilogs_research; git -C $R archive HEAD ilogs | tar -x -C $SNAP; git -C $R archive HEAD:research/compress ilogs_research $(git ls-files ':(glob)data/benchmarks/*.py') | tar -x -C $SNAP
cat $SNAP/SNAPSHOT; cd $SNAP
if [ "$MODE" = prof ]; then
  ILOGS_ENGINE_PROF=1 ILOGS_ENGINE_PROF_EVERY=8 /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/fk_step_prof.py ilogs-gpu-v19 "$1" 64 v19s16k
else
  /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/pack_ab.py 64 "$@"
fi
