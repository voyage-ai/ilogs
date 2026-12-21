#!/bin/bash
# Log-specific compressors (Logzip, LogReducer, LogShrink, Denum, LogLite) on Table 1's files and t1_loghub
# (data/benchmarks/logcomp_bench.py): per set the main inputs, then the --rate inputs (other sizes, for the per-GB fit),
# in the same job. CPU only. TOOLS="logreducer logshrink" SETS="loghub pairlogs enwik8":
#   sbatch -J il01-logcomp -p P4 --qos=p4_qos -N1 -n1 -c8 --mem=64G --time=4:00:00 \
#     --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41 \
#     -o slurm_scripts/slurm_logs/%x_%j.out --export=ALL,TOOLS="logreducer",SETS="loghub pairlogs enwik8" slurm_scripts/il01_logcomp.sh
# Optional TWEAK=<id> (logcomp_bench.py TWEAKS, e.g. fix, lzma) writes <set>_<id>[_rate].json next to the plain results.
set -u
cd /data/chandan.singh/misc/ilogs/research/compress
echo "start $(TZ=America/New_York date) on $(hostname) TOOLS=$TOOLS SETS=$SETS TWEAK=${TWEAK:-} cores=$(nproc)"
for t in $TOOLS; do for s in $SETS; do for r in "" "--rate"; do
  echo "== $t $s $r $(TZ=America/New_York date +%T)"
  /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/logcomp_bench.py --tool $t --set $s $r ${TWEAK:+--tweak $TWEAK}
done; done; done
echo "end $(TZ=America/New_York date)"
