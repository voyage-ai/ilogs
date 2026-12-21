#!/usr/bin/env bash
# Heal driver that resubmits on preemption (2026-12-11, v25k4). Run on the login node with the env of il02_v15_heal.sh
# (NAME, START, ... as for a plain launch), e.g.
#   nohup env <heal env> POST=slurm_scripts/il02_v25k4_post.sbatch bash slurm_scripts/il02_resubmit.sh \
#     > slurm_scripts/slurm_logs/il02-glob-v25k4-driver.out 2>&1 &
# Submits the heal (cache + train job), then polls the train job every 2 min. PREEMPTED / NODE_FAIL / REQUEUE_* / BOOT_FAIL
# or a job that ends without $R/$NAME/merged: resubmit the train job only (SKIP_CACHE=1; train.py resumes from lora_last.pt).
# FAILED / OUT_OF_MEMORY count as failures (MAX_FAIL, default 2, then the driver stops). When $R/$NAME/merged exists:
# sbatch $POST (if set) and exit. Times in ET.
set -uo pipefail
cd /data/chandan.singh/misc/ilogs/research/compress
R=/data20/chandan.singh/runs/lp03_ft
OUT=$R/$NAME
now() { TZ=America/New_York date '+%F %T %Z'; }
J=$(bash slurm_scripts/il02_v15_heal.sh | tail -1)
echo "$(now) submitted train job $J"
fails=0; subs=1
while true; do
    sleep 120
    if [ -d "$OUT/merged" ] && [ -f "$OUT/merged/config.json" ] && grep -q '"event": "done"' "$OUT/log.jsonl" 2>/dev/null; then
        echo "$(now) $OUT/merged done (job $J, $subs submission(s))"
        [ -n "${POST:-}" ] && echo "$(now) post job $(MERGED=$OUT/merged sbatch --parsable $POST)"
        exit 0
    fi
    st=$(sacct -j "$J" -X -n -o State%30 2>/dev/null | head -1 | awk '{print $1}')
    case "$st" in
        PENDING|RUNNING|REQUEUED|CONFIGURING|COMPLETING|RESIZING|SUSPENDED|"") continue ;;
        COMPLETED) [ "${seen_done:-}" = "$J" ] || { seen_done=$J; continue; }; echo "$(now) job $J COMPLETED without a final merge" ;;  # one more poll (NFS lag)
        FAILED|OUT_OF_MEMORY)
            fails=$((fails + 1)); echo "$(now) job $J $st (failure $fails)"
            [ "$fails" -ge "${MAX_FAIL:-2}" ] && { echo "$(now) giving up"; exit 1; } ;;
        *) echo "$(now) job $J $st" ;;
    esac
    J=$(SKIP_CACHE=1 bash slurm_scripts/il02_v15_heal.sh | tail -1); subs=$((subs + 1))
    echo "$(now) resubmitted: train job $J"
done
