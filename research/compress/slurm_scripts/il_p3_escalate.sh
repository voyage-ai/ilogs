#!/usr/bin/env bash
# Usage: il_p3_escalate.sh JOBID DEADLINE_EPOCH
# If JOBID is still PENDING at the deadline, move it to P3, but only when the user's P3 cap (p3_qos, 8 nodes) has room for it:
# moving into a full cap would make it wait longer than at P4. Requested by the user on 2026-12-03 (P3 after 2 h pending).
J=$1; DL=$2
while [ "$(date +%s)" -lt "$DL" ] && [ "$(squeue -h -j $J -o %T)" = PENDING ]; do sleep 60; done
TZ=America/New_York date
S=$(squeue -h -j $J -o %T); echo "job $J state=${S:-gone}"
[ "$S" = PENDING ] || exit 0
N=$(squeue -h -j $J -o %D); USED=$(squeue -u $USER -h -t R -p P3 -o %D | awk '{s+=$1} END{print s+0}')
if [ $((8 - USED)) -ge "$N" ]; then scontrol update JobId=$J Partition=P3 && echo "moved to P3 (P3 in use: $USED/8)";
else echo "NOT moved: P3 cap has $((8 - USED)) free nodes, job needs $N; P4 est start $(TZ=America/New_York squeue -h -j $J -o %S)"; fi
