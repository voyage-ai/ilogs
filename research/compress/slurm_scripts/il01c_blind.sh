#!/bin/bash
# 01c Sec. 6.1 blind transfer test: fresh (never-trained researcharena sessions, data/agent_logs/blind_select.py) vs familiar
# (PairLogs: rate_<agent> = the agent's sessions up to 24 MiB, t1_<agent> = its PairLogsLong 1 MB files) cohorts, per agent,
# for v19.9, the reference v18.11-no-gains and v19, all at 8K, each archive in a fresh process; version order alternates per set.
# Frozen code: /data20/chandan.singh/runs/ab_snap/c01c_20261212_223205 (ilogs at b09e1b2).
cd /data20/chandan.singh/runs/ab_snap/c01c_20261212_223205
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
export GB_FMT0=1 GB_TAG=01c GB_SEGMENT=8192 GB_RSHA=1
V=(ilogs-gpu-v19.9 ilogs-gpu-v18.11-no-gains ilogs-gpu-v19)
k=0
for S in fresh_claudecode rate_claudecode fresh_codex rate_codex fresh_opencode rate_opencode t1_claudecode t1_codex t1_opencode; do
  if [ $((k % 2)) -eq 0 ]; then O="0 1 2"; else O="2 1 0"; fi; k=$((k + 1))
  for i in $O; do GB_VERSION=${V[$i]} $PY data/benchmarks/gb_archive_bench.py $S 24 48/128/mk --no-base; done
done
