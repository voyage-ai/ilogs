#!/bin/bash
# Pruned-model per-GB bench (report 01b, 2026-12-12), one H100: ilogs-gpu-v20-p13-cand / -p12-cand (v19.10 with the 13- and
# 12-layer heals) against an ilogs-gpu-v19.10 control in the same job, at segment $SEG, from a snapshot of git HEAD's ilogs/
# (C extensions built in the snapshot). Sets: Table 1's t1_enwik8 / t1_pairlogs and the 64 MB rate sets
# (data/benchmarks/gb_archive_bench.py, GB_FMT0=1, 64 48/128/mk --no-base); the rate sets again in reverse order (time noise).
# MODE=smoke: t1_pairlogs twice per candidate (round trip + same sha over 2 zips); exits 1 on a failure.
# MODE=nmix: the same bench for ilogs-gpu-v19.11 (control) and the -nmix candidates, P13 t1_pairlogs zipped twice (same sha), and at
# 4K rate_pairlogs at 128 MB too (tagged "[t128-<v>]": at 64 MB / 4K the pruned models leave little or no steady phase).
# MODE=r2: round 2. CANDS (space-separated versions) against ilogs-gpu-v19.11 (control, as shipped); each candidate's t1_pairlogs
# zipped twice first (warm-up; exact round trip + same sha printed as SMOKE); at 4K also 128 MB PairLogs runs ("[t128-<v>]").
# sbatch -J il01b-prn-sSEG -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=240G --time=.. --exclude=.. \
#   -o slurm_scripts/slurm_logs/%x_%j.out --export=ALL,SEG=8192,MODE=bench slurm_scripts/il01b_prn_gb.sh
set -eu
cd /data/chandan.singh/misc/ilogs/research/compress
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
SNAP=$($PY -c "import sys;sys.path.insert(0,'data/benchmarks');import ab;print(ab.snapshot('prn_'+__import__('os').environ.get('SLURM_JOB_ID','x')))" | tail -1)
[ -d "$SNAP" ] || exit 1
R=/data/chandan.singh/misc/ilogs; rm -rf $SNAP/ilogs $SNAP/ilogs_research; git -C $R archive HEAD ilogs | tar -x -C $SNAP; git -C $R archive HEAD:research/compress ilogs_research | tar -x -C $SNAP
for f in ilogs/*.so ilogs/cpu/invariant/*.so; do cp -p /data/chandan.singh/misc/ilogs/$f $SNAP/$f 2>/dev/null || true; done
cd $SNAP
rm -f setup.py pyproject.toml; cp /data/chandan.singh/misc/ilogs/setup.py /data/chandan.singh/misc/ilogs/pyproject.toml . ; $PY setup.py build_ext --inplace > build_ext.log 2>&1 || (tail build_ext.log; exit 1)
cat SNAPSHOT; git -C /data/chandan.singh/misc/ilogs rev-parse HEAD
export PYTHONPATH=$PWD HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
       TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID \
       GB_FMT0=1 GB_SEGMENT=$SEG
B=data/benchmarks/gb_archive_bench.py
run() { GB_VERSION=$1 $PY $B $2 64 ${ARM:-48/128/mk} --no-base 2>&1 | grep -E '^\{|Error|error' | cut -c1-300; }
P13=ilogs-gpu-v20-p13-cand; P12=ilogs-gpu-v20-p12-cand; C=ilogs-gpu-v19.10
echo "start $(TZ=America/New_York date) on $(hostname) SEG=$SEG MODE=$MODE"
if [ "$MODE" = smoke ]; then
  out=$(for v in $P13 $P12; do for i in 1 2; do run $v t1_pairlogs; done; done); echo "$out"
  $PY - "$out" <<'EOF'
import re, sys  # rows are cut to 300 chars: read the leading fields only
rows = [dict(ratio=float(re.search(r'"ratio": ([0-9.]+)', l)[1]), roundtrip='"roundtrip": true' in l, sha=re.search(r'"sha": "(\w+)"', l)[1])
        for l in sys.argv[1].splitlines() if l.startswith("{")]
ok = len(rows) == 4 and all(r["roundtrip"] for r in rows) and rows[0]["sha"] == rows[1]["sha"] and rows[2]["sha"] == rows[3]["sha"]
print("SMOKE", "OK" if ok else "FAIL", [(r["ratio"], r["sha"], r["roundtrip"]) for r in rows])
sys.exit(0 if ok else 1)
EOF
elif [ "$MODE" = nmix ]; then
  C=ilogs-gpu-v19.11; P13=ilogs-gpu-v20-p13-nmix-cand; P12=ilogs-gpu-v20-p12-nmix-cand
  run $P13 t1_pairlogs  # warm-up + determinism pair with the next one
  for s in t1_enwik8 t1_pairlogs rate_pairlogs rate_enwik8; do run $C $s; run $P13 $s; run $P12 $s; done
  for s in rate_pairlogs rate_enwik8; do run $P12 $s; run $P13 $s; run $C $s; done
  if [ "$SEG" = 4096 ]; then
    for v in $C $P13 $P12; do (export GB_VERSION=$v GB_TAG=t128-${v#ilogs-gpu-}; $PY $B rate_pairlogs 128 48/128/mk --no-base 2>&1 | grep -E '^\{|Error' | cut -c1-300); done
  fi
elif [ "$MODE" = r2 ]; then
  C=${CTRL:-ilogs-gpu-v19.11}  # CTRL: another control version ("none": no control); HELD: held-out sets after the bench sets;
  # ARM: copy thresholds (default 48/128/mk; 64/192/mk for the no-pairs long-window model); NOREP=1: no second rate replicate
  [ "$C" = none ] && C=""
  for v in $CANDS; do
    out=$(run $v t1_pairlogs; run $v t1_pairlogs); echo "$out"
    echo "$out" | $PY -c "import re,sys; L=[l for l in sys.stdin if l.startswith('{')]; s=[re.search(r'\"sha\": \"(\w+)\"',l)[1] for l in L]; print('SMOKE', '$v', 'OK' if len(L)==2 and all('\"roundtrip\": true' in l for l in L) and s[0]==s[1] else 'FAIL', s)"
  done
  for s in t1_enwik8 t1_pairlogs rate_pairlogs rate_enwik8; do [ -n "$C" ] && run $C $s; for v in $CANDS; do run $v $s; done; done
  [ -z "${NOREP:-}" ] && for s in rate_pairlogs rate_enwik8; do for v in $CANDS; do run $v $s; done; run $C $s; done
  for s in ${HELD:-}; do run $C $s; for v in $CANDS; do run $v $s; done; done
  if [ "$SEG" = 4096 ]; then
    for v in $C $CANDS $C $CANDS; do (export GB_VERSION=$v GB_TAG=t128-${v#ilogs-gpu-}; $PY $B rate_pairlogs 128 48/128/mk --no-base 2>&1 | grep -E '^\{|Error' | cut -c1-300); done
  fi
else
  for s in t1_enwik8 t1_pairlogs rate_pairlogs rate_enwik8; do run $C $s; run $P13 $s; run $P12 $s; done
  for s in rate_pairlogs rate_enwik8; do run $P12 $s; run $P13 $s; run $C $s; done
fi
echo "end $(TZ=America/New_York date)"
