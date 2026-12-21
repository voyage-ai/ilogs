#!/bin/bash
# K4 keys on windowed layers (v17.5): exactness of engine_intv3 vs intv3_ref (k4_ring_check.py), plus the old checks
# (K8 v24w vector, v15 K4-on-global vector) written to /data20 scratch.
set -x
cd /data/chandan.singh/misc/ilogs/research/compress
R=data/benchmarks/results/v14_int
O=/data20/chandan.singh/runs/k4ring
/data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/k4_ring_check.py --k4 3,10 --out $R/k4_ring_check_v24w.json
/data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/intv3_check.py --vec data/agent_logs/results/v11/int_v3_v24w_test_vector.json --out $O/intv3_check_v24w_k8.json
/data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/intv3_check.py --k4 --out $O/intv4_k4_check_global.json
/data/chandan.singh/misc/ilogs/.venv/bin/python - <<'PY'
import json, torch
from ilogs.engine.intv3_ref import IntV3
from ilogs.engine.intv2_ref import sha
V = json.load(open("data/agent_logs/results/v11/int_v4_k4_test_vector.json"))
m = IntV3(V["model"], "cuda", k4=True)
for row in ("short", "long"):
    t = torch.tensor(V[row]["tokens"], device="cuda")
    lg = m.logits(m.forward(t).reshape(-1, 1024))
    lo, hi = m.bounds(lg, torch.roll(t, -1, 1).reshape(-1))
    ref = V[row].get("cuda") or V[row]["cpu"]
    print("spec IntV3(k4=True) vs v15 K4 draft vector", row, m.k4_layers, sha(lg, "<i4") == ref["logits"], sha(torch.stack([lo, hi])) == ref["bounds"], flush=True)
PY
