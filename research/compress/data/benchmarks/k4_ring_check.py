"""K4 keys on windowed (ring-cache) layers (v17.5, 2026-12-11): ilogs/engine/intv3.py against the CPU spec
(ilogs/engine/intv3_ref.py, IntV3(k4=layers)) on the token rows of an int-v3 test vector.

The reference runs on cpu (short rows) and cuda (every row; the same integer program); the engine prefills in calls of
`chunk` positions (zip tiles, qt 16: the RECOMP kernel) with ring caches of `ring_rows`, then decodes the tail in calls of
`dstep` positions (unzip tiles, qt 8). Rows (--rows): short (3 x 96), long (2,560: the 2,048 ring wraps once during prefill),
long_dec (2,560, the last 640 decoded: the wrap falls inside decode), wrap (8,192: many wraps), wrap_d8 (8,192, the last 512
decoded 8 at a time), wrap_1024 (8,192 in calls of 1,024 with 1,024 ring rows). Every row's logits and bounds hashes must
equal the reference's. Also checks the K8 path: IntV3(k4=[]) must reproduce the vector's own hashes.

    python data/benchmarks/k4_ring_check.py --vec data/agent_logs/results/v11/int_v3_v24w_test_vector.json --k4 3,10 \
        --out data/benchmarks/results/v14_int/k4_ring_check_v24w.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.engine.qwen3 import ring_sizes  # noqa: E402
from ilogs.engine.intv2 import tiles_for  # noqa: E402
from ilogs.engine.intv3 import IntV3Fast  # noqa: E402
from ilogs.engine.intv2_ref import sha  # noqa: E402
from ilogs.engine.intv3_ref import IntV3  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--vec", default=str(ROOT / "data/agent_logs/results/v11/int_v3_v24w_test_vector.json"))
ap.add_argument("--model", default=None, help="int file (default: the vector's)")
ap.add_argument("--k4", default="3,10", help="stored layers with K4 keys ('' = none, 'true' = the unwindowed layers)")
ap.add_argument("--rows", default="short,long,long_dec,wrap,wrap_d8,wrap_1024")
ap.add_argument("--out", required=True)
a = ap.parse_args()
V = json.load(open(a.vec))
MODEL = a.model or V["model"]
K4 = True if a.k4 == "true" else [int(i) for i in a.k4.split(",") if i]
# name: (vector row, prefill chunk, decoded positions (None: half), ring rows, decode step)
SHAPES = dict(short=("short", 16, None, 0, 1), long=("long", 256, 64, 256, 1), long_dec=("long", 256, 640, 256, 1),
              wrap=("wrap", 256, 64, 256, 1), wrap_d8=("wrap", 256, 512, 256, 8), wrap_1024=("wrap", 1024, 64, 1024, 1))
res = dict(model=MODEL, vector=Path(a.vec).name, k4=K4, rows={})
t00 = time.time()

refs = {}
for dev in ("cpu", "cuda"):
    for k4 in ([], K4) if dev == "cuda" else (K4,):
        m = IntV3(MODEL, dev, k4=k4)
        if k4:
            res["k4_layers"] = m.k4_layers
        for row in dict.fromkeys(SHAPES[r][0] for r in a.rows.split(",")):
            if dev == "cpu" and row != "short":
                continue
            toks = torch.tensor(V[row]["tokens"], device=dev)
            t0 = time.time()
            x = m.forward(toks)
            lg = m.logits(x.reshape(-1, 1024))
            lo, hi = m.bounds(lg, torch.roll(toks, -1, 1).reshape(-1))
            h = dict(logits=sha(lg, "<i4"), bounds=sha(torch.stack([lo, hi])))
            if not k4:  # K8 path of the edited spec: the vector's hashes
                vr = V[row].get("cuda") or V[row]["cpu"]
                res[f"k8_ref_{row}_matches_vector"] = h["logits"] == vr["logits"] and h["bounds"] == vr["bounds"]
                print("K8 ref", row, res[f"k8_ref_{row}_matches_vector"], round(time.time() - t0), "s", flush=True)
            else:
                refs[(dev, row)] = h
                res[f"k4_ref_{row}_logits_differ_from_k8"] = h["logits"] != (V[row].get("cuda") or V[row]["cpu"])["logits"]
                print("K4 ref", dev, row, h["logits"][:12], round(time.time() - t0), "s", flush=True)
        del m
        torch.cuda.empty_cache()
if ("cpu", "short") in refs:
    res["k4_ref_cpu_cuda_agree"] = refs[("cpu", "short")] == refs[("cuda", "short")]


def run(name):
    row, chunk, dec, ring_rows, dstep = SHAPES[name]
    ref = refs[("cuda", row)]
    toks = torch.tensor(V[row]["tokens"], device="cuda")
    B, T = toks.shape
    dec = T // 2 if dec is None else dec
    decode_from = T - dec
    m0 = IntV3Fast(MODEL, 1, 8)
    win = [w[0] if w else 0 for w in m0.win]
    del m0
    rings = ring_sizes(win, ring_rows, T + 8) if ring_rows else None
    m = IntV3Fast(MODEL, B, T + 8, ring=rings, k4=K4)
    X = torch.zeros(B, T, 1024, dtype=torch.int64, device="cuda")
    for s in range(0, decode_from, chunk):
        n = min(chunk, decode_from - s)
        rs, rp, tl_ = tiles_for(list(range(B)), [s] * B, [n] * B, 16)
        X[:, s:s + n] = m.forward_rows(toks[:, s:s + n].reshape(-1), rs, rp, tl_, 16).view(B, n, -1)
    for t in range(decode_from, T, dstep):
        n = min(dstep, T - t)
        rs, rp, tl_ = tiles_for(list(range(B)), [t] * B, [n] * B, 8)
        X[:, t:t + n] = m.forward_rows(toks[:, t:t + n].reshape(-1), rs, rp, tl_, 8).view(B, n, -1)
    lg = m.head_logits(X.reshape(-1, 1024))
    lo, hi = m.bounds(lg.to(torch.int64), torch.roll(toks, -1, 1).reshape(-1))
    r = dict(row=row, rows=B, T=T, prefill_chunk=chunk, decoded=dec, decode_step=dstep, ring_rows=ring_rows,
             rings=[rings[i] if rings else 0 for i in m.k4_layers], k4_layers=m.k4_layers,
             k4_cache_bytes=[int(m.kc[i].numel() + m.km[i].numel() * 4 + m.ke[i].numel()) for i in m.k4_layers],
             logits=sha(lg, "<i4") == ref["logits"], bounds=sha(torch.stack([lo, hi])) == ref["bounds"])
    print(name, r, flush=True)
    del m
    torch.cuda.empty_cache()
    return r


for name in a.rows.split(","):
    res["rows"][name] = run(name)
res["all_exact"] = all(r["logits"] and r["bounds"] for r in res["rows"].values()) and res.get("k4_ref_cpu_cuda_agree", True) \
    and all(v for k, v in res.items() if k.startswith("k8_ref_"))
res["seconds"] = round(time.time() - t00)
print("all exact:", res["all_exact"], flush=True)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
json.dump(res, open(a.out, "w"), indent=1)
