"""Tuning of the one-pass local attention kernel (ilogs/engine/int_attn.py _iattn_loc, ILOGS_IATT_LOC) at v17.6's unzip shapes
(same setup as iattn_tmask_check.py: 2,007 one-slot tiles, rows from the profiled step histogram, ring caches, int-v3 q,
polynomial P): median ms of 50 calls per (W, num_warps, KV heads per program HPP, rounding division DIVM: 0 int64, 1 float64 + correction, 2 none = timing probe, 3 float64 reciprocal per row),
the shipped _iattn as reference (and _iattn with ILOGS_IATT_DIV=3 also on W 1,024 / 2,048), and equality with it.
Writes data/benchmarks/results/attn/loc_tune.json. Run (1 GPU): .venv/bin/python data/benchmarks/iattn_loc_tune.py"""
import json, os, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("AB_CODE", str(ROOT))); sys.path.insert(1, str(ROOT)); sys.path.insert(2, str(ROOT / "data/benchmarks"))
import ilogs.engine.int_attn as IA  # noqa: E402
from ilogs.engine.qwen3 import ring_sizes  # noqa: E402
from iattn_check import timed  # noqa: E402

POLY = (22671, 7610, 1327)
S, NKV, NH, D, G, QT, SH, OSH = 2007, 8, 16, 128, 2, 8, 6, 16
MAXLEN = 4096 + 2 + 7
torch.manual_seed(0)
hist = torch.tensor([0, 1227, 329, 291, 2, 4, 1, 2, 151], dtype=torch.float)  # profiled PairLogs step (job 2675541)
res = []
for W in (64, 128, 32, 1024, 2048):
    ring = ring_sizes([W], 256, MAXLEN)[0]
    kc = torch.randint(-127, 128, (S + 1, 64 + ring, NKV, D), dtype=torch.int8, device="cuda")
    vc = torch.randint_like(kc, -127, 128)
    n = torch.multinomial(hist, S, replacement=True).to(torch.int32)
    p0 = torch.randint(0, 4096 - 8, (S,), dtype=torch.int32)
    row0 = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.int32), n[:-1]]), 0).to(torch.int32)
    tiles = torch.stack([torch.arange(S, dtype=torch.int32), row0, n, p0]).cuda()
    M = int(n.sum())
    q8 = torch.randint(-3, 4, (M, NH, D), dtype=torch.int8, device="cuda")
    qe = torch.randint(0, 4, (M, NH), dtype=torch.int32, device="cuda")
    tab = torch.zeros(1, dtype=torch.int32, device="cuda")
    ref = IA.iattn(q8, q8, kc, vc, tiles, tab, SH, OSH, G, QT, W=W, nsink=4, ring=ring, poly=POLY, qe=qe)
    t0 = timed(lambda: IA.iattn(q8, q8, kc, vc, tiles, tab, SH, OSH, G, QT, W=W, nsink=4, ring=ring, poly=POLY, qe=qe), n=50)
    r = dict(W=W, rows=M, ms_iattn=round(t0, 4))
    IA.DIVM = 3  # _iattn with the float64 reciprocal division
    o = IA.iattn(q8, q8, kc, vc, tiles, tab, SH, OSH, G, QT, W=W, nsink=4, ring=ring, poly=POLY, qe=qe)
    t = timed(lambda: IA.iattn(q8, q8, kc, vc, tiles, tab, SH, OSH, G, QT, W=W, nsink=4, ring=ring, poly=POLY, qe=qe), n=50)
    IA.DIVM = 0
    r["iattn_div3"] = dict(ms=round(t, 4), same=bool(torch.equal(o, ref)))
    if W + QT - 1 > 256:
        print(r, flush=True); res.append(r); del kc, vc; torch.cuda.empty_cache(); continue
    for w, dv, hp in ((4, 0, 1), (4, 3, 1), (8, 3, 1), (4, 2, 1), (4, 3, 2), (8, 3, 2), (4, 3, 4), (8, 3, 4)):
        o = IA.iattn_loc(q8, kc, vc, tiles, SH, OSH, G, QT, W, 4, ring, POLY, qe, warps=w, divm=dv, hpp=hp)
        t = timed(lambda: IA.iattn_loc(q8, kc, vc, tiles, SH, OSH, G, QT, W, 4, ring, POLY, qe, warps=w, divm=dv, hpp=hp), n=50)
        r[f"w{w}_div{dv}_h{hp}"] = dict(ms=round(t, 4), same=bool(torch.equal(o, ref)))
    print(r, flush=True); res.append(r)
    del kc, vc; torch.cuda.empty_cache()
o = ROOT / "data/benchmarks/results/attn/loc_tune.json"; o.write_text(json.dumps(res, indent=1) + "\n")
