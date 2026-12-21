"""Integer decode attention (ilogs/engine/int_attn.py, int-v3 int8 q path) against the H100's bandwidth: microseconds per
call and effective GB/s (K + V bytes of the visible keys; the score scratch is extra traffic) at unzip shapes: T tiles of
one slot each (spec 3: 4 rows), global layers at contexts 4K / 16K and a windowed layer (W 1,024 + 4 sinks) at 8K.
Variants (all must give the same integers): BN, warps, stages, recompute (no scratch), split-K chunk.
Writes data/benchmarks/results/v17_engine/iattn_roofline.json."""
import json, sys, os
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("AB_CODE", str(ROOT))); sys.path.insert(1, str(ROOT)); sys.path.insert(2, str(ROOT / "data/benchmarks"))
from ilogs.engine.int_attn import iattn, iattn_split  # noqa: E402
from iattn_check import tiles, timed, TAB, SH, OSH, G, NH, NKV, D  # noqa: E402
POLY = (22671, 7610, 1327)
res = []
for name, T, P0, W in (("global 247 @4K", 247, 4092, 0), ("global 175 @16K", 175, 16380, 0), ("global 64 @16K", 64, 16380, 0),
                       ("windowed 247 @8K", 247, 8188, 1024)):
    C, qt = 4, 8
    L = P0 + C + 64
    kc = torch.randint(-127, 128, (T, L, NKV, D), dtype=torch.int8, device="cuda"); vc = torch.randint_like(kc, -127, 128)
    M = T * C
    q8 = torch.randint(-127, 128, (M, NH, D), dtype=torch.int8, device="cuda")
    qe = torch.randint(0, 4, (M, NH), dtype=torch.int32, device="cuda")
    tl_ = tiles(range(T), [P0] * T, [C] * T, qt)
    vis = (min(P0 + C, W + 4) if W else P0 + C)
    gb = T * vis * NKV * D * 2 / 1e9
    kw = dict(W=W, nsink=4, poly=POLY, qe=qe)
    ref = iattn(q8, q8, kc, vc, tl_, TAB, SH, OSH, G, qt, **kw)
    for v in ({}, dict(warps=8), dict(stages=2), dict(stages=4), dict(BN=128), dict(BN=128, warps=8), dict(recomp=1), dict(recomp=1, warps=8)):
        try:
            o = iattn(q8, q8, kc, vc, tl_, TAB, SH, OSH, G, qt, **kw, **v)
            t = timed(lambda: iattn(q8, q8, kc, vc, tl_, TAB, SH, OSH, G, qt, **kw, **v))
            r = dict(case=name, variant=str(v or "base"), us=round(t * 1e3), gbs=round(gb / (t / 1e3)), same=bool(torch.equal(o, ref)))
        except Exception as e:  # noqa: BLE001
            r = dict(case=name, variant=str(v), error=str(e)[:120])
        print(r, flush=True); res.append(r)
    if not W:
        for CH in (8, 16, 32):
            o = iattn_split(q8, q8, kc, vc, tl_, SH, OSH, G, qt, POLY, CH=CH, qe=qe)
            t = timed(lambda: iattn_split(q8, q8, kc, vc, tl_, SH, OSH, G, qt, POLY, CH=CH, qe=qe))
            r = dict(case=name, variant=f"split CH{CH}", us=round(t * 1e3), gbs=round(gb / (t / 1e3)), same=bool(torch.equal(o, ref)))
            print(r, flush=True); res.append(r)
    del kc, vc; torch.cuda.empty_cache()
out = ROOT / "data/benchmarks/results/v17_engine"; out.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out / "iattn_roofline.json", "w"), indent=1)
