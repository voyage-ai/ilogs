"""ILOGS_IATT_TMASK and ILOGS_IATT_LOC (one-pass local layers, _iattn_loc) (ilogs/engine/int_attn.py _iattn TMASK=1: loads only keys visible to some row of the tile): the same integers
as the shipped kernel, and its time, at v17.6's unzip shapes. One tile per slot (2,007 slots), ragged rows n = 1 + d (d drawn as in
the gated steps: P(n) from the profiled tiles of data/benchmarks/results/attn/layer_rate_pairlogs.json when present, else 50%
n = 1), first positions uniform in [0, 4,088], int-v3 int8 q (qe 0-3), int8 K/V ring caches as the engine builds them
(ring_sizes(windows, 256, 4,105)), polynomial P. Per window W in 64, 128, 1,024, 2,048 (and 32, 256, 512 for cut probes):
outputs equal to the shipped kernel (torch.equal) and median ms of 20 calls: base, TMASK, LOC (W + 7 <= 256).
Writes data/benchmarks/results/attn/tmask_check.json. Run (1 GPU): .venv/bin/python data/benchmarks/iattn_tmask_check.py"""
import json, os, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("AB_CODE", str(ROOT))); sys.path.insert(1, str(ROOT)); sys.path.insert(2, str(ROOT / "data/benchmarks"))
import ilogs.engine.int_attn as IA  # noqa: E402
from ilogs.engine.qwen3 import ring_sizes, BN_ATT  # noqa: E402
from iattn_check import timed  # noqa: E402

POLY = (22671, 7610, 1327)
S, NKV, NH, D, G, QT, SH, OSH = 2007, 8, 16, 128, 2, 8, 6, 16
MAXLEN = 4096 + 2 + 7
torch.manual_seed(0)
pf = ROOT / "data/benchmarks/results/attn/layer_rate_pairlogs.json"
hist = None
if pf.exists():
    h = json.loads(pf.read_text())["tiles"]
    if h:
        hist = torch.tensor(h[0]["rows_hist"], dtype=torch.float)
        hist[0] = 0
if hist is None:
    hist = torch.tensor([0, 0.5] + [0.5 / 7] * 7)
res = dict(slots=S, rows_hist=hist.tolist(), cases=[])
for W in (64, 128, 1024, 2048, 32, 256, 512):
    ring = ring_sizes([W], 256, MAXLEN)[0]
    L = BN_ATT + ring if ring else MAXLEN
    kc = torch.randint(-127, 128, (S + 1, L, NKV, D), dtype=torch.int8, device="cuda")
    vc = torch.randint_like(kc, -127, 128)
    n = torch.multinomial(hist, S, replacement=True).to(torch.int32)
    p0 = torch.randint(0, 4096 - 8, (S,), dtype=torch.int32)
    row0 = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.int32), n[:-1]]), 0).to(torch.int32)
    tiles = torch.stack([torch.arange(S, dtype=torch.int32), row0, n, p0]).cuda()
    M = int(n.sum())
    q8 = torch.randint(-127, 128, (M, NH, D), dtype=torch.int8, device="cuda")
    qe = torch.randint(0, 4, (M, NH), dtype=torch.int32, device="cuda")
    kw = dict(W=W, nsink=4, ring=ring, poly=POLY, qe=qe)
    tab = torch.zeros(1, dtype=torch.int32, device="cuda")
    out = {}
    for name, tm, loc in (("base", 0, 0), ("tmask", 1, 0), ("loc", 0, 1)):
        if loc and W + QT - 1 > 256:
            continue
        IA.TMASK, IA.LOC = tm, loc
        o = IA.iattn(q8, q8, kc, vc, tiles, tab, SH, OSH, G, QT, **kw)
        t = timed(lambda: IA.iattn(q8, q8, kc, vc, tiles, tab, SH, OSH, G, QT, **kw))
        out[name] = (o, t)
    # exactness with spread P too: small q (scores within a few e-steps of the max on many keys)
    qs = torch.randint(-3, 4, (M, NH, D), dtype=torch.int8, device="cuda")
    small = {}
    for name, tm, loc in (("base", 0, 0), ("tmask", 1, 0), ("loc", 0, 1)):
        if name in out:
            IA.TMASK, IA.LOC = tm, loc
            small[name] = IA.iattn(qs, qs, kc, vc, tiles, tab, SH, OSH, G, QT, **kw)
    IA.TMASK, IA.LOC = 0, 0
    b = out["base"]
    r = dict(W=W, ring=ring, rows=M, ms_base=round(b[1], 4), nonzero=bool(b[0].abs().sum() > 0))
    for name, (o, t) in out.items():
        if name != "base":
            r[f"ms_{name}"] = round(t, 4); r[f"{name}_change_pct"] = round(100 * (t / b[1] - 1), 1)
            r[f"{name}_same"] = bool(torch.equal(o, b[0])) and bool(torch.equal(small[name], small["base"]))
    print(r, flush=True); res["cases"].append(r)
    del kc, vc; torch.cuda.empty_cache()
o = ROOT / "data/benchmarks/results/attn/tmask_check.json"; o.parent.mkdir(parents=True, exist_ok=True)
o.write_text(json.dumps(res, indent=1) + "\n")
