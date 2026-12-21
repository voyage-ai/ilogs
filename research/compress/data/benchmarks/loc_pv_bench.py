"""ILOGS_IATT_LOC_PVF16 microbench (Fable follow-up, 2026-12-12): the one-pass local attention with fp16 PV MMAs (V in its natural
[keys, D] layout) against the int8 PV default, on (1) the unzip step shapes of fable_probes.py (2,449 one-slot tiles, gate-like rows
per tile, T8 on, OREQ on; W 53 / 117 / 245) and (2) zip shapes (256 tiles of 64 queries, programs of QS = 8, 4 warps). Also T8
warps 1 / 2 / 4 under PVF. Exactness: torch.equal against the default on random K / V / q and on an extreme case (K = 0, so every
visible key has P = 4095 and PH = PL = 63, V = -128 everywhere: the largest PV sums). Times: CUDA graph of 20 calls, median of 15.
Writes data/benchmarks/results/fk/loc_pv_bench.json. Run: .venv/bin/python data/benchmarks/loc_pv_bench.py"""
import json, os, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("AB_CODE", str(ROOT)))
import ilogs.engine.int_attn as IA  # noqa: E402
from ilogs.engine.qwen3 import ring_sizes  # noqa: E402

OUT = ROOT / "data/benchmarks/results/fk/loc_pv_bench.json"
POLY = (22671, 7610, 1327)
S, NKV, NH, D, G, QT, SH, OSH, NSINK = 2449, 8, 16, 128, 2, 8, 6, 16, 4
MAXLEN = 8192 + 2 + 7


def gtime(f, reps=20, n=15):
    f(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            f()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); g.replay(); torch.cuda.synchronize(); ts.append((time.perf_counter() - t) / reps * 1e3)
    return round(sorted(ts)[n // 2], 4)


hist = torch.tensor([0, 0.90, 0.03, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01])
res = dict(job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"), unzip=[], zip=[])
for W, heads in ((53, None), (117, None), (245, [0, 1, 2, 4])):
    torch.manual_seed(W)
    ring = ring_sizes([W], 256, MAXLEN)[0]
    kc = torch.randint(-127, 128, (S + 1, 64 + ring, NKV, D), dtype=torch.int8, device="cuda")
    vc = torch.randint_like(kc, -127, 128)
    hs = torch.tensor(heads, dtype=torch.int32, device="cuda") if heads else None
    ev = torch.randint(0, 3, (NH * D,), dtype=torch.int32, device="cuda")
    for mode in ("unzip", "zip"):
        if mode == "unzip":
            n = torch.multinomial(hist, S, replacement=True).to(torch.int32)
            p0 = torch.randint(0, 8192 - 8, (S,), dtype=torch.int32); p0[:64] = torch.arange(64, dtype=torch.int32)
            slots = torch.randperm(S, dtype=torch.int32); qt, kw = QT, {}
        else:
            T = 256; n = torch.full((T,), 64, dtype=torch.int32)
            p0 = (torch.randint(0, 8192 // 64, (T,)) * 64).to(torch.int32); p0[:4] = 0
            slots = torch.randperm(S, dtype=torch.int32)[:T]; qt, kw = 64, dict(warps=IA.LOC_ZIP_WARPS, qs=IA.LOC_ZIP_QS)
        row0 = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.int32), n[:-1]]), 0).to(torch.int32)
        tiles = torch.stack([slots, row0, n, p0]).cuda()
        M = int(n.sum())
        q8 = torch.randint(-20, 21, (M, NH, D), dtype=torch.int8, device="cuda")
        qe = torch.randint(0, 4, (M, NH), dtype=torch.int32, device="cuda")

        def run(pvf, tw=2, k_=kc, v_=vc):
            IA.LOC_PVF, IA.LOC_TW = pvf, tw
            o = torch.zeros(M, NH * D, dtype=torch.int8, device="cuda")
            o32 = torch.zeros(M, NH * D, dtype=torch.int32, device="cuda")
            f = lambda: IA.iattn_loc(q8, k_, v_, tiles, SH, OSH, G, qt, W, NSINK, ring, POLY, qe, oreq=(o, ev, 3), heads=hs, **kw)  # noqa: E731
            f()
            IA.iattn_loc(q8, k_, v_, tiles, SH, OSH, G, qt, W, NSINK, ring, POLY, qe, heads=hs, out=o32, **kw)  # int32 o (no OREQ) for the check
            torch.cuda.synchronize()
            return o.clone(), o32.clone(), gtime(f)
        r = dict(W=W, rows=M)
        a8, a32, r["base"] = run(0)
        for nm, pvf, tw in (("pvf", 1, 2), ("pvf_tw1", 1, 1), ("pvf_tw4", 1, 4)):
            if mode == "zip" and tw != 2:
                continue
            b8, b32, t = run(pvf, tw)
            r[nm] = dict(ms=t, same=bool(torch.equal(a8, b8) and torch.equal(a32, b32)), gain=round(1 - t / r["base"], 3))
        kz, vm = torch.zeros_like(kc), torch.full_like(vc, -128)  # extreme case
        _, e0, _ = run(0, 2, kz, vm); _, e1, _ = run(1, 2, kz, vm)
        r["extreme_same"] = bool(torch.equal(e0, e1)); r["extreme_absmax"] = int(e0.abs().max())
        IA.LOC_PVF, IA.LOC_TW = 0, 2
        print(mode, json.dumps(r), flush=True); res[mode].append(r)
        del kz, vm
    del kc, vc; torch.cuda.empty_cache()
OUT.write_text(json.dumps(res, indent=1) + "\n")
