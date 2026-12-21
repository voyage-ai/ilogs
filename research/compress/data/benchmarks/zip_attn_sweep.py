"""Zip attention kernel sweep (ilogs/engine/int_attn.py _iattn, recompute path, int-v3 int8 q): time per segment of the
integer attention for every query-tile size (qt), warps, key block (BN) and pipeline stages, on one segment of L tokens of
synthetic int8 K/V (8 KV heads, 16 query heads, head dim 128), global (W 0) and windowed (W 1,024 + 4 sinks) layers. Every
configuration must give the same integers as the engine's current one (qt 16, 4 warps, BN 64, 3 stages). Zip spends about 63%
of its GPU time here (data/benchmarks/results/v15_gb/prof_*.json).
Writes data/benchmarks/results/v17_engine/zip_attn_sweep.json. Run: .venv/bin/python data/benchmarks/zip_attn_sweep.py"""
import itertools, json, math, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.engine.int_attn import iattn  # noqa: E402
from ilogs.engine.intv2_ref import POLY, OSH  # noqa: E402

D, NH, NKV = 128, 16, 8
G = NH // NKV
SH = 10
TAB = torch.tensor([min(4095, math.floor(4095 * math.exp(-i / 64))) for i in range(768)], dtype=torch.int32, device="cuda")


def tiles(L, qt):
    a = torch.arange(0, L, qt, dtype=torch.int32, device="cuda")
    return torch.stack([torch.zeros_like(a), a, torch.clamp(L - a, max=qt), a])


def timed(f, n=5):
    f(); torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); f(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    return sorted(ts)[n // 2]


def main():
    torch.manual_seed(0)
    out = []
    for L, W in ((16384, 0), (32768, 0), (16384, 1024)):
        q = torch.randint(-127, 128, (L, NH, D), dtype=torch.int8, device="cuda")
        qe = torch.randint(0, 4, (L, NH), dtype=torch.int32, device="cuda")
        kc = torch.randint(-127, 128, (1, L, NKV, D), dtype=torch.int8, device="cuda")
        vc = torch.randint(-127, 128, (1, L, NKV, D), dtype=torch.int8, device="cuda")
        run = lambda qt, w, bn, st: iattn(q, q, kc, vc, tiles(L, qt), TAB, SH, OSH, G, qt, W=W, nsink=4, BN=bn, warps=w, stages=st,  # noqa: E731
                                          poly=POLY, recomp=1, qe=qe)
        ref = run(16, 4, 64, 3)
        t0 = timed(lambda: run(16, 4, 64, 3))
        for qt, w, bn, st in itertools.product((8, 16, 32, 64), (4, 8), (32, 64, 128), (2, 3, 4)):
            try:
                o = run(qt, w, bn, st)
                same = bool(torch.equal(o, ref))
                t = timed(lambda: run(qt, w, bn, st))
            except Exception as e:  # out of shared memory or registers
                out.append(dict(L=L, W=W, qt=qt, warps=w, BN=bn, stages=st, error=str(e)[:120])); continue
            out.append(dict(L=L, W=W, qt=qt, warps=w, BN=bn, stages=st, ms=round(t, 3), speedup=round(t0 / t, 3), exact=same))
            print(out[-1], flush=True)
        best = max((r for r in out if r["L"] == L and r["W"] == W and r.get("exact")), key=lambda r: r["speedup"])
        print("BEST", L, W, "ref ms", round(t0, 3), best, flush=True)
    p = ROOT / "data/benchmarks/results/v17_engine/zip_attn_sweep.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
