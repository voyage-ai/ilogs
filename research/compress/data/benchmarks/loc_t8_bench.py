"""ILOGS_IATT_LOC_T8 microbench (unzip step work 2026-12-12): ilogs.engine.int_attn.iattn_loc with the transposed small-tile kernel
(_iattn_loc_t for tiles of <= LOC_TN rows, _iattn_loc for the rest) against the default single kernel, on the shapes of one steady
v19.7 unzip step at full batch: 2,449 one-slot tiles, rows per tile from a gate-like histogram (mostly 1), ring caches of the
windows 53 / 117 (all 8 KV heads) and 245 (4 KV heads, head_windows launch), random K / V / q, OREQ on and off. Exactness:
torch.equal against the default. Times: CUDA graph of 20 calls, median of 15 replays.
Writes data/benchmarks/results/fk/loc_t8_bench.json. Run: .venv/bin/python data/benchmarks/loc_t8_bench.py"""
import json, os, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("AB_CODE", str(ROOT)))
import ilogs.engine.int_attn as IA  # noqa: E402
from ilogs.engine.qwen3 import ring_sizes  # noqa: E402

OUT = ROOT / "data/benchmarks/results/fk/loc_t8_bench.json"
POLY = (22671, 7610, 1327)
S, NKV, NH, D, G, QT, SH, OSH = 2449, 8, 16, 128, 2, 8, 6, 16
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
res = dict(job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"), hist=hist.tolist(), cases=[])
for W, heads in ((53, None), (117, None), (245, [0, 1, 2, 4])):
    torch.manual_seed(W)
    ring = ring_sizes([W], 256, MAXLEN)[0]
    kc = torch.randint(-127, 128, (S + 1, 64 + ring, NKV, D), dtype=torch.int8, device="cuda")
    vc = torch.randint_like(kc, -127, 128)
    n = torch.multinomial(hist, S, replacement=True).to(torch.int32)
    p0 = torch.randint(0, 8192 - 8, (S,), dtype=torch.int32)
    p0[:64] = torch.arange(64, dtype=torch.int32)  # some tiles at the segment start (window not yet full, sinks inside)
    row0 = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.int32), n[:-1]]), 0).to(torch.int32)
    tiles = torch.stack([torch.randperm(S, dtype=torch.int32), row0, n, p0]).cuda()
    M = int(n.sum())
    q8 = torch.randint(-20, 21, (M, NH, D), dtype=torch.int8, device="cuda")
    qe = torch.randint(0, 4, (M, NH), dtype=torch.int32, device="cuda")
    hs = torch.tensor(heads, dtype=torch.int32, device="cuda") if heads else None
    ev = torch.randint(0, 3, (NH * D,), dtype=torch.int32, device="cuda")
    for oreq in (False, True):
        def run(t8, tn=4, tw=2, vt=0):
            IA.LOC_T8, IA.LOC_TN, IA.LOC_TW, IA.LOC_TVT, IA.LOC_TKB = t8, tn, tw, vt, 256
            o = torch.zeros(M, NH * D, dtype=torch.int8 if oreq else torch.int32, device="cuda")
            orq = (o, ev, 3) if oreq else None
            f = lambda: IA.iattn_loc(q8, kc, vc, tiles, SH, OSH, G, QT, W, 4, ring, POLY, qe, oreq=orq, heads=hs, out=None if oreq else o)  # noqa: E731
            f(); torch.cuda.synchronize()
            return o.clone(), gtime(f)
        ref, t0 = run(0)
        r = dict(W=W, heads=heads, oreq=oreq, rows=M, base_ms=t0)
        for tn, tw, vt in ((4, 2, 0), (4, 2, 1), (4, 4, 1), (2, 2, 1), (1, 2, 0), (1, 2, 1), (1, 1, 1)):
            k_ = f"t8_n{tn}_w{tw}_vt{vt}"
            try:
                o, t1 = run(1, tn, tw, vt)
                r[k_] = dict(ms=t1, same=bool(torch.equal(o, ref)), gain=round(1 - t1 / t0, 3))
            except Exception as ex:  # noqa: BLE001
                r[k_] = dict(error=repr(ex)[:300])
        print(json.dumps(r), flush=True); res["cases"].append(r)
    del kc, vc; torch.cuda.empty_cache()
IA.LOC_T8 = 0
OUT.write_text(json.dumps(res, indent=1) + "\n")
