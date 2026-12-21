"""Timing mock-up (coordinator question 2026-12-12): 4-bit V on the long-window decode attention of layers 3 / 10 (_iattn, W 512 /
1024, 4 KV heads per launch as the head_windows path), fake data. V4=1 loads half the V bytes (two nibbles per byte) and unpacks
them in pass 2; its integers are not the model's (timing only). Shapes of one steady v19.7 unzip step: 2,449 one-slot tiles,
gate-like rows per tile, ring caches, positions across an 8K segment. CUDA graph of 20 calls, median of 15 replays.
Writes data/benchmarks/results/fk/v4_attn_mock.json. Run: .venv/bin/python data/benchmarks/v4_attn_mock.py"""
import json, os, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import ilogs.engine.int_attn as IA  # noqa: E402
from ilogs.engine.qwen3 import ring_sizes  # noqa: E402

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
res = dict(job=os.environ.get("SLURM_JOB_ID"), cases=[])
for W, heads in ((512, [3, 5, 6, 7]), (1024, [4, 5, 6, 7])):
    torch.manual_seed(W)
    ring = ring_sizes([W], 256, MAXLEN)[0]
    kc = torch.randint(-127, 128, (S + 1, 64 + ring, NKV, D), dtype=torch.int8, device="cuda")
    vc = torch.randint_like(kc, -127, 128)
    vc4 = vc[..., :D // 2].contiguous()
    n = torch.multinomial(hist, S, replacement=True).to(torch.int32)
    p0 = torch.randint(0, 8192 - 8, (S,), dtype=torch.int32)
    row0 = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.int32), n[:-1]]), 0).to(torch.int32)
    tiles = torch.stack([torch.randperm(S, dtype=torch.int32), row0, n, p0]).cuda()
    M = int(n.sum())
    q8 = torch.randint(-20, 21, (M, NH, D), dtype=torch.int8, device="cuda")
    qe = torch.randint(0, 4, (M, NH), dtype=torch.int32, device="cuda")
    hs = torch.tensor(heads, dtype=torch.int32, device="cuda")
    ev = torch.randint(0, 3, (NH * D,), dtype=torch.int32, device="cuda")
    o = torch.zeros(M, NH * D, dtype=torch.int8, device="cuda")
    scr = torch.empty(S * 4 * QT * G * (triton_l := ((64 + ring + 63) // 64) * 64), dtype=torch.int32, device="cuda")
    tab = torch.zeros(1, dtype=torch.int32, device="cuda")
    f = lambda v, v4: IA.iattn(q8, q8, kc, v, tiles, tab, SH, OSH, G, QT, W=W, nsink=4, ring=ring, poly=POLY, qe=qe, scratch=scr,  # noqa: E731
                               oreq=(o, ev, 3), heads=hs, out=o, v4=v4)
    b = gtime(lambda: f(vc, 0)); m = gtime(lambda: f(vc4, 1))
    r = dict(W=W, rows=M, base_ms=b, v4_ms=m, gain=round(1 - m / b, 3))
    print(json.dumps(r), flush=True); res["cases"].append(r)
    del kc, vc, vc4; torch.cuda.empty_cache()
(ROOT / "data/benchmarks/results/fk/v4_attn_mock.json").write_text(json.dumps(res, indent=1) + "\n")
