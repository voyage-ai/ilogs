"""Timing-only probes from the Fable review (2026-12-12), microbench part, on one H100. Wrong integers are allowed.

PROBE B (local attention roofline): ilogs.engine.int_attn.iattn_loc as the v19.9 unzip step runs it (LOC_T8 on, OREQ on, ring caches)
on the shapes of one steady full-batch step: 2,449 one-slot tiles, rows per tile from the gate-like histogram of loc_t8_bench.py
(90% one row), windows 53 / 117 (8 KV heads) and 245 (head_windows launch, 4 KV heads), random K / V / q. Arms:
  base   engine kernels;
  alias  every tile's slot set to 0 (all tiles read one slot's ring: K / V stay in L2);
  nov    V loads masked off (ILOGS_IATT_LOC_NOV=1 path, LOC_NOV);
  alias+nov.
KV bytes = sum over tiles of visible keys (window + sinks) x KV heads x 128 x 2 (K and V), so GB/s = bytes / base time.
PROBE D: the int64 final residual (x.to(int64) + y.to(int64)).clamp(-SATV, SATV) of IntV3Fast.forward_rows at the zip call
(16,384 rows) and at the unzip step's rows, x int32, y int64 (RES64), 1,024 columns.
Times: CUDA graph of 20 calls, median of 15 replays. Writes data/benchmarks/results/fk/fable_probes.json.
Run: .venv/bin/python data/benchmarks/fable_probes.py [UNZIP_ROWS]"""
import json, os, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("AB_CODE", str(ROOT)))
import ilogs.engine.int_attn as IA  # noqa: E402
from ilogs.engine.qwen3 import ring_sizes  # noqa: E402

OUT = ROOT / "data/benchmarks/results/fk/fable_probes.json"
POLY = (22671, 7610, 1327)
S, NKV, NH, D, G, QT, SH, OSH, NSINK = 2449, 8, 16, 128, 2, 8, 6, 16, 4
MAXLEN = 8192 + 2 + 7
UROWS = int(sys.argv[1]) if len(sys.argv) > 1 else 3200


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
res = dict(job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"), gpu=torch.cuda.get_device_name(), hist=hist.tolist(),
           loc_defaults=dict(T8=IA.LOC_T8, TN=IA.LOC_TN, TW=IA.LOC_TW, TKB=IA.LOC_TKB, OREQ=1), loc=[], res=[])
for W, heads in ((53, None), (117, None), (245, [0, 1, 2, 4])):
    torch.manual_seed(W)
    ring = ring_sizes([W], 256, MAXLEN)[0]
    kc = torch.randint(-127, 128, (S + 1, 64 + ring, NKV, D), dtype=torch.int8, device="cuda")
    vc = torch.randint_like(kc, -127, 128)
    n = torch.multinomial(hist, S, replacement=True).to(torch.int32)
    p0 = torch.randint(0, 8192 - 8, (S,), dtype=torch.int32)
    p0[:64] = torch.arange(64, dtype=torch.int32)
    row0 = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.int32), n[:-1]]), 0).to(torch.int32)
    tiles = torch.stack([torch.randperm(S, dtype=torch.int32), row0, n, p0]).cuda()
    tiles_alias = tiles.clone(); tiles_alias[0] = 0
    M = int(n.sum())
    nh = len(heads) if heads else NKV
    start = (p0 - W + 1).clamp(min=0)
    keys = (p0 + n - start) + start.clamp(max=NSINK)  # window keys incl. the tile's rows + sinks below the window
    kv_bytes = int(keys.sum()) * nh * D * 2
    q8 = torch.randint(-20, 21, (M, NH, D), dtype=torch.int8, device="cuda")
    qe = torch.randint(0, 4, (M, NH), dtype=torch.int32, device="cuda")
    hs = torch.tensor(heads, dtype=torch.int32, device="cuda") if heads else None
    ev = torch.randint(0, 3, (NH * D,), dtype=torch.int32, device="cuda")
    o = torch.zeros(M, NH * D, dtype=torch.int8, device="cuda")
    r = dict(W=W, kv_heads=nh, rows=M, tiles=S, kv_bytes=kv_bytes)
    for arm, tl_, nov in (("base", tiles, 0), ("alias", tiles_alias, 0), ("nov", tiles, 1), ("alias+nov", tiles_alias, 1)):
        IA.LOC_NOV = nov
        r[arm] = gtime(lambda: IA.iattn_loc(q8, kc, vc, tl_, SH, OSH, G, QT, W, NSINK, ring, POLY, qe, oreq=(o, ev, 3), heads=hs))  # noqa: B023
    IA.LOC_NOV = 0
    r["base_GBps"] = round(kv_bytes / r["base"] / 1e6, 1)
    r["alias_speedup"] = round(r["base"] / r["alias"], 3)
    r["nov_speedup"] = round(r["base"] / r["nov"], 3)
    print(json.dumps(r), flush=True); res["loc"].append(r)
    del kc, vc; torch.cuda.empty_cache()

SATV = 2147483647
for M in (16384, UROWS):
    x = torch.randint(-2 ** 30, 2 ** 30, (M, 1024), dtype=torch.int32, device="cuda")
    y = torch.randint(-2 ** 40, 2 ** 40, (M, 1024), dtype=torch.int64, device="cuda")
    t = gtime(lambda: (x.to(torch.int64) + y.to(torch.int64)).clamp(-SATV, SATV))  # noqa: B023
    r = dict(rows=M, ms=t); print(json.dumps(r), flush=True); res["res"].append(r)
OUT.write_text(json.dumps(res, indent=1) + "\n")
