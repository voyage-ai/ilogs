"""ILOGS_NORM32 microbench (engine_intv3._norm8s N32: the static norm sites in int32 where the values fit) against the int64
kernel: X8 and the stored residual compared on both sites of every layer (wide and typical residuals, with and without the
pending branch y), then in-graph ms per call at 16,384 / 3,008 rows. Writes data/benchmarks/results/fk/norm_bench.json.
Run: .venv/bin/python data/benchmarks/fk_norm_bench.py INT_FILE"""
import json, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.engine import intv3 as E  # noqa: E402

m = E.IntV3Fast(sys.argv[1], 8, 64)
torch.manual_seed(0)


def gtime(fn, n=10, reps=20):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            fn()
    g.replay(); torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        g.replay()
    torch.cuda.synchronize()
    return round((time.perf_counter() - t) / reps / n * 1e3, 4)


def call(p, site, x, y, x8, n32, has_y=True):
    M = x.shape[0]
    rs = torch.empty(M, dtype=torch.int32, device="cuda"); rs0 = torch.empty_like(rs)
    return lambda: E._norm8s[(M,)](x, y if has_y else x, p[f"G{site}32"], x8, rs, rs0, 1024, p[f"n{site}"][0], p[f"n{site}"][1],
                                   HAS_Y=has_y, BLOCK=1024, N32=n32)


res = dict(model=sys.argv[1], n32=[list(p["n32"]) for p in m.layers], exact={}, ms={})
print("FKNORM n32", res["n32"], flush=True)
for li, p in enumerate(m.layers):
    for site in (1, 2):
        if not p["n32"][site - 1]:
            continue
        for kind, sx, sy in (("typ", 1 << 20, 1 << 18), ("wide", 1 << 30, 1 << 34), ("small", 40, 3)):
            for has_y in (True, False):
                M = 2049
                x0 = torch.randint(-sx, sx, (M, 1024), dtype=torch.int32, device="cuda")
                x0[0] = 0; x0[1, :5] = torch.tensor([2147483647, -2147483647, 1, -1, 0], dtype=torch.int32)
                y = torch.randint(-sy, sy, (M, 1024), dtype=torch.int64, device="cuda")
                outs = []
                for n32 in (0, 1):
                    x = x0.clone(); x8 = torch.zeros(M, 1024, dtype=torch.int8, device="cuda")
                    call(p, site, x, y, x8, n32, has_y)(); torch.cuda.synchronize()
                    outs.append((x, x8))
                ok = torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1])
                res["exact"][f"l{li}_n{site}_{kind}_y{int(has_y)}"] = ok
                assert ok, (li, site, kind, has_y, int((outs[0][1] != outs[1][1]).sum()))
print("FKNORM exact", len(res["exact"]), "checks ok", flush=True)
p = m.layers[5]
for M in (16384, 3008):
    x = torch.randint(-(1 << 20), 1 << 20, (M, 1024), dtype=torch.int32, device="cuda")
    y = torch.randint(-(1 << 10), 1 << 10, (M, 1024), dtype=torch.int64, device="cuda")
    x8 = torch.zeros(M, 1024, dtype=torch.int8, device="cuda")
    res["ms"][f"M{M}"] = {f"n32_{n}": gtime(call(p, 2, x, y, x8, n)) for n in (0, 1)}
    print("FKNORM ms", M, res["ms"][f"M{M}"], flush=True)
(ROOT / "data/benchmarks/results/fk/norm_bench.json").write_text(json.dumps(res, indent=1) + "\n")
