"""Gate-up GEMM epilogue variants (engine_intv3._igemm_gu_silu_b EPI 1 int32/int64, 2 packed sigmoid, 3 int32 requants, 4 int32
requants + float64 product): in-graph ms per call at unzip (3,008) and zip (16,384) rows on every layer's real weights, outputs
compared with EPI 1 on full-range and on typical int8 inputs; then a tile scan of the fastest variant at 16,384 rows.
Writes data/benchmarks/results/fk/gu_bench.json. Run: .venv/bin/python data/benchmarks/fk_gu_bench.py INT_FILE"""
import itertools, json, sys, time
from pathlib import Path
import torch, triton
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
    return (time.perf_counter() - t) / reps / n * 1e3


def call(p, x8, d8, de, epi, BM=64, nw=8, ns=3, BK=128):
    w, mq, sh = p["gu8"]
    nI = w.shape[0] // 2; NB = nI // 128; M = x8.shape[0]
    rs = torch.ones(M, dtype=torch.int32, device="cuda"); rs0 = torch.zeros(M, dtype=torch.int32, device="cuda")
    return lambda: E._igemm_gu_silu_b[(triton.cdiv(M, BM), NB)](x8, w, rs, rs0, mq, sh, m.sigp if epi >= 2 else m.sig32, d8, de, M, nI, 1024, m.decap,
                                                                 x8.stride(0), w.stride(0), NB, BM=BM, BK=BK, DB=128, num_warps=nw, num_stages=ns, EPI=epi)


res = dict(model=sys.argv[1], epi2=m.epi2, epi3=[bool(p["epi3"]) for p in m.layers], exact={}, ms={}, scan=[])
print("epi2", m.epi2, "epi3", res["epi3"], flush=True)
# exactness: every layer, full-range inputs (stress) and typical inputs
for li, p in enumerate(m.layers):
    nI = p["gu8"][0].shape[0] // 2; NB = nI // 128
    for kind, lo, hi in (("full", -128, 128), ("typ", -40, 41)):
        x8 = torch.randint(lo, hi, (2048, 1024), dtype=torch.int8, device="cuda")
        ref = None
        for epi in (1, 2, 3, 4):
            if epi >= 3 and not p["epi3"]:
                continue
            d8 = torch.zeros(2048, nI, dtype=torch.int8, device="cuda"); de = torch.zeros(2048, NB, dtype=torch.int8, device="cuda")
            call(p, x8, d8, de, epi)(); torch.cuda.synchronize()
            if ref is None:
                ref = (d8, de)
            else:
                ok = torch.equal(d8, ref[0]) and torch.equal(de, ref[1])
                res["exact"][f"l{li}_{kind}_epi{epi}"] = ok
                assert ok, (li, kind, epi, int((d8 != ref[0]).sum()), int((de != ref[1]).sum()))
print("FKGU exact", len(res["exact"]), "checks ok", flush=True)
p = m.layers[5]
nI = p["gu8"][0].shape[0] // 2; NB = nI // 128
for M in (3008, 16384):
    x8 = torch.randint(-40, 41, (M, 1024), dtype=torch.int8, device="cuda")
    d8 = torch.zeros(M, nI, dtype=torch.int8, device="cuda"); de = torch.zeros(M, NB, dtype=torch.int8, device="cuda")
    for epi in (1, 2, 3, 4):
        res["ms"][f"M{M}_epi{epi}"] = round(gtime(call(p, x8, d8, de, epi)), 4)
    print("FKGU ms", M, {k: v for k, v in res["ms"].items() if k.startswith(f"M{M}_")}, flush=True)
    best = min((1, 2, 3, 4), key=lambda e: res["ms"][f"M{M}_epi{e}"])
    for BM, nw, ns in itertools.product((32, 64, 128), (4, 8), (2, 3, 4)):
        try:
            t = round(gtime(call(p, x8, d8, de, best, BM=BM, nw=nw, ns=ns), n=5, reps=10), 4)
        except Exception as ex:
            t = str(ex)[:50]
        res["scan"].append(dict(M=M, epi=best, BM=BM, warps=nw, stages=ns, ms=t))
    sc = sorted([r for r in res["scan"] if r["M"] == M and isinstance(r["ms"], float)], key=lambda r: r["ms"])[:5]
    print("FKGU scan", M, sc, flush=True)
(ROOT / "data/benchmarks/results/fk/gu_bench.json").write_text(json.dumps(res, indent=1) + "\n")
