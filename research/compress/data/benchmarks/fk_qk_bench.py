"""ILOGS_QKFUSE microbench (engine_intv3._igemm_qkr: the static qkv GEMM with q/k norm + RoPE + KV store as its epilogue) against
igemm_rq + _qkrope3n: outputs (q8, qe, K and V caches) compared on every layer for full-range and typical int8 inputs at
16,384 / 3,001 rows, then in-graph ms per layer call and a tile scan. Writes data/benchmarks/results/fk/qk_bench.json.
Run: .venv/bin/python data/benchmarks/fk_qk_bench.py INT_FILE"""
import itertools, json, sys, time
from pathlib import Path
import torch, triton
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.engine import intv3 as E  # noqa: E402

RING, SLOTS = 320, 256
nl = len(E.IntV3(sys.argv[1], "cuda").layers)
m = E.IntV3Fast(sys.argv[1], SLOTS, 64 + RING, ring=[RING] * nl)
H, HD = E.H, E.HD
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


class Site:
    def __init__(self, li, M, lo=-40, hi=41):
        self.p, self.li, self.M = m.layers[li], li, M
        self.hk = m.hk[li]
        self.x8 = torch.randint(lo, hi, (M, 1024), dtype=torch.int8, device="cuda")
        r = torch.arange(M, device="cuda")
        self.slot32 = (r // 64).to(torch.int32)
        self.pos32 = (1000 + r % 64 + 3 * (r // 64)).to(torch.int32)
        self.rs = torch.ones(M, dtype=torch.int32, device="cuda"); self.rs0 = torch.zeros(M, dtype=torch.int32, device="cuda")
        self.q8 = torch.zeros(M, H, HD, dtype=torch.int8, device="cuda"); self.qe = torch.zeros(M, H, dtype=torch.int32, device="cuda")
        self.qkv = torch.empty(M, (H + 2 * self.hk) * HD, dtype=torch.int32, device="cuda")
        self.kc, self.vc = m.kc[li], m.vc[li]

    def gemm(self):
        return m._gemm(self.p, "qkv", self.x8, self.rs, self.rs0, out=self.qkv, static=True)

    def qkr(self):
        p, kc, vc, hk = self.p, self.kc, self.vc, self.hk
        E._qkrope3n[(self.M, H + 2 * hk)](self.qkv, self.pos32, self.slot32, m.cos32, m.sin32, p["Gq32"], p["Gk32"], self.q8, self.qe, kc, vc,
                                          self.qkv.stride(0), kc.stride(0), kc.stride(1), kc.stride(2), p["mq"], p["shq"], p["mk"], p["shk"],
                                          NH=H, NKV=hk, D=HD, TQ_=E.TQ, QMX=E.QMAX, RING=RING, num_warps=E.QKR_WARPS,
                                          sv_s=vc.stride(0), sv_p=vc.stride(1), sv_h=vc.stride(2))

    def ref(self):
        self.gemm(); self.qkr()

    def fused(self, cfg=None):
        m._qkfuse(self.p, self.x8, self.pos32, self.slot32, self.q8, self.qe, self.kc, self.vc, self.hk, RING, cfg=cfg)

    def outs(self):
        torch.cuda.synchronize()
        o = [t.clone() for t in (self.q8, self.qe, self.kc, self.vc)]
        for t in (self.q8, self.qe, self.kc, self.vc):
            t.zero_()
        return o


res = dict(model=sys.argv[1], qkr32=[bool(p["qkr32"]) for p in m.layers], static=[bool(p["static"][0]) for p in m.layers], exact={}, ms={}, scan=[])
print("qkr32", res["qkr32"], "static1", res["static"], flush=True)
for li in range(nl):
    for kind, lo, hi, M in (("full", -128, 128, 3001), ("typ", -40, 41, 16384), ("typ", -40, 41, 3001)):
        s = Site(li, M, lo, hi)
        s.ref(); a = s.outs()
        for cfg in ((64, 8, 3), (128, 8, 3), (32, 4, 3)):
            s.fused(cfg); b = s.outs()
            ok = all(torch.equal(u, v) for u, v in zip(a, b))
            res["exact"][f"l{li}_{kind}_M{M}_bm{cfg[0]}"] = ok
            assert ok and int(a[0].abs().sum()) > 0 and int(a[2].abs().sum()) > 0, (li, kind, M, cfg, [int((u != v).sum()) for u, v in zip(a, b)])
        del s
print("FKQK exact", len(res["exact"]), "checks ok", flush=True)
for M in (16384, 3008):
    for li in (5, 3):
        s = Site(li, M)
        r = dict(gemm=gtime(s.gemm), qkr=gtime(s.qkr), ref=gtime(s.ref), fused=gtime(s.fused))
        res["ms"][f"M{M}_l{li}"] = {k: round(v, 4) for k, v in r.items()}
        print("FKQK ms", M, li, res["ms"][f"M{M}_l{li}"], "slice saving %.1f%%" % (100 * (r["ref"] - r["fused"]) / r["qkr"]), flush=True)
    s = Site(5, M)
    for BM, nw, ns in itertools.product((32, 64, 128), (4, 8), (2, 3, 4)):
        try:
            t = round(gtime(lambda: s.fused((BM, nw, ns)), n=5, reps=10), 4)
        except Exception as ex:
            t = str(ex)[:50]
        res["scan"].append(dict(M=M, BM=BM, warps=nw, stages=ns, ms=t))
    sc = sorted([r for r in res["scan"] if r["M"] == M and isinstance(r["ms"], float)], key=lambda r: r["ms"])[:5]
    print("FKQK scan", M, sc, flush=True)
(ROOT / "data/benchmarks/results/fk").mkdir(parents=True, exist_ok=True)
(ROOT / "data/benchmarks/results/fk/qk_bench.json").write_text(json.dumps(res, indent=1) + "\n")
