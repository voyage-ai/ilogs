"""MLP kernel variants (phase 7): the gate/up epilogue with t from a table (engine_intv3._gu_epi5: EPI 5 int32 table, 6 uint16
table) against EPI 3, and the down kernel with a float64 block sum (F64 1) or only the per-column requant (F64 2) against F64 0.
Outputs compared on every layer (full-range and typical int8 inputs; the down kernel on the gate/up kernel's own D8 / DE and on
random DE up to ECAP), then in-graph ms per layer call at 16,384 / 3,008 / 256 rows and tile scans.
Writes data/benchmarks/results/fk/mlp_bench.json. Run: .venv/bin/python data/benchmarks/fk_mlp_bench.py INT_FILE"""
import itertools, json, sys, time
from pathlib import Path
import torch, triton
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.engine import intv3 as E  # noqa: E402

m = E.IntV3Fast(sys.argv[1], 8, 64)
torch.manual_seed(0)
# The table epilogue (EPI 5 / 6) was measured in job 2678550 and removed from the engine (slower: 0.83 / 0.78 ms against 0.55 ms
# at 16,384 rows); its kernel is kept at /data20/chandan.singh/runs/fk/engine_intv3_p7_table_variant.py. Without it this
# script checks and times the down variants and the gate/up tile scan only.
HAS_TAB = hasattr(E, "silu_tables")
T32, T16 = E.silu_tables(m.sig) if HAS_TAB else (None, None)
TABS = {3: m.sigp, 5: T32, 6: T16}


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


def gu(p, x8, d8, de, epi, BM=None, nw=8, ns=3):
    w, mq, sh = p["gu8"]
    nI = w.shape[0] // 2; NB = nI // 128; M = x8.shape[0]
    BM = BM or (32 if M < 512 else 64)
    rs = torch.ones(M, dtype=torch.int32, device="cuda"); rs0 = torch.zeros(M, dtype=torch.int32, device="cuda")
    return lambda: E._igemm_gu_silu_b[(triton.cdiv(M, BM), NB)](x8, w, rs, rs0, mq, sh, TABS[epi], d8, de, M, nI, 1024, m.decap,
                                                                x8.stride(0), w.stride(0), NB, BM=BM, BK=128, DB=128, num_warps=nw, num_stages=ns, EPI=epi)


def dn(p, d8, de, y, f64, cfg=None):
    w, mq, sh = p["down8"]
    M, nI = d8.shape; N = w.shape[0]; NB = nI // 128
    BM, BN, nw, ns = cfg or ((32, 64, 4, 3) if M < 512 else (64, 64, 4, 3) if M < 8192 else (128, 64, 4, 4))
    return lambda: E._igemm_down_b[(triton.cdiv(M, BM), triton.cdiv(N, BN))](d8, de, w, mq, sh, y, M, N, nI, NB, d8.stride(0), w.stride(0),
                                                                             BM=BM, BN=BN, DB=128, F64=f64, num_warps=nw, num_stages=ns)


res = dict(model=sys.argv[1], decap=m.decap, t16=T16 is not None, epi3=[bool(p["epi3"]) for p in m.layers], exact={}, ms={}, scan=[])
print("FKMLP decap", m.decap, "t16", T16 is not None, "epi3", res["epi3"], flush=True)
EPIS = ([5] + ([6] if T16 is not None else [])) if HAS_TAB else []
for li, p in enumerate(m.layers):
    nI = p["gu8"][0].shape[0] // 2; NB = nI // 128
    for kind, lo, hi, M in (("full", -128, 128, 3001), ("typ", -40, 41, 16384), ("typ", -40, 41, 3001)):
        x8 = torch.randint(lo, hi, (M, 1024), dtype=torch.int8, device="cuda")
        d0 = torch.zeros(M, nI, dtype=torch.int8, device="cuda"); e0 = torch.zeros(M, NB, dtype=torch.int8, device="cuda")
        gu(p, x8, d0, e0, 3)(); torch.cuda.synchronize()
        for epi in EPIS:
            d1 = torch.zeros_like(d0); e1 = torch.zeros_like(e0)
            gu(p, x8, d1, e1, epi)(); torch.cuda.synchronize()
            ok = torch.equal(d0, d1) and torch.equal(e0, e1) and int(d0.abs().sum()) > 0
            res["exact"][f"gu_l{li}_{kind}_M{M}_epi{epi}"] = ok
            assert ok, ("gu", li, kind, M, epi, int((d0 != d1).sum()), int((e0 != e1).sum()))
        for dk, dd, ee in (("own", d0, e0), ("rand", torch.randint(-128, 128, (M, nI), dtype=torch.int8, device="cuda"),
                                             torch.randint(0, m.decap + 1, (M, NB), dtype=torch.int8, device="cuda"))):
            y0 = torch.zeros(M, 1024, dtype=torch.int64, device="cuda")
            dn(p, dd, ee, y0, 0)(); torch.cuda.synchronize()
            for f64, cfg in ((1, None), (2, None), (1, (64, 128, 8, 3))):
                y1 = torch.zeros_like(y0)
                dn(p, dd, ee, y1, f64, cfg)(); torch.cuda.synchronize()
                ok = torch.equal(y0, y1) and int(y0.abs().sum()) > 0
                res["exact"][f"down_l{li}_{kind}_{dk}_M{M}_f{f64}_{'t' if cfg else 'd'}"] = ok
                assert ok, ("down", li, kind, dk, M, f64, int((y0 != y1).sum()))
print("FKMLP exact", len(res["exact"]), "checks ok", flush=True)
p = m.layers[5]
nI = p["gu8"][0].shape[0] // 2; NB = nI // 128
for M in (16384, 3008, 256):
    x8 = torch.randint(-40, 41, (M, 1024), dtype=torch.int8, device="cuda")
    d8 = torch.zeros(M, nI, dtype=torch.int8, device="cuda"); de = torch.zeros(M, NB, dtype=torch.int8, device="cuda")
    y = torch.zeros(M, 1024, dtype=torch.int64, device="cuda")
    r = {f"gu_epi{e}": gtime(gu(p, x8, d8, de, e)) for e in [3] + EPIS}
    gu(p, x8, d8, de, 3)(); torch.cuda.synchronize()
    r.update({f"down_f{f}": gtime(dn(p, d8, de, y, f)) for f in (0, 1, 2)})
    res["ms"][f"M{M}"] = r
    print("FKMLP ms", M, json.dumps(r), flush=True)
    bg = min(EPIS, key=lambda e: r[f"gu_epi{e}"]) if EPIS else 3
    for BM, nw, ns in itertools.product((32, 64, 128), (4, 8), (3, 4)):
        try:
            t = gtime(gu(p, x8, d8, de, bg, BM, nw, ns), n=5, reps=10)
        except Exception as ex:
            t = str(ex)[:50]
        res["scan"].append(dict(k="gu", M=M, epi=bg, BM=BM, warps=nw, stages=ns, ms=t))
    gu(p, x8, d8, de, 3)(); torch.cuda.synchronize()
    for f in (0, 1):
        for BM, BN, nw, ns in itertools.product((32, 64, 128), (64, 128), (4, 8), (3, 4)):
            try:
                t = gtime(dn(p, d8, de, y, f, (BM, BN, nw, ns)), n=5, reps=10)
            except Exception as ex:
                t = str(ex)[:50]
            res["scan"].append(dict(k=f"down_f{f}", M=M, BM=BM, BN=BN, warps=nw, stages=ns, ms=t))
    for k in ("gu", "down_f0", "down_f1"):
        sc = sorted([q for q in res["scan"] if q["M"] == M and q["k"] == k and isinstance(q["ms"], float)], key=lambda q: q["ms"])[:3]
        print("FKMLP scan", M, k, [{a: b for a, b in q.items() if a not in ("k", "M")} for q in sc], flush=True)
(ROOT / "data/benchmarks/results/fk/mlp_bench.json").write_text(json.dumps(res, indent=1) + "\n")
