"""Integer GEMMs of the gated unzip step (report 01b, Table 0b row 12): each GEMM site of an int-v3 d_block model (qkv and o
through _igemm_rq, gu + silu through _igemm_gu_silu_b, down through _igemm_down_b) at the step's row counts M (gate_k 1:
Rt = R + K = 2 R rows; R = 2,019 slots for v17.4-s4k), timed four ways: the engine's launch config standalone (hot L2),
the same in a CUDA graph with a 128 MB L2 flush before each call (as in the step, where attention evicts the weights), a
tile / warp / stage sweep (each config must give the same integers as the engine config), and torch._int_mm (cuBLAS int8,
no epilogue) as the raw GEMM rate. TMAC/s = M N K / time. Writes data/benchmarks/results/v17_engine/gemm_step_bench.json.
Run: .venv/bin/python data/benchmarks/gemm_step_bench.py INT_FILE [M ...]"""
import itertools, json, sys
from pathlib import Path
import torch, triton
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.engine import int_kernels as EI
from ilogs.engine import intv3 as E  # noqa: E402

m = E.IntV3Fast(sys.argv[1], 8, 64)
Ms = [int(v) for v in sys.argv[2:]] or [4038, 2019]
p = m.layers[1]
FL = torch.empty(128 << 20, dtype=torch.int8, device="cuda")


def flush():
    FL.add_(1)  # reads and writes 128 MB: L2 (50 MB) holds none of the GEMM's operands afterwards


def tm(f, n=30):
    for _ in range(3): f()
    torch.cuda.synchronize(); s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
    for _ in range(n): f()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / n


def tm_graph(f, n=20):
    """ms per call of f inside one CUDA graph, each call after an L2 flush (flush time measured alone and subtracted)."""
    for _ in range(2): flush(); f()
    torch.cuda.synchronize()
    out = []
    for body in (lambda: (flush(), f()), flush):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(n): body()
        g.replay(); torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
        for _ in range(3): g.replay()
        e.record(); torch.cuda.synchronize(); out.append(s.elapsed_time(e) / 3 / n)
    return out[0] - out[1]


def sweep(name, launch, cfgs, eng_cfg, outs, MNK):
    """launch(cfg) runs the kernel; outs() returns the output tensors to compare. Engine config first (the reference)."""
    launch(eng_cfg); torch.cuda.synchronize(); ref = [o.clone() for o in outs()]
    r = dict(engine_cfg=eng_cfg, engine_ms=tm(lambda: launch(eng_cfg)), engine_graph_flush_ms=tm_graph(lambda: launch(eng_cfg)))
    res = []
    for c in cfgs:
        try:
            t = tm(lambda: launch(c))
        except Exception as ex:  # shared memory / registers
            res.append((c, None, str(ex)[:50])); continue
        same = all(torch.equal(a, b) for a, b in zip(outs(), ref))
        res.append((c, round(t, 4), same))
    ok = sorted([z for z in res if z[1] is not None and z[2] is True], key=lambda z: z[1])
    r["best"] = ok[:6]
    r["all_same"] = all(z[2] is True for z in res if z[1] is not None)
    if ok:
        r["best_graph_flush_ms"] = tm_graph(lambda: launch(ok[0][0]))
    mac = MNK[0] * MNK[1] * MNK[2]
    r["tmacs"] = {k: round(mac / (r[k] * 1e-3) / 1e12, 1) for k in ("engine_ms", "engine_graph_flush_ms", "best_graph_flush_ms") if k in r}
    r["tmacs"]["best_ms"] = round(mac / (ok[0][1] * 1e-3) / 1e12, 1) if ok else None
    print(name, MNK, json.dumps({k: v for k, v in r.items() if k != "best"}), "best", r["best"][:3], flush=True)
    return r


res = {}
for M in Ms:
    R = {}
    x8 = torch.randint(-127, 128, (M, 1024), dtype=torch.int8, device="cuda")
    a8 = torch.randint(-127, 128, (M, 2048), dtype=torch.int8, device="cuda")
    rs = torch.randint(1, 3, (M,), dtype=torch.int32, device="cuda"); rs0 = torch.zeros(M, dtype=torch.int32, device="cuda")
    for site, X in (("qkv", x8), ("o", a8)):
        w, mq, sh = p[site + "8"]
        N, K = w.shape
        y = torch.empty(M, N, dtype=torch.int64 if site == "o" and E.RES64 else torch.int32, device="cuda")

        def L(c, X=X, w=w, mq=mq, sh=sh, y=y, N=N, K=K):
            BM, BN, BK, nw, ns = c
            EI._igemm_rq[(triton.cdiv(M, BM), triton.cdiv(N, BN))](X, w, rs, rs0, mq, sh, y, M, N, K, X.stride(0), w.stride(0),
                                                                    BM=BM, BN=BN, BK=BK, num_warps=nw, num_stages=ns)
        eng = (*m.gcfg_big, 8, 4) if M >= 512 else (*m.gcfg, 4, 4)
        cfgs = list(itertools.product((64, 128), (64, 128, 256), (64, 128), (4, 8), (3, 4, 5)))
        R[site] = sweep(site, L, cfgs, eng, lambda y=y: [y], (M, N, K))
        R[site]["int_mm_ms"] = tm(lambda X=X, w=w: torch._int_mm(X, w.t()))
        R[site]["int_mm_tmacs"] = round(M * N * K / (R[site]["int_mm_ms"] * 1e-3) / 1e12, 1)
        print(" int_mm", R[site]["int_mm_ms"], R[site]["int_mm_tmacs"], flush=True)
    w, mq, sh = p["gu8"]; nI = w.shape[0] // 2; NB = nI // 128
    d8 = torch.empty(M, nI, dtype=torch.int8, device="cuda"); de = torch.empty(M, NB, dtype=torch.int8, device="cuda")

    def Lg(c):
        BM, BK, nw, ns = c
        E._igemm_gu_silu_b[(triton.cdiv(M, BM), NB)](x8, w, rs, rs0, mq, sh, m.sig32, d8, de, M, nI, 1024, m.decap, x8.stride(0),
                                                     w.stride(0), NB, BM=BM, BK=BK, DB=128, num_warps=nw, num_stages=ns)
    eng = (32 if M < 512 else 64, 128, 8, 3)
    R["gu"] = sweep("gu", Lg, list(itertools.product((32, 64, 128), (64, 128, 256), (4, 8), (2, 3, 4))), eng, lambda: [d8, de], (M, 2 * nI, 1024))
    R["gu"]["int_mm_ms"] = tm(lambda: torch._int_mm(x8, w.t()))
    R["gu"]["int_mm_tmacs"] = round(M * 2 * nI * 1024 / (R["gu"]["int_mm_ms"] * 1e-3) / 1e12, 1)
    print(" int_mm", R["gu"]["int_mm_ms"], R["gu"]["int_mm_tmacs"], flush=True)
    Lg(eng); torch.cuda.synchronize()
    wd, md, shd = p["down8"]; N = wd.shape[0]
    y = torch.empty(M, N, dtype=torch.int64 if E.RES64 else torch.int32, device="cuda")

    def Ld(c):
        BM, BN, nw, ns = c
        E._igemm_down_b[(triton.cdiv(M, BM), triton.cdiv(N, BN))](d8, de, wd, md, shd, y, M, N, nI, NB, d8.stride(0), wd.stride(0),
                                                                   BM=BM, BN=BN, DB=128, num_warps=nw, num_stages=ns)
    eng = (32, 64, 4, 3) if M < 512 else (64, 64, 4, 3) if M < 8192 else (128, 64, 4, 4)
    R["down"] = sweep("down", Ld, list(itertools.product((32, 64, 128), (64, 128, 256), (4, 8), (2, 3, 4))), eng, lambda: [y], (M, N, nI))
    R["down"]["int_mm_ms"] = tm(lambda: torch._int_mm(d8, wd.t()))
    R["down"]["int_mm_tmacs"] = round(M * N * nI / (R["down"]["int_mm_ms"] * 1e-3) / 1e12, 1)
    print(" int_mm", R["down"]["int_mm_ms"], R["down"]["int_mm_tmacs"], flush=True)
    res[M] = R
out = ROOT / "data/benchmarks/results/v17_engine"; out.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out / "gemm_step_bench.json", "w"), indent=1)
