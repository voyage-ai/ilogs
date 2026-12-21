"""Report 01c Sec. 4 kernel screen: 2:4 sparse int8 GEMMs on one H100 at the gate/up (K 1024 -> 6144) and down (K 3072 -> 1024)
shapes against the engine's dense fused int8 kernels on the same 2:4-pruned weights (layer 5, magnitude pruned along K).
  dense    engine_intv3._igemm_gu_silu_b / _igemm_down_b (production tiles and epilogues) on the pruned weights
  plain    a bare Triton int8 GEMM, int32 store (no epilogue): the GEMM-only cost
  gather   the same bare GEMM over K / 2 with gathered activation columns (the Triton route: one kept-column list per block of
           BN output channels, i.e. a block-shared mask, the only pattern a tl.dot tile can skip)
  cslt     torch._cslt_sparse_mm (cuSPARSELt): int8 -> int32 if the stack has it (exact?), int8 -> int8, fp16 (speed ceiling)
  epi      an epilogue-only pass over an int32 [M, 2 N] buffer (_silureq3): what an unfused sparse GEMM pays on top
Rows 16,384 (zip), 3,008 (unzip step), 256 (drain). Writes data/benchmarks/results/fk/sp_bench.json.
Run: .venv/bin/python data/benchmarks/fk_sp_bench.py INT_FILE"""
import json, sys, time, traceback
from pathlib import Path
import torch, triton
import triton.language as tl
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.engine import intv3 as E  # noqa: E402

m = E.IntV3Fast(sys.argv[1], 8, 64)
torch.manual_seed(0)
LI = 5
p = m.layers[LI]


def gtime(fn, n=10, reps=20, graph=True):
    fn(); torch.cuda.synchronize()
    if graph:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(n):
                fn()
        run = g.replay
    else:
        def run():
            for _ in range(n):
                fn()
    run(); torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        run()
    torch.cuda.synchronize()
    return round((time.perf_counter() - t) / reps / n * 1e3, 4)


def prune24(w):
    """keep the 2 largest |w| of every aligned group of 4 along K (ties: lower index)."""
    N, K = w.shape
    g = w.view(N, K // 4, 4).to(torch.int16).abs() * 4 + torch.arange(3, -1, -1, device=w.device)
    keep = torch.zeros_like(g, dtype=torch.bool).scatter_(2, g.topk(2, dim=2).indices, True)
    return (w.view(N, K // 4, 4) * keep).view(N, K).contiguous()


@triton.jit
def _gemm_plain(A, W, IDX, Y, M, N, K, sa_m, sw_n, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GATHER: tl.constexpr):
    pm, pn = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros([BM, BN], tl.int32)
    for k in range(0, K, BK):
        kk = k + rk
        if GATHER:
            col = tl.load(IDX + pn * K + kk).to(tl.int64)
        else:
            col = kk.to(tl.int64)
        a = tl.load(A + rm[:, None] * sa_m + col[None, :], mask=rm[:, None] < M, other=0)
        w = tl.load(W + rn[:, None] * sw_n + kk[None, :], mask=rn[:, None] < N, other=0)
        acc = tl.dot(a, tl.trans(w), acc, out_dtype=tl.int32)
    tl.store(Y + rm[:, None] * N + rn[None, :], acc, mask=(rm[:, None] < M) & (rn[None, :] < N))


def plain(x8, w, y, idx=None, BM=64, BN=128, nw=8, ns=3):
    M, N, K = x8.shape[0], w.shape[0], w.shape[1]
    return lambda: _gemm_plain[(triton.cdiv(M, BM), triton.cdiv(N, BN))](x8, w, idx if idx is not None else w, y, M, N, K, x8.stride(0), w.stride(0),
                                                                         BM=BM, BN=BN, BK=128, GATHER=int(idx is not None), num_warps=nw, num_stages=ns)


res = dict(model=sys.argv[1], layer=LI, ms={}, exact={}, notes={})
wgu, mqg, shg = p["gu8"]
wdn, mqd, shd = p["down8"]
nI = wgu.shape[0] // 2; NB = nI // 128
wgu_s, wdn_s = prune24(wgu), prune24(wdn)
res["notes"]["nnz"] = dict(gu=float((wgu != 0).float().mean()), gu_pruned=float((wgu_s != 0).float().mean()),
                           down=float((wdn != 0).float().mean()), down_pruned=float((wdn_s != 0).float().mean()))
print("FKSP nnz", res["notes"]["nnz"], "epi3", p["epi3"], flush=True)
epi = 3 if p["epi3"] else 1
for M in (16384, 3008, 256):
    r = {}
    x8 = torch.randint(-40, 41, (M, 1024), dtype=torch.int8, device="cuda")
    rs = torch.ones(M, dtype=torch.int32, device="cuda"); rs0 = torch.zeros(M, dtype=torch.int32, device="cuda")
    d8 = torch.zeros(M, nI, dtype=torch.int8, device="cuda"); de = torch.zeros(M, NB, dtype=torch.int8, device="cuda")
    BM = 32 if M < 512 else 64

    def gu(w):
        return lambda: E._igemm_gu_silu_b[(triton.cdiv(M, BM), NB)](x8, w, rs, rs0, mqg, shg, m.sigp if epi >= 2 else m.sig32, d8, de, M, nI, 1024, m.decap,
                                                                    x8.stride(0), w.stride(0), NB, BM=BM, BK=128, DB=128, num_warps=8, num_stages=3, EPI=epi)
    r["gu_dense_orig"] = gtime(gu(wgu)); r["gu_dense_pruned"] = gtime(gu(wgu_s))
    gu(wgu_s)(); torch.cuda.synchronize()
    yd = torch.empty(M, wdn.shape[0], dtype=torch.int64, device="cuda")
    BMd, BNd, nsd = (32, 64, 3) if M < 512 else (64, 64, 3) if M < 8192 else (128, 64, 4)

    def dn(w):
        return lambda: E._igemm_down_b[(triton.cdiv(M, BMd), triton.cdiv(1024, BNd))](d8, de, w, mqd, shd, yd, M, 1024, nI, NB, d8.stride(0), w.stride(0),
                                                                                      BM=BMd, BN=BNd, DB=128, num_warps=4, num_stages=nsd)
    r["down_dense_orig"] = gtime(dn(wdn)); r["down_dense_pruned"] = gtime(dn(wdn_s))
    # bare GEMMs: dense K, and K / 2 with gathered activation columns (block-shared mask, random kept columns)
    for name, xx, w in (("gu", x8, wgu_s), ("down", d8, wdn_s)):
        N, K = w.shape
        y32 = torch.empty(M, N, dtype=torch.int32, device="cuda")
        best = None
        for cfg in ((64, 128, 8, 3), (64, 64, 4, 3), (128, 64, 4, 4), (128, 128, 8, 3), (32, 64, 4, 3)):
            try:
                t = gtime(plain(xx, w, y32, None, *cfg), n=5, reps=10)
            except Exception as ex:
                print("plain fail", cfg, str(ex)[:80]); continue
            if best is None or t < best[0]:
                best = (t, cfg)
        r[name + "_plain"], r[name + "_plain_cfg"] = best
        bestg = None
        for cfg in ((64, 128, 8, 3), (64, 64, 4, 3), (128, 64, 4, 4), (128, 128, 8, 3), (32, 64, 4, 3)):
            nblk = triton.cdiv(N, cfg[1])
            idx = torch.stack([torch.randperm(K, device="cuda")[:K // 2].sort().values for _ in range(nblk)]).to(torch.int32).contiguous()
            wh = torch.randint(-40, 41, (N, K // 2), dtype=torch.int8, device="cuda")
            try:
                t = gtime(plain(xx, wh, y32, idx, *cfg), n=5, reps=10)
            except Exception as ex:
                print("gather fail", cfg, str(ex)[:80]); continue
            if bestg is None or t < bestg[0]:
                bestg = (t, cfg)
            if cfg == (64, 128, 8, 3):  # exactness of the gathered GEMM against the dense one on the scattered weights
                wfull = torch.zeros(N, K, dtype=torch.int8, device="cuda")
                for b in range(nblk):
                    wfull[b * 128:(b + 1) * 128, idx[b].long()] = wh[b * 128:(b + 1) * 128]
                plain(xx, wh, y32, idx, *cfg)(); a = y32.clone()
                plain(xx, wfull, y32, None, *cfg)(); torch.cuda.synchronize()
                res["exact"][f"gather_{name}_M{M}"] = bool(torch.equal(a, y32))
                del wfull, a
        r[name + "_gather"], r[name + "_gather_cfg"] = bestg
        # contiguous K / 2 (no gather): the floor of any half-K scheme
        wh = torch.randint(-40, 41, (N, K // 2), dtype=torch.int8, device="cuda")
        xh = xx[:, :K // 2].contiguous()
        r[name + "_halfK"] = gtime(plain(xh, wh, y32, None, *best[1]), n=5, reps=10)
        # cuSPARSELt
        ref = None
        if M <= 3008:
            ref = (xx.to(torch.float64) @ w.to(torch.float64).t()).to(torch.int32)  # exact: |sum| < 2^53
        xt = xx.t().contiguous()
        for tag, cast, kw in (("i32", lambda t: t, dict(out_dtype=torch.int32)), ("i8", lambda t: t, {}), ("f16", lambda t: t.half(), {})):
            try:
                pk = torch._cslt_compress(cast(w).contiguous())
                B = cast(xt).contiguous()
                for tr in (False, True):
                    out = torch._cslt_sparse_mm(pk, B, transpose_result=tr, **kw)
                    torch.cuda.synchronize()
                    key = f"{name}_cslt_{tag}{'_T' if tr else ''}"
                    r[key] = gtime(lambda: torch._cslt_sparse_mm(pk, B, transpose_result=tr, **kw), graph=False)
                    if ref is not None and tag != "f16":
                        o = out if tr else out.t()
                        res["exact"][f"{key}_M{M}"] = bool(torch.equal(o.to(torch.int32), ref))
                    res["notes"][key + "_dtype"] = str(out.dtype)
                try:
                    r[f"{name}_cslt_{tag}_search"] = int(torch._cslt_sparse_mm_search(pk, B))
                except Exception as ex:
                    res["notes"][f"{name}_cslt_{tag}_search"] = str(ex)[:120]
            except Exception as ex:
                res["notes"][f"{name}_cslt_{tag}_M{M}"] = str(ex)[:200]
                print("FKSP cslt fail", name, tag, M, str(ex)[:200], flush=True)
        if name == "down":  # the exact down needs the 24 block partials: 24 sparse GEMMs of K = 128
            try:
                pks = [torch._cslt_compress(w[:, j * 128:(j + 1) * 128].contiguous()) for j in range(NB)]
                Bs = [xt[j * 128:(j + 1) * 128].contiguous() for j in range(NB)]
                kw = dict(out_dtype=torch.int32)
                torch._cslt_sparse_mm(pks[0], Bs[0], **kw)
                r["down_cslt_i32_24blocks"] = gtime(lambda: [torch._cslt_sparse_mm(a_, b_, **kw) for a_, b_ in zip(pks, Bs)], n=3, reps=5, graph=False)
            except Exception as ex:
                res["notes"][f"down_cslt_24blocks_M{M}"] = str(ex)[:200]
        del y32, xt
    # epilogue-only pass over an int32 [M, 2 nI] buffer
    try:
        gu32 = torch.randint(-20000, 20000, (M, 2 * nI), dtype=torch.int32, device="cuda")
        r["gu_epi_pass"] = gtime(lambda: E._silureq3[(M,)](gu32, m.sig32, d8, rs, rs0, 10, N=nI, BLOCK=triton.next_power_of_2(nI), STATIC=True, **E.SILU_W))
        del gu32
    except Exception:
        traceback.print_exc()
    res["ms"][f"M{M}"] = r
    print("FKSP ms", M, json.dumps(r), flush=True)
print("FKSP exact", json.dumps(res["exact"]), flush=True)
print("FKSP notes", json.dumps(res["notes"])[:1500], flush=True)
(ROOT / "data/benchmarks/results/fk/sp_bench.json").write_text(json.dumps(res, indent=1) + "\n")
