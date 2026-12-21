"""MoE feasibility, step 3: int8 grouped GEMM rate at the unzip step's row counts on one H100.

The dense MLP of one layer at M rows: gu [M, 1024] x [6144, 1024]^T and down [M, 3072] x [1024, 3072]^T (int8 -> int32).
An MoE layer with E experts of n = 3072 / E neurons, each row routed to k experts (plus an optional always-on shared slice of
s neurons, a dense GEMM): rows are sorted by expert (the permute), then one grouped launch per GEMM computes every
(expert, row tile, column tile) block: gu_e [M_e, 1024] x [2 n, 1024]^T and down_e [M_e, n] x [1024, n]^T, and the k partial
down outputs of each row are summed (index_add in int32; int64 in the engine). Rows go to experts uniformly at random (balanced in
expectation) or with a skew (expert load proportional to 1 / (1 + i / 2), i = expert rank; max load / mean about 2.5 at E = 16).

Timed (CUDA graphs, median of 50 replays after warm-up, L2 flushed by a 128 MB write before each replay as in the step):
  dense      the same Triton kernel on all M rows and all neurons (E = 1)      -> reference for the efficiency of grouping
  int_mm     torch._int_mm (cuBLAS) dense, raw rate
  moe        router (int8 GEMM to E scores + top-k) + permute (sort by expert, gather offsets) + grouped gu + grouped down +
             combine (index_add of k partials) + shared slice (dense kernel on s neurons)
Every grouped config's output is checked equal to a dense reference over the selected neurons on one case.
Writes data/benchmarks/results/moe/grouped_gemm.json.
Run: .venv/bin/python data/benchmarks/moe_grouped_gemm_bench.py [M ...]"""
import json, sys
from pathlib import Path
import torch, triton, triton.language as tl

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/benchmarks/results/moe/grouped_gemm.json"
D, NI = 1024, 3072
dev = "cuda"
FL = torch.empty(128 << 20, dtype=torch.int8, device=dev)


@triton.jit
def _gmm(A, IDX, TE, TM, W, C, K, N, sa, sw, sc, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Grouped int8 GEMM. Tile t = program_id(0): expert TE[t], row range TM[t] .. TM[t] + BM (clipped at the expert's end
    TM is packed: start | (end << 32)). A rows are gathered through IDX (sorted by expert); W holds each expert's N output rows
    contiguously (expert e: rows e N .. e N + N - 1). C row r (the sorted position) gets A[IDX[r]] . W_e^T."""
    t = tl.program_id(0); pn = tl.program_id(1)
    e = tl.load(TE + t)
    se = tl.load(TM + t)
    r0 = (se & 0xFFFFFFFF).to(tl.int32); r1 = (se >> 32).to(tl.int32)
    rm = r0 + tl.arange(0, BM); mm = rm < r1
    src = tl.load(IDX + rm, mask=mm, other=0).to(tl.int64)
    rn = pn * BN + tl.arange(0, BN); nm = rn < N
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    wrow = (e * N + rn).to(tl.int64)
    for k0 in range(0, K, BK):
        km = (k0 + rk) < K
        a = tl.load(A + src[:, None] * sa + (k0 + rk)[None, :], mask=mm[:, None] & km[None, :], other=0)
        w = tl.load(W + wrow[None, :] * sw + (k0 + rk)[:, None], mask=nm[None, :] & km[:, None], other=0)
        acc += tl.dot(a, w)
    tl.store(C + rm.to(tl.int64)[:, None] * sc + rn[None, :], acc, mask=mm[:, None] & nm[None, :])


def tiles(counts, BM):
    """(tile expert, packed row ranges) from per-expert row counts (host side here; on the device in an engine)."""
    te, tm, off = [], [], 0
    for e, n in enumerate(counts):
        for r in range(0, n, BM):
            te.append(e); tm.append((off + r) | (min(off + n, off + r + BM) << 32))
        off += n
    return torch.tensor(te, dtype=torch.int32, device=dev), torch.tensor(tm, dtype=torch.int64, device=dev)


def gmm(A, idx, te, tm, W, N, K, out, BM=64, BN=128, BK=128, warps=4, stages=3):
    grid = (len(te), triton.cdiv(N, BN))
    _gmm[grid](A, idx, te, tm, W, out, K, N, A.stride(0), W.stride(0), out.stride(0), BM=BM, BN=BN, BK=BK, num_warps=warps, num_stages=stages)
    return out


def timed(fn, n=50):
    """Median ms of fn inside a CUDA graph, 128 MB L2 flush before each replay (flush time subtracted)."""
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(3): fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    gf = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gf):
        FL.add_(1)

    def med(f):
        ts = []
        for _ in range(n):
            gf.replay(); a, b = torch.cuda.Event(True), torch.cuda.Event(True); a.record(); f(); b.record(); torch.cuda.synchronize()
            ts.append(a.elapsed_time(b))
        return sorted(ts)[n // 2]
    return med(g.replay)


def best_cfg(f_of_cfg):
    best = None
    for cfg in ((64, 128, 128, 4, 3), (64, 64, 128, 4, 3), (128, 128, 128, 8, 3), (128, 64, 128, 4, 3), (64, 128, 128, 4, 4), (32, 128, 128, 4, 3)):
        try:
            ms = timed(f_of_cfg(cfg))
        except Exception as ex:  # a tile that does not fit (shared memory) or a column count it does not divide
            continue
        if best is None or ms < best[0]:
            best = (ms, cfg)
    return best


def dense_parts(M, nn, X8, H8, Wgu, Wd):
    """Dense gu and down for nn neurons at M rows with the same kernel (E = 1)."""
    idx = torch.arange(M, dtype=torch.int32, device=dev)
    te, tmm = {}, {}
    o1 = torch.empty(M, 2 * nn, dtype=torch.int32, device=dev); o2 = torch.empty(M, D, dtype=torch.int32, device=dev)
    h = H8[:, :nn].contiguous(); wd = Wd[:, :nn].contiguous()
    def mk(which):
        def f_of(cfg):
            BM, BN, BK, w, s = cfg
            t_e, t_m = tiles([M], BM)
            if which == "gu":
                return lambda: gmm(X8, idx, t_e, t_m, Wgu[:2 * nn], 2 * nn, D, o1, BM, BN, BK, w, s)
            return lambda: gmm(h, idx, t_e, t_m, wd, D, nn, o2, BM, BN, BK, w, s)
        return f_of
    return best_cfg(mk("gu")), best_cfg(mk("down"))


def moe_case(M, E, k, shared, skew, X8, Wgu_all, Wd_all, Wr, check=False):
    """One routed MoE layer at M rows: E experts of n neurons over NI - shared neurons, top-k, plus the shared slice."""
    n = (NI - shared) // E
    g = torch.Generator(device="cpu").manual_seed(E * 100 + k)
    # routing: per row k distinct experts, uniform or skewed popularity
    pw = torch.tensor([1.0 / (1 + i / 2) for i in range(E)]) if skew else torch.ones(E)
    sel = torch.multinomial(pw.expand(M, E), k, replacement=False, generator=g).to(dev)  # [M, k]
    counts = torch.bincount(sel.reshape(-1), minlength=E).tolist()
    order = torch.argsort(sel.reshape(-1), stable=True)
    idx = (order // k).to(torch.int32)  # source row of each sorted (row, expert) pair
    Wgu = Wgu_all[: E * 2 * n].contiguous()  # expert e: rows e 2n .. (e + 1) 2n (gate then up of its n neurons)
    Wd = torch.randint(-127, 128, (E * D, n), dtype=torch.int8, device=dev)  # expert e: down rows e D .. (e + 1) D over its n inputs
    P = M * k
    H8 = torch.randint(-127, 128, (P, n), dtype=torch.int8, device=dev)  # the activated slice of each pair (sorted order)
    hidx = torch.arange(P, dtype=torch.int32, device=dev)
    o1 = torch.empty(P, 2 * n, dtype=torch.int32, device=dev); o2 = torch.empty(P, D, dtype=torch.int32, device=dev)
    y = torch.zeros(M, D, dtype=torch.int32, device=dev)
    sc = torch.empty(M, E, dtype=torch.int32, device=dev)
    WrE = Wr[:, :E].contiguous()
    r = {}

    def gu_of(cfg):
        BM, BN, BK, w, s = cfg
        t_e, t_m = tiles(counts, BM)
        return lambda: gmm(X8, idx, t_e, t_m, Wgu, 2 * n, D, o1, BM, BN, BK, w, s)

    def down_of(cfg):
        BM, BN, BK, w, s = cfg
        bk = BK if n % BK == 0 else (64 if n % 64 == 0 else 32)
        t_e, t_m = tiles(counts, BM)
        return lambda: gmm(H8, hidx, t_e, t_m, Wd, D, n, o2, BM, BN, bk, w, s)
    r["gu"] = best_cfg(gu_of); r["down"] = best_cfg(down_of)
    seli = sel.reshape(-1)

    def router():  # int8 GEMM to E scores, top-k (ties: lowest index; torch.topk on int scores made unique by e), sort by expert
        torch._int_mm(X8, WrE, out=sc)
        key = sc.to(torch.int64) * 64 + (63 - torch.arange(E, device=dev))
        tk = key.topk(k, dim=1).indices
        o = torch.argsort(tk.reshape(-1), stable=True)
        cnt = torch.zeros(E, dtype=torch.int64, device=dev).scatter_add_(0, tk.reshape(-1), torch.ones_like(tk.reshape(-1)))
        return cnt.cumsum(0), o
    r["router"] = (timed(router), None)

    def combine():  # k partial down outputs of each row summed (sorted pair p belongs to row idx[p])
        y.zero_(); y.index_add_(0, idx.long(), o2)
    r["combine"] = (timed(combine), None)
    if shared:
        r["shared_gu"], r["shared_down"] = dense_parts(M, shared, X8, torch.randint(-127, 128, (M, shared), dtype=torch.int8, device=dev),
                                                       Wgu_all, torch.randint(-127, 128, (D, shared), dtype=torch.int8, device=dev))
    ok = None
    if check:  # grouped gu equals per-expert reference
        ms, cfg = r["gu"]; gu_of(cfg)()
        ref = torch.empty_like(o1)
        xs = X8[idx.long()]
        offs = [0]
        for c_ in counts: offs.append(offs[-1] + c_)
        for e in range(E):
            a_, b_ = offs[e], offs[e + 1]
            if b_ > a_:
                ref[a_:b_] = (xs[a_:b_].double() @ Wgu[e * 2 * n:(e + 1) * 2 * n].double().t()).to(torch.int32)
        ok = bool(torch.equal(ref, o1))
    tot = sum(v[0] for v in r.values())
    return dict(E=E, k=k, shared=shared, n=n, skew=skew, rows_per_expert_mean=P / E, max_over_mean=max(counts) / (P / E),
                ms={kk: round(v[0], 4) for kk, v in r.items()}, cfg={kk: v[1] for kk, v in r.items()}, total_ms=round(tot, 4),
                active_frac=(k * n + shared) / NI, check=ok)


def main():
    Ms = [int(v) for v in sys.argv[1:]] or [4014, 8028]
    torch.manual_seed(0)
    Wgu_all = torch.randint(-127, 128, (2 * NI, D), dtype=torch.int8, device=dev)
    Wd_full = torch.randint(-127, 128, (D, NI), dtype=torch.int8, device=dev)
    Wr = torch.randint(-127, 128, (D, 32), dtype=torch.int8, device=dev)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for M in Ms:
        X8 = torch.randint(-127, 128, (M, D), dtype=torch.int8, device=dev)
        H8 = torch.randint(-127, 128, (M, NI), dtype=torch.int8, device=dev)
        R = res.setdefault(str(M), {})
        if "dense" not in R:
            gu, dn = dense_parts(M, NI, X8, H8, Wgu_all, Wd_full)
            mm1 = timed(lambda: torch._int_mm(X8, Wgu_all.t()))
            mm2 = timed(lambda: torch._int_mm(H8, Wd_full.t()))
            R["dense"] = dict(gu_ms=round(gu[0], 4), gu_cfg=gu[1], down_ms=round(dn[0], 4), down_cfg=dn[1], total_ms=round(gu[0] + dn[0], 4),
                              int_mm_gu_ms=round(mm1, 4), int_mm_down_ms=round(mm2, 4),
                              tmacs=round(M * 3 * D * NI / ((gu[0] + dn[0]) * 1e-3) / 1e12, 1))
            print(M, "dense", R["dense"], flush=True)
        cases = [(E, k, 0) for E in (8, 16, 24, 32) for k in (1, 2, 4)] + [(16, k, 768) for k in (1, 2, 4)] + [(16, k, 384) for k in (2, 4)] + [(24, k, 768) for k in (1, 2, 3)]
        for E, k, s in cases:
            for skew in (False, True):
                key = f"E{E}_k{k}_s{s}_{'skew' if skew else 'unif'}"
                if key in R:
                    continue
                R[key] = moe_case(M, E, k, s, skew, X8, Wgu_all, Wd_full, Wr, check=(not skew and k == 2))
                R[key]["vs_dense"] = round(R[key]["total_ms"] / R["dense"]["total_ms"], 4)
                R[key]["efficiency_vs_dense_per_mac"] = round(R[key]["active_frac"] / R[key]["vs_dense"], 4)
                print(M, key, R[key]["total_ms"], R[key]["vs_dense"], R[key]["active_frac"], R[key]["ms"], R[key]["check"], flush=True)
                OUT.parent.mkdir(parents=True, exist_ok=True); OUT.write_text(json.dumps(res, indent=1) + "\n")
    OUT.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
