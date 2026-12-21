"""Fused integer kernels (mps_kernels.py on MPS, cpu_kernels.py on CPU) against the torch int64 code (intops.py,
intmodel.py, intcdf.py, xfast.py) run on CPU as the reference.

    python xplat/test_kernels.py [--device mps|cpu]
"""
import os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import intops as O  # noqa: E402
DEV = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "mps"
if DEV == "mps":
    import mps_kernels as MK  # noqa: E402
else:
    import cpu_kernels as MK  # noqa: E402


def torch_normalize(x, t):
    saved, O._mk = O._mk, None
    try:
        return O.normalize(x.cpu(), t, generic=True)
    finally:
        O._mk = saved


def test_normalize():
    g = torch.Generator().manual_seed(0)
    n = 0
    for d in (128, 1024, 2048, 3072):
        for t in (4079, 4072, 4067, 2 ** 14 - 1):
            for scale in (0, 1, 7, 18, 25, 31, 40):
                x = torch.randint(-(1 << scale) if scale else -1, (1 << scale) if scale else 2, (37, d), generator=g, dtype=torch.int64)
                x[0] = 0                                   # zero row
                x[1, :] = 0; x[1, 5] = -(1 << scale)       # one large entry
                x[2] = (1 << scale)                        # all equal
                xm = x.to(DEV)
                a = MK.normalize(xm, t)
                b = torch_normalize(xm, t)
                for u, v, name in zip(a, b, ("X", "s", "s0")):
                    assert torch.equal(u.cpu(), v.cpu()), (d, t, scale, name)
                assert torch.equal(MK.normalize(xm, t, f32=True)[0].cpu(), a[0].cpu().float()), (d, t, scale, "f32")
                n += x.shape[0]
    x = torch.randint(-(1 << 20), 1 << 20, (3, 5, 16, 128), generator=g).to(DEV)  # 4-d, like q/k heads
    for u, v in zip(MK.normalize(x, 2 ** 14 - 1), torch_normalize(x, 2 ** 14 - 1)):
        assert torch.equal(u.cpu(), v.cpu())
    print(f"ok normalize: {n} rows equal (X, s, s0)")


def test_idiv():
    g = torch.Generator().manual_seed(1)
    n = 1 << 18
    a = torch.randint(0, 1 << 62, (n,), generator=g)
    a[:1000] = torch.arange(1000)
    for hi in (2, 1 << 15, 1 << 31, 1 << 44, 1 << 62):
        b = torch.randint(1, hi, (n,), generator=g)
        q = MK.idiv(a.to(DEV), b.to(DEV)).cpu()
        assert torch.equal(q, torch.div(a, b, rounding_mode="floor")), hi
    q = MK.idiv(a[:64, None].to(DEV), b[None, :8].to(DEV)).cpu()   # broadcast
    assert torch.equal(q, torch.div(a[:64, None], b[None, :8], rounding_mode="floor"))
    print(f"ok idiv: {5 * n} quotients equal")


def _tables():
    """rope / sigmoid tables and one gain vector from the model file, plus a stand-in `self` for the IntModel methods
    (run on CPU as the reference)."""
    from types import SimpleNamespace
    from safetensors import safe_open
    import intmodel as IM
    path = os.environ.get("ILOGS_INT_MODEL", os.path.expanduser("~/ilogs-xplat/models/ilogs-int-v1")) + "/model.safetensors"
    with safe_open(path, "pt") as f:
        import json
        meta = json.loads(f.metadata()["ilogs"])
        ns = SimpleNamespace(cos=f.get_tensor("rope.cos"), sin=f.get_tensor("rope.sin"), sig=f.get_tensor("tab.sig").long(),
                             TQ=meta["TQ"], generic=True, check=False)
        Gs = [f.get_tensor("l0.Gq"), f.get_tensor("l0.Gk"), f.get_tensor("l13.Gq")]
    return IM, ns, Gs


def test_qk_rope():
    IM, ns, Gs = _tables()
    g = torch.Generator().manual_seed(2)
    saved, O._mk = O._mk, None
    n = 0
    try:
        for B, T, pos0 in ((3, 1, 0), (5, 1, 517), (2, 37, 0), (1, 9, 1000), (4, 1, 32767)):
            for scale in (3, 12, 20, 31):
                qkv = torch.randint(-(1 << scale), 1 << scale, (B, T, 4096), generator=g)
                qkv[0, 0, :128] = 0
                for off, h, G in ((0, 16, Gs[0]), (2048, 8, Gs[1]), (0, 16, Gs[2])):
                    ref = IM.IntModel.qk_norm(ns, qkv[..., off:off + 128 * h].reshape(B, T, h, 128), G, pos0)
                    dev = MK.qk_rope(qkv.to(DEV), off, h, G.to(DEV), ns.cos.to(DEV), ns.sin.to(DEV), pos0, ns.TQ)
                    assert torch.equal(dev.cpu(), ref), (B, T, pos0, scale, off)
                    n += ref.numel() // 128
    finally:
        O._mk = saved
    print(f"ok qk_rope: {n} heads equal")


def test_silu_mul():
    IM, ns, _ = _tables()
    g = torch.Generator().manual_seed(3)
    F = 3072
    n = 0
    for scale in (4, 10, 16, 22, 28):
        gu = torch.randint(-(1 << scale), 1 << scale, (19, 2 * F), generator=g)
        gu[0, :70] = torch.arange(-35, 35) * 64        # table knots and the 1024 clamp
        gu[1, :F] = torch.arange(F) * 64 - 98304
        ref = IM.IntModel.silu_mul(ns, gu[:, :F], gu[:, F:])
        dev = MK.silu_mul(gu.to(DEV), ns.sig.to(DEV))
        assert torch.equal(dev.cpu(), ref), scale
        n += ref.numel()
    print(f"ok silu_mul: {n} values equal")


def test_attn_decode():
    """Metal decode attention against IntModel.attention (attn='int', int64 matmuls) on CPU."""
    from types import SimpleNamespace
    from safetensors import safe_open
    import intmodel as IM
    path = os.environ.get("ILOGS_INT_MODEL", os.path.expanduser("~/ilogs-xplat/models/ilogs-int-v1")) + "/model.safetensors"
    with safe_open(path, "pt") as f:
        exp_att = f.get_tensor("tab.exp_att").long()
        MS = [f.get_tensor(f"l{l}.MS").tolist() for l in (0, 9, 27)]
    ns = SimpleNamespace(attn="int", check=False, generic=True, dev=torch.device("cpu"), exp_att=exp_att, attn_elems=1 << 26)
    for k in ("mm_qk", "mm_pv", "_mm", "_softmax"):
        setattr(ns, k, getattr(IM.IntModel, k).__get__(ns))
    g = torch.Generator().manual_seed(4)
    n = nh = 0
    expm, vm = exp_att.to(DEV), None
    hl = None
    if hasattr(MK, "attn_decode_nh") and MK.lib_t() is not None:   # o projection's half split (real layer-9 weights)
        with safe_open(path, "pt") as f:
            w = f.get_tensor("l9.o.w").float().to(DEV)
        hl, t_o = MK.HalfLin(w), IM.gemm_target(2048)
    for B, maxlen, Sx, qa in ((3, 8, 1, 2895), (5, 300, 257, 2895), (2, 1100, 1024, 1500), (1, 1536, 1536, 2895),
                              (7, 40, 33, 60), (4, 600, 513, 2895)):
        for M, S in MS:
            q = torch.randint(-qa, qa + 1, (B, 1, 16, 128), generator=g)
            K = torch.randint(-2895, 2896, (B, maxlen, 8, 128), generator=g).to(torch.int16)
            V = torch.randint(-32767, 32768, (B, maxlen, 8, 128), generator=g).to(torch.int16)
            K[0, :Sx // 2] = K[0, 0]                     # ties in the max
            V[-1] = 32767
            q[-1, 0, :2] = 2895; K[-1, :, :1] = 2895       # aligned: score 128 2895^2 just under 2^30
            q[-1, 0, 2] = -2895; K[-1, 1::2, 1] = -2895
            ref = IM.IntModel.attention(ns, q, K[:, :Sx], V[:, :Sx], Sx - 1, M, S)
            dev = MK.attn_decode(q.to(DEV), K.to(DEV), V.to(DEV), expm, Sx, M, S)
            assert torch.equal(dev.cpu(), ref), (B, maxlen, Sx, M, S)
            n += ref.numel()
            if hl is not None:      # attention + normalize in one launch == attn_decode then normalize_h (twice:
                a, sa, s0a = MK.normalize_h(dev.view(B, 2048), t_o, hl, False)      # the row counters must reset)
                for _ in range(2):
                    b_, sb, s0b = MK.attn_decode_nh(q.to(DEV), K.to(DEV), V.to(DEV), expm, Sx, M, S, t_o, hl)
                    for u, v in ((a.Xc, b_.Xc), (a.lst, b_.lst), (a.lr, b_.lr), (sa, sb), (s0a, s0b)):
                        assert torch.equal(u.cpu(), v.cpu()), ("attn_decode_nh", B, maxlen, Sx, M, S)
                nh += B
    # V skip (decode skips a V row only if P = 0 in BOTH q heads of the KV head). Head 2hk looks at dim 0, head 2hk+1
    # at dim 1; each key is live (+2895) or dead (-2895: score gap 2 2895^2, e = 0) per head independently, so keys
    # dead in one head only must still be read; keys dead in both have V at the int16 extreme. Graded cases: dim 0
    # uniform in [-2895, 2895] (e > 0 but P rounding to 0 for many keys). Contexts below and above 16 simdgroups.
    nz = n1 = 0
    for B, Sx, graded in ((2, 5, 0), (3, 16, 0), (2, 40, 0), (1, 700, 0), (2, 64, 1), (1, 900, 1)):
        M, S = MS[1]
        q = torch.zeros((B, 1, 16, 128), dtype=torch.int64)
        q[:, :, 0::2, 0] = 2895
        q[:, :, 1::2, 1] = 2895
        K = torch.zeros((B, Sx, 8, 128), dtype=torch.int16)
        h0 = torch.rand((B, Sx, 8), generator=g) < 0.3
        h1 = torch.rand((B, Sx, 8), generator=g) < 0.3
        h0[:, Sx // 2] = True; h1[:, Sx // 3] = True              # at least one live key per head
        if graded:
            K[..., 0] = torch.randint(-2895, 2896, (B, Sx, 8), generator=g).to(torch.int16)
            K[..., 1] = torch.randint(-2895, 2896, (B, Sx, 8), generator=g).to(torch.int16)
        else:
            K[..., 0] = torch.where(h0, 2895, -2895).to(torch.int16)
            K[..., 1] = torch.where(h1, 2895, -2895).to(torch.int16)
        V = torch.randint(-32767, 32768, (B, Sx, 8, 128), generator=g).to(torch.int16)
        dead = ~h0 & ~h1
        ref = IM.IntModel.attention(ns, q, K, V, Sx - 1, M, S)
        if not graded:
            V[dead] = 32767
            ref = IM.IntModel.attention(ns, q, K, V, Sx - 1, M, S)
            V2 = V.clone(); V2[dead] = -32767                     # the both-dead keys really have P = 0 in the reference
            assert torch.equal(IM.IntModel.attention(ns, q, K, V2, Sx - 1, M, S), ref), ("dead keys not dead", B, Sx)
            V3 = V.clone(); V3[~h0 & h1] = 0                      # keys dead in head 0 only do matter
            assert not torch.equal(IM.IntModel.attention(ns, q, K, V3, Sx - 1, M, S), ref), ("one-head keys inert", B, Sx)
            nz += int(dead.sum()); n1 += int((h0 ^ h1).sum())
        dev = MK.attn_decode(q.to(DEV), K.to(DEV), V.to(DEV), expm, Sx, M, S)
        assert torch.equal(dev.cpu(), ref), ("V skip", B, Sx, graded)
    print(f"ok attn_decode: {n} outputs equal" + (f"; attn_decode_nh: {nh} rows equal" if hl is not None else "")
          + f"; V-skip cases equal ({nz} keys dead in both heads, {n1} in one)")


def test_lin_epilogues():
    g = torch.Generator().manual_seed(5)
    n = 0
    for R, N in ((1, 7), (37, 1024), (130, 3072)):
        acc = torch.randint(-(1 << 24) + 1, 1 << 24, (R, N), generator=g)
        acc[0, :3] = torch.tensor([0, (1 << 24) - 1, -(1 << 24) + 1])
        m = torch.randint(1 << 13, 1 << 30, (N,), generator=g)
        sh = torch.randint(20, 40, (N,), generator=g)
        half = torch.ones_like(sh) << (sh - 1)
        ref = (acc * m + half) >> sh
        a = MK.lin_n(acc.float().to(DEV), m.to(DEV), sh.to(DEV)).cpu()
        b = MK.lin_n(acc.float().to(DEV), m.to(DEV), sh.to(DEV), int32=True).cpu()
        assert torch.equal(a, ref) and torch.equal(b, ref.to(torch.int32)), (R, N)
        s_ = torch.randint(1, 1 << 20, (R, 1), generator=g)
        s0 = torch.randint(0, 12, (R, 1), generator=g)
        m2 = torch.randint(1 << 13, 1 << 14, (N,), generator=g)
        sh2 = torch.randint(0, 50, (N,), generator=g)           # sh - s0 <= 0 on some entries (left shift)
        ref = O.requant(acc * s_ * m2, sh2 - s0)
        if hasattr(MK, "lin_u"):
            c = MK.lin_u(acc.float().to(DEV), s_.to(DEV), s0.to(DEV), m2.to(DEV), sh2.to(DEV)).cpu()
            assert torch.equal(c, ref), (R, N)
        x = torch.randint(-(1 << 31) + 1, 1 << 31, (R, N), generator=g)
        sat = (1 << 31) - 1
        ref2 = (x + ref).clamp(-sat, sat)
        c = MK.lin_u_res(acc.float().to(DEV), s_.to(DEV), s0.to(DEV), m2.to(DEV), sh2.to(DEV), x.to(DEV), sat).cpu()
        assert torch.equal(c, ref2), ("lin_u_res", R, N)
        n += 3 * acc.numel()
    print(f"ok lin_n / lin_n32 / lin_u / lin_u_res: {n} values equal")


def test_cdf_search():
    """Metal cdf_search against xfast.search on CPU, with real logits (one decode step of the model) and offsets at
    the ends of the window, plus random logits."""
    import intmodel as IM, xfast
    m = IM.IntModel("cpu")
    g = torch.Generator().manual_seed(6)
    tok = torch.randint(0, 150000, (4, 9), generator=g)
    hid, _ = m.prefill(tok)
    lgs = [m.logits(hid.reshape(-1, 1024)),
           torch.randint(-(1 << 20), 1 << 20, (16, 151669), generator=g, dtype=torch.int64).to(torch.int32)]
    lgs[1][0] = 0; lgs[1][1, 77] = 1 << 22
    tab = m.exp_cdf
    n = 0
    for lg in lgs:
        R = lg.shape[0]
        w = torch.randint(1 << 16, 1 << 32, (R,), generator=g) + 1
        off = (torch.rand(R, generator=g, dtype=torch.float64) * w.double()).long().clamp(max=w - 1)
        off[0] = 0; off[1] = w[1] - 1
        ref = xfast.search(lg, tab, w, off, True)
        dev = MK.cdf_search(lg.to(DEV), tab.to(DEV), w.to(DEV), off.to(DEV))
        for a, b, name in zip(dev, ref, ("s", "lo", "hi")):
            assert torch.equal(a.cpu(), b), name
        import intcdf
        tk = torch.randint(0, lg.shape[1], (R,), generator=g)
        tk[0] = 0; tk[1] = lg.shape[1] - 1
        ref = intcdf.bounds_rows(lg, tk, tab, True)
        dev = MK.cdf_bounds(lg.to(DEV), tab.to(DEV), tk.to(DEV))
        for a, b, name in zip(dev, ref, ("lo", "hi")):
            assert torch.equal(a.cpu(), b), "bounds " + name
        n += R
    print(f"ok cdf_search / cdf_bounds: {n} rows equal (s, lo, hi; lo, hi for given tokens)")


def test_gemm_i16(m=None):
    """int16 GEMM with the lin_n epilogue against the fp32 GEMM + epilogue, on real weights (layers 0 and 27, LM head)
    and normalize outputs of random rows (M = 1 .. 37)."""
    import intmodel as IM
    m = m or IM.IntModel(DEV)
    g = torch.Generator().manual_seed(7)
    n = 0
    for M in (1, 5, 8, 21, 37):
        for lin, t, K, i32 in [(m.layers[l][k], tt, K, False) for l in (0, 27)
                               for k, tt, K in (("qkv", m.t_dm, 1024), ("o", m.t_o, 2048), ("down", m.t_ff, 3072))] + \
                              [(m.head, m.t_dm, 1024, True)]:
            x = (torch.randint(-(1 << 30), 1 << 30, (M, K), generator=g) >> torch.randint(0, 28, (M, 1), generator=g)).to(DEV)
            Xf, s_, s0 = MK.normalize(x, t, f32=True)
            X16, s2, s02 = MK.normalize16(x, t)
            assert torch.equal(X16.float(), Xf) and torch.equal(s_, s2) and torch.equal(s0, s02)
            a = MK.lin_n(torch.matmul(Xf, lin.w.t()), lin.m, lin.sh, int32=i32)
            b = MK.gemm_lin_n(X16, lin.w.to(torch.int16), lin.m, lin.sh, int32=i32)
            assert torch.equal(a.cpu(), b.cpu()), (M, K, i32)
            if M <= 32:
                c = MK.lin_n(MK.gemm_sm(Xf, lin.w.to(torch.int16)), lin.m, lin.sh, int32=i32)
                assert torch.equal(a.cpu(), c.cpu()), ("gemm_sm", M, K, i32)
            n += a.numel()
    print(f"ok gemm_i16: {n} values equal")


def test_gemm_h(m=None):
    """Half GEMM on the matrix units (gemm_h) against fp64 on the CPU: real weights (layers 0 and 27, LM head) with
    normalize outputs of random rows and rows with planted entries above 2048 (in D and outside it, up to 3 per row),
    and all-positive rows and weights whose products add up to 0.98 .. 1 times 2^24 (an accumulator below fp32 fails)."""
    if MK.lib_t() is None:
        print("skip gemm_h: no Metal 4 tensor ops")
        return
    import intmodel as IM
    m = m or IM.IntModel(DEV)
    g = torch.Generator().manual_seed(9)
    n = 0
    lins = [(m.layers[l][k], tt, K, hot) for l in (0, 27) for k, tt, K, hot in
            (("qkv", m.t_dm, 1024, MK.HOT_DIMS), ("o", m.t_o, 2048, ()), ("gu", m.t_dm, 1024, MK.HOT_DIMS),
             ("down", m.t_ff, 3072, ()))] + [(m.head, m.t_dm, 1024, MK.HOT_DIMS)]
    for lin, t, K, hot in lins:
        hl = MK.HalfLin(lin.w, hot)
        W = lin.w.cpu().double()
        for M in (1, 21, 64, 300):
            x = (torch.randint(-(1 << 30), 1 << 30, (M, K), generator=g) >> torch.randint(0, 28, (M, 1), generator=g))
            k = torch.randint(0, K, (M, 3), generator=g)
            x[torch.arange(M)[:, None], k] = torch.randint(1 << 33, 1 << 34, (M, 3), generator=g) * (1 - 2 * (k % 2))
            x[:M // 2, 35] = 1 << 34
            X, _, _ = MK.normalize(x.to(DEV), t, f32=True)
            assert int((X.abs() > 2048).sum()) > 0
            ref = X.cpu().double() @ W.t()
            assert torch.equal(MK.gemm_h(X, hl).cpu().double(), ref), (K, M)
            n += ref.numel()
    for M, N, K in ((64, 256, 1024), (512, 1024, 3072)):    # all products >= 0, sum just under 2^24
        X = torch.randint(100, 129, (M, K), generator=g).double()
        X = (X * (4095 / X.norm(dim=1, keepdim=True))).floor()
        w = X[torch.randint(0, M, (N,), generator=g)]          # w_j = some row of X: max sum ||X_i||^2 ~ 0.99 2^24
        ref = X @ w.t()
        assert 0.98 * 2 ** 24 < float(ref.max()) < 2 ** 24, float(ref.max()) / 2 ** 24
        hl = MK.HalfLin(w.float().to(DEV))
        assert torch.equal(MK.gemm_h(X.float().to(DEV), hl).cpu().double(), ref), ("positive", M, N, K)
        n += ref.numel()
    print(f"ok gemm_h: {n} values equal")


def _clamp_set(hx):
    """The clamp list of an HX as a set per row ((index, residual) pairs; the kernels fill it through an atomic
    counter, so the order varies; acc_fix adds the terms exactly in any order). Asserts at most 3 entries."""
    lst, lr = hx.lst.cpu(), hx.lr.cpu()
    assert int(lst[:, 0].max()) <= 3
    return [sorted((int(lst[r, 1 + j]), int(lr[r, j])) for j in range(int(lst[r, 0]))) for r in range(lst.shape[0])]


def test_split_k(m=None):
    """Split-K decode GEMMs (_gemm_h with KS_NARROW / KS_WIDE) and the epilogues' acc_fix (int32 sum of the partials):
    (1) every partial is an integer and the partials add up to the unsplit product, with a +2^22 / -2^22 pair of terms
    on both sides of a chunk boundary, for M in 1..65 and ks in 1, 2, 4, 8; (2) gu_silu_norm_h and lin_u_res_norm_h on
    real weights give the same outputs for every split."""
    if MK.lib_t() is None:
        print("skip split_k: no Metal 4 tensor ops")
        return
    import intmodel as IM
    m = m or IM.IntModel(DEV)
    g = torch.Generator().manual_seed(12)
    saved = (MK.KS_NARROW, MK.KS_WIDE)
    n = ncl = 0
    try:
        for N, K in ((1024, 2048), (1024, 3072), (4096, 1056), (6144, 1056)):
            for M in (1, 16, 17, 21, 64, 65):
                for ks in (1, 2, 4, 8):
                    MK.KS_NARROW, MK.KS_WIDE = ks, ks
                    kr = (ks if M <= 64 else 4) if N <= 1024 else (ks if M <= 64 else 1)   # _gemm_h's split rule
                    Kc = ((K + kr - 1) // kr + 31) // 32 * 32
                    A = torch.randint(-40, 41, (M, K), generator=g).double()
                    B = torch.randint(-40, 41, (N, K), generator=g).double()
                    c = min(Kc, K - 1)                       # terms c - 1 and c: the last of chunk 0, the first of chunk 1
                    A[:, c - 1] = 2048; A[:, c] = 2048; B[:, c - 1] = 2048; B[:, c] = -2048
                    C = MK._gemm_h(A.half().to(DEV), B.half().to(DEV), M, N, K).cpu().double()
                    assert bool((C == C.round()).all()) and float(C.abs().max()) < 2 ** 24, (N, K, M, ks)
                    assert torch.equal(C.sum(0), A @ B.t()), (N, K, M, ks)
                    assert C.shape[0] == (K + Kc - 1) // Kc, ("split rule", N, K, M, ks, C.shape[0])
                    if C.shape[0] > 1:                # the +2^22 / -2^22 pair really is split across chunks 0, 1
                        assert torch.equal(C[0] - (A[:, :c] @ B[:, :c].t()), torch.zeros_like(C[0])), ("chunk 0", N, K, M, ks)
                    n += C.numel()
        x0 = torch.randint(-(1 << 24), 1 << 24, (64, 1024), generator=g)
        k = torch.randint(0, 1024, (64, 3), generator=g)                  # 1 .. 3 spikes per row: clamped entries
        nsp = torch.randint(1, 4, (64,), generator=g)
        for r in range(64):
            x0[r, k[r, :nsp[r]]] = (1 << 34) * (1 - 2 * (r % 2))
        for l in (0, 27):
            p = m.layers[l]
            for M in (1, 17, 21, 64):
                x = x0[:M].to(DEV)
                hx, _, _ = MK.normalize_h(x, m.t_dm, p["gu"].hl, False)
                outs = []
                for ks in (1, 2, 4, 8):
                    MK.KS_NARROW, MK.KS_WIDE = 1, ks
                    hh, s_, s0 = MK.gu_silu_norm_h(MK.gemm_hx(hx), hx, p["gu"].m, p["gu"].sh, m.sig, m.t_ff, p["down"].hl, False)
                    MK.KS_NARROW, MK.KS_WIDE = ks, 1
                    xo, ho = MK.lin_u_res_norm_h(MK.gemm_hx(hh), hh, s_, s0, p["down"].m, p["down"].sh, x, IM.SAT, m.t_dm,
                                                 p["qkv"].hl, False)
                    outs.append([t.cpu().clone() for t in (hh.Xc, s_, s0, xo, ho.Xc)] + [_clamp_set(hh), _clamp_set(ho)])
                    ncl += sum(len(x) for x in outs[-1][-2] + outs[-1][-1])
                names = ("hh.Xc", "s", "s0", "xo", "ho.Xc", "hh clamp list", "ho clamp list")
                for ks, o in zip((2, 4, 8), outs[1:]):
                    bad = [nm for nm, u, v in zip(names, outs[0], o) if not (u == v if isinstance(u, list) else torch.equal(u, v))]
                    assert not bad, ("epilogue split", l, M, ks, bad)
                n += M
    finally:
        MK.KS_NARROW, MK.KS_WIDE = saved
    assert ncl > 0, "no clamped entries: the clamp-list part of acc_fix was not exercised"
    print(f"ok split_k: {n} values / rows equal for ks 1, 2, 4, 8 ({ncl} clamp-list entries)")


def test_attention_ph_poison():
    """test_attention_ph with every new float buffer pre-filled with 1000.0 (XPLAT_POISON), for several P.V tile
    shapes: softmax_ci2 writes P only up to the key limit of the row's gemm_pv tile (cf39d91); a drift between the two
    limit formulas would read garbage and fail here."""
    if MK.lib_t() is None:
        print("skip attention_ph_poison: no Metal 4 tensor ops")
        return
    saved = (MK.POISON, MK.PV_TILE)
    try:
        MK.POISON = True
        for tile in ((32, 64, 2), (64, 32, 2), (64, 64, 4), (32, 32, 1)):
            MK.PV_TILE = tile
            test_attention_ph()
    finally:
        MK.POISON, MK.PV_TILE = saved
    print("ok attention_ph_poison: P.V tiles 32x64s2, 64x32s2, 64x64s4, 32x32s1 with poisoned buffers")


def test_attention_ph():
    """Prefill attention on the matrix units (attention_ph) against the int64 CPU attention: random q, k (|.| < 2000,
    so ||q|| ||k|| < 2^30) and full-range v, keys before the chunk (pos0 > 0), several query chunks, batch steps."""
    if MK.lib_t() is None:
        print("skip attention_ph: no Metal 4 tensor ops")
        return
    import intmodel as IM
    m = IM.IntModel(DEV)
    ref = IM.IntModel("cpu", attn="int")
    p = m.layers[5]
    g = torch.Generator().manual_seed(11)
    n = 0
    for B, T, pos0, el in ((3, 600, 300, 1 << 26), (2, 300, 0, 1 << 20), (1, 70, 1000, 1 << 26)):
        Q = torch.randint(-2000, 2000, (B, T, 16, 128), generator=g)
        K = torch.randint(-2000, 2000, (B, pos0 + T, 8, 128), generator=g).to(torch.int16)
        V = torch.randint(-32767, 32768, (B, pos0 + T, 8, 128), generator=g).to(torch.int16)
        a = MK.attention_ph(Q.to(DEV), K.to(DEV), V.to(DEV), pos0, m.exp_att, p["M"], p["S"], el).cpu()
        r = ref.attention(Q, K, V, pos0, p["M"], p["S"])
        assert torch.equal(a, r), (B, T, pos0)
        n += a.numel()
    # edge values of the int8 split (gemm_score_i8: high byte -128 / 127, low byte 0 / 255): one large component per
    # row (small noise elsewhere only when it is <= 32640, so ||q|| ||k|| < 2^30 still holds)
    E = torch.tensor([32767, -32767, 32640, -32640, 32512, -32513, 255, -256, 128, -129, -1, 0, 1])

    def edge(shape):
        x = torch.zeros(shape, dtype=torch.int64)
        v = E[torch.randint(0, len(E), shape[:-1], generator=g)]
        x += torch.where(v.abs()[..., None] <= 32640, torch.randint(-50, 51, shape, generator=g), 0)
        x.scatter_(-1, torch.randint(0, 128, shape[:-1] + (1,), generator=g), v[..., None])
        return x
    for B, T, pos0 in ((2, 300, 40), (1, 64, 0)):
        Q, K = edge((B, T, 16, 128)), edge((B, pos0 + T, 8, 128)).to(torch.int16)
        V = torch.randint(-32767, 32768, (B, pos0 + T, 8, 128), generator=g).to(torch.int16)
        a = MK.attention_ph(Q.to(DEV), K.to(DEV), V.to(DEV), pos0, m.exp_att, p["M"], p["S"], 1 << 26).cpu()
        r = ref.attention(Q, K, V, pos0, p["M"], p["S"])
        assert torch.equal(a, r), ("edge", B, T, pos0)
        n += a.numel()
    print(f"ok attention_ph: {n} outputs equal (int8 scores: {MK.SCORE_I8})")


def test_layer_fusion():
    """MPS layer kernels (qkv_fused, lin_u_res_norm, gu_silu_norm): forward output and KV cache equal to the unfused
    kernel path (XPLAT_LAYER_FUSE=0), prefill of 40 tokens then 6 decode steps, batch 3."""
    import intmodel as IM
    m = IM.IntModel(DEV)
    g = torch.Generator().manual_seed(8)
    tok = torch.randint(0, 150000, (3, 46), generator=g).to(DEV)
    outs, caches = [], []
    for fuse in ("1", "0"):
        os.environ["XPLAT_LAYER_FUSE"] = fuse
        c = m.new_cache(3, 46)
        o = [m.forward(tok[:, :40], c)] + [m.forward(tok[:, t:t + 1], c) for t in range(40, 46)]
        outs.append(torch.cat(o, 1).cpu()); caches.append((torch.stack(c.K).cpu(), torch.stack(c.V).cpu()))
    os.environ.pop("XPLAT_LAYER_FUSE")
    assert torch.equal(outs[0], outs[1]), "hidden states differ"
    assert torch.equal(caches[0][0], caches[1][0]) and torch.equal(caches[0][1], caches[1][1]), "KV cache differs"
    print(f"ok layer fusion: hidden {tuple(outs[0].shape)} and KV cache equal")


def bench():
    x = torch.randint(-(1 << 24), 1 << 24, (64, 1024), dtype=torch.int64, device=DEV)
    for name, f in (("metal", lambda: MK.normalize(x, 4079)), ("torch", lambda: torch_normalize(x, 4079))):
        f(); torch.mps.synchronize(); t0 = time.time()
        for _ in range(50):
            f()
        torch.mps.synchronize()
        print(f"{name} normalize [64, 1024]: {(time.time() - t0) / 50 * 1000:.2f} ms")


if __name__ == "__main__":
    test_normalize()
    test_qk_rope()
    test_silu_mul()
    test_attn_decode()
    test_lin_epilogues()
    test_cdf_search()
    if DEV == "mps":
        test_idiv()
        test_gemm_i16()
        test_gemm_h()
        test_split_k()
        test_attention_ph()
        test_attention_ph_poison()
        test_layer_fusion()
        bench()
