"""Fused CPU layer pieces for the CPU engine (cpu.py): the same integer program as iv2 / iv3 / cpu.py's eager ops, written as
pure tensor functions so torch.compile (inductor, C++ with OpenMP) runs each chain of int64 elementwise ops as one loop
instead of one memory pass per op. Integer ops give the same result in any fusion or order, so the bytes are the eager
path's; cpu.IV2CPU still checks that on a random batch when it starts and keeps the eager path on any difference or error.

intops.isqrt's bitwise fallback (taken only when its fp32 guess fails, which no input reaches in practice) is not
compiled: the compiled code returns a flag instead and cpu.py reruns that step on the eager ops.

Per layer: pre(x) -> (q8, SH, k, v) (norm, qkv GEMM, q / k norm and RoPE, int8 q rows) and post(x, o) -> x (o GEMM and
residual, norm, gate / up GEMM, SiLU product, down GEMM: block-scaled D8 or a dynamic int8 site, residual); attention's
soft (scores to P) and fin (P . V sums to o) around the fp32 matmuls, which stay eager. Every per-layer number is a tensor argument, so all layers share one compiled graph.
"""
import torch

from .iv2 import F32, HD, I64, QMAX, SAT, TQ

I8 = torch.int8


# ------------------------------------------------------------------ integer primitives (intops.py on a CPU)
def bitlen(m):
    thr = torch.ones(63, dtype=I64) << torch.arange(63, dtype=I64)
    return (m.unsqueeze(-1) >= thr).sum(-1)


def requant(prod, sh):
    right = sh.clamp(min=0)
    left = (-sh).clamp(min=0)
    half = (torch.ones_like(right) << right) >> 1
    return ((prod + half) >> right) << left


def fdiv(a, b):
    return torch.div(a, b, rounding_mode="floor")


def isqrt(n):
    """floor(sqrt(n)) as intops.isqrt (the unique integer, so any exact method gives the same result): fp32 guess, one
    integer Newton step (then at most 1 off), one correction each way -> (s, bad); bad true where s is not floor(sqrt(n))
    (the caller then reruns the step on the eager ops, whose bitwise fallback is not compiled). Fewer corrections than
    intops: each round uses s several times and inductor inlines them, so three rounds made minutes of codegen."""
    g = torch.sqrt(n.to(F32)).to(I64).clamp(min=1)
    s = (g + fdiv(n, g)) >> 1
    s = s - (s * s > n).to(I64)
    s = s + ((s + 1) * (s + 1) <= n).to(I64)
    return s, ((s * s > n) | ((s + 1) * (s + 1) <= n)).any()


def normalize(x, t):
    m = x.abs().amax(-1, keepdim=True)
    s0 = (bitlen(m) - 18).clamp(min=0)
    xs = x >> s0
    s, bad = isqrt((xs * xs).sum(-1, keepdim=True))
    R = fdiv(torch.full_like(s, t << 30), s + 1)
    return (xs * R + (1 << 29)) >> 30, bad


def req8(u):
    a = u.abs()
    M = a.amax(-1, keepdim=True).clamp(min=1)
    return torch.sign(u) * fdiv(a * 254 + M, 2 * M), M


def rowscale(v):
    rs0 = (bitlen(v) - 16).clamp(min=0)
    return v >> rs0, rs0


def norm8(x, Gn):
    """iv2.IntV2M.norm8 -> (X8, rs, rs0)"""
    m = x.abs().amax(-1, keepdim=True)
    s0 = (bitlen(m) - 18).clamp(min=0)
    xs = x >> s0
    n, bad = isqrt((xs * xs).sum(-1, keepdim=True))
    X, M = req8(xs * Gn)
    rs, rs0 = rowscale(fdiv(M << 16, n + 1))
    return X, rs, rs0, bad


def norm8s(x, Gn, mN, shN):
    """iv3.IntV3M.norm8s (static: rs = 1, rs0 = 0) -> X8; mN, shN 0-d int64 tensors"""
    s0 = (bitlen(x.abs().amax(-1, keepdim=True)) - 18).clamp(min=0)
    xs = x >> s0
    n, bad = isqrt((xs * xs).sum(-1, keepdim=True))
    R = fdiv((torch.zeros_like(n) + mN) << 30, n + 1)
    y = (xs * R + (1 << 15)) >> 16
    return ((y * Gn + ((torch.ones_like(shN) << shN) >> 1)) >> shN).clamp(-127, 127), bad


def qk(raw, Gn, mm, sh, lim, c, s):
    """cpu.IV2CPU._qk: raw [R, heads, 128], c / s the RoPE rows [R, 1, 64]"""
    Xn, bad = normalize(raw, TQ)
    X = (Xn * Gn + (1 << 13)) >> 14
    a, b = X[..., :HD // 2], X[..., HD // 2:]
    R = torch.cat([(a * c - b * s + (1 << 13)) >> 14, (b * c + a * s + (1 << 13)) >> 14], -1)
    return requant(R * mm, sh).clamp(-lim, lim), bad


def silu_mul(g, u, sig):
    a = g.abs()
    idx = (a >> 6).clamp(max=1024)
    fr = torch.where(idx >= 1024, torch.zeros_like(a), a & 63)
    s0 = sig[idx]
    sg = s0 + (((sig[idx + 1] - s0) * fr + 32) >> 6)
    sg = torch.where(g < 0, 65536 - sg, sg)
    return (((g * sg + (1 << 15)) >> 16) * u + (1 << 11)) >> 12


def mm8(X8, wt):
    return torch._int_mm(X8.to(I8), wt).to(I64)


# ------------------------------------------------------------------ the two halves of a layer
def pre_a(x, G1, mN, shN, wqkv, mqkv, shqkv, static):
    """the attention input: norm (static or row-scaled) and the qkv GEMM -> qkv [R, (H + 2 hk) 128], isqrt miss flag"""
    if static:
        X1, b0 = norm8s(x, G1, mN, shN)
        return requant(mm8(X1, wqkv) * mqkv, shqkv), b0
    X1, rs, rs0, b0 = norm8(x, G1)
    return requant(mm8(X1, wqkv) * rs * mqkv, shqkv - rs0), b0


def pre_q(raw, Gq, mq, shq, c, s, SHp):
    """q heads raw [R, H, 128] -> q8 [R, H, 128], SH [R, H, 1], isqrt miss flag (qk at QMAX, then iv3.q8_rows)"""
    q, b = qk(raw, Gq, mq, shq, QMAX, c, s)
    e = (bitlen(q.abs().amax(-1, keepdim=True)) - 7).clamp(min=0)
    return requant(q, e).clamp(-127, 127), SHp - e, b


def pre_k(raw, Gk, mk, shk, c, s):
    """key heads raw [R, hk, 128] -> K (int grid, |.| <= 127), isqrt miss flag"""
    return qk(raw, Gk, mk, shk, 127, c, s)


def post(x, o, ev, wo, mo, sho, sa, G2, mN2, shN2, wgu, mgu, shgu, sig, wd, md, shd, static2, dblock, decap, wdb=None):
    """-> the residual after attention output and MLP (site a static; down: block-scaled D8 if dblock else a dynamic site)"""
    A = requant(o << ev, sa).clamp(-127, 127)
    x = (x + requant(mm8(A, wo) * mo, sho)).clamp(-SAT, SAT)
    if static2:
        X2, bad = norm8s(x, G2, mN2, shN2)
        gu = requant(mm8(X2, wgu) * mgu, shgu)
    else:
        X2, rs, rs0, bad = norm8(x, G2)
        gu = requant(mm8(X2, wgu) * rs * mgu, shgu - rs0)
    gg, u = gu.chunk(2, -1)
    h = silu_mul(gg, u, sig)
    if dblock:
        cap = 127 << decap
        hb = h.clamp(-cap, cap).unflatten(-1, (-1, dblock))                     # [R, nb, 128]
        e = (bitlen(hb.abs().amax(-1, keepdim=True)) - 7).clamp(min=0)        # [R, nb, 1]
        d8 = requant(hb, e).clamp(-127, 127)
        if wdb is not None:                                   # one fp32 batched matmul (block sums < 2^24: exact)
            acc = (torch.bmm(d8.permute(1, 0, 2).to(F32), wdb).to(I64) << e.permute(1, 0, 2)).sum(0)
        else:
            acc = None
            for j in range(hb.shape[-2]):
                a = mm8(d8[:, j].contiguous(), wd[j * dblock:(j + 1) * dblock]) << e[:, j]
                acc = a if acc is None else acc + a
        y = requant(acc * md, shd)
    else:
        A8, M = req8(h)
        rs, rs0 = rowscale(M)
        y = requant(mm8(A8, wd) * rs * md, shd - rs0)
    return (x + y).clamp(-SAT, SAT), bad


# ------------------------------------------------------------------ per-model driver
def kernel_threads():
    """OpenMP threads of the compiled kernels: the caller's torch thread count (cpu.py sets it to the physical cores).
    One team size for the GEMMs and these kernels: with two sizes the default (spinning) OpenMP threads of one team hold
    the cores the other needs (Xeon 8468V, 16 slots x 1 row: 4.3 s a step with 16 + 32 threads, 0.075 s with 16 + 16)."""
    return torch.get_num_threads()


class Fused:
    """Compiled pre / post of every layer of an iv3.IntV3M on the CPU. ok is False when torch.compile is missing or
    fails, or when the check against the eager ops (one random batch through every layer) differs: then cpu.py keeps
    its eager ops."""

    def __init__(self, m):
        self.m = m
        t = lambda v: torch.as_tensor(v, dtype=I64)
        self.args, self.wdb = [], []
        for l, p in enumerate(m.layers):
            s1, s2, sa, sd = p["static"]
            n1 = p.get("n1") or (0, 0)
            n2 = p.get("n2") or (0, 0)
            if not sa:
                raise NotImplementedError("dynamic site a")
            pa = (m.cos, m.sin, p["G1"], t(n1[0]), t(n1[1]), p["qkv"].wt, p["qkv"].m, p["qkv"].sh, p["Gq"], t(p["mq"]),
                  t(p["shq"]), p["Gk"], t(p["mk"]), t(p["shk"]), t(p["SH"]), bool(s1), int(m.nh), int(m.hk(l)))
            pb = (p["ev"], p["o"].wt, p["o"].m, p["o"].sh, t(p["sa"]), p["G2"], t(n2[0]), t(n2[1]), p["gu"].wt, p["gu"].m,
                  p["gu"].sh, m.sig, p["down"].wt, p["down"].m, p["down"].sh, bool(s2), int(m.dblock or 0),
                  int(getattr(m, "decap", 0)))
            for lin in (p["qkv"], p["o"], p["gu"], p["down"]):
                if not lin.int_mm:
                    raise NotImplementedError("fp32 GEMMs")
            self.args.append((pa, pb))
            self.wdb.append(p["down"].wt.view(-1, m.dblock, p["down"].wt.shape[1]).to(F32).contiguous() if m.dblock else None)
        self._raw = dict(_pre_a=pre_a, _pre_q=pre_q, _pre_k=pre_k, _post=post, _soft_kp=soft_kp, _fin=fin,
                         _logits_post=logits_post, _head_tf=head_tf)

    def __getattr__(self, k):
        """the compiled functions, compiled on first use: torch.compile imports dynamo and inductor (5 s), which the
        native kernels (cpu_kern) never need"""
        raw = self.__dict__.get("_raw", {})
        if k not in raw:
            raise AttributeError(k)
        cc = lambda f: torch.compile(f, dynamic=True, options={"cpp.threads": kernel_threads()})
        v = [cc(raw[k]), cc(raw[k])] if k == "_head_tf" else cc(raw[k])                # _head_tf: per mode
        setattr(self, k, v)
        return v

    # Each compiled function sees one graph: torch.compile specialises sizes 0 / 1 and strides, so a batch of one (one
    # row, one slot, one key) is padded to two and every input is contiguous; outputs are cut back.
    def pre(self, l, x, rpos):
        """-> q8 [R, H, 128], SH [R, H, 1], k [R, hk, 128] (int grid), v [R, hk, 128]. Three graphs (pre_a, pre_q, pre_k):
        one graph of all of it takes minutes to generate (inductor's codegen grows faster than the graph)."""
        (cos, sin, G1, mN, shN, wqkv, mqkv, shqkv, Gq, mq, shq, Gk, mk, shk, SHp, static, H, hk) = self.args[l][0]
        n = x.shape[0]
        if n == 1:
            x, rpos = _two(x), _two(rpos)
        R = x.shape[0]
        qkv, b0 = self._pre_a(x.contiguous(), G1, mN, shN, wqkv, mqkv, shqkv, static)
        c, s = cos[rpos][:, None, :].contiguous(), sin[rpos][:, None, :].contiguous()
        q8, SH, b1 = self._pre_q(qkv[:, :H * HD].reshape(R, H, HD).contiguous(), Gq, mq, shq, c, s, SHp)
        k, b2 = self._pre_k(qkv[:, H * HD:(H + hk) * HD].reshape(R, hk, HD).contiguous(), Gk, mk, shk, c, s)
        if b0 or b1 or b2:
            raise Inexact
        v = qkv[:, (H + hk) * HD:].clamp(-127, 127).reshape(R, hk, HD)
        return q8[:n], SH[:n], k[:n], v[:n]

    def post(self, l, x, o):
        n = x.shape[0]
        if n == 1:
            x, o = _two(x), _two(o)
        y, bad = self._post(x.contiguous(), o.contiguous(), *self.args[l][1], self.wdb[l] if n <= 256 else None)
        if bad:
            raise Inexact
        return y[:n]

    def soft_kp(self, sf, kp, prow, wh, sinks, SH):
        b, n = sf.shape[0], sf.shape[-1]
        if b == 1:
            sf, kp, prow, SH = _two(sf), _two(kp), _two(prow), _two(SH)
        if n == 1:                                       # an invisible key (position -1): P = 0 there, sums unchanged
            sf = torch.cat([sf, torch.zeros_like(sf)], -1)
            kp = torch.cat([kp, torch.full_like(kp, -1)], -1)
        ph, pl, l_ = self._soft_kp(sf.contiguous(), kp.contiguous(), prow.contiguous(), wh.contiguous(), sinks,
                                   SH.contiguous())
        return ph[:b, ..., :n], pl[:b, ..., :n], l_[:b]

    def fin(self, a_hi, a_lo, l_):
        b = a_hi.shape[0]
        if b == 1:
            a_hi, a_lo, l_ = _two(a_hi), _two(a_lo), _two(l_)
        return self._fin(a_hi.contiguous(), a_lo.contiguous(), l_.contiguous())[:b]

    def logits_post(self, tf, mv, hr, s):
        n = tf.shape[0]
        if n == 1:
            tf, hr, s = _two(tf), _two(hr), _two(s)
        return self._logits_post(tf.contiguous(), mv.contiguous(), hr.contiguous(), s.contiguous())[:n]


    def head_tf(self, tf, mv, hr, s, kp, dd, Lm, exp_cdf, mode):
        n = tf.shape[0]
        assert tf.shape[1] < 1 << SEARCH_STEPS, tf.shape
        if n == 1:
            tf, hr, s, kp, dd, Lm = (_two(t) for t in (tf, hr, s, kp, dd, Lm))
        return self._head_tf[mode](tf.contiguous(), mv.contiguous(), hr.contiguous(), s.contiguous(), kp.contiguous(),
                                   dd.contiguous(), Lm.contiguous(), exp_cdf, mode)[:n]


def _two(t):
    """a batch of one as two copies along dim 0"""
    return torch.cat([t, t])


class Inexact(Exception):
    """An integer sqrt guess missed (the eager ops' bitwise fallback is not compiled): rerun the step eagerly."""


# ------------------------------------------------------------------ attention (iv2.IntV2M._softmax_pv around its P . V matmuls)
def soft_kp(sf, kp, prow, wh, sinks, SH):
    """soft with the mask built here: key positions kp [b, 1, 1, n] (-1 empty), row positions prow [b, 1, R, 1] (-1
    padding), window wh (per KV head [1, HK, 1, 1] or 0-d; 2^40 global) and sinks: a row at p sees key k when
    0 <= k <= p and (k >= p - wh + 1 or k < sinks) (cpu.IV2CPU._attend_batch's vis)"""
    vis = (kp >= 0) & (kp <= prow) & ((kp >= prow - (wh - 1)) | (kp < sinks))
    return soft(sf, vis, SH)


def soft(sf, vis, SH):
    """fp32 scores sf (integers; iv3's int8 q . K) [.., R, n], vis bool, SH int64 [.., R, 1] -> ph, pl fp32 (P >> 6,
    P & 63) and l = max(1, sum P)"""
    from .iv2 import POLY
    C1, C2, C3 = POLY
    s = sf.to(I64)
    m = torch.where(vis, s, torch.full_like(s, -(1 << 62))).amax(-1, keepdim=True)
    d = m - torch.where(vis, s, m)
    dd = torch.where(SH >= 0, d >> SH.clamp(min=0), d << (-SH).clamp(min=0))
    e, f = dd >> 6, dd & 63
    y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6)
    P = ((y >> 3).clamp(max=4095) >> e.clamp(max=31)) * vis
    return (P >> 6).to(F32), (P & 63).to(F32), P.sum(-1, keepdim=True).clamp(min=1)


def fin(a_hi, a_lo, l_):
    """the P . V sums (fp32 single chunk, or int64) -> o = sign(acc) floor((|acc| + l / 2) / l), acc = (64 hi + lo) << OSH"""
    from .iv2 import OSH
    acc = (a_hi.to(I64) * 64 + a_lo.to(I64)) << OSH
    return torch.sign(acc) * fdiv(acc.abs() + (l_ >> 1), l_)


# ------------------------------------------------------------------ head (cpu.IV2CPU._logits / head_cdf)
def logits_post(tf, mv, hr, s):
    """X8 . W (int32, torch._int_mm) [n, Vc] -> the int-v3 logits requant(t * mv * hr, s) clamped to +-2^30"""
    return requant(tf.to(I64) * mv * hr, s).clamp(-(1 << 30), 1 << 30)


SEARCH_STEPS = 20     # binary search over the packed columns: Vc < 2^20 (Fused asserts it)


def head_math(lg, kp, dd, Lm, exp_cdf, mode: int):
    """cpu.IV2CPU.head_cdf's integers for logits rows lg [n, Vc]: -> (s, cdf(s), cdf(s + 1)) in packed columns"""
    n, Vc = lg.shape
    M = lg.amax(-1, keepdim=True)
    P = torch.cumsum(exp_cdf[(M - lg).clamp(max=17407)], -1)
    C = P[:, -1:]
    k = (bitlen(C) - 32).clamp(min=0)
    Cs, Bq = C >> k, (1 << 30) - 2 * Vc
    Rm = (Bq * Lm) >> 16

    def q(Pm1, j):
        A = fdiv((Pm1 >> k) * Bq, Cs)
        v = A - ((A * Lm) >> 16) + 2 * j + torch.where(j > dd, Rm, torch.zeros_like(Rm))
        return torch.where(j <= 0, torch.zeros_like(v), v)

    if mode == 0:                   # s = #{j in 1..Vc: cdf(j) <= key}; cdf strictly increases in j (+2j, the rest
        lo = torch.zeros_like(C)    # non-decreasing), so a binary search on [0, Vc] finds the same s (cdf(0) = 0 <= key)
        hi = torch.full_like(C, Vc + 1)
        key = kp[:, None]
        for _ in range(SEARCH_STEPS):
            mid = (lo + hi) >> 1
            go = q(P.gather(1, (mid - 1).clamp(0, Vc - 1)), mid) <= key       # cdf(mid) from P_{mid-1}
            more = hi - lo > 1
            lo = torch.where(more & go, mid, lo)
            hi = torch.where(more & ~go, mid, hi)
        s = lo[:, 0]
    else:
        s = kp
    s1 = s[:, None]
    Pz = torch.cat([torch.zeros_like(C), P], 1)
    lo = q(Pz.gather(1, s1.clamp(0, Vc)), s1)[:, 0]
    hi = q(Pz.gather(1, (s1 + 1).clamp(0, Vc)), s1 + 1)[:, 0]
    return torch.stack([s, lo, hi], 1)


def head_tf(tf, mv, hr, s, kp, dd, Lm, exp_cdf, mode: int):
    """head_math on the logits of X8 . W rows (int32) tf [n, Vc] (logits_post), without storing them: mode 1 needs only each
    row's total C and the prefix sums P_{s-1} = sum_{j < s} w_j, P_s (masked sums, the same integers as the cumsum's)"""
    lg = logits_post(tf, mv, hr, s)
    if mode == 0:
        return head_math(lg, kp, dd, Lm, exp_cdf, 0)
    n, Vc = lg.shape
    M = lg.amax(-1, keepdim=True)
    w = exp_cdf[(M - lg).clamp(max=17407)]
    C = w.sum(-1, keepdim=True)
    j = torch.arange(Vc, dtype=I64)[None]
    s1 = kp[:, None]
    Plo = torch.where(j < s1.clamp(0, Vc), w, torch.zeros_like(w)).sum(-1, keepdim=True)      # Pz[:, s] = P_{s-1}
    Phi = torch.where(j < (s1 + 1).clamp(0, Vc), w, torch.zeros_like(w)).sum(-1, keepdim=True)
    k = (bitlen(C) - 32).clamp(min=0)
    Cs, Bq = C >> k, (1 << 30) - 2 * Vc
    Rm = (Bq * Lm) >> 16

    def q(Pm1, jj):
        A = fdiv((Pm1 >> k) * Bq, Cs)
        v = A - ((A * Lm) >> 16) + 2 * jj + torch.where(jj > dd, Rm, torch.zeros_like(Rm))
        return torch.where(jj <= 0, torch.zeros_like(v), v)

    return torch.stack([kp, q(Plo, s1)[:, 0], q(Phi, s1 + 1)[:, 0]], 1)
