"""gpu-draft-mg (v11 engine work, report 01b Sec. 10.2): an n-gram drafter that votes instead of copying the most recent
occurrence. data/benchmarks/draft_sim.py (CPU, no model) measured more accepted drafts per step from the token streams
alone when each drafted token is the majority continuation of its window than when a draft copies the window's last
occurrence.

Rule: for each order n in ORDERS (longest first) a direct-mapped table (2^TBITS slots) maps the hash of a window
tok[q - n, q) of any stream to (candidate, count), updated with the next token tok[q] by the Boyer-Moore majority vote
(+1 when it equals the candidate, -1 otherwise; at count 0 the slot is not used for drafts and the next token
replaces the candidate; a colliding window takes the slot over). A draft is built
one token at a time: the next drafted token is the candidate of the longest order whose window (the stream's tokens
followed by the tokens drafted so far) is in its table; drafting stops at the first token with no window found; the rest of
the row is `pad`. Window hashes are computed as vectors: h = sum_j (t_j + 1) P^(n - 1 - j) mod 2^64.

Tables are updated without atomics by concurrent programs, so counts may lose updates; drafts only decide how many
positions one forward verifies (decoding accepts a draft only if it decodes to it), so the decoded bytes do not depend on
them. Same interface as gpu_draft.GpuDrafter: GpuDrafterMG(g, k, orders, pad).draft(s, out, order=None).
"""
import torch

try:
    import triton
    import triton.language as tl
    HAVE = True
except ImportError:
    HAVE = False

WMAX = 32  # longest order


if HAVE:
    @triton.jit
    def _vhash(PTR, m, POW, WM: tl.constexpr):
        """Hash of the m tokens at PTR[0:m] (vector load)."""
        j = tl.arange(0, WM)
        t = tl.load(PTR + j, mask=j < m, other=0).to(tl.int64)
        pw = tl.load(POW + (m - 1 - j), mask=j < m, other=0)
        h = tl.sum(tl.where(j < m, (t + 1) * pw, 0), 0)
        return tl.where(h == 0, 1, h)

    @triton.jit
    def _slot(key, MASK):
        x = key ^ ((key >> 33) & 2147483647)
        x = x * -49064778989728563
        x = x ^ ((x >> 33) & 2147483647)
        return x & MASK

    @triton.jit
    def _draft_mg(S, OUT, ORDO, TOK, OFF, N, DONE, ORD, KEY, CAND, CNT, BUF, POW, NORD: tl.constexpr, SIZE, MASK,
                  K: tl.constexpr, KP: tl.constexpr, WM: tl.constexpr, pad):
        r = tl.program_id(0)
        ar = tl.arange(0, KP)
        aw = tl.arange(0, WM)
        s = tl.load(S + r)
        out = tl.full((KP,), 0, dtype=tl.int64) + pad
        fo = tl.full((), 0, tl.int64)
        if s >= 0:
            off = tl.load(OFF + s)
            n = tl.load(N + s)
            done = tl.load(DONE + s)
            for o in tl.static_range(NORD):  # vote with this stream's new (window, next token) pairs
                m = tl.load(ORD + o)
                for q in range(tl.maximum(done, m), n):
                    key = _vhash(TOK + off + q - m, m, POW, WM)
                    nx = tl.load(TOK + off + q).to(tl.int64)
                    sl = o * SIZE + _slot(key, MASK)
                    k0 = tl.load(KEY + sl)
                    c0 = tl.load(CAND + sl)
                    n0 = tl.load(CNT + sl)
                    live = (k0 == key) & (n0 > 0)
                    newc = tl.where(live, c0, nx)
                    newn = tl.where(live, tl.where(c0 == nx, n0 + 1, n0 - 1), 1)
                    tl.store(KEY + sl, key)
                    tl.store(CAND + sl, newc)
                    tl.store(CNT + sl, newn)
            tl.store(DONE + s, n)
            # BUF row: the stream's last WM tokens (positions n - WM .. n - 1), then the drafted tokens
            brow = BUF + r * (WM + KP)
            lo = n - WM
            tl.store(brow + aw, tl.load(TOK + off + lo + aw, mask=lo + aw >= 0, other=0).to(tl.int64))
            tl.debug_barrier()
            go = 1
            for j in tl.static_range(K):
                nxt = tl.full((), -1, tl.int64)
                for o in tl.static_range(NORD):
                    m = tl.load(ORD + o)
                    if (go == 1) & (nxt < 0) & (m <= n + j):
                        key = _vhash(brow + WM + j - m, m, POW, WM)
                        sl = o * SIZE + _slot(key, MASK)
                        if (tl.load(KEY + sl) == key) & (tl.load(CNT + sl) > 0):
                            nxt = tl.load(CAND + sl)
                            if j == 0:
                                fo = m.to(tl.int64)
                if nxt >= 0:
                    out = tl.where(ar == j, nxt, out)
                    tl.store(brow + WM + j, nxt)
                    tl.debug_barrier()
                else:
                    go = 0
        tl.store(OUT + r * K + ar, out, mask=ar < K)
        tl.store(ORDO + r, fo)


class GpuDrafterMG:
    def __init__(self, g, k, orders, pad, tbits=20):
        dev = g.n.device
        assert max(orders) <= WMAX
        self.g, self.k, self.pad = g, int(k), int(pad)
        self.off, self.tok = g.off, g.tok
        self.done = torch.zeros_like(g.count)
        self.ord = torch.tensor(sorted(orders, reverse=True), dtype=torch.int64, device=dev)
        self.size = 1 << tbits
        L = len(orders) * self.size
        self.key = torch.zeros(L, dtype=torch.int64, device=dev)
        self.cand = torch.zeros(L, dtype=torch.int64, device=dev)
        self.cnt = torch.zeros(L, dtype=torch.int32, device=dev)
        p, M = [1], (1 << 64)
        for _ in range(WMAX):
            p.append(p[-1] * 1000003 % M)
        self.pow = torch.tensor([x - M if x >= 1 << 63 else x for x in p], dtype=torch.int64, device=dev)
        self.kp = triton.next_power_of_2(max(self.k, 1))
        self.buf = None

    def draft(self, s, out, order=None):
        R = len(s)
        res = torch.empty(R, self.k, dtype=torch.int64, device=s.device)
        if order is None:
            order = torch.empty(R, dtype=torch.int64, device=s.device)
        if self.buf is None or self.buf.numel() < R * (WMAX + self.kp):
            self.buf = torch.zeros(R * (WMAX + self.kp), dtype=torch.int64, device=s.device)
        if R:
            _draft_mg[(R,)](s.contiguous(), res, order, self.tok, self.off, self.g.n, self.done, self.ord, self.key,
                            self.cand, self.cnt, self.buf, self.pow, NORD=len(self.ord), SIZE=self.size,
                            MASK=self.size - 1, K=self.k, KP=self.kp, WM=WMAX, pad=self.pad, num_warps=1)
        out.copy_(res.to(out.dtype))
