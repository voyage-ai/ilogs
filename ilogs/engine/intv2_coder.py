"""ilogs-int-v2 as the model of EngineCoder (v11 candidate): IntV2Engine has the Qwen3Engine interface EngineCoder uses
(forward over (token, slot, position) rows in tiles, logits, V, G, NKV, nsink, qdec, qzip, windows) on the integer kernels of
ilogs/engine/intv2_fused.py, with ring caches for the windowed layers; install(vc) swaps the coder's bounds and unzip search
for the int-v2 CDF (intv2_ref.IntV2.bounds: table weights exp_cdf[min(max - l, 17407)], total 2^30, at least 2 per token),
so zip, unzip, dedup, framing and the GPU range decoder of EngineCoder run unchanged on integer logits.
The CDF search follows vllm_coder._decode_rows_block (block sums of 512, then one block) with int64 sums.
"""
from ilogs import _research  # research options only (ilogs/_research.py)
import torch

from ilogs.engine.qwen3 import ring_sizes, layer_windows
from ilogs.engine.intv2_fused import IntV2Fast, head_init, head_logits
from ilogs.engine.intv2_ref import bitlen, TOTAL

BLOCK = 512
_ENG = [None]


class IntV2Engine(IntV2Fast):
    def __init__(self, int_path, slots, max_len, cfg, windows=None, ring_rows=0):
        win, nsink = layer_windows(cfg, windows, 4)
        rings = ring_sizes(win, int(ring_rows), max_len)
        super().__init__(int_path, slots, max_len, qt=16, ring=rings)
        assert [w[0] if w else 0 for w in self.win] == list(win), (self.win, win)
        self.windows, self.nsink = list(win), int(nsink)
        self.G, self.NKV, self.V = 2, 8, self.head_w.shape[0]
        self.qdec, self.qzip = 8, 16
        self.embed = None
        self.exp_cdf32 = self.exp_cdf.to(torch.int32).contiguous()
        head_init(self)
        self._lg = {}
        self.last = self.last_tmax = self.pref = None
        self.logits_dtype = torch.int32
        _ENG[0] = self

    def forward(self, tokens, slots, pos, tiles, qt=8):
        return self.forward_rows(tokens.long(), slots.long(), pos.long(), tiles, qt)

    def logits(self, h, out=None):
        R = h.shape[0]
        buf = out if out is not None and out.dtype == torch.int32 else _lg_rows(self, R, h.device)
        if TMAX:  # zip calls: the row max comes from the head's epilogue (per column tile), no extra pass
            self.last, self.last_tmax = head_logits(self, h, out=buf, tmax=True)
        else:
            self.last, self.last_tmax = head_logits(self, h, out=buf), None
        return self.last


def _weights(lg):
    e = _ENG[0]
    if CDF_FMT[0]:
        cdf_tile = _research.load('cdf_tile')
        return cdf_tile.weights(lg, e.exp_cdf32)
    d = (lg.amax(-1, keepdim=True) - lg).clamp(max=e.exp_cdf.shape[0] - 1)
    return e.exp_cdf32[d.long()]


def _quant(C):
    k = (bitlen(C) - 32).clamp(min=0)
    e = _ENG[0]
    return k, C >> k, TOTAL - 2 * getattr(e, "VL", e.V)  # v17.5 packed vocabulary: the floor covers the P present ids only


def _pk_in(t):
    """token ids -> packed indices (v17.5; identity without a packed vocabulary; absent ids map to 0, never coded)"""
    pk = getattr(_ENG[0], "pk", None)
    return t if pk is None else pk["inv"][t.long().clamp(0, pk["inv"].numel() - 1)]


def _pk_empty(tokens, lo, hi):
    """v17.5: an absent id (a draft the archive never codes) gets the empty interval [lo, lo), so a draft is never accepted
    in place of the present id at packed index 0"""
    pk = getattr(_ENG[0], "pk", None)
    if pk is None:
        return lo, hi
    return lo, torch.where(pk["ok"][tokens.long().clamp(0, pk["ok"].numel() - 1)], hi, lo)


def _pk_out(t):
    """packed indices -> token ids"""
    pk = getattr(_ENG[0], "pk", None)
    return t if pk is None else pk["cols"][t]


def _q(Pm1, j, k, Cs, Bq):
    return torch.where(j <= 0, torch.zeros_like(Pm1), ((Pm1 >> k) * Bq) // Cs + 2 * j)


def bounds_int(lg, tokens, rows=256):
    """(lo, hi) of tokens in the int-v2 CDF of int32 logits rows (as intv2_ref.IntV2.bounds)."""
    if lg.dtype != torch.int32:
        lg = _ENG[0].last
    los, his = [], []
    for a in range(0, lg.shape[0], rows):
        c = _weights(lg[a:a + rows]).long()
        P = torch.cumsum(c, -1)
        k, Cs, Bq = _quant(P[:, -1:])
        t = _pk_in(tokens[a:a + rows]).long()[:, None]
        los.append(_q(P.gather(1, (t - 1).clamp(min=0)), t, k, Cs, Bq)[:, 0])
        his.append(_q(P.gather(1, t), t + 1, k, Cs, Bq)[:, 0])
    return _pk_empty(tokens, torch.cat(los), torch.cat(his))


def decode_int(lg, width, position):
    """(token, lo, hi) per row: the token whose interval holds the range decoder's position (range.c's search)."""
    if lg.dtype != torch.int32:
        lg = _ENG[0].last
    V = lg.shape[1]
    c = _weights(lg)
    rows = c.shape[0]
    nb = -(-V // BLOCK)
    cp = torch.nn.functional.pad(c, (0, nb * BLOCK - V)).view(rows, nb, BLOCK)
    Pb = torch.cumsum(cp.sum(-1, dtype=torch.int64), -1)
    Pc = torch.cat([Pb.new_zeros(rows, 1), Pb], -1)
    k, Cs, Bq = _quant(Pc[:, -1:])
    w, p = width.double()[:, None], position.double()[:, None]
    sc = lambda b: torch.floor(b.double() / float(TOTAL) * w)  # noqa: E731
    jc = (torch.arange(nb, device=c.device) * BLOCK).expand(rows, -1)
    kb = (sc(_q(Pc[:, :-1], jc, k, Cs, Bq)) <= p).sum(-1, keepdim=True) - 1
    base = Pc.gather(1, kb)
    blk = cp.gather(1, kb[:, :, None].expand(-1, 1, BLOCK))[:, 0].long()
    inner = torch.cumsum(blk, -1)
    jf = kb * BLOCK + torch.arange(BLOCK, device=c.device)
    Pf = base + torch.cat([inner.new_zeros(rows, 1), inner[:, :-1]], -1)
    ok = (jf < V) & (sc(_q(Pf, jf.clamp(max=V), k, Cs, Bq)) <= p)
    off = ok.sum(-1, keepdim=True) - 1
    tok = (kb * BLOCK + off)[:, 0]
    return _pk_out(tok), _q(Pf.gather(1, off), tok[:, None], k, Cs, Bq)[:, 0], _q(base + inner.gather(1, off), tok[:, None] + 1, k, Cs, Bq)[:, 0]


TMAX = int(__import__('os').environ.get('ILOGS_ITMAX', '1'))


def install(vc):
    vc.bounds_rows_block = bounds_int
    vc.decode_rows_block = decode_int


# ------------------------------------------------------------ fused CDF (same integers, no [rows, V] weight tensor)
import triton  # noqa: E402
import triton.language as tl  # noqa: E402


# CDF format of the installed engine: 0 the int-v1 CDF (counts against the row max), 1 the tile-octave CDF (research/compress/ilogs_research/cdf_tile.py).
# Set by EngineCoder (cdf_tile) before any kernel is compiled or captured; every count site passes it as a constexpr.
CDF_FMT = [0]


@triton.jit
def _counts(l, mx, ok, TAB, NT, FMT: tl.constexpr, BLK: tl.constexpr):
    """int64 counts of BLK logits l (columns b BLK .. b BLK + BLK - 1 of one row, ok: column < V), row max mx. FMT 0:
    TAB[min(mx - l, NT - 1)]; FMT 1: cdf_tile.weights (tiles of 128 columns; BLK a multiple of 128, aligned)."""
    if FMT == 0:
        return tl.load(TAB + tl.minimum(mx - l, NT - 1), mask=ok, other=0).to(tl.int64)
    NTI: tl.constexpr = BLK // 128
    l2 = tl.reshape(tl.where(ok, l, -(1 << 30)).to(tl.int64), [NTI, 128])
    ok2 = tl.reshape(ok, [NTI, 128])
    q = (((tl.max(l2, 1)).to(tl.uint32) + 1073780569) // 710).to(tl.int32) - 1512366  # ceil(tile max / 710) by a 32-bit unsigned division (1073780569 = 710 * 1512366 + 709)
    g = tl.minimum(((((mx).to(tl.uint32) + 1073780569) // 710).to(tl.int32) - 1512366) - q, 32).to(tl.int64)
    rt = q.to(tl.int64) * 710
    c = tl.load(TAB + tl.minimum(rt[:, None] - l2, NT - 1), mask=ok2, other=0).to(tl.int64)
    pre = tl.cumsum(c, 1)
    return tl.reshape((pre >> g[:, None]) - ((pre - c) >> g[:, None]), [BLK])


@triton.jit
def _iblk(LG, MX, TAB, PB, V, NT, sl, nb, BLK: tl.constexpr, FMT: tl.constexpr = 0):
    r = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1)
    j = b * BLK + tl.arange(0, BLK)
    l = tl.load(LG + r * sl + j, mask=j < V, other=0)
    mx = tl.load(MX + r)
    if FMT == 1:  # the block's total under cdf_tile: per tile, sum of the counts against r_t, shifted once (no in-tile prefix);
        # int32 counts (<= 2^24), their sum split so that both halves stay below 2^31
        NTI: tl.constexpr = BLK // 128
        ok2 = tl.reshape(j < V, [NTI, 128])
        l2 = tl.reshape(tl.where(j < V, l, -(1 << 30)), [NTI, 128])
        q = (((tl.max(l2, 1)).to(tl.uint32) + 1073780569) // 710).to(tl.int32) - 1512366
        g = tl.minimum(((((mx).to(tl.uint32) + 1073780569) // 710).to(tl.int32) - 1512366) - q, 32).to(tl.int64)
        rt32 = (q * 710)[:, None]
        c2 = tl.load(TAB + (rt32 - tl.maximum(l2, rt32 - (NT - 1))), mask=ok2, other=0)
        S = (tl.sum(c2 >> 8, 1).to(tl.int64) << 8) + tl.sum(c2 & 255, 1).to(tl.int64)
        tl.store(PB + r * nb + b, tl.sum(S >> g, 0))
        return
    c = _counts(l, mx, j < V, TAB, NT, FMT, BLK)
    tl.store(PB + r * nb + b, tl.sum(c, 0))


@triton.jit
def _iblkw(LG, MX, TAB, KB, OUT, V, NT, sl, BLK: tl.constexpr, FMT: tl.constexpr = 0):
    r = tl.program_id(0).to(tl.int64)
    b = tl.load(KB + r)
    j = b * BLK + tl.arange(0, BLK)
    l = tl.load(LG + r * sl + j, mask=j < V, other=0)
    mx = tl.load(MX + r)
    c = _counts(l, mx, j < V, TAB, NT, FMT, BLK).to(tl.int32)
    tl.store(OUT + r * BLK + tl.arange(0, BLK), c)


@triton.jit
def _ipart(LG, MX, TAB, T, BELOW, AT, V, NT, sl, BLK: tl.constexpr, FMT: tl.constexpr = 0):
    r = tl.program_id(0).to(tl.int64)
    t = tl.load(T + r)
    j = (t // BLK) * BLK + tl.arange(0, BLK)
    l = tl.load(LG + r * sl + j, mask=j < V, other=0)
    mx = tl.load(MX + r)
    c = _counts(l, mx, j < V, TAB, NT, FMT, BLK)
    tl.store(BELOW + r, tl.sum(tl.where(j < t, c, 0), 0))
    tl.store(AT + r, tl.sum(tl.where(j == t, c, 0), 0))


def _prefix(lg):
    e = _ENG[0]
    R, V = lg.shape
    nb = -(-V // BLOCK)
    tm = e.last_tmax if lg is e.last else None
    mx = (lg.amax(-1) if tm is None else tm.amax(-1)).contiguous()
    pb = torch.empty(R, nb, dtype=torch.int64, device=lg.device)
    _iblk[(R, nb)](lg, mx, e.exp_cdf32, pb, V, e.exp_cdf32.numel(), lg.stride(0), nb, BLK=BLOCK, FMT=CDF_FMT[0])
    Pc = torch.cat([pb.new_zeros(R, 1), torch.cumsum(pb, -1)], -1)
    return mx, Pc, nb


def bounds_fused(lg, tokens):
    if lg.dtype != torch.int32:
        lg = _ENG[0].last
    e = _ENG[0]
    R, V = lg.shape
    mx, Pc, nb = _prefix(lg)
    k, Cs, Bq = _quant(Pc[:, -1:])
    e.pref = (lg, mx, Pc, nb, k, Cs, Bq)  # v13: decode_sel on rows of the same logits reuses this prefix
    t = _pk_in(tokens).long().contiguous()
    below = torch.empty(R, dtype=torch.int64, device=lg.device); at = torch.empty_like(below)
    _ipart[(R,)](lg, mx, e.exp_cdf32, t, below, at, V, e.exp_cdf32.numel(), lg.stride(0), BLK=BLOCK, FMT=CDF_FMT[0])
    Pm1 = Pc.gather(1, (t // BLOCK)[:, None])[:, 0] + below
    lo = _q(Pm1[:, None], t[:, None], k, Cs, Bq)[:, 0]
    hi = _q((Pm1 + at)[:, None], t[:, None] + 1, k, Cs, Bq)[:, 0]
    return _pk_empty(tokens, lo, hi)


def decode_fused(lg, width, position):
    if lg.dtype != torch.int32:
        lg = _ENG[0].last
    e = _ENG[0]
    R, V = lg.shape
    mx, Pc, nb = _prefix(lg)
    k, Cs, Bq = _quant(Pc[:, -1:])
    w, p = width.double()[:, None], position.double()[:, None]
    sc = lambda b: torch.floor(b.double() / float(TOTAL) * w)  # noqa: E731
    jc = (torch.arange(nb, device=lg.device) * BLOCK).expand(R, -1)
    kb = (sc(_q(Pc[:, :-1], jc, k, Cs, Bq)) <= p).sum(-1, keepdim=True) - 1
    base = Pc.gather(1, kb)
    blk = torch.empty(R, BLOCK, dtype=torch.int32, device=lg.device)
    _iblkw[(R,)](lg, mx, e.exp_cdf32, kb[:, 0].contiguous(), blk, V, e.exp_cdf32.numel(), lg.stride(0), BLK=BLOCK, FMT=CDF_FMT[0])
    inner = torch.cumsum(blk.long(), -1)
    jf = kb * BLOCK + torch.arange(BLOCK, device=lg.device)
    Pf = base + torch.cat([inner.new_zeros(R, 1), inner[:, :-1]], -1)
    ok = (jf < V) & (sc(_q(Pf, jf.clamp(max=V), k, Cs, Bq)) <= p)
    off = ok.sum(-1, keepdim=True) - 1
    tok = (kb * BLOCK + off)[:, 0]
    return _pk_out(tok), _q(Pf.gather(1, off), tok[:, None], k, Cs, Bq)[:, 0], _q(base + inner.gather(1, off), tok[:, None] + 1, k, Cs, Bq)[:, 0]


def install_fused(vc):
    vc.bounds_rows_block = bounds_fused
    vc.decode_rows_block = decode_fused
    vc.decode_rows_sel = decode_sel


@triton.jit
def _iblkw_sel(LG, ROWS, MX, TAB, KB, OUT, V, NT, sl, BLK: tl.constexpr, FMT: tl.constexpr = 0):
    i = tl.program_id(0).to(tl.int64)
    r = tl.load(ROWS + i).to(tl.int64)
    b = tl.load(KB + i)
    j = b * BLK + tl.arange(0, BLK)
    l = tl.load(LG + r * sl + j, mask=j < V, other=0)
    mx = tl.load(MX + i)
    c = _counts(l, mx, j < V, TAB, NT, FMT, BLK).to(tl.int32)
    tl.store(OUT + i * BLK + tl.arange(0, BLK), c)


def decode_sel(lg, rows, width, position):
    """decode_fused(lg[rows], width, position) without copying the rows: the block prefix comes from the preceding
    bounds_fused call on the same logits (same integers)."""
    e = _ENG[0]
    if lg.dtype != torch.int32:
        lg = e.last
    if e.pref is None or e.pref[0] is not lg:
        return decode_fused(lg[rows], width, position)
    _, mx_a, Pc_a, nb, k_a, Cs_a, Bq_a = e.pref
    R, V = rows.shape[0], lg.shape[1]
    mx, Pc = mx_a[rows].contiguous(), Pc_a[rows]
    k, Cs, Bq = k_a[rows], Cs_a[rows], Bq_a
    w, p = width.double()[:, None], position.double()[:, None]
    sc = lambda b: torch.floor(b.double() / float(TOTAL) * w)  # noqa: E731
    jc = (torch.arange(nb, device=lg.device) * BLOCK).expand(R, -1)
    kb = (sc(_q(Pc[:, :-1], jc, k, Cs, Bq)) <= p).sum(-1, keepdim=True) - 1
    base = Pc.gather(1, kb)
    blk = torch.empty(R, BLOCK, dtype=torch.int32, device=lg.device)
    _iblkw_sel[(R,)](lg, rows.contiguous(), mx, e.exp_cdf32, kb[:, 0].contiguous(), blk, V, e.exp_cdf32.numel(), lg.stride(0), BLK=BLOCK, FMT=CDF_FMT[0])
    inner = torch.cumsum(blk.long(), -1)
    jf = kb * BLOCK + torch.arange(BLOCK, device=lg.device)
    Pf = base + torch.cat([inner.new_zeros(R, 1), inner[:, :-1]], -1)
    ok = (jf < V) & (sc(_q(Pf, jf.clamp(max=V), k, Cs, Bq)) <= p)
    off = ok.sum(-1, keepdim=True) - 1
    tok = (kb * BLOCK + off)[:, 0]
    return _pk_out(tok), _q(Pf.gather(1, off), tok[:, None], k, Cs, Bq)[:, 0], _q(base + inner.gather(1, off), tok[:, None] + 1, k, Cs, Bq)[:, 0]

def _lg_rows(eng, R, dev):
    """v17: logits rows [R, V] int32 as a slice of a few large buffers (one per row count leaked GB on long inputs:
    every zip group ends with an odd row count). A buffer is never freed (step graphs may point into it); a call
    needing more rows than any buffer adds one of max(R, 2048) rows."""
    bufs = eng.__dict__.setdefault("_lgbufs", [])
    for b in bufs:
        if b.shape[0] >= R:
            return b[:R]
    b = torch.empty(max(R, 2048), eng.V, dtype=torch.int32, device=dev)
    bufs.append(b)
    return b[:R]
