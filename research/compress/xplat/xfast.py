"""Vectorized unzip for ilogs-int-v1: the same tokens as xzip.unzip_tokens, with the range decoder and the symbol
search as int64 tensor ops on the model's device (no Python loop over the batch, no host sync per step except the
model's own deferred check).

Range decoder (xcoder.Decoder.take) in closed form. After narrowing, the E1/E2 loop shifts out the n12 leading bits
that low and high share (n12 = 32 - bitlen(low ^ high)); then low = 0 1.., high = 1 0.., and each E3 step deletes
bit 30 while low's bit 30 is 1 and high's is 0, so n3 = the run of such bits from bit 30 (an E3 step leaves low < 2^31
<= high, so no E1/E2 step can follow). Code bits shift in the same way, with input bits appended.

Symbol search: s = the largest j with scaled(cdf[j], w) <= off. With T = floor(((off + 1) 2^30 - 1) / w) this is
cdf[j] <= T, and for j >= 1, cdf[j] = floor(Ps_{j-1} B / Cs) + 2j <= T  <=>  Ps_{j-1} B < (T - 2j + 1) Cs  (both
sides < 2^62), so a binary search over j needs no division; lo / hi then take two exact divisions per row.
"""
import torch

import intcdf
from intops import bitlen, idiv
from intops import kernels
from xcoder import TOTAL_BITS

I64 = torch.int64
M32 = (1 << 32) - 1
TOP = 1 << 31
LOW31 = TOP - 1


def _mask(n):
    return (torch.ones_like(n) << n) - 1


class Bits:
    """Packed bit streams of a batch as int64 bytes [B, L + 8] on the device; read(pos, n) -> n bits (n <= 32)."""

    def __init__(self, streams, device):
        L = max([len(s) for s in streams] + [1]) + 8
        buf = torch.zeros((len(streams), L), dtype=torch.uint8)
        for i, s in enumerate(streams):
            if s:
                buf[i, :len(s)] = torch.frombuffer(bytearray(s), dtype=torch.uint8)
        self.b = buf.to(I64).to(device)
        self.k = torch.arange(7, device=device)
        self.w = torch.tensor([1 << (8 * (6 - i)) for i in range(7)], dtype=I64, device=device)

    def read(self, pos, n):
        idx = ((pos >> 3)[:, None] + self.k[None]).clamp(max=self.b.shape[1] - 1)
        win = (self.b.gather(1, idx) * self.w).sum(1)  # 56 bits, big endian
        return (win >> (56 - (pos & 7) - n)) & _mask(n)


class VecDecoder:
    def __init__(self, streams, device):
        self.bits = Bits(streams, device)
        B = len(streams)
        self.low = torch.zeros(B, dtype=I64, device=device)
        self.high = torch.full((B,), M32, dtype=I64, device=device)
        self.pos = torch.zeros(B, dtype=I64, device=device)
        self.code = self.bits.read(self.pos, torch.full((B,), 32, dtype=I64, device=device))
        self.pos += 32
        self.bad = torch.zeros(B, dtype=torch.bool, device=device)

    def window(self):
        return self.high - self.low + 1, self.code - self.low

    def take(self, lo, hi, active):
        low, high, code, pos = self.low, self.high, self.code, self.pos
        width = high - low + 1
        a, b = (lo * width) >> TOTAL_BITS, (hi * width) >> TOTAL_BITS
        off = code - low
        self.bad |= active & ((a >= b) | (off < a) | (off >= b))
        high = low + b - 1
        low = low + a
        n12 = 32 - bitlen(low ^ high)
        keep = _mask(32 - n12)
        low = (low & keep) << n12
        high = ((high & keep) << n12) | _mask(n12)
        code = ((code & keep) << n12) | self.bits.read(pos, n12)
        pos = pos + n12
        n3 = 31 - bitlen(~(low & ~high) & LOW31)
        keep = _mask(31 - n3)
        low = (low & TOP) | ((low & keep) << n3)
        high = (high & TOP) | ((high & keep) << n3) | _mask(n3)
        code = (code & TOP) | ((code & keep) << n3) | self.bits.read(pos, n3)
        pos = pos + n3
        self.low = torch.where(active, low, self.low)
        self.high = torch.where(active, high, self.high)
        self.code = torch.where(active, code, self.code)
        self.pos = torch.where(active, pos, self.pos)


def search(lg, tab, w, off, generic):
    """(s, lo, hi) int64 [B]: the decoded symbol and its CDF interval, as intcdf.cdf_rows + the scaled search."""
    k = kernels(lg.device)
    if k is not None:
        return k.cdf_search(lg, tab, w, off)            # Metal / C++ kernel, same integers
    P = intcdf.cumulative(lg, tab)
    V = P.shape[1]
    k, Cs = intcdf._norm(P)
    k, Cs = k[:, 0], Cs[:, 0]
    Bq = (1 << TOTAL_BITS) - 2 * V
    T = idiv(((off + 1) << TOTAL_BITS) - 1, w, generic)
    lo = torch.zeros_like(T); hi = torch.full_like(T, V - 1)
    for _ in range(V.bit_length()):
        mid = (lo + hi + 1) >> 1
        Ps = P.gather(1, (mid - 1).clamp(min=0)[:, None])[:, 0] >> k
        r = T - 2 * mid + 1
        ok = (r > 0) & (Ps * Bq < r * Cs)
        lo = torch.where(ok, mid, lo)
        hi = torch.where(ok, hi, mid - 1)
    s = lo
    j = torch.stack([s, s + 1], 1)
    Pj = P.gather(1, (j - 1).clamp(min=0))
    q = idiv((Pj >> k[:, None]) * Bq, Cs[:, None], generic) + 2 * j
    q = torch.where(j <= 0, torch.zeros_like(q), q)
    return s, q[:, 0], q[:, 1]


@torch.no_grad()
def unzip_tokens(model, streams, lens, S=None, batch=64, start=151643):
    """Drop-in for xzip.unzip_tokens (S unused)."""
    K = kernels(model.dev)
    if K is not None and hasattr(K, "rc_step"):
        return _unzip_mps(model, streams, lens, batch, start, K)
    out = []
    for b0 in range(0, len(streams), batch):
        st, ln = streams[b0:b0 + batch], lens[b0:b0 + batch]
        B, T = len(st), max(ln)
        dec = VecDecoder(st, model.dev)
        cache = model.new_cache(B, T)
        lens_t = torch.tensor(ln, dtype=I64, device=model.dev)
        cur = torch.full((B,), start, dtype=I64, device=model.dev)
        toks = torch.zeros((B, T), dtype=I64, device=model.dev)
        for t in range(T):
            lg = model.step(cur, cache)
            w, off = dec.window()
            s, lo, hi = search(lg, model.exp_cdf, w, off, model.generic)
            active = lens_t > t
            dec.take(lo, hi, active)
            toks[:, t] = s
            cur = torch.where(active, s, torch.full_like(s, start))
        if bool(dec.bad.any()):
            raise ValueError("code outside the interval: wrong model or corrupt data")
        tl = toks.cpu().tolist()
        out += [tl[i][:ln[i]] for i in range(B)]
        del cache, dec
        if model.dev.type == "mps":
            torch.mps.empty_cache()
    return out


def _unzip_mps(model, streams, lens, batch, start, K):
    """unzip_tokens with one Metal kernel per step for the symbol search (cdf_search) and one for the range decoder
    update + bookkeeping (rc_step, the integers of VecDecoder.take): no torch ops between the forwards."""
    out = []
    dev = model.dev
    for b0 in range(0, len(streams), batch):
        st, ln = streams[b0:b0 + batch], lens[b0:b0 + batch]
        B, T = len(st), max(ln)
        bits = Bits(st, dev)
        b8 = bits.b.to(torch.uint8).contiguous()
        code = bits.read(torch.zeros(B, dtype=I64, device=dev), torch.full((B,), 32, dtype=I64, device=dev))
        state = torch.stack([torch.zeros(B, dtype=I64, device=dev), torch.full((B,), M32, dtype=I64, device=dev), code,
                             torch.full((B,), 32, dtype=I64, device=dev)]).contiguous()
        w, off = state[1] - state[0] + 1, state[2] - state[0]
        bad = torch.zeros(B, dtype=torch.uint8, device=dev)
        if hasattr(K, "reset_counters"):
            K.reset_counters()
        cache = model.new_cache(B, T)
        lens_t = torch.tensor(ln, dtype=I64, device=dev)
        cur = torch.full((B,), start, dtype=I64, device=dev)
        toks = torch.zeros((B, T), dtype=I64, device=dev)
        for t in range(T):
            lg = model.step(cur, cache, reuse=True)
            s, lo, hi = K.cdf_search(lg, model.exp_cdf, w, off, ws=model.__dict__.get("_ws"))
            K.rc_step(s, lo, hi, state, bad, b8, lens_t, t, toks, cur, start, w, off)
        if bool(bad.any()):
            raise ValueError("code outside the interval: wrong model or corrupt data")
        tl = toks.cpu().tolist()
        out += [tl[i][:ln[i]] for i in range(B)]
        del cache
        torch.mps.empty_cache()
    return out
