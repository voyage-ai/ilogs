"""FM-index drafter (infini-gram mini style) over the REVERSED token stream of an eval-filtered training sample.

Why reversed: backward search on the reversed text appends a token on the RIGHT of a forward context, so a slot's match
interval [b, e) is extended by each decoded (or drafted) token in one step, and the BWT symbols inside [b, e) are exactly the
tokens that follow the context in the corpus (no suffix-array samples: nothing is ever located).

Layout (WORK/fm_<tag>/, the decoder ships everything but the build inputs):
  codes      present token ids -> codes 1..sigma (0 = unit separator / end); dec.npy int32 [sigma + 1] code -> token id
  C.npy      int64 [sigma + 2]: number of BWT symbols smaller than each code
  start.npy  int64 [sigma + 1]: position of code c's block after all L wavelet-matrix levels (rank_c(i) = map(i) - start[c])
  wm_w.npy   uint64 [L, nw]: wavelet-matrix level bits (MSB first), wm_c.npy uint32 [L, nw // 4 + 1]: ones before each
             256-bit block, wm_z.npy int64 [L]: zeros per level.  Size n * L * 9 / 64 bytes (L = bit length of sigma).
Queries (numba here, Triton in fm_gpu.py): ext(b, e, c) = (C[c] + map(b) - start[c], C[c] + map(e) - start[c]); top(b, e):
the heavy-path descent (at each level the child with more symbols), i.e. the most frequent next token when one child holds
the majority at every level (exact for a majority token, else a frequent one), with its count.
"""
import json, time
from pathlib import Path

import numpy as np
import numba as nb

from ilogs_research.specx.ngram_index import WORK, OUT


def build(tag, name=None):
    name = name or f"fm_{tag}"
    od = OUT / name
    if (od / "meta.json").exists():
        return json.load(open(od / "meta.json"))
    import pydivsufsort
    t0 = time.time()
    corp = np.load(WORK / f"corpus_{tag}.npy")
    present = np.unique(corp[corp >= 0])
    sigma = len(present)
    code = np.zeros(int(present.max()) + 1, np.uint32); code[present] = np.arange(1, sigma + 1, dtype=np.uint32)
    x = np.where(corp >= 0, code[np.maximum(corp, 0)], 0).astype(np.uint32)
    del corp
    R = np.concatenate([x[::-1], np.zeros(1, np.uint32)])  # reversed, then a final separator
    n = len(R)
    t1 = time.time()
    sa = pydivsufsort.divsufsort(R)
    t_sa = time.time() - t1
    bwt = R[(sa.astype(np.int64) - 1) % n]
    del sa
    cnt = np.bincount(bwt, minlength=sigma + 1).astype(np.int64)
    C = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
    L = int(sigma).bit_length()
    nw = (n + 63) // 64
    nw = (nw + 3) // 4 * 4
    W = np.zeros((L, nw), np.uint64); CNT = np.zeros((L, nw // 4 + 1), np.uint32); Z = np.zeros(L, np.int64)
    v = bwt
    for l in range(L):
        bits = ((v >> np.uint32(L - 1 - l)) & np.uint32(1)).astype(np.uint8)
        pk = np.packbits(bits, bitorder="little")
        buf = np.zeros(nw * 8, np.uint8); buf[:len(pk)] = pk
        W[l] = buf.view(np.uint64)
        pc = np.unpackbits(buf, bitorder="little").reshape(-1, 256).sum(1, dtype=np.int64)
        CNT[l, 1:] = np.cumsum(pc).astype(np.uint32)
        Z[l] = int(n - bits.sum(dtype=np.int64))
        v = np.concatenate([v[bits == 0], v[bits == 1]])
        del bits
    # start[c]: map(0) along c's path
    start = _starts(W, CNT, Z, L, sigma)
    od.mkdir(parents=True, exist_ok=True)
    dec = np.concatenate([[-1], present]).astype(np.int32)
    for k, a in (("dec", dec), ("C", C), ("start", start), ("wm_w", W), ("wm_c", CNT), ("wm_z", Z)):
        np.save(od / f"{k}.npy", a)
    size = sum(f.stat().st_size for f in od.iterdir())
    meta = dict(name=name, format="ilogs-fm-1 (reversed tokens, wavelet matrix, 256-bit rank blocks)", corpus=tag, n=int(n),
                tokens=int((x > 0).sum()), sigma=int(sigma), levels=L, bytes=int(size), mb=round(size / 1e6, 1),
                bytes_per_token=round(size / int((x > 0).sum()), 3), tokens_per_mb=round(int((x > 0).sum()) / (size / 1e6)),
                sa_s=round(t_sa, 1), build_s=round(time.time() - t0, 1))
    json.dump(meta, open(od / "meta.json", "w"), indent=1)
    print("fm build", meta, flush=True)
    return meta


@nb.njit(cache=True, inline="always")
def _rank1(W, CNT, l, i):
    w = i >> 6
    blk = w >> 2
    r = np.int64(CNT[l, blk])
    for k in range(blk * 4, w):
        r += _pop(W[l, k])
    rem = i & 63
    if rem:
        r += _pop(W[l, w] & ((np.uint64(1) << np.uint64(rem)) - np.uint64(1)))
    return r


@nb.njit(cache=True, inline="always")
def _pop(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int64((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@nb.njit(cache=True)
def _map(W, CNT, Z, L, c, i):
    for l in range(L):
        if (c >> (L - 1 - l)) & 1:
            i = Z[l] + _rank1(W, CNT, l, i)
        else:
            i = i - _rank1(W, CNT, l, i)
    return i


@nb.njit(cache=True)
def _starts(W, CNT, Z, L, sigma):
    s = np.zeros(sigma + 1, np.int64)
    for c in range(sigma + 1):
        s[c] = _map(W, CNT, Z, L, c, 0)
    return s


@nb.njit(cache=True, inline="always")
def ext(W, CNT, Z, L, C, start, b, e, c):
    """Interval of (context + c) from that of the context; c a code >= 1."""
    st = start[c]
    return C[c] + _map(W, CNT, Z, L, c, b) - st, C[c] + _map(W, CNT, Z, L, c, e) - st


@nb.njit(cache=True)
def top(W, CNT, Z, L, b, e):
    """Heavy-path descent: (code, count) of a frequent symbol in BWT[b:e)."""
    c = 0
    for l in range(L):
        o_b = _rank1(W, CNT, l, b); o_e = _rank1(W, CNT, l, e)
        ones = o_e - o_b
        if ones * 2 > e - b:
            b = Z[l] + o_b; e = Z[l] + o_e; c = (c << 1) | 1
        else:
            b = b - o_b; e = e - o_e; c = c << 1
    return c, e - b


@nb.njit(cache=True)
def match_stats(W, CNT, Z, L, C, start, enc, offs, n_all, maxlen):
    """Per coded position g of each segment (context = the segment's tokens before g): the longest suffix that occurs
    (length, capped at maxlen), the heavy-path next code and its count, the interval size; and the work: interval extensions
    spent keeping the match across positions (extend by each token; on a miss drop the leftmost token and search the shorter
    suffix again from scratch, until one occurs)."""
    N = len(enc)
    mlen = np.zeros(N, np.int32); tc = np.zeros(N, np.int32); tn = np.zeros(N, np.int64); tot = np.zeros(N, np.int64)
    work = 0
    for s in range(len(offs) - 1):
        a, z = offs[s], offs[s + 1]
        b = np.int64(0); e = np.int64(n_all); j = a
        for g in range(a, z):
            # answer for position g (context tok[j:g])
            mlen[g] = g - j
            if g > j or True:
                c, k = top(W, CNT, Z, L, b, e)
                tc[g] = c; tn[g] = k; tot[g] = e - b
            if g + 1 >= z:
                break
            t = enc[g]
            if t <= 0:  # token absent from the corpus: empty context after it
                b = 0; e = n_all; j = g + 1
                continue
            nb_, ne_ = ext(W, CNT, Z, L, C, start, b, e, t); work += 1
            if ne_ > nb_ and g + 1 - j <= maxlen:
                b, e = nb_, ne_
                continue
            while True:  # drop leftmost tokens until tok[j:g+1] occurs
                j += 1
                bb = np.int64(0); ee = np.int64(n_all)
                for q in range(j, g + 1):
                    bb, ee = ext(W, CNT, Z, L, C, start, bb, ee, enc[q]); work += 1
                    if ee <= bb:
                        break
                if ee > bb:
                    b, e = bb, ee
                    break
    return mlen, tc, tn, tot, work


def load(path):
    p = Path(path)
    meta = json.load(open(p / "meta.json"))
    return meta, {k: np.load(p / f"{k}.npy") for k in ("dec", "C", "start", "wm_w", "wm_c", "wm_z")}
