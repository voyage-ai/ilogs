"""FM-index drafter queries on the GPU (Triton): the greedy draft chain from a slot's match interval (heavy-path top, then
extend by it, DM times) and plain extensions (keeping a slot's interval across decoded tokens). Arrays as fm_index.build.
Used for throughput and parity checks (data/benchmarks/specx/fm_gpu_check.py)."""
import json
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _rank1(W, CNT, l, i, NW, NCB):
    w = i >> 6
    blk = w >> 2
    k = tl.arange(0, 4)
    ws = tl.load(W + l * NW + blk * 4 + k)
    full = tl.where(blk * 4 + k < w, libdevice.popc(ws), 0)
    rem = i & 63
    part = tl.where(blk * 4 + k == w, libdevice.popc(ws & ((tl.full((4,), 1, tl.int64) << rem) - 1)), 0)
    return tl.load(CNT + l * NCB + blk).to(tl.int64) + tl.sum(full + part).to(tl.int64)


@triton.jit
def _map(W, CNT, Z, c, i, NW, NCB, L: tl.constexpr):
    for l in range(L):
        r = _rank1(W, CNT, l, i, NW, NCB)
        i = tl.where(((c >> (L - 1 - l)) & 1) != 0, tl.load(Z + l) + r, i - r)
    return i


@triton.jit
def _fmchain(B0, E0, OUT, OUTN, OUTT, W, CNT, Z, C, START, NW, NCB, L: tl.constexpr, DM: tl.constexpr):
    r = tl.program_id(0)
    b = tl.load(B0 + r)
    e = tl.load(E0 + r)
    for d in range(DM):
        bb = b
        ee = e
        c = tl.full((), 0, tl.int64)
        for l in range(L):
            ob = _rank1(W, CNT, l, bb, NW, NCB)
            oe = _rank1(W, CNT, l, ee, NW, NCB)
            z = tl.load(Z + l)
            one = (oe - ob) * 2 > ee - bb
            bb = tl.where(one, z + ob, bb - ob)
            ee = tl.where(one, z + oe, ee - oe)
            c = c * 2 + one.to(tl.int64)
        tl.store(OUT + r * DM + d, tl.where(e > b, c, -1))
        tl.store(OUTN + r * DM + d, ee - bb)
        tl.store(OUTT + r * DM + d, e - b)
        live = (c > 0) & (e > b)
        cs = tl.where(live, c, 1)
        st = tl.load(START + cs)
        cc = tl.load(C + cs)
        nb = cc + _map(W, CNT, Z, cs, b, NW, NCB, L) - st
        ne = cc + _map(W, CNT, Z, cs, e, NW, NCB, L) - st
        b = tl.where(live, nb, b)
        e = tl.where(live, ne, b)


@triton.jit
def _fmext(B, E, TOK, W, CNT, Z, C, START, NW, NCB, L: tl.constexpr, K: tl.constexpr):
    """Extend each row's interval by its K tokens (codes) in order; stop (empty) at the first miss."""
    r = tl.program_id(0)
    b = tl.load(B + r)
    e = tl.load(E + r)
    for k in range(K):
        c = tl.load(TOK + r * K + k)
        st = tl.load(START + c)
        cc = tl.load(C + c)
        nb = cc + _map(W, CNT, Z, c, b, NW, NCB, L) - st
        ne = cc + _map(W, CNT, Z, c, e, NW, NCB, L) - st
        live = e > b
        b = tl.where(live, nb, b)
        e = tl.where(live, ne, e)
    tl.store(B + r, b)
    tl.store(E + r, e)


class FmGpu:
    def __init__(self, path, dev="cuda"):
        p = Path(path)
        self.meta = json.load(open(p / "meta.json"))
        g = lambda k: torch.from_numpy(np.load(p / f"{k}.npy").view(np.int64) if k == "wm_w" else np.load(p / f"{k}.npy").astype(np.int64)).to(dev)
        self.W, self.CNT, self.Z, self.C, self.START = g("wm_w"), g("wm_c"), g("wm_z"), g("C"), g("start")
        self.L, self.NW, self.NCB = self.meta["levels"], self.W.shape[1], self.CNT.shape[1]

    def chain(self, b, e, DM=7):
        R = len(b)
        out = torch.empty(R, DM, dtype=torch.int64, device=b.device); on = torch.empty_like(out); ot = torch.empty_like(out)
        _fmchain[(R,)](b, e, out, on, ot, self.W, self.CNT, self.Z, self.C, self.START, self.NW, self.NCB, L=self.L, DM=DM)
        return out, on, ot

    def extend(self, b, e, toks):
        _fmext[(len(b),)](b, e, toks, self.W, self.CNT, self.Z, self.C, self.START, self.NW, self.NCB, L=self.L, K=toks.shape[1])
        return b, e
