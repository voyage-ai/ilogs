"""Fused gated step (report 01b, Table 0b): EngineCoder._graph_gate's step with its ~210 small torch kernels (gathers,
index_put_, where, cat, clamp, memsets, the sort-based accumulate of the calibration counts) replaced by eight Triton kernels.
Same integers and the same float32 scores, so the same drafts, the same top-K rows and the same decoded tokens; the model,
the CDF bounds / decode search (engine_intv2_coder) and the range decoder's accept (gpu_range._accept) are called as before.

  _rows   per slot row: stream, position, token, ok, decoded count n (before this step); zeroes the draft counts
  (drafter, _clook: unchanged kernels; the GPU drafter writes straight into `full`)
  _score  P(accept) per (row, depth) from the calibrated table, the CPU chain's override and its running min (usec rule)
  (index path: IxMix.chain and the cumulative product stay in torch)
  _cand   candidate tokens and integer scores, marker rows, the per-slot draft limit
  (torch.topk over the scores, as before)
  _count  drafts taken per slot from the top-K indices (integer atomics)
  _build  one program: offsets (cumsum), the step's rows x / position / slot, has-draft flags, next-row tokens, the tiles
  (model, logits, bounds, accept)
  _mid    ok2, the decoder window of each stream, the decode rows, the acceptance counters
  (decode search)
  _post   calibration counts (integer atomics), the forced-token log, the
          slot's next token and position, the marker pointer, and the range decoder's narrow (gpu_range._narrow_at)
  _fold   adds each calibration cell's count to the float table once (index_put_(accumulate=True)'s rounding)

With the integer CDF (engine_intv2_coder.install_fused), FusedCDF also replaces bounds_fused's and decode_sel's small torch ops
(block prefix, quantization, packed-id maps, the two-level search) by _bnd and _dec: the same int64 values and the same float64
floor test (ILOGS_FUSE_CDF=0: engine_intv2_coder's functions).

ILOGS_FUSE_GATE=0 keeps the torch step."""
import os

import torch
import triton
import triton.language as tl

from ilogs.engine import gpu_draft
from ilogs.engine import gpu_range
from ilogs.engine.intv2_coder import _counts

BIG = tl.constexpr(1 << 40)


@triton.jit
def _rows(RSL, STREAM, POS, TOK, GN, GCNT, S_O, SC_O, OK_O, POS_O, TOK_O, NB_O, D_O, R, BR: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    m = r < R
    rs = tl.load(RSL + r, mask=m, other=0)
    s = tl.load(STREAM + rs, mask=m, other=-1)
    sc = tl.maximum(s, 0)
    n = tl.load(GN + sc, mask=m, other=0)
    ok = (s >= 0) & (n < tl.load(GCNT + sc, mask=m, other=0))
    tl.store(S_O + r, s, mask=m)
    tl.store(SC_O + r, sc, mask=m)
    tl.store(OK_O + r, ok.to(tl.int32), mask=m)
    tl.store(POS_O + r, tl.load(POS + rs, mask=m, other=0), mask=m)
    tl.store(TOK_O + r, tl.load(TOK + rs, mask=m, other=0), mask=m)
    tl.store(NB_O + r, n, mask=m)
    tl.store(D_O + r, tl.zeros([BR], tl.int32), mask=m)


@triton.jit
def _minf(a, b):
    return tl.minimum(a, b)


@triton.jit
def _score(FULL, ORDB, CP, CTK, CSC, PR, USEC, R, start, HAS_CT: tl.constexpr, DM: tl.constexpr, DMP: tl.constexpr, BR: tl.constexpr):
    """pr = where(order > 0 & draft != start, cumprod table[order], 0); with the CPU chain: usec = its depth-1 score beats
    pr's, then full / pr take the CPU chain (tokens clamped at 0, scores 0 where it has none) and pr its running min."""
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    j = tl.arange(0, DMP)
    m = r < R
    m2 = m[:, None] & (j[None, :] < DM)
    o = tl.load(ORDB + r, mask=m, other=0)
    f = tl.load(FULL + r[:, None] * DM + j[None, :], mask=m2, other=0)
    cp = tl.load(CP + o[:, None] * DM + j[None, :], mask=m2, other=0.0)
    pr = tl.where((o[:, None] > 0) & (f != start), cp, 0.0)
    if HAS_CT:
        ct = tl.load(CTK + r[:, None] * DM + j[None, :], mask=m2, other=-1)
        cs = tl.load(CSC + r[:, None] * DM + j[None, :], mask=m2, other=0.0)
        csv = tl.where(ct >= 0, cs, 0.0)
        c0 = tl.max(tl.where(j[None, :] == 0, csv, float("-inf")), 1)
        p0 = tl.max(tl.where(j[None, :] == 0, pr, float("-inf")), 1)
        use = c0 > p0
        f = tl.where(use[:, None], tl.maximum(ct, 0), f)
        pr = tl.where(use[:, None], csv, pr)
        pr = tl.where(j[None, :] < DM, pr, float("inf"))
        pr = tl.associative_scan(pr, 1, _minf)
        tl.store(FULL + r[:, None] * DM + j[None, :], f, mask=m2)
        tl.store(USEC + r, use.to(tl.int32), mask=m)
    else:
        tl.store(USEC + r, tl.zeros([BR], tl.int32), mask=m)
    tl.store(PR + r[:, None] * DM + j[None, :], pr, mask=m2)


@triton.jit
def _cand(FULL, PR, OK, SC, S, NB, MKF, MKP, nmkp, CAND, SCO, MKL, LIM, MK, R, marker,
          HAS_MK: tl.constexpr, DM: tl.constexpr, DMP: tl.constexpr, BR: tl.constexpr):
    """sco = (pr * 2^20) as int64 * 64 + (DM - j), strictly decreasing along a chain; a slot whose next token follows a hole
    feeds [MARKER, drafts...] with the marker forced (score BIG * 64); rows that are not ok score -BIG * 64 - j."""
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    j = tl.arange(0, DMP)
    m = r < R
    m2 = m[:, None] & (j[None, :] < DM)
    ok = tl.load(OK + r, mask=m, other=0) != 0
    f = tl.load(FULL + r[:, None] * DM + j[None, :], mask=m2, other=0)
    pr = tl.load(PR + r[:, None] * DM + j[None, :], mask=m2, other=0.0)
    sco = (pr * 1048576.0).to(tl.int64) * 64 + (DM - j[None, :])
    if HAS_MK:
        sc = tl.load(SC + r, mask=m, other=0)
        s = tl.load(S + r, mask=m, other=-1)
        nb0 = tl.load(NB + r, mask=m, other=0)
        pidx = tl.where(s >= 0, tl.load(MKP + sc, mask=m, other=0), tl.load(MKP + nmkp - 1))
        mk = ok & (tl.load(MKF + pidx, mask=m, other=0) == nb0)
        mnext = tl.load(MKF + pidx + mk.to(tl.int64), mask=m, other=0)
        ms = m2 & (j[None, :] >= 1)
        fs = tl.load(FULL + r[:, None] * DM + j[None, :] - 1, mask=ms, other=0)
        ps = tl.load(PR + r[:, None] * DM + j[None, :] - 1, mask=ms, other=0.0)
        ss = (ps * 1048576.0).to(tl.int64) * 64 + (DM - (j[None, :] - 1))
        f = tl.where(mk[:, None], tl.where(j[None, :] == 0, marker, fs), f)
        sco = tl.where(mk[:, None], tl.where(j[None, :] == 0, BIG * 64, ss), sco)
        mkl = mk.to(tl.int64)
        lim = tl.maximum(mnext - 1 - nb0, 0)
        tl.store(MK + r, mk.to(tl.int32), mask=m)
    else:
        mkl = tl.zeros([BR], tl.int64)
        lim = tl.zeros([BR], tl.int64) + BIG
    sco = tl.where(ok[:, None], sco, -BIG * 64 - j[None, :].to(tl.int64))
    tl.store(CAND + r[:, None] * DM + j[None, :], f, mask=m2)
    tl.store(SCO + r[:, None] * DM + j[None, :], sco, mask=m2)
    tl.store(MKL + r, mkl, mask=m)
    tl.store(LIM + r, lim, mask=m)


# ILOGS_GATE_SEL=1 (off): _seld replaces torch.topk + _count (one program: a 28-bit threshold search over the R x DM scores).
# The set differs from topk's only in which of several equal scores is taken (lowest rows first); drafts never change the bytes.
GATE_SEL = os.environ.get("ILOGS_GATE_SEL", "1") == "1"  # default on since v19.6


@triton.jit
def _seld(SCO, D, R, K, DM: tl.constexpr, DMP: tl.constexpr, BLOCK: tl.constexpr):
    """d[r] = how many of row r's DM scores are among the K largest of all R x DM (ties at the K-th value: lowest rows first).
    key: an order-preserving 28-bit map of _cand's scores (marker 2^27; pr part clamped to 2^20; not ok rows -1 - j), distinct
    within a row (the DM - j part is kept), so at most one tie per row and sum d = K exactly (needs R * DM >= K, DM < 64)."""
    r = tl.arange(0, BLOCK)
    j = tl.arange(0, DMP)
    m = (r[:, None] < R) & (j[None, :] < DM)
    s = tl.load(SCO + r[:, None] * DM + j[None, :], mask=m, other=0)
    key = tl.where(s >= BIG * 64, 1 << 27, tl.where(s < 0, tl.maximum(s + BIG * 64 - 1, -DMP), tl.minimum(s >> 6, 1 << 20) * 64 + (s & 63)))
    key = tl.where(m, key + DMP + 1, 0).to(tl.int32)
    t = tl.zeros([1], tl.int32)
    for b in tl.static_range(28):
        c = t | (1 << (27 - b))
        n = tl.sum(tl.sum((key >= c[:, None]).to(tl.int32), 1), 0)
        t = tl.where(n >= K, c, t)
    gt = tl.sum((key > t[:, None]).to(tl.int32), 1)
    tie = tl.sum((key == t[:, None]).to(tl.int32), 1)
    need = K - tl.sum(gt, 0)
    d = gt + ((tie > 0) & (tl.cumsum(tie, 0) <= need)).to(tl.int32)
    tl.store(D + r, d, mask=r < R)


@triton.jit
def _count(IDX, D, K, DM: tl.constexpr, BK: tl.constexpr):
    i = tl.program_id(0) * BK + tl.arange(0, BK)
    m = i < K
    x = tl.load(IDX + i, mask=m, other=0)
    tl.atomic_add(D + x // DM, tl.full([BK], 1, tl.int32), mask=m)


@triton.jit
def _build(D, MKL, LIM, RSL, POSR, TOKR, CAND, X, RPOS, RSLOT, HD, DN, DNC, ST0, TILES, R, maxp, V,
           DM: tl.constexpr, BLOCK: tl.constexpr):
    """One program over every slot row: n = d + 1 rows per slot at off = cumsum(n) - n; row off + j feeds the slot's token
    (j = 0) or candidate j - 1 at position pos + j; it has a draft to verify when mkl <= j < d and j - mkl < lim; DN = the
    next row's token (the last row: row 0's), DNC = DN clamped to the vocabulary."""
    r = tl.arange(0, BLOCK)
    m = r < R
    d = tl.load(D + r, mask=m, other=0).to(tl.int64)
    n = tl.where(m, d + 1, 0)
    off = tl.cumsum(n, 0) - n
    mkl = tl.load(MKL + r, mask=m, other=0)
    lim = tl.load(LIM + r, mask=m, other=0)
    rs = tl.load(RSL + r, mask=m, other=0)
    pos = tl.load(POSR + r, mask=m, other=0)
    tok = tl.load(TOKR + r, mask=m, other=0)
    tnx = tl.load(TOKR + tl.where(r + 1 < R, r + 1, 0), mask=m, other=0)
    tl.store(TILES + r, rs.to(tl.int32), mask=m)
    tl.store(TILES + R + r, off.to(tl.int32), mask=m)
    tl.store(TILES + 2 * R + r, n.to(tl.int32), mask=m)
    tl.store(TILES + 3 * R + r, pos, mask=m)
    tl.store(ST0 + r, off + mkl, mask=m)
    p64 = pos.to(tl.int64)
    for j in tl.static_range(DM + 1):
        mj = m & (j < n)
        row = off + j
        if j == 0:
            xv = tok
        else:
            xv = tl.load(CAND + r * DM + (j - 1), mask=mj, other=0)
        if j < DM:
            dn = tl.where(j < n - 1, tl.load(CAND + r * DM + j, mask=mj & (j < n - 1), other=0), tnx)
        else:
            dn = tnx
        tl.store(X + row, xv, mask=mj)
        tl.store(RPOS + row, tl.minimum(p64 + j, maxp).to(tl.int32), mask=mj)
        tl.store(RSLOT + row, rs.to(tl.int32), mask=mj)
        tl.store(HD + row, ((j < d) & (j >= mkl) & ((j - mkl) < lim)).to(tl.int32), mask=mj)
        tl.store(DN + row, dn, mask=mj)
        tl.store(DNC + row, tl.minimum(tl.maximum(dn, 0), V - 1), mask=mj)


# ILOGS_GATE_BUILDP=1 (off): _buildp, _build over programs of BR slot rows with the row offsets from one torch.cumsum of d
# (the same rows and values as _build's single program; drafts and row layout only, never the bytes)
BUILDP = os.environ.get("ILOGS_GATE_BUILDP", "1") == "1"  # default on since v19.6


@triton.jit
def _buildp(D, CUM, MKL, LIM, RSL, POSR, TOKR, CAND, X, RPOS, RSLOT, HD, DN, DNC, ST0, TILES, R, maxp, V,
            DM: tl.constexpr, BR: tl.constexpr):
    """_build for rows r of one program: off = cumsum(d + 1) - (d + 1) = CUM[r] - d + r with CUM = cumsum(d) (int64)."""
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    m = r < R
    d = tl.load(D + r, mask=m, other=0).to(tl.int64)
    n = tl.where(m, d + 1, 0)
    off = tl.load(CUM + r, mask=m, other=0) - d + r
    mkl = tl.load(MKL + r, mask=m, other=0)
    lim = tl.load(LIM + r, mask=m, other=0)
    rs = tl.load(RSL + r, mask=m, other=0)
    pos = tl.load(POSR + r, mask=m, other=0)
    tok = tl.load(TOKR + r, mask=m, other=0)
    tnx = tl.load(TOKR + tl.where(r + 1 < R, r + 1, 0), mask=m, other=0)
    tl.store(TILES + r, rs.to(tl.int32), mask=m)
    tl.store(TILES + R + r, off.to(tl.int32), mask=m)
    tl.store(TILES + 2 * R + r, n.to(tl.int32), mask=m)
    tl.store(TILES + 3 * R + r, pos, mask=m)
    tl.store(ST0 + r, off + mkl, mask=m)
    p64 = pos.to(tl.int64)
    for j in tl.static_range(DM + 1):
        mj = m & (j < n)
        row = off + j
        if j == 0:
            xv = tok
        else:
            xv = tl.load(CAND + r * DM + (j - 1), mask=mj, other=0)
        if j < DM:
            dn = tl.where(j < n - 1, tl.load(CAND + r * DM + j, mask=mj & (j < n - 1), other=0), tnx)
        else:
            dn = tnx
        tl.store(X + row, xv, mask=mj)
        tl.store(RPOS + row, tl.minimum(p64 + j, maxp).to(tl.int32), mask=mj)
        tl.store(RSLOT + row, rs.to(tl.int32), mask=mj)
        tl.store(HD + row, ((j < d) & (j >= mkl) & ((j - mkl) < lim)).to(tl.int32), mask=mj)
        tl.store(DN + row, dn, mask=mj)
        tl.store(DNC + row, tl.minimum(tl.maximum(dn, 0), V - 1), mask=mj)


@triton.jit
def _mid(OK, SC, ACC, ST0, GN, GCNT, LOW, HIGH, CODE, OK2, W, P, SEL, CNT, R, BR: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    m = r < R
    ok = tl.load(OK + r, mask=m, other=0) != 0
    sc = tl.load(SC + r, mask=m, other=0)
    acc = tl.load(ACC + r, mask=m, other=0)
    lo = tl.load(LOW + sc, mask=m, other=0)
    ok2 = ok & (tl.load(GN + sc, mask=m, other=0) < tl.load(GCNT + sc, mask=m, other=0))
    tl.store(OK2 + r, ok2.to(tl.int32), mask=m)
    tl.store(W + r, tl.load(HIGH + sc, mask=m, other=0) - lo + 1, mask=m)
    tl.store(P + r, tl.load(CODE + sc, mask=m, other=0) - lo, mask=m)
    tl.store(SEL + r, tl.load(ST0 + r, mask=m, other=0) + acc, mask=m)
    tl.atomic_add(CNT, tl.sum(tl.where(ok & m, acc, 0), 0))
    tl.atomic_add(CNT + 1, tl.sum((ok & m).to(tl.int64), 0))


@triton.jit
def _post(OK, OK2, SC, RSL, ACC, NB, POSR, MKL, MK, ST0, D, USEC, ORDB, TOKENS, LO, HI, DN, REACH, TOOK, CALC, NC,
          GOFF, GTOK, STOK, SPOS, MKP, BITS, GPOS, END, TRAIL, LOW, HIGH, CODE, GN, ERR, Rt, maxp,
          IXM: tl.constexpr, HAS_MK: tl.constexpr, DM: tl.constexpr, DMP: tl.constexpr, DMP1: tl.constexpr):
    q = tl.program_id(0)
    ok = tl.load(OK + q) != 0
    ok2 = tl.load(OK2 + q) != 0
    acc = tl.load(ACC + q)
    o = tl.load(ORDB + q)
    jd = tl.arange(0, DMP)
    if IXM:
        reach = tl.load(REACH + q * DM + jd, mask=jd < DM, other=0) != 0
        took = tl.load(TOOK + q * DM + jd, mask=jd < DM, other=0) != 0
    else:
        dl = tl.maximum(tl.load(D + q).to(tl.int64) - tl.load(MKL + q), 0)
        reach = ok & (tl.load(USEC + q) == 0) & (jd < dl) & (jd <= acc) & (jd < DM)
        took = reach & (jd < acc)
    tl.atomic_add(CALC + o * DM + jd, tl.full([DMP], 1, tl.int32), mask=reach)  # integer counts; _fold adds them once
    tl.atomic_add(CALC + NC + o * DM + jd, tl.full([DMP], 1, tl.int32), mask=took)
    if ok:
        sc = tl.load(SC + q)
        rs = tl.load(RSL + q)
        nb = tl.load(NB + q)
        tk = tl.load(TOKENS + q)
        o2 = ok2.to(tl.int64)
        jj = tl.arange(0, DMP1)
        keep = (jj < acc + o2) & (jj < DM + 1)
        dv = tl.load(DN + tl.minimum(tl.load(ST0 + q) + jj, Rt - 1), mask=keep, other=0)
        forced = tl.where(jj < acc, dv, tk)
        tl.store(GTOK + tl.load(GOFF + sc) + nb + jj, forced.to(tl.int32), mask=keep)
        mkl = tl.load(MKL + q)
        tl.store(SPOS + rs, tl.minimum(tl.load(POSR + q).to(tl.int64) + acc + o2 + mkl, maxp).to(tl.int32))
        if ok2:
            tl.store(STOK + rs, tk)
            gpu_range._narrow_at(sc, tl.load(LO + q).to(tl.int64), tl.load(HI + q).to(tl.int64), BITS, GPOS, END, TRAIL, LOW, HIGH,
                                 CODE, GN, ERR)
        if HAS_MK:
            if tl.load(MK + q) != 0:
                tl.store(MKP + sc, tl.load(MKP + sc) + 1)


@triton.jit
def _fold(CAL0, CAL1, CALC, NC, BLOCK: tl.constexpr):
    """cal[k][cell] += (this step's count) as one float32 add, then clear the counts: index_put_(accumulate=True) sums a
    cell's duplicate 0 / 1 values first (exact) and adds the sum once, so its rounding (cells past 2^24) is this one."""
    i = tl.arange(0, BLOCK)
    m = i < NC
    k0 = tl.load(CALC + i, mask=m, other=0)
    k1 = tl.load(CALC + NC + i, mask=m, other=0)
    tl.store(CAL0 + i, tl.load(CAL0 + i, mask=m, other=0.0) + k0.to(tl.float32), mask=m)
    tl.store(CAL1 + i, tl.load(CAL1 + i, mask=m, other=0.0) + k1.to(tl.float32), mask=m)
    tl.store(CALC + i, tl.zeros([BLOCK], tl.int32), mask=m)
    tl.store(CALC + NC + i, tl.zeros([BLOCK], tl.int32), mask=m)


@triton.jit
def _qv(P, j, k, Cs, Bq):
    """engine_intv2_coder._q: the quantized CDF value of the first j tokens (operands >= 0: // truncates as torch floors)."""
    return tl.where(j <= 0, 0, ((P >> k) * Bq) // Cs + 2 * j)


# ILOGS_LG16=1 (off): the step's head writes uint16 tile-relative logits min(tile max - logit, NT - 1) (engine_intv3._ihead8 U16)
# and the fused CDF kernels read them with the tile maxima: the same CDF index min(row max - logit, NT - 1) (_cnt16)
LG16 = os.environ.get("ILOGS_LG16", "0") == "1"


@triton.jit
def _cnt16(LG, TM, TAB, mx, r, j, V, NT, sl, ntl, BNT: tl.constexpr):
    """exp_cdf counts of row r, columns j, from the uint16 logits: index min((row max - tile max) + u, NT - 1), int64."""
    m = j < V
    u = tl.load(LG + r * sl + j, mask=m, other=0).to(tl.int64)
    tm = tl.load(TM + r * ntl + j // BNT, mask=m, other=0).to(tl.int64)
    return tl.load(TAB + tl.minimum(mx.to(tl.int64) - tm + u, NT - 1), mask=m, other=0)


@triton.jit
def _iblk16(LG, MX, TM, TAB, PB, V, NT, sl, nb, ntl, BLK: tl.constexpr, BNT: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1)
    j = b * BLK + tl.arange(0, BLK)
    c = _cnt16(LG, TM, TAB, tl.load(MX + r), r, j, V, NT, sl, ntl, BNT).to(tl.int64)
    tl.store(PB + r * nb + b, tl.sum(c, 0))


@triton.jit
def _bnd(LG, MX, TAB, PB, T, INV, OKT, PC, KQ, CS, LO, HI, V, NT, sl, nb, ninv, nokt, Bq,
         PACK: tl.constexpr, BLK: tl.constexpr, NBP: tl.constexpr, U16: tl.constexpr = 0, TM=0, ntl=0, BNT: tl.constexpr = 1,
         FMT: tl.constexpr = 0):
    """engine_intv2_coder.bounds_fused after _iblk, per row: block prefix Pc = [0, cumsum(block sums)], (k, Cs) = _quant(total),
    the token's packed index, its in-block prefix and count (_ipart), (lo, hi) = _q of both ends, and the empty interval of an
    id outside the archive (_pk_empty). Pc, k, Cs are kept for _dec (decode_sel's prefix)."""
    r = tl.program_id(0).to(tl.int64)
    b = tl.arange(0, NBP)
    pb = tl.load(PB + r * nb + b, mask=b < nb, other=0)
    inc = tl.cumsum(pb, 0)
    tl.store(PC + r * (nb + 1), tl.zeros((), tl.int64))
    tl.store(PC + r * (nb + 1) + 1 + b, inc, mask=b < nb)
    C = tl.sum(pb, 0)
    bl = tl.zeros((), tl.int64)
    for q in tl.static_range(63):
        bl += (C >= (1 << q)).to(tl.int64)
    k = tl.maximum(bl - 32, 0)
    Cs = C >> k
    tl.store(KQ + r, k)
    tl.store(CS + r, Cs)
    t0 = tl.load(T + r)
    if PACK:
        t = tl.load(INV + tl.minimum(tl.maximum(t0, 0), ninv - 1))
    else:
        t = t0
    j = (t // BLK) * BLK + tl.arange(0, BLK)
    mx = tl.load(MX + r)
    if U16:
        c = _cnt16(LG, TM, TAB, mx, r, j, V, NT, sl, ntl, BNT).to(tl.int64)
    else:
        l = tl.load(LG + r * sl + j, mask=j < V, other=0)
        c = _counts(l, mx, j < V, TAB, NT, FMT, BLK)
    below = tl.sum(tl.where(j < t, c, 0), 0)
    at = tl.sum(tl.where(j == t, c, 0), 0)
    blk = t // BLK
    pm1 = tl.sum(tl.where(b == blk - 1, inc, 0), 0) + below  # Pc[blk] = inc[blk - 1] (Pc[0] = 0)
    lo = _qv(pm1, t, k, Cs, Bq)
    hi = _qv(pm1 + at, t + 1, k, Cs, Bq)
    if PACK:
        hi = tl.where(tl.load(OKT + tl.minimum(tl.maximum(t0, 0), nokt - 1)) != 0, hi, lo)
    tl.store(LO + r, lo)
    tl.store(HI + r, hi)


@triton.jit
def _dec(LG, ROWS, MX, TAB, PC, KQ, CS, W, P, COLS, TOK, LO, HI, V, NT, sl, nb, Bq,
         PACK: tl.constexpr, BLK: tl.constexpr, NBP: tl.constexpr, U16: tl.constexpr = 0, TM=0, ntl=0, BNT: tl.constexpr = 1,
         FMT: tl.constexpr = 0):
    """engine_intv2_coder.decode_sel, per decode row i (logits row ROWS[i]): the block whose quantized start scales to at most
    the decoder position (float64 floor(b / 2^30 * width), as torch), then the token inside it, and its (lo, hi)."""
    i = tl.program_id(0).to(tl.int64)
    r = tl.load(ROWS + i).to(tl.int64)
    k = tl.load(KQ + r)
    Cs = tl.load(CS + r)
    w = tl.load(W + i).to(tl.float64)
    p = tl.load(P + i).to(tl.float64)
    b = tl.arange(0, NBP)
    pc = tl.load(PC + r * (nb + 1) + b, mask=b < nb, other=0)
    qb = _qv(pc, b.to(tl.int64) * BLK, k, Cs, Bq)
    kb = tl.sum(((tl.floor(qb.to(tl.float64) / 1073741824.0 * w) <= p) & (b < nb)).to(tl.int64), 0) - 1
    base = tl.load(PC + r * (nb + 1) + kb)
    a = tl.arange(0, BLK)
    jf = kb * BLK + a
    mx = tl.load(MX + r)
    if U16:
        c = _cnt16(LG, TM, TAB, mx, r, jf, V, NT, sl, ntl, BNT).to(tl.int64)
    else:
        l = tl.load(LG + r * sl + jf, mask=jf < V, other=0)
        c = _counts(l, mx, jf < V, TAB, NT, FMT, BLK)
    inner = tl.cumsum(c, 0)
    pf = base + inner - c
    ok = (jf < V) & (tl.floor(_qv(pf, tl.minimum(jf, V), k, Cs, Bq).to(tl.float64) / 1073741824.0 * w) <= p)
    off = tl.sum(ok.to(tl.int64), 0) - 1
    tok = kb * BLK + off
    pfo = tl.sum(tl.where(a == off, pf, 0), 0)
    ino = tl.sum(tl.where(a == off, inner, 0), 0)
    tl.store(LO + i, _qv(pfo, tok, k, Cs, Bq))
    tl.store(HI + i, _qv(base + ino, tok + 1, k, Cs, Bq))
    if PACK:
        tok = tl.load(COLS + tok)
    tl.store(TOK + i, tok)


class FusedCDF:
    """bounds_fused + decode_sel (engine_intv2_coder) for one row bucket with their small torch ops in _bnd / _dec: the same
    integers (int64 and the same float64 floor test). Row max and block sums stay engine_intv2_coder's (_iblk)."""

    def __init__(self, C2, Rt, R, dev):
        self.C2, self.e = C2, C2._ENG[0]
        i64 = dict(dtype=torch.int64, device=dev)
        self.kq, self.cs, self.lo, self.hi = (torch.zeros(Rt, **i64) for _ in range(4))
        self.tok, self.dlo, self.dhi = (torch.zeros(R, **i64) for _ in range(3))
        self.pc = None
        pk = getattr(self.e, "pk", None)
        self.okt = pk["ok"].to(torch.int8) if pk is not None else None  # the archive's present-id flags as bytes

    def bounds(self, lg, t, tm16=None, bnt=1):
        """tm16 (ILOGS_LG16): lg is uint16 tile-relative with tile maxima tm16 [Rt, ntl] over tiles of bnt columns."""
        C2, e = self.C2, self.e
        Rt, V = lg.shape
        tm = tm16 if tm16 is not None else e.last_tmax if lg is e.last else None
        mx = (lg.amax(-1) if tm is None else tm.amax(-1)).contiguous()
        nb = -(-V // C2.BLOCK)
        pb = torch.empty(Rt, nb, dtype=torch.int64, device=lg.device)
        self.u16 = dict(U16=1, TM=tm16, ntl=tm16.shape[1], BNT=bnt) if tm16 is not None else {}
        if tm16 is not None:
            _iblk16[(Rt, nb)](lg, mx, tm16, e.exp_cdf32, pb, V, e.exp_cdf32.numel(), lg.stride(0), nb, tm16.shape[1], BLK=C2.BLOCK, BNT=bnt)
        else:
            C2._iblk[(Rt, nb)](lg, mx, e.exp_cdf32, pb, V, e.exp_cdf32.numel(), lg.stride(0), nb, BLK=C2.BLOCK, FMT=C2.CDF_FMT[0])
        if self.pc is None or self.pc.shape[1] != nb + 1:
            self.pc = torch.zeros(Rt, nb + 1, dtype=torch.int64, device=lg.device)
        pk = getattr(e, "pk", None)
        Bq = C2.TOTAL - 2 * getattr(e, "VL", e.V)
        _bnd[(Rt,)](lg, mx, e.exp_cdf32, pb, t, pk["inv"] if pk else t, self.okt if pk else t, self.pc, self.kq, self.cs, self.lo,
                    self.hi, V, e.exp_cdf32.numel(), lg.stride(0), nb, pk["inv"].numel() if pk else 1, pk["ok"].numel() if pk else 1,
                    Bq, PACK=pk is not None, BLK=C2.BLOCK, NBP=triton.next_power_of_2(nb), **self.u16, FMT=C2.CDF_FMT[0])
        self.mx, self.nb, self.Bq = mx, nb, Bq
        return self.lo, self.hi

    def decode(self, lg, rows, w, p):
        C2, e = self.C2, self.e
        pk = getattr(e, "pk", None)
        _dec[(rows.shape[0],)](lg, rows, self.mx, e.exp_cdf32, self.pc, self.kq, self.cs, w, p, pk["cols"] if pk else rows, self.tok,
                               self.dlo, self.dhi, lg.shape[1], e.exp_cdf32.numel(), lg.stride(0), self.nb, self.Bq,
                               PACK=pk is not None, BLK=C2.BLOCK, NBP=triton.next_power_of_2(self.nb + 1), **self.u16, FMT=C2.CDF_FMT[0])
        return self.tok, self.dlo, self.dhi


def make_step(c, R, K, g, st, dr, full, ordb, row_slot, tiles, lg, ctk, csc, cal, cnt, mkt, maxp, vc):
    """The fused step() for one row bucket (closure over persistent buffers, as _graph_gate's torch step)."""
    dev, eng, Dm = "cuda", c.eng, c.spec
    Rt = R + K
    DMP, DMP1 = triton.next_power_of_2(Dm), triton.next_power_of_2(Dm + 1)
    BR, BLOCK = 128, max(16, triton.next_power_of_2(R))
    nb_ = triton.cdiv(R, BR)
    i64 = dict(dtype=torch.int64, device=dev)
    i32 = dict(dtype=torch.int32, device=dev)
    s, sc, nb, tokr, mkl, lim, st0, acc, w, p, sel = (torch.zeros(R, **i64) for _ in range(11))
    ok, ok2, posr, usec, mk, d = (torch.zeros(R, **i32) for _ in range(6))
    pr = torch.zeros(R, Dm, dtype=torch.float32, device=dev)
    cand, sco = torch.zeros(R, Dm, **i64), torch.zeros(R, Dm, **i64)
    x, dn, dnc = torch.zeros(Rt, **i64), torch.zeros(Rt, **i64), torch.zeros(Rt, **i64)
    rpos, rslot, hd = torch.zeros(Rt, **i32), torch.zeros(Rt, **i32), torch.zeros(Rt, **i32)
    ct, ixm = c._ct, c._ix
    mkf, mkp = mkt if mkt is not None else (s, s)
    jd = torch.arange(Dm, device=dev)
    gdraft = type(dr) is gpu_draft.GpuDrafter
    # the int engines' forward() only widens rows, slots and positions to int64, and forward_rows narrows them back to int32
    fwd = eng.forward_rows if type(eng).forward.__qualname__ in ("IntV2Engine.forward", "IntV3Engine.forward") else eng.forward
    sel_ = getattr(vc, "decode_rows_sel", None)
    from ilogs.engine import intv2_coder as C2
    cdf = None  # ILOGS_FUSE_CDF=0: engine_intv2_coder's bounds_fused / decode_sel
    if (os.environ.get("ILOGS_FUSE_CDF", "1") == "1" and vc.bounds_rows_block is C2.bounds_fused and sel_ is C2.decode_sel
            and lg.dtype == torch.int32):
        cdf = FusedCDF(C2, Rt, R, dev)
        # bounds_fused's prefix of the last torch-CDF graph may hold blocks of the shared graph pool (_gpool) after that graph
        # is freed, and capture_begin then fails on the pool (use_count 0); the fused CDF never reads it
        C2._ENG[0].pref = None
    lg16 = None
    if LG16 and not C2.CDF_FMT[0] and cdf is not None and hasattr(eng, "head_u16_ok") and eng.head_u16_ok() and eng.exp_cdf32.numel() - 1 <= 65535:
        from ilogs.engine.intv3 import HEAD8_CFG
        pk_ = getattr(eng, "pk", None)
        if lg.shape[1] == (pk_["P"] if pk_ is not None else eng.V):
            # persistent per (rows, width): step graphs point into them
            lg16 = eng.__dict__.setdefault("_lg16", {}).setdefault((Rt, lg.shape[1]), torch.zeros(Rt, lg.shape[1], dtype=torch.uint16, device=dev))
            lg16_bn, lg16_cap = HEAD8_CFG[1], eng.exp_cdf32.numel() - 1
    nm = getattr(c, "_nm", None)  # ngram-mix (ilogs/engine/ngram_mix.py): per logits row draft column and weight, mixed CDF kernels
    if nm is not None:
        from ilogs.engine import ngram_mix as NM
        assert cdf is not None and lg16 is None, "ngram-mix needs the fused int CDF (ILOGS_FUSE_CDF=1, ILOGS_LG16=0)"
    c.stats["fuse_gate"] = dict(cdf=cdf is not None, lg16=lg16 is not None, agree=os.environ.get("ILOGS_GATE_AGREE", "0") == "1" and c._ct is not None and c._ix is None)  # which parts ran fused (read by the A/B scripts)
    from ilogs.engine.coder import _clook
    dummy_f = torch.zeros(1, dtype=torch.float32, device=dev)
    NC = cal[0].numel()
    calc = torch.zeros(2 * NC, **i32)  # this step's calibration counts (always zero between steps)
    # ILOGS_SEL_LOG (selector probe, research/compress/ilogs_research/sel_log.py; off by default): keep the GPU chain before the CPU override and the
    # step's calibrated table, and expose this bucket's buffers to the decoder's sampler. Off: no extra kernels in the graph.
    slog = dict(gfull=torch.zeros_like(full), cp=torch.zeros_like(cal[0])) if os.environ.get("ILOGS_SEL_LOG") else None
    if slog is not None:
        c.__dict__.setdefault("_sel_bufs", {})[R] = dict(slog, full=full, ordb=ordb, pr=pr, usec=usec, ctk=ctk, csc=csc, sco=sco, ok=ok,
                                                         ok2=ok2, s=s, nb=nb, d=d, acc=acc, mk=mk, mkl=mkl, lim=lim, K=K)

    # ILOGS_GATE_AGREE=1 (default off; drafts only, same bytes): rescale each depth's conditional P(accept) by an online factor per
    # (chain used: GPU / CPU, GPU and CPU chains equal through this depth, depth) = (accepted + 1) / (expected + 1), expected = the
    # sum of the unscaled conditional P over reached depths (selector replay: agreement is the cheap feature that pays at small k)
    agree = os.environ.get("ILOGS_GATE_AGREE", "0") == "1" and ct is not None and ixm is None
    if agree:
        gf, cell, cnd = torch.zeros_like(full), torch.zeros(R, Dm, **i64), torch.zeros(R, Dm, dtype=torch.float32, device=dev)
        if "gate_agr" not in st:  # [expected, accepted] per cell, shared by every row bucket's graph
            st["gate_agr"] = torch.zeros(2, 4 * Dm, dtype=torch.float32, device=dev)
        agr = st["gate_agr"]
        one = torch.ones(R, 1, dtype=torch.float32, device=dev)

    # ILOGS_DRAIN_CRIT=f (default 0 = off; drafts only, same bytes): once the queue is empty (st["drain_on"], set by the decoder), the
    # drafts of slots with fewer than f x the most remaining events of any live slot have their P divided by 2^10 (order kept
    # within each group): the drain ends when its slowest segment ends, so the slowest slots' drafts are worth more
    crit = float(os.environ.get("ILOGS_DRAIN_CRIT", "0") or 0)
    if crit:
        if "drain_on" not in st:
            st["drain_on"] = torch.zeros(1, **i64)
        don = st["drain_on"]

    def step():
        _rows[(nb_,)](row_slot, st["stream"], st["pos"], st["tok"], g.n, g.count, s, sc, ok, posr, tokr, nb, d, R, BR=BR)
        if gdraft:  # GpuDrafter.draft without its staging buffer and copy (same kernel, same arguments)
            _gd = dr
            gpu_draft._draft[(R,)](s, full, ordb, _gd.tok, _gd.off, _gd.g.n, _gd.done, _gd.ord, _gd.key, _gd.val, NORD=len(_gd.ord),
                                   SIZE=_gd.size, MASK=_gd.size - 1, K=_gd.k, KP=triton.next_power_of_2(_gd.k), pad=_gd.pad)
        else:
            dr.draft(s, full, order=ordb)
        cp = torch.cumprod((cal[1] + 1) / (cal[0] + 2), 1)  # [orders, Dm]: P(depths 1..j all accepted) (torch: same floats)
        if slog is not None:  # ILOGS_SEL_LOG
            slog["gfull"].copy_(full); slog["cp"].copy_(cp)
        if ct is not None:
            _clook[(R,)](s, ctk, csc, g.tok, g.off, g.n, ct["ord"], ct["key"], ct["dtok"], ct["dsc"],
                         NORD=len(ct["CD"].ORDERS), T=ct["T"], MASK=ct["T"] - 1, DMC=Dm, DMP=DMP)
        if agree:
            gf.copy_(full)
        _score[(nb_,)](full, ordb, cp, ctk, csc, pr, usec, R, c.start, HAS_CT=ct is not None, DM=Dm, DMP=DMP, BR=BR)
        if agree:
            ag = ((gf == ctk) & (ctk >= 0) & (gf != c.start) & (ordb[:, None] > 0)).long().cumprod(1)
            prev = torch.cat([one, pr[:, :-1]], 1)
            cnd.copy_(torch.where(prev > 0, pr / prev.clamp(min=1e-12), torch.zeros_like(pr)).clamp(max=1.0))
            cell.copy_(usec[:, None].long() * (2 * Dm) + ag * Dm + jd[None])
            pr.copy_(torch.cumprod((cnd * ((agr[1] + 1) / (agr[0] + 1))[cell]).clamp(max=0.995), 1))
        if ixm is not None:  # as the torch step: index tokens mixed per depth with the chain (ngram_gpu._ixmix)
            prv = pr / torch.cat([torch.ones_like(pr[:, :1]), pr[:, :-1]], 1).clamp(min=1e-12)
            cix, pix = ixm.chain(s, torch.where(pr > 0, full, c.start), prv, usec.long(), c.start)
            full.copy_(cix)
            pr.copy_(torch.cumprod(pix, 1))
        _cand[(nb_,)](full, pr, ok, sc, s, nb, mkf, mkp, mkp.numel(), cand, sco, mkl, lim, mk, R, c.marker if mkt is not None else 0,
                      HAS_MK=mkt is not None, DM=Dm, DMP=DMP, BR=BR)
        if crit:
            okb = ok != 0
            rem = torch.where(okb, g.count[sc] - g.n[sc], torch.zeros_like(sc))
            cold = okb & (rem.double() < crit * rem.max().double()) & (don > 0)
            # _seld keys keep 20 bits of P: a cold draft's P part drops 10 bits (P order kept within the cold and the hot drafts)
            low = cold[:, None] & (sco >= 0) & (sco < (1 << 46))
            sco.copy_(torch.where(low, ((sco >> 16) << 6) | (sco & 63), sco))
        if GATE_SEL and Dm < 64 and R * Dm >= K and BLOCK * DMP <= 32768:
            _seld[(1,)](sco, d, R, K, DM=Dm, DMP=DMP, BLOCK=BLOCK, num_warps=8)
        else:
            idx = torch.topk(sco.view(-1), K, sorted=False).indices
            _count[(triton.cdiv(K, 1024),)](idx, d, K, DM=Dm, BK=1024)
        if mkt is not None:  # a marker slot without its marker row (K < marker slots this step) waits a step (engine_coder._graph_gate)
            dfr = (mk != 0) & (d == 0)
            ok.masked_fill_(dfr, 0); mk.masked_fill_(dfr, 0); mkl.masked_fill_(dfr, 0)
        if BUILDP:
            _buildp[(nb_,)](d, torch.cumsum(d, 0, dtype=torch.int64), mkl, lim, row_slot, posr, tokr, cand, x, rpos, rslot, hd, dn, dnc,
                            st0, tiles, R, maxp, eng.V, DM=Dm, BR=BR)
        else:
            _build[(1,)](d, mkl, lim, row_slot, posr, tokr, cand, x, rpos, rslot, hd, dn, dnc, st0, tiles, R, maxp, eng.V,
                         DM=Dm, BLOCK=BLOCK, num_warps=8)
        if nm is not None:
            drm, lmm = nm.rows(R, Rt, s, ok, nb, st0, mkl, d, row_slot, x, g, Dm)
        h = fwd(x, rslot, rpos, tiles, qt=c.qt)
        if nm is not None:
            eng.logits(h, out=lg)
            lgc = lg
            blo, bhi = NM.cdf_bounds(cdf, lg, dnc, drm, lmm)
        elif lg16 is not None:
            lgc, tm16 = eng.head_logits(h, out=lg16, tmax=True, u16=lg16_cap)
            blo, bhi = cdf.bounds(lgc, dnc, tm16=tm16, bnt=lg16_bn)
        elif cdf is not None:
            eng.logits(h, out=lg)
            lgc = lg
            blo, bhi = cdf.bounds(lg, dnc)
        else:
            eng.logits(h, out=lg)
            blo, bhi = vc.bounds_rows_block(lg, dnc)
            blo, bhi = blo.contiguous(), bhi.contiguous()
        gpu_range._accept[(R,)](st0, sc, ok, hd, blo, bhi, acc, g.bits, g.pos, g.end, g.trail, g.low, g.high, g.code, g.n,
                                g.count, g.err)
        _mid[(nb_,)](ok, sc, acc, st0, g.n, g.count, g.low, g.high, g.code, ok2, w, p, sel, cnt, R, BR=BR)
        if nm is not None:
            tokens, lo, hi = NM.cdf_decode(cdf, lgc, sel, w, p, drm, lmm)
        elif cdf is not None:
            tokens, lo, hi = cdf.decode(lgc, sel, w, p)
        else:
            tokens, lo, hi = sel_(lg, sel, w, p) if sel_ is not None else vc.decode_rows_block(lg[sel], w, p)
        reach = took = dummy_f
        if ixm is not None:  # the index path's calibration masks (torch, as the torch step)
            okb, ok2b, accb = ok.bool(), ok2.bool(), acc
            kn = okb[:, None] & ((jd[None] < accb[:, None]) | ((jd[None] == accb[:, None]) & ok2b[:, None]))
            truth = torch.where(jd[None] < accb[:, None], full, tokens[:, None])
            ixm.learn(truth, kn)
            igt = ixm.last[2]
            reach = kn & (usec == 0)[:, None] & (igt >= 0)
            took = (reach & (igt == truth)).to(torch.int8)
            reach = reach.to(torch.int8)
        _post[(R,)](ok, ok2, sc, row_slot, acc, nb, posr, mkl, mk, st0, d, usec, ordb, tokens.contiguous(), lo.contiguous(),
                    hi.contiguous(), dn, reach, took, calc, NC, g.off, g.tok, st["tok"], st["pos"], mkp, g.bits, g.pos,
                    g.end, g.trail, g.low, g.high, g.code, g.n, g.err, Rt, maxp,
                    IXM=ixm is not None, HAS_MK=mkt is not None, DM=Dm, DMP=DMP, DMP1=DMP1)
        _fold[(1,)](cal[0], cal[1], calc, NC, BLOCK=triton.next_power_of_2(NC))
        if agree:
            dl = (d.long() - mkl).clamp(min=0)
            reach = (ok != 0)[:, None] & (jd[None] < dl[:, None]) & (jd[None] <= acc[:, None])
            agr[0].scatter_add_(0, cell.view(-1), (cnd * reach).view(-1))
            agr[1].scatter_add_(0, cell.view(-1), (reach & (jd[None] < acc[:, None])).float().view(-1))

    return step
