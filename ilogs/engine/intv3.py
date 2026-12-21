"""ilogs-int-v3 (v14) on CUDA: the integer program of ilogs/engine/intv3_ref.py on the kernels of ilogs-int-v2
(engine_intv2_fused.py, engine_int.py, engine_int_attn.py) plus what v3 changes:
  embedding   x0 = requant(head.w[t] * head.m[t], -(16 + E)) from the tied int8 head (no embedding tensor)
  static      norm8 / A8 / D8 sites with a fixed power-of-two step (_norm8s, _oreq3, _silureq3 with STATIC): no row max,
              rowscale 1 / 0 for the GEMM epilogue
  int8 q      _qkrope3 writes q as int8 with one power-of-two step e per (row, head); the attention runs one int8 dot and
              shifts the row's scores by SH - e (engine_int_attn Q8)
  int8 head   _ihead8: one int8 dot, times the row's integer multiplier m[t], then the per-row 15-bit multiplier and shift
              (64-bit product), clamped to +-2^30; logits only for the V real tokens; row max per column tile
The CDF (and the fused CDF kernels of engine_intv2_coder) is v2's over V tokens. IntV3Engine has IntV2Engine's interface for
EngineCoder (int_model= picks it from the file's format). Checked against the test vector by data/benchmarks/intv3_check.py.
"""
import os as _os
import torch
import triton
import triton.language as tl

from ilogs.engine.qwen3 import layer_windows, ring_sizes
ESH_HIST = None  # dict layer -> bincount of SH - qe + 64 (probe only)
from ilogs.engine.int_kernels import igemm_rq, _rq_c
from ilogs.engine.int_attn import iattn, iattn_split
BSKIP = int(_os.environ.get("ILOGS_IBSKIP", "0"))
SPLITW = int(_os.environ.get("ILOGS_ISPLITW", "0"))  # unzip: split-K attention also on windowed layers with W >= this (v18w2 globals at 8,192: same speed, job 2668337; off)
# warps of the per-row small kernels (0: Triton default 4); same integers, launch shape only (v16.7 unzip profile: 34% small kernels)
_W = lambda k: (dict(num_warps=int(_os.environ[k])) if int(_os.environ.get(k, "0")) else {})  # noqa: E731
SILU_W, NORM_W, OREQ_W = _W("ILOGS_SILU_WARPS"), _W("ILOGS_NORM_WARPS"), _W("ILOGS_OREQ_WARPS")
GUFUSE = _os.environ.get("ILOGS_GUFUSE", "0") == "1"  # gu GEMM + silu + static requant in one kernel (same integers; A/B, then default)
# BSKIP: zip attention: skip key blocks whose every p is 0 (same integers; slower, off)
# zip attention tiles: 64 queries x 8 warps (ILOGS_IQZIP / ILOGS_IZWARPS; was 16 x 4): same archives, zip GPU time -2 to -4% at
# 1 GB (job 2668020; kernel sweep data/benchmarks/results/v17_engine/zip_attn_sweep.json)
ZWARPS = int(_os.environ.get("ILOGS_IZWARPS", "8"))
ZSTAGES = int(_os.environ.get("ILOGS_IZSTAGES", "3"))
from ilogs.engine.intv2_fused import _bitlen, _isqrt, _norm8, _req8_rows, QKR_WARPS, RECOMP, SPLIT, SPLIT_T, SATV, SATV_
from ilogs.engine import intv2_coder as C2
from ilogs.engine.intv2_ref import H, HK, HD, POLY, OSH, TQ, QMAX, FRES, I64, requant as rq_ref
from ilogs.engine.intv3_ref import IntV3


# ILOGS_GEMM_EPI (report 01b Table 0b row 12): GEMM epilogues of static sites (rowscale 1 / 0) with per-column shifts and, in the
# fused gu + silu kernel, int32 values where they provably fit (_rq_c, _gu_epi32): same integers, less 64-bit work. v17.4-s4k
# ABAB (job 2674951): steady unzip +7.3% PairLogs, +6.9% enwik8, zip GPU -11%, same archives; v17.6-s4k +8.3% / +8.0% (job
# 2674952). Default on; 0: the old epilogues
GEMM_EPI = _os.environ.get("ILOGS_GEMM_EPI", "1") == "1"
# ILOGS_KV_HMAJ=N (probe, off): K / V of int8-key layers whose cache holds >= N positions are stored head-major ([slot, head,
# position, 128]; a permuted view, the kernels take strides), so one (tile, KV head) program reads contiguous bytes. Same integers.
KV_HMAJ = int(_os.environ.get("ILOGS_KV_HMAJ", "0"))
# Phase-2 kernel flags (GPU-kernel memo, 2026-12-11; all the same integers, off until A/B'd):
# ILOGS_GU_EPI2=1   _gu_epi2: the gu epilogue with one packed sigmoid gather and a 32-bit g * sigmoid(g) (needs self.epi2)
# ILOGS_QKR32=1     _qkrope3n: q/k norm + RoPE + KV write in int32 where the values provably fit (needs p["qkr32"])
# ILOGS_IATT_OREQ=1 the attention kernels write A8 themselves (engine_int_attn OREQ) at static a sites: no o buffer, no _oreq3
GU_EPI2 = _os.environ.get("ILOGS_GU_EPI2", "0") == "1"
# ILOGS_GU_EPI3=1 / 2 (off): _gu_epi3, the gu epilogue with both requants in int32 (split accumulator; needs p["epi3"], checked
# per layer at load, else the EPI2 / int64 path); 2: also g sigmoid(g) * u through one float64 product (no int64 left)
GU_EPI3 = int(_os.environ.get("ILOGS_GU_EPI3", "1"))  # default on since v18.10 (A/B 2677657)
QKR32 = _os.environ.get("ILOGS_QKR32", "1") == "1"  # default on since 2026-12-11 (v18.7; A/B 2676820, same bytes)
from ilogs.engine.int_attn import OREQ as IATT_OREQ  # noqa: E402
# ILOGS_QKFUSE=N (off): _igemm_qkr, the static qkv GEMM with q/k norm + RoPE + KV store as its epilogue, on calls of >= N rows
# (tiles ILOGS_QKFUSE_CFG "BM,warps,stages"); same integers, no int32 qkv buffer
# ILOGS_DOWN_F64=1 (off): _igemm_down_b F64 1 on calls below 8,192 rows: the block sum in float64 (exact below 2^53; needs
# d_ecap <= 23 and <= 32 blocks) and a per-column requant; same integers. Microbench 2678550: down kernel -14% at 3,008 rows,
# no gain at 16,384 rows.
DOWN_F64 = _os.environ.get("ILOGS_DOWN_F64", "0") == "1"
# ILOGS_DOWN_I32=1 (off): _igemm_down_b I32: per tile, if every row r passes S_r = sum_j BJ[tile, j] << (e_rj - m_r) < 2^31
# (m_r = min_j e_rj; BJ[tile, j] = 127 max over the tile's 64 columns n of sum_k |W[n, 128 j + k]| >= |A_j . W_j| for int8 A in
# [-127, 127]), the block sum runs in int32 as acc32 = sum_j (A_j . W_j) << (e_rj - m_r): every partial sum is bounded by S_r, every
# term is a multiple of 2^0 after the shift, so acc64 = acc32 << m_r exactly; other tiles keep the int64 sum. Same integers.
DOWN_I32 = int(_os.environ.get("ILOGS_DOWN_I32", "0"))
# ILOGS_NORM32=1 (off): _norm8s N32, the static norm sites in int32 where the values provably fit (needs p["n32"]); same integers
NORM32 = _os.environ.get("ILOGS_NORM32", "1") == "1"  # default on since v19.6 (same integers)
ZIP_HSPLIT = int(_os.environ.get("ILOGS_IATT_ZIP_HSPLIT", "1"))  # zip, head_windows layers: one attention launch per window (same integers)
QKFUSE = int(_os.environ.get("ILOGS_QKFUSE", "1"))  # default on since v19.2 (2026-12-12; A/B 2678086, 2678109: zip GPU -5%, unzip -3%, same bytes)
QKFUSE_CFG = tuple(int(v) for v in _os.environ.get("ILOGS_QKFUSE_CFG", "64,4,3").split(","))
RES64 = _os.environ.get("ILOGS_RES64", "1") == "1"  # o / down outputs in int64 (the spec); 0: the old int32 store (wraps)
# Timing-only probes (Fable review 2026-12-12; data/benchmarks/fable_probes.py), default off:
# ILOGS_PROBE_STATIC_D=1: d_block layers take the static-d path (_igemm_gu_silu + plain down GEMM at rowscale 1 / 0) with a fake
#   shift sd = static_log2["d"] + FACT of the int file: WRONG integers (zip and unzip agree, so archives still round-trip).
#   ILOGS_PROBE_STATIC_D=2: the tuned d_block gu kernel with a constant shift instead (fair static-d gu) + the same plain down GEMM.
# ILOGS_IZ_HW_STAGES (default 2, same integers): num_stages of the head_windows zip launches that take _iattn (ZIP_HSPLIT path).
PROBE_SD = int(_os.environ.get("ILOGS_PROBE_STATIC_D", "0"))  # 2: keep _igemm_gu_silu_b (EPI 3) with a fixed shift 8 (no row max, no DE), plain down GEMM
ZHW_STAGES = int(_os.environ.get("ILOGS_IZ_HW_STAGES", "2"))

@triton.jit
def _rq(u, s):
    """requant(u, s) of intv2_ref: round half up then arithmetic shift right by s, or shift left by -s (s int64 scalar)."""
    r = tl.maximum(s, 0)
    lf = tl.maximum(-s, 0)
    half = tl.where(r > 0, tl.full((), 1, tl.int64) << tl.maximum(r - 1, 0), 0)
    return ((u + half) >> r) << lf


@triton.jit
def _ones_rs(RS, RS0, row):
    tl.store(RS + row, 1)
    tl.store(RS0 + row, 0)


@triton.jit
def _norm8s(X, Y, G, X8, RS, RS0, N, MN, SHN, HAS_Y: tl.constexpr, BLOCK: tl.constexpr, N32: tl.constexpr = 0):
    """Static norm8 site: x = sat(x + y), R = (mN << 30) // n, y = (x' R + 2^15) >> 16, X8 = clamp((y G + half) >> shN).
    N32 (ILOGS_NORM32; IntV3Fast p["n32"] checks the bounds per site at load): int32 wherever the int64 value provably fits:
      x         int32 (stored saturated to +-SATV); max |x| from the int32 max and min, widened; x >> s0 in int32, |x'| < 2^18;
      sum, x'R  int64 (32 x 32 -> 64 products; R up to mN 2^30);
      y         |x'| < n, so |y| <= (mN << 14) + 1 < 2^31 (mN < 2^17): int32;
      y G       y = yh 2^15 + yl (arithmetic shift, 0 <= yl < 2^15), half = 2^(sh - 1) a multiple of 2^15 (sh >= 16):
                (y G + half) >> sh = (yh G + (yl G >> 15) + 2^(sh - 16)) >> (sh - 15) (nested floors), every term below 2^31."""
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK)
    mk = c < N
    if N32:
        x = tl.load(X + row * N + c, mask=mk, other=0)
        if HAS_Y:
            y = tl.load(Y + row * N + c, mask=mk, other=0).to(tl.int64)
            x = tl.minimum(tl.maximum(x.to(tl.int64) + y, -SATV_), SATV_).to(tl.int32)
            tl.store(X + row * N + c, x, mask=mk)
        mx = tl.maximum(tl.max(x, 0).to(tl.int64), -tl.min(x, 0).to(tl.int64))
        s0 = tl.maximum(_bitlen(mx) - 18, 0).to(tl.int32)
        xs = (x >> s0).to(tl.int64)
        n = _isqrt(tl.sum(xs * xs, 0)) + 1
        R = (MN.to(tl.int64) << 30) // n
        yv = ((xs * R + 32768) >> 16).to(tl.int32)
        g = tl.load(G + c, mask=mk, other=0)
        sh = SHN.to(tl.int32)
        v = ((yv >> 15) * g + (((yv & 32767) * g) >> 15) + (tl.full((), 1, tl.int32) << (sh - 16))) >> (sh - 15)
        tl.store(X8 + row * N + c, tl.minimum(tl.maximum(v, -127), 127).to(tl.int8), mask=mk)
        _ones_rs(RS, RS0, row)
        return
    x = tl.load(X + row * N + c, mask=mk, other=0).to(tl.int64)
    if HAS_Y:
        y = tl.load(Y + row * N + c, mask=mk, other=0).to(tl.int64)
        x = tl.minimum(tl.maximum(x + y, -SATV_), SATV_)
        tl.store(X + row * N + c, x.to(tl.int32), mask=mk)
    s0 = tl.maximum(_bitlen(tl.max(tl.abs(x), 0)) - 18, 0)
    xs = x >> s0
    n = _isqrt(tl.sum(xs * xs, 0)) + 1
    R = (MN.to(tl.int64) << 30) // n
    yv = (xs * R + 32768) >> 16
    g = tl.load(G + c, mask=mk, other=0).to(tl.int64)
    sh = SHN.to(tl.int64)
    X = tl.minimum(tl.maximum((yv * g + (tl.full((), 1, tl.int64) << (sh - 1))) >> sh, -127), 127)
    tl.store(X8 + row * N + c, X.to(tl.int8), mask=mk)
    _ones_rs(RS, RS0, row)


@triton.jit
def _qkrope3(QKV, POS, SLOT, COS, SIN, GQ, GK, Q8, QE, KC, VC, sqkv, sc_s, sc_p, sc_h, mq, shq, mk, shk,
             NH: tl.constexpr, NKV: tl.constexpr, D: tl.constexpr, TQ_: tl.constexpr, QMX: tl.constexpr, RING=0,
             K4: tl.constexpr = 0, KM=0, KE=0, km_s=0, ke_s=0, sv_s=0, sv_p=0, sv_h=0):
    """_qkrope of engine_intv2_fused with q as int8: e = max(0, bitlen(max |Q15|) - 7), Q8 = clamp(requant(Q15, e))."""
    row = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    HALF: tl.constexpr = D // 2
    j = tl.arange(0, HALF)
    base = QKV + row * sqkv + h * D
    a = tl.load(base + j).to(tl.int64)
    b = tl.load(base + HALF + j).to(tl.int64)
    pos = tl.load(POS + row).to(tl.int64)
    slot = tl.load(SLOT + row).to(tl.int64)
    cp = pos
    if RING > 0:
        cp = tl.where(pos < 64, pos, 64 + (pos - 64) % RING)
    if h >= NH + NKV:
        kh = h - NH - NKV
        dst = VC + slot * sv_s + cp * sv_p + kh * sv_h  # V strides (packed K4 keys have their own)
        tl.store(dst + j, tl.minimum(tl.maximum(a, -127), 127).to(tl.int8))
        tl.store(dst + HALF + j, tl.minimum(tl.maximum(b, -127), 127).to(tl.int8))
    else:
        isq = h < NH
        mx = tl.maximum(tl.max(tl.abs(a), 0), tl.max(tl.abs(b), 0))
        s0 = tl.maximum(_bitlen(mx) - 18, 0)
        a = a >> s0
        b = b >> s0
        s = _isqrt(tl.sum(a * a, 0) + tl.sum(b * b, 0)) + 1
        R = (TQ_ << 30) // s
        a = (a * R + (1 << 29)) >> 30
        b = (b * R + (1 << 29)) >> 30
        gp = tl.where(isq, GQ, GK)
        ga = tl.load(gp + j).to(tl.int64)
        gb = tl.load(gp + HALF + j).to(tl.int64)
        a = (a * ga + (1 << 13)) >> 14
        b = (b * gb + (1 << 13)) >> 14
        c = tl.load(COS + pos * HALF + j).to(tl.int64)
        sn = tl.load(SIN + pos * HALF + j).to(tl.int64)
        r1 = (a * c - b * sn + (1 << 13)) >> 14
        r2 = (b * c + a * sn + (1 << 13)) >> 14
        m = tl.where(isq, mq, mk).to(tl.int64)
        sh = tl.where(isq, shq, shk).to(tl.int64)
        y1 = _rq(r1 * m, sh)
        y2 = _rq(r2 * m, sh)
        if isq:
            y1 = tl.minimum(tl.maximum(y1, -QMX), QMX)
            y2 = tl.minimum(tl.maximum(y2, -QMX), QMX)
            e = tl.maximum(_bitlen(tl.maximum(tl.max(tl.abs(y1), 0), tl.max(tl.abs(y2), 0))) - 7, 0)
            z1 = tl.minimum(tl.maximum(_rq(y1, e), -127), 127)
            z2 = tl.minimum(tl.maximum(_rq(y2, e), -127), 127)
            qb = row * NH * D + h * D
            tl.store(Q8 + qb + j, z1.to(tl.int8))
            tl.store(Q8 + qb + HALF + j, z2.to(tl.int8))
            tl.store(QE + row * NH + h, e.to(tl.int32))
        elif K4:  # ilogs-int-v4 global layer: K4 from X = clamp(requant(R mk, shk - 8), +-(127 << 8)), m per 32 channels, E
            kh = h - NH
            x1 = tl.minimum(tl.maximum(_rq(r1 * m, sh - 8), -32512), 32512)
            x2 = tl.minimum(tl.maximum(_rq(r2 * m, sh - 8), -32512), 32512)
            lo = j < 32
            A0 = tl.max(tl.where(lo, tl.abs(x1), 0), 0)
            A1 = tl.max(tl.where(lo, 0, tl.abs(x1)), 0)
            A2 = tl.max(tl.where(lo, tl.abs(x2), 0), 0)
            A3 = tl.max(tl.where(lo, 0, tl.abs(x2)), 0)
            T = tl.maximum(tl.maximum(A0, A1), tl.maximum(A2, A3))
            cq = (T + 1784) // 1785
            E = tl.where(T > 0, _bitlen(tl.maximum(cq - 1, 0)), 0)
            d7 = tl.full((), 7, tl.int64) << E
            m0 = tl.maximum((A0 + d7 - 1) // d7, 1)
            m1 = tl.maximum((A1 + d7 - 1) // d7, 1)
            m2 = tl.maximum((A2 + d7 - 1) // d7, 1)
            m3 = tl.maximum((A3 + d7 - 1) // d7, 1)
            S1 = tl.where(lo, m0, m1) << E
            S2 = tl.where(lo, m2, m3) << E
            k1 = tl.where(x1 < 0, -1, 1) * ((2 * tl.abs(x1) + S1) // (2 * S1))
            k2 = tl.where(x2 < 0, -1, 1) * ((2 * tl.abs(x2) + S2) // (2 * S2))
            dst = KC + slot * sc_s + cp * sc_p + kh * sc_h
            q1 = tl.minimum(tl.maximum(k1, -7), 7) & 15
            q2 = tl.minimum(tl.maximum(k2, -7), 7) & 15
            tl.store(dst + j, (q1 | (q2 << 4)).to(tl.uint8))  # packed: channel j low, channel 64 + j high
            w = m0 | (m1 << 8) | (m2 << 16) | (m3 << 24)
            tl.store(KM + slot * km_s + cp * 8 + kh, w.to(tl.int32))
            tl.store(KE + slot * ke_s + cp * 8 + kh, E.to(tl.int8))
        else:
            kh = h - NH
            y1 = tl.minimum(tl.maximum(y1, -127), 127)
            y2 = tl.minimum(tl.maximum(y2, -127), 127)
            dst = KC + slot * sc_s + cp * sc_p + kh * sc_h
            tl.store(dst + j, y1.to(tl.int8))
            tl.store(dst + HALF + j, y2.to(tl.int8))


@triton.jit
def _qkrope3n(QKV, POS, SLOT, COS, SIN, GQ, GK, Q8, QE, KC, VC, sqkv, sc_s, sc_p, sc_h, mq, shq, mk, shk,
              NH: tl.constexpr, NKV: tl.constexpr, D: tl.constexpr, TQ_: tl.constexpr, QMX: tl.constexpr, RING=0, sv_s=0, sv_p=0, sv_h=0):
    """_qkrope3 (int8 K, no K4) with int32 arithmetic wherever the int64 value provably fits (ILOGS_QKR32; IntV3Fast._qkr32_ok
    checks the bounds per layer at load, else _qkrope3 runs). Same integers:
      max |x|   from the int32 max and min, widened (|-2^31| = 2^31 as in int64);
      x >> s0   int32 arithmetic shift of the same value, |x| <= 2^18;
      sum x^2   int64 (32 x 32 -> 64 products);
      x R       int64 (R = (TQ << 30) // s up to 2^45); |result| <= TQ since |x| < s;
      * G       |x G| + 2^13 <= TQ max|G| + 2^13 < 2^31 (checked), result |x| <= A = (TQ max|G| + 2^13) >> 14;
      RoPE      |a c -+ b s| + 2^13 <= 2 A max|cos, sin| + 2^13 < 2^31 (checked), result |r| <= 2 A + 1;
      r m       (2 A + 1) max(mq, mk) + 2^(sh - 1) < 2^31, sh >= 1 (checked): (r m + half) >> sh in int32;
      q         clamp to +-QMX, e and the second requant, clamp +-127: int32 (as _qkrope3 after its clamp)."""
    row = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    HALF: tl.constexpr = D // 2
    j = tl.arange(0, HALF)
    base = QKV + row * sqkv + h * D
    a = tl.load(base + j)
    b = tl.load(base + HALF + j)
    pos = tl.load(POS + row).to(tl.int64)
    slot = tl.load(SLOT + row).to(tl.int64)
    cp = pos
    if RING > 0:
        cp = tl.where(pos < 64, pos, 64 + (pos - 64) % RING)
    if h >= NH + NKV:
        kh = h - NH - NKV
        dst = VC + slot * sv_s + cp * sv_p + kh * sv_h
        tl.store(dst + j, tl.minimum(tl.maximum(a, -127), 127).to(tl.int8))
        tl.store(dst + HALF + j, tl.minimum(tl.maximum(b, -127), 127).to(tl.int8))
    else:
        isq = h < NH
        hi = tl.maximum(tl.max(a, 0), tl.max(b, 0)).to(tl.int64)
        lo = tl.minimum(tl.min(a, 0), tl.min(b, 0)).to(tl.int64)
        mx = tl.maximum(hi, -lo)
        s0 = tl.maximum(_bitlen(mx) - 18, 0).to(tl.int32)
        a = a >> s0
        b = b >> s0
        a64 = a.to(tl.int64)
        b64 = b.to(tl.int64)
        s = _isqrt(tl.sum(a64 * a64, 0) + tl.sum(b64 * b64, 0)) + 1
        R = (TQ_ << 30) // s
        a = ((a64 * R + (1 << 29)) >> 30).to(tl.int32)
        b = ((b64 * R + (1 << 29)) >> 30).to(tl.int32)
        gp = tl.where(isq, GQ, GK)
        a = (a * tl.load(gp + j) + (1 << 13)) >> 14
        b = (b * tl.load(gp + HALF + j) + (1 << 13)) >> 14
        c = tl.load(COS + pos * HALF + j)
        sn = tl.load(SIN + pos * HALF + j)
        r1 = (a * c - b * sn + (1 << 13)) >> 14
        r2 = (b * c + a * sn + (1 << 13)) >> 14
        m = tl.where(isq, mq, mk).to(tl.int32)
        sh = tl.where(isq, shq, shk).to(tl.int32)
        half = tl.full((), 1, tl.int32) << (sh - 1)
        y1 = (r1 * m + half) >> sh
        y2 = (r2 * m + half) >> sh
        if isq:
            y1 = tl.minimum(tl.maximum(y1, -QMX), QMX)
            y2 = tl.minimum(tl.maximum(y2, -QMX), QMX)
            e = tl.maximum(_bitlen(tl.maximum(tl.max(tl.abs(y1), 0), tl.max(tl.abs(y2), 0)).to(tl.int64)) - 7, 0).to(tl.int32)
            he = tl.where(e > 0, tl.full((), 1, tl.int32) << tl.maximum(e - 1, 0), 0)
            z1 = tl.minimum(tl.maximum((y1 + he) >> e, -127), 127)
            z2 = tl.minimum(tl.maximum((y2 + he) >> e, -127), 127)
            qb = row * NH * D + h * D
            tl.store(Q8 + qb + j, z1.to(tl.int8))
            tl.store(Q8 + qb + HALF + j, z2.to(tl.int8))
            tl.store(QE + row * NH + h, e)
        else:
            kh = h - NH
            dst = KC + slot * sc_s + cp * sc_p + kh * sc_h
            tl.store(dst + j, tl.minimum(tl.maximum(y1, -127), 127).to(tl.int8))
            tl.store(dst + HALF + j, tl.minimum(tl.maximum(y2, -127), 127).to(tl.int8))


@triton.jit
def _oreq3(O, EV, A8, RS, RS0, SA, N: tl.constexpr, STATIC: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, N)
    u = tl.load(O + row * N + c).to(tl.int64) << tl.load(EV + c).to(tl.int64)
    if STATIC:
        tl.store(A8 + row * N + c, tl.minimum(tl.maximum(_rq(u, SA.to(tl.int64)), -127), 127).to(tl.int8))
        _ones_rs(RS, RS0, row)
    else:
        _req8_rows(u, A8, RS, RS0, row, c, c < N, N, 1, False)


@triton.jit
def _silureq3(GU, SIG, D8, RS, RS0, SD, N: tl.constexpr, BLOCK: tl.constexpr, STATIC: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK)
    mk = c < N
    g = tl.load(GU + row * 2 * N + c, mask=mk, other=0).to(tl.int64)
    u = tl.load(GU + row * 2 * N + N + c, mask=mk, other=0).to(tl.int64)
    a = tl.abs(g)
    idx = tl.minimum(a >> 6, 1024)
    fr = tl.where(idx >= 1024, 0, a & 63)
    s0 = tl.load(SIG + idx).to(tl.int64)
    s1 = tl.load(SIG + idx + 1).to(tl.int64)
    sg = s0 + (((s1 - s0) * fr + 32) >> 6)
    sg = tl.where(g < 0, 65536 - sg, sg)
    hh = (((g * sg + (1 << 15)) >> 16) * u + (1 << 11)) >> 12
    if STATIC:
        tl.store(D8 + row * N + c, tl.minimum(tl.maximum(_rq(hh, SD.to(tl.int64)), -127), 127).to(tl.int8), mask=mk)
        _ones_rs(RS, RS0, row)
    else:
        _req8_rows(hh, D8, RS, RS0, row, c, mk, N, 1, False)


@triton.jit
def _igemm_gu_silu(A, W, RS, RS0, MQ, SH, SIG, D8, SD, M, NI, K, sa_m, sw_n, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """ILOGS_GUFUSE: the gu GEMM (columns c of g and NI + c of u in one tile) with _igemm_rq's requant, then _silureq3's
    STATIC body in the epilogue, writing D8 int8 [M, NI] directly (no int32 gu in memory, one launch less per layer).
    Same integers: each g, u passes the same int64 -> int32 store cast as the unfused path."""
    pm, pn = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    ag = tl.zeros([BM, BN], tl.int32)
    au = tl.zeros([BM, BN], tl.int32)
    for k in range(0, K, BK):
        kk = k + rk
        a = tl.load(A + rm[:, None] * sa_m + kk[None, :], mask=(rm[:, None] < M) & (kk[None, :] < K), other=0)
        wg = tl.load(W + rn[:, None] * sw_n + kk[None, :], mask=(rn[:, None] < NI) & (kk[None, :] < K), other=0)
        wu = tl.load(W + (NI + rn)[:, None] * sw_n + kk[None, :], mask=(rn[:, None] < NI) & (kk[None, :] < K), other=0)
        ag = tl.dot(a, tl.trans(wg), ag, out_dtype=tl.int32)
        au = tl.dot(a, tl.trans(wu), au, out_dtype=tl.int32)
    rs = tl.load(RS + rm, mask=rm < M, other=0).to(tl.int64)
    rs0 = tl.load(RS0 + rm, mask=rm < M, other=0).to(tl.int64)
    g = _rq_cols(ag, rs, rs0, MQ, SH, rn, NI)
    u = _rq_cols(au, rs, rs0, MQ + NI, SH + NI, rn, NI)
    a_ = tl.abs(g)
    idx = tl.minimum(a_ >> 6, 1024)
    fr = tl.where(idx >= 1024, 0, a_ & 63)
    s0 = tl.load(SIG + idx).to(tl.int64)
    s1 = tl.load(SIG + idx + 1).to(tl.int64)
    sg = s0 + (((s1 - s0) * fr + 32) >> 6)
    sg = tl.where(g < 0, 65536 - sg, sg)
    hh = (((g * sg + (1 << 15)) >> 16) * u + (1 << 11)) >> 12
    d = tl.minimum(tl.maximum(_rq(hh, tl.load(SD).to(tl.int64)), -127), 127).to(tl.int8)
    tl.store(D8 + rm[:, None] * NI + rn[None, :], d, mask=(rm[:, None] < M) & (rn[None, :] < NI))


@triton.jit
def _bitlen_v(v):
    """bitlen of each element of v >= 0 (int64 tensor): the number of k in 0..62 with v >= 2^k (intv2_ref.bitlen)."""
    b = tl.zeros(v.shape, tl.int64)
    for k in tl.static_range(63):
        b += (v >= (tl.full((), 1, tl.int64) << k)).to(tl.int64)
    return b


@triton.jit
def _igemm_qkr(A, W, MQ, SH, POS, SLOT, COS, SIN, GQ, GK, Q8, QE, KC, VC, M, K, sa_m, sw_n, sc_s, sc_p, sc_h, sv_s, sv_p, sv_h,
               mq, shq, mk, shk, NH: tl.constexpr, NKV: tl.constexpr, D: tl.constexpr, TQ_: tl.constexpr, QMX: tl.constexpr,
               BM: tl.constexpr, BK: tl.constexpr, RING=0):
    """ILOGS_QKFUSE: the static qkv GEMM (_igemm_rq RS1) with _qkrope3n as its epilogue, one program per (BM rows, head): the
    two halves of a head (columns j and D / 2 + j) accumulate side by side, then the same requant, norm, gains, RoPE, int8 q
    with its step e, int8 K / V into the caches. The int32 qkv never reaches memory. Same integers as igemm_rq + _qkrope3n
    (the row's values are computed with the same expressions, per row instead of per program; needs p["qkr32"])."""
    pm = tl.program_id(0)
    h = tl.program_id(1)
    HALF: tl.constexpr = D // 2
    rm = pm * BM + tl.arange(0, BM)
    ok = rm < M
    j = tl.arange(0, HALF)
    ca = h * D + j
    rk = tl.arange(0, BK)
    aa = tl.zeros([BM, HALF], tl.int32)
    ab = tl.zeros([BM, HALF], tl.int32)
    for k in range(0, K, BK):
        kk = k + rk
        x = tl.load(A + rm[:, None] * sa_m + kk[None, :], mask=ok[:, None] & (kk[None, :] < K), other=0)
        wa = tl.load(W + ca[:, None] * sw_n + kk[None, :], mask=kk[None, :] < K, other=0)
        wb = tl.load(W + (ca + HALF)[:, None] * sw_n + kk[None, :], mask=kk[None, :] < K, other=0)
        aa = tl.dot(x, tl.trans(wa), aa, out_dtype=tl.int32)
        ab = tl.dot(x, tl.trans(wb), ab, out_dtype=tl.int32)
    a = _rq_c(aa, tl.load(MQ + ca).to(tl.int64)[None, :], tl.load(SH + ca).to(tl.int64)[None, :]).to(tl.int32)
    b = _rq_c(ab, tl.load(MQ + ca + HALF).to(tl.int64)[None, :], tl.load(SH + ca + HALF).to(tl.int64)[None, :]).to(tl.int32)
    r64 = rm.to(tl.int64)
    pos = tl.load(POS + rm, mask=ok, other=0).to(tl.int64)
    slot = tl.load(SLOT + rm, mask=ok, other=0).to(tl.int64)
    cp = pos
    if RING > 0:
        cp = tl.where(pos < 64, pos, 64 + (pos - 64) % RING)
    okc = ok[:, None]
    if h >= NH + NKV:
        dst = VC + slot * sv_s + cp * sv_p + (h - NH - NKV) * sv_h
        tl.store(dst[:, None] + j[None, :], tl.minimum(tl.maximum(a, -127), 127).to(tl.int8), mask=okc)
        tl.store(dst[:, None] + HALF + j[None, :], tl.minimum(tl.maximum(b, -127), 127).to(tl.int8), mask=okc)
    else:
        isq = h < NH
        hi = tl.maximum(tl.max(a, 1), tl.max(b, 1)).to(tl.int64)
        lo = tl.minimum(tl.min(a, 1), tl.min(b, 1)).to(tl.int64)
        mx = tl.maximum(hi, -lo)
        s0 = tl.maximum(_bitlen_v(mx) - 18, 0).to(tl.int32)
        a = a >> s0[:, None]
        b = b >> s0[:, None]
        a64 = a.to(tl.int64)
        b64 = b.to(tl.int64)
        s = _isqrt(tl.sum(a64 * a64, 1) + tl.sum(b64 * b64, 1)) + 1
        R = (TQ_ << 30) // s
        a = ((a64 * R[:, None] + (1 << 29)) >> 30).to(tl.int32)
        b = ((b64 * R[:, None] + (1 << 29)) >> 30).to(tl.int32)
        gp = tl.where(isq, GQ, GK)
        a = (a * tl.load(gp + j)[None, :] + (1 << 13)) >> 14
        b = (b * tl.load(gp + HALF + j)[None, :] + (1 << 13)) >> 14
        c = tl.load(COS + pos[:, None] * HALF + j[None, :])
        sn = tl.load(SIN + pos[:, None] * HALF + j[None, :])
        r1 = (a * c - b * sn + (1 << 13)) >> 14
        r2 = (b * c + a * sn + (1 << 13)) >> 14
        m = tl.where(isq, mq, mk).to(tl.int32)
        sh = tl.where(isq, shq, shk).to(tl.int32)
        half = tl.full((), 1, tl.int32) << (sh - 1)
        y1 = (r1 * m + half) >> sh
        y2 = (r2 * m + half) >> sh
        if isq:
            y1 = tl.minimum(tl.maximum(y1, -QMX), QMX)
            y2 = tl.minimum(tl.maximum(y2, -QMX), QMX)
            e = tl.maximum(_bitlen_v(tl.maximum(tl.max(tl.abs(y1), 1), tl.max(tl.abs(y2), 1)).to(tl.int64)) - 7, 0).to(tl.int32)
            he = tl.where(e > 0, tl.full(e.shape, 1, tl.int32) << tl.maximum(e - 1, 0), 0)
            z1 = tl.minimum(tl.maximum((y1 + he[:, None]) >> e[:, None], -127), 127)
            z2 = tl.minimum(tl.maximum((y2 + he[:, None]) >> e[:, None], -127), 127)
            qb = Q8 + r64 * (NH * D) + h * D
            tl.store(qb[:, None] + j[None, :], z1.to(tl.int8), mask=okc)
            tl.store(qb[:, None] + HALF + j[None, :], z2.to(tl.int8), mask=okc)
            tl.store(QE + r64 * NH + h, e, mask=ok)
        else:
            dst = KC + slot * sc_s + cp * sc_p + (h - NH) * sc_h
            tl.store(dst[:, None] + j[None, :], tl.minimum(tl.maximum(y1, -127), 127).to(tl.int8), mask=okc)
            tl.store(dst[:, None] + HALF + j[None, :], tl.minimum(tl.maximum(y2, -127), 127).to(tl.int8), mask=okc)


@triton.jit
def _igemm_gu_silu_b(A, W, RS, RS0, MQ, SH, SIG, D8, DE, M, NI, K, ECAP, sa_m, sw_n, NB, BM: tl.constexpr, BK: tl.constexpr,
                     DB: tl.constexpr, EPI: tl.constexpr = 0, SDP: tl.constexpr = 0):
    """d_block (meta d_block = DB = 128): the gu GEMM for one block of DB MLP channels (g and u), _silureq3's h in the
    epilogue, then IntV3.down_block's int8 step: hh = clamp(h, +-127 << ECAP), e = max(bitlen(row's block absmax) - 7, 0),
    D8 = clamp(rq(hh, e), -127, 127); writes D8 int8 [M, NI] and DE int8 [M, NB] (column pn)."""
    pm, pn = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * DB + tl.arange(0, DB)
    rk = tl.arange(0, BK)
    ag = tl.zeros([BM, DB], tl.int32)
    au = tl.zeros([BM, DB], tl.int32)
    for k in range(0, K, BK):
        kk = k + rk
        a = tl.load(A + rm[:, None] * sa_m + kk[None, :], mask=(rm[:, None] < M) & (kk[None, :] < K), other=0)
        wg = tl.load(W + rn[:, None] * sw_n + kk[None, :], mask=(rn[:, None] < NI) & (kk[None, :] < K), other=0)
        wu = tl.load(W + (NI + rn)[:, None] * sw_n + kk[None, :], mask=(rn[:, None] < NI) & (kk[None, :] < K), other=0)
        ag = tl.dot(a, tl.trans(wg), ag, out_dtype=tl.int32)
        au = tl.dot(a, tl.trans(wu), au, out_dtype=tl.int32)
    if EPI == 3:
        _gu_epi3(ag, au, MQ, SH, SIG, D8, DE, M, NI, ECAP, NB, rm, rn, pn, 0, SDP)
        return
    if EPI == 4:
        _gu_epi3(ag, au, MQ, SH, SIG, D8, DE, M, NI, ECAP, NB, rm, rn, pn, 1)
        return
    if EPI == 2:  # SIG is the packed table
        _gu_epi2(ag, au, MQ, SH, SIG, D8, DE, M, NI, ECAP, NB, rm, rn, pn)
        return
    if EPI:
        _gu_epi32(ag, au, MQ, SH, SIG, D8, DE, M, NI, ECAP, NB, rm, rn, pn)
        return
    rs = tl.load(RS + rm, mask=rm < M, other=0).to(tl.int64)
    rs0 = tl.load(RS0 + rm, mask=rm < M, other=0).to(tl.int64)
    g = _rq_cols(ag, rs, rs0, MQ, SH, rn, NI)
    u = _rq_cols(au, rs, rs0, MQ + NI, SH + NI, rn, NI)
    a_ = tl.abs(g)
    idx = tl.minimum(a_ >> 6, 1024)
    fr = tl.where(idx >= 1024, 0, a_ & 63)
    s0 = tl.load(SIG + idx).to(tl.int64)
    s1 = tl.load(SIG + idx + 1).to(tl.int64)
    sg = s0 + (((s1 - s0) * fr + 32) >> 6)
    sg = tl.where(g < 0, 65536 - sg, sg)
    hh = (((g * sg + (1 << 15)) >> 16) * u + (1 << 11)) >> 12
    lim = tl.full((), 127, tl.int64) << ECAP.to(tl.int64)
    hh = tl.minimum(tl.maximum(hh, -lim), lim)
    hh = tl.where(rn[None, :] < NI, hh, 0)
    e = tl.maximum(_bitlen_v(tl.max(tl.abs(hh), 1)) - 7, 0)
    d = tl.minimum(tl.maximum(_rq(hh, e[:, None]), -127), 127).to(tl.int8)
    tl.store(D8 + rm[:, None] * NI + rn[None, :], d, mask=(rm[:, None] < M) & (rn[None, :] < NI))
    tl.store(DE + rm * NB + pn, e.to(tl.int8), mask=rm < M)


@triton.jit
def _gu_epi32(ag, au, MQ, SH, SIG, D8, DE, M, NI, ECAP, NB, rm, rn, pn):
    """_igemm_gu_silu_b's epilogue at rowscale 1 / 0 (static x2 site; ILOGS_GEMM_EPI, report 01b Table 0b row 12), with
    int32 values wherever the int64 one provably fits, so the same integers with about half the 64-bit work:
      g, u    _rq_c with per-column shifts, then the int32 store cast (as _rq_cols);
      idx, fr |g| >> 6 and |g| & 63 from |max(g, 1 - 2^31)| (g = -2^31 gives idx 1024 either way, and fr is 0 at idx 1024);
      sg      in [0, 65536] (SIG in [0, 2^16], checked at load), (s1 - s0) fr < 2^23;
      t       ((g sg + 2^15) >> 16) lies in [-2^31, 2^31) for |sg| <= 2^16: int32 after a 64-bit product;
      hh      (t u + 2^11) >> 12 in int64, then clamped to +-127 << ECAP < 2^30 (ECAP <= 23, checked): int32 from there;
      D8      (hh + 2^(e-1)) >> e with 0 <= e <= ECAP: below 2^31."""
    mg = tl.load(MQ + rn, mask=rn < NI, other=0).to(tl.int64)[None, :]
    sg_ = tl.load(SH + rn, mask=rn < NI, other=0).to(tl.int64)[None, :]
    mu = tl.load(MQ + NI + rn, mask=rn < NI, other=0).to(tl.int64)[None, :]
    su = tl.load(SH + NI + rn, mask=rn < NI, other=0).to(tl.int64)[None, :]
    g = _rq_c(ag, mg, sg_).to(tl.int32)
    u = _rq_c(au, mu, su).to(tl.int32)
    a_ = tl.abs(tl.maximum(g, -2147483647))
    idx = tl.minimum(a_ >> 6, 1024)
    fr = tl.where(idx >= 1024, 0, a_ & 63)
    s0 = tl.load(SIG + idx)
    s1 = tl.load(SIG + idx + 1)
    sg = s0 + (((s1 - s0) * fr + 32) >> 6)
    sg = tl.where(g < 0, 65536 - sg, sg)
    t = ((g.to(tl.int64) * sg.to(tl.int64) + (1 << 15)) >> 16).to(tl.int32)
    hh = (t.to(tl.int64) * u.to(tl.int64) + (1 << 11)) >> 12
    lim = tl.full((), 127, tl.int64) << ECAP.to(tl.int64)
    h = tl.minimum(tl.maximum(hh, -lim), lim).to(tl.int32)
    h = tl.where(rn[None, :] < NI, h, 0)
    e = tl.maximum(_bitlen_v(tl.max(tl.abs(h), 1).to(tl.int64)) - 7, 0).to(tl.int32)
    half = tl.where(e > 0, tl.full(e.shape, 1, tl.int32) << tl.maximum(e - 1, 0), 0)
    d = tl.minimum(tl.maximum((h + half[:, None]) >> e[:, None], -127), 127).to(tl.int8)
    tl.store(D8 + rm[:, None] * NI + rn[None, :], d, mask=(rm[:, None] < M) & (rn[None, :] < NI))
    tl.store(DE + rm * NB + pn, e.to(tl.int8), mask=rm < M)


@triton.jit
def _gu_epi2(ag, au, MQ, SH, SIGP, D8, DE, M, NI, ECAP, NB, rm, rn, pn):
    """_gu_epi32 with (ILOGS_GU_EPI2; IntV3Fast.epi2 checks the table at load):
      one gather  SIGP[idx] = s0 | (s1 - s0) << 17 for idx 0 .. 1024 (s0 <= 2^16, 0 <= s1 - s0 < 2^9): sg as before;
      t           for |g| < 2^16 (idx < 1024) in unsigned 32 bits: with x = |g| sg' <= (2^16 - 1) 2^16 (sg' = sg or 2^16 - sg),
                  (g sg' + 2^15) >> 16 = (x + 2^15) >> 16 for g >= 0 and -((x + 2^15 - 1) >> 16) for g < 0 (floor of a
                  negative = -ceil); for idx = 1024, SIG[1024] = 2^16 (checked) gives t = g (g > 0) or 0 (g < 0) exactly."""
    mg = tl.load(MQ + rn, mask=rn < NI, other=0).to(tl.int64)[None, :]
    sg_ = tl.load(SH + rn, mask=rn < NI, other=0).to(tl.int64)[None, :]
    mu = tl.load(MQ + NI + rn, mask=rn < NI, other=0).to(tl.int64)[None, :]
    su = tl.load(SH + NI + rn, mask=rn < NI, other=0).to(tl.int64)[None, :]
    g = _rq_c(ag, mg, sg_).to(tl.int32)
    u = _rq_c(au, mu, su).to(tl.int32)
    a_ = tl.abs(tl.maximum(g, -2147483647))
    idx = tl.minimum(a_ >> 6, 1024)
    big = idx >= 1024
    fr = tl.where(big, 0, a_ & 63)
    w = tl.load(SIGP + idx)
    sg = (w & 131071) + ((((w >> 17) * fr) + 32) >> 6)
    neg = g < 0
    sg = tl.where(neg, 65536 - sg, sg)
    x = tl.where(big, 0, a_).to(tl.uint32) * sg.to(tl.uint32)
    tp = ((x + 32768) >> 16).to(tl.int32)
    tn = ((x + 32767) >> 16).to(tl.int32)
    t = tl.where(big, tl.where(neg, 0, g), tl.where(neg, -tn, tp))
    hh = (t.to(tl.int64) * u.to(tl.int64) + (1 << 11)) >> 12
    lim = tl.full((), 127, tl.int64) << ECAP.to(tl.int64)
    h = tl.minimum(tl.maximum(hh, -lim), lim).to(tl.int32)
    h = tl.where(rn[None, :] < NI, h, 0)
    e = tl.maximum(_bitlen_v(tl.max(tl.abs(h), 1).to(tl.int64)) - 7, 0).to(tl.int32)
    half = tl.where(e > 0, tl.full(e.shape, 1, tl.int32) << tl.maximum(e - 1, 0), 0)
    d = tl.minimum(tl.maximum((h + half[:, None]) >> e[:, None], -127), 127).to(tl.int8)
    tl.store(D8 + rm[:, None] * NI + rn[None, :], d, mask=(rm[:, None] < M) & (rn[None, :] < NI))
    tl.store(DE + rm * NB + pn, e.to(tl.int8), mask=rm < M)


@triton.jit
def _rq32(acc, m, sh):
    """(acc m + 2^(sh - 1)) >> sh in int32, for 8 <= sh <= 30, 0 <= m and |acc >> 8| m + m + 2^22 < 2^31 (checked at load for
    |acc| <= 2^24 = 1024 x 128 x 128, the int8 dot's bound): acc = ah 2^8 + al, 0 <= al < 2^8 (arithmetic shift), so
    floor((ah m 2^8 + (al m + half)) / 2^sh) = floor((ah m + floor((al m + half) / 2^8)) / 2^(sh - 8)) (nested floors);
    al m + half < 2^8 m + 2^29 < 2^31."""
    ah = acc >> 8
    al = acc & 255
    b = al * m + (tl.full(sh.shape, 1, tl.int32) << (sh - 1))
    return (ah * m + (b >> 8)) >> (sh - 8)


@triton.jit
def _gu_epi3(ag, au, MQ, SH, SIGP, D8, DE, M, NI, ECAP, NB, rm, rn, pn, F64: tl.constexpr, SDP: tl.constexpr = 0):
    """_gu_epi2 with the two requants in int32 (_rq32; ILOGS_GU_EPI3, IntV3Fast p["epi3"]) and, F64, hh = (t u + 2^11) >> 12
    clamped to +-lim through float64: t u is exact below 2^53, and a product at or above 2^53 rounds to a float64 whose
    quotient by 2^12 is still above lim = 127 << ECAP < 2^31 (ECAP <= 23), so the clamp gives +-lim as the int64 does;
    (f + 2048) / 4096 and floor are exact (power-of-two scaling)."""
    mg = tl.load(MQ + rn, mask=rn < NI, other=0).to(tl.int32)[None, :]
    sg_ = tl.load(SH + rn, mask=rn < NI, other=8).to(tl.int32)[None, :]
    mu = tl.load(MQ + NI + rn, mask=rn < NI, other=0).to(tl.int32)[None, :]
    su = tl.load(SH + NI + rn, mask=rn < NI, other=8).to(tl.int32)[None, :]
    g = _rq32(ag, mg, sg_)
    u = _rq32(au, mu, su)
    a_ = tl.abs(tl.maximum(g, -2147483647))
    idx = tl.minimum(a_ >> 6, 1024)
    big = idx >= 1024
    fr = tl.where(big, 0, a_ & 63)
    w = tl.load(SIGP + idx)
    sg = (w & 131071) + ((((w >> 17) * fr) + 32) >> 6)
    neg = g < 0
    sg = tl.where(neg, 65536 - sg, sg)
    x = tl.where(big, 0, a_).to(tl.uint32) * sg.to(tl.uint32)
    tp = ((x + 32768) >> 16).to(tl.int32)
    tn = ((x + 32767) >> 16).to(tl.int32)
    t = tl.where(big, tl.where(neg, 0, g), tl.where(neg, -tn, tp))
    if F64:
        limf = (tl.full((), 127, tl.int32) << ECAP).to(tl.float64)
        hf = tl.floor((t.to(tl.float64) * u.to(tl.float64) + 2048.0) * 0.000244140625)
        h = tl.minimum(tl.maximum(hf, -limf), limf).to(tl.int32)
    else:
        hh = (t.to(tl.int64) * u.to(tl.int64) + (1 << 11)) >> 12
        lim = tl.full((), 127, tl.int64) << ECAP.to(tl.int64)
        h = tl.minimum(tl.maximum(hh, -lim), lim).to(tl.int32)
    h = tl.where(rn[None, :] < NI, h, 0)
    hm = tl.max(tl.abs(h), 1)  # < 2^31 (|h| <= 127 << ECAP): max(bitlen - 7, 0) = the number of k in 7 .. 30 with hm >= 2^k
    if SDP:  # ILOGS_PROBE_STATIC_D=2 (timing probe): a fixed shift, no row max, no exponents
        d = tl.minimum(tl.maximum((h + 128) >> 8, -127), 127).to(tl.int8)
        tl.store(D8 + rm[:, None] * NI + rn[None, :], d, mask=(rm[:, None] < M) & (rn[None, :] < NI))
        return
    e = tl.zeros(hm.shape, tl.int32)
    for k in tl.static_range(7, 31):
        e += (hm >= (1 << k)).to(tl.int32)
    half = tl.where(e > 0, tl.full(e.shape, 1, tl.int32) << tl.maximum(e - 1, 0), 0)
    d = tl.minimum(tl.maximum((h + half[:, None]) >> e[:, None], -127), 127).to(tl.int8)
    tl.store(D8 + rm[:, None] * NI + rn[None, :], d, mask=(rm[:, None] < M) & (rn[None, :] < NI))
    tl.store(DE + rm * NB + pn, e.to(tl.int8), mask=rm < M)


@triton.jit
def _igemm_down_b(A, DE, W, MQ, SH, Y, M, N, K, NB, sa_m, sw_n, BM: tl.constexpr, BN: tl.constexpr, DB: tl.constexpr,
                  F64: tl.constexpr = 0, I32: tl.constexpr = 0, BJ=0, NBP: tl.constexpr = 32, PAIR: tl.constexpr = 0):
    """d_block: Y = requant(acc64 * m, sh), acc64 = sum over K-blocks j of (A_j . W_j) << DE[row, j] (int32 dot per block of
    DB, int64 sum; rowscale 1 / 0), the int32 store cast of _igemm_rq.
    F64 (ILOGS_DOWN_F64): 1 the block sum in float64, acc += float(A_j . W_j) * 2^e: every term (|dot| < 2^21, e <= ECAP <= 23)
    and every partial sum (NB <= 32 blocks: < 2^49) is an integer below 2^53, so products and sums are exact and the int64
    cast returns acc64; then _rq_c's per-column shift and half (the same expression as below). 2: int64 sum, _rq_c epilogue."""
    pm, pn = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, DB)
    if F64:
        if F64 == 1:
            accf = tl.zeros([BM, BN], tl.float64)
        else:
            acci = tl.zeros([BM, BN], tl.int64)
        for j in range(0, NB):
            kk = j * DB + rk
            a = tl.load(A + rm[:, None] * sa_m + kk[None, :], mask=(rm[:, None] < M) & (kk[None, :] < K), other=0)
            w = tl.load(W + rn[:, None] * sw_n + kk[None, :], mask=(rn[:, None] < N) & (kk[None, :] < K), other=0)
            aj = tl.dot(a, tl.trans(w), out_dtype=tl.int32)
            e = tl.load(DE + rm * NB + j, mask=rm < M, other=0).to(tl.int64)
            if F64 == 1:
                accf += aj.to(tl.float64) * (tl.full(e.shape, 1, tl.int64) << e).to(tl.float64)[:, None]
            else:
                acci += aj.to(tl.int64) << e[:, None]
        if F64 == 1:
            acci = accf.to(tl.int64)
        mq = tl.load(MQ + rn, mask=rn < N, other=0).to(tl.int64)
        sh = tl.load(SH + rn, mask=rn < N, other=0).to(tl.int64)
        y = _rq_c(acci, mq[None, :], sh[None, :])
        tl.store(Y + rm[:, None] * N + rn[None, :], y.to(Y.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))
        return
    if I32:  # ILOGS_DOWN_I32: int32 block sum on tiles whose rows all pass the bound (see DOWN_I32)
        jj = tl.arange(0, NBP)
        vj = (rm[:, None] < M) & (jj[None, :] < NB)
        et = tl.load(DE + rm[:, None] * NB + jj[None, :], mask=vj, other=0).to(tl.int32)
        mr = tl.min(tl.where(vj, et, 64), 1)
        mr = tl.where(rm < M, mr, 0)
        bj = tl.load(BJ + pn * NB + jj, mask=jj < NB, other=0).to(tl.int64)
        sr = tl.sum(tl.where(vj, bj[None, :] << (et - mr[:, None]).to(tl.int64), 0), 1)
        slow = tl.max((sr >= 2147483648).to(tl.int32), 0)
        if slow == 0:
            acc32 = tl.zeros([BM, BN], tl.int32)
            for j in range(0, NB):
                kk = j * DB + rk
                a = tl.load(A + rm[:, None] * sa_m + kk[None, :], mask=(rm[:, None] < M) & (kk[None, :] < K), other=0)
                w = tl.load(W + rn[:, None] * sw_n + kk[None, :], mask=(rn[:, None] < N) & (kk[None, :] < K), other=0)
                aj = tl.dot(a, tl.trans(w), out_dtype=tl.int32)
                e = tl.load(DE + rm * NB + j, mask=rm < M, other=0).to(tl.int32)
                acc32 += aj << (e - mr)[:, None]
            acc = acc32.to(tl.int64) << mr.to(tl.int64)[:, None]
        else:
            acc = tl.zeros([BM, BN], tl.int64)
            for j in range(0, NB):
                kk = j * DB + rk
                a = tl.load(A + rm[:, None] * sa_m + kk[None, :], mask=(rm[:, None] < M) & (kk[None, :] < K), other=0)
                w = tl.load(W + rn[:, None] * sw_n + kk[None, :], mask=(rn[:, None] < N) & (kk[None, :] < K), other=0)
                aj = tl.dot(a, tl.trans(w), out_dtype=tl.int32)
                e = tl.load(DE + rm * NB + j, mask=rm < M, other=0).to(tl.int64)
                acc += aj.to(tl.int64) << e[:, None]
    elif PAIR:  # ILOGS_DOWN_PAIR (probe): two blocks per iteration, both dots issued before either shift-add (NB even)
        acc = tl.zeros([BM, BN], tl.int64)
        for j2 in range(0, NB // 2):
            j = 2 * j2
            kk = j * DB + rk
            a = tl.load(A + rm[:, None] * sa_m + kk[None, :], mask=(rm[:, None] < M) & (kk[None, :] < K), other=0)
            w = tl.load(W + rn[:, None] * sw_n + kk[None, :], mask=(rn[:, None] < N) & (kk[None, :] < K), other=0)
            a2 = tl.load(A + rm[:, None] * sa_m + (kk + DB)[None, :], mask=(rm[:, None] < M) & ((kk + DB)[None, :] < K), other=0)
            w2 = tl.load(W + rn[:, None] * sw_n + (kk + DB)[None, :], mask=(rn[:, None] < N) & ((kk + DB)[None, :] < K), other=0)
            aj = tl.dot(a, tl.trans(w), out_dtype=tl.int32)
            aj2 = tl.dot(a2, tl.trans(w2), out_dtype=tl.int32)
            e = tl.load(DE + rm * NB + j, mask=rm < M, other=0).to(tl.int64)
            e2 = tl.load(DE + rm * NB + j + 1, mask=rm < M, other=0).to(tl.int64)
            acc += (aj.to(tl.int64) << e[:, None]) + (aj2.to(tl.int64) << e2[:, None])
    else:
        acc = tl.zeros([BM, BN], tl.int64)
        for j in range(0, NB):
            kk = j * DB + rk
            a = tl.load(A + rm[:, None] * sa_m + kk[None, :], mask=(rm[:, None] < M) & (kk[None, :] < K), other=0)
            w = tl.load(W + rn[:, None] * sw_n + kk[None, :], mask=(rn[:, None] < N) & (kk[None, :] < K), other=0)
            aj = tl.dot(a, tl.trans(w), out_dtype=tl.int32)
            e = tl.load(DE + rm * NB + j, mask=rm < M, other=0).to(tl.int64)
            acc += aj.to(tl.int64) << e[:, None]
    mq = tl.load(MQ + rn, mask=rn < N, other=0).to(tl.int64)
    sh = tl.load(SH + rn, mask=rn < N, other=0).to(tl.int64)
    p = acc * mq[None, :]
    s = sh[None, :] + tl.zeros([BM, BN], tl.int64)
    r = tl.maximum(s, 0)
    lft = tl.maximum(-s, 0)
    half = tl.where(r > 0, tl.full(r.shape, 1, tl.int64) << tl.maximum(r - 1, 0), 0)
    y = ((p + half) >> r) << lft
    tl.store(Y + rm[:, None] * N + rn[None, :], y.to(Y.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _rq_cols(acc, rs, rs0, MQ, SH, rn, N):
    """_igemm_rq's epilogue on one int32 tile, then its int32 store cast, back to int64."""
    mq = tl.load(MQ + rn, mask=rn < N, other=0).to(tl.int64)
    sh = tl.load(SH + rn, mask=rn < N, other=0).to(tl.int64)
    p = acc.to(tl.int64) * rs[:, None] * mq[None, :]
    s = sh[None, :] - rs0[:, None]
    r = tl.maximum(s, 0)
    lft = tl.maximum(-s, 0)
    half = tl.where(r > 0, tl.full(r.shape, 1, tl.int64) << tl.maximum(r - 1, 0), 0)
    return (((p + half) >> r) << lft).to(tl.int32).to(tl.int64)


@triton.jit
def _ihead8(X, W, MC, HR, HS, OUT, TMAX, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, WMAX: tl.constexpr,
            VM=0, HASM: tl.constexpr = 0, COLS=0, NC=0, GATHER: tl.constexpr = 0, U16: tl.constexpr = 0, CAP=0,
            FOLD: tl.constexpr = 0, TAB=0, NT=0, TGT=0, TS=0, BEL=0, ATT=0):
    """logits[M, N] int32 = clamp(requant((X8 . W[t]) * m[t] * hr[row], hs[row]), +-2^30); N = V real tokens.
    HASM (v15 GB archive): ids with VM[t] == 0 (absent from the archive's coded tokens) get -2^30, before the row max, so their
    CDF weight is exp_cdf[17407] = 0 and only the 2-unit floor is left: the same integers on every device."""
    pm, pn = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    if GATHER:  # v15.4 compact head: this program's columns are present ids COLS[pn*BN ...] (absent ids: _hfill)
        rc = pn * BN + tl.arange(0, BN)
        cv = rc < NC
        rn = tl.load(COLS + rc, mask=cv, other=0).to(tl.int64)
    else:
        rn = pn * BN + tl.arange(0, BN)
        cv = rn < N
    rk = tl.arange(0, BK)
    acc = tl.zeros([BM, BN], tl.int32)
    for k in range(0, K, BK):
        kk = k + rk
        x = tl.load(X + rm[:, None] * K + kk[None, :], mask=(rm[:, None] < M) & (kk[None, :] < K), other=0)
        w = tl.load(W + rn[:, None] * K + kk[None, :], mask=cv[:, None] & (kk[None, :] < K), other=0)
        acc = tl.dot(x, tl.trans(w), acc, out_dtype=tl.int32)
    mc = tl.load(MC + rn, mask=cv, other=0)
    t = acc * mc[None, :]  # |t| < 2^30
    hr = tl.load(HR + rm, mask=rm < M, other=0).to(tl.int64)
    hs = tl.load(HS + rm, mask=rm < M, other=0).to(tl.int64)
    p = t.to(tl.int64) * hr[:, None]
    r = tl.maximum(hs, 0)[:, None]
    lf = tl.maximum(-hs, 0)[:, None]
    half = tl.where(r > 0, tl.full([BM, 1], 1, tl.int64) << tl.maximum(r - 1, 0), 0)
    y = tl.minimum(tl.maximum(((p + half) >> r) << lf, -(1 << 30)), 1 << 30)
    if HASM:
        vm = tl.load(VM + rn, mask=rn < N, other=0)
        y = tl.where(vm[None, :] != 0, y, -(1 << 30))
    ok = (rm[:, None] < M) & cv[None, :]
    if FOLD:  # tile-octave CDF (cdf_tile; BN = 128, not GATHER): no logits store; per (row, tile) the reference r_t / 710 (TMAX) and
        # the tile's count sum against it (TS), and for the row whose target column TGT lies in this tile the counts below
        # it and at it (BEL, ATT); _tbnd turns these into (lo, hi)
        y32 = tl.where(cv[None, :], y, -(1 << 30)).to(tl.int32)  # int32 from here (|y| <= 2^30); counts <= 2^24, sums split
        q = (((tl.max(y32, 1)).to(tl.uint32) + 1073780569) // 710).to(tl.int32) - 1512366  # ceil(tile max / 710), 32-bit unsigned division
        rt32 = (q * 710)[:, None]
        c = tl.load(TAB + (rt32 - tl.maximum(y32, rt32 - (NT - 1))), mask=ok, other=0)
        tj = (tl.load(TGT + rm, mask=rm < M, other=-1).to(tl.int64) - pn * BN).to(tl.int32)
        jj = tl.arange(0, BN)[None, :]
        hit = (rm < M) & (tj >= 0) & (tj < BN)
        nt_ = tl.num_programs(1)
        cb = tl.where(jj < tj[:, None], c, 0)
        tl.store(TMAX + rm * nt_ + pn, q, mask=rm < M)
        tl.store(TS + rm * nt_ + pn, (tl.sum(c >> 8, 1).to(tl.int64) << 8) + tl.sum(c & 255, 1).to(tl.int64), mask=rm < M)
        tl.store(BEL + rm, (tl.sum(cb >> 8, 1).to(tl.int64) << 8) + tl.sum(cb & 255, 1).to(tl.int64), mask=hit)
        tl.store(ATT + rm, tl.sum(tl.where(jj == tj[:, None], c, 0), 1).to(tl.int64), mask=hit)
        return
    if U16:  # ILOGS_LG16 (gate_fused): OUT uint16 = min(tile max - logit, CAP) in int64, CAP = NT - 1 <= 65535; with TMAX the CDF
        # index min(row max - logit, CAP) = min((row max - tile max) + OUT, CAP) exactly (both terms >= 0)
        ym = tl.max(tl.where(cv[None, :], y, -(1 << 31)), 1)
        tl.store(OUT + rm[:, None].to(tl.int64) * N + rn[None, :], tl.minimum(ym[:, None] - y, CAP).to(tl.uint16), mask=ok)
        tl.store(TMAX + rm * tl.num_programs(1) + pn, ym.to(tl.int32), mask=rm < M)
        return
    tl.store(OUT + rm[:, None].to(tl.int64) * N + rn[None, :], y.to(tl.int32), mask=ok)  # rows x V passes 2^31 at 16K rows
    if WMAX:
        ym = tl.max(tl.where(cv[None, :], y, -(1 << 31)), 1)
        tl.store(TMAX + rm * tl.num_programs(1) + pn, ym.to(tl.int32), mask=rm < M)


@triton.jit
def _tbnd(TR, TS, BEL, ATT, TGT, LO, HI, NTL, Bq, BN: tl.constexpr, BLOCK: tl.constexpr):
    """(lo, hi) of row r's target under the tile-octave CDF from _ihead8 FOLD's per-tile references and sums: g_t =
    min((R - r_t) / 710, 32), tile totals TS >> g_t, the target tile's prefix (BEL >> g, (BEL + ATT) >> g), then
    engine_intv2_coder._quant / _q (as gate_fused._bnd). The same integers as bounds_fused on cdf_tile.weights."""
    r = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, BLOCK)
    m = i < NTL
    q = tl.load(TR + r * NTL + i, mask=m, other=-(1 << 30))  # the tiles' references in units of 710 steps
    g = tl.minimum(tl.max(q, 0) - q, 32).to(tl.int64)
    s = tl.where(m, tl.load(TS + r * NTL + i, mask=m, other=0) >> g, 0)
    C = tl.sum(s, 0)
    t = tl.load(TGT + r).to(tl.int64)
    tt = t // BN
    gt = tl.sum(tl.where(i == tt, g, 0), 0)
    base = tl.sum(tl.where(i < tt, s, 0), 0)
    bel = tl.load(BEL + r)
    pm1 = base + (bel >> gt)
    p1 = base + ((bel + tl.load(ATT + r)) >> gt)
    k = tl.maximum(_bitlen(C) - 32, 0)
    Cs = C >> k
    tl.store(LO + r, tl.where(t <= 0, 0, ((pm1 >> k) * Bq) // Cs + 2 * t))
    tl.store(HI + r, ((p1 >> k) * Bq) // Cs + 2 * (t + 1))


@triton.jit
def _hfill(OUT, ABS, M, NA, N, BM: tl.constexpr, BN: tl.constexpr):
    """Compact head: absent ids ABS[...] get -2^30 (what HASM writes), the same integers as the full head under the mask."""
    rm = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)  # rows x V passes 2^31 at zip's 16K rows
    ra = tl.program_id(1) * BN + tl.arange(0, BN)
    col = tl.load(ABS + ra, mask=ra < NA, other=0).to(tl.int64)
    tl.store(OUT + rm[:, None] * N + col[None, :], tl.full([BM, BN], -(1 << 30), tl.int32), mask=(rm[:, None] < M) & (ra[None, :] < NA))


HGATHER = _os.environ.get("ILOGS_HGATHER", "0") == "1"  # compact head under the vocabulary mask (same integers; test, then default)
HEAD8_CFG = (64, 128, 128, 4, 3)


class IntV3Fast(IntV3):
    """Slot KV cache (int8, ring caches for windowed layers) and forward over (token, slot, position) rows, as IntV2Fast."""

    def __init__(self, path, slots, max_len, ring=None, k4=False):
        # k4 (intv3_ref.k4_layer_list): a list of stored layers with K4 keys, True (meta "k4_layers", else the unwindowed layers:
        # the v15 draft), False / None (meta "k4_layers", else none). v17.5: K4 also on windowed layers (ring caches; v24w 3, 10)
        super().__init__(path, "cuda", k4=k4)
        assert not self.k4_layers or self.q8, "K4 keys need int8 q"
        self.k4 = bool(self.k4_layers)  # research/compress/ilogs_research/finetune/intv4_k4_draft.py: K4 layers keep K4 + m (4 per key head) + E
        from safetensors import safe_open
        with safe_open(path, "pt", device="cuda") as f:
            for i, p in enumerate(self.layers):
                for k in ("qkv", "o", "gu", "down"):
                    n = f"l{i}.{k}"
                    p[k + "8"] = (f.get_tensor(n + ".w").contiguous(), f.get_tensor(n + ".m").to(torch.int32).contiguous(),
                                  f.get_tensor(n + ".sh").to(torch.int32).contiguous())
                for k in ("G1", "G2", "Gq", "Gk", "ev"):
                    p[k + "32"] = p[k].to(torch.int32).contiguous()
        self.ring = list(ring) if ring else [0] * len(self.layers)
        hk = getattr(self, "hk", None)  # per-layer key/value heads (v15g4: the 4 global layers at 4, int file metadata list)
        self.hk = [int(v) for v in hk] if isinstance(hk, (list, tuple)) else [HK] * len(self.layers)
        lens = [64 + r if r else max_len for r in self.ring]
        g4 = [i in self.k4_layers for i in range(len(self.layers))]
        assert all(k == 8 for g, k in zip(g4, self.hk) if g), "K4 kernels index m / E with 8 key heads"
        # K4 layers (v17 packed; a windowed one at its ring position, as K8): byte j of a key head holds channel j (low nibble) and channel 64 + j (high nibble), the
        # four group multipliers (each <= 255) one int32 word per key head, E one int8: 69 bytes per key head against int8's 128
        self.kc = [torch.zeros(slots, n, k, HD // 2 if g else HD, dtype=torch.uint8 if g else torch.int8, device="cuda")
                   for n, g, k in zip(lens, g4, self.hk)]
        self.vc = [torch.zeros(slots, n, k, HD, dtype=torch.int8, device="cuda") for n, k in zip(lens, self.hk)]
        if KV_HMAJ:
            hm = [n >= KV_HMAJ and not g for n, g in zip(lens, g4)]
            self.kc = [torch.zeros(slots, k, n, HD, dtype=torch.int8, device="cuda").permute(0, 2, 1, 3) if h else c
                       for c, h, n, k in zip(self.kc, hm, lens, self.hk)]
            self.vc = [torch.zeros(slots, k, n, HD, dtype=torch.int8, device="cuda").permute(0, 2, 1, 3) if h else c
                       for c, h, n, k in zip(self.vc, hm, lens, self.hk)]
        self.km = [torch.zeros(slots, n, k, dtype=torch.int32, device="cuda") if g else None for n, g, k in zip(lens, g4, self.hk)]
        self.ke = [torch.zeros(slots, n, k, dtype=torch.int8, device="cuda") if g else None for n, g, k in zip(lens, g4, self.hk)]
        self._scratch(0)  # the shared attention scratch, allocated before any graph capture
        self._ones01(1)
        self.dblock = int((getattr(self, "meta", None) or {}).get("d_block") or 0)
        self.decap = int((getattr(self, "meta", None) or {}).get("d_ecap") or 20)
        if PROBE_SD and self.dblock:  # fake static d shifts (timing probe)
            sl = ((getattr(self, "meta", None) or {}).get("static_log2") or {}).get("d") or [0] * len(self.layers)
            for p_, e_ in zip(self.layers, sl):
                p_["sd_probe"] = torch.tensor([int(e_) + 12], dtype=torch.int64, device="cuda")
        if self.dblock and DOWN_I32:  # _igemm_down_b I32 bounds per (64-column tile, block)
            for p_ in self.layers:
                wd_ = p_["down8"][0]
                nI_, N_ = wd_.shape[1], wd_.shape[0]
                l1 = wd_.to(torch.int64).abs().view(N_, nI_ // 128, 128).sum(-1)  # [N, NB]
                p_["bj"] = (127 * l1.view(N_ // 64, 64, -1).amax(1)).contiguous()  # [N / 64, NB] int64
        if self.dblock:
            assert self.dblock == 128 and all(int(q["gu8"][0].shape[0]) // 2 % 128 == 0 for q in self.layers), "d_block 128 needs MLP widths in 128s"
            self._dexp(1)
        self.cos32, self.sin32 = self.cos.to(torch.int32).contiguous(), self.sin.to(torch.int32).contiguous()
        self.sig32 = self.sig.to(torch.int32).contiguous()
        # _gu_epi32's int32 bounds: SIG in [0, 2^16], 127 << d_ecap < 2^30
        self.epi32 = bool(int(self.sig32.min()) >= 0 and int(self.sig32.max()) <= 65536 and self.decap <= 23)
        # _gu_epi2: packed (s0, s1 - s0) for idx 0 .. 1024 and its conditions
        sg = self.sig.to(I64)
        dl = sg[1:1026] - sg[:1025]
        self.epi2 = bool(self.epi32 and sg.numel() >= 1026 and int(sg[1024]) == 65536 and int(dl.min()) >= 0 and int(dl.max()) < 512)
        self.sigp = (sg[:1025] | (dl.clamp(0, 511) << 17)).to(torch.int32).contiguous()
        cmax = max(int(self.cos.abs().max()), int(self.sin.abs().max()))
        for i, p in enumerate(self.layers):  # _qkrope3n's int32 bounds (see its docstring)
            gmax = max(int(p["Gq"].abs().max()), int(p["Gk"].abs().max()))
            A = (TQ * gmax + (1 << 13)) >> 14
            ok = TQ * gmax + (1 << 13) < (1 << 31) and 2 * A * cmax + (1 << 13) < (1 << 31)
            for m_, sh_ in ((int(p["mq"]), int(p["shq"])), (int(p["mk"]), int(p["shk"]))):
                ok = ok and 1 <= sh_ <= 30 and 0 <= m_ and (2 * A + 1) * m_ + (1 << (sh_ - 1)) < (1 << 31)
            p["qkr32"] = bool(ok and self.q8 and i not in self.k4_layers and QMAX < (1 << 24))
            n32 = []  # _norm8s N32 bounds (see its docstring), per site
            for nk, gk in (("n1", "G1"), ("n2", "G2")):
                if nk not in p:
                    n32.append(False); continue
                mn_, shn_, gm_ = int(p[nk][0]), int(p[nk][1]), int(p[gk].abs().max())
                n32.append(bool(0 < mn_ < (1 << 17) and 16 <= shn_ <= 45 and gm_ < (1 << 16)
                                and ((((mn_ << 14) + 1) >> 15) + 1) * gm_ + gm_ + (1 << (shn_ - 16)) < (1 << 31)))
            p["n32"] = tuple(n32)
            p["epi3"] = False  # _rq32's bounds for the gu GEMM: K = 1024 int8 inputs, per-column m and sh
            if "gu8" in p and self.epi2:
                w_, m_, sh_ = p["gu8"]
                mmax = int(m_.max())
                p["epi3"] = bool(w_.shape[1] * 128 * 128 <= (1 << 24) and int(m_.min()) >= 0 and int(sh_.min()) >= 8 and int(sh_.max()) <= 30
                                 and (1 << 16) * mmax + mmax + (1 << 22) < (1 << 31))
        self.tab = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.gcfg, self.gcfg_big = (32, 64, 128), (128, 64, 128)
        self.hw8 = self.head_w.contiguous()
        self.hm32 = self.head_m.to(torch.int32).contiguous()
        self.Gf32 = self.Gf.to(torch.int32).contiguous()
        sh = torch.tensor(-(FRES + self.E), device="cuda")
        self.emb32 = rq_ref(self.head_w.to(I64) * self.head_m[:, None], sh).clamp(-SATV, SATV).to(torch.int32).contiguous()

    def _gemm(self, p, k, X8, rs, rs0, out=None, static=False):
        """igemm_rq of site k; o and down (the residual adds) in int64, as intv3_ref: an int32 store wrapped |y| >= 2^31 before
        the saturating add (Mac / CPU mismatch on v18wd8k seg 837, 2026-12-10). Other sites stay int32. static: the input site
        wrote rowscale 1 / 0 for every row (_ones_rs), so GEMM_EPI may drop the row scales (_igemm_rq RS1)."""
        w, m, sh = p[k + "8"]
        M = X8.shape[0]
        rs1 = GEMM_EPI and bool(static)
        cfg = self.gcfg if M < 512 else self.gcfg_big
        if rs1 and M >= (2048 if k == "qkv" else 8192):  # tiles from data/benchmarks/gemm_epi_check.py (job 2674922)
            cfg = (128, 128, 128, 8, 3)
        return igemm_rq(X8, w, rs, rs0, m, sh, cfg=cfg, out=out, dtype=torch.int64 if k in ("o", "down") and RES64 else torch.int32, rs1=rs1)

    def _qkfuse(self, p, x8, pos32, slot32, q8, qe, kc, vc, hk, ring, cfg=None):
        """ILOGS_QKFUSE: _igemm_qkr in place of the qkv GEMM + _qkrope3n (static norm1 site, p["qkr32"])."""
        w, m, sh = p["qkv8"]
        M = x8.shape[0]
        BM, nw, ns = cfg or QKFUSE_CFG
        _igemm_qkr[(triton.cdiv(M, BM), H + 2 * hk)](x8, w, m, sh, pos32, slot32, self.cos32, self.sin32, p["Gq32"], p["Gk32"], q8, qe, kc, vc,
                                                     M, w.shape[1], x8.stride(0), w.stride(0), kc.stride(0), kc.stride(1), kc.stride(2),
                                                     vc.stride(0), vc.stride(1), vc.stride(2), p["mq"], p["shq"], p["mk"], p["shk"],
                                                     NH=H, NKV=hk, D=HD, TQ_=TQ, QMX=QMAX, BM=BM, BK=128, RING=ring, num_warps=nw, num_stages=ns)

    @torch.no_grad()
    def forward_rows(self, tokens, slots, pos, tiles, qt):
        M = tokens.shape[0]
        dev = tokens.device
        x = self.emb32[tokens]
        x8 = torch.empty(M, 1024, dtype=torch.int8, device=dev)
        a8 = torch.empty(M, 2048, dtype=torch.int8, device=dev)
        im = getattr(self, "_im", None) or max(int(q["gu8"][0].shape[0]) // 2 for q in self.layers)  # MLP width (pruned: < 3072)
        self._im = im
        dbuf = torch.empty(M * im, dtype=torch.int8, device=dev)
        rs = torch.empty(M, dtype=torch.int32, device=dev)
        rs0 = torch.empty_like(rs)
        q8 = torch.empty(M, H, HD, dtype=torch.int8, device=dev)
        qe = torch.empty(M, H, dtype=torch.int32, device=dev) if self.q8 else None
        ql = torch.empty_like(q8) if not self.q8 else q8
        y = None
        if IATT_OREQ and not torch.cuda.is_current_stream_capturing():  # the fused o requant writes a8 only for rows in tiles
            assert int(tiles[2].sum()) == M, "attention tiles must cover every row (ILOGS_IATT_OREQ)"
        pos32, slot32 = pos.to(torch.int32).contiguous(), slots.to(torch.int32).contiguous()
        for i, (p, win) in enumerate(zip(self.layers, self.win)):
            hk = self.hk[i]
            s1, s2, sa, sd = p["static"]
            yy = y if y is not None else x
            if s1:
                _norm8s[(M,)](x, yy, p["G132"], x8, rs, rs0, 1024, p["n1"][0], p["n1"][1], HAS_Y=y is not None, BLOCK=1024,
                              N32=int(NORM32 and p["n32"][0]))
            else:
                _norm8[(M,)](x, yy, p["G132"], x8, rs, rs0, 1024, HAS_Y=y is not None, BLOCK=1024, **NORM_W)
            kc, vc, km, ke = self.kc[i], self.vc[i], self.km[i], self.ke[i]
            fuse = QKFUSE and M >= QKFUSE and self.q8 and QKR32 and p["qkr32"] and GEMM_EPI and s1
            if fuse:
                self._qkfuse(p, x8, pos32, slot32, q8, qe, kc, vc, hk, self.ring[i])
            else:
                qkv = self._gemm(p, "qkv", x8, rs, rs0, static=s1)
            if fuse:
                pass
            elif self.q8 and QKR32 and p["qkr32"]:
                _qkrope3n[(M, H + 2 * hk)](qkv, pos32, slot32, self.cos32, self.sin32, p["Gq32"], p["Gk32"], q8, qe, kc, vc,
                                           qkv.stride(0), kc.stride(0), kc.stride(1), kc.stride(2), p["mq"], p["shq"], p["mk"], p["shk"],
                                           NH=H, NKV=hk, D=HD, TQ_=TQ, QMX=QMAX, RING=self.ring[i], num_warps=QKR_WARPS,
                                           sv_s=vc.stride(0), sv_p=vc.stride(1), sv_h=vc.stride(2))
            elif self.q8:
                _qkrope3[(M, H + 2 * hk)](qkv, pos32, slot32, self.cos32, self.sin32, p["Gq32"], p["Gk32"], q8, qe, kc, vc,
                                          qkv.stride(0), kc.stride(0), kc.stride(1), kc.stride(2), p["mq"], p["shq"], p["mk"], p["shk"],
                                          NH=H, NKV=hk, D=HD, TQ_=TQ, QMX=QMAX, RING=self.ring[i], num_warps=QKR_WARPS,
                                          K4=int(km is not None), KM=km if km is not None else kc, KE=ke if ke is not None else kc,
                                          km_s=km.stride(0) if km is not None else 0, ke_s=ke.stride(0) if ke is not None else 0,
                                          sv_s=vc.stride(0), sv_p=vc.stride(1), sv_h=vc.stride(2))
                if ESH_HIST is not None:  # v17 probe (data/benchmarks/zip_kernels.py): histogram of each row's score shift SH - qe per layer
                    e = (p["SH"] + 8 * int(km is not None) - qe[:M]).flatten().clamp(-64, 63) + 64
                    ESH_HIST[i] = ESH_HIST.get(i, 0) + torch.bincount(e.long(), minlength=128).cpu()
            else:
                from ilogs.engine.intv2_fused import _qkrope
                _qkrope[(M, H + 2 * hk)](qkv, pos32, slot32, self.cos32, self.sin32, p["Gq32"], p["Gk32"], q8, ql, kc, vc,
                                         qkv.stride(0), kc.stride(0), kc.stride(1), kc.stride(2), p["mq"], p["shq"], p["mk"], p["shk"],
                                         NH=H, NKV=hk, D=HD, TQ_=TQ, RING=self.ring[i], num_warps=QKR_WARPS)
            W, ns = (win if win is not None else (0, 4))
            hg = self.hgroups[i] if getattr(self, "hgroups", None) else None
            if hg is not None and len(hg) == 1:  # every KV head on one (narrower) window: the plain path at that window
                W, hg = hg[0][0], None
            rec = RECOMP and qt >= 16
            scr = None if rec else self._scratch(tiles.shape[1] * hk * qt * (H // hk) * (triton.cdiv(kc.shape[1], 64) * 64))
            # fused o requant: static a site and an o GEMM that ignores the row scales (GEMM_EPI); the tiles cover every row
            orq = (a8, p["ev32"], int(p["sa"])) if IATT_OREQ and sa and GEMM_EPI and self.q8 else None
            if hg is not None:  # head_windows, mixed: zip one launch (window per head), unzip one launch per window
                assert km is None and self.q8
                kw = dict(nsink=ns, ring=self.ring[i], poly=POLY, recomp=rec, qe=qe, scratch=scr, bskip=rec and BSKIP, oreq=orq)
                if rec and not ZIP_HSPLIT:
                    o = iattn(q8, ql, kc, vc, tiles, self.tab, p["SH"], OSH, H // hk, qt, W=W, hw=self.hwt[i], **kw,
                              **(dict(warps=ZWARPS, stages=2) if ZWARPS else {}))
                else:  # ILOGS_IATT_ZIP_HSPLIT (zip): one launch per window too, so short heads can take the one-pass kernel (LOC_ZIP_QS)
                    o = orq[0] if orq is not None else torch.zeros(M, H * HD, dtype=torch.int32, device=dev)
                    for w_, heads in hg:
                        iattn(q8, ql, kc, vc, tiles, self.tab, p["SH"], OSH, H // hk, qt, W=w_, heads=heads, out=o, **kw,
                              **(dict(warps=ZWARPS, stages=ZHW_STAGES) if rec and ZWARPS else {}))
            elif SPLIT and (W == 0 or (SPLITW and W >= SPLITW)) and qt < 16 and tiles.shape[1] <= SPLIT_T and kc.shape[1] >= 8192:
                orq = None
                o = iattn_split(q8, ql, kc, vc, tiles, p["SH"], OSH, H // hk, qt, POLY, W=W, nsink=ns, ring=self.ring[i], CH=32, qe=qe, km=km, ke=ke,
                                scratch=scr)
            else:
                o = iattn(q8, ql, kc, vc, tiles, self.tab, p["SH"], OSH, H // hk, qt, W=W, nsink=ns, ring=self.ring[i], poly=POLY,
                          recomp=rec, qe=qe, km=km, ke=ke, scratch=scr, bskip=rec and BSKIP, oreq=orq,
                          **(dict(warps=ZWARPS, stages=ZSTAGES if W == 0 else 2) if rec and ZWARPS else {}))
            if orq is None:
                _oreq3[(M,)](o, p["ev32"], a8, rs, rs0, p["sa"], N=2048, STATIC=bool(sa), **OREQ_W)
            y = self._gemm(p, "o", a8, rs, rs0, static=sa)
            if s2:
                _norm8s[(M,)](x, y, p["G232"], x8, rs, rs0, 1024, p["n2"][0], p["n2"][1], HAS_Y=True, BLOCK=1024,
                              N32=int(NORM32 and p["n32"][1]))
            else:
                _norm8[(M,)](x, y, p["G232"], x8, rs, rs0, 1024, HAS_Y=True, BLOCK=1024, **NORM_W)
            if getattr(self, "dblock", 0) and PROBE_SD != 1:  # block-scaled d (meta d_block): gu + silu + D8 / exponents, then the block-shift down GEMM
                w, mq, sh = p["gu8"]
                nI = w.shape[0] // 2
                DB = self.dblock
                NB = nI // DB
                d8 = dbuf[:M * nI].view(M, nI)
                de = self._dexp(M * NB).view(M, NB)
                # tiles from data/benchmarks/dblk_kernel_bench.py (job 2669800): gu 64 x 128 x 8 warps x 3 stages at 3,104 and 16,384 rows;
                # down 64 x 64 x 4 x 3 (unzip) / 128 x 64 x 4 x 4 (zip): MLP -14.5% / -12.5% vs gu GEMM + _silureq3 + down GEMM
                BM = 32 if M < 512 else 64
                epi = int(GEMM_EPI and bool(s2) and self.epi32)
                if epi and GU_EPI2 and self.epi2:
                    epi = 2
                if epi and GU_EPI3 and p["epi3"]:
                    epi = 3 if GU_EPI3 == 1 else 4
                _igemm_gu_silu_b[(triton.cdiv(M, BM), NB)](x8, w, rs, rs0, mq, sh, self.sigp if epi >= 2 else self.sig32, d8, de, M, nI, 1024,
                                                           self.decap, x8.stride(0), w.stride(0), NB, BM=BM, BK=128, DB=DB, num_warps=8,
                                                           num_stages=3, EPI=epi, SDP=int(PROBE_SD == 2))
                wd, md, shd = p["down8"]
                if PROBE_SD == 2:
                    assert epi == 3, epi
                    o1, o0 = self._ones01(M)
                    y = self._gemm(p, "down", d8, o1, o0, static=True)
                    continue
                N = wd.shape[0]
                y = self._dbuf(M, N)
                BMd, BNd, nsd = (32, 64, 3) if M < 512 else (64, 64, 3) if M < 8192 else (128, 64, 4)
                _igemm_down_b[(triton.cdiv(M, BMd), triton.cdiv(N, BNd))](d8, de, wd, md, shd, y, M, N, nI, NB, d8.stride(0), wd.stride(0),
                                                                           BM=BMd, BN=BNd, DB=DB, num_warps=4, num_stages=nsd,
                                                                           F64=int(DOWN_F64 and M < 8192 and self.decap <= 23 and NB <= 32),
                                                                           **(dict(I32=1, BJ=p["bj"], NBP=triton.next_power_of_2(NB)) if DOWN_I32 and BNd == 64 and NB <= 32 else {}))
                continue
            if (GUFUSE and sd) or (PROBE_SD == 1 and getattr(self, "dblock", 0)):
                w, mq, sh = p["gu8"]
                nI = w.shape[0] // 2
                d8 = dbuf[:M * nI].view(M, nI)
                BM, BN, BK = self.gcfg if M < 512 else self.gcfg_big
                _igemm_gu_silu[(triton.cdiv(M, BM), triton.cdiv(nI, BN))](x8, w, rs, rs0, mq, sh, self.sig32, d8, p["sd"] if sd else p["sd_probe"], M, nI, 1024,
                                                                          x8.stride(0), w.stride(0), BM=BM, BN=BN, BK=BK,
                                                                          num_warps=4 if BM * BN <= 64 * 128 else 8, num_stages=3)
                o1, o0 = self._ones01(M)
                y = self._gemm(p, "down", d8, o1, o0, static=PROBE_SD and not sd)
                continue
            gu = self._gemm(p, "gu", x8, rs, rs0)
            nI = gu.shape[1] // 2  # this layer's MLP width
            d8 = dbuf[:M * nI].view(M, nI)
            _silureq3[(M,)](gu, self.sig32, d8, rs, rs0, p["sd"], N=nI, BLOCK=triton.next_power_of_2(nI), STATIC=bool(sd), **SILU_W)
            y = self._gemm(p, "down", d8, rs, rs0)
        return (x.to(I64) + y.to(I64)).clamp(-SATV, SATV)

    def set_head_windows(self, table):
        """head_windows: [[layer, kv_head, window, sinks], ...] (meta "head_windows" of the int file, or the coder option): KV
        head kv_head of a windowed layer sees window keys incl. the query + the layer's sinks; the other heads keep the layer's
        window. A head window is at most the layer's (same ring cache, K and V written as before). Per layer: self.hgroups[i] =
        None, or [(window, int32 KV heads tensor), ...] by window, and self.hwt[i] the int32 window per KV head.
        Exact semantics = iattn with that W for that head's two q heads; unzip launches one kernel per window (the short
        windows through the one-pass local kernel), zip one launch with the window per head."""
        L = len(self.layers)
        self.head_windows = sorted([int(v) for v in e] for e in (table or []))
        self.hgroups, self.hwt = [None] * L, [None] * L
        per = {}
        for li, kh, w, ns in self.head_windows:
            assert 0 <= li < L and self.win[li] is not None and 0 <= kh < self.hk[li], ("head_windows entry", li, kh)
            W, NS = self.win[li]
            assert 0 < w <= W and ns == NS, ("head window must be in 1 .. the layer window, with the layer's sinks", li, kh, w, ns, W, NS)
            assert li not in self.k4_layers, "head_windows on a K4 layer"
            per.setdefault(li, {})[kh] = w
        for li, d in per.items():
            ws = [d.get(kh, self.win[li][0]) for kh in range(self.hk[li])]
            if all(w == self.win[li][0] for w in ws):
                continue
            self.hwt[li] = torch.tensor(ws, dtype=torch.int32, device="cuda")
            self.hgroups[li] = [(w, torch.tensor([kh for kh, x in enumerate(ws) if x == w], dtype=torch.int32, device="cuda"))
                                for w in sorted(set(ws))]

    def _dexp(self, n):
        """d_block: the per-(row, block) D8 exponents, int8, one persistent buffer (graph capture)."""
        b = getattr(self, "_de", None)
        if b is None or b.numel() < n:
            self._de = b = torch.empty(max(n, int(self.kc[0].shape[0]) * 32 * 24), dtype=torch.int8, device="cuda")
        return b[:n]

    def _dbuf(self, M, N):
        return torch.empty(M, N, dtype=torch.int64 if RES64 else torch.int32, device="cuda")  # the down output (residual site)

    def _ones01(self, M):
        """Persistent rowscale 1 / 0 for a static site read by the next GEMM (the fused gu kernel can't write rs in place:
        its other column tiles still read the norm's rs). Allocated before graph capture at the largest M seen."""
        b = getattr(self, "_o01", None)
        if b is None or b[0].numel() < M:
            n = max(M, int(self.kc[0].shape[0]) * 32)
            self._o01 = b = (torch.ones(n, dtype=torch.int32, device="cuda"), torch.zeros(n, dtype=torch.int32, device="cuda"))
        return b[0][:M], b[1][:M]

    def _scratch(self, n):
        """v17: one persistent int32 score scratch shared by every attention call and every captured step graph (a
        scratch allocated inside each graph stayed reserved per graph: tens of GB at full slots). Allocated once at its
        largest unzip size (all slots x KV heads x 32 rows x the cache length) and never reallocated, so captured graphs
        keep valid pointers; a bigger call allocates its own, as before. ILOGS_SCRATCH=0: always allocate."""
        b = getattr(self, "_scr", None)
        if b is None:
            if _os.environ.get("ILOGS_SCRATCH", "1") != "1":
                self._scr = b = torch.empty(0, dtype=torch.int32, device="cuda")
            else:
                L = max(c.shape[1] for c in self.kc)
                self._scr = b = torch.empty(self.kc[0].shape[0] * HK * 32 * (triton.cdiv(L, 64) * 64), dtype=torch.int32, device="cuda")
        return b[:n] if n <= b.numel() else None

    @property
    def VL(self):
        """logits row width: the archive's present ids under a packed vocabulary (v17.5), else the full vocabulary"""
        pk = getattr(self, "pk", None)
        return pk["P"] if pk is not None else self.V

    def set_pack(self, present):
        """v17.5 packed vocabulary: present = bool [V] (ids the archive codes) or None. Logits, CDF and decode then run over
        the P present ids in id order (packed index i = id cols[i]); absent ids cannot be coded. Same logits for present ids as the
        masked full head; the CDF differs only in the 2-unit floor (2 P instead of 2 V), so a packed archive is its own format."""
        if present is None:
            self.pk = None
            return
        cols = torch.nonzero(torch.as_tensor(present[:self.V], device="cuda"))[:, 0].contiguous()
        inv = torch.zeros(self.V + 1, dtype=torch.int64, device="cuda")
        inv[cols] = torch.arange(cols.numel(), device="cuda")
        ok = torch.zeros(self.V + 1, dtype=torch.bool, device="cuda"); ok[cols] = True  # absent ids (drafts) get an empty interval
        self.pk = dict(P=int(cols.numel()), cols=cols, inv=inv, ok=ok, hw8=self.hw8.index_select(0, cols).contiguous(),
                       hm32=self.hm32.index_select(0, cols).contiguous())

    def head_u16_ok(self):
        """Whether head_logits(u16=...) can run now (the dense head: packed vocabulary, or no compact gather)."""
        return getattr(self, "pk", None) is not None or getattr(self, "vmask", None) is None or not HGATHER

    def head_bounds(self, x, tokens, cfg=HEAD8_CFG):
        """Zip under the tile-octave CDF (C2.CDF_FMT 1): (lo, hi) of tokens for hidden rows x without storing the logits
        (_ihead8 FOLD + _tbnd): the same integers as C2.bounds_fused(head_logits(x), tokens)."""
        R = x.shape[0]
        pk = getattr(self, "pk", None)
        hw8, hm32 = (pk["hw8"], pk["hm32"]) if pk is not None else (self.hw8, self.hm32)
        V = pk["P"] if pk is not None else self.V
        dev = x.device
        xi = x.clamp(-SATV, SATV).to(torch.int32).contiguous()
        x8 = torch.empty(R, 1024, dtype=torch.int8, device=dev)
        rs = torch.empty(R, dtype=torch.int32, device=dev); rs0 = torch.empty_like(rs)
        _norm8[(R,)](xi, xi, self.Gf32, x8, rs, rs0, 1024, HAS_Y=False, BLOCK=1024)
        hs = rs.to(I64) * self.mh
        hb = (C2.bitlen(hs) - 15).clamp(min=0)
        hr, sh = (hs >> hb).contiguous(), (self.shh - rs0.to(I64) - hb).contiguous()
        BM, BN, BK, nw, ns = cfg
        assert BN == 128
        nt = triton.cdiv(V, BN)
        t = C2._pk_in(tokens).long().contiguous()
        tr = torch.empty(R, nt, dtype=torch.int32, device=dev); ts = torch.empty(R, nt, dtype=torch.int64, device=dev)
        bel = torch.zeros(R, dtype=torch.int64, device=dev); att = torch.zeros_like(bel)
        lo = torch.empty_like(bel); hi = torch.empty_like(bel)
        vm = getattr(self, "vmask", None) if pk is None else None
        _ihead8[(triton.cdiv(R, BM), nt)](x8, hw8, hm32, hr, sh, x8, tr, R, V, 1024, BM=BM, BN=BN, BK=BK, WMAX=0, num_warps=nw, num_stages=ns,
                                          VM=vm if vm is not None else hm32, HASM=int(vm is not None), FOLD=1, TAB=self.exp_cdf32,
                                          NT=self.exp_cdf32.numel(), TGT=t, TS=ts, BEL=bel, ATT=att)
        _tbnd[(R,)](tr, ts, bel, att, t, lo, hi, nt, C2.TOTAL - 2 * getattr(self, "VL", self.V), BN=BN, BLOCK=triton.next_power_of_2(nt))
        return C2._pk_empty(tokens, lo, hi)

    def head_logits(self, x, out=None, tmax=False, cfg=HEAD8_CFG, u16=None):
        """x int64 [R, 1024] -> int32 [R, V] (Q.10), equal to IntV3.logits; tmax: also the row max per column tile."""
        R, V = x.shape[0], self.V
        pk = getattr(self, "pk", None)  # v17.5 packed vocabulary: a dense head over the archive's present ids only
        hw8, hm32 = (pk["hw8"], pk["hm32"]) if pk is not None else (self.hw8, self.hm32)
        if pk is not None:
            V = pk["P"]
        xi = x.clamp(-SATV, SATV).to(torch.int32).contiguous()
        x8 = torch.empty(R, 1024, dtype=torch.int8, device=x.device)
        rs = torch.empty(R, dtype=torch.int32, device=x.device); rs0 = torch.empty_like(rs)
        _norm8[(R,)](xi, xi, self.Gf32, x8, rs, rs0, 1024, HAS_Y=False, BLOCK=1024)
        hs = rs.to(I64) * self.mh
        hb = (C2.bitlen(hs) - 15).clamp(min=0)
        hr, sh = (hs >> hb).contiguous(), (self.shh - rs0.to(I64) - hb).contiguous()
        y = torch.empty(R, V, dtype=torch.int32, device=x.device) if out is None else out
        BM, BN, BK, nw, ns = cfg
        nt = triton.cdiv(V, BN)
        tm = torch.empty(R, nt, dtype=torch.int32, device=x.device) if tmax else y
        vm = getattr(self, "vmask", None) if pk is None else None
        if vm is not None and HGATHER:  # only the present ids' rows: GEMM over P of V columns, absent columns filled
            key = vm.data_ptr()
            if getattr(self, "_hg_key", None) != key:
                self._hg_cols = torch.nonzero(vm != 0)[:, 0].to(torch.int32).contiguous()
                self._hg_abs = torch.nonzero(vm == 0)[:, 0].to(torch.int32).contiguous()
                self._hg_key = key
                self._hg_filled = set()  # logits buffers whose absent columns already hold -2^30 for this mask
            cols, ab = self._hg_cols, self._hg_abs
            ntc = triton.cdiv(cols.numel(), BN)
            if ab.numel():  # absent columns: written once per persistent buffer (_lg_rows), not on every call
                base = next((b for b in getattr(self, "_lgbufs", []) if b.data_ptr() == y.data_ptr()), None)
                if base is None:
                    _hfill[(triton.cdiv(R, 32), triton.cdiv(ab.numel(), 256))](y, ab, R, ab.numel(), V, BM=32, BN=256, num_warps=4)
                elif base.data_ptr() not in self._hg_filled:
                    _hfill[(triton.cdiv(base.shape[0], 32), triton.cdiv(ab.numel(), 256))](base, ab, base.shape[0], ab.numel(), V, BM=32, BN=256, num_warps=4)
                    self._hg_filled.add(base.data_ptr())
            tm = torch.empty(R, ntc, dtype=torch.int32, device=x.device) if tmax else y
            _ihead8[(triton.cdiv(R, BM), ntc)](x8, self.hw8, self.hm32, hr, sh, y, tm, R, V, 1024, BM=BM, BN=BN, BK=BK,
                                               WMAX=int(tmax), num_warps=nw, num_stages=ns, VM=self.hm32, HASM=0,
                                               COLS=cols, NC=cols.numel(), GATHER=1)
            return (y, tm) if tmax else y
        self._hg_filled = set()  # the full head writes every column: buffers must be refilled under the next mask
        if u16 is not None:  # out: uint16 [R, V] tile-relative (see _ihead8 U16); u16 = the cap (NT - 1)
            assert tmax and y.dtype == torch.uint16 and y.shape[1] == V and 0 < u16 <= 65535, (y.dtype, y.shape, V, u16)
        _ihead8[(triton.cdiv(R, BM), nt)](x8, hw8, hm32, hr, sh, y, tm, R, V, 1024, BM=BM, BN=BN, BK=BK,
                                          WMAX=int(tmax), num_warps=nw, num_stages=ns,
                                          VM=vm if vm is not None else hm32, HASM=int(vm is not None),
                                          U16=int(u16 is not None), CAP=int(u16 or 0))
        return (y, tm) if tmax else y


class IntV3Engine(IntV3Fast):
    """EngineCoder model for an ilogs-int-v3 file (interface of engine_intv2_coder.IntV2Engine; same fused CDF kernels)."""

    def __init__(self, int_path, slots, max_len, cfg, windows=None, ring_rows=0, k4=False, head_windows=None):
        win, nsink = layer_windows(cfg, windows, 4)
        rings = ring_sizes(win, int(ring_rows), max_len)
        super().__init__(int_path, slots, max_len, ring=rings, k4=k4)
        assert [w[0] if w else 0 for w in self.win] == list(win), (self.win, win)
        self.windows, self.nsink = list(win), int(nsink)
        self.set_head_windows(head_windows if head_windows is not None else self.meta.get("head_windows"))  # the option wins
        self.G, self.NKV = 2, 8
        self.qdec, self.qzip = 8, int(_os.environ.get("ILOGS_IQZIP", 64))  # zip tile queries (x G rows per tl.dot)
        self.embed = None
        self.exp_cdf32 = self.exp_cdf.to(torch.int32).contiguous()
        self._lg = {}
        self.last = self.last_tmax = self.pref = None
        self.logits_dtype = torch.int32
        C2._ENG[0] = self

    def forward(self, tokens, slots, pos, tiles, qt=8):
        return self.forward_rows(tokens.long(), slots.long(), pos.long(), tiles, qt)

    def logits(self, h, out=None):
        R = h.shape[0]
        buf = out if out is not None and out.dtype == torch.int32 else _lg_rows(self, R, h.device)
        self.last, self.last_tmax = self.head_logits(h, out=buf, tmax=True)
        return self.last


def int_format(path):
    """The "format" of an integer model file (ilogs-int-v2 or ilogs-int-v3)."""
    import json
    from safetensors import safe_open
    with safe_open(path, "pt") as f:
        return json.loads(f.metadata()["ilogs"])["format"]

def _lg_rows(eng, R, dev):
    """v17: logits rows [R, V] int32 as a slice of a few large buffers (one per row count leaked GB on long inputs:
    every zip group ends with an odd row count). A buffer is never freed (step graphs may point into it); a call
    needing more rows than any buffer adds one of max(R, 2048) rows."""
    bufs = eng.__dict__.setdefault("_lgbufs", [])
    W = getattr(eng, "VL", eng.V)  # v17.5: packed archives use narrower rows
    for b in bufs:
        if b.shape[0] >= R and b.shape[1] == W:
            return b[:R]
    b = torch.empty(max(R, 2048), W, dtype=torch.int32, device=dev)
    bufs.append(b)
    return b[:R]
