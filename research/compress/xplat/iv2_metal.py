"""Metal kernels for ilogs-int-v2 decode steps on the Mac GPU (xplat/iv2.py is the torch version and the spec's port).

One decode step of B rows (all at the same position) runs, per layer: an fp32 matmul per inner-dimension chunk of 1024
(int8 values: every partial sum < 2^24, exact) and these integer kernels, each one threadgroup per row (or per row and
head), so no int64 tensor op of torch runs on the GPU:
  qkv_post    requant of the qkv GEMM, q / k l2n + gain + RoPE + requant, V8 clamp; K8 / V8 written to the int8 cache
  attn        scores q . K8 (integer dot products: QH . K * 128 + QL . K = q . K), max, the cubic P, l, P . V8, o
  req8_rows   A8 = req8(o << ev) and rowscale for the o_proj GEMM
  res_norm8   requant of a GEMM, x = sat(x + y), then norm8 of the new x (or the head's l2n after the last layer)
  gu_silu     requant of gate / up, silu_mul from the table, D8 = req8 and rowscale for the down GEMM
  gu_silub, res_norm8b   int-v3 block-scaled D8 (meta d_block): D8 and an exponent per 128 MLP channels; the down GEMM in
              inner chunks of 128 (one partial per block), summed as sum_c acc_c << e_c
The integer formulas are those of xplat/iv2.py (and ilogs/finetune/intv2_ref.py); every shift of a negative number is
floor (fshr), every division is of a non-negative by a positive number (divp: float guess, exact integer correction).
"""
import json
import os
import time
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iv2  # noqa: E402

SRC = r"""
#include <metal_stdlib>
using namespace metal;

// Key / value heads of the layers this library is compiled for (lib(hk)): NKV 8 is every uniform model (and the int-v2
// step kernels, which assume 8). A threadgroup of the rows-mode attention kernels serves query heads 2 j, 2 j + 1
// (j = 0 .. NJ - 1) and reads key / value head KVJ(j) = j / (NJ / NKV) of the cache [slots, NKV, n, 128] (query head h
// reads key head h // (NQH / NKV)). For NKV 8 the macros expand to the literal indices of the uniform kernels.
#ifndef NKV
#define NKV 8
#endif
// Model shape (lib(hk, shape), int-v3 rows mode): NQH query heads (NJ = NQH / 2 pairs: the attention threadgroups of a
// row), attention output width OW = NQH * 128, hidden HID, MLP width FFW. Defaults Qwen3-0.6B (16, 8, 2048, 1024, 3072)
// as literals: with them the preprocessed source is token for token the one before these macros.
#ifndef NQH
#define NQH 16
#define NJ 8
#define OW 2048
#endif
#ifndef HID
#define HID 1024
#endif
#ifndef FFW
#define FFW 3072
#endif
#if NKV == NJ
#define KVJ(j) (j)
#else
#define KVJ(j) ((j) / (NJ / NKV))
#endif
#define NQKV (NQH + 2 * NKV)

inline long lmax(long a, long b) { return a > b ? a : b; }
inline long lmin(long a, long b) { return a < b ? a : b; }
inline long lclamp(long v, long lo, long hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline long fshr(long x, long k) { return x >= 0 ? (x >> k) : -((-x + ((1L << k) - 1)) >> k); }
inline long bitlen(long m) {
    const uint hi = (uint)((ulong)m >> 32), lo = (uint)(ulong)m;
    return hi ? 64 - (long)clz(hi) : 32 - (long)clz(lo);
}
inline long divp(long a, long b) {
    const float fb = (float)b;
    long q = (long)((float)a / fb);
    long r = a - q * b;
    while (r < 0 || r >= b) {
        long dq = (long)floor((float)r / fb);
        if (dq == 0) dq = r < 0 ? -1 : 1;
        q += dq; r -= dq * b;
    }
    return q;
}
inline long isqrt(long n) {
    if (n <= 0) return 0;
    long r = (long)sqrt((float)n);
    while (r * r > n) r--;
    while ((r + 1) * (r + 1) <= n) r++;
    return r;
}
inline long requant(long p, long s) {                 // p 2^-s rounded half up (s >= 0), p 2^-s exactly (s < 0)
    return s >= 0 ? fshr(p + (s > 0 ? (1L << (s - 1)) : 0L), s) : p * (1L << (-s));
}
inline long shfl_xor_long(long v, ushort o) {
    uint lo = (uint)(ulong)v, hi = (uint)((ulong)v >> 32);
    lo = simd_shuffle_xor(lo, o); hi = simd_shuffle_xor(hi, o);
    return (long)(((ulong)hi << 32) | (ulong)lo);
}
inline long simd_sum_l(long v) { for (ushort o = 16; o > 0; o >>= 1) v += shfl_xor_long(v, o); return v; }
inline long simd_max_l(long v) { for (ushort o = 16; o > 0; o >>= 1) v = lmax(v, shfl_xor_long(v, o)); return v; }

template <int NT> inline long tg_sum(long v, threadgroup long* red, uint sg, uint ln) {
    v = simd_sum_l(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ln == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long r = 0;
    for (uint i = 0; i < NT / 32; i++) r += red[i];
    return r;
}
template <int NT> inline long tg_max(long v, threadgroup long* red, uint sg, uint ln) {
    v = simd_max_l(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ln == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long r = red[0];
    for (uint i = 1; i < NT / 32; i++) r = lmax(r, red[i]);
    return r;
}

// native int threadgroup reductions over 256 threads (8 simdgroups): the same values as tg_max / tg_sum of int inputs
// whose sum fits int (callers bound it)
inline int fshr_i(int x, int k) { return x >= 0 ? (x >> k) : -(int)(((uint)(-x) + ((1u << k) - 1u)) >> k); }
inline long tgi_max(int v, threadgroup long* red, uint sg, uint ln) {
    v = simd_max(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ln == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long r = red[0];
    for (uint i = 1; i < 8; i++) r = lmax(r, red[i]);
    return r;
}
inline long tgi_sum(int v, threadgroup long* red, uint sg, uint ln) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ln == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long r = 0;
    for (uint i = 0; i < 8; i++) r += red[i];
    return r;
}
#if defined(ATTP)
// IV_ATTP: two 256-thread reductions sharing one barrier pair (red [16]); the same values as two tgi_max / tgi_sum calls
inline void tgi_max2(int a, int b, threadgroup long* red, uint sg, uint ln, thread long& ra, thread long& rb) {
    a = simd_max(a); b = simd_max(b);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ln == 0) { red[sg] = a; red[8 + sg] = b; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ra = red[0]; rb = red[8];
    for (uint i = 1; i < 8; i++) { ra = lmax(ra, red[i]); rb = lmax(rb, red[8 + i]); }
}
inline void tgi_sum2(int a, int b, threadgroup long* red, uint sg, uint ln, thread long& ra, thread long& rb) {
    a = simd_sum(a); b = simd_sum(b);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ln == 0) { red[sg] = a; red[8 + sg] = b; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ra = 0; rb = 0;
    for (uint i = 0; i < 8; i++) { ra += red[i]; rb += red[8 + i]; }
}
// |Q| maxima of both q heads in one reduction: head = tid >> 7 = sg >> 2 (simdgroups 0-3: head 0, 4-7: head 1)
inline void tgi_maxh(int v, threadgroup long* red, uint sg, uint ln, thread long& r0, thread long& r1) {
    v = simd_max(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ln == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    r0 = lmax(lmax(red[0], red[1]), lmax(red[2], red[3])); r1 = lmax(lmax(red[4], red[5]), lmax(red[6], red[7]));
}
#endif

// GEMM output element: the kc fp32 chunk partials (integers < 2^24) summed exactly, requant(p rs m, sh - rs0)
inline long gemm_out(device const float* acc, long kc, long RN, long idx, long rs, long rs0, long m, long sh) {
#if defined(GO32)
    // IV_GO32 (same integers): static norms (rs = 1) and |m| < 2^31: p = sum of int8 x int8 GEMM partials, |p| < 127^2 * 3072 < 2^26,
    // so p * m is one native 32 x 32 -> 64 multiply (mul + mulhi) instead of two emulated 64-bit multiplies
    if (rs == 1 && m == (long)(int)m) {
        int pi = 0;
        for (long j = 0; j < kc; j++) pi += (int)acc[j * RN + idx];
        const int mi = (int)m;
        const long prod = (long)(((ulong)(uint)mulhi(pi, mi) << 32) | (ulong)((uint)pi * (uint)mi));
        return requant(prod, sh - rs0);
    }
#endif
    long p = 0;
    for (long j = 0; j < kc; j++) p += (long)acc[j * RN + idx];
    return requant(p * rs * m, sh - rs0);
}

// GEMM inputs are written twice: fp32 X (the fp32 GEMMs, the head) and fp16 X16 (the fp16 GEMM tiles: no copy kernel)
#if defined(MPP8)
// IV_MPP8: the GEMM input as int8 in the first R K bytes of the fp32 buffer X (read by the int8 x int8 -> int32 neural-accelerator
// GEMM, mpp_i8), the fp16 twin as before; every WX value of the int-v3 rows path is an int8 (|.| <= 127: clamped / q <= 127)
#define WX(idx, val) { const int xi_ = (int)(val); ((device char*)X)[idx] = (char)xi_; X16[idx] = (half)xi_; }
#else
#define WX(idx, val) { const float xv_ = (float)(val); X[idx] = xv_; X16[idx] = (half)xv_; }
#endif

// norm8 of row xr [d]: X8 (fp32), rowscale((M << 16) // n). NT threads.
template <int NT>
inline void norm8_row(device const long* xr, device const long* G, long d, device float* X, device half* X16, device long* rs_o, device long* rs0_o,
                      uint row, uint tid, uint sg, uint ln, threadgroup long* red) {
    long mb = 0;
    for (long i = tid; i < d; i += NT) { long a = xr[i]; mb = lmax(mb, bitlen(a < 0 ? -a : a)); }
    const long s0 = lmax(tg_max<NT>(mb, red, sg, ln) - 18, 0L);
    long n2 = 0, mu = 0;
    for (long i = tid; i < d; i += NT) { const long v = fshr(xr[i], s0); n2 += v * v; const long u = v * G[i]; mu = lmax(mu, u < 0 ? -u : u); }
    const long n = isqrt(tg_sum<NT>(n2, red, sg, ln)) + 1;
    const long M = lmax(tg_max<NT>(mu, red, sg, ln), 1L);
    for (long i = tid; i < d; i += NT) {
        const long u = fshr(xr[i], s0) * G[i], a = u < 0 ? -u : u;
        const long q = divp(a * 254 + M, 2 * M);
        WX(row * d + i, u < 0 ? -q : q);
    }
    if (tid == 0) {
        const long v = divp(M << 16, n), r0 = lmax(bitlen(v) - 16, 0L);
        rs_o[row] = v >> r0; rs0_o[row] = r0;
    }
}

// l2n(x, t) of row xr [d] as fp32 (the head's input)
template <int NT>
inline void l2n_row(device const long* xr, long d, long t, device float* X, device half* X16, uint row, uint tid, uint sg, uint ln, threadgroup long* red) {
    long mb = 0;
    for (long i = tid; i < d; i += NT) { long a = xr[i]; mb = lmax(mb, bitlen(a < 0 ? -a : a)); }
    const long s0 = lmax(tg_max<NT>(mb, red, sg, ln) - 18, 0L);
    long n2 = 0;
    for (long i = tid; i < d; i += NT) { const long v = fshr(xr[i], s0); n2 += v * v; }
    const long s = isqrt(tg_sum<NT>(n2, red, sg, ln)) + 1;
    const long R = divp(t << 30, s);
    for (long i = tid; i < d; i += NT) WX(row * d + i, fshr(fshr(xr[i], s0) * R + (1L << 29), 30));
}

// int-v3 static norm8 of row xr [d] (intv3_ref point 3): X8 = clamp(((x' R + 2^15) >> 16) G >> shN), rs = 1, rs0 = 0
template <int NT>
inline void norm8s_row(device const long* xr, device const long* G, long d, long mN, long shN, device float* X, device half* X16, device long* rs_o,
                       device long* rs0_o, uint row, uint tid, uint sg, uint ln, threadgroup long* red) {
    long mb = 0;
    for (long i = tid; i < d; i += NT) { long a = xr[i]; mb = lmax(mb, bitlen(a < 0 ? -a : a)); }
    const long s0 = lmax(tg_max<NT>(mb, red, sg, ln) - 18, 0L);
    long n2 = 0;
    for (long i = tid; i < d; i += NT) { const long v = fshr(xr[i], s0); n2 += v * v; }
    const long n = isqrt(tg_sum<NT>(n2, red, sg, ln)) + 1;
    const long R = divp(mN << 30, n);
    for (long i = tid; i < d; i += NT) {
        const long y = fshr(fshr(xr[i], s0) * R + (1L << 15), 16);
        WX(row * d + i, lclamp(fshr(y * G[i] + (1L << (shN - 1)), shN), -127L, 127L));
    }
    if (tid == 0) { rs_o[row] = 1; rs0_o[row] = 0; }
}

// x [R, d] (int64) -> norm8 (prm {d, static, mN, shN}). One threadgroup of 256 per row.
// int-v3 embedding rows (iv3.IntV3M.embed): x[r, i] = requant(W8[t_r, i] * m[t_r], sh) (rounding half up; sh < 0 shifts left)
kernel void embed8(device const char* W [[buffer(0)]], device const long* Mh [[buffer(1)]], device const long* tok [[buffer(2)]],
                   device long* x [[buffer(3)]], device const long* prm [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
#if HID == 1024
    const long r = gid >> 10, i = gid & 1023, sh = prm[0];
#else
    const long r = gid / HID, i = gid % HID, sh = prm[0];
#endif
    const long t = tok[r];
    const long p = (long)W[t * HID + i] * (long)Mh[t];
    x[gid] = sh >= 0 ? ((p + ((1L << sh) >> 1)) >> sh) : (p << (-sh));
}

kernel void norm8(device const long* x [[buffer(0)]], device const long* G [[buffer(1)]], device float* X [[buffer(2)]],
                  device long* rs [[buffer(3)]], device long* rs0 [[buffer(4)]], device const long* prm [[buffer(5)]],
                  device half* X16 [[buffer(6)]],
                  uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long red[8];
    if (prm[1]) norm8s_row<256>(x + row * prm[0], G, prm[0], prm[2], prm[3], X, X16, rs, rs0, row, tid, sg, ln, red);
    else norm8_row<256>(x + row * prm[0], G, prm[0], X, X16, rs, rs0, row, tid, sg, ln, red);
}

// u [R, d] (int64), ev [d]: A8 = req8(u << ev), rowscale(M) (prm {d, static, sa}; static: clamp(requant(u << ev, sa)), rs 1)
kernel void req8_rows(device const long* u [[buffer(0)]], device const long* ev [[buffer(1)]], device float* X [[buffer(2)]],
                      device long* rs [[buffer(3)]], device long* rs0 [[buffer(4)]], device const long* prm [[buffer(5)]],
                      device half* X16 [[buffer(6)]],
                      uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long red[8];
    const long d = prm[0];
    device const long* ur = u + row * d;
    if (prm[1]) {
        for (long i = tid; i < d; i += 256) WX(row * d + i, lclamp(requant(ur[i] * (1L << ev[i]), prm[2]), -127L, 127L));
        if (tid == 0) { rs[row] = 1; rs0[row] = 0; }
        return;
    }
    long mu = 0;
    for (long i = tid; i < d; i += 256) { const long v = ur[i] * (1L << ev[i]); mu = lmax(mu, v < 0 ? -v : v); }
    const long M = lmax(tg_max<256>(mu, red, sg, ln), 1L);
    for (long i = tid; i < d; i += 256) {
        const long v = ur[i] * (1L << ev[i]), a = v < 0 ? -v : v, q = divp(a * 254 + M, 2 * M);
        WX(row * d + i, v < 0 ? -q : q);
    }
    if (tid == 0) { const long r0 = lmax(bitlen(M) - 16, 0L); rs[row] = M >> r0; rs0[row] = r0; }
}

#if defined(REGN)
// Register-resident norms (IV_REGN, default on): the row's new x in xv[k] = x[row, tid + 256 k], so the norm reads no device
// memory for x. The arithmetic is norm8_row / norm8s_row / l2n_row's, term for term, in the same order.
#define RE (HID / 256)
inline long rn_s0(thread const long* xv, threadgroup long* red, uint sg, uint ln) {
    long mb = 0;
    for (int k = 0; k < RE; k++) { const long a = xv[k]; mb = lmax(mb, bitlen(a < 0 ? -a : a)); }
    return lmax(tg_max<256>(mb, red, sg, ln) - 18, 0L);
}
inline void norm8_reg(thread const long* xv, device const long* G, device float* X, device half* X16, device long* rs_o, device long* rs0_o,
                      uint row, uint tid, uint sg, uint ln, threadgroup long* red) {
    const long d = HID, s0 = rn_s0(xv, red, sg, ln);
    long n2 = 0, mu = 0, uv[RE];
    for (int k = 0; k < RE; k++) {
        const long v = fshr(xv[k], s0); n2 += v * v; const long u = v * G[tid + 256 * k]; uv[k] = u; mu = lmax(mu, u < 0 ? -u : u);
    }
    const long n = isqrt(tg_sum<256>(n2, red, sg, ln)) + 1;
    const long M = lmax(tg_max<256>(mu, red, sg, ln), 1L);
    for (int k = 0; k < RE; k++) {
        const long u = uv[k], a = u < 0 ? -u : u, q = divp(a * 254 + M, 2 * M);
        WX(row * d + tid + 256 * k, u < 0 ? -q : q);
    }
    if (tid == 0) {
        const long v = divp(M << 16, n), r0 = lmax(bitlen(v) - 16, 0L);
        rs_o[row] = v >> r0; rs0_o[row] = r0;
    }
}
inline void norm8s_reg(thread const long* xv, device const long* G, long mN, long shN, device float* X, device half* X16, device long* rs_o,
                       device long* rs0_o, uint row, uint tid, uint sg, uint ln, threadgroup long* red) {
    const long d = HID, s0 = rn_s0(xv, red, sg, ln);
    long n2 = 0;
    for (int k = 0; k < RE; k++) { const long v = fshr(xv[k], s0); n2 += v * v; }
    const long n = isqrt(tg_sum<256>(n2, red, sg, ln)) + 1;
    const long R = divp(mN << 30, n);
    for (int k = 0; k < RE; k++) {
        const long i = tid + 256 * k, y = fshr(fshr(xv[k], s0) * R + (1L << 15), 16);
        WX(row * d + i, lclamp(fshr(y * G[i] + (1L << (shN - 1)), shN), -127L, 127L));
    }
    if (tid == 0) { rs_o[row] = 1; rs0_o[row] = 0; }
}
inline void l2n_reg(thread const long* xv, long t, device float* X, device half* X16, uint row, uint tid, uint sg, uint ln, threadgroup long* red) {
    const long d = HID, s0 = rn_s0(xv, red, sg, ln);
    long n2 = 0;
    for (int k = 0; k < RE; k++) { const long v = fshr(xv[k], s0); n2 += v * v; }
    const long s = isqrt(tg_sum<256>(n2, red, sg, ln)) + 1;
    const long R = divp(t << 30, s);
    for (int k = 0; k < RE; k++) WX(row * d + tid + 256 * k, fshr(fshr(xv[k], s0) * R + (1L << 29), 30));
}
#define NORM_REG(xv) { if (prm[3] == 0) norm8_reg(xv, G, X, X16, rs, rs0, row, tid, sg, ln, red); \
    else if (prm[3] == 2) norm8s_reg(xv, G, prm[4], prm[5], X, X16, rs, rs0, row, tid, sg, ln, red); \
    else l2n_reg(xv, prm[2], X, X16, row, tid, sg, ln, red); }
#endif

#if defined(NORMI)
// IV_NORMI: the int-v3 static norm (norm8s_row, mode 2) in 32-bit arithmetic where the bounds allow, the same integers:
// |x| <= 2^31 - 1 (saturated) is an int; s0 <= 13 from the row's max bitlen (native int simd_max); v = fshr(x, s0), |v| < 2^18;
// sum v^2 (< 2^46) as three uint limb sums (v = 512 h + l: v^2 = 2^18 h^2 + 2^10 h l + l^2, each sum < 2^28); n = isqrt + 1
// and R = (mN << 30) // n once per row (thread 0, shared through bc); y = fshr(v R + 2^15, 16), X8 = clamp(fshr(y G + 2^(shN-1), shN)).
#define RI (HID / 256)
inline void norm8s_int(thread const int* xv, device const long* G, long mN, long shN, device float* X, device half* X16,
                       device long* rs_o, device long* rs0_o, uint row, uint tid, uint sg, uint ln, threadgroup long* red,
                       threadgroup uint* r3, threadgroup long* bc) {
    const long d = HID;
    int mb = 0;
    for (int k = 0; k < RI; k++) { const uint a = (uint)abs(xv[k]); mb = max(mb, a ? 32 - (int)clz(a) : 0); }
    const int s0 = (int)lmax(tgi_max(mb, red, sg, ln) - 18, 0L);
    int v[RI];
    uint A = 0, B = 0, C = 0;
    for (int k = 0; k < RI; k++) {
        v[k] = fshr_i(xv[k], s0);
        const uint av = (uint)abs(v[k]), h = av >> 9, l = av & 511u;
        A += h * h; B += h * l; C += l * l;
    }
    A = simd_sum(A); B = simd_sum(B); C = simd_sum(C);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ln == 0) { r3[sg * 3] = A; r3[sg * 3 + 1] = B; r3[sg * 3 + 2] = C; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        long sa = 0, sb = 0, sc = 0;
        for (uint i = 0; i < 8; i++) { sa += r3[i * 3]; sb += r3[i * 3 + 1]; sc += r3[i * 3 + 2]; }
        const long n = isqrt((sa << 18) + (sb << 10) + sc) + 1;
        bc[0] = divp(mN << 30, n);
        rs_o[row] = 1; rs0_o[row] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long R = bc[0];
    for (int k = 0; k < RI; k++) {
        const long i = tid + 256 * k, y = fshr((long)v[k] * R + (1L << 15), 16);
        WX(row * d + i, (int)lclamp(fshr(y * G[i] + (1L << (shN - 1)), shN), -127L, 127L));
    }
}
#endif

// x [R, HID] += requant(GEMM) (saturated), then norm8(x, G) (mode 0) or the head's l2n(x, t) (mode 1).
// acc [kc, R, HID]; prm {kc, R, t, mode, mN, shN, pre}; mode 2: int-v3 static norm8 (mN, shN); pre (NORMI mode 2 only): x already
// holds x + requant(GEMM) (IV_FUSEO, mpp_i8o), acc unused
kernel void res_norm8(device const float* acc [[buffer(0)]], device const long* rs_i [[buffer(1)]], device const long* rs0_i [[buffer(2)]],
                      device const long* m [[buffer(3)]], device const long* sh [[buffer(4)]], device long* x [[buffer(5)]],
                      device const long* G [[buffer(6)]], device float* X [[buffer(7)]], device long* rs [[buffer(8)]],
                      device long* rs0 [[buffer(9)]], device const long* prm [[buffer(10)]], device half* X16 [[buffer(11)]],
                      uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long red[8];
#if defined(NORMI)
    threadgroup uint r3[24];
    threadgroup long bc[1];
#endif
    const long d = HID, kc = prm[0], RN = prm[1] * d;
    const long a = rs_i[row], a0 = rs0_i[row];
    device long* xr = x + row * d;
    const long SAT = 2147483647L;
#if defined(NORMI)
    if (prm[3] == 2) {
        int xi[RI];
        if (prm[6]) {                          // IV_FUSEO: mpp_i8o already added the o GEMM into x (same integers)
            for (int k = 0; k < RI; k++) xi[k] = (int)xr[tid + 256 * k];
        } else {
            for (int k = 0; k < RI; k++) {
                const long i = tid + 256 * k, y = gemm_out(acc, kc, RN, row * d + i, a, a0, m[i], sh[i]);
                xi[k] = (int)lclamp(xr[i] + y, -SAT, SAT); xr[i] = xi[k];
            }
        }
        norm8s_int(xi, G, prm[4], prm[5], X, X16, rs, rs0, row, tid, sg, ln, red, r3, bc);
        return;
    }
#endif
#if defined(REGN)
    long xv[RE];
    for (int k = 0; k < RE; k++) {
        const long i = tid + 256 * k, y = gemm_out(acc, kc, RN, row * d + i, a, a0, m[i], sh[i]);
        xv[k] = lclamp(xr[i] + y, -SAT, SAT); xr[i] = xv[k];
    }
    NORM_REG(xv)
    return;
#endif
    for (long i = tid; i < d; i += 256) {
        const long y = gemm_out(acc, kc, RN, row * d + i, a, a0, m[i], sh[i]);
        xr[i] = lclamp(xr[i] + y, -SAT, SAT);
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (prm[3] == 0) norm8_row<256>(xr, G, d, X, X16, rs, rs0, row, tid, sg, ln, red);
    else if (prm[3] == 2) norm8s_row<256>(xr, G, d, prm[4], prm[5], X, X16, rs, rs0, row, tid, sg, ln, red);
    else l2n_row<256>(xr, d, prm[2], X, X16, row, tid, sg, ln, red);
}

// gate / up = requant(GEMM) [R, 2 * FFW]; h = silu_mul(g, u) -> D8 = req8(h), rowscale(M). h: scratch [R, FFW].
// acc [kc, R, 2 * FFW]; prm {kc, R, static, sd}; static: D8 = clamp(requant(h, sd)), rs 1
kernel void gu_silu(device const float* acc [[buffer(0)]], device const long* rs_i [[buffer(1)]], device const long* rs0_i [[buffer(2)]],
                    device const long* m [[buffer(3)]], device const long* sh [[buffer(4)]], device const long* sig [[buffer(5)]],
                    device long* h [[buffer(6)]], device float* X [[buffer(7)]], device long* rs [[buffer(8)]],
                    device long* rs0 [[buffer(9)]], device const long* prm [[buffer(10)]], device half* X16 [[buffer(11)]],
                    uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long red[8];
    const long F = FFW, kc = prm[0], RN = prm[1] * 2 * F;
    const long a = rs_i[row], a0 = rs0_i[row];
    device long* hr = h + row * F;
    long mu = 0;
    for (long i = tid; i < F; i += 256) {
        const long g = gemm_out(acc, kc, RN, row * 2 * F + i, a, a0, m[i], sh[i]);
        const long u = gemm_out(acc, kc, RN, row * 2 * F + F + i, a, a0, m[F + i], sh[F + i]);
        const long ag = g < 0 ? -g : g;
        const long idx = lmin(ag >> 6, 1024L);
        const long fr = idx >= 1024 ? 0 : (ag & 63);
        const long s0 = sig[idx];
        long sgm = s0 + fshr((sig[idx + 1] - s0) * fr + 32, 6);
        if (g < 0) sgm = 65536 - sgm;
        const long v = fshr(fshr(g * sgm + (1L << 15), 16) * u + (1L << 11), 12);
        hr[i] = v;
        mu = lmax(mu, v < 0 ? -v : v);
        if (prm[2]) WX(row * F + i, lclamp(requant(v, prm[3]), -127L, 127L));
    }
    if (prm[2]) { if (tid == 0) { rs[row] = 1; rs0[row] = 0; } return; }
    const long M = lmax(tg_max<256>(mu, red, sg, ln), 1L);
    for (long i = tid; i < F; i += 256) {
        const long v = hr[i], av = v < 0 ? -v : v, q = divp(av * 254 + M, 2 * M);
        WX(row * F + i, v < 0 ? -q : q);
    }
    if (tid == 0) { const long r0 = lmax(bitlen(M) - 16, 0L); rs[row] = M >> r0; rs0[row] = r0; }
}

// qkv GEMM [kc, R, 4096] -> q (int64 [R, 16, 128], 15-bit), K8 / V8 (char [R, 8, Sc, 128] at `slot`). One threadgroup of
// 128 threads per (row, head): heads 0..15 q, 16..23 k, 24..31 v.
// prm {kc, R, pos, slot, Sc, mq, shq, mk, shk}; cos / sin int64 [MAXPOS, 64]
kernel void qkv_post(device const float* acc [[buffer(0)]], device const long* rs_i [[buffer(1)]], device const long* rs0_i [[buffer(2)]],
                     device const long* m [[buffer(3)]], device const long* sh [[buffer(4)]], device const long* Gq [[buffer(5)]],
                     device const long* Gk [[buffer(6)]], device const long* cosT [[buffer(7)]], device const long* sinT [[buffer(8)]],
                     device long* Q [[buffer(9)]], device char* Kc [[buffer(10)]], device char* Vc [[buffer(11)]],
                     device const long* prm [[buffer(12)]],
                     uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long red[4];
    threadgroup long buf[128];
    const long row = gid / 32, hh = gid % 32, d = tid;
    const long kc = prm[0], RN = prm[1] * 4096, pos = prm[2], slot = prm[3], Sc = prm[4];
    const long c = hh * 128 + d;
    const long y = gemm_out(acc, kc, RN, row * 4096 + c, rs_i[row], rs0_i[row], m[c], sh[c]);
    if (hh >= 24) {
        Vc[((row * 8 + (hh - 24)) * Sc + slot) * 128 + d] = (char)lclamp(y, -127L, 127L);
        return;
    }
    const bool isq = hh < 16;
    const long a = y < 0 ? -y : y;
    const long s0 = lmax(tg_max<128>(bitlen(a), red, sg, ln) - 18, 0L);
    const long xs = fshr(y, s0);
    const long s = isqrt(tg_sum<128>(xs * xs, red, sg, ln)) + 1;
    const long R = divp(((1L << 15) - 64) << 30, s);
    const long X = fshr(xs * R + (1L << 29), 30);
    buf[d] = fshr(X * (isq ? Gq[d] : Gk[d]) + (1L << 13), 14);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long j = d & 63, cs = cosT[pos * 64 + j], sn = sinT[pos * 64 + j];
    const long av = buf[j], bv = buf[j + 64];
    const long r = d < 64 ? fshr(av * cs - bv * sn + (1L << 13), 14) : fshr(bv * cs + av * sn + (1L << 13), 14);
    if (isq) {
        Q[(row * 16 + hh) * 128 + d] = lclamp(requant(r * prm[5], prm[6]), -16383L, 16383L);
    } else {
        Kc[((row * 8 + (hh - 16)) * Sc + slot) * 128 + d] = (char)lclamp(requant(r * prm[7], prm[8]), -127L, 127L);
    }
}

// Decode attention of query heads 2j, 2j + 1 of row b over keys 0 .. n - 1 of KV head j (all visible). One threadgroup of
// 256 per (row, KV head). S: int scratch [R, 8, 2, Sc]. prm {n, SH, Sc}
constant int C1 = 22671, C2 = 7610, C3 = 1327;
kernel void attn(device const long* Q [[buffer(0)]], device const char* Kc [[buffer(1)]], device const char* Vc [[buffer(2)]],
                 device int* S [[buffer(3)]], device long* O [[buffer(4)]], device const long* prm [[buffer(5)]],
                 uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup int q[2][128];
    threadgroup ushort P[2][1024];
    threadgroup long4 part[256];
    threadgroup long red[8];
    const long b = gid / 8, j = gid % 8, n = prm[0], SH = prm[1], Sc = prm[2];
    q[tid >> 7][tid & 127] = (int)Q[(b * 16 + 2 * j + (tid >> 7)) * 128 + (tid & 127)];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const char* K = Kc + (b * 8 + j) * Sc * 128;
    device const char* V = Vc + (b * 8 + j) * Sc * 128;
    device int* Sr = S + (b * 8 + j) * 2 * Sc;
    int m0 = -2147483647 - 1, m1 = -2147483647 - 1;
    for (long k = tid; k < n; k += 256) {
        device const char4* kr = (device const char4*)(K + k * 128);
        int s0 = 0, s1 = 0;
        for (int dd = 0; dd < 32; dd++) {
            const int4 kv = int4(kr[dd]);
            s0 += q[0][4 * dd] * kv.x + q[0][4 * dd + 1] * kv.y + q[0][4 * dd + 2] * kv.z + q[0][4 * dd + 3] * kv.w;
            s1 += q[1][4 * dd] * kv.x + q[1][4 * dd + 1] * kv.y + q[1][4 * dd + 2] * kv.z + q[1][4 * dd + 3] * kv.w;
        }
        Sr[k] = s0; Sr[Sc + k] = s1;
        m0 = max(m0, s0); m1 = max(m1, s1);
    }
    const long M0 = tg_max<256>((long)m0, red, sg, ln);
    const long M1 = tg_max<256>((long)m1, red, sg, ln);
    long lsum0 = 0, lsum1 = 0;
    long4 acc4 = long4(0);
    const int g = tid >> 7, dcol = tid & 127;
    const int pg = tid >> 7, cq = (tid >> 2) & 31, kq = tid & 3;
    for (long k0 = 0; k0 < n; k0 += 1024) {
        const long nb = lmin(1024L, n - k0);
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        for (long k = tid; k < nb; k += 256) {
            for (int gg = 0; gg < 2; gg++) {
                const long dd = ((gg ? M1 : M0) - (long)Sr[gg * Sc + k0 + k]) >> SH;
                const int e = (int)(dd >> 6), f = (int)(dd & 63);
                const int y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6);
                const int p = min(y >> 3, 4095) >> min(e, 31);
                P[gg][k] = (ushort)p;
                if (gg) lsum1 += p; else lsum0 += p;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int4 a4 = int4(0);                                   // thread: head pg, columns 4 cq .. 4 cq + 3, keys k = kq mod 4
        for (long k = kq; k < nb; k += 4) a4 += (int)P[pg][k] * int4(*(device const char4*)(V + (k0 + k) * 128 + 4 * cq));
        acc4 += long4(a4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    part[tid] = acc4;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long acc = 0;                                            // thread: head g, column dcol: the four key phases summed
    for (int q = 0; q < 4; q++) acc += part[g * 128 + (dcol >> 2) * 4 + q][dcol & 3];
    const long l0 = lmax(tg_sum<256>(lsum0, red, sg, ln), 1L);
    const long l1 = lmax(tg_sum<256>(lsum1, red, sg, ln), 1L);
    const long l = g ? l1 : l0;
    const long o = acc << 16, ao = o < 0 ? -o : o, r = divp(ao + (l >> 1), l);
    O[b * 2048 + (2 * j + g) * 128 + dcol] = o < 0 ? -r : r;
}

// HTHR weight of a column with t = a[j] hm[j]: tab[17407] at or below the row's threshold, else the int-v3 logit's weight
inline long wthr_v3(long t, long Tthr, long T17, device const long* tab, long M, long hr, long hs) {
    if (t <= Tthr) return T17;
    return tab[lmin(M - lclamp(requant(t * hr, hs), -(1L << 30), 1L << 30), 17407L)];
}

// v20 n-gram mixture CDF value of the first jq columns (main ngram_mix._qm): A = ((P_{jq-1} >> k) Bq) // Cs,
// Q' = A - ((A Lm) >> 16) + 2 jq + [jq > dd] Rm, Q'(0) = 0; Lm = 0 is the plain int-v2 cdf
inline long qmix_v20(long Pm1, long jq, long k, long Bq, long Cs, long Lm, long dd, long Rm) {
    if (jq <= 0) return 0;
    const long A = divp((Pm1 >> k) * Bq, Cs);
    return A - ((A * Lm) >> 16) + 2 * jq + (jq > dd ? Rm : 0L);
}

// Head epilogue + int-v2 CDF + symbol search of one row (1024 threads): logits l_j = (acc_j m_j + half_j) >> sh_j,
// w_j = tab[min(max l - l_j, 17407)], P = prefix sums, k = max(0, bitlen(P_V) - 32), Cs = P_V >> k, Bq = 2^30 - 2V,
// cdf(0) = 0, cdf(j) = ((P_{j-1} >> k) Bq) // Cs + 2j. mode 0: s = #{j in 1..V : cdf(j) <= b*} (b* = key[row]; no division:
// cdf(j) <= b iff (P_{j-1} >> k) Bq < (b - 2j + 1) Cs); mode 1: s = key[row] (the zip side's token). Out: s, cdf(s), cdf(s + 1).
// prm {V, mode, use rsel}
kernel void head_cdf(device const float* acc [[buffer(0)]], device const long* hm [[buffer(1)]], device const long* hhalf [[buffer(2)]],
                     device const long* hsh [[buffer(3)]], device const long* tab [[buffer(4)]], device const long* key [[buffer(5)]],
                     device long* out [[buffer(6)]], device const long* prm [[buffer(7)]], device const long* rsel [[buffer(8)]],
                     device const long* hrs [[buffer(9)]], device const long* hrs0 [[buffer(10)]],
                     device const char* vm [[buffer(11)]], device const long* dl [[buffer(12)]],
                     uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long red[32];
    threadgroup long scan[1024];
    threadgroup long found[2];
    const long V = prm[0], mode = prm[1];
    const long arow = prm[2] ? rsel[row] : (long)row;                     // prm[2]: rows selected by rsel
    device const float* a = acc + arow * (prm[6] ? prm[6] : V);           // prm[6]: row stride of acc (0: V)
    // logit of token j: v2 (prm[3] = 0) fshr(acc m + half, sh) per column; int-v3 (prm[3] = 1, intv3_ref point 4)
    // clamp(requant(acc m[j] hr, shh - rs0 - hb), +-2^30) with hs = rs mh, hb = max(0, bitlen(hs) - 15), hr = hs >> hb
    const long v3 = prm[3];
    long hr = 0, hs_ = 0;
    if (v3) { const long hsv = hrs[arow] * prm[4], hb = lmax(bitlen(hsv) - 15, 0L); hr = hsv >> hb; hs_ = prm[5] - hrs0[arow] - hb; }
    // prm[7]: v15 GB archive active-vocabulary mask: ids with vm[j] == 0 get -2^30 before the row max (engine_intv3 _ihead8 HASM)
    const bool vmk = prm[7] != 0;
#define LOGIT(j) (v3 ? ((vmk && vm[j] == 0) ? -(1L << 30) : lclamp(requant((long)a[j] * hm[j] * hr, hs_), -(1L << 30), 1L << 30)) : fshr((long)a[j] * hm[j] + hhalf[j], hsh[j]))
    const long per = (V + 1023) / 1024, j0 = tid * per, j1 = lmin(V, j0 + per);
#if defined(HTHR)
    // HTHR (same integers): the int-v3 logit is lclamp(requant(t hr, hs_)) with t = a[j] hm[j], monotone in t for hr > 0
    // (requant = floor division, lclamp monotone): M from the row max of t; columns with t <= Tthr (the largest t whose logit
    // is <= M - 17407) have weight tab[17407] without requant / clamp / table load.
    const bool thr = v3 && !vmk && hr > 0 && hs_ <= 30 && hs_ >= -30;
#else
    const bool thr = false;
#endif
    long M, Tthr = -(1L << 62);
    if (thr) {
        long tm = -(1L << 62);
        for (long j = j0; j < j1; j++) tm = lmax(tm, (long)a[j] * hm[j]);
        const long TM = tg_max<1024>(tm, red, sg, ln);
        M = lclamp(requant(TM * hr, hs_), -(1L << 30), 1L << 30);
        const long Y = M - 17407;
        if (Y >= -(1L << 30)) {                             // largest p = t hr with requant(p, hs_) <= Y (then lclamp <= Y too)
            const long Pt = hs_ > 0 ? ((Y + 1) << hs_) - (1L << (hs_ - 1)) - 1 : (hs_ == 0 ? Y : fshr(Y, -hs_));
            Tthr = Pt >= 0 ? Pt / hr : -((-Pt + hr - 1) / hr);   // floor(Pt / hr)
        }
    } else {
        long mx = -(1L << 62);
        for (long j = j0; j < j1; j++) mx = lmax(mx, LOGIT(j));
        M = tg_max<1024>(mx, red, sg, ln);
    }
    const long T17 = tab[17407];
#define WJ(j) (thr ? wthr_v3((long)a[j] * hm[j], Tthr, T17, tab, M, hr, hs_) : tab[lmin(M - LOGIT(j), 17407L)])
    long loc = 0;
    for (long j = j0; j < j1; j++) loc += WJ(j);
    scan[tid] = loc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint o = 1; o < 1024; o <<= 1) {                 // inclusive scan (Hillis-Steele)
        const long v = tid >= o ? scan[tid - o] : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scan[tid] += v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const long C = scan[1023];
    const long k = lmax(bitlen(C) - 32, 0L), Cs = C >> k, Bq = (1L << 30) - 2 * V;
    // prm[8]: v20 n-gram draft mixture (main ilogs/ngram_mix.py): per row the draft column dd and weight Lm (dl[2 row], dl[2 row + 1];
    // dd < 0 or Lm = 0: the plain CDF). Q'(j) = A - ((A Lm) >> 16) + 2j + [j > dd] ((Bq Lm) >> 16), A = ((P_{j-1} >> k) Bq) // Cs;
    // non-decreasing in j, so the boundary search below holds; rows with Lm = 0 keep the division-free test.
    long dd = -1, Lm = 0;
    if (prm[8]) { dd = dl[2 * row]; Lm = dd >= 0 ? dl[2 * row + 1] : 0; }
    const long Rm = (Bq * Lm) >> 16;
#define QMIX(Pm1, jq) qmix_v20((Pm1), (jq), k, Bq, Cs, Lm, dd, Rm)
#define QLE(Pm1, jq, bb) (Lm ? (QMIX(Pm1, jq) <= (bb)) : ((((Pm1) >> k) * Bq) < ((bb) - 2 * (jq) + 1) * Cs))
    long P = tid ? scan[tid - 1] : 0;                       // P_{j0 - 1}
    if (tid == 0) { found[0] = 0; found[1] = 0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long s;
    if (mode == 0) {
        const long b = key[row];
        long cnt = 0;                                       // j = j0 + 1 .. j1 use P_{j - 1} = prefix through j - 1
#if defined(HSKIP)
        // w_j >= 0: P_j is nondecreasing and (b - 2 (j + 1) + 1) Cs decreasing, so the test is true for j up to a boundary and
        // false after it. The thread's last index (P_{j1-1} = scan[tid]) true: all j1 - j0 true; the previous thread's last
        // index (P_{j0-1} = scan[tid - 1]) false: none true. Only the thread holding the boundary loops (same count).
        bool run = j0 < j1;
        if (run && QLE(scan[tid], j1, b)) { cnt = j1 - j0; run = false; }
        if (run && tid > 0 && !QLE(scan[tid - 1], j0, b)) run = false;
        if (run)
#endif
        for (long j = j0; j < j1; j++) {                    // index j holds w_j; cdf(j + 1) uses P_j
            P += WJ(j);
            const long jj = j + 1;
            cnt += QLE(P, jj, b) ? 1 : 0;
        }
        s = tg_sum<1024>(cnt, red, sg, ln);
        P = tid ? scan[tid - 1] : 0;
    } else {
        s = key[row];
    }
    // P_{s-1} and P_s: the thread whose range holds index s - 1 (resp. s)
#if defined(HSKIP)
    if (j0 <= s && s - 1 < j1)                              // only the threads whose range holds s - 1 or s
#endif
    for (long j = j0; j < j1; j++) {
        P += WJ(j);
        if (j == s - 1) found[0] = P;
        if (j == s) found[1] = P;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        const long lo = QMIX(found[0], s);                  // Lm = 0: s <= 0 ? 0 : divp(...) + 2 s, as before
        const long hi = QMIX(found[1], s + 1);
        out[row * 3] = s; out[row * 3 + 1] = lo; out[row * 3 + 2] = hi;
    }
}
#undef WJ
#undef QLE
#undef QMIX
#undef LOGIT

// head_cdf with coalesced tiles (same integer results): element j = 1024 t + tid of tile t. Pass 1 row max M; pass 2 the
// tile sums of w_j = tab[min(M - l_j, 17407)] (kept in threadgroup memory: P before tile t = their prefix); pass 3 (mode 0 only)
// a block scan per tile (32-key simdgroup sums < 2^29 fit uint) to count cdf(j) <= b*; then P_{s-1}, P_s from one tile each.
kernel void head_cdf2(device const float* acc [[buffer(0)]], device const long* hm [[buffer(1)]], device const long* hhalf [[buffer(2)]],
                      device const long* hsh [[buffer(3)]], device const long* tab [[buffer(4)]], device const long* key [[buffer(5)]],
                      device long* out [[buffer(6)]], device const long* prm [[buffer(7)]], device const long* rsel [[buffer(8)]],
                      device const long* hrs [[buffer(9)]], device const long* hrs0 [[buffer(10)]],
                      device const char* vm [[buffer(11)]],
                      uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long red[32];
    threadgroup long tsum[256];
    threadgroup long sgs[32];
    threadgroup long found[2];
    const long V = prm[0], mode = prm[1];
    const long arow = prm[2] ? rsel[row] : (long)row;
    device const float* a = acc + arow * (prm[6] ? prm[6] : V);
    long hr = 0, hs_ = 0;
    { const long hsv = hrs[arow] * prm[4], hb = lmax(bitlen(hsv) - 15, 0L); hr = hsv >> hb; hs_ = prm[5] - hrs0[arow] - hb; }
    const bool vmk = prm[7] != 0;
#define LOGIT3(j) ((vmk && vm[j] == 0) ? -(1L << 30) : lclamp(requant((long)a[j] * hm[j] * hr, hs_), -(1L << 30), 1L << 30))
    const long nt = (V + 1023) / 1024;
    long mx = -(1L << 62);
    for (long j = tid; j < V; j += 1024) mx = lmax(mx, LOGIT3(j));
    const long M = tg_max<1024>(mx, red, sg, ln);
    for (long t = 0; t < nt; t++) {                       // tile sums
        const long j = t * 1024 + tid;
        const long w = j < V ? tab[lmin(M - LOGIT3(j), 17407L)] : 0;
        const long ts = tg_sum<1024>(w, red, sg, ln);
        if (tid == 0) tsum[t] = ts;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long C = 0;
    for (long t = 0; t < nt; t++) C += tsum[t];
    const long k = lmax(bitlen(C) - 32, 0L), Cs = C >> k, Bq = (1L << 30) - 2 * V;
    long s;
    if (mode == 0) {
        const long b = key[row];
        long cnt = 0, base = 0;
        for (long t = 0; t < nt; t++) {
            const long j = t * 1024 + tid;
            const long w = j < V ? tab[lmin(M - LOGIT3(j), 17407L)] : 0;
            const uint ps = simd_prefix_inclusive_sum((uint)w);        // <= 32 * 2^24 < 2^32
            if (ln == 31) sgs[sg] = (long)ps;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            long off = 0;
            for (uint u = 0; u < sg; u++) off += sgs[u];
            const long P = base + off + (long)ps;                       // P_j: prefix through j
            if (j < V) cnt += ((P >> k) * Bq < (b - 2 * (j + 1) + 1) * Cs) ? 1 : 0;
            base += tsum[t];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        s = tg_sum<1024>(cnt, red, sg, ln);
    } else {
        s = key[row];
    }
    // P_{s-1}, P_s: prefix of tile sums + an in-tile prefix (the tiles of s - 1 and s)
    for (int q = 0; q < 2; q++) {
        const long jt = s - 1 + q;                         // the index whose prefix P_jt = sum w_0..w_jt
        long r = 0;
        if (jt >= 0 && jt < V) {                          // as head_cdf: an index outside 0 .. V - 1 leaves 0
            const long t = jt / 1024;
            const long j = t * 1024 + tid;
            const long w = (j < V && j <= jt) ? tab[lmin(M - LOGIT3(j), 17407L)] : 0;
            r = tg_sum<1024>(w, red, sg, ln);
            for (long u = 0; u < t; u++) r += tsum[u];
        }
        if (tid == 0) found[q] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        const long lo = s <= 0 ? 0 : divp((found[0] >> k) * Bq, Cs) + 2 * s;
        const long hi = divp((found[1] >> k) * Bq, Cs) + 2 * (s + 1);
        out[row * 3] = s; out[row * 3 + 1] = lo; out[row * 3 + 2] = hi;
    }
}
#undef LOGIT3

// ---- rows mode: every row r has its own cache slot rslot[r] and position rpos[r] (speculative verify rows, slot refill) ----
inline long ring_slot(long p, long ring, long sinks, long Wr) { return (!ring || p < sinks + Wr) ? p : sinks + (p - sinks) % Wr; }

// as qkv_post; K8 / V8 at (rslot[r], ring_slot(rpos[r])), kpos[rslot[r], slot] = rpos[r]. prm {kc, R, ring, sinks, Wr, nslot, mq, shq, mk, shk}
// NKV key / value heads: GEMM rows [q NQH * 128 | k NKV * 128 | v NKV * 128], R * NQKV threadgroups of 128
kernel void qkv_post_r(device const float* acc [[buffer(0)]], device const long* rs_i [[buffer(1)]], device const long* rs0_i [[buffer(2)]],
                       device const long* m [[buffer(3)]], device const long* sh [[buffer(4)]], device const long* Gq [[buffer(5)]],
                       device const long* Gk [[buffer(6)]], device const long* cosT [[buffer(7)]], device const long* sinT [[buffer(8)]],
                       device long* Q [[buffer(9)]], device char* Kc [[buffer(10)]], device char* Vc [[buffer(11)]],
                       device int* kpos [[buffer(12)]], device const long* rslot [[buffer(13)]], device const long* rpos [[buffer(14)]],
                       device const long* prm [[buffer(15)]], device uchar* Mc [[buffer(16)]], device uchar* Ec [[buffer(17)]],
                       device uchar* Mv [[buffer(18)]],
                       uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long red[4];
    threadgroup long buf[128];
#if defined(QKVI)
    threadgroup uint r3[12];
    threadgroup long bc[1];
#endif
    const long row = gid / NQKV, hh = gid % NQKV, d = tid;
    const long kc = prm[0], RN = prm[1] * (NQKV * 128), nslot = prm[5];
    const long pos = rpos[row], b = rslot[row], slot = ring_slot(pos, prm[2], prm[3], prm[4]);
    const long c = hh * 128 + d;
    const long y = gemm_out(acc, kc, RN, row * (NQKV * 128) + c, rs_i[row], rs0_i[row], m[c], sh[c]);
    if (hh >= NQH + NKV) {
        const long v8 = lclamp(y, -127L, 127L), base = (b * NKV + (hh - NQH - NKV)) * nslot + slot;
        if (prm[11]) {      // V4 PROTOTYPE (timing only, no spec): m_g = max(1, ceil(max |V8_g| / 7)), V4 = round(V8 / m_g)
            const int av = (int)(v8 < 0 ? -v8 : v8), mg = max(1, (simd_max(av) + 6) / 7);
            const int q4 = (2 * av + mg) / (2 * mg), v4 = v8 < 0 ? -q4 : q4;
            const int nb = simd_shuffle_xor(v4, (ushort)1);
            if ((d & 1) == 0) ((device uchar*)Vc)[base * 64 + d / 2] = (uchar)((v4 & 15) | ((nb & 15) << 4));
            if (ln == 0) Mv[base * 4 + sg] = (uchar)mg;
        } else {
            Vc[base * 128 + d] = (char)v8;
        }
        if (hh == NQH + NKV && d == 0) kpos[b * nslot + slot] = (int)pos;
        return;
    }
    const bool isq = hh < NQH;
    const long a = y < 0 ? -y : y;
#if defined(QKVI)
    // IV_QKVI: the same integers with native reductions: max bitlen as int simd_max; sum xs^2 (|xs| < 2^18) as three uint limb
    // sums (xs = 512 h + l); s = isqrt + 1 and R once per (row, head) on thread 0
    const int mbl = simd_max((int)bitlen(a));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ln == 0) red[sg] = mbl;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long s0 = lmax(lmax(lmax(red[0], red[1]), lmax(red[2], red[3])) - 18, 0L);
    const long xs = fshr(y, s0);
    {
        const uint ax = (uint)(xs < 0 ? -xs : xs), h = ax >> 9, l = ax & 511u;
        const uint A = simd_sum(h * h), B = simd_sum(h * l), C = simd_sum(l * l);
        if (ln == 0) { r3[sg * 3] = A; r3[sg * 3 + 1] = B; r3[sg * 3 + 2] = C; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            long sa = 0, sb = 0, sc = 0;
            for (uint i = 0; i < 4; i++) { sa += r3[i * 3]; sb += r3[i * 3 + 1]; sc += r3[i * 3 + 2]; }
            bc[0] = divp(((1L << 15) - 64) << 30, isqrt((sa << 18) + (sb << 10) + sc) + 1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const long R = bc[0];
#else
    const long s0 = lmax(tg_max<128>(bitlen(a), red, sg, ln) - 18, 0L);
    const long xs = fshr(y, s0);
    const long s = isqrt(tg_sum<128>(xs * xs, red, sg, ln)) + 1;
    const long R = divp(((1L << 15) - 64) << 30, s);
#endif
    const long X = fshr(xs * R + (1L << 29), 30);
    buf[d] = fshr(X * (isq ? Gq[d] : Gk[d]) + (1L << 13), 14);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long j = d & 63, cs = cosT[pos * 64 + j], sn = sinT[pos * 64 + j];
    const long av = buf[j], bv = buf[j + 64];
    const long r = d < 64 ? fshr(av * cs - bv * sn + (1L << 13), 14) : fshr(bv * cs + av * sn + (1L << 13), 14);
    if (isq) Q[(row * NQH + hh) * 128 + d] = lclamp(requant(r * prm[6], prm[7]), -16383L, 16383L);
    else if (!prm[10]) Kc[((b * NKV + (hh - NQH)) * nslot + slot) * 128 + d] = (char)lclamp(requant(r * prm[8], prm[9]), -127L, 127L);
    else {
        // int-v4 draft K4 (intv4_k4_draft items 1-3, 7): X on the K8 grid with 8 more fraction bits; group g = d / 32 is
        // simdgroup sg; E per (token, head), m_g per group, K4 rounded half away from zero, packed as nibbles (low = even d)
        const long Xv = lclamp(requant(r * prm[8], prm[9] - 8), -(127L << 8), 127L << 8);
        const long ax = Xv < 0 ? -Xv : Xv;
        const long Ag = simd_max_l(ax);
        const long T = tg_max<128>(ax, red, sg, ln);
        long E = 0;
        if (T > 0) E = bitlen(divp(T + 1784, 1785) - 1);
        const long mg = lmax(1L, divp(Ag + (7L << E) - 1, 7L << E));
        const long S = mg << E;
        const long q4 = divp(2 * ax + S, 2 * S);
        const int k4 = (int)(Xv < 0 ? -q4 : q4);
        const int nb = simd_shuffle_xor(k4, (ushort)1);
        const long base = (b * NKV + (hh - NQH)) * nslot + slot;
        if ((d & 1) == 0) ((device uchar*)Kc)[base * 64 + d / 2] = (uchar)((k4 & 15) | ((nb & 15) << 4));
        if (ln == 0) Mc[base * 4 + sg] = (uchar)mg;
        if (d == 0) Ec[base] = (uchar)E;
    }
}

// attention of row r over the keys of its slot that it sees: key at cache slot i has position kp = kpos[b, i] (-1: empty);
// visible iff 0 <= kp <= p and (not windowed or kp >= p - W + 1 or kp < sinks). Slots scanned: all (ring) or 0 .. p.
// prm {SH, nslot, ring, W, sinks, win, q8}; q8 (int-v3 point 5): each q row (head) as Q8 = clamp(requant(Q15, e)),
// e = max(0, bitlen(max |Q15|) - 7), and its scores shifted by SH - e (left when negative)
// 4 V values of key k, columns 4 cq .. 4 cq + 3: V8 (char4) or the V4 prototype (2 bytes of nibbles times m_g)
inline int4 vload(device const char* V, device const uchar* MV, bool v4l, long k, uint cq) {
    if (!v4l) return int4(*(device const char4*)(V + k * 128 + 4 * cq));
    const int u = (int)*(device const ushort*)((device const uchar*)V + k * 64 + 2 * cq);
    const int mg = (int)MV[k * 4 + (cq >> 3)];
    return int4((u << 28) >> 28, (u << 24) >> 28, (u << 20) >> 28, (u << 16) >> 28) * mg;
}

// attention output o of row r, column c (of OW = 2,048 for 16 query heads); static a-site (prm[10], int-v3 sa = prm[11]): also the o GEMM's input
// A8 = clamp(requant(o << ev, sa)) (fp32 + fp16) and rowscale 1, as req8_rows (one dispatch less per layer)
inline void put_o(long v, long r, long c, device long* O, device const long* prm, device const long* ev, device float* X,
                  device half* X16, device long* rs, device long* rs0, bool first) {
    O[r * OW + c] = v;
    if (prm[10]) {
        WX(r * OW + c, lclamp(requant(v * (1L << ev[c]), prm[11]), -127L, 127L));
        if (first) { rs[r] = 1; rs0[r] = 0; }
    }
}

// K4 score of q rows q[0..127] (head 0) and q[128..255] (head 1) against one packed key: sum_g m_g (Q8_g . K4_g) << E
inline void k4_score(device const uchar* kb, device const uchar* mb, uchar E, threadgroup const int* q, thread int& s0, thread int& s1) {
    s0 = 0; s1 = 0;
    device const uint* kw = (device const uint*)kb;          // 64-byte record: 16 words of 8 nibbles (low nibble first)
    for (int g = 0; g < 4; g++) {
        int a0 = 0, a1 = 0;
        for (int w = 0; w < 4; w++) {
            const int u = (int)kw[g * 4 + w], c = g * 32 + w * 8;
            for (int n = 0; n < 8; n++) {
                const int kv = (u << (28 - 4 * n)) >> 28;
                a0 += q[c + n] * kv;
                a1 += q[128 + c + n] * kv;
            }
        }
        const int mg = (int)mb[g];
        s0 += mg * a0; s1 += mg * a1;
    }
    s0 <<= (int)E; s1 <<= (int)E;
}

// Scores of keys kbeg .. kend - 1 for the two q heads, 8 lanes per key: a simdgroup reads 4 whole K rows per iteration
// (16 bytes per lane for K8, 8 bytes for K4), each lane holds its 16 q columns in registers, the lanes' partial dot
// products are added with simd shuffles (K4: per 32-channel group first, times m_g, then over groups, then << E). Integer
// sums: equal to the one-thread-per-key loops. Writes S (NEG for keys out of view) and returns the visible maxima.
inline void scores_wide(long kbeg, long kend, uint tid, device const int* kpp, long p, long win, long W, long sinks, bool k4l,
                        device const char* K, device const uchar* K4, device const uchar* M4, device const uchar* E4,
                        threadgroup const int* q, device int* Sr, long nslot, thread int& m0, thread int& m1) {
    const int NEG = -2147483647 - 1;
    const int cg = (int)tid & 7;
    int qa[16], qb[16];
    for (int i = 0; i < 16; i++) { qa[i] = q[16 * cg + i]; qb[i] = q[128 + 16 * cg + i]; }
    for (long base = kbeg; base < kend; base += 32) {
        const long k = base + (long)(tid >> 3);
        const bool in = k < kend;
        const long kr = in ? k : kend - 1;
        const long kk = kpp[kr];
        const bool vis = in && kk >= 0 && kk <= p && (!win || kk >= p - W + 1 || kk < sinks);
        int a0 = 0, a1 = 0;
        if (k4l) {
            const uint2 w = *(device const uint2*)(K4 + kr * 64 + 8 * cg);
            const int u0 = (int)w.x, u1 = (int)w.y;
            for (int n = 0; n < 8; n++) {
                const int v0 = (u0 << (28 - 4 * n)) >> 28, v1 = (u1 << (28 - 4 * n)) >> 28;
                a0 += qa[n] * v0 + qa[8 + n] * v1;
                a1 += qb[n] * v0 + qb[8 + n] * v1;
            }
            a0 += simd_shuffle_xor(a0, 1); a1 += simd_shuffle_xor(a1, 1);
            const int mg = (int)M4[kr * 4 + (cg >> 1)];
            a0 *= mg; a1 *= mg;
        } else {
            const uint4 w = *(device const uint4*)(K + kr * 128 + 16 * cg);
            const int4 v[4] = {int4(as_type<char4>(w.x)), int4(as_type<char4>(w.y)), int4(as_type<char4>(w.z)), int4(as_type<char4>(w.w))};
            for (int i = 0; i < 4; i++) {
                a0 += qa[4 * i] * v[i].x + qa[4 * i + 1] * v[i].y + qa[4 * i + 2] * v[i].z + qa[4 * i + 3] * v[i].w;
                a1 += qb[4 * i] * v[i].x + qb[4 * i + 1] * v[i].y + qb[4 * i + 2] * v[i].z + qb[4 * i + 3] * v[i].w;
            }
            a0 += simd_shuffle_xor(a0, 1); a1 += simd_shuffle_xor(a1, 1);
        }
        a0 += simd_shuffle_xor(a0, 2); a1 += simd_shuffle_xor(a1, 2);
        a0 += simd_shuffle_xor(a0, 4); a1 += simd_shuffle_xor(a1, 4);
        if (k4l) { a0 <<= (int)E4[kr]; a1 <<= (int)E4[kr]; }
        const int s0 = vis ? a0 : NEG, s1 = vis ? a1 : NEG;
        if (vis) { m0 = max(m0, s0); m1 = max(m1, s1); }
        if (in && cg == 0) { Sr[k] = s0; Sr[nslot + k] = s1; }
    }
}

inline void k4_score_p(device const uchar* kb, device const uchar* mb, uchar E, threadgroup const int* qp, thread int& s0, thread int& s1) {
    // k4_score with both q heads packed in one int32 (qp[c] = q0[c] + q1[c] * 2^16): per 32-channel group
    // |sum q0 k| <= 32 * 127 * 8 = 32512 < 2^15 and |sum q1 k| * 2^16 + 32512 < 2^31, so the packed sum is exact in int32;
    // the low 16 bits (sign-extended) are sum q0 k, the rest sum q1 k. One multiply-add per channel for both heads.
    s0 = 0; s1 = 0;
    device const uint* kw = (device const uint*)kb;
    for (int g = 0; g < 4; g++) {
        int a = 0;
        for (int w = 0; w < 4; w++) {
            const int u = (int)kw[g * 4 + w], c = g * 32 + w * 8;
            for (int n = 0; n < 8; n++) a += qp[c + n] * ((u << (28 - 4 * n)) >> 28);
        }
        const int lo = (int)(short)(a & 0xFFFF), hi = (a - lo) >> 16;
        const int mg = (int)mb[g];
        s0 += mg * lo; s1 += mg * hi;
    }
    s0 <<= (int)E; s1 <<= (int)E;
}

kernel void attn_r(device const long* Q [[buffer(0)]], device const char* Kc [[buffer(1)]], device const char* Vc [[buffer(2)]],
                   device int* S [[buffer(3)]], device long* O [[buffer(4)]], device const int* kpos [[buffer(5)]],
                   device const long* rslot [[buffer(6)]], device const long* rpos [[buffer(7)]], device const long* prm [[buffer(8)]],
                   device const uchar* Mc [[buffer(9)]], device const uchar* Ec [[buffer(10)]],
                   device const long* ev [[buffer(11)]], device float* X [[buffer(12)]], device half* X16 [[buffer(13)]],
                   device long* rs [[buffer(14)]], device long* rs0 [[buffer(15)]], device const uchar* Mvc [[buffer(16)]],
                   uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup int q[2][128];
    threadgroup ushort P[2][1024];
    threadgroup long4 part[256];
    threadgroup long red[8];
    const long r = gid / NJ, j = gid % NJ, SH = prm[0], nslot = prm[1], ring = prm[2], W = prm[3], sinks = prm[4], win = prm[5];
    const long Wj = prm[15] ? prm[16 + j] : W;   // per-KV-head windows (intv3_ref item 8): KV head j = this pair of q heads
    const long b = rslot[r], p = rpos[r];
    const long n = ring ? nslot : lmin(p + 1, nslot);
    const int NEG = -2147483647 - 1;
    const long qv = Q[(r * NQH + 2 * j + (tid >> 7)) * 128 + (tid & 127)];
    long sh0 = SH, sh1 = SH;
    if (prm[6]) {
        const long aq = qv < 0 ? -qv : qv;
        const long e0 = lmax(bitlen(tg_max<256>((tid >> 7) ? 0L : aq, red, sg, ln)) - 7, 0L);
        const long e1 = lmax(bitlen(tg_max<256>((tid >> 7) ? aq : 0L, red, sg, ln)) - 7, 0L);
        q[tid >> 7][tid & 127] = (int)lclamp(requant(qv, (tid >> 7) ? e1 : e0), -127L, 127L);
        sh0 = SH - e0; sh1 = SH - e1;
    } else {
        q[tid >> 7][tid & 127] = (int)qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool k4l = prm[9] == 1 || prm[9] == 2;
    device const char* K = Kc + (b * NKV + KVJ(j)) * nslot * 128;
    device const uchar* K4 = (device const uchar*)Kc + (b * NKV + KVJ(j)) * nslot * 64;
    device const uchar* M4 = Mc + (b * NKV + KVJ(j)) * nslot * 4;
    device const uchar* E4 = Ec + (b * NKV + KVJ(j)) * nslot;
    const bool v4l = prm[12] != 0;
    device const char* V = Vc + (b * NKV + KVJ(j)) * nslot * (v4l ? 64 : 128);
    device const uchar* MV = Mvc + (b * NKV + KVJ(j)) * nslot * 4;
    device const int* kp = kpos + b * nslot;
    device int* Sr = S + (r * NJ + j) * 2 * nslot;
    int m0 = NEG, m1 = NEG;
    for (long k = tid; k < n; k += 256) {
        const long kk = kp[k];
        const bool vis = kk >= 0 && kk <= p && (!win || kk >= p - Wj + 1 || kk < sinks);
        int s0 = NEG, s1 = NEG;
        if (vis && k4l) {
            k4_score(K4 + k * 64, M4 + k * 4, E4[k], &q[0][0], s0, s1);
            m0 = max(m0, s0); m1 = max(m1, s1);
        } else if (vis) {
            device const char4* kr = (device const char4*)(K + k * 128);
            s0 = 0; s1 = 0;
            for (int dd = 0; dd < 32; dd++) {
                const int4 kv = int4(kr[dd]);
                s0 += q[0][4 * dd] * kv.x + q[0][4 * dd + 1] * kv.y + q[0][4 * dd + 2] * kv.z + q[0][4 * dd + 3] * kv.w;
                s1 += q[1][4 * dd] * kv.x + q[1][4 * dd + 1] * kv.y + q[1][4 * dd + 2] * kv.z + q[1][4 * dd + 3] * kv.w;
            }
            m0 = max(m0, s0); m1 = max(m1, s1);
        }
        Sr[k] = s0; Sr[nslot + k] = s1;
    }
    const long M0 = tg_max<256>((long)m0, red, sg, ln);
    const long M1 = tg_max<256>((long)m1, red, sg, ln);
    long lsum0 = 0, lsum1 = 0;
    long4 acc4 = long4(0);
    const int g = tid >> 7, dcol = tid & 127;
    const int pg = tid >> 7, cq = (tid >> 2) & 31, kq = tid & 3;
    for (long k0 = 0; k0 < n; k0 += 1024) {
        const long nb = lmin(1024L, n - k0);
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        for (long k = tid; k < nb; k += 256) {
            for (int gg = 0; gg < 2; gg++) {
                const int sv = Sr[gg * nslot + k0 + k];
                int p_ = 0;
                if (sv != NEG) {
                    const long shg = gg ? sh1 : sh0, df = (gg ? M1 : M0) - (long)sv;
                    const long dd = shg >= 0 ? (df >> shg) : (df << (-shg));
                    const int e = (int)lmin(dd >> 6, 1L << 20), f = (int)(dd & 63);
                    const int y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6);
                    p_ = min(y >> 3, 4095) >> min(e, 31);
                }
                P[gg][k] = (ushort)p_;
                if (gg) lsum1 += p_; else lsum0 += p_;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int4 a4 = int4(0);                                   // thread: head pg, columns 4 cq .. 4 cq + 3, keys k = kq mod 4
        for (long k = kq; k < nb; k += 4) a4 += (int)P[pg][k] * vload(V, MV, v4l, k0 + k, cq);
        acc4 += long4(a4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    part[tid] = acc4;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long acc = 0;                                            // thread: head g, column dcol: the four key phases summed
    for (int q = 0; q < 4; q++) acc += part[g * 128 + (dcol >> 2) * 4 + q][dcol & 3];
    const long l0 = lmax(tg_sum<256>(lsum0, red, sg, ln), 1L);
    const long l1 = lmax(tg_sum<256>(lsum1, red, sg, ln), 1L);
    const long l = g ? l1 : l0;
    const long o = acc << 16, ao = o < 0 ? -o : o, rr = divp(ao + (l >> 1), l);
    put_o(o < 0 ? -rr : rr, r, (2 * j + g) * 128 + dcol, O, prm, ev, X, X16, rs, rs0, j == 0 && tid == 0);
}

kernel void attn_rv(   // attn_r with the wide P . V of attn_s2v (K8 or K4 keys, V8)
device const long* Q [[buffer(0)]], device const char* Kc [[buffer(1)]], device const char* Vc [[buffer(2)]],
                   device int* S [[buffer(3)]], device long* O [[buffer(4)]], device const int* kpos [[buffer(5)]],
                   device const long* rslot [[buffer(6)]], device const long* rpos [[buffer(7)]], device const long* prm [[buffer(8)]],
                   device const uchar* Mc [[buffer(9)]], device const uchar* Ec [[buffer(10)]],
                   device const long* ev [[buffer(11)]], device float* X [[buffer(12)]], device half* X16 [[buffer(13)]],
                   device long* rs [[buffer(14)]], device long* rs0 [[buffer(15)]], device const uchar* Mvc [[buffer(16)]],
                   uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup int q[2][128];
    threadgroup ushort P[2][1024];
    threadgroup long part[8][256];
    threadgroup long red[16];
    const long r = gid / NJ, j = gid % NJ, SH = prm[0], nslot = prm[1], ring = prm[2], W = prm[3], sinks = prm[4], win = prm[5];
    const long Wj = prm[15] ? prm[16 + j] : W;   // per-KV-head windows (intv3_ref item 8): KV head j = this pair of q heads
    const long b = rslot[r], p = rpos[r];
    const long n = ring ? nslot : lmin(p + 1, nslot);
    const int NEG = -2147483647 - 1;
    const long qv = Q[(r * NQH + 2 * j + (tid >> 7)) * 128 + (tid & 127)];
    long sh0 = SH, sh1 = SH;
    if (prm[6]) {
        const long aq = qv < 0 ? -qv : qv;
#if defined(ATTP) && defined(ATTI)
        long qm0, qm1;
        tgi_maxh((int)aq, red, sg, ln, qm0, qm1);
        const long e0 = lmax(bitlen(qm0) - 7, 0L), e1 = lmax(bitlen(qm1) - 7, 0L);
#elif defined(ATTI)
        const long e0 = lmax(bitlen(tgi_max((tid >> 7) ? 0 : (int)aq, red, sg, ln)) - 7, 0L);     // |Q| <= 16383
        const long e1 = lmax(bitlen(tgi_max((tid >> 7) ? (int)aq : 0, red, sg, ln)) - 7, 0L);
#else
        const long e0 = lmax(bitlen(tg_max<256>((tid >> 7) ? 0L : aq, red, sg, ln)) - 7, 0L);
        const long e1 = lmax(bitlen(tg_max<256>((tid >> 7) ? aq : 0L, red, sg, ln)) - 7, 0L);
#endif
        q[tid >> 7][tid & 127] = (int)lclamp(requant(qv, (tid >> 7) ? e1 : e0), -127L, 127L);
        sh0 = SH - e0; sh1 = SH - e1;
    } else {
        q[tid >> 7][tid & 127] = (int)qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool k4l = prm[9] == 1 || prm[9] == 2;
    threadgroup const int* qf = &q[0][0];
    threadgroup int qp[128];
    if (prm[9] == 2) {                                    // packed K4 scores (k4_score_p)
        if (tid < 128) qp[tid] = (int)((uint)qf[tid] + ((uint)qf[128 + tid] << 16));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device const char* K = Kc + (b * NKV + KVJ(j)) * nslot * 128;
    device const uchar* K4 = (device const uchar*)Kc + (b * NKV + KVJ(j)) * nslot * 64;
    device const uchar* M4 = Mc + (b * NKV + KVJ(j)) * nslot * 4;
    device const uchar* E4 = Ec + (b * NKV + KVJ(j)) * nslot;
    const bool v4l = prm[12] != 0;
    device const char* V = Vc + (b * NKV + KVJ(j)) * nslot * (v4l ? 64 : 128);
    device const uchar* MV = Mvc + (b * NKV + KVJ(j)) * nslot * 4;
    device const int* kp = kpos + b * nslot;
    device int* Sr = S + (r * NJ + j) * 2 * nslot;
    const bool TGS = prm[14] != 0 && n <= 2048;          // scores in threadgroup memory (aliasing part, used only after the passes)
    threadgroup int* St = (threadgroup int*)&part[0][0];
    int m0 = NEG, m1 = NEG;
    for (long k = tid; k < n; k += 256) {
        const long kk = kp[k];
        const bool vis = kk >= 0 && kk <= p && (!win || kk >= p - Wj + 1 || kk < sinks);
        int s0 = NEG, s1 = NEG;
        if (vis && k4l) {
            if (prm[9] == 2) k4_score_p(K4 + k * 64, M4 + k * 4, E4[k], qp, s0, s1); else k4_score(K4 + k * 64, M4 + k * 4, E4[k], &q[0][0], s0, s1);
            m0 = max(m0, s0); m1 = max(m1, s1);
        } else if (vis && prm[9] == 3) {               // fp32 FMAs: |sum| <= 127 * 127 * 128 < 2^24, exact
            device const char4* kr = (device const char4*)(K + k * 128);
            threadgroup const int4* q4 = (threadgroup const int4*)(&q[0][0]);
            float f0 = 0.0f, f1 = 0.0f;
            for (int dd = 0; dd < 32; dd++) {
                const float4 kv = float4(kr[dd]);
                f0 += dot(float4(q4[dd]), kv); f1 += dot(float4(q4[32 + dd]), kv);
            }
            s0 = (int)f0; s1 = (int)f1;
            m0 = max(m0, s0); m1 = max(m1, s1);
        } else if (vis) {
            device const char4* kr = (device const char4*)(K + k * 128);
            s0 = 0; s1 = 0;
            for (int dd = 0; dd < 32; dd++) {
                const int4 kv = int4(kr[dd]);
                s0 += q[0][4 * dd] * kv.x + q[0][4 * dd + 1] * kv.y + q[0][4 * dd + 2] * kv.z + q[0][4 * dd + 3] * kv.w;
                s1 += q[1][4 * dd] * kv.x + q[1][4 * dd + 1] * kv.y + q[1][4 * dd + 2] * kv.z + q[1][4 * dd + 3] * kv.w;
            }
            m0 = max(m0, s0); m1 = max(m1, s1);
        }
        if (TGS) { St[k] = s0; St[n + k] = s1; } else { Sr[k] = s0; Sr[nslot + k] = s1; }
    }
#if defined(ATTP) && defined(ATTI)
    long M0, M1;
    tgi_max2(m0, m1, red, sg, ln, M0, M1);
    const int M0i = (int)M0, M1i = (int)M1, sh0i = (int)sh0, sh1i = (int)sh1;
    int lsum0 = 0, lsum1 = 0;
#elif defined(ATTI)
    const long M0 = tgi_max(m0, red, sg, ln);
    const long M1 = tgi_max(m1, red, sg, ln);
    const int M0i = (int)M0, M1i = (int)M1, sh0i = (int)sh0, sh1i = (int)sh1;
    int lsum0 = 0, lsum1 = 0;                                // <= 4095 n < 2^31 for n < 2^19 keys
#else
    const long M0 = tg_max<256>((long)m0, red, sg, ln);
    const long M1 = tg_max<256>((long)m1, red, sg, ln);
    long lsum0 = 0, lsum1 = 0;
#endif
    long4 h0 = long4(0), h1 = long4(0);
    const int kph = (int)ln >> 3, cg = (int)ln & 7;
    const int g = tid >> 7, dcol = tid & 127;
    const bool SPK = prm[13] != 0 && prm[9] != 3;        // P.V over the pass's keys with a nonzero P only (exact)
    threadgroup ushort kl[1024];
    threadgroup uint kc[8];
    const int pg = tid >> 7, cq = (tid >> 2) & 31, kq = tid & 3;
    for (long k0 = 0; k0 < n; k0 += 1024) {
        const long nb = lmin(1024L, n - k0);
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        uint am = 0;                                         // bit i: key tid + 256 i has a nonzero P (either head)
        for (long k = tid; k < nb; k += 256) {
            for (int gg = 0; gg < 2; gg++) {
                const int sv = (TGS ? St[gg * n + k0 + k] : Sr[gg * nslot + k0 + k]);
                int p_ = 0;
#if defined(ATTI)
                // |score| < 2^21: df = M - s in [0, 2^22) is an int; shift >= 0 (SH >= 7 >= e) in int, else the long path
                if (sv != NEG && (gg ? sh1i : sh0i) >= 0) {
                    const int dd = ((gg ? M1i : M0i) - sv) >> (gg ? sh1i : sh0i);
                    const int e = min(dd >> 6, 1 << 20), f = dd & 63;
                    const int y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6);
                    p_ = min(y >> 3, 4095) >> min(e, 31);
                } else
#endif
                if (sv != NEG) {
                    const long shg = gg ? sh1 : sh0, df = (gg ? M1 : M0) - (long)sv;
                    const long dd = shg >= 0 ? (df >> shg) : (df << (-shg));
                    const int e = (int)lmin(dd >> 6, 1L << 20), f = (int)(dd & 63);
                    const int y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6);
                    p_ = min(y >> 3, 4095) >> min(e, 31);
                }
                P[gg][k] = (ushort)p_;
                if (gg) lsum1 += p_; else lsum0 += p_;
                if (p_ != 0) am |= 1u << ((k - tid) >> 8);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        long kt = nb;
        if (SPK) {
            const uint cnt = popcount(am), pre = simd_prefix_exclusive_sum(cnt), tot = simd_sum(cnt);
            if (ln == 0) kc[sg] = tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint off = 0, all = 0;
            for (uint u = 0; u < 8; u++) { off += u < sg ? kc[u] : 0u; all += kc[u]; }
            off += pre;
            for (uint i = 0; i < 4; i++) if (am & (1u << i)) kl[off++] = (ushort)(tid + 256 * i);
            kt = (long)all;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // lane = 8 kph + cg: columns 16 cg .. 16 cg + 15 of both heads, keys k = 4 sg + kph mod 32 (a simdgroup reads 4
        // whole V rows per step). int32 per chunk: |sum| <= 1024 * 4095 * 127 < 2^31.
        int4 a0[4] = {int4(0), int4(0), int4(0), int4(0)}, a1[4] = {int4(0), int4(0), int4(0), int4(0)};
        if (prm[9] == 3) {                                  // fp32 FMAs: <= 32 keys per lane and chunk, 32 * 4095 * 127 < 2^24
            float4 f0[4] = {float4(0), float4(0), float4(0), float4(0)}, f1[4] = {float4(0), float4(0), float4(0), float4(0)};
            for (long k = 4 * sg + kph; k < nb; k += 32) {
                const uint4 w = *(device const uint4*)(V + (k0 + k) * 128 + 16 * cg);
                const float p0 = (float)P[0][k], p1 = (float)P[1][k];
                const float4 v0 = float4(as_type<char4>(w.x)), v1 = float4(as_type<char4>(w.y)), v2 = float4(as_type<char4>(w.z)), v3 = float4(as_type<char4>(w.w));
                f0[0] += p0 * v0; f0[1] += p0 * v1; f0[2] += p0 * v2; f0[3] += p0 * v3;
                f1[0] += p1 * v0; f1[1] += p1 * v1; f1[2] += p1 * v2; f1[3] += p1 * v3;
            }
            for (int i = 0; i < 4; i++) { a0[i] = int4(f0[i]); a1[i] = int4(f1[i]); }
        } else {
        for (long i = 4 * sg + kph; i < kt; i += 32) {
                const long k = SPK ? (long)kl[i] : i;
                const uint4 w = *(device const uint4*)(V + (k0 + k) * 128 + 16 * cg);
                const int p0 = (int)P[0][k], p1 = (int)P[1][k];
                const int4 v0 = int4(as_type<char4>(w.x)), v1 = int4(as_type<char4>(w.y)), v2 = int4(as_type<char4>(w.z)), v3 = int4(as_type<char4>(w.w));
                a0[0] += p0 * v0; a0[1] += p0 * v1; a0[2] += p0 * v2; a0[3] += p0 * v3;
                a1[0] += p1 * v0; a1[1] += p1 * v1; a1[2] += p1 * v2; a1[3] += p1 * v3;
            }
        }
        for (int i = 0; i < 4; i++) {
            a0[i] += simd_shuffle_xor(a0[i], 8); a0[i] += simd_shuffle_xor(a0[i], 16);
            a1[i] += simd_shuffle_xor(a1[i], 8); a1[i] += simd_shuffle_xor(a1[i], 16);
        }
        // every kph lane now holds the 4-key-phase sums; lane kph keeps 8 of the 32 values: head kph >> 1, half kph & 1
        const int4 x0 = kph == 0 ? a0[0] : kph == 1 ? a0[2] : kph == 2 ? a1[0] : a1[2];
        const int4 x1 = kph == 0 ? a0[1] : kph == 1 ? a0[3] : kph == 2 ? a1[1] : a1[3];
        h0 += long4(x0); h1 += long4(x1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const int o = (kph >> 1) * 128 + 16 * cg + (kph & 1) * 8;
        for (int i = 0; i < 4; i++) { part[sg][o + i] = h0[i]; part[sg][o + 4 + i] = h1[i]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long acc = 0;                                            // thread: head g, column dcol: the 8 simdgroups summed
    for (int q = 0; q < 8; q++) acc += part[q][tid];
#if defined(ATTP) && defined(ATTI)
    long l0, l1;
    tgi_sum2(lsum0, lsum1, red, sg, ln, l0, l1);
    l0 = lmax(l0, 1L); l1 = lmax(l1, 1L);
#elif defined(ATTI)
    const long l0 = lmax(tgi_sum(lsum0, red, sg, ln), 1L);         // sum over the row's keys < 2^31 (callers: n < 2^19)
    const long l1 = lmax(tgi_sum(lsum1, red, sg, ln), 1L);
#else
    const long l0 = lmax(tg_sum<256>(lsum0, red, sg, ln), 1L);
    const long l1 = lmax(tg_sum<256>(lsum1, red, sg, ln), 1L);
#endif
    const long l = g ? l1 : l0;
    const long o = acc << 16, ao = o < 0 ? -o : o, rr = divp(ao + (l >> 1), l);
    put_o(o < 0 ? -rr : rr, r, (2 * j + g) * 128 + dcol, O, prm, ev, X, X16, rs, rs0, j == 0 && tid == 0);
}

// ---- split-K attention for long global layers (rows mode): the key range of (row, KV head) is cut into C blocks, one
// threadgroup each. s1: scores of the block -> S, block max -> Mp. s2: global max over the blocks, P of the block,
// partial P . V and l -> Ap, Lp. s3: sums over the blocks and the rounded division. Integer sums: the result is
// bit-identical to attn_r. prm as attn_r plus {C, chunk} at [7], [8].
inline void load_q2(device const long* Q, long r, long j, uint tid, threadgroup int* q, threadgroup long* red, uint sg, uint ln,
                    long q8, long SH, thread long& sh0, thread long& sh1) {
    const long qv = Q[(r * NQH + 2 * j + (tid >> 7)) * 128 + (tid & 127)];
    sh0 = SH; sh1 = SH;
    if (q8) {
        const long aq = qv < 0 ? -qv : qv;
        const long e0 = lmax(bitlen(tg_max<256>((tid >> 7) ? 0L : aq, red, sg, ln)) - 7, 0L);
        const long e1 = lmax(bitlen(tg_max<256>((tid >> 7) ? aq : 0L, red, sg, ln)) - 7, 0L);
        q[tid] = (int)lclamp(requant(qv, (tid >> 7) ? e1 : e0), -127L, 127L);
        sh0 = SH - e0; sh1 = SH - e1;
    } else {
        q[tid] = (int)qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void attn_rw(   // attn_rv with scores_wide
   // attn_r with the wide P . V of attn_s2v (K8 or K4 keys, V8)
device const long* Q [[buffer(0)]], device const char* Kc [[buffer(1)]], device const char* Vc [[buffer(2)]],
                   device int* S [[buffer(3)]], device long* O [[buffer(4)]], device const int* kpos [[buffer(5)]],
                   device const long* rslot [[buffer(6)]], device const long* rpos [[buffer(7)]], device const long* prm [[buffer(8)]],
                   device const uchar* Mc [[buffer(9)]], device const uchar* Ec [[buffer(10)]],
                   device const long* ev [[buffer(11)]], device float* X [[buffer(12)]], device half* X16 [[buffer(13)]],
                   device long* rs [[buffer(14)]], device long* rs0 [[buffer(15)]], device const uchar* Mvc [[buffer(16)]],
                   uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup int q[2][128];
    threadgroup ushort P[2][1024];
    threadgroup long part[8][256];
    threadgroup long red[8];
    const long r = gid / NJ, j = gid % NJ, SH = prm[0], nslot = prm[1], ring = prm[2], W = prm[3], sinks = prm[4], win = prm[5];
    const long Wj = prm[15] ? prm[16 + j] : W;   // per-KV-head windows (intv3_ref item 8): KV head j = this pair of q heads
    const long b = rslot[r], p = rpos[r];
    const long n = ring ? nslot : lmin(p + 1, nslot);
    const int NEG = -2147483647 - 1;
    const long qv = Q[(r * NQH + 2 * j + (tid >> 7)) * 128 + (tid & 127)];
    long sh0 = SH, sh1 = SH;
    if (prm[6]) {
        const long aq = qv < 0 ? -qv : qv;
        const long e0 = lmax(bitlen(tg_max<256>((tid >> 7) ? 0L : aq, red, sg, ln)) - 7, 0L);
        const long e1 = lmax(bitlen(tg_max<256>((tid >> 7) ? aq : 0L, red, sg, ln)) - 7, 0L);
        q[tid >> 7][tid & 127] = (int)lclamp(requant(qv, (tid >> 7) ? e1 : e0), -127L, 127L);
        sh0 = SH - e0; sh1 = SH - e1;
    } else {
        q[tid >> 7][tid & 127] = (int)qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool k4l = prm[9] == 1 || prm[9] == 2;
    device const char* K = Kc + (b * NKV + KVJ(j)) * nslot * 128;
    device const uchar* K4 = (device const uchar*)Kc + (b * NKV + KVJ(j)) * nslot * 64;
    device const uchar* M4 = Mc + (b * NKV + KVJ(j)) * nslot * 4;
    device const uchar* E4 = Ec + (b * NKV + KVJ(j)) * nslot;
    const bool v4l = prm[12] != 0;
    device const char* V = Vc + (b * NKV + KVJ(j)) * nslot * (v4l ? 64 : 128);
    device const uchar* MV = Mvc + (b * NKV + KVJ(j)) * nslot * 4;
    device const int* kp = kpos + b * nslot;
    device int* Sr = S + (r * NJ + j) * 2 * nslot;
    int m0 = NEG, m1 = NEG;
    scores_wide(0, n, tid, kp, p, win, Wj, sinks, k4l, K, K4, M4, E4, &q[0][0], Sr, nslot, m0, m1);
    const long M0 = tg_max<256>((long)m0, red, sg, ln);
    const long M1 = tg_max<256>((long)m1, red, sg, ln);
    long lsum0 = 0, lsum1 = 0;
    long4 h0 = long4(0), h1 = long4(0);
    const int kph = (int)ln >> 3, cg = (int)ln & 7;
    const int g = tid >> 7, dcol = tid & 127;
    const int pg = tid >> 7, cq = (tid >> 2) & 31, kq = tid & 3;
    for (long k0 = 0; k0 < n; k0 += 1024) {
        const long nb = lmin(1024L, n - k0);
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        for (long k = tid; k < nb; k += 256) {
            for (int gg = 0; gg < 2; gg++) {
                const int sv = Sr[gg * nslot + k0 + k];
                int p_ = 0;
                if (sv != NEG) {
                    const long shg = gg ? sh1 : sh0, df = (gg ? M1 : M0) - (long)sv;
                    const long dd = shg >= 0 ? (df >> shg) : (df << (-shg));
                    const int e = (int)lmin(dd >> 6, 1L << 20), f = (int)(dd & 63);
                    const int y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6);
                    p_ = min(y >> 3, 4095) >> min(e, 31);
                }
                P[gg][k] = (ushort)p_;
                if (gg) lsum1 += p_; else lsum0 += p_;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // lane = 8 kph + cg: columns 16 cg .. 16 cg + 15 of both heads, keys k = 4 sg + kph mod 32 (a simdgroup reads 4
        // whole V rows per step). int32 per chunk: |sum| <= 1024 * 4095 * 127 < 2^31.
        int4 a0[4] = {int4(0), int4(0), int4(0), int4(0)}, a1[4] = {int4(0), int4(0), int4(0), int4(0)};
        for (long k = 4 * sg + kph; k < nb; k += 32) {
            const uint4 w = *(device const uint4*)(V + (k0 + k) * 128 + 16 * cg);
            const int p0 = (int)P[0][k], p1 = (int)P[1][k];
            const int4 v0 = int4(as_type<char4>(w.x)), v1 = int4(as_type<char4>(w.y)), v2 = int4(as_type<char4>(w.z)), v3 = int4(as_type<char4>(w.w));
            a0[0] += p0 * v0; a0[1] += p0 * v1; a0[2] += p0 * v2; a0[3] += p0 * v3;
            a1[0] += p1 * v0; a1[1] += p1 * v1; a1[2] += p1 * v2; a1[3] += p1 * v3;
        }
        for (int i = 0; i < 4; i++) {
            a0[i] += simd_shuffle_xor(a0[i], 8); a0[i] += simd_shuffle_xor(a0[i], 16);
            a1[i] += simd_shuffle_xor(a1[i], 8); a1[i] += simd_shuffle_xor(a1[i], 16);
        }
        // every kph lane now holds the 4-key-phase sums; lane kph keeps 8 of the 32 values: head kph >> 1, half kph & 1
        const int4 x0 = kph == 0 ? a0[0] : kph == 1 ? a0[2] : kph == 2 ? a1[0] : a1[2];
        const int4 x1 = kph == 0 ? a0[1] : kph == 1 ? a0[3] : kph == 2 ? a1[1] : a1[3];
        h0 += long4(x0); h1 += long4(x1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const int o = (kph >> 1) * 128 + 16 * cg + (kph & 1) * 8;
        for (int i = 0; i < 4; i++) { part[sg][o + i] = h0[i]; part[sg][o + 4 + i] = h1[i]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long acc = 0;                                            // thread: head g, column dcol: the 8 simdgroups summed
    for (int q = 0; q < 8; q++) acc += part[q][tid];
    const long l0 = lmax(tg_sum<256>(lsum0, red, sg, ln), 1L);
    const long l1 = lmax(tg_sum<256>(lsum1, red, sg, ln), 1L);
    const long l = g ? l1 : l0;
    const long o = acc << 16, ao = o < 0 ? -o : o, rr = divp(ao + (l >> 1), l);
    put_o(o < 0 ? -rr : rr, r, (2 * j + g) * 128 + dcol, O, prm, ev, X, X16, rs, rs0, j == 0 && tid == 0);
}

kernel void attn_s1(device const long* Q [[buffer(0)]], device const char* Kc [[buffer(1)]], device int* S [[buffer(2)]],
                    device long* Mp [[buffer(3)]], device const int* kpos [[buffer(4)]], device const long* rslot [[buffer(5)]],
                    device const long* rpos [[buffer(6)]], device const long* prm [[buffer(7)]],
                    device const uchar* Mc [[buffer(8)]], device const uchar* Ec [[buffer(9)]],
                    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup int q[256];
    threadgroup long red[8];
    const long C = prm[7], chunk = prm[8];
    const long RR = prm[14];                               // prm[13]: launch order with the row fastest (a slot's rows adjacent)
    const long r = prm[13] ? (long)(gid % RR) : gid / (NJ * C), j = prm[13] ? (long)((gid / RR) % NJ) : (gid / C) % NJ;
    const long c = prm[13] ? (long)(gid / (NJ * RR)) : gid % C;
    const long SH = prm[0], nslot = prm[1], ring = prm[2], W = prm[3], sinks = prm[4], win = prm[5];
    const long Wj = prm[15] ? prm[16 + j] : W;   // per-KV-head windows (intv3_ref item 8): KV head j = this pair of q heads
    const long b = rslot[r], p = rpos[r];
    const long n = ring ? nslot : lmin(p + 1, nslot);
    const long k0 = c * chunk, k1 = lmin(n, k0 + chunk);
    const int NEG = -2147483647 - 1;
    long sh0, sh1;
    load_q2(Q, r, j, tid, q, red, sg, ln, prm[6], SH, sh0, sh1);
    const bool k4l = prm[9] == 1 || prm[9] == 2;
    threadgroup int qp[128];
    if (prm[9] == 2) {                                    // packed K4 scores (k4_score_p)
        if (tid < 128) qp[tid] = (int)((uint)q[tid] + ((uint)q[128 + tid] << 16));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device const char* K = Kc + (b * NKV + KVJ(j)) * nslot * 128;
    device const uchar* K4 = (device const uchar*)Kc + (b * NKV + KVJ(j)) * nslot * 64;
    device const uchar* M4 = Mc + (b * NKV + KVJ(j)) * nslot * 4;
    device const uchar* E4 = Ec + (b * NKV + KVJ(j)) * nslot;
    device const int* kp = kpos + b * nslot;
    device int* Sr = S + (r * NJ + j) * 2 * nslot;
    int m0 = NEG, m1 = NEG;
    for (long k = k0 + tid; k < k1; k += 256) {
        const long kk = kp[k];
        const bool vis = kk >= 0 && kk <= p && (!win || kk >= p - Wj + 1 || kk < sinks);
        int s0 = NEG, s1 = NEG;
        if (vis && k4l) {
            if (prm[9] == 2) k4_score_p(K4 + k * 64, M4 + k * 4, E4[k], qp, s0, s1); else k4_score(K4 + k * 64, M4 + k * 4, E4[k], q, s0, s1);
            m0 = max(m0, s0); m1 = max(m1, s1);
        } else if (vis && prm[9] == 3) {               // fp32 FMAs: |sum| <= 127 * 127 * 128 < 2^24, exact
            device const char4* kr = (device const char4*)(K + k * 128);
            threadgroup const int4* q4 = (threadgroup const int4*)(q);
            float f0 = 0.0f, f1 = 0.0f;
            for (int dd = 0; dd < 32; dd++) {
                const float4 kv = float4(kr[dd]);
                f0 += dot(float4(q4[dd]), kv); f1 += dot(float4(q4[32 + dd]), kv);
            }
            s0 = (int)f0; s1 = (int)f1;
            m0 = max(m0, s0); m1 = max(m1, s1);
        } else if (vis) {
            device const char4* kr = (device const char4*)(K + k * 128);
            s0 = 0; s1 = 0;
            for (int dd = 0; dd < 32; dd++) {
                const int4 kv = int4(kr[dd]);
                s0 += q[4 * dd] * kv.x + q[4 * dd + 1] * kv.y + q[4 * dd + 2] * kv.z + q[4 * dd + 3] * kv.w;
                s1 += q[128 + 4 * dd] * kv.x + q[129 + 4 * dd] * kv.y + q[130 + 4 * dd] * kv.z + q[131 + 4 * dd] * kv.w;
            }
            m0 = max(m0, s0); m1 = max(m1, s1);
        }
        Sr[k] = s0; Sr[nslot + k] = s1;
    }
    const long M0 = tg_max<256>((long)m0, red, sg, ln);
    const long M1 = tg_max<256>((long)m1, red, sg, ln);
    if (tid == 0) { Mp[((r * NJ + j) * C + c) * 2] = M0; Mp[((r * NJ + j) * C + c) * 2 + 1] = M1; }
}

kernel void attn_s1w(   // attn_s1 with scores_wide
device const long* Q [[buffer(0)]], device const char* Kc [[buffer(1)]], device int* S [[buffer(2)]],
                    device long* Mp [[buffer(3)]], device const int* kpos [[buffer(4)]], device const long* rslot [[buffer(5)]],
                    device const long* rpos [[buffer(6)]], device const long* prm [[buffer(7)]],
                    device const uchar* Mc [[buffer(8)]], device const uchar* Ec [[buffer(9)]],
                    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup int q[256];
    threadgroup long red[8];
    const long C = prm[7], chunk = prm[8];
    const long RR = prm[14];                               // prm[13]: launch order with the row fastest (a slot's rows adjacent)
    const long r = prm[13] ? (long)(gid % RR) : gid / (NJ * C), j = prm[13] ? (long)((gid / RR) % NJ) : (gid / C) % NJ;
    const long c = prm[13] ? (long)(gid / (NJ * RR)) : gid % C;
    const long SH = prm[0], nslot = prm[1], ring = prm[2], W = prm[3], sinks = prm[4], win = prm[5];
    const long Wj = prm[15] ? prm[16 + j] : W;   // per-KV-head windows (intv3_ref item 8): KV head j = this pair of q heads
    const long b = rslot[r], p = rpos[r];
    const long n = ring ? nslot : lmin(p + 1, nslot);
    const long k0 = c * chunk, k1 = lmin(n, k0 + chunk);
    const int NEG = -2147483647 - 1;
    long sh0, sh1;
    load_q2(Q, r, j, tid, q, red, sg, ln, prm[6], SH, sh0, sh1);
    const bool k4l = prm[9] == 1 || prm[9] == 2;
    device const char* K = Kc + (b * NKV + KVJ(j)) * nslot * 128;
    device const uchar* K4 = (device const uchar*)Kc + (b * NKV + KVJ(j)) * nslot * 64;
    device const uchar* M4 = Mc + (b * NKV + KVJ(j)) * nslot * 4;
    device const uchar* E4 = Ec + (b * NKV + KVJ(j)) * nslot;
    device const int* kp = kpos + b * nslot;
    device int* Sr = S + (r * NJ + j) * 2 * nslot;
    int m0 = NEG, m1 = NEG;
    scores_wide(k0, k1, tid, kp, p, win, Wj, sinks, k4l, K, K4, M4, E4, q, Sr, nslot, m0, m1);
    const long M0 = tg_max<256>((long)m0, red, sg, ln);
    const long M1 = tg_max<256>((long)m1, red, sg, ln);
    if (tid == 0) { Mp[((r * NJ + j) * C + c) * 2] = M0; Mp[((r * NJ + j) * C + c) * 2 + 1] = M1; }
}

kernel void attn_s2(device const long* Q [[buffer(0)]], device const char* Vc [[buffer(1)]], device const int* S [[buffer(2)]],
                    device const long* Mp [[buffer(3)]], device long* Ap [[buffer(4)]], device long* Lp [[buffer(5)]],
                    device const long* rslot [[buffer(6)]], device const long* rpos [[buffer(7)]], device const long* prm [[buffer(8)]],
                    device const uchar* Mvc [[buffer(9)]],
                    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup int q[256];
    threadgroup ushort P[2][1024];
    threadgroup long4 part[256];
    threadgroup long red[8];
    const long C = prm[7], chunk = prm[8];
    const long RR = prm[14];                               // prm[13]: launch order with the row fastest (a slot's rows adjacent)
    const long r = prm[13] ? (long)(gid % RR) : gid / (NJ * C), j = prm[13] ? (long)((gid / RR) % NJ) : (gid / C) % NJ;
    const long c = prm[13] ? (long)(gid / (NJ * RR)) : gid % C;
    const long SH = prm[0], nslot = prm[1], ring = prm[2];
    const long b = rslot[r], p = rpos[r];
    const long n = ring ? nslot : lmin(p + 1, nslot);
    const long kb = c * chunk, ke = lmin(n, kb + chunk);
    const int NEG = -2147483647 - 1;
    long sh0, sh1;
    load_q2(Q, r, j, tid, q, red, sg, ln, prm[6], SH, sh0, sh1);
    long M0 = -(1L << 62), M1 = -(1L << 62);
    for (long cc = 0; cc < C; cc++) { M0 = lmax(M0, Mp[((r * NJ + j) * C + cc) * 2]); M1 = lmax(M1, Mp[((r * NJ + j) * C + cc) * 2 + 1]); }
    const bool v4l = prm[12] != 0;
    device const char* V = Vc + (b * NKV + KVJ(j)) * nslot * (v4l ? 64 : 128);
    device const uchar* MV = Mvc + (b * NKV + KVJ(j)) * nslot * 4;
    device const int* Sr = S + (r * NJ + j) * 2 * nslot;
    long lsum0 = 0, lsum1 = 0;
    long4 acc4 = long4(0);
    const int g = tid >> 7, dcol = tid & 127;
    const int pg = tid >> 7, cq = (tid >> 2) & 31, kq = tid & 3;
    for (long k0 = kb; k0 < ke; k0 += 1024) {
        const long nb = lmin(1024L, ke - k0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (long k = tid; k < nb; k += 256) {
            for (int gg = 0; gg < 2; gg++) {
                const int sv = Sr[gg * nslot + k0 + k];
                int p_ = 0;
                if (sv != NEG) {
                    const long shg = gg ? sh1 : sh0, df = (gg ? M1 : M0) - (long)sv;
                    const long dd = shg >= 0 ? (df >> shg) : (df << (-shg));
                    const int e = (int)lmin(dd >> 6, 1L << 20), f = (int)(dd & 63);
                    const int y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6);
                    p_ = min(y >> 3, 4095) >> min(e, 31);
                }
                P[gg][k] = (ushort)p_;
                if (gg) lsum1 += p_; else lsum0 += p_;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int4 a4 = int4(0);                                   // thread: head pg, columns 4 cq .. 4 cq + 3, keys k = kq mod 4
        for (long k = kq; k < nb; k += 4) a4 += (int)P[pg][k] * vload(V, MV, v4l, k0 + k, cq);
        acc4 += long4(a4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    part[tid] = acc4;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long acc = 0;                                            // thread: head g, column dcol: the four key phases summed
    for (int q = 0; q < 4; q++) acc += part[g * 128 + (dcol >> 2) * 4 + q][dcol & 3];
    const long l0 = tg_sum<256>(lsum0, red, sg, ln);
    const long l1 = tg_sum<256>(lsum1, red, sg, ln);
    Ap[((r * NJ + j) * C + c) * 256 + tid] = acc;
    if (tid == 0) { Lp[((r * NJ + j) * C + c) * 2] = l0; Lp[((r * NJ + j) * C + c) * 2 + 1] = l1; }
}

kernel void attn_s2v(   // attn_s2 with a wide P . V: 16-byte V loads, both heads per thread, simd reductions (K8 / V8)
device const long* Q [[buffer(0)]], device const char* Vc [[buffer(1)]], device const int* S [[buffer(2)]],
                    device const long* Mp [[buffer(3)]], device long* Ap [[buffer(4)]], device long* Lp [[buffer(5)]],
                    device const long* rslot [[buffer(6)]], device const long* rpos [[buffer(7)]], device const long* prm [[buffer(8)]],
                    device const uchar* Mvc [[buffer(9)]],
                    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup int q[256];
    threadgroup ushort P[2][1024];
    threadgroup long part[8][256];
    threadgroup long red[8];
    const long C = prm[7], chunk = prm[8];
    const long RR = prm[14];                               // prm[13]: launch order with the row fastest (a slot's rows adjacent)
    const long r = prm[13] ? (long)(gid % RR) : gid / (NJ * C), j = prm[13] ? (long)((gid / RR) % NJ) : (gid / C) % NJ;
    const long c = prm[13] ? (long)(gid / (NJ * RR)) : gid % C;
    const long SH = prm[0], nslot = prm[1], ring = prm[2];
    const long b = rslot[r], p = rpos[r];
    const long n = ring ? nslot : lmin(p + 1, nslot);
    const long kb = c * chunk, ke = lmin(n, kb + chunk);
    const int NEG = -2147483647 - 1;
    long sh0, sh1;
    load_q2(Q, r, j, tid, q, red, sg, ln, prm[6], SH, sh0, sh1);
    long M0 = -(1L << 62), M1 = -(1L << 62);
    for (long cc = 0; cc < C; cc++) { M0 = lmax(M0, Mp[((r * NJ + j) * C + cc) * 2]); M1 = lmax(M1, Mp[((r * NJ + j) * C + cc) * 2 + 1]); }
    const bool v4l = prm[12] != 0;
    device const char* V = Vc + (b * NKV + KVJ(j)) * nslot * (v4l ? 64 : 128);
    device const uchar* MV = Mvc + (b * NKV + KVJ(j)) * nslot * 4;
    device const int* Sr = S + (r * NJ + j) * 2 * nslot;
    long lsum0 = 0, lsum1 = 0;
    long4 h0 = long4(0), h1 = long4(0);
    const int kp = (int)ln >> 3, cg = (int)ln & 7;
    const int g = tid >> 7, dcol = tid & 127;
    const int pg = tid >> 7, cq = (tid >> 2) & 31, kq = tid & 3;
    for (long k0 = kb; k0 < ke; k0 += 1024) {
        const long nb = lmin(1024L, ke - k0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (long k = tid; k < nb; k += 256) {
            for (int gg = 0; gg < 2; gg++) {
                const int sv = Sr[gg * nslot + k0 + k];
                int p_ = 0;
                if (sv != NEG) {
                    const long shg = gg ? sh1 : sh0, df = (gg ? M1 : M0) - (long)sv;
                    const long dd = shg >= 0 ? (df >> shg) : (df << (-shg));
                    const int e = (int)lmin(dd >> 6, 1L << 20), f = (int)(dd & 63);
                    const int y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6);
                    p_ = min(y >> 3, 4095) >> min(e, 31);
                }
                P[gg][k] = (ushort)p_;
                if (gg) lsum1 += p_; else lsum0 += p_;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // lane = 8 kp + cg: columns 16 cg .. 16 cg + 15 of both heads, keys k = 4 sg + kp mod 32 (a simdgroup reads 4
        // whole V rows per step). int32 per chunk: |sum| <= 1024 * 4095 * 127 < 2^31.
        int4 a0[4] = {int4(0), int4(0), int4(0), int4(0)}, a1[4] = {int4(0), int4(0), int4(0), int4(0)};
        if (prm[9] == 3) {                                  // fp32 FMAs: <= 32 keys per lane and chunk, 32 * 4095 * 127 < 2^24
            float4 f0[4] = {float4(0), float4(0), float4(0), float4(0)}, f1[4] = {float4(0), float4(0), float4(0), float4(0)};
            for (long k = 4 * sg + kp; k < nb; k += 32) {
                const uint4 w = *(device const uint4*)(V + (k0 + k) * 128 + 16 * cg);
                const float p0 = (float)P[0][k], p1 = (float)P[1][k];
                const float4 v0 = float4(as_type<char4>(w.x)), v1 = float4(as_type<char4>(w.y)), v2 = float4(as_type<char4>(w.z)), v3 = float4(as_type<char4>(w.w));
                f0[0] += p0 * v0; f0[1] += p0 * v1; f0[2] += p0 * v2; f0[3] += p0 * v3;
                f1[0] += p1 * v0; f1[1] += p1 * v1; f1[2] += p1 * v2; f1[3] += p1 * v3;
            }
            for (int i = 0; i < 4; i++) { a0[i] = int4(f0[i]); a1[i] = int4(f1[i]); }
        } else {
        for (long k = 4 * sg + kp; k < nb; k += 32) {
                const uint4 w = *(device const uint4*)(V + (k0 + k) * 128 + 16 * cg);
                const int p0 = (int)P[0][k], p1 = (int)P[1][k];
                const int4 v0 = int4(as_type<char4>(w.x)), v1 = int4(as_type<char4>(w.y)), v2 = int4(as_type<char4>(w.z)), v3 = int4(as_type<char4>(w.w));
                a0[0] += p0 * v0; a0[1] += p0 * v1; a0[2] += p0 * v2; a0[3] += p0 * v3;
                a1[0] += p1 * v0; a1[1] += p1 * v1; a1[2] += p1 * v2; a1[3] += p1 * v3;
            }
        }
        for (int i = 0; i < 4; i++) {
            a0[i] += simd_shuffle_xor(a0[i], 8); a0[i] += simd_shuffle_xor(a0[i], 16);
            a1[i] += simd_shuffle_xor(a1[i], 8); a1[i] += simd_shuffle_xor(a1[i], 16);
        }
        // every kp lane now holds the 4-key-phase sums; lane kp keeps 8 of the 32 values: head kp >> 1, half kp & 1
        const int4 x0 = kp == 0 ? a0[0] : kp == 1 ? a0[2] : kp == 2 ? a1[0] : a1[2];
        const int4 x1 = kp == 0 ? a0[1] : kp == 1 ? a0[3] : kp == 2 ? a1[1] : a1[3];
        h0 += long4(x0); h1 += long4(x1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const int o = (kp >> 1) * 128 + 16 * cg + (kp & 1) * 8;
        for (int i = 0; i < 4; i++) { part[sg][o + i] = h0[i]; part[sg][o + 4 + i] = h1[i]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long acc = 0;                                            // thread: head g, column dcol: the 8 simdgroups summed
    for (int q = 0; q < 8; q++) acc += part[q][tid];
    const long l0 = tg_sum<256>(lsum0, red, sg, ln);
    const long l1 = tg_sum<256>(lsum1, red, sg, ln);
    Ap[((r * NJ + j) * C + c) * 256 + tid] = acc;
    if (tid == 0) { Lp[((r * NJ + j) * C + c) * 2] = l0; Lp[((r * NJ + j) * C + c) * 2 + 1] = l1; }
}

kernel void attn_s2x(   // timing only: attn_s2 without the P . V loop
device const long* Q [[buffer(0)]], device const char* Vc [[buffer(1)]], device const int* S [[buffer(2)]],
                    device const long* Mp [[buffer(3)]], device long* Ap [[buffer(4)]], device long* Lp [[buffer(5)]],
                    device const long* rslot [[buffer(6)]], device const long* rpos [[buffer(7)]], device const long* prm [[buffer(8)]],
                    device const uchar* Mvc [[buffer(9)]],
                    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup int q[256];
    threadgroup ushort P[2][1024];
    threadgroup long4 part[256];
    threadgroup long red[8];
    const long C = prm[7], chunk = prm[8];
    const long RR = prm[14];                               // prm[13]: launch order with the row fastest (a slot's rows adjacent)
    const long r = prm[13] ? (long)(gid % RR) : gid / (NJ * C), j = prm[13] ? (long)((gid / RR) % NJ) : (gid / C) % NJ;
    const long c = prm[13] ? (long)(gid / (NJ * RR)) : gid % C;
    const long SH = prm[0], nslot = prm[1], ring = prm[2];
    const long b = rslot[r], p = rpos[r];
    const long n = ring ? nslot : lmin(p + 1, nslot);
    const long kb = c * chunk, ke = lmin(n, kb + chunk);
    const int NEG = -2147483647 - 1;
    long sh0, sh1;
    load_q2(Q, r, j, tid, q, red, sg, ln, prm[6], SH, sh0, sh1);
    long M0 = -(1L << 62), M1 = -(1L << 62);
    for (long cc = 0; cc < C; cc++) { M0 = lmax(M0, Mp[((r * NJ + j) * C + cc) * 2]); M1 = lmax(M1, Mp[((r * NJ + j) * C + cc) * 2 + 1]); }
    const bool v4l = prm[12] != 0;
    device const char* V = Vc + (b * NKV + KVJ(j)) * nslot * (v4l ? 64 : 128);
    device const uchar* MV = Mvc + (b * NKV + KVJ(j)) * nslot * 4;
    device const int* Sr = S + (r * NJ + j) * 2 * nslot;
    long lsum0 = 0, lsum1 = 0;
    long4 acc4 = long4(0);
    const int g = tid >> 7, dcol = tid & 127;
    const int pg = tid >> 7, cq = (tid >> 2) & 31, kq = tid & 3;
    for (long k0 = kb; k0 < ke; k0 += 1024) {
        const long nb = lmin(1024L, ke - k0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (long k = tid; k < nb; k += 256) {
            for (int gg = 0; gg < 2; gg++) {
                const int sv = Sr[gg * nslot + k0 + k];
                int p_ = 0;
                if (sv != NEG) {
                    const long shg = gg ? sh1 : sh0, df = (gg ? M1 : M0) - (long)sv;
                    const long dd = shg >= 0 ? (df >> shg) : (df << (-shg));
                    const int e = (int)lmin(dd >> 6, 1L << 20), f = (int)(dd & 63);
                    const int y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6);
                    p_ = min(y >> 3, 4095) >> min(e, 31);
                }
                P[gg][k] = (ushort)p_;
                if (gg) lsum1 += p_; else lsum0 += p_;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int4 a4 = int4(0);                                   // thread: head pg, columns 4 cq .. 4 cq + 3, keys k = kq mod 4
        a4 += int4((int)P[pg][kq]);
        acc4 += long4(a4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    part[tid] = acc4;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long acc = 0;                                            // thread: head g, column dcol: the four key phases summed
    for (int q = 0; q < 4; q++) acc += part[g * 128 + (dcol >> 2) * 4 + q][dcol & 3];
    const long l0 = tg_sum<256>(lsum0, red, sg, ln);
    const long l1 = tg_sum<256>(lsum1, red, sg, ln);
    Ap[((r * NJ + j) * C + c) * 256 + tid] = acc;
    if (tid == 0) { Lp[((r * NJ + j) * C + c) * 2] = l0; Lp[((r * NJ + j) * C + c) * 2 + 1] = l1; }
}

kernel void attn_s2m(device const long* Q [[buffer(0)]], device const char* Vc [[buffer(1)]], device const int* S [[buffer(2)]],
                    device const long* Mp [[buffer(3)]], device long* Ap [[buffer(4)]], device long* Lp [[buffer(5)]],
                    device const long* rslot [[buffer(6)]], device const long* rpos [[buffer(7)]], device const long* prm [[buffer(8)]],
                    device const uchar* Mvc [[buffer(9)]],
                    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup int q[256];
    threadgroup ushort P[2][1024];
    threadgroup long red[8];
    threadgroup float Vs[16 * 128];                        // 16 keys of V (int8 values as float)
    threadgroup float Ah[8 * 16], Al[8 * 16];              // P high / low 6 bits, rows 0, 1 (heads), rows 2..7 zero
    threadgroup float Ot[2][8 * 128];                      // tile results (high, low)
    const long C = prm[7], chunk = prm[8];
    const long RR = prm[14];                               // prm[13]: launch order with the row fastest (a slot's rows adjacent)
    const long r = prm[13] ? (long)(gid % RR) : gid / (NJ * C), j = prm[13] ? (long)((gid / RR) % NJ) : (gid / C) % NJ;
    const long c = prm[13] ? (long)(gid / (NJ * RR)) : gid % C;
    const long SH = prm[0], nslot = prm[1], ring = prm[2];
    const long b = rslot[r], p = rpos[r];
    const long n = ring ? nslot : lmin(p + 1, nslot);
    const long kb = c * chunk, ke = lmin(n, kb + chunk);
    const int NEG = -2147483647 - 1;
    long sh0, sh1;
    load_q2(Q, r, j, tid, q, red, sg, ln, prm[6], SH, sh0, sh1);
    long M0 = -(1L << 62), M1 = -(1L << 62);
    for (long cc = 0; cc < C; cc++) { M0 = lmax(M0, Mp[((r * NJ + j) * C + cc) * 2]); M1 = lmax(M1, Mp[((r * NJ + j) * C + cc) * 2 + 1]); }
    const bool v4l = prm[12] != 0;
    device const char* V = Vc + (b * NKV + KVJ(j)) * nslot * (v4l ? 64 : 128);
    device const uchar* MV = Mvc + (b * NKV + KVJ(j)) * nslot * 4;
    device const int* Sr = S + (r * NJ + j) * 2 * nslot;
    long lsum0 = 0, lsum1 = 0;
    long acc = 0;                                          // thread: head g, column dcol
    const int g = tid >> 7, dcol = tid & 127;
    const int pg = tid >> 7, cq = (tid >> 2) & 31, kq = tid & 3;
    for (long k0 = kb; k0 < ke; k0 += 1024) {
        const long nb = lmin(1024L, ke - k0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (long k = tid; k < nb; k += 256) {
            for (int gg = 0; gg < 2; gg++) {
                const int sv = Sr[gg * nslot + k0 + k];
                int p_ = 0;
                if (sv != NEG) {
                    const long shg = gg ? sh1 : sh0, df = (gg ? M1 : M0) - (long)sv;
                    const long dd = shg >= 0 ? (df >> shg) : (df << (-shg));
                    const int e = (int)lmin(dd >> 6, 1L << 20), f = (int)(dd & 63);
                    const int y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6);
                    p_ = min(y >> 3, 4095) >> min(e, 31);
                }
                P[gg][k] = (ushort)p_;
                if (gg) lsum1 += p_; else lsum0 += p_;
            }
        }
        // P . V on the matrix units: P = 64 Ph + Pl (6 bits each), fp32 tiles of integer values; per chunk of <= 1024 keys
        // |sum| <= 63 * 127 * 1024 < 2^24: exact. simdgroup sg owns columns 16 sg .. 16 sg + 15 (two 8x8 tiles).
        simdgroup_float8x8 ch0 = simdgroup_float8x8(0), ch1 = simdgroup_float8x8(0), cl0 = simdgroup_float8x8(0), cl1 = simdgroup_float8x8(0);
        for (long s0 = 0; s0 < nb; s0 += 16) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = (int)tid; i < 16 * 32; i += 256) {
                const int kr = i >> 5, c4 = i & 31;
                const long k = s0 + kr;
                const char4 v = k < nb ? *(device const char4*)(V + (k0 + k) * 128 + 4 * c4) : char4(0);
                Vs[kr * 128 + 4 * c4] = (float)v.x; Vs[kr * 128 + 4 * c4 + 1] = (float)v.y;
                Vs[kr * 128 + 4 * c4 + 2] = (float)v.z; Vs[kr * 128 + 4 * c4 + 3] = (float)v.w;
            }
            if (tid < 128) {
                const int row = (int)tid >> 4, col = (int)tid & 15;
                const long k = s0 + col;
                const int pv = (row < 2 && k < nb) ? (int)P[row][k] : 0;
                Ah[row * 16 + col] = (float)(pv >> 6); Al[row * 16 + col] = (float)(pv & 63);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int kk = 0; kk < 16; kk += 8) {
                simdgroup_float8x8 ah, al, b0, b1;
                simdgroup_load(ah, Ah + kk, 16); simdgroup_load(al, Al + kk, 16);
                simdgroup_load(b0, Vs + kk * 128 + sg * 16, 128); simdgroup_load(b1, Vs + kk * 128 + sg * 16 + 8, 128);
                simdgroup_multiply_accumulate(ch0, ah, b0, ch0); simdgroup_multiply_accumulate(ch1, ah, b1, ch1);
                simdgroup_multiply_accumulate(cl0, al, b0, cl0); simdgroup_multiply_accumulate(cl1, al, b1, cl1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(ch0, Ot[0] + sg * 16, 128); simdgroup_store(ch1, Ot[0] + sg * 16 + 8, 128);
        simdgroup_store(cl0, Ot[1] + sg * 16, 128); simdgroup_store(cl1, Ot[1] + sg * 16 + 8, 128);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc += (long)Ot[0][g * 128 + dcol] * 64 + (long)Ot[1][g * 128 + dcol];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long l0 = tg_sum<256>(lsum0, red, sg, ln);
    const long l1 = tg_sum<256>(lsum1, red, sg, ln);
    Ap[((r * NJ + j) * C + c) * 256 + tid] = acc;
    if (tid == 0) { Lp[((r * NJ + j) * C + c) * 2] = l0; Lp[((r * NJ + j) * C + c) * 2 + 1] = l1; }
}

// ---- grouped split-K attention: the E verify rows of one slot (rows g0[g] .. g0[g] + gn[g] - 1, consecutive positions)
// share one threadgroup per (group, KV head, block), so each K / V row of the block is read once for all of them. Same
// integers as attn_s1 / attn_s2 per row (keys out of a row's view get S = NEG, P = 0). Writes S, Mp (s1g) and Ap, Lp (s2g)
// per row as attn_s1 / attn_s2: attn_s3 is unchanged. prm as the split kernels; [14] = number of groups.
inline int p_of(long Mx, int sv, long shg) {
    // integer exp weight of score sv against the row max Mx (attn_s2's formula). Fast path in 32 bits when shg >= 0:
    // sv is a visible score, so Mx >= sv and Mx - sv < 2^32 fits a uint; the same integers as the 64-bit form.
    int e, f;
    if (shg >= 0) {
        const uint df = (uint)(int)Mx - (uint)sv;
        const uint dd = shg >= 32 ? 0u : (df >> (uint)shg);
        e = (int)min(dd >> 6, 1u << 20); f = (int)(dd & 63u);
    } else {
        const long df = Mx - (long)sv, dd = df << (-shg);
        e = (int)lmin(dd >> 6, 1L << 20); f = (int)(dd & 63);
    }
    const int y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6);
    return min(y >> 3, 4095) >> min(e, 31);
}

kernel void attn_s1g_1(device const long* Q [[buffer(0)]], device const char* Kc [[buffer(1)]], device int* S [[buffer(2)]],
                     device long* Mp [[buffer(3)]], device const int* kpos [[buffer(4)]], device const long* rslot [[buffer(5)]],
                     device const long* rpos [[buffer(6)]], device const long* prm [[buffer(7)]],
                     device const uchar* Mc [[buffer(8)]], device const uchar* Ec [[buffer(9)]],
                     device const long* g0 [[buffer(10)]], device const long* gn [[buffer(11)]],
                     uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup int q[1][256];
    threadgroup long red[8];
    const long C = prm[7], chunk = prm[8], GG = prm[14];
    const long g = prm[13] ? (long)(gid % GG) : gid / (NJ * C), j = prm[13] ? (long)((gid / GG) % NJ) : (gid / C) % NJ;
    const long c = prm[13] ? (long)(gid / (NJ * GG)) : gid % C;
    const long SH = prm[0], nslot = prm[1], ring = prm[2], W = prm[3], sinks = prm[4], win = prm[5];
    const long Wj = prm[15] ? prm[16 + j] : W;   // per-KV-head windows (intv3_ref item 8): KV head j = this pair of q heads
    const long r0 = g0[g], nr = gn[g];
    const long b = rslot[r0];
    const bool GF32 = (prm[12] & 2) != 0;                  // fp32-FMA scores
    long pp[1];
    for (int t = 0; t < 1; t++) {
        pp[t] = t < nr ? rpos[r0 + t] : -1;
        if (t < nr) { long a0, a1; load_q2(Q, r0 + t, j, tid, &q[t][0], red, sg, ln, prm[6], SH, a0, a1); }
    }
    long pmx = pp[0];
    for (int t = 1; t < 1; t++) pmx = lmax(pmx, pp[t]);
    const long n = ring ? nslot : lmin(pmx + 1, nslot);
    const long k0 = c * chunk, k1 = lmin(n, k0 + chunk);
    const int NEG = -2147483647 - 1;
    const bool k4l = prm[9] == 1 || prm[9] == 2;
    device const char* K = Kc + (b * NKV + KVJ(j)) * nslot * 128;
    device const uchar* K4 = (device const uchar*)Kc + (b * NKV + KVJ(j)) * nslot * 64;
    device const uchar* M4 = Mc + (b * NKV + KVJ(j)) * nslot * 4;
    device const uchar* E4 = Ec + (b * NKV + KVJ(j)) * nslot;
    device const int* kp = kpos + b * nslot;
    int m[1][2];
    for (int t = 0; t < 1; t++) { m[t][0] = NEG; m[t][1] = NEG; }
    for (long k = k0 + tid; k < k1; k += 256) {
        const long kk = kp[k];
        bool vis[1];
        for (int t = 0; t < 1; t++) vis[t] = t < nr && kk >= 0 && kk <= pp[t] && (!win || kk >= pp[t] - Wj + 1 || kk < sinks);
        int a[1][2];
        for (int t = 0; t < 1; t++) { a[t][0] = 0; a[t][1] = 0; }
        if (k4l) {
            for (int t = 0; t < 1; t++) if (vis[t]) k4_score(K4 + k * 64, M4 + k * 4, E4[k], &q[t][0], a[t][0], a[t][1]);
        } else {
            device const char4* kr = (device const char4*)(K + k * 128);
            if (GF32) {                                    // fp32 FMAs: |sum| <= 127 * 127 * 128 < 2^24, exact
                float fa[1][2];
                for (int t = 0; t < 1; t++) { fa[t][0] = 0.0f; fa[t][1] = 0.0f; }
                for (int dd = 0; dd < 32; dd++) {
                    const float4 kv = float4(kr[dd]);
                    for (int t = 0; t < 1; t++) {
                        threadgroup const int4* q4 = (threadgroup const int4*)&q[t][0];
                        fa[t][0] += dot(float4(q4[dd]), kv); fa[t][1] += dot(float4(q4[32 + dd]), kv);
                    }
                }
                for (int t = 0; t < 1; t++) { a[t][0] = (int)fa[t][0]; a[t][1] = (int)fa[t][1]; }
            } else
            for (int dd = 0; dd < 32; dd++) {
                const int4 kv = int4(kr[dd]);
                for (int t = 0; t < 1; t++) {                // all rows of the group
                    threadgroup const int* qt = &q[t][0];
                    a[t][0] += qt[4 * dd] * kv.x + qt[4 * dd + 1] * kv.y + qt[4 * dd + 2] * kv.z + qt[4 * dd + 3] * kv.w;
                    a[t][1] += qt[128 + 4 * dd] * kv.x + qt[129 + 4 * dd] * kv.y + qt[130 + 4 * dd] * kv.z + qt[131 + 4 * dd] * kv.w;
                }
            }
        }
        for (int t = 0; t < 1; t++) {
            const int s0 = vis[t] ? a[t][0] : NEG, s1 = vis[t] ? a[t][1] : NEG;
            if (vis[t]) { m[t][0] = max(m[t][0], s0); m[t][1] = max(m[t][1], s1); }
            if (t < nr) { device int* Sr = S + ((r0 + t) * NJ + j) * 2 * nslot; Sr[k] = s0; Sr[nslot + k] = s1; }
        }
    }
    for (int t = 0; t < 1; t++) {
        const long M0 = tg_max<256>((long)m[t][0], red, sg, ln);
        const long M1 = tg_max<256>((long)m[t][1], red, sg, ln);
        if (tid == 0 && t < nr) { Mp[(((r0 + t) * NJ + j) * C + c) * 2] = M0; Mp[(((r0 + t) * NJ + j) * C + c) * 2 + 1] = M1; }
    }
}

kernel void attn_s2g_1(device const long* Q [[buffer(0)]], device const char* Vc [[buffer(1)]], device const int* S [[buffer(2)]],
                     device const long* Mp [[buffer(3)]], device long* Ap [[buffer(4)]], device long* Lp [[buffer(5)]],
                     device const long* rslot [[buffer(6)]], device const long* rpos [[buffer(7)]], device const long* prm [[buffer(8)]],
                     device const long* g0 [[buffer(9)]], device const long* gn [[buffer(10)]],
                     uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup int qs[256];
    threadgroup ushort P[2][256];
    threadgroup int part[4][1024];
    threadgroup long red[8];
    const long C = prm[7], chunk = prm[8], GG = prm[14];
    const long g = prm[13] ? (long)(gid % GG) : gid / (NJ * C), j = prm[13] ? (long)((gid / GG) % NJ) : (gid / C) % NJ;
    const long c = prm[13] ? (long)(gid / (NJ * GG)) : gid % C;
    const long SH = prm[0], nslot = prm[1], ring = prm[2];
    const long r0 = g0[g], nr = gn[g];
    const long b = rslot[r0];
    const bool P32 = (prm[12] & 1) != 0, GF32 = (prm[12] & 2) != 0;   // 32-bit P (p_of); fp32-FMA P.V
    const bool SPK = (prm[12] & 4) != 0;               // P.V over the pass's keys with a nonzero P only (exact: zero terms dropped)
    threadgroup ushort kl[256];
    threadgroup uint kc[8];
    long sh[1][2], M[1][2], pmx = -1;
    for (int t = 0; t < 1; t++) {
        sh[t][0] = sh[t][1] = 0; M[t][0] = M[t][1] = -(1L << 62);
        if (t >= nr) continue;
        load_q2(Q, r0 + t, j, tid, qs, red, sg, ln, prm[6], SH, sh[t][0], sh[t][1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pmx = lmax(pmx, rpos[r0 + t]);
        for (long cc = 0; cc < C; cc++) {
            M[t][0] = lmax(M[t][0], Mp[(((r0 + t) * NJ + j) * C + cc) * 2]);
            M[t][1] = lmax(M[t][1], Mp[(((r0 + t) * NJ + j) * C + cc) * 2 + 1]);
        }
    }
    const long n = ring ? nslot : lmin(pmx + 1, nslot);
    const long kb = c * chunk, ke = lmin(n, kb + chunk);
    const int NEG = -2147483647 - 1;
    device const char* V = Vc + (b * NKV + KVJ(j)) * nslot * 128;
    long lsum[2];
    for (int h = 0; h < 2; h++) lsum[h] = 0;
    int4 a[2], a2[2];
    for (int h = 0; h < 2; h++) { a[h] = int4(0); a2[h] = int4(0); }
    const int np = 2 * (int)nr;
    for (long k0 = kb; k0 < ke; k0 += 256) {
        const long nb = lmin(256L, ke - k0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool alv = false;
        if ((long)tid < nb) {
            for (int h = 0; h < 2; h++) {                    // all (row, head) pairs of the group
                const int t = h >> 1, hd = h & 1;
                const int sv = h < np ? S[((r0 + t) * NJ + j) * 2 * nslot + hd * nslot + k0 + tid] : NEG;
                int p_ = 0;
                if (sv != NEG) p_ = P32 ? p_of(M[t][hd], sv, sh[t][hd]) : 0;
                if (sv != NEG && !P32) {
                    const long shg = sh[t][hd], df = M[t][hd] - (long)sv;
                    const long dd = shg >= 0 ? (df >> shg) : (df << (-shg));
                    const int e = (int)lmin(dd >> 6, 1L << 20), f = (int)(dd & 63);
                    const int y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6);
                    p_ = min(y >> 3, 4095) >> min(e, 31);
                }
                P[h][tid] = (ushort)p_;
                lsum[h] += p_;
                alv = alv || p_ != 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        long kt = nb;                                      // keys in the P.V loop: all, or the compacted list kl[0 .. kt)
        if (SPK) {
            const uint pre = simd_prefix_exclusive_sum((uint)alv), tot = simd_sum((uint)alv);
            if (ln == 0) kc[sg] = tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint off = 0, all = 0;
            for (uint u = 0; u < 8; u++) { off += u < sg ? kc[u] : 0u; all += kc[u]; }
            if (alv) kl[off + pre] = (ushort)tid;
            kt = (long)all;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // lane ln = 16 kh + cg: columns 8 cg .. 8 cg + 7 (8-byte loads; 16 lanes read one V row), keys k = 2 sg + kh mod 16.
        // int32: grouped blocks are <= 8192 keys, so <= 512 keys per lane: |sum| <= 512 * 4095 * 127 < 2^28
        if (GF32) {                                        // fp32 FMAs, flushed to int every pass: <= 16 keys per lane, 16 * 4095 * 127 < 2^24
            float4 f[2], f2[2];
            for (int h = 0; h < 2; h++) { f[h] = float4(0); f2[h] = float4(0); }
            for (long k = 2 * sg + (ln >> 4); k < nb; k += 16) {
                const uint2 w = *(device const uint2*)(V + (k0 + k) * 128 + 8 * (ln & 15));
                const float4 v0 = float4(as_type<char4>(w.x)), v1 = float4(as_type<char4>(w.y));
                for (int h = 0; h < 2; h++) { const float ph = (float)P[h][k]; f[h] += ph * v0; f2[h] += ph * v1; }
            }
            for (int h = 0; h < 2; h++) { a[h] += int4(f[h]); a2[h] += int4(f2[h]); }
        } else {
        for (long i = 2 * sg + (ln >> 4); i < kt; i += 16) {
            const long k = SPK ? (long)kl[i] : i;
            const uint2 w = *(device const uint2*)(V + (k0 + k) * 128 + 8 * (ln & 15));
            const int4 v0 = int4(as_type<char4>(w.x)), v1 = int4(as_type<char4>(w.y));
            for (int h = 0; h < 2; h++) { const int ph = (int)P[h][k]; a[h] += ph * v0; a2[h] += ph * v1; }
        }
        }
    }
    for (int h = 0; h < 2; h++) {                        // add the two key halves of the simdgroup
        a[h] += simd_shuffle_xor(a[h], 16); a2[h] += simd_shuffle_xor(a2[h], 16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int cb = 8 * (int)(ln & 15);
    if (sg < 4 && ln < 16) for (int h = 0; h < 2; h++) { *(threadgroup int4*)&part[sg][h * 128 + cb] = a[h]; *(threadgroup int4*)&part[sg][h * 128 + cb + 4] = a2[h]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= 4 && ln < 16) for (int h = 0; h < 2; h++) { *(threadgroup int4*)&part[sg - 4][h * 128 + cb] += a[h]; *(threadgroup int4*)&part[sg - 4][h * 128 + cb + 4] += a2[h]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int o = (int)tid; o < np * 128; o += 256) {
        const long acc = (long)part[0][o] + (long)part[1][o] + (long)part[2][o] + (long)part[3][o];
        const int t = o >> 8, rem = o & 255;                    // o = (2 t + head) * 128 + col = 256 t + rem
        Ap[(((r0 + t) * NJ + j) * C + c) * 256 + rem] = acc;
    }
    for (int h = 0; h < 2; h++) {
        const long l = tg_sum<256>(lsum[h], red, sg, ln);
        if (tid == 0 && h < np) Lp[(((r0 + (h >> 1)) * NJ + j) * C + c) * 2 + (h & 1)] = l;
    }
}

kernel void attn_s1g_2(device const long* Q [[buffer(0)]], device const char* Kc [[buffer(1)]], device int* S [[buffer(2)]],
                     device long* Mp [[buffer(3)]], device const int* kpos [[buffer(4)]], device const long* rslot [[buffer(5)]],
                     device const long* rpos [[buffer(6)]], device const long* prm [[buffer(7)]],
                     device const uchar* Mc [[buffer(8)]], device const uchar* Ec [[buffer(9)]],
                     device const long* g0 [[buffer(10)]], device const long* gn [[buffer(11)]],
                     uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup int q[2][256];
    threadgroup long red[8];
    const long C = prm[7], chunk = prm[8], GG = prm[14];
    const long g = prm[13] ? (long)(gid % GG) : gid / (NJ * C), j = prm[13] ? (long)((gid / GG) % NJ) : (gid / C) % NJ;
    const long c = prm[13] ? (long)(gid / (NJ * GG)) : gid % C;
    const long SH = prm[0], nslot = prm[1], ring = prm[2], W = prm[3], sinks = prm[4], win = prm[5];
    const long Wj = prm[15] ? prm[16 + j] : W;   // per-KV-head windows (intv3_ref item 8): KV head j = this pair of q heads
    const long r0 = g0[g], nr = gn[g];
    const long b = rslot[r0];
    const bool GF32 = (prm[12] & 2) != 0;                  // fp32-FMA scores
    long pp[2];
    for (int t = 0; t < 2; t++) {
        pp[t] = t < nr ? rpos[r0 + t] : -1;
        if (t < nr) { long a0, a1; load_q2(Q, r0 + t, j, tid, &q[t][0], red, sg, ln, prm[6], SH, a0, a1); }
    }
    long pmx = pp[0];
    for (int t = 1; t < 2; t++) pmx = lmax(pmx, pp[t]);
    const long n = ring ? nslot : lmin(pmx + 1, nslot);
    const long k0 = c * chunk, k1 = lmin(n, k0 + chunk);
    const int NEG = -2147483647 - 1;
    const bool k4l = prm[9] == 1 || prm[9] == 2;
    device const char* K = Kc + (b * NKV + KVJ(j)) * nslot * 128;
    device const uchar* K4 = (device const uchar*)Kc + (b * NKV + KVJ(j)) * nslot * 64;
    device const uchar* M4 = Mc + (b * NKV + KVJ(j)) * nslot * 4;
    device const uchar* E4 = Ec + (b * NKV + KVJ(j)) * nslot;
    device const int* kp = kpos + b * nslot;
    int m[2][2];
    for (int t = 0; t < 2; t++) { m[t][0] = NEG; m[t][1] = NEG; }
    for (long k = k0 + tid; k < k1; k += 256) {
        const long kk = kp[k];
        bool vis[2];
        for (int t = 0; t < 2; t++) vis[t] = t < nr && kk >= 0 && kk <= pp[t] && (!win || kk >= pp[t] - Wj + 1 || kk < sinks);
        int a[2][2];
        for (int t = 0; t < 2; t++) { a[t][0] = 0; a[t][1] = 0; }
        if (k4l) {
            for (int t = 0; t < 2; t++) if (vis[t]) k4_score(K4 + k * 64, M4 + k * 4, E4[k], &q[t][0], a[t][0], a[t][1]);
        } else {
            device const char4* kr = (device const char4*)(K + k * 128);
            if (GF32) {                                    // fp32 FMAs: |sum| <= 127 * 127 * 128 < 2^24, exact
                float fa[2][2];
                for (int t = 0; t < 2; t++) { fa[t][0] = 0.0f; fa[t][1] = 0.0f; }
                for (int dd = 0; dd < 32; dd++) {
                    const float4 kv = float4(kr[dd]);
                    for (int t = 0; t < 2; t++) {
                        threadgroup const int4* q4 = (threadgroup const int4*)&q[t][0];
                        fa[t][0] += dot(float4(q4[dd]), kv); fa[t][1] += dot(float4(q4[32 + dd]), kv);
                    }
                }
                for (int t = 0; t < 2; t++) { a[t][0] = (int)fa[t][0]; a[t][1] = (int)fa[t][1]; }
            } else
            for (int dd = 0; dd < 32; dd++) {
                const int4 kv = int4(kr[dd]);
                for (int t = 0; t < 2; t++) {                // all rows of the group
                    threadgroup const int* qt = &q[t][0];
                    a[t][0] += qt[4 * dd] * kv.x + qt[4 * dd + 1] * kv.y + qt[4 * dd + 2] * kv.z + qt[4 * dd + 3] * kv.w;
                    a[t][1] += qt[128 + 4 * dd] * kv.x + qt[129 + 4 * dd] * kv.y + qt[130 + 4 * dd] * kv.z + qt[131 + 4 * dd] * kv.w;
                }
            }
        }
        for (int t = 0; t < 2; t++) {
            const int s0 = vis[t] ? a[t][0] : NEG, s1 = vis[t] ? a[t][1] : NEG;
            if (vis[t]) { m[t][0] = max(m[t][0], s0); m[t][1] = max(m[t][1], s1); }
            if (t < nr) { device int* Sr = S + ((r0 + t) * NJ + j) * 2 * nslot; Sr[k] = s0; Sr[nslot + k] = s1; }
        }
    }
    for (int t = 0; t < 2; t++) {
        const long M0 = tg_max<256>((long)m[t][0], red, sg, ln);
        const long M1 = tg_max<256>((long)m[t][1], red, sg, ln);
        if (tid == 0 && t < nr) { Mp[(((r0 + t) * NJ + j) * C + c) * 2] = M0; Mp[(((r0 + t) * NJ + j) * C + c) * 2 + 1] = M1; }
    }
}

kernel void attn_s2g_2(device const long* Q [[buffer(0)]], device const char* Vc [[buffer(1)]], device const int* S [[buffer(2)]],
                     device const long* Mp [[buffer(3)]], device long* Ap [[buffer(4)]], device long* Lp [[buffer(5)]],
                     device const long* rslot [[buffer(6)]], device const long* rpos [[buffer(7)]], device const long* prm [[buffer(8)]],
                     device const long* g0 [[buffer(9)]], device const long* gn [[buffer(10)]],
                     uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup int qs[256];
    threadgroup ushort P[4][256];
    threadgroup int part[4][1024];
    threadgroup long red[8];
    const long C = prm[7], chunk = prm[8], GG = prm[14];
    const long g = prm[13] ? (long)(gid % GG) : gid / (NJ * C), j = prm[13] ? (long)((gid / GG) % NJ) : (gid / C) % NJ;
    const long c = prm[13] ? (long)(gid / (NJ * GG)) : gid % C;
    const long SH = prm[0], nslot = prm[1], ring = prm[2];
    const long r0 = g0[g], nr = gn[g];
    const long b = rslot[r0];
    const bool P32 = (prm[12] & 1) != 0, GF32 = (prm[12] & 2) != 0;   // 32-bit P (p_of); fp32-FMA P.V
    const bool SPK = (prm[12] & 4) != 0;               // P.V over the pass's keys with a nonzero P only (exact: zero terms dropped)
    threadgroup ushort kl[256];
    threadgroup uint kc[8];
    long sh[2][2], M[2][2], pmx = -1;
    for (int t = 0; t < 2; t++) {
        sh[t][0] = sh[t][1] = 0; M[t][0] = M[t][1] = -(1L << 62);
        if (t >= nr) continue;
        load_q2(Q, r0 + t, j, tid, qs, red, sg, ln, prm[6], SH, sh[t][0], sh[t][1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pmx = lmax(pmx, rpos[r0 + t]);
        for (long cc = 0; cc < C; cc++) {
            M[t][0] = lmax(M[t][0], Mp[(((r0 + t) * NJ + j) * C + cc) * 2]);
            M[t][1] = lmax(M[t][1], Mp[(((r0 + t) * NJ + j) * C + cc) * 2 + 1]);
        }
    }
    const long n = ring ? nslot : lmin(pmx + 1, nslot);
    const long kb = c * chunk, ke = lmin(n, kb + chunk);
    const int NEG = -2147483647 - 1;
    device const char* V = Vc + (b * NKV + KVJ(j)) * nslot * 128;
    long lsum[4];
    for (int h = 0; h < 4; h++) lsum[h] = 0;
    int4 a[4], a2[4];
    for (int h = 0; h < 4; h++) { a[h] = int4(0); a2[h] = int4(0); }
    const int np = 2 * (int)nr;
    for (long k0 = kb; k0 < ke; k0 += 256) {
        const long nb = lmin(256L, ke - k0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool alv = false;
        if ((long)tid < nb) {
            for (int h = 0; h < 4; h++) {                    // all (row, head) pairs of the group
                const int t = h >> 1, hd = h & 1;
                const int sv = h < np ? S[((r0 + t) * NJ + j) * 2 * nslot + hd * nslot + k0 + tid] : NEG;
                int p_ = 0;
                if (sv != NEG) p_ = P32 ? p_of(M[t][hd], sv, sh[t][hd]) : 0;
                if (sv != NEG && !P32) {
                    const long shg = sh[t][hd], df = M[t][hd] - (long)sv;
                    const long dd = shg >= 0 ? (df >> shg) : (df << (-shg));
                    const int e = (int)lmin(dd >> 6, 1L << 20), f = (int)(dd & 63);
                    const int y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6);
                    p_ = min(y >> 3, 4095) >> min(e, 31);
                }
                P[h][tid] = (ushort)p_;
                lsum[h] += p_;
                alv = alv || p_ != 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        long kt = nb;                                      // keys in the P.V loop: all, or the compacted list kl[0 .. kt)
        if (SPK) {
            const uint pre = simd_prefix_exclusive_sum((uint)alv), tot = simd_sum((uint)alv);
            if (ln == 0) kc[sg] = tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint off = 0, all = 0;
            for (uint u = 0; u < 8; u++) { off += u < sg ? kc[u] : 0u; all += kc[u]; }
            if (alv) kl[off + pre] = (ushort)tid;
            kt = (long)all;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // lane ln = 16 kh + cg: columns 8 cg .. 8 cg + 7 (8-byte loads; 16 lanes read one V row), keys k = 2 sg + kh mod 16.
        // int32: grouped blocks are <= 8192 keys, so <= 512 keys per lane: |sum| <= 512 * 4095 * 127 < 2^28
        if (GF32) {                                        // fp32 FMAs, flushed to int every pass: <= 16 keys per lane, 16 * 4095 * 127 < 2^24
            float4 f[4], f2[4];
            for (int h = 0; h < 4; h++) { f[h] = float4(0); f2[h] = float4(0); }
            for (long k = 2 * sg + (ln >> 4); k < nb; k += 16) {
                const uint2 w = *(device const uint2*)(V + (k0 + k) * 128 + 8 * (ln & 15));
                const float4 v0 = float4(as_type<char4>(w.x)), v1 = float4(as_type<char4>(w.y));
                for (int h = 0; h < 4; h++) { const float ph = (float)P[h][k]; f[h] += ph * v0; f2[h] += ph * v1; }
            }
            for (int h = 0; h < 4; h++) { a[h] += int4(f[h]); a2[h] += int4(f2[h]); }
        } else {
        for (long i = 2 * sg + (ln >> 4); i < kt; i += 16) {
            const long k = SPK ? (long)kl[i] : i;
            const uint2 w = *(device const uint2*)(V + (k0 + k) * 128 + 8 * (ln & 15));
            const int4 v0 = int4(as_type<char4>(w.x)), v1 = int4(as_type<char4>(w.y));
            for (int h = 0; h < 4; h++) { const int ph = (int)P[h][k]; a[h] += ph * v0; a2[h] += ph * v1; }
        }
        }
    }
    for (int h = 0; h < 4; h++) {                        // add the two key halves of the simdgroup
        a[h] += simd_shuffle_xor(a[h], 16); a2[h] += simd_shuffle_xor(a2[h], 16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int cb = 8 * (int)(ln & 15);
    if (sg < 4 && ln < 16) for (int h = 0; h < 4; h++) { *(threadgroup int4*)&part[sg][h * 128 + cb] = a[h]; *(threadgroup int4*)&part[sg][h * 128 + cb + 4] = a2[h]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= 4 && ln < 16) for (int h = 0; h < 4; h++) { *(threadgroup int4*)&part[sg - 4][h * 128 + cb] += a[h]; *(threadgroup int4*)&part[sg - 4][h * 128 + cb + 4] += a2[h]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int o = (int)tid; o < np * 128; o += 256) {
        const long acc = (long)part[0][o] + (long)part[1][o] + (long)part[2][o] + (long)part[3][o];
        const int t = o >> 8, rem = o & 255;                    // o = (2 t + head) * 128 + col = 256 t + rem
        Ap[(((r0 + t) * NJ + j) * C + c) * 256 + rem] = acc;
    }
    for (int h = 0; h < 4; h++) {
        const long l = tg_sum<256>(lsum[h], red, sg, ln);
        if (tid == 0 && h < np) Lp[(((r0 + (h >> 1)) * NJ + j) * C + c) * 2 + (h & 1)] = l;
    }
}

kernel void attn_s1g_3(device const long* Q [[buffer(0)]], device const char* Kc [[buffer(1)]], device int* S [[buffer(2)]],
                     device long* Mp [[buffer(3)]], device const int* kpos [[buffer(4)]], device const long* rslot [[buffer(5)]],
                     device const long* rpos [[buffer(6)]], device const long* prm [[buffer(7)]],
                     device const uchar* Mc [[buffer(8)]], device const uchar* Ec [[buffer(9)]],
                     device const long* g0 [[buffer(10)]], device const long* gn [[buffer(11)]],
                     uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup int q[3][256];
    threadgroup long red[8];
    const long C = prm[7], chunk = prm[8], GG = prm[14];
    const long g = prm[13] ? (long)(gid % GG) : gid / (NJ * C), j = prm[13] ? (long)((gid / GG) % NJ) : (gid / C) % NJ;
    const long c = prm[13] ? (long)(gid / (NJ * GG)) : gid % C;
    const long SH = prm[0], nslot = prm[1], ring = prm[2], W = prm[3], sinks = prm[4], win = prm[5];
    const long Wj = prm[15] ? prm[16 + j] : W;   // per-KV-head windows (intv3_ref item 8): KV head j = this pair of q heads
    const long r0 = g0[g], nr = gn[g];
    const long b = rslot[r0];
    const bool GF32 = (prm[12] & 2) != 0;                  // fp32-FMA scores
    long pp[3];
    for (int t = 0; t < 3; t++) {
        pp[t] = t < nr ? rpos[r0 + t] : -1;
        if (t < nr) { long a0, a1; load_q2(Q, r0 + t, j, tid, &q[t][0], red, sg, ln, prm[6], SH, a0, a1); }
    }
    long pmx = pp[0];
    for (int t = 1; t < 3; t++) pmx = lmax(pmx, pp[t]);
    const long n = ring ? nslot : lmin(pmx + 1, nslot);
    const long k0 = c * chunk, k1 = lmin(n, k0 + chunk);
    const int NEG = -2147483647 - 1;
    const bool k4l = prm[9] == 1 || prm[9] == 2;
    device const char* K = Kc + (b * NKV + KVJ(j)) * nslot * 128;
    device const uchar* K4 = (device const uchar*)Kc + (b * NKV + KVJ(j)) * nslot * 64;
    device const uchar* M4 = Mc + (b * NKV + KVJ(j)) * nslot * 4;
    device const uchar* E4 = Ec + (b * NKV + KVJ(j)) * nslot;
    device const int* kp = kpos + b * nslot;
    int m[3][2];
    for (int t = 0; t < 3; t++) { m[t][0] = NEG; m[t][1] = NEG; }
    for (long k = k0 + tid; k < k1; k += 256) {
        const long kk = kp[k];
        bool vis[3];
        for (int t = 0; t < 3; t++) vis[t] = t < nr && kk >= 0 && kk <= pp[t] && (!win || kk >= pp[t] - Wj + 1 || kk < sinks);
        int a[3][2];
        for (int t = 0; t < 3; t++) { a[t][0] = 0; a[t][1] = 0; }
        if (k4l) {
            for (int t = 0; t < 3; t++) if (vis[t]) k4_score(K4 + k * 64, M4 + k * 4, E4[k], &q[t][0], a[t][0], a[t][1]);
        } else {
            device const char4* kr = (device const char4*)(K + k * 128);
            if (GF32) {                                    // fp32 FMAs: |sum| <= 127 * 127 * 128 < 2^24, exact
                float fa[3][2];
                for (int t = 0; t < 3; t++) { fa[t][0] = 0.0f; fa[t][1] = 0.0f; }
                for (int dd = 0; dd < 32; dd++) {
                    const float4 kv = float4(kr[dd]);
                    for (int t = 0; t < 3; t++) {
                        threadgroup const int4* q4 = (threadgroup const int4*)&q[t][0];
                        fa[t][0] += dot(float4(q4[dd]), kv); fa[t][1] += dot(float4(q4[32 + dd]), kv);
                    }
                }
                for (int t = 0; t < 3; t++) { a[t][0] = (int)fa[t][0]; a[t][1] = (int)fa[t][1]; }
            } else
            for (int dd = 0; dd < 32; dd++) {
                const int4 kv = int4(kr[dd]);
                for (int t = 0; t < 3; t++) {                // all rows of the group
                    threadgroup const int* qt = &q[t][0];
                    a[t][0] += qt[4 * dd] * kv.x + qt[4 * dd + 1] * kv.y + qt[4 * dd + 2] * kv.z + qt[4 * dd + 3] * kv.w;
                    a[t][1] += qt[128 + 4 * dd] * kv.x + qt[129 + 4 * dd] * kv.y + qt[130 + 4 * dd] * kv.z + qt[131 + 4 * dd] * kv.w;
                }
            }
        }
        for (int t = 0; t < 3; t++) {
            const int s0 = vis[t] ? a[t][0] : NEG, s1 = vis[t] ? a[t][1] : NEG;
            if (vis[t]) { m[t][0] = max(m[t][0], s0); m[t][1] = max(m[t][1], s1); }
            if (t < nr) { device int* Sr = S + ((r0 + t) * NJ + j) * 2 * nslot; Sr[k] = s0; Sr[nslot + k] = s1; }
        }
    }
    for (int t = 0; t < 3; t++) {
        const long M0 = tg_max<256>((long)m[t][0], red, sg, ln);
        const long M1 = tg_max<256>((long)m[t][1], red, sg, ln);
        if (tid == 0 && t < nr) { Mp[(((r0 + t) * NJ + j) * C + c) * 2] = M0; Mp[(((r0 + t) * NJ + j) * C + c) * 2 + 1] = M1; }
    }
}

kernel void attn_s2g_3(device const long* Q [[buffer(0)]], device const char* Vc [[buffer(1)]], device const int* S [[buffer(2)]],
                     device const long* Mp [[buffer(3)]], device long* Ap [[buffer(4)]], device long* Lp [[buffer(5)]],
                     device const long* rslot [[buffer(6)]], device const long* rpos [[buffer(7)]], device const long* prm [[buffer(8)]],
                     device const long* g0 [[buffer(9)]], device const long* gn [[buffer(10)]],
                     uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup int qs[256];
    threadgroup ushort P[6][256];
    threadgroup int part[4][1024];
    threadgroup long red[8];
    const long C = prm[7], chunk = prm[8], GG = prm[14];
    const long g = prm[13] ? (long)(gid % GG) : gid / (NJ * C), j = prm[13] ? (long)((gid / GG) % NJ) : (gid / C) % NJ;
    const long c = prm[13] ? (long)(gid / (NJ * GG)) : gid % C;
    const long SH = prm[0], nslot = prm[1], ring = prm[2];
    const long r0 = g0[g], nr = gn[g];
    const long b = rslot[r0];
    const bool P32 = (prm[12] & 1) != 0, GF32 = (prm[12] & 2) != 0;   // 32-bit P (p_of); fp32-FMA P.V
    const bool SPK = (prm[12] & 4) != 0;               // P.V over the pass's keys with a nonzero P only (exact: zero terms dropped)
    threadgroup ushort kl[256];
    threadgroup uint kc[8];
    long sh[3][2], M[3][2], pmx = -1;
    for (int t = 0; t < 3; t++) {
        sh[t][0] = sh[t][1] = 0; M[t][0] = M[t][1] = -(1L << 62);
        if (t >= nr) continue;
        load_q2(Q, r0 + t, j, tid, qs, red, sg, ln, prm[6], SH, sh[t][0], sh[t][1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pmx = lmax(pmx, rpos[r0 + t]);
        for (long cc = 0; cc < C; cc++) {
            M[t][0] = lmax(M[t][0], Mp[(((r0 + t) * NJ + j) * C + cc) * 2]);
            M[t][1] = lmax(M[t][1], Mp[(((r0 + t) * NJ + j) * C + cc) * 2 + 1]);
        }
    }
    const long n = ring ? nslot : lmin(pmx + 1, nslot);
    const long kb = c * chunk, ke = lmin(n, kb + chunk);
    const int NEG = -2147483647 - 1;
    device const char* V = Vc + (b * NKV + KVJ(j)) * nslot * 128;
    long lsum[6];
    for (int h = 0; h < 6; h++) lsum[h] = 0;
    int4 a[6], a2[6];
    for (int h = 0; h < 6; h++) { a[h] = int4(0); a2[h] = int4(0); }
    const int np = 2 * (int)nr;
    for (long k0 = kb; k0 < ke; k0 += 256) {
        const long nb = lmin(256L, ke - k0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool alv = false;
        if ((long)tid < nb) {
            for (int h = 0; h < 6; h++) {                    // all (row, head) pairs of the group
                const int t = h >> 1, hd = h & 1;
                const int sv = h < np ? S[((r0 + t) * NJ + j) * 2 * nslot + hd * nslot + k0 + tid] : NEG;
                int p_ = 0;
                if (sv != NEG) p_ = P32 ? p_of(M[t][hd], sv, sh[t][hd]) : 0;
                if (sv != NEG && !P32) {
                    const long shg = sh[t][hd], df = M[t][hd] - (long)sv;
                    const long dd = shg >= 0 ? (df >> shg) : (df << (-shg));
                    const int e = (int)lmin(dd >> 6, 1L << 20), f = (int)(dd & 63);
                    const int y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6);
                    p_ = min(y >> 3, 4095) >> min(e, 31);
                }
                P[h][tid] = (ushort)p_;
                lsum[h] += p_;
                alv = alv || p_ != 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        long kt = nb;                                      // keys in the P.V loop: all, or the compacted list kl[0 .. kt)
        if (SPK) {
            const uint pre = simd_prefix_exclusive_sum((uint)alv), tot = simd_sum((uint)alv);
            if (ln == 0) kc[sg] = tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint off = 0, all = 0;
            for (uint u = 0; u < 8; u++) { off += u < sg ? kc[u] : 0u; all += kc[u]; }
            if (alv) kl[off + pre] = (ushort)tid;
            kt = (long)all;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // lane ln = 16 kh + cg: columns 8 cg .. 8 cg + 7 (8-byte loads; 16 lanes read one V row), keys k = 2 sg + kh mod 16.
        // int32: grouped blocks are <= 8192 keys, so <= 512 keys per lane: |sum| <= 512 * 4095 * 127 < 2^28
        if (GF32) {                                        // fp32 FMAs, flushed to int every pass: <= 16 keys per lane, 16 * 4095 * 127 < 2^24
            float4 f[6], f2[6];
            for (int h = 0; h < 6; h++) { f[h] = float4(0); f2[h] = float4(0); }
            for (long k = 2 * sg + (ln >> 4); k < nb; k += 16) {
                const uint2 w = *(device const uint2*)(V + (k0 + k) * 128 + 8 * (ln & 15));
                const float4 v0 = float4(as_type<char4>(w.x)), v1 = float4(as_type<char4>(w.y));
                for (int h = 0; h < 6; h++) { const float ph = (float)P[h][k]; f[h] += ph * v0; f2[h] += ph * v1; }
            }
            for (int h = 0; h < 6; h++) { a[h] += int4(f[h]); a2[h] += int4(f2[h]); }
        } else {
        for (long i = 2 * sg + (ln >> 4); i < kt; i += 16) {
            const long k = SPK ? (long)kl[i] : i;
            const uint2 w = *(device const uint2*)(V + (k0 + k) * 128 + 8 * (ln & 15));
            const int4 v0 = int4(as_type<char4>(w.x)), v1 = int4(as_type<char4>(w.y));
            for (int h = 0; h < 6; h++) { const int ph = (int)P[h][k]; a[h] += ph * v0; a2[h] += ph * v1; }
        }
        }
    }
    for (int h = 0; h < 6; h++) {                        // add the two key halves of the simdgroup
        a[h] += simd_shuffle_xor(a[h], 16); a2[h] += simd_shuffle_xor(a2[h], 16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int cb = 8 * (int)(ln & 15);
    if (sg < 4 && ln < 16) for (int h = 0; h < 6; h++) { *(threadgroup int4*)&part[sg][h * 128 + cb] = a[h]; *(threadgroup int4*)&part[sg][h * 128 + cb + 4] = a2[h]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= 4 && ln < 16) for (int h = 0; h < 6; h++) { *(threadgroup int4*)&part[sg - 4][h * 128 + cb] += a[h]; *(threadgroup int4*)&part[sg - 4][h * 128 + cb + 4] += a2[h]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int o = (int)tid; o < np * 128; o += 256) {
        const long acc = (long)part[0][o] + (long)part[1][o] + (long)part[2][o] + (long)part[3][o];
        const int t = o >> 8, rem = o & 255;                    // o = (2 t + head) * 128 + col = 256 t + rem
        Ap[(((r0 + t) * NJ + j) * C + c) * 256 + rem] = acc;
    }
    for (int h = 0; h < 6; h++) {
        const long l = tg_sum<256>(lsum[h], red, sg, ln);
        if (tid == 0 && h < np) Lp[(((r0 + (h >> 1)) * NJ + j) * C + c) * 2 + (h & 1)] = l;
    }
}

kernel void attn_s1g_4(device const long* Q [[buffer(0)]], device const char* Kc [[buffer(1)]], device int* S [[buffer(2)]],
                     device long* Mp [[buffer(3)]], device const int* kpos [[buffer(4)]], device const long* rslot [[buffer(5)]],
                     device const long* rpos [[buffer(6)]], device const long* prm [[buffer(7)]],
                     device const uchar* Mc [[buffer(8)]], device const uchar* Ec [[buffer(9)]],
                     device const long* g0 [[buffer(10)]], device const long* gn [[buffer(11)]],
                     uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup int q[4][256];
    threadgroup long red[8];
    const long C = prm[7], chunk = prm[8], GG = prm[14];
    const long g = prm[13] ? (long)(gid % GG) : gid / (NJ * C), j = prm[13] ? (long)((gid / GG) % NJ) : (gid / C) % NJ;
    const long c = prm[13] ? (long)(gid / (NJ * GG)) : gid % C;
    const long SH = prm[0], nslot = prm[1], ring = prm[2], W = prm[3], sinks = prm[4], win = prm[5];
    const long Wj = prm[15] ? prm[16 + j] : W;   // per-KV-head windows (intv3_ref item 8): KV head j = this pair of q heads
    const long r0 = g0[g], nr = gn[g];
    const long b = rslot[r0];
    const bool GF32 = (prm[12] & 2) != 0;                  // fp32-FMA scores
    long pp[4];
    for (int t = 0; t < 4; t++) {
        pp[t] = t < nr ? rpos[r0 + t] : -1;
        if (t < nr) { long a0, a1; load_q2(Q, r0 + t, j, tid, &q[t][0], red, sg, ln, prm[6], SH, a0, a1); }
    }
    long pmx = pp[0];
    for (int t = 1; t < 4; t++) pmx = lmax(pmx, pp[t]);
    const long n = ring ? nslot : lmin(pmx + 1, nslot);
    const long k0 = c * chunk, k1 = lmin(n, k0 + chunk);
    const int NEG = -2147483647 - 1;
    const bool k4l = prm[9] == 1 || prm[9] == 2;
    device const char* K = Kc + (b * NKV + KVJ(j)) * nslot * 128;
    device const uchar* K4 = (device const uchar*)Kc + (b * NKV + KVJ(j)) * nslot * 64;
    device const uchar* M4 = Mc + (b * NKV + KVJ(j)) * nslot * 4;
    device const uchar* E4 = Ec + (b * NKV + KVJ(j)) * nslot;
    device const int* kp = kpos + b * nslot;
    int m[4][2];
    for (int t = 0; t < 4; t++) { m[t][0] = NEG; m[t][1] = NEG; }
    for (long k = k0 + tid; k < k1; k += 256) {
        const long kk = kp[k];
        bool vis[4];
        for (int t = 0; t < 4; t++) vis[t] = t < nr && kk >= 0 && kk <= pp[t] && (!win || kk >= pp[t] - Wj + 1 || kk < sinks);
        int a[4][2];
        for (int t = 0; t < 4; t++) { a[t][0] = 0; a[t][1] = 0; }
        if (k4l) {
            for (int t = 0; t < 4; t++) if (vis[t]) k4_score(K4 + k * 64, M4 + k * 4, E4[k], &q[t][0], a[t][0], a[t][1]);
        } else {
            device const char4* kr = (device const char4*)(K + k * 128);
            if (GF32) {                                    // fp32 FMAs: |sum| <= 127 * 127 * 128 < 2^24, exact
                float fa[4][2];
                for (int t = 0; t < 4; t++) { fa[t][0] = 0.0f; fa[t][1] = 0.0f; }
                for (int dd = 0; dd < 32; dd++) {
                    const float4 kv = float4(kr[dd]);
                    for (int t = 0; t < 4; t++) {
                        threadgroup const int4* q4 = (threadgroup const int4*)&q[t][0];
                        fa[t][0] += dot(float4(q4[dd]), kv); fa[t][1] += dot(float4(q4[32 + dd]), kv);
                    }
                }
                for (int t = 0; t < 4; t++) { a[t][0] = (int)fa[t][0]; a[t][1] = (int)fa[t][1]; }
            } else
            for (int dd = 0; dd < 32; dd++) {
                const int4 kv = int4(kr[dd]);
                for (int t = 0; t < 4; t++) {                // all rows of the group
                    threadgroup const int* qt = &q[t][0];
                    a[t][0] += qt[4 * dd] * kv.x + qt[4 * dd + 1] * kv.y + qt[4 * dd + 2] * kv.z + qt[4 * dd + 3] * kv.w;
                    a[t][1] += qt[128 + 4 * dd] * kv.x + qt[129 + 4 * dd] * kv.y + qt[130 + 4 * dd] * kv.z + qt[131 + 4 * dd] * kv.w;
                }
            }
        }
        for (int t = 0; t < 4; t++) {
            const int s0 = vis[t] ? a[t][0] : NEG, s1 = vis[t] ? a[t][1] : NEG;
            if (vis[t]) { m[t][0] = max(m[t][0], s0); m[t][1] = max(m[t][1], s1); }
            if (t < nr) { device int* Sr = S + ((r0 + t) * NJ + j) * 2 * nslot; Sr[k] = s0; Sr[nslot + k] = s1; }
        }
    }
    for (int t = 0; t < 4; t++) {
        const long M0 = tg_max<256>((long)m[t][0], red, sg, ln);
        const long M1 = tg_max<256>((long)m[t][1], red, sg, ln);
        if (tid == 0 && t < nr) { Mp[(((r0 + t) * NJ + j) * C + c) * 2] = M0; Mp[(((r0 + t) * NJ + j) * C + c) * 2 + 1] = M1; }
    }
}

kernel void attn_s2g_4(device const long* Q [[buffer(0)]], device const char* Vc [[buffer(1)]], device const int* S [[buffer(2)]],
                     device const long* Mp [[buffer(3)]], device long* Ap [[buffer(4)]], device long* Lp [[buffer(5)]],
                     device const long* rslot [[buffer(6)]], device const long* rpos [[buffer(7)]], device const long* prm [[buffer(8)]],
                     device const long* g0 [[buffer(9)]], device const long* gn [[buffer(10)]],
                     uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup int qs[256];
    threadgroup ushort P[8][256];
    threadgroup int part[4][1024];
    threadgroup long red[8];
    const long C = prm[7], chunk = prm[8], GG = prm[14];
    const long g = prm[13] ? (long)(gid % GG) : gid / (NJ * C), j = prm[13] ? (long)((gid / GG) % NJ) : (gid / C) % NJ;
    const long c = prm[13] ? (long)(gid / (NJ * GG)) : gid % C;
    const long SH = prm[0], nslot = prm[1], ring = prm[2];
    const long r0 = g0[g], nr = gn[g];
    const long b = rslot[r0];
    const bool P32 = (prm[12] & 1) != 0, GF32 = (prm[12] & 2) != 0;   // 32-bit P (p_of); fp32-FMA P.V
    const bool SPK = (prm[12] & 4) != 0;               // P.V over the pass's keys with a nonzero P only (exact: zero terms dropped)
    threadgroup ushort kl[256];
    threadgroup uint kc[8];
    long sh[4][2], M[4][2], pmx = -1;
    for (int t = 0; t < 4; t++) {
        sh[t][0] = sh[t][1] = 0; M[t][0] = M[t][1] = -(1L << 62);
        if (t >= nr) continue;
        load_q2(Q, r0 + t, j, tid, qs, red, sg, ln, prm[6], SH, sh[t][0], sh[t][1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pmx = lmax(pmx, rpos[r0 + t]);
        for (long cc = 0; cc < C; cc++) {
            M[t][0] = lmax(M[t][0], Mp[(((r0 + t) * NJ + j) * C + cc) * 2]);
            M[t][1] = lmax(M[t][1], Mp[(((r0 + t) * NJ + j) * C + cc) * 2 + 1]);
        }
    }
    const long n = ring ? nslot : lmin(pmx + 1, nslot);
    const long kb = c * chunk, ke = lmin(n, kb + chunk);
    const int NEG = -2147483647 - 1;
    device const char* V = Vc + (b * NKV + KVJ(j)) * nslot * 128;
    long lsum[8];
    for (int h = 0; h < 8; h++) lsum[h] = 0;
    int4 a[8], a2[8];
    for (int h = 0; h < 8; h++) { a[h] = int4(0); a2[h] = int4(0); }
    const int np = 2 * (int)nr;
    for (long k0 = kb; k0 < ke; k0 += 256) {
        const long nb = lmin(256L, ke - k0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool alv = false;
        if ((long)tid < nb) {
            for (int h = 0; h < 8; h++) {                    // all (row, head) pairs of the group
                const int t = h >> 1, hd = h & 1;
                const int sv = h < np ? S[((r0 + t) * NJ + j) * 2 * nslot + hd * nslot + k0 + tid] : NEG;
                int p_ = 0;
                if (sv != NEG) p_ = P32 ? p_of(M[t][hd], sv, sh[t][hd]) : 0;
                if (sv != NEG && !P32) {
                    const long shg = sh[t][hd], df = M[t][hd] - (long)sv;
                    const long dd = shg >= 0 ? (df >> shg) : (df << (-shg));
                    const int e = (int)lmin(dd >> 6, 1L << 20), f = (int)(dd & 63);
                    const int y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6);
                    p_ = min(y >> 3, 4095) >> min(e, 31);
                }
                P[h][tid] = (ushort)p_;
                lsum[h] += p_;
                alv = alv || p_ != 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        long kt = nb;                                      // keys in the P.V loop: all, or the compacted list kl[0 .. kt)
        if (SPK) {
            const uint pre = simd_prefix_exclusive_sum((uint)alv), tot = simd_sum((uint)alv);
            if (ln == 0) kc[sg] = tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint off = 0, all = 0;
            for (uint u = 0; u < 8; u++) { off += u < sg ? kc[u] : 0u; all += kc[u]; }
            if (alv) kl[off + pre] = (ushort)tid;
            kt = (long)all;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // lane ln = 16 kh + cg: columns 8 cg .. 8 cg + 7 (8-byte loads; 16 lanes read one V row), keys k = 2 sg + kh mod 16.
        // int32: grouped blocks are <= 8192 keys, so <= 512 keys per lane: |sum| <= 512 * 4095 * 127 < 2^28
        if (GF32) {                                        // fp32 FMAs, flushed to int every pass: <= 16 keys per lane, 16 * 4095 * 127 < 2^24
            float4 f[8], f2[8];
            for (int h = 0; h < 8; h++) { f[h] = float4(0); f2[h] = float4(0); }
            for (long k = 2 * sg + (ln >> 4); k < nb; k += 16) {
                const uint2 w = *(device const uint2*)(V + (k0 + k) * 128 + 8 * (ln & 15));
                const float4 v0 = float4(as_type<char4>(w.x)), v1 = float4(as_type<char4>(w.y));
                for (int h = 0; h < 8; h++) { const float ph = (float)P[h][k]; f[h] += ph * v0; f2[h] += ph * v1; }
            }
            for (int h = 0; h < 8; h++) { a[h] += int4(f[h]); a2[h] += int4(f2[h]); }
        } else {
        for (long i = 2 * sg + (ln >> 4); i < kt; i += 16) {
            const long k = SPK ? (long)kl[i] : i;
            const uint2 w = *(device const uint2*)(V + (k0 + k) * 128 + 8 * (ln & 15));
            const int4 v0 = int4(as_type<char4>(w.x)), v1 = int4(as_type<char4>(w.y));
            for (int h = 0; h < 8; h++) { const int ph = (int)P[h][k]; a[h] += ph * v0; a2[h] += ph * v1; }
        }
        }
    }
    for (int h = 0; h < 8; h++) {                        // add the two key halves of the simdgroup
        a[h] += simd_shuffle_xor(a[h], 16); a2[h] += simd_shuffle_xor(a2[h], 16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int cb = 8 * (int)(ln & 15);
    if (sg < 4 && ln < 16) for (int h = 0; h < 8; h++) { *(threadgroup int4*)&part[sg][h * 128 + cb] = a[h]; *(threadgroup int4*)&part[sg][h * 128 + cb + 4] = a2[h]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= 4 && ln < 16) for (int h = 0; h < 8; h++) { *(threadgroup int4*)&part[sg - 4][h * 128 + cb] += a[h]; *(threadgroup int4*)&part[sg - 4][h * 128 + cb + 4] += a2[h]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int o = (int)tid; o < np * 128; o += 256) {
        const long acc = (long)part[0][o] + (long)part[1][o] + (long)part[2][o] + (long)part[3][o];
        const int t = o >> 8, rem = o & 255;                    // o = (2 t + head) * 128 + col = 256 t + rem
        Ap[(((r0 + t) * NJ + j) * C + c) * 256 + rem] = acc;
    }
    for (int h = 0; h < 8; h++) {
        const long l = tg_sum<256>(lsum[h], red, sg, ln);
        if (tid == 0 && h < np) Lp[(((r0 + (h >> 1)) * NJ + j) * C + c) * 2 + (h & 1)] = l;
    }
}

kernel void attn_s3(device const long* Ap [[buffer(0)]], device const long* Lp [[buffer(1)]], device long* O [[buffer(2)]],
                    device const long* prm [[buffer(3)]], device const long* ev [[buffer(4)]], device float* X [[buffer(5)]],
                    device half* X16 [[buffer(6)]], device long* rs [[buffer(7)]], device long* rs0 [[buffer(8)]],
                    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    const long C = prm[7];
    const long r = gid / NJ, j = gid % NJ;
    const int g = tid >> 7, dcol = tid & 127;
    long acc = 0, l = 0;
    for (long cc = 0; cc < C; cc++) { acc += Ap[((r * NJ + j) * C + cc) * 256 + tid]; l += Lp[((r * NJ + j) * C + cc) * 2 + g]; }
    l = lmax(l, 1L);
    const long o = acc << 16, ao = o < 0 ? -o : o, rr = divp(ao + (l >> 1), l);
    put_o(o < 0 ? -rr : rr, r, (2 * j + g) * 128 + dcol, O, prm, ev, X, X16, rs, rs0, j == 0 && tid == 0);
}

// int8 GEMV for small batches (B <= 16): X [B, K] (int8 values as half) . W [N, K] (int8) -> C [kc, B, N] fp32, the sum over
// each chunk of 1,024 inner terms (|.| <= 127 * 127 * 1024 < 2^24: exact), the layout of the fp16 tile GEMMs. Integer dot
// products in int32. Threadgroup of 128 = 4 simdgroups x 4 columns; lanes stride K by 4 (char4 / half4 loads).
kernel void gemv8(device const half* X [[buffer(0)]], device const char* W [[buffer(1)]], device float* C [[buffer(2)]],
                  device const long* prm [[buffer(3)]],
                  uint gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint ln [[thread_index_in_simdgroup]]) {
    const int B = (int)prm[0], N = (int)prm[1], K = (int)prm[2];
    const int n0 = (int)(gid * 16 + sg * 4);
    for (int c0 = 0; c0 < K; c0 += 1024) {
        int acc[4][16];
        for (int j = 0; j < 4; j++) for (int r = 0; r < 16; r++) acc[j][r] = 0;
        const int c1 = min(K, c0 + 1024);
        for (int k = c0 + 4 * (int)ln; k < c1; k += 128) {
            int4 w[4];
            for (int j = 0; j < 4; j++) w[j] = int4(*(device const char4*)(W + (long)(n0 + j) * K + k));
            for (int r = 0; r < 16; r++) {
                if (r >= B) break;
                const int4 xv = int4(*(device const half4*)(X + (long)r * K + k));
                for (int j = 0; j < 4; j++) acc[j][r] += xv.x * w[j].x + xv.y * w[j].y + xv.z * w[j].z + xv.w * w[j].w;
            }
        }
        const int kc = c0 / 1024;
        for (int r = 0; r < 16; r++) {
            if (r >= B) break;
            for (int j = 0; j < 4; j++) {
                const int sm = simd_sum(acc[j][r]);
                if (ln == 0) C[((long)kc * B + r) * N + n0 + j] = (float)sm;
            }
        }
    }
}

#ifdef DBLK
// Block-scaled D8 (int-v3 meta d_block = DBLK = 128, d_ecap; ilogs/finetune/intv3_ref.py IntV3.down_block). Compiled only for
// such models (lib(.., dblk)): every other model's preprocessed source is the one without this block.
inline long silu_mul1(long g, long u, device const long* sig) {      // gu_silu's silu_mul
    const long ag = g < 0 ? -g : g;
    const long idx = lmin(ag >> 6, 1024L);
    const long fr = idx >= 1024 ? 0 : (ag & 63);
    const long s0 = sig[idx];
    long sgm = s0 + fshr((sig[idx + 1] - s0) * fr + 32, 6);
    if (g < 0) sgm = 65536 - sgm;
    return fshr(fshr(g * sgm + (1L << 15), 16) * u + (1L << 11), 12);
}

// gate / up = requant(GEMM) [R, 2 * FFW]; h = silu_mul(g, u), hh = clamp(h, +-(127 << ecap)); per block j of DBLK channels
// e = max(bitlen(max |hh|) - 7, 0), D8 = clamp(requant(hh, e), +-127) -> X / X16 [R, FFW], e -> E [R, FFW / DBLK].
// One simdgroup per block (DBLK / 32 channels a lane, coalesced). acc [kc, R, 2 * FFW]; prm {kc, R, ecap}
kernel void gu_silub(device const float* acc [[buffer(0)]], device const long* rs_i [[buffer(1)]], device const long* rs0_i [[buffer(2)]],
                     device const long* m [[buffer(3)]], device const long* sh [[buffer(4)]], device const long* sig [[buffer(5)]],
                     device long* E [[buffer(6)]], device float* X [[buffer(7)]], device const long* prm [[buffer(8)]],
                     device half* X16 [[buffer(9)]],
                     uint row [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint ln [[thread_index_in_simdgroup]]) {
    const long F = FFW, NB = FFW / DBLK, kc = prm[0], RN = prm[1] * 2 * F, cap = 127L << prm[2];
    const long a = rs_i[row], a0 = rs0_i[row];
    for (long j = sg; j < NB; j += 8) {                // 256 threads: 8 simdgroups (uniform per simdgroup: shuffles are safe)
        long v[DBLK / 32];
        long mu = 0;
        for (int t = 0; t < DBLK / 32; t++) {
            const long i = j * DBLK + t * 32 + ln;
            const long g = gemm_out(acc, kc, RN, row * 2 * F + i, a, a0, m[i], sh[i]);
            const long u = gemm_out(acc, kc, RN, row * 2 * F + F + i, a, a0, m[F + i], sh[F + i]);
            v[t] = lclamp(silu_mul1(g, u, sig), -cap, cap);
            mu = lmax(mu, v[t] < 0 ? -v[t] : v[t]);
        }
        const long e = lmax(bitlen(simd_max_l(mu)) - 7, 0L);
        for (int t = 0; t < DBLK / 32; t++) WX(row * F + j * DBLK + t * 32 + ln, lclamp(requant(v[t], e), -127L, 127L));
        if (ln == 0) E[row * NB + j] = e;
    }
}

// res_norm8 after the block-scaled down GEMM: acc [NB, R, HID] with chunk c = block c's dot D8_c . W_c (|.| < 2^21, exact
// in fp32), E [R, NB]; y = requant((sum_c acc_c 2^E[row, c]) m, sh) (rs = 1, rs0 = 0: |sum| < 2^46), x = sat(x + y), then
// norm8 / norm8s / l2n of the new x as res_norm8. prm {NB, R, t, mode, mN, shN}
kernel void res_norm8b(device const float* acc [[buffer(0)]], device const long* E [[buffer(1)]],
                       device const long* m [[buffer(2)]], device const long* sh [[buffer(3)]], device long* x [[buffer(4)]],
                       device const long* G [[buffer(5)]], device float* X [[buffer(6)]], device long* rs [[buffer(7)]],
                       device long* rs0 [[buffer(8)]], device const long* prm [[buffer(9)]], device half* X16 [[buffer(10)]],
                       uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long red[8];
#if defined(NORMI)
    threadgroup uint r3[24];
    threadgroup long bc[1];
    threadgroup uchar eb[FFW / DBLK], er[FFW / DBLK];
#endif
    threadgroup long sc[FFW / DBLK];
    const long d = HID, NB = FFW / DBLK, RN = prm[1] * d;
    for (long c = tid; c < NB; c += 256) sc[c] = 1L << E[row * NB + c];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device long* xr = x + row * d;
    const long SAT = 2147483647L;
    device const long* Pd = prm[6] ? (device const long*)acc + row * d : (device const long*)0;   // IV_FUSEDOWN: P by mpp_i8b
#if defined(NORMI)
    if (prm[3] == 2 && prm[6] == 2) {          // IV_FUSEDX: mpp_i8b already did x = sat(x + requant(P m, sh))
        int xi[RI];
        for (int k = 0; k < RI; k++) xi[k] = (int)xr[tid + 256 * k];
        norm8s_int(xi, G, prm[4], prm[5], X, X16, rs, rs0, row, tid, sg, ln, red, r3, bc);
        return;
    }
    if (prm[3] == 2 && Pd) {
        int xi[RI];
        for (int k = 0; k < RI; k++) {
            const long i = tid + 256 * k;
            xi[k] = (int)lclamp(xr[i] + requant(Pd[i] * m[i], sh[i]), -SAT, SAT); xr[i] = xi[k];
        }
        norm8s_int(xi, G, prm[4], prm[5], X, X16, rs, rs0, row, tid, sg, ln, red, r3, bc);
        return;
    }
    if (prm[3] == 2) {
        // p = sum_c a_c 2^e_c (|a_c| < 2^21: a block of DBLK = 128 int8 products; e_c <= 23) in four int buckets by e / 6:
        // bucket q holds sum a_c << (e_c - 6 q), |.| <= 2^21 2^5 NB < 2^31 (NB = 24); p = sum_q bucket_q << 6 q (exact).
        for (long c = tid; c < NB; c += 256) { const int e = (int)E[row * NB + c]; eb[c] = (uchar)(e / 6); er[c] = (uchar)(e % 6); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int xi[RI];
        for (int k = 0; k < RI; k++) {
            const long i = tid + 256 * k;
            int L0 = 0, L1 = 0, L2 = 0, L3 = 0;
            for (long c = 0; c < NB; c++) {
                const int t = (int)acc[c * RN + row * d + i] << er[c], q = eb[c];
                L0 += q == 0 ? t : 0; L1 += q == 1 ? t : 0; L2 += q == 2 ? t : 0; L3 += q == 3 ? t : 0;
            }
            const long p = (long)L0 + ((long)L1 << 6) + ((long)L2 << 12) + ((long)L3 << 18);
            xi[k] = (int)lclamp(xr[i] + requant(p * m[i], sh[i]), -SAT, SAT); xr[i] = xi[k];
        }
        norm8s_int(xi, G, prm[4], prm[5], X, X16, rs, rs0, row, tid, sg, ln, red, r3, bc);
        return;
    }
#endif
#if defined(REGN)
    long xv[RE];
    for (int k = 0; k < RE; k++) {
        const long i = tid + 256 * k;
        long p = 0;
        if (Pd) p = Pd[i];
        else for (long c = 0; c < NB; c++) p += (long)acc[c * RN + row * d + i] * sc[c];
        xv[k] = lclamp(xr[i] + requant(p * m[i], sh[i]), -SAT, SAT); xr[i] = xv[k];
    }
    NORM_REG(xv)
    return;
#endif
    for (long i = tid; i < d; i += 256) {
        long p = 0;
        if (Pd) p = Pd[i];
        else for (long c = 0; c < NB; c++) p += (long)acc[c * RN + row * d + i] * sc[c];
        xr[i] = lclamp(xr[i] + requant(p * m[i], sh[i]), -SAT, SAT);
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (prm[3] == 0) norm8_row<256>(xr, G, d, X, X16, rs, rs0, row, tid, sg, ln, red);
    else if (prm[3] == 2) norm8s_row<256>(xr, G, d, prm[4], prm[5], X, X16, rs, rs0, row, tid, sg, ln, red);
    else l2n_row<256>(xr, d, prm[2], X, X16, row, tid, sg, ln, red);
}
#endif
"""

MPP_SRC = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
// C[c, m, n] = sum_{k in chunk c} A[m, k] W[n, k] (int8 x int8 -> int32 on the GPU neural accelerators, exact), stored as fp32
// (exact: |chunk sum| <= KC 127^2 < 2^24 for KC <= 1024): the engine's partial layout of the fp16 tile GEMMs.
// A int8 [M, K] row-major, W int8 [N, K]; prm {M, N, K, KC}; grid (ceil(N / MPPTN) * 128, ceil(M / 64), ceil(K / KC)), 128 threads
kernel void mpp_i8(device const int8_t* A [[buffer(0)]], device const int8_t* W [[buffer(1)]], device float* C [[buffer(2)]],
                   device const long* p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]]) {
    const int M = (int)p[0], N = (int)p[1], K = (int)p[2], KC = (int)p[3];
    const int m0 = tg.y * 64, n0 = tg.x * MPPTN, c = tg.z, k0 = c * KC, kc = min(KC, K - k0);
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA((device int8_t*)A + (long)m0 * K + k0,
        dextents<int32_t, 2>(kc, min(64, M - m0)), array<int32_t, 2>{1, K});
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW((device int8_t*)W + (long)n0 * K + k0,
        dextents<int32_t, 2>(kc, min(MPPTN, N - n0)), array<int32_t, 2>{1, K});
    constexpr auto d = matmul2d_descriptor(64, MPPTN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<d, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), int>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0;
    op.run(tA, tW, cT);
    device float* Cc = C + (long)c * M * N;
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto ix = cT.get_multidimensional_index(i);
            const int n = n0 + ix[0], m = m0 + ix[1];
            if (m < M && n < N) Cc[(long)m * N + n] = float(cT[i]);
        }
    }
}
inline long g_fshr(long x, long k) { return x >= 0 ? (x >> k) : -((-x + ((1L << k) - 1)) >> k); }
inline long g_requant(long p, long s) { return s >= 0 ? g_fshr(p + (s > 0 ? (1L << (s - 1)) : 0L), s) : p * (1L << (-s)); }
inline long g_lclamp(long v, long lo, long hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline long g_bitlen(long m) { const uint hi = (uint)((ulong)m >> 32), lo = (uint)(ulong)m; return hi ? 64 - (long)clz(hi) : 32 - (long)clz(lo); }
inline long g_silu_mul1(long g, long u, device const long* sig) {      // = gu_silu's silu_mul (iv2_metal SRC silu_mul1)
    const long ag = g < 0 ? -g : g;
    const long idx = min(ag >> 6, 1024L);
    const long fr = idx >= 1024 ? 0 : (ag & 63);
    const long s0 = sig[idx];
    long sgm = s0 + g_fshr((sig[idx + 1] - s0) * fr + 32, 6);
    if (g < 0) sgm = 65536 - sgm;
    return g_fshr(g_fshr(g * sgm + (1L << 15), 16) * u + (1L << 11), 12);
}
// mpp_i8b (IV_FUSEDOWN): the block-scaled down GEMM fused with its block sum. P[m, n] = sum_c (sum_{k in block c} A[m, k]
// W[n, k]) << E[m, c] as int64 (blocks of DB = 128 channels, NB = K / DB <= 32 blocks; |P| < 2^21 2^23 NB < 2^49): the same
// integer res_norm8b forms from the per-block fp32 partials. prm {M, N, K, DB}; grid (ceil(N / MPPTN) * 128, ceil(M / 64), 1)
kernel void mpp_i8b(device const int8_t* A [[buffer(0)]], device const int8_t* W [[buffer(1)]], device long* P [[buffer(2)]],
                    device const long* E [[buffer(3)]], device const long* p [[buffer(4)]], device long* xres [[buffer(5)]],
                    device const long* mq [[buffer(6)]], device const long* shq [[buffer(7)]],
                    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int M = (int)p[0], N = (int)p[1], K = (int)p[2], DB = (int)p[3], NB = K / DB;
    const int m0 = tg.y * 64, n0 = tg.x * MPPTN, mr = min(64, M - m0), nr = min(MPPTN, N - n0);
    threadgroup uchar et[64 * 32];
    for (int i = (int)tid; i < 64 * NB; i += 128) {
        const int r = m0 + i / NB;
        et[i] = r < M ? (uchar)E[(long)r * NB + i % NB] : (uchar)0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr auto d = matmul2d_descriptor(64, MPPTN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<d, execution_simdgroups<4>> op;
    using TT = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<TT, TT, int>();
    long acc[64 * MPPTN / 128];
    for (int i = 0; i < 64 * MPPTN / 128; i++) acc[i] = 0;
    for (int c = 0; c < NB; c++) {
        TT tA((device int8_t*)A + (long)m0 * K + c * DB, dextents<int32_t, 2>(DB, mr), array<int32_t, 2>{1, K});
        TT tW((device int8_t*)W + (long)n0 * K + c * DB, dextents<int32_t, 2>(DB, nr), array<int32_t, 2>{1, K});
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0;
        op.run(tA, tW, cT);
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto ix = cT.get_multidimensional_index(i);
                acc[i] += (long)cT[i] << et[ix[1] * NB + c];
            }
        }
    }
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto ix = cT.get_multidimensional_index(i);
            const int n = n0 + ix[0], m = m0 + ix[1];
            if (m < M && n < N) {
                // p[4] (IV_FUSEDX): res_norm8b's residual step here, x = sat(x + requant(P m, sh)) (rs = 1, rs0 = 0; the same
                // integers as its Pd branch), P not stored
                if (p[4]) { device long* xp = xres + (long)m * N + n; *xp = g_lclamp(*xp + g_requant(acc[i] * mq[n], shq[n]), -2147483647L, 2147483647L); }
                else P[(long)m * N + n] = acc[i];
            }
        }
    }
}
// mpp_i8gu (IV_FUSEGU): the gate / up GEMM fused with gu_silub (block-scaled D8, int-v3 d_block). One threadgroup: 64 rows x one
// block of DB = 128 MLP channels; the gate rows n0.. and the up rows F + n0.. of W [2F, K] as two int8 x int8 -> int32 GEMMs
// (exact: K 127^2 < 2^31) with the same descriptor (element i is the same (m, n) in both); then per element the integers of
// gu_silub: g, u = gemm_out (requant(p rs m, sh - rs0)), v = clamp(silu_mul(g, u), +-(127 << ecap)) (|v| < 2^31: kept in the
// gate tensor as int), the block's max |v| per row by threadgroup atomic max, e = max(bitlen - 7, 0), D8 = clamp(requant(v, e),
// +-127) -> int8 X (the first M F bytes) + fp16 X16 (only when p[5]: FUSEDOWN reads the int8 X alone), e -> E [M, F / DB].
// No fp32 [R, 2F] partials, no gu_silub pass. Static norms (rs = 1, rs0 = 0) and |m| < 2^31: p m as one 32 x 32 -> 64 multiply
// (mul + mulhi, the GO32 argument: |p| < K 127^2 < 2^31). prm {M, F, K, DB, ecap, write16}; grid (F / DB * 128, ceil(M / 64), 1), 128 threads
kernel void mpp_i8gu(device const int8_t* A [[buffer(0)]], device const int8_t* W [[buffer(1)]], device char* X [[buffer(2)]],
                     device half* X16 [[buffer(3)]], device long* E [[buffer(4)]], device const long* rs_i [[buffer(5)]],
                     device const long* rs0_i [[buffer(6)]], device const long* mq [[buffer(7)]], device const long* shq [[buffer(8)]],
                     device const long* sig [[buffer(9)]], device const long* p [[buffer(10)]],
                     uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int M = (int)p[0], F = (int)p[1], K = (int)p[2], DB = (int)p[3];
    const long cap = 127L << p[4];
    const bool w16 = p[5] != 0;
    const int blk = tg.x, n0 = blk * 128, m0 = tg.y * 64, mr = min(64, M - m0), NB = F / DB;
    threadgroup atomic_uint mx[64];
    if (tid < 64) atomic_store_explicit(&mx[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr auto d = matmul2d_descriptor(64, 128, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<d, execution_simdgroups<4>> op;
    using TT = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
    TT tA((device int8_t*)A + (long)m0 * K, dextents<int32_t, 2>(K, mr), array<int32_t, 2>{1, K});
    TT tG((device int8_t*)W + (long)n0 * K, dextents<int32_t, 2>(K, 128), array<int32_t, 2>{1, K});
    TT tU((device int8_t*)W + (long)(F + n0) * K, dextents<int32_t, 2>(K, 128), array<int32_t, 2>{1, K});
    auto cG = op.template get_destination_cooperative_tensor<TT, TT, int>();
    auto cU = op.template get_destination_cooperative_tensor<TT, TT, int>();
    #pragma unroll
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) { cG[i] = 0; cU[i] = 0; }
    op.run(tA, tG, cG);
    op.run(tA, tU, cU);
    #pragma unroll
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto ix = cG.get_multidimensional_index(i);
            const int n = n0 + ix[0], m = m0 + ix[1];
            if (m < M) {
                const long a = rs_i[m], a0 = rs0_i[m], mg = mq[n], mu = mq[F + n];
                long pg, pu;
                if (a == 1 && mg == (long)(int)mg && mu == (long)(int)mu) {
                    const int gi = cG[i], ui = cU[i], mgi = (int)mg, mui = (int)mu;
                    pg = (long)(((ulong)(uint)mulhi(gi, mgi) << 32) | (ulong)((uint)gi * (uint)mgi));
                    pu = (long)(((ulong)(uint)mulhi(ui, mui) << 32) | (ulong)((uint)ui * (uint)mui));
                } else { pg = (long)cG[i] * a * mg; pu = (long)cU[i] * a * mu; }
                const long g = g_requant(pg, shq[n] - a0);
                const long u = g_requant(pu, shq[F + n] - a0);
                const long v = g_lclamp(g_silu_mul1(g, u, sig), -cap, cap);
                cG[i] = (int)v;
                atomic_fetch_max_explicit(&mx[ix[1]], (uint)(v < 0 ? -v : v), memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto ix = cG.get_multidimensional_index(i);
            const int n = n0 + ix[0], m = m0 + ix[1];
            if (m < M) {
                const long e = max(g_bitlen((long)atomic_load_explicit(&mx[ix[1]], memory_order_relaxed)) - 7, 0L);
                const int q = (int)g_lclamp(g_requant((long)cG[i], e), -127L, 127L);
                X[(long)m * F + n] = (char)q; if (w16) X16[(long)m * F + n] = (half)q;
            }
        }
    }
    if ((int)tid < mr) E[(long)(m0 + tid) * NB + blk] = max(g_bitlen((long)atomic_load_explicit(&mx[tid], memory_order_relaxed)) - 7, 0L);
}
// mpp_i8o (IV_FUSEO): the o GEMM as one int8 x int8 -> int32 run over all K (exact: K 127^2 < 2^31; o: K = 2048) with
// res_norm8's residual step in the epilogue: y = requant(p rs m, sh - rs0) (gemm_out's integers; p is the same exact sum as its
// fp32 chunk partials), x = clamp(x + y, +-(2^31 - 1)) in place. res_norm8 then runs with prm[6] = 1 (x already updated): only
// the norm. No fp32 [kc, R, N] partials. prm {M, N, K}; grid as mpp_i8 with z = 1
kernel void mpp_i8o(device const int8_t* A [[buffer(0)]], device const int8_t* W [[buffer(1)]], device long* x [[buffer(2)]],
                    device const long* rs_i [[buffer(3)]], device const long* rs0_i [[buffer(4)]], device const long* mq [[buffer(5)]],
                    device const long* shq [[buffer(6)]], device const long* p [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]]) {
    const int M = (int)p[0], N = (int)p[1], K = (int)p[2];
    const int m0 = tg.y * 64, n0 = tg.x * MPPTN;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA((device int8_t*)A + (long)m0 * K,
        dextents<int32_t, 2>(K, min(64, M - m0)), array<int32_t, 2>{1, K});
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW((device int8_t*)W + (long)n0 * K,
        dextents<int32_t, 2>(K, min(MPPTN, N - n0)), array<int32_t, 2>{1, K});
    constexpr auto d = matmul2d_descriptor(64, MPPTN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<d, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), int>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0;
    op.run(tA, tW, cT);
    const long SAT = 2147483647L;
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto ix = cT.get_multidimensional_index(i);
            const int n = n0 + ix[0], m = m0 + ix[1];
            if (m < M && n < N) {
                const long a = rs_i[m], a0 = rs0_i[m], mm = mq[n];
                long pr;
                if (a == 1 && mm == (long)(int)mm) {
                    const int pi = cT[i], mi = (int)mm;
                    pr = (long)(((ulong)(uint)mulhi(pi, mi) << 32) | (ulong)((uint)pi * (uint)mi));
                } else pr = (long)cT[i] * a * mm;
                const long y = g_requant(pr, shq[n] - a0);
                device long* xp = x + (long)m * N + n;
                *xp = g_lclamp(*xp + y, -SAT, SAT);
            }
        }
    }
}
"""
_MPP = []


def mpp_lib():
    """The neural-accelerator GEMM library (Metal 4 MetalPerformancePrimitives), or None where it does not compile."""
    if not _MPP:
        try:
            _MPP.append(torch.mps.compile_shader((MPP_SRC.replace("m0 = tg.y * 64, n0 = tg.x * MPPTN", "m0 = tg.x * 64, n0 = tg.y * MPPTN") if MFAST else MPP_SRC).replace("MPPTN", str(MPPTN))))
        except Exception as ex:                         # older macOS / Metal: the fp16 tile GEMMs
            print("IV_MPP8: MetalPerformancePrimitives unavailable, fp16 tiles:", str(ex).splitlines()[0][:200], flush=True)
            _MPP.append(None)
    return _MPP[0]


_LIB = {}
SHAPE0 = (16, 1024, 3072)      # (query heads, hidden, MLP width) of Qwen3-0.6B: SRC's default NQH, HID, FFW


def lib(hk=8, shape=SHAPE0, dblk=0, mpp8=False):
    """The kernels compiled for layers with hk key / value heads (SRC's NKV) of a model of shape (query heads, hidden,
    MLP width) (SRC's NQH, HID, FFW); hk 8 and SHAPE0: SRC as is, every uniform Qwen3-0.6B model. dblk: int-v3 meta
    d_block (128; SRC's DBLK: adds gu_silub / res_norm8b), 0 for every other model (the source as before)."""
    shape = tuple(int(v) for v in shape)
    nqh, hid, ffw = shape
    key = (hk, shape) if not dblk else (hk, shape, dblk)
    if mpp8:
        key = key + ("mpp8",)
    if key not in _LIB:
        # a threadgroup serves query heads 2 j, 2 j + 1: both must read one key / value head (hk divides nqh / 2)
        assert nqh % 2 == 0 and 0 < hk <= nqh // 2 and (nqh // 2) % hk == 0, (hk, shape)
        assert hid % 4 == 0 and ffw % 4 == 0 and hid <= 1024, shape        # gemv8 char4 loads; the head is one K chunk
        pre = "" if hk == 8 else f"#define NKV {hk}\n"
        if shape != SHAPE0:
            pre += f"#define NQH {nqh}\n#define NJ {nqh // 2}\n#define OW {nqh * 128}\n#define HID {hid}\n#define FFW {ffw}\n"
        if dblk:
            assert dblk == 128 and ffw % dblk == 0, (dblk, ffw)              # 4 channels a lane in gu_silub
            pre += f"#define DBLK {dblk}\n"
        if HSKIP:
            pre += "#define HSKIP 1\n"
        if HTHR:
            pre += "#define HTHR 1\n"
        if GO32:
            pre += "#define GO32 1\n"
        if QKVI:
            pre += "#define QKVI 1\n"
        if ATTI:
            pre += "#define ATTI 1\n"
        if ATTP:
            pre += "#define ATTP 1\n"
        if mpp8:                                                             # the engine's choice (IV2Metal._mpp8)
            assert mpp_lib() is not None
            pre += "#define MPP8 1\n"
        if NORMI:
            assert hid % 256 == 0 and (not dblk or (ffw // dblk) <= 24 * 1), (hid, ffw, dblk)   # buckets: NB <= 24 blocks
            pre += "#define NORMI 1\n"
        if REGN:
            assert hid % 256 == 0, hid                                       # register norms: HID / 256 values a thread
            pre += "#define REGN 1\n"
        _LIB[key] = torch.mps.compile_shader(pre + SRC)
    return _LIB[key]


_PRM = {}


def prm(vals, dev):
    if PRMB and str(dev).startswith("mps"):               # IV_PRMB: bytes at dispatch (setBytes), no device tensor / upload per new tuple
        return [int(v) for v in vals]
    key = (tuple(int(v) for v in vals), str(dev))
    if key not in _PRM:
        _PRM[key] = torch.tensor(key[0], dtype=torch.int64, device=dev)
    return _PRM[key]


class MCache:
    """int8 K / V caches [B, 8, n, 128] (n = S, or s + W for a windowed layer: the ring of iv2.Cache)."""

    def __init__(self, B, S, win, dev):
        self.win, self.S = win, S
        self.ring = [w is not None and w[0] + w[1] < S for w in win]
        self.n = [w[0] + w[1] if r else S for w, r in zip(win, self.ring)]
        self.K = [torch.zeros(B, 8, n, 128, dtype=torch.int8, device=dev) for n in self.n]
        self.V = [torch.zeros(B, 8, n, 128, dtype=torch.int8, device=dev) for n in self.n]

    def slot(self, l, pos):
        if not self.ring[l]:
            return pos
        W, s = self.win[l]
        return pos if pos < s + W else s + (pos - s) % W


SPLIT_MIN = int(os.environ.get("IV_SPLIT_MIN", 4096))   # split-K attention above this many keys (global layers)
FUSE_A = int(os.environ.get("IV_FUSE_A", "1"))     # 0: static attention outputs through req8_rows (A/B timing)
HEAD16 = int(os.environ.get("IV_HEAD16", "1"))     # int-v3 head GEMM on fp16 tiles (0: fp32 torch.matmul over head_wt)
GF32 = int(os.environ.get("IV_GF32", "0"))             # grouped attention on fp32 FMAs (exact: sums < 2^24 per flush)
FLUSH = int(os.environ.get("IV_FLUSH", "0"))           # timing experiment: record an MPS event every FLUSH layers in step_rows
GRING = int(os.environ.get("IV_GRING", "0"))           # ring layers with draft rows: grouped kernels over >= GRING key chunks (0: per row)
HGATHER = int(os.environ.get("IV_HGATHER", "1"))       # vocab mask: the head GEMM over the present ids only (exact)
TGS = int(os.environ.get("IV_TGS", "1"))               # single-block attention: scores in threadgroup memory when n <= 2048
RSPARSE = int(os.environ.get("IV_RSPARSE", "1"))       # single-chunk attention (ring layers, short rows): P.V over nonzero-P keys
SPARSE = int(os.environ.get("IV_SPARSE", "1"))         # s2g: P.V over the keys with a nonzero P only (exact)
P32 = int(os.environ.get("IV_P32", "0"))               # grouped s2: integer exp weights in 32 bits (same integers)
GROUP = int(os.environ.get("IV_GROUP", "1"))           # grouped split-K attention: a slot's verify rows share one threadgroup
GORD = int(os.environ.get("IV_GORD", "1"))             # split-K launch order: row fastest, so a slot's draft rows share K / V blocks in cache
F32 = int(os.environ.get("IV_F32", "0"))               # K8 scores and wide P.V on fp32 FMAs (exact: sums < 2^24)
K4P = int(os.environ.get("IV_K4P", "0"))               # K4 scores with both q heads packed in one int32 lane
WIDE_S = int(os.environ.get("IV_WS", "0"))           # scores with 8 lanes per key (scores_wide): exact, not faster (s1 is ALU-bound): off
EMB8 = int(os.environ.get("IV_EMB8", "1"))            # one embed8 kernel for the int-v3 embedding rows (0: the torch ops of iv3.embed)
HCDF2 = int(os.environ.get("IV_HCDF2", "0"))          # int-v3 head CDF with coalesced 1,024-key tiles (head_cdf2); 0: head_cdf
FUSEDX = int(os.environ.get("IV_FUSEDX", "0"))         # FUSEDOWN + NORMI static norm: the residual add in mpp_i8b's epilogue (no int64 P); res_norm8b norm-only
FUSEO = int(os.environ.get("IV_FUSEO", "0"))           # MPP8 + NORMI static norm: o GEMM (one int32 run) + residual add fused (mpp_i8o); res_norm8 norm-only
FUSEGU = int(os.environ.get("IV_FUSEGU", "0"))         # MPP8 + block-scaled D8: gate / up GEMM fused with gu_silub (mpp_i8gu: no fp32 [R, 2F] partials)
FUSEDOWN = int(os.environ.get("IV_FUSEDOWN", "1"))     # MPP8 + block-scaled D8: down GEMM and block sum fused (mpp_i8b -> int64 P)
GO32 = int(os.environ.get("IV_GO32", "0"))            # gemm_out: native 32 x 32 -> 64 multiply under static norms when m fits int32 (same integers; experiment)
PRMB = int(os.environ.get("IV_PRMB", "0"))            # kernel parameter blocks as Python int lists (bytes at dispatch) instead of cached int64 device tensors: no upload for new tuples (same values)
MFAST = int(os.environ.get("IV_MFAST", "0"))          # MPP GEMMs: row tiles fastest in the grid, so consecutive threadgroups share one weight slice in cache (same integers; experiment)


def _mgrid(N, M, z):
    """MPP GEMM grid (threads; 128 per threadgroup): x = N tiles, y = M tiles; IV_MFAST swaps them (the kernels swap too)."""
    nt, mt = -(-N // MPPTN), -(-M // 64)
    return [mt * 128, nt, z] if MFAST else [nt * 128, mt, z]


MPPTN = int(os.environ.get("IV_MPPTN", "64"))         # MPP tile width (64 x MPPTN; t167 sweep: 64 x 64 about 9% faster than 64 x 32 at M = 490)
MPP8 = int(os.environ.get("IV_MPP8", "1"))            # layer / head GEMMs as int8 x int8 -> int32 on the neural accelerators (exact)
ATTP = int(os.environ.get("IV_ATTP", "0"))            # attn_rv: paired head reductions (one barrier pair for two maxima / sums; same integers)
ATTI = int(os.environ.get("IV_ATTI", "1"))            # attn_rv: native int reductions and int P math (same integers; n < 2^19 keys)
QKVI = int(os.environ.get("IV_QKVI", "1"))            # qkv_post_r: native int reductions, s / R once per (row, head) (same integers)
NORMI = int(os.environ.get("IV_NORMI", "1"))          # res_norm8 / res_norm8b static norm (mode 2) in int arithmetic (same integers)
HPLUMB = int(os.environ.get("IV_HPLUMB", "1"))        # decode_spec: head_cdf_np (one upload per head call, host-side maps; same integers; v20 Mac: -2.5% alone)
HTHR = int(os.environ.get("IV_HTHR", "1"))            # head_cdf: logit max / far-below-max weights from t = a hm with one threshold per row (same integers; v20 Mac: with FUSEDOWN + HPLUMB -7.9%)
HSKIP = int(os.environ.get("IV_HSKIP", "1"))          # head_cdf: count / found loops only where the monotone test can change (same integers)
REGN = int(os.environ.get("IV_REGN", "0"))            # register-resident res_norm8 / res_norm8b norms (same arithmetic), 0 = the device-memory loops
PROF = int(os.environ.get("IV_PROF", "0"))            # profile every PROF-th step: sync + wall time per phase (self.prof), 0 = off
ABL = os.environ.get("IV_ABL", "")                   # timing only (wrong results): skip s1 / s2, pv = s2 without P.V, headmm, cdf, s1g, s2g, ring, gemm
MMA_PV = int(os.environ.get("IV_MMA", "2"))          # P.V: 0 = scalar 4-byte loads, 1 = matrix units (split-K, fp32 tiles of 6-bit P halves), 2 = wide (16-byte V loads, both heads per thread; default)
V4_PROTO = int(os.environ.get("IV_V4", "0"))         # V4 PROTOTYPE for timing (global layers' V in 4 bits; no spec, not exact)
GEMV_MAX = int(os.environ.get("IV_GEMV_MAX", "1"))  # int8 GEMV up to this many rows (0: off; B=1 -8%, slower from B=4)
SPLIT_CHUNK = int(os.environ.get("IV_SPLIT_CHUNK", 2048))
SPLIT_MAX = 64
SPLIT_TG = int(os.environ.get("IV_SPLIT_TG", 512))


class RCache:
    """Slot caches for rows mode: per layer K8 / V8 int8 [slots, hk, nslot, 128] (hk = 8, or the layer's key / value heads) and kpos int32 [slots, nslot] (the
    position of the key in each cache slot, -1 empty). A windowed layer keeps a ring of sinks + W + E - 1 slots
    (E = rows per slot and step: the verify rows of speculative decoding write E positions at once, so the ring keeps E - 1
    keys more than the window: no key a row still sees is overwritten); other layers keep S slots (position = slot).
    reset(slots) empties slots for new segments."""

    def __init__(self, slots, S, win, dev, E=1, k4=False, v4=False, hks=None):
        """k4: the global layers' keys as packed K4 (int-v4 draft): K int8 [slots, 8, n, 64] (two nibbles a byte), M uint8
        [slots, 8, n, 4] (m_g), Ek uint8 [slots, 8, n] (E)."""
        self.win, self.S, self.E = win, S, E
        self.hk = [int(k) for k in hks] if hks else [8] * len(win)
        self.ring = [w is not None and w[0] + w[1] + E - 1 < S for w in win]
        self.Wr = [w[0] + E - 1 if r else 0 for w, r in zip(win, self.ring)]
        self.n = [w[1] + wr if r else S for w, wr, r in zip(win, self.Wr, self.ring)]
        self.k4 = [bool(k4 and w is None) for w in win]
        self.K = [torch.zeros(slots, h, n, 64 if k else 128, dtype=torch.int8, device=dev) for n, k, h in zip(self.n, self.k4, self.hk)]
        self.v4 = [bool(v4 and w is None) for w in win]     # V4 PROTOTYPE (timing only): global layers' V as nibbles + m_g
        self.Mv = [torch.zeros(slots, h, n, 4, dtype=torch.uint8, device=dev) if v else torch.zeros(1, dtype=torch.uint8, device=dev)
                   for n, v, h in zip(self.n, self.v4, self.hk)]
        one = torch.zeros(1, dtype=torch.uint8, device=dev)
        self.M = [torch.zeros(slots, h, n, 4, dtype=torch.uint8, device=dev) if k else one for n, k, h in zip(self.n, self.k4, self.hk)]
        self.Ek = [torch.zeros(slots, h, n, dtype=torch.uint8, device=dev) if k else one for n, k, h in zip(self.n, self.k4, self.hk)]
        self.V = [torch.zeros(slots, h, n, 64 if v else 128, dtype=torch.int8, device=dev) for n, v, h in zip(self.n, self.v4, self.hk)]
        self.kpos = [torch.full((slots, n), -1, dtype=torch.int32, device=dev) for n in self.n]

    def reset(self, slots):
        idx = torch.as_tensor(slots, dtype=torch.int64).to(self.kpos[0].device)
        for k in self.kpos:
            k.index_fill_(0, idx, -1)

    def bytes_per_slot(self):
        return sum(h * n * ((64 + 5) if k else 128) + h * n * ((64 + 4) if v else 128) + 4 * n
                   for n, k, v, h in zip(self.n, self.k4, self.v4, self.hk))


class IV2Metal:
    """Decode steps of an iv2.IntV2M (weights shared) with the Metal kernels above."""

    def __init__(self, m, half=None):
        assert m.dev.type == "mps" and not m.int_mm
        self.m, self.dev = m, m.dev
        self.L = m.L
        self.mx = 0
        # shape from the model (int-v3: from its weights; int-v2: Qwen3-0.6B): query heads, hidden, MLP width per layer
        self.nqh, self.dm = m.nh, m.dm
        self.nj, self.ow = self.nqh // 2, self.nqh * 128
        self.ffs = [p["down"].K for p in m.layers]
        hks = getattr(m, "hks", None) or [8] * m.L
        self.dblk = int(getattr(m, "dblock", 0) or 0)          # int-v3 block-scaled D8 (meta d_block): gu_silub, res_norm8b
        self.decap = int(getattr(m, "decap", 20))
        assert not (NORMI and self.dblk) or self.decap <= 23, self.decap      # NORMI block buckets: e <= decap <= 23
        # half: the int8 GEMMs as fp16 x fp16 -> fp32 tile kernels (Metal 4, xplat/mps_kernels.py SRC_T) with every inner
        # chunk <= 1024 terms (exact); int8 values are exact in fp16. Else fp32 torch matmuls.
        import mps_kernels as MK
        self.MK = MK
        self.half = (MK.lib_t() is not None) if half is None else bool(half and MK.lib_t() is not None)
        # IV_MPP8: int-v3 GEMMs (fp16 tile path) as int8 x int8 -> int32 on the neural accelerators; the kernels then write the
        # GEMM inputs as int8 into the fp32 buffers (lib(mpp8=True)), so this engine never reads those as fp32
        self._mppk = mpp_lib() if (MPP8 and self.half and getattr(m, "q8", None) is not None) else None
        self._mpp8 = self._mppk is not None
        self.libs = [lib(hk, (self.nqh, self.dm, ff), self.dblk, self._mpp8) for hk, ff in zip(hks, self.ffs)]   # per layer (SRC as is: lib())
        self.lib0 = self.libs[0]                     # shape-free kernels (gemv8, head_cdf): any of the model's libraries
        self.w16 = {}
        if self.half:
            for p in m.layers:
                for n in ("qkv", "o", "gu", "down"):
                    lin = p[n]
                    self.w16[id(lin)] = torch.cat(lin.wt, 0).t().to(torch.float16).contiguous()   # [N, K]

        if getattr(m, "pairs", None):                      # token pairs: code over every token and pair until an archive packs its own
            self.set_full_pack()

    def new_cache(self, B, S):
        return MCache(B, S, self.m.win, self.dev)

    def _buf(self, key, shape, dtype):
        """A contiguous [shape] view of one growable flat buffer per (key, dtype): the row count changes every step in
        rows mode, and a buffer per shape would pile up."""
        b = getattr(self, "_bufs", None)
        if b is None:
            b = self._bufs = {}
        k = (key, dtype)
        n = 1
        for d in shape:
            n *= int(d)
        if k not in b or b[k].numel() < n:
            b[k] = torch.empty(max(n, 1), dtype=dtype, device=self.dev)
        return b[k][:n].view(*shape)

    def _gemm(self, lin, X, B, key, kchunk=0):
        """fp32 chunk partials [kc, B, N] of X [B, K] . W (each chunk of <= 1024 inner terms: exact). kchunk: chunks of
        exactly kchunk terms (a divisor of 1024 and K; the block-scaled down GEMM: 128, partial c = block c)."""
        if ABL == "gemm":                                   # timing only: the previous call's output, no GEMM
            self._gl = getattr(self, "_gl", {})
            k = (id(lin), B)
            if k in self._gl:
                return self._gl[k]
            r = self._gemm_h(lin, X, B, key, kchunk) if self.half else None
            self._gl[k] = (r[0].clone(), r[1])
            return self._gl[k]
        if self.half:
            return self._gemm_h(lin, X, B, key, kchunk)
        if kchunk:
            assert 1024 % kchunk == 0 and lin.K % kchunk == 0, (kchunk, lin.K)
            kc = lin.K // kchunk
            out = self._buf(key, (kc, B, lin.N), torch.float32)
            for c in range(kc):
                k0 = c * kchunk
                torch.matmul(X[:, k0:k0 + kchunk], lin.wt[k0 // 1024][k0 % 1024:k0 % 1024 + kchunk], out=out[c])
            return out, kc
        kc = len(lin.wt)
        out = self._buf(key, (kc, B, lin.N), torch.float32)
        for i, w in enumerate(lin.wt):
            torch.matmul(X[:, i * 1024:i * 1024 + w.shape[0]], w, out=out[i])
        return out, kc

    def _w8(self, lin):
        """int8 [N, K] copy of a layer's weights (from the fp16 tile copy: integers in [-127, 127])."""
        self._w8s = getattr(self, "_w8s", {})
        if id(lin) not in self._w8s:
            w = self.w16[id(lin)]
            assert float(w.abs().max()) <= 127
            self._w8s[id(lin)] = w.to(torch.int8).contiguous()
        return self._w8s[id(lin)]

    def _x(self, key, shape):
        """A GEMM input buffer fp32 [shape] and its fp16 twin (written by the same kernel); _gemm_h reads the twin."""
        X = self._buf(key, shape, torch.float32)
        X16 = self._buf(key + ".16", shape, torch.float16)
        self._twin = getattr(self, "_twin", {})
        self._twin[(X.data_ptr(), tuple(X.shape))] = X16
        return X, X16

    def _gemm_h(self, lin, X, B, key, kchunk=0):
        """As _gemm with the fp16 tile kernels of mps_kernels (tiles and K splits chosen as its _gemm_h, then every K
        chunk capped at 1024 terms; kchunk: every chunk exactly kchunk terms, no gemv8)."""
        MK, L = self.MK, self.MK.lib_t()
        N, K = lin.N, lin.K
        A = getattr(self, "_twin", {}).get((X.data_ptr(), tuple(X.shape)))
        if self._mpp8 and A is not None and X.is_contiguous() and B > GEMV_MAX:   # X holds the int8 input (WX under MPP8)
            KC = kchunk or 1024
            ks = -(-K // KC)
            C = self._buf(key + ".C", (ks, B, N), torch.float32)
            self._mppk.mpp_i8(X.view(-1).view(torch.int8)[:B * K], self._w8(lin), C, prm((B, N, K, KC), self.dev),
                              threads=_mgrid(N, B, ks), group_size=[128, 1, 1])
            return C, ks
        if A is None or not X.is_contiguous():
            A = self._buf(key + ".A", (B, K), torch.float16)
            A.copy_(X)
        if B <= GEMV_MAX and N % 16 == 0 and K % 4 == 0 and not kchunk:
            w8 = self._w8(lin)
            ks = -(-K // 1024)
            C = self._buf(key + ".C", (ks, B, N), torch.float32)
            self.lib0.gemv8(A, w8, C, prm((B, N, K), self.dev), threads=N // 16 * 128, group_size=128)
            return C, ks
        ks = 1
        if N <= 1024 and B <= 512:
            ks = MK.KS_NARROW if B <= 64 else 4
            tm, tn, sg, f = (32, 16, 1, L.gemm_hs_32x16) if B <= 32 else (64, 32, 2, L.gemm_hs_64x32s2)
        elif B <= 64 and MK.KS_WIDE > 1:
            ks = MK.KS_WIDE
            tm, tn, sg, f = (16, 16, 1, L.gemm_hs_16x16) if B <= 16 else (32, 16, 1, L.gemm_hs_32x16)
        else:
            tm, tn, sg, f = (16, 16, 1, L.gemm_hs_16x16) if B <= 16 else (32, 16, 1, L.gemm_hs_32x16) if B <= 64 else \
                (64, 32, 2, L.gemm_hs_64x32s2) if B <= 256 else (64, 32, 1, L.gemm_hs_64x32s1)
        ks = max(ks, -(-K // 1024))
        Kc = (-(-K // ks) + 31) // 32 * 32
        if kchunk:
            assert kchunk % 32 == 0 and K % kchunk == 0, (kchunk, K)
            Kc = kchunk
        assert Kc <= 1024
        ks = -(-K // Kc)
        C = self._buf(key + ".C", (ks, B, N), torch.float32)
        f(A, self.w16[id(lin)], C, B, N, K, Kc, threads=[N // tn * 32 * sg, (B + tm - 1) // tm, ks], group_size=[32 * sg, 1, 1])
        return C, ks

    @torch.no_grad()
    def step(self, tok, cache, pos):
        """tok int64 [B] at position pos -> X fp32 [B, 1024], the head's l2n input (iv2.IntV2M.logits takes it)."""
        m, dev, L = self.m, self.dev, lib()
        assert getattr(m, "hks", None) is None, "step (int-v2 B mode): 8 key / value heads in every layer"
        assert not self.dblk, "step (int-v2 B mode): no block-scaled D8 (rows mode: step_rows)"
        assert (self.nqh, self.dm) == SHAPE0[:2] and set(self.ffs) == {SHAPE0[2]}, "step (int-v2 B mode): Qwen3-0.6B shape"
        B = tok.shape[0]
        x = m.emb[tok.to(dev)].to(torch.int64).contiguous()
        X, X16 = self._x("Xq", (B, 1024))
        rs, rs0 = self._buf("rs", (B,), torch.int64), self._buf("rs0", (B,), torch.int64)
        Q = self._buf("Q", (B, 16, 128), torch.int64)
        O = self._buf("O", (B, 2048), torch.int64)
        h = self._buf("h", (B, 3072), torch.int64)
        Xh, Xh16 = self._x("Xh", (B, 1024))
        L.norm8(x, m.layers[0]["G1"], X, rs, rs0, prm((1024, 0, 0, 0), dev), X16, threads=B * 256, group_size=256)
        for l, p in enumerate(m.layers):
            acc, kc = self._gemm(p["qkv"], X, B, "aqkv")
            Sc = cache.n[l]
            L.qkv_post(acc, rs, rs0, p["qkv"].m, p["qkv"].sh, p["Gq"], p["Gk"], m.cos, m.sin, Q, cache.K[l], cache.V[l],
                       prm((kc, B, pos, cache.slot(l, pos), Sc, p["mq"], p["shq"], p["mk"], p["shk"]), dev),
                       threads=B * 32 * 128, group_size=128)
            n = min(pos + 1, Sc)
            S = self._buf("S", (B, 8, 2, Sc), torch.int32)
            assert not getattr(m, "head_win", None), "per-KV-head windows: rows mode only"
            L.attn(Q, cache.K[l], cache.V[l], S, O, prm((n, p["SH"], Sc), dev), threads=B * 8 * 256, group_size=256)
            A, A16 = self._x("A8", (B, 2048))
            L.req8_rows(O, p["ev"], A, rs, rs0, prm((2048, 0, 0), dev), A16, threads=B * 256, group_size=256)
            acc, kc = self._gemm(p["o"], A, B, "ao")
            Xn, Xn16 = self._x("Xn", (B, 1024))
            L.res_norm8(acc, rs, rs0, p["o"].m, p["o"].sh, x, p["G2"], Xn, rs, rs0, prm((kc, B, 0, 0, 0, 0, 0), dev), Xn16,
                        threads=B * 256, group_size=256)
            acc, kc = self._gemm(p["gu"], Xn, B, "agu")
            D, D16 = self._x("D8", (B, 3072))
            L.gu_silu(acc, rs, rs0, p["gu"].m, p["gu"].sh, m.sig, h, D, rs, rs0, prm((kc, B, 0, 0), dev), D16, threads=B * 256, group_size=256)
            acc, kc = self._gemm(p["down"], D, B, "adown")
            last = l == self.L - 1
            nxt, nxt16 = (Xh, Xh16) if last else self._x("Xq", (B, 1024))
            L.res_norm8(acc, rs, rs0, p["down"].m, p["down"].sh, x, p["G1"] if last else m.layers[l + 1]["G1"], nxt, rs, rs0,
                        prm((kc, B, iv2.T_HEAD, int(last), 0, 0, 0), dev), nxt16, threads=B * 256, group_size=256)
            X = nxt
        return Xh, x

    @torch.no_grad()
    def head_cdf(self, Xh, key, mode=0, rows=None, dl=None):
        """Xh fp32 [B, dm] (head input), key int64 [B] (b* for mode 0, the token for mode 1) -> int64 [B, 3]
        (symbol, cdf(s), cdf(s + 1)) by one fused kernel per row after the fp32 head matmul. Xh None and rows int64 [n]:
        rows of the previous call's head output (no new matmul); key then has n entries. dl int64 [n, 2] (v20 n-gram mixture,
        xplat/nmix_mac.py): per output row the packed draft column (-1 none) and weight L; head_cdf kernel only (not HCDF2)."""
        self._pm("host_between")
        m = self.m
        if Xh is not None:
            B = Xh.shape[0]
            if ABL == "headmm" and getattr(self, "_hacc", None) is not None and self._hacc.shape[-2] >= B:
                pass                                 # timing only: reuse the last head output
            elif HEAD16 and self.half and getattr(m, "q8", None) is not None:
                self._hacc, self._hld = self._head16(Xh, B), (self._pk["Np"] if self._pk is not None else self._hn)
            else:
                self._hacc = acc = self._buf("hacc", (B, m.V), torch.float32)
                torch.matmul(Xh, m.head_wt, out=acc)
                self._hld = 0
        acc = self._hacc
        n = key.shape[0]
        out = self._buf(f"hout{int(rows is not None)}", (n, 3), torch.int64)
        sel = rows.to(self.dev).contiguous() if rows is not None else out
        if dl is not None:
            assert not HCDF2, "n-gram mixture: head_cdf (IV_HCDF2=0) only"
            dlb = dl.to(self.dev).contiguous()
        else:
            dlb = out
        nmf = int(dl is not None)
        if getattr(m, "q8", None) is None:          # int-v2: per-column requant
            self.lib0.head_cdf(acc, m.head_m, m.head_half, m.head_sh, m.exp_cdf, key.to(self.dev).contiguous(), out,
                           prm((m.V, mode, int(rows is not None), 0, 0, 0, 0, 0, nmf), self.dev), sel, out, out, self._vmask_buf(), dlb,
                           threads=n * 1024, group_size=1024)
        elif ABL == "cdf":                           # timing only: no CDF / search
            pass
        elif self._pk is not None:                   # packed vocabulary (v17.5): V = P, packed keys / symbols
            pk = self._pk
            kd = key.to(self.dev).long()
            kp = pk["inv"][kd.clamp(0, pk["Vid"])].contiguous() if mode == 1 else kd.contiguous()
            pa = (acc, pk["mv"], pk["mv"], pk["mv"], m.exp_cdf, kp, out,
                  prm((pk["P"], mode, int(rows is not None), 1, m.mh, m.shh, self._hld, 0, nmf), self.dev),
                  sel, self._hrs, self._hrs0, self._vmask_buf())
            if HCDF2:
                self.lib0.head_cdf2(*pa, threads=n * 1024, group_size=1024)
            else:
                self.lib0.head_cdf(*pa, dlb, threads=n * 1024, group_size=1024)
            if mode == 1:
                out[:, 0] = kd
                out[:, 2] = torch.where(pk["ok"][kd.clamp(0, pk["Vid"])], out[:, 2], out[:, 1])
            else:
                out[:, 0] = pk["cols"][out[:, 0]]
        else:                                        # int-v3: int8 head, per-row multiplier from the head norm8's rowscale
            pa = (acc, m.head_mv, m.head_mv, m.head_mv, m.exp_cdf, key.to(self.dev).contiguous(), out,
                  prm((m.V, mode, int(rows is not None), 1, m.mh, m.shh, self._hld, int(self._vmask is not None), nmf), self.dev),
                  sel, self._hrs, self._hrs0, self._vmask_buf())
            if HCDF2:
                self.lib0.head_cdf2(*pa, threads=n * 1024, group_size=1024)
            else:
                self.lib0.head_cdf(*pa, dlb, threads=n * 1024, group_size=1024)
        self._pm("head_cdf")
        return out

    def head_cdf_np(self, Xh, key, mode, rows, dl=None):
        """head_cdf with host-side plumbing (IV_HPLUMB; Fable v20 item 2, same integers): key / rows / dl numpy int64, one upload
        (flat [key | rows | dl]), packed-key and symbol maps in numpy (no MPSGraph gathers / where around the kernel) -> numpy
        int64 [n, 3]. Packed int-v3 head path (set_vpack) only."""
        pk, m = self._pk, self.m
        assert pk is not None and not HCDF2
        if not hasattr(self, "_pk_np") or self._pk_np[0] is not pk:
            self._pk_np = (pk, pk["inv"].cpu().numpy(), pk["ok"].cpu().numpy(), pk["cols"].cpu().numpy())
        _, inv, okv, cols = self._pk_np
        key = np.asarray(key, np.int64); n = key.shape[0]
        kp = inv[np.clip(key, 0, pk["Vid"])] if mode == 1 else key
        flat = np.empty(4 * n, np.int64)
        flat[:n] = kp; flat[n:2 * n] = rows
        if dl is not None:
            flat[2 * n:] = np.asarray(dl, np.int64).reshape(-1)
        t = torch.from_numpy(flat).to(self.dev)
        kt, rt, dt = t[:n], t[n:2 * n], t[2 * n:]
        self._pm("host_between")
        if Xh is not None:
            B = Xh.shape[0]
            self._hacc, self._hld = self._head16(Xh, B), pk["Np"]
        acc = self._hacc
        out = self._buf("hout1", (n, 3), torch.int64)
        self.lib0.head_cdf(acc, pk["mv"], pk["mv"], pk["mv"], m.exp_cdf, kt, out,
                           prm((pk["P"], mode, 1, 1, m.mh, m.shh, self._hld, 0, int(dl is not None)), self.dev),
                           rt, self._hrs, self._hrs0, self._vmask_buf(), dt if dl is not None else out,
                           threads=n * 1024, group_size=1024)
        self._pm("head_cdf")
        r = out.cpu().numpy().copy()
        if mode == 1:
            r[:, 0] = key
            bad = ~okv[np.clip(key, 0, pk["Vid"])]
            r[bad, 2] = r[bad, 1]
        else:
            r[:, 0] = cols[r[:, 0]]
        return r

    def _head16(self, Xh, B):
        """int-v3 head X8 . W8 with the fp16 tile kernels, one K chunk of dm <= 1,024 (|sum| <= 127 * 127 * 1024 < 2^24: exact in
        fp32), over the int8 head padded to a multiple of 32 rows (110,784): fp32 [B, Np], half the bytes of head_wt."""
        m, MK = self.m, self.MK
        L = MK.lib_t()
        if not hasattr(self, "_hw16"):
            self._hw16 = m.head_w8.to(torch.float16).contiguous()               # [Np, dm]
            self._hn = self._hw16.shape[0]
            assert self._hn % 32 == 0 and self._hn >= m.V
        A = getattr(self, "_twin", {}).get((Xh.data_ptr(), tuple(Xh.shape)))
        tw = A is not None                           # Xh written by WX (int8 copy present under MPP8)
        if A is None:
            A = self._buf("hA", (B, self.dm), torch.float16)
            A.copy_(Xh)
        if self._pk is not None:                     # packed vocabulary: the GEMM over the present ids, no scatter
            pk = self._pk; Np = pk["Np"]
            C = self._buf("hacc16p", (1, B, Np), torch.float32)
            if self._mpp8 and tw and B > GEMV_MAX and Xh.is_contiguous():
                self._mppk.mpp_i8(Xh.view(-1).view(torch.int8)[:B * self.dm], pk["w8"], C, prm((B, Np, self.dm, 1024), self.dev),
                                  threads=_mgrid(Np, B, 1), group_size=[128, 1, 1])
            elif B <= GEMV_MAX:
                self.lib0.gemv8(A, pk["w8"], C, prm((B, Np, self.dm), self.dev), threads=Np // 16 * 128, group_size=128)
            else:
                tm, tn, sg, f = (16, 16, 1, L.gemm_hs_16x16) if B <= 16 else (32, 16, 1, L.gemm_hs_32x16) if B <= 64 else \
                    (64, 32, 2, L.gemm_hs_64x32s2) if B <= 256 else (64, 32, 1, L.gemm_hs_64x32s1)
                f(A, pk["w16"], C, B, Np, self.dm, self.dm, threads=[Np // tn * 32 * sg, (B + tm - 1) // tm, 1], group_size=[32 * sg, 1, 1])
            return C[0]
        N = self._hn
        if self._vmask is not None and HGATHER:      # vocab mask: only the present ids' columns (absent ones are never read)
            C = self._buf("hacc16", (1, B, N), torch.float32)
            idx, w8c, w16c = self._vmc
            Nc = w16c.shape[0]
            Cc = self._buf("hacc16c", (1, B, Nc), torch.float32)
            if B <= GEMV_MAX:
                self.lib0.gemv8(A, w8c, Cc, prm((B, Nc, self.dm), self.dev), threads=Nc // 16 * 128, group_size=128)
            else:
                tm, tn, sg, f = (16, 16, 1, L.gemm_hs_16x16) if B <= 16 else (32, 16, 1, L.gemm_hs_32x16) if B <= 64 else \
                    (64, 32, 2, L.gemm_hs_64x32s2) if B <= 256 else (64, 32, 1, L.gemm_hs_64x32s1)
                f(A, w16c, Cc, B, Nc, self.dm, self.dm, threads=[Nc // tn * 32 * sg, (B + tm - 1) // tm, 1], group_size=[32 * sg, 1, 1])
            C[0].index_copy_(1, idx, Cc[0][:, :idx.numel()])
            return C[0]
        if B <= GEMV_MAX:
            C = self._buf("hacc16", (1, B, N), torch.float32)
            self.lib0.gemv8(A, m.head_w8, C, prm((B, N, self.dm), self.dev), threads=N // 16 * 128, group_size=128)
            return C[0]
        tm, tn, sg, f = (16, 16, 1, L.gemm_hs_16x16) if B <= 16 else (32, 16, 1, L.gemm_hs_32x16) if B <= 64 else \
            (64, 32, 2, L.gemm_hs_64x32s2) if B <= 256 else (64, 32, 1, L.gemm_hs_64x32s1)
        C = self._buf("hacc16", (1, B, N), torch.float32)
        f(A, self._hw16, C, B, N, self.dm, self.dm, threads=[N // tn * 32 * sg, (B + tm - 1) // tm, 1], group_size=[32 * sg, 1, 1])
        return C[0]

    _vmask = None

    def set_vmask(self, present):
        """v15 GB archive active-vocabulary mask: present bool [>= V] (ids absent from the archive's coded tokens get logit
        -2^30 before the row max), or None to clear. int-v3 heads only."""
        if present is None:
            self._vmask = None
            return
        assert getattr(self.m, "q8", None) is not None, "vocab mask: int-v3 heads only"
        self._vmask = torch.from_numpy(np.ascontiguousarray(present[:self.m.V]).astype(np.int8)).to(self.dev)
        idx = torch.from_numpy(np.flatnonzero(present[:self.m.V]).astype(np.int64)).to(self.dev)
        pad = (-idx.numel()) % 32                       # tile kernels: rows a multiple of 32 (padding rows: copies of id 0, unused)
        gi = torch.cat([idx, idx[:1].expand(pad)]) if pad else idx
        self._vmc = (idx, self.m.head_w8.index_select(0, gi).contiguous(), self.m.head_w8.index_select(0, gi).to(torch.float16).contiguous())

    _pk = None

    def set_vpack(self, present):
        """v17.5 packed vocabulary (GB header flag 8; ilogs engine_intv3.set_pack): the head and the CDF run over the P present ids
        in increasing id order (packed index i = id cols[i]): logits from the head rows head_w8[cols] with multipliers head_mv[cols]
        (equal to the full head's for those ids), CDF floor 2 P (Bq = 2^30 - 2 P) and +2 j with the packed index j. head_cdf maps
        keys and symbols: mode 1 keys (true token / draft ids) -> inv[id], an absent id gets the empty interval [lo, lo) (never
        accepted); mode 0 symbols -> cols[s]. None clears."""
        if present is None:
            self._pk = None
            return
        m = self.m
        assert getattr(m, "q8", None) is not None and HEAD16, "packed vocabulary: int-v3 heads on the fp16 tile path only"
        self._vmask = None
        Vid = getattr(m, "Vid", m.V)                    # id space: V, or base + n with token pairs (ids >= V: pairs only)
        cols = torch.from_numpy(np.flatnonzero(present[:Vid]).astype(np.int64)).to(self.dev)
        P = int(cols.numel())
        pad = (-P) % 32                                 # tile kernels: rows a multiple of 32 (padding rows: copies of cols[0], never read)
        gi = torch.cat([cols, cols[:1].expand(pad)]) if pad else cols
        inv = torch.zeros(Vid + 1, dtype=torch.int64, device=self.dev)
        inv[cols] = torch.arange(P, device=self.dev)
        ok = torch.zeros(Vid + 1, dtype=torch.bool, device=self.dev)
        ok[cols] = True
        hw, hmv = getattr(m, "hid_w8", m.head_w8), getattr(m, "hid_mv", m.head_mv)   # head rows by id (pairs: pair.out at base + r)
        w8 = hw.index_select(0, gi).contiguous()
        self._pk = dict(P=P, Np=P + pad, cols=cols, inv=inv, ok=ok, w8=w8, w16=w8.to(torch.float16).contiguous(),
                        mv=hmv.index_select(0, gi).contiguous(), Vid=Vid)

    def _hwt(self, l):
        """Attention prm tail prm[15 .. 23]: per-KV-head windows of layer l (flag, window of KV heads 0 .. 7; meta "head_windows")."""
        hw = getattr(self.m, "head_win", None) or {}
        if l not in hw:
            return (0,) * 9
        W = self.m.win[l][0]
        return (1,) + tuple(hw[l].get(h, (W, 0))[0] for h in range(8))

    def set_full_pack(self):
        """Token pairs: the packed vocabulary of every token id < V and every pair (ilogs pairs.full_pack): its CDF equals
        intv3_ref 1b's over the V + n columns, so the test vector and the self-check run through it."""
        m = self.m
        present = np.zeros(m.Vid, dtype=bool); present[:m.V] = True; present[m.pbase:] = True
        self.set_vpack(present)

    def _vmask_buf(self):
        if self._vmask is not None:
            return self._vmask
        if not hasattr(self, "_vm1"):
            self._vm1 = torch.ones(1, dtype=torch.int8, device=self.dev)
        return self._vm1

    def new_rcache(self, slots, S, E=1):
        return RCache(slots, S, self.m.win, self.dev, E, k4=getattr(self.m, "k4", False), v4=V4_PROTO, hks=getattr(self.m, "hks", None))

    @torch.no_grad()
    def _pm(self, key):
        """Profiling mark (IV_PROF): GPU time since the previous mark of this step, summed into self.prof[key]."""
        if getattr(self, "_pon", False):
            torch.mps.synchronize(); t = time.perf_counter()
            self.prof[key] = self.prof.get(key, 0.0) + t - self._pt; self._pt = t

    def _grp(self):
        """Runs of rows on one slot (at most 4, consecutive positions), bucketed by run length: only the split-K attention
        layers read them, so they are built on first use in a step (none in the single-chunk steady state)."""
        if self._gsrc is not None:
            rslot, rpos = self._gsrc
            self._gsrc = None
            R = rslot.shape[0]
            sl, ps = rslot.tolist(), rpos.tolist()
            g0, gn = [], []
            for i in range(R):
                if gn and sl[i] == sl[g0[-1]] and gn[-1] < 4 and ps[i] == ps[i - 1] + 1:
                    gn[-1] += 1
                else:
                    g0.append(i); gn.append(1)
            if len(g0) < R:                              # buckets by group size: one kernel instance (fixed row count) each
                self._groups = [(nr, torch.tensor([x for x, y in zip(g0, gn) if y == nr], dtype=torch.int64).to(self.dev),
                                 torch.tensor([y for y in gn if y == nr], dtype=torch.int64).to(self.dev), gn.count(nr))
                                for nr in (1, 2, 3, 4) if gn.count(nr)]
        return self._groups

    def step_rows(self, tok, rslot, rpos, cache):
        """Rows mode: tok, rslot, rpos int64 [R] (token, cache slot, position of each row) -> head input Xh fp32 [R, dm].
        A slot's rows of one step must have distinct positions; positions below them must be in the cache already."""
        m, dev, L = self.m, self.dev, self.libs[0]
        dm, nj = self.dm, self.nj
        R = tok.shape[0]
        self._pstep = getattr(self, "_pstep", -1) + 1
        self._pon = PROF > 0 and self._pstep % PROF == 0
        if self._pon:
            if not hasattr(self, "prof"): self.prof = {}
            torch.mps.synchronize(); self._pt = time.perf_counter()
            self.prof["steps"] = self.prof.get("steps", 0) + 1; self.prof["rows"] = self.prof.get("rows", 0) + R
        self._pmax = int(rpos.max())                    # host tensor: no sync
        self._groups, self._gsrc = None, ((rslot, rpos) if (GROUP and R > 1) else None)   # built on first use (_grp)
        rslot, rpos = rslot.to(dev).contiguous(), rpos.to(dev).contiguous()
        v3 = getattr(m, "q8", None) is not None
        if v3 and EMB8 and m.emb_m.dtype == torch.int64 and m.emb_w8.dtype == torch.int8:
            x = self._buf("xemb", (R, dm), torch.int64)       # embedding rows by id (token pairs: pair.in rows at base + r)
            L.embed8(m.emb_w8, m.emb_m, tok.to(dev), x, prm((-(16 + m.E),), dev), threads=R * dm, group_size=256)
        else:
            x = (m.embed(tok) if v3 else m.emb[tok.to(dev)].to(torch.int64)).contiguous()
        X, X16 = self._x("Xq", (R, dm))
        rs, rs0 = self._buf("rs", (R,), torch.int64), self._buf("rs0", (R,), torch.int64)
        Q = self._buf("Q", (R, self.nqh, 128), torch.int64)
        O = self._buf("O", (R, self.ow), torch.int64)
        h = self._buf("h", (R, max(self.ffs)), torch.int64)       # gu_silu scratch, rows of the layer's width
        Xh, Xh16 = self._x("Xh", (R, dm))
        st = lambda p: p.get("static", (0, 0, 0, 0))  # noqa: E731
        p0 = m.layers[0]
        L.norm8(x, p0["G1"], X, rs, rs0, prm((dm, st(p0)[0], *(p0["n1"] if st(p0)[0] else (0, 0))), dev), X16,
                threads=R * 256, group_size=256)
        q8 = int(bool(v3 and m.q8))
        for l, p in enumerate(m.layers):
            if FLUSH and l and l % FLUSH == 0:             # experiment: an event record (commit?) so the GPU starts while later layers encode
                torch.mps.Event().record()
            hk = cache.hk[l]
            L = self.libs[l]                               # the layer's key / value heads and MLP width (SRC NKV, FFW)
            self._pm("embed_norm" if l == 0 else "res_norm")
            acc, kc = self._gemm(p["qkv"], X, R, "aqkv")
            self._pm("gemm_qkv")
            ns, ring, w = cache.n[l], int(cache.ring[l]), m.win[l]
            L.qkv_post_r(acc, rs, rs0, p["qkv"].m, p["qkv"].sh, p["Gq"], p["Gk"], m.cos, m.sin, Q, cache.K[l], cache.V[l],
                         cache.kpos[l], rslot, rpos,
                         prm((kc, R, ring, w[1] if ring else 0, cache.Wr[l], ns, p["mq"], p["shq"], p["mk"], p["shk"],
                              int(cache.k4[l]), int(cache.v4[l])), dev), cache.M[l], cache.Ek[l], cache.Mv[l],
                         threads=R * (self.nqh + 2 * hk) * 128, group_size=128)
            self._pm("qkv_post")
            S = self._buf("Sr", (R, nj, 2, ns), torch.int32)
            pmax = self._pmax                                   # an upper bound on the rows' positions (host side)
            nk = ns if ring else min(pmax + 1, ns)
            if nk > SPLIT_MIN:        # long global layer: blocks of SPLIT_CHUNK keys
                C = min(SPLIT_MAX, -(-nk // SPLIT_CHUNK))
            else:                     # short or ring: split only to fill the GPU (about SPLIT_TG threadgroups), >= 256 keys a block
                C = max(1, min(-(-nk // 256), -(-SPLIT_TG // (R * nj)), SPLIT_MAX))
            if GRING and ring and GROUP and self._grp() is not None:
                C = max(C, GRING)     # ring layers with draft rows: the grouped kernels (the window read once per slot)
            k4l = int(cache.k4[l]) * (2 if K4P else 1) or (3 if F32 else 0)   # 1 K4, 2 packed K4 scores, 3 K8 with fp32 FMAs
            A, A16 = self._x("A8", (R, self.ow))
            fa = (int(st(p)[2]) * FUSE_A, p.get("sa", 0))    # static a-site: the attention kernel writes A8 (no req8_rows)
            ap = (p["SH"] + 8 * int(k4l in (1, 2)), ns, ring, w[0] if w else 0, w[1] if w else 0, int(w is not None), q8)   # K4: shift SH + 8 - e
            if C == 1 and ABL == "ring":
                pass                                        # timing only: no attention in single-chunk (ring) layers
            elif C == 1:
                (L.attn_rw if WIDE_S and MMA_PV == 2 and not cache.v4[l] else L.attn_rv if MMA_PV == 2 and not cache.v4[l] else L.attn_r)(Q, cache.K[l], cache.V[l], S, O, cache.kpos[l], rslot, rpos, prm(ap + (0, 0, k4l) + fa + (int(cache.v4[l]), RSPARSE, TGS) + self._hwt(l), dev),
                         cache.M[l], cache.Ek[l], p["ev"], A, A16, rs, rs0, cache.Mv[l], threads=R * nj * 256, group_size=256)
            else:
                chunk = -(-nk // C)
                grp = self._grp() if (GROUP and not cache.v4[l] and k4l in (0, 1) and chunk <= 8192) else None
                pr = prm(ap + (C, chunk, k4l) + fa + (int(cache.v4[l]), GORD, R) + self._hwt(l), dev)
                Mp = self._buf("Mp", (R, nj, C, 2), torch.int64)
                Ap = self._buf("Ap", (R, nj, C, 256), torch.int64)
                Lp = self._buf("Lp", (R, nj, C, 2), torch.int64)
                if grp is not None:
                    for nr, gg0, ggn, G in grp:
                        pg = prm(ap + (C, chunk, k4l) + fa + (P32 | 2 * GF32 | 4 * SPARSE, GORD, G) + self._hwt(l), dev)
                        if ABL != "s1g": getattr(L, f"attn_s1g_{nr}")(Q, cache.K[l], S, Mp, cache.kpos[l], rslot, rpos, pg, cache.M[l], cache.Ek[l],
                                                                     gg0, ggn, threads=G * nj * C * 256, group_size=256)
                    for nr, gg0, ggn, G in grp:
                        pg = prm(ap + (C, chunk, k4l) + fa + (P32 | 2 * GF32 | 4 * SPARSE, GORD, G) + self._hwt(l), dev)
                        if ABL != "s2g": getattr(L, f"attn_s2g_{nr}")(Q, cache.V[l], S, Mp, Ap, Lp, rslot, rpos, pg, gg0, ggn,
                                                                     threads=G * nj * C * 256, group_size=256)
                elif ABL != "s1": (L.attn_s1w if WIDE_S else L.attn_s1)(Q, cache.K[l], S, Mp, cache.kpos[l], rslot, rpos, pr, cache.M[l], cache.Ek[l],
                          threads=R * nj * C * 256, group_size=256)
                if grp is None and ABL != "s2": (L.attn_s2x if ABL == "pv" else L.attn_s2m if MMA_PV == 1 and not cache.v4[l] else L.attn_s2v if MMA_PV == 2 and not cache.v4[l] else L.attn_s2)(Q, cache.V[l], S, Mp, Ap, Lp, rslot, rpos, pr, cache.Mv[l], threads=R * nj * C * 256, group_size=256)
                L.attn_s3(Ap, Lp, O, pr, p["ev"], A, A16, rs, rs0, threads=R * nj * 256, group_size=256)
            self._pm(("attn_ring" if ring else "attn_global") + ("_1" if C == 1 else "_split"))
            if not fa[0]:
                L.req8_rows(O, p["ev"], A, rs, rs0, prm((self.ow, st(p)[2], p.get("sa", 0)), dev), A16, threads=R * 256, group_size=256)
            self._pm("req8")
            fo = bool(FUSEO and self._mpp8 and NORMI and not REGN and st(p)[1] and R > GEMV_MAX and ABL != "gemm" and A.is_contiguous()
                      and (A.data_ptr(), tuple(A.shape)) in getattr(self, "_twin", {}) and p["o"].K <= 131072 and x.is_contiguous())
            if fo:             # IV_FUSEO: x += o GEMM in the MPP epilogue; res_norm8 only norms (prm[6] = 1)
                lin = p["o"]
                self._mppk.mpp_i8o(A.view(-1).view(torch.int8)[:R * lin.K], self._w8(lin), x, rs, rs0, lin.m, lin.sh,
                                   prm((R, lin.N, lin.K), dev), threads=_mgrid(lin.N, R, 1), group_size=[128, 1, 1])
                acc, kc = x, 0
            else:
                acc, kc = self._gemm(p["o"], A, R, "ao")
            self._pm("gemm_o")
            Xn, Xn16 = self._x("Xn", (R, dm))
            L.res_norm8(acc, rs, rs0, p["o"].m, p["o"].sh, x, p["G2"], Xn, rs, rs0, prm((kc, R, 0, 2 if st(p)[1] else 0, *(p["n2"] if st(p)[1] else (0, 0)), int(fo)), dev), Xn16,
                        threads=R * 256, group_size=256)
            self._pm("res_norm")
            fg = bool(FUSEGU and self._mpp8 and self.dblk == 128 and R > GEMV_MAX and ABL != "gemm" and self.ffs[l] % 128 == 0
                      and self.decap <= 24 and p["gu"].K <= 131072      # int v (127 << ecap < 2^31); one int32 run (K 127^2 < 2^31)
                      and (Xn.data_ptr(), tuple(Xn.shape)) in getattr(self, "_twin", {}) and Xn.is_contiguous())
            if not fg:
                acc, kc = self._gemm(p["gu"], Xn, R, "agu")
            self._pm("gemm_gu")
            D, D16 = self._x("D8", (R, self.ffs[l]))
            if fg:             # IV_FUSEGU: GEMM + silu + block D8 in one MPP kernel (same integers as gemm_gu + gu_silub)
                lin, F = p["gu"], self.ffs[l]
                Eb = self._buf("Eb", (R, F // self.dblk), torch.int64)
                self._mppk.mpp_i8gu(Xn.view(-1).view(torch.int8)[:R * lin.K], self._w8(lin), D.view(-1).view(torch.int8), D16, Eb, rs, rs0,
                                    lin.m, lin.sh, m.sig, prm((R, F, lin.K, self.dblk, self.decap, int(not FUSEDOWN)), dev),
                                    threads=[F // 128 * 128, -(-R // 64), 1], group_size=[128, 1, 1])
            elif self.dblk:      # block-scaled D8: an exponent per row and 128 channels (rs = 1, rs0 = 0 for the down GEMM)
                Eb = self._buf("Eb", (R, self.ffs[l] // self.dblk), torch.int64)
                L.gu_silub(acc, rs, rs0, p["gu"].m, p["gu"].sh, m.sig, Eb, D, prm((kc, R, self.decap), dev), D16,
                           threads=R * 256, group_size=256)
            else:
                L.gu_silu(acc, rs, rs0, p["gu"].m, p["gu"].sh, m.sig, h, D, rs, rs0, prm((kc, R, st(p)[3], p.get("sd", 0)), dev), D16,
                          threads=R * 256, group_size=256)
            self._pm("gu_silu")
            fd = int(bool(FUSEDOWN and self._mpp8 and self.dblk and R > GEMV_MAX and ABL != "gemm"
                          and (D.data_ptr(), tuple(D.shape)) in getattr(self, "_twin", {})))
            if fd:             # IV_FUSEDOWN: one int64 P [R, N] (block sums done in the GEMM), no fp32 partials
                lin = p["down"]
                acc = self._buf("Pdown", (R, lin.N), torch.int64)
                # IV_FUSEDX: the next norm is the int-v3 static norm (res_norm8b mode 2, NORMI): x += requant(P m, sh) in the GEMM
                fx = bool(FUSEDX and NORMI and not REGN and l < self.L - 1 and st(m.layers[l + 1])[0] and x.is_contiguous())
                self._mppk.mpp_i8b(D.view(-1).view(torch.int8)[:R * lin.K], self._w8(lin), acc, Eb, prm((R, lin.N, lin.K, self.dblk, int(fx)), dev),
                                   x, lin.m, lin.sh, threads=_mgrid(lin.N, R, 1), group_size=[128, 1, 1])
                fd = 2 if fx else 1
                kc = lin.K // self.dblk
            else:
                acc, kc = self._gemm(p["down"], D, R, "adown", self.dblk)
            self._pm("gemm_down")
            last = l == self.L - 1
            nxt, nxt16 = (Xh, Xh16) if last else self._x("Xq", (R, dm))
            if last:   # the head's input: int-v2 l2n (mode 1); int-v3 norm8 with Gf (mode 0, rs / rs0 kept for the head)
                Gn, md, nn = (m.Gf, 0, (0, 0)) if v3 else (p["G1"], 1, (0, 0))
            else:
                pn = m.layers[l + 1]
                Gn, md, nn = pn["G1"], 2 if st(pn)[0] else 0, pn["n1"] if st(pn)[0] else (0, 0)
            if self.dblk:
                assert kc == self.ffs[l] // self.dblk, (kc, self.ffs[l])
                L.res_norm8b(acc, Eb, p["down"].m, p["down"].sh, x, Gn, nxt, rs, rs0,
                             prm((kc, R, iv2.T_HEAD, md, *nn, fd), dev), nxt16, threads=R * 256, group_size=256)
            else:
                L.res_norm8(acc, rs, rs0, p["down"].m, p["down"].sh, x, Gn, nxt, rs, rs0,
                            prm((kc, R, iv2.T_HEAD, md, *nn, 0), dev), nxt16, threads=R * 256, group_size=256)
            X = nxt
        self._pm("res_norm")
        self._hrs, self._hrs0 = rs, rs0
        return Xh

    @torch.no_grad()
    def logits(self, Xh, rows=512):
        m = self.m
        return torch.cat([(torch.matmul(Xh[i:i + rows], m.head_wt).to(torch.int64) * m.head_m + m.head_half) >> m.head_sh
                          for i in range(0, Xh.shape[0], rows)])


def check_vector(model, vector, long=True, half=None):
    """The test vector through Metal decode steps (token by token, ring caches): logits and bounds hashes."""
    import json, time
    V = json.load(open(vector))
    m = iv2.IntV2M(model, "mps")
    e = IV2Metal(m, half)
    print("half GEMMs:", e.half, flush=True)
    ok = True
    for name in (("short", "long") if long else ("short",)):
        tok = torch.tensor(V[name]["tokens"])
        B, T = tok.shape
        c = e.new_cache(B, T)
        t0 = time.time()
        lgs = []
        nxt = torch.roll(tok, -1, 1)
        hc_ok = True
        for t in range(T):
            Xh, _ = e.step(tok[:, t], c, t)
            lgs.append(e.logits(Xh))
            lo_t, hi_t = m.bounds(lgs[-1], nxt[:, t])
            r1 = e.head_cdf(Xh, nxt[:, t], 1).clone()
            ra = e.head_cdf(Xh, lo_t, 0).clone()
            rb = e.head_cdf(Xh, hi_t - 1, 0).clone()
            want = torch.stack([nxt[:, t].to(lo_t.device), lo_t, hi_t], 1)
            hc_ok &= bool(torch.equal(r1, want) and torch.equal(ra, want) and torch.equal(rb, want))
        lg = torch.stack(lgs, 1).reshape(B * T, -1)
        lo, hi = m.bounds(lg, torch.roll(tok, -1, 1).reshape(-1))
        torch.mps.synchronize()
        r = dict(logits=iv2.sha(lg, "<i4") == V[name]["cpu"]["logits"], bounds=iv2.sha(torch.stack([lo, hi])) == V[name]["cpu"]["bounds"],
                 head_cdf=hc_ok)
        ok &= all(r.values())
        print(name, r, f"{time.time() - t0:.1f} s for {T} steps of {B} rows", flush=True)
    print("IV2_METAL_OK" if ok else "IV2_METAL_FAIL")
    return ok


load_model = iv2.load_model


def check_rows(model, vector, E=4, slots=2, wrong=0.3, seed=0, k4=False, split=False):
    """Rows mode as speculative decoding uses it: the test vector's rows as streams in `slots` cache slots (refilled when
    a stream ends), E rows per stream and step (its token and E - 1 drafts: the true next tokens, each replaced by a wrong
    one with probability `wrong`). Rows up to the first wrong draft are valid; their (token, lo, hi) must equal the
    vector's bounds at those positions, every position exactly once."""
    import json, time
    import numpy as np
    V = json.load(open(vector))
    m = load_model(model, "mps", k4=k4)
    e = IV2Metal(m)
    sets = ["split"] if split else ["short", "long"]                  # split: int-v4's 16K-token row (split-K attention)
    if not split and "sat" in V and V["sat"].get("cpu"):                 # 2026-12-10: a row whose residual saturates (+-(2^31 - 1))
        f = V["sat"]["tokens_file"]                                     # token ids in a side file (Linux path; else next to the model)
        f = f if os.path.exists(f) else os.path.join(os.path.dirname(os.path.abspath(model)), os.path.basename(f))
        V["sat"]["tokens"] = np.load(f).tolist()
        sets.append("sat")
    streams = [r for n in sets for r in V[n]["tokens"]]
    refs = [(V[n]["cpu"]["bounds"], len(V[n]["tokens"])) for n in sets]
    T = max(len(r) for r in streams)
    c = e.new_rcache(slots, T + E, E)
    print("ring layers:", sum(c.ring), "slots per ring layer:", c.n[c.ring.index(True)] if any(c.ring) else None,
          f"bytes per slot {c.bytes_per_slot() / 1e6:.1f} MB", flush=True)
    rng = np.random.default_rng(seed)
    got = [dict() for _ in streams]                       # stream -> {position: (tok, lo, hi)}
    pos = {}; queue = list(range(len(streams))); slot_of = {}
    free = list(range(slots))
    t0 = time.time(); steps = 0
    while queue or slot_of:
        while free and queue:
            st = queue.pop(0); sl = free.pop(); slot_of[st] = sl; pos[st] = 0; c.reset([sl])
        rows_tok, rows_slot, rows_pos, owner = [], [], [], []
        for st, sl in slot_of.items():
            row = streams[st]; p = pos[st]
            for k in range(E):
                q = p + k
                if q >= len(row):
                    break
                t = row[q]
                if k > 0 and rng.random() < wrong:
                    t = int(rng.integers(0, m.V))
                rows_tok.append(t); rows_slot.append(sl); rows_pos.append(q); owner.append((st, k))
        Xh = e.step_rows(torch.tensor(rows_tok), torch.tensor(rows_slot), torch.tensor(rows_pos), c)
        nxt = torch.tensor([streams[st][(pos[st] + k + 1) % len(streams[st])] for st, k in owner])
        r = e.head_cdf(Xh, nxt, 1).cpu().numpy()
        steps += 1
        adv = {}
        for i, (st, k) in enumerate(owner):
            row = streams[st]; p = pos[st]
            if k > 0 and rows_tok[i] != row[p + k]:
                adv.setdefault(st, k); continue
            if st in adv:
                continue
            got[st][p + k] = tuple(int(v) for v in r[i])
        for st in list(slot_of):
            n = sum(1 for (s2, k) in owner if s2 == st)
            pos[st] += adv.get(st, n)
            if pos[st] >= len(streams[st]):
                free.append(slot_of.pop(st))
    torch.mps.synchronize()
    ok = True
    k0 = 0
    for ref, n in refs:
        lo = [got[k0 + i][q][1] for i in range(n) for q in range(len(streams[k0 + i]))]
        hi = [got[k0 + i][q][2] for i in range(n) for q in range(len(streams[k0 + i]))]
        h = iv2.sha(torch.tensor([lo, hi]))
        ok &= h == ref
        k0 += n
    print(f"rows mode E={E} slots={slots}: {'IV2_ROWS_OK' if ok else 'IV2_ROWS_FAIL'} ({steps} steps, {time.time() - t0:.1f} s)", flush=True)
    return ok


if __name__ == "__main__":
    if "rows" in sys.argv[3:]:
        check_rows(sys.argv[1], sys.argv[2], k4="k4" in sys.argv[3:], split="split" in sys.argv[3:])
        sys.exit()
    check_vector(sys.argv[1], sys.argv[2], "short" not in sys.argv[3:], None if "fp32" not in sys.argv[3:] else False)
