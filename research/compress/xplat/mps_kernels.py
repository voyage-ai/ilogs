"""Metal kernels for the integer model on MPS (torch.mps.compile_shader): one kernel launch where the torch version
needs dozens of small int64 ops. Integer arithmetic only (Metal `long`: exact add, multiply, shift, division), so the
results equal intops.py's bit for bit; test_mps_kernels.py checks that. XPLAT_METAL=0 disables them.

normalize_rows: intops.normalize on rows of length d (one threadgroup of 256 threads per row).
qk_rope: IntModel.qk_norm (normalize to t, gain Q1.14, RoPE Q1.14) per head of 128, read in place from qkv.
silu_mul: IntModel.silu_mul, read in place from gu.
lin_n / lin_n32 / lin_u: the integer epilogues of IntModel.lin_n / lin_u, read from the fp32 GEMM output (exact
  integers below 2^24), written as int64 (int32 for the LM head).
cdf_search: xfast.search (symbol and CDF interval of one row; with the symbol given, intcdf.bounds_rows), one threadgroup per row: the condition cdf[j] <= T is
  monotone in j, so s = the number of j in [1, V - 1] that meet it, counted over chunks with a prefix scan of their sums.
softmax_c: IntModel._softmax for the prefill attention from the three fp32 score pieces (IntModel.attention_c's
  q = q2 2^10 + q1 2^5 + q0 split), causal mask, P written in fp32 for the P . [vh | vl] GEMM.
attn_decode: IntModel.attention for one new token per segment (T = 1) from the int16 cache, in integers: |q|, |k| < 2^15
  and 0 <= P <= 2^16 with sum P <= 2^16 + Sx / 2; P . v in fp32 from v = 256 vh + vl (|vh|, |vl| <= 2^7, sums < 2^24).
"""
import os
import torch

SRC = r"""
#include <metal_stdlib>
using namespace metal;

#define SMC 4096

inline long fshr(long x, long k) {            // floor(x / 2^k) for any sign (no implementation-defined >> on negatives)
    return x >= 0 ? (x >> k) : -((-x + ((1L << k) - 1)) >> k);
}
inline long bitlen(long m) {                   // bits of m >= 0 (count leading zeros of the 32-bit halves)
    const uint hi = (uint)((ulong)m >> 32), lo = (uint)(ulong)m;
    return hi ? 64 - (long)clz(hi) : 32 - (long)clz(lo);
}
inline long divp(long a, long b) {             // floor(a / b) for a >= 0, b > 0 (n < 2^62): float guesses corrected
    const float fb = (float)b;                 // with exact int64 remainders (Metal has no 64-bit divide instruction;
    long q = (long)((float)a / fb);            // the emulated one costs ~1 us per call in a kernel)
    long r = a - q * b;
    while (r < 0 || r >= b) {
        long dq = (long)floor((float)r / fb);
        if (dq == 0) dq = r < 0 ? -1 : 1;
        q += dq; r -= dq * b;
    }
    return q;
}
inline long isqrt(long n) {                    // floor(sqrt(n)), 0 <= n < 2^62; the float only picks the start (within a
    if (n <= 0) return 0;                      // few units of the root for n < 2^48), the loops make it exact
    long r = (long)sqrt((float)n);
    while (r * r > n) r--;
    while ((r + 1) * (r + 1) <= n) r++;
    return r;
}

kernel void div_floor(device const long* a [[buffer(0)]], device const long* b [[buffer(1)]], device long* q [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
    q[i] = a[i] / b[i];                        // a >= 0, b > 0: truncation = floor
}

inline long simd_sum_long(long v) {           // exact int64 sum over the simdgroup (shuffles of the two 32-bit halves)
    for (ushort o = 16; o > 0; o >>= 1) {
        uint lo = (uint)(ulong)v, hi = (uint)((ulong)v >> 32);
        lo = simd_shuffle_down(lo, o); hi = simd_shuffle_down(hi, o);
        v += (long)(((ulong)hi << 32) | (ulong)lo);
    }
    return v;                                   // valid in lane 0
}

// x [R, d] -> X [R, d], s [R], s0 [R]; prm = {d, t}. bitlen(max |x|) = max bitlen(|x|) (an int, simd_max); the sum of
// squares by simd_sum_long. One threadgroup of 256 threads (8 simdgroups) per row.
// s0, R = floor(t 2^30 / s) of normalize for row xr [d] (s, s0 written by thread 0). One threadgroup of 256.
template <typename PX, int NT = 256>
inline void norm_params(PX xr, long d, long t, uint row, uint tid, uint sg, uint ln, threadgroup long* red,
                        device long* s_out, device long* s0_out, thread long& s0, thread long& R) {
    int bl = 0;
    for (long i = tid; i < d; i += NT) { long a = xr[i]; a = a < 0 ? -a : a; bl = max(bl, (int)bitlen(a)); }
    bl = simd_max(bl);
    if (ln == 0) red[sg] = bl;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long b = red[0];
    for (uint i = 1; i < NT / 32; i++) b = red[i] > b ? red[i] : b;
    s0 = b - 18 > 0 ? b - 18 : 0;
    long n2 = 0;
    for (long i = tid; i < d; i += NT) { long v = fshr(xr[i], s0); n2 += v * v; }
    n2 = simd_sum_long(n2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ln == 0) red[sg] = n2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long n = 0;
    for (uint i = 0; i < NT / 32; i++) n += red[i];
    const long s = isqrt(n) + 1;
    R = divp(t << 30, s);
    if (tid == 0) { s_out[row] = s; s0_out[row] = s0; }
}

// x [R, d] -> X [R, d], s [R], s0 [R]; prm = {d, t}. bitlen(max |x|) = max bitlen(|x|) (an int, simd_max); the sum of
// squares by simd_sum_long. One threadgroup of 256 threads (8 simdgroups) per row.
template <typename TX>
inline void normalize_row(device const long* x, device TX* X, device long* s_out, device long* s0_out, long d, long t,
                          uint row, uint tid, uint sg, uint ln, threadgroup long* red) {
    device const long* xr = x + (long)row * d;
    long s0, R;
    norm_params(xr, d, t, row, tid, sg, ln, red, s_out, s0_out, s0, R);
    device TX* Xr = X + (long)row * d;
    for (long i = tid; i < d; i += 256) Xr[i] = (TX)fshr(fshr(xr[i], s0) * R + (1L << 29), 30);
}

// Half-GEMM input of a normalized row (see SRC_T / gemm_h): X fp32 and the split Xc half [K2], lst [4], lr [3] for the
// consuming Linear (dpos, hp = {K2, nD}). tg: 3 threadgroup ints + 8 for the clamped entries.
struct HSplit { device half* Xc; device int* lst; device int* lr; device const short* dpos; long K2, nD, wx; };   // wx: also write X fp32

template <typename PX, int NT = 256>
inline void normalize_row_h(PX x, device float* X, device long* s_out, device long* s0_out, long d,
                            long t, HSplit hs, uint row, uint tid, uint sg, uint ln, threadgroup long* red,
                            threadgroup atomic_int* cnt, threadgroup int* kr) {
    if (tid == 0) atomic_store_explicit(cnt, 0, memory_order_relaxed);
    PX xr = x + (long)row * d;
    long s0, R;
    norm_params<PX, NT>(xr, d, t, row, tid, sg, ln, red, s_out, s0_out, s0, R);
    device float* Xr = X + (long)row * d;
    device half* xc = hs.Xc + (long)row * hs.K2;
    for (long i = tid; i < d; i += NT) {
        const long v = fshr(fshr(xr[i], s0) * R + (1L << 29), 30);
        if (hs.wx) Xr[i] = (float)v;
        const int dd = hs.dpos[i];
        if (dd >= 0) {
            const long av = v < 0 ? -v : v;
            const half sgn = v < 0 ? -1.0h : 1.0h, hi = sgn * (half)(av & ~63L), lo = sgn * (half)(av & 63L);
            xc[i] = 0.0h;
            xc[d + 4 * dd] = hi; xc[d + 4 * dd + 1] = hi; xc[d + 4 * dd + 2] = lo; xc[d + 4 * dd + 3] = lo;
            continue;
        }
        const long c = v > 2048 ? 2048 : (v < -2048 ? -2048 : v);
        xc[i] = (half)c;
        if (c != v) {
            const int j = atomic_fetch_add_explicit(cnt, 1, memory_order_relaxed);
            if (j < 4) { kr[j] = (int)i; kr[4 + j] = (int)(v - c); }
        }
    }
    for (long j = d + 4 * hs.nD + tid; j < hs.K2; j += NT) xc[j] = 0.0h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        const int n = min(atomic_load_explicit(cnt, memory_order_relaxed), 3);
        hs.lst[row * 4] = n;
        for (int j = 0; j < 3; j++) { hs.lst[row * 4 + 1 + j] = j < n ? kr[j] : 0; hs.lr[row * 3 + j] = j < n ? kr[4 + j] : 0; }
    }
}

// GEMM output element (row, c) of an [R, N] gemm_h result plus its <= 3 clamped-entry terms (exact in int64)
// acc fp32 [ks, R, N]: split-K partial sums (ksp = {ks, R N}); each is an integer < 2^24, exact in fp32; added in int64
inline long acc_fix(device const float* acc, long row, long c, long N, device const int* lst, device const int* lr,
                    device const short* wT, device const long* ksp) {
    int ai = 0;                                  // ks <= 8 partials, each an integer below 2^24: the sum fits int32
    for (long j = 0; j < ksp[0]; j++) ai += (int)acc[j * ksp[1] + row * N + c];
    long a = ai;
    const int n = lst[row * 4];
    for (int j = 0; j < n; j++) a += (long)lr[row * 3 + j] * (long)wT[(long)lst[row * 4 + 1 + j] * N + c];
    return a;
}

#define HS_ARGS(B0) device half* Xc [[buffer(B0)]], device int* lst_o [[buffer(B0 + 1)]], device int* lr_o [[buffer(B0 + 2)]], \
    device const short* dpos [[buffer(B0 + 3)]], device const long* hp [[buffer(B0 + 4)]]
#define FIX_ARGS(B0) device const int* lst_i [[buffer(B0)]], device const int* lr_i [[buffer(B0 + 1)]], \
    device const short* wT [[buffer(B0 + 2)]]

kernel void normalize_rows_h(device const long* x [[buffer(0)]], device float* X [[buffer(1)]],
                             device long* s_out [[buffer(2)]], device long* s0_out [[buffer(3)]],
                             device const long* prm [[buffer(4)]], HS_ARGS(5),
                             uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long red[8];
    threadgroup atomic_int cnt;
    threadgroup int kr[8];
    HSplit hs = {Xc, lst_o, lr_o, dpos, hp[0], hp[1], hp[2]};
    normalize_row_h(x, X, s_out, s0_out, prm[0], prm[1], hs, row, tid, sg, ln, red, &cnt, kr);
}

kernel void normalize_rows(device const long* x [[buffer(0)]], device long* X [[buffer(1)]],
                           device long* s_out [[buffer(2)]], device long* s0_out [[buffer(3)]],
                           device const long* prm [[buffer(4)]],
                           uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long red[8];
    normalize_row<long>(x, X, s_out, s0_out, prm[0], prm[1], row, tid, sg, ln, red);
}

// as normalize_rows, X written as int16 (|X| <= t + sqrt(d) / 2 < 2^15) for the int16 GEMMs
kernel void normalize_rows_s(device const long* x [[buffer(0)]], device short* X [[buffer(1)]],
                             device long* s_out [[buffer(2)]], device long* s0_out [[buffer(3)]],
                             device const long* prm [[buffer(4)]],
                             uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long red[8];
    normalize_row<short>(x, X, s_out, s0_out, prm[0], prm[1], row, tid, sg, ln, red);
}

// as normalize_rows, X written as fp32 (|X| <= t + sqrt(d) / 2 < 2^24: exact)
kernel void normalize_rows_f(device const long* x [[buffer(0)]], device float* X [[buffer(1)]],
                             device long* s_out [[buffer(2)]], device long* s0_out [[buffer(3)]],
                             device const long* prm [[buffer(4)]],
                             uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long red[8];
    normalize_row<float>(x, X, s_out, s0_out, prm[0], prm[1], row, tid, sg, ln, red);
}

// qkv [B*T, stride] -> out [B*T, h, 128]: rows (bt, head) read at qkv[bt, off + 128 head : +128].
// prm = {stride, off, h, T, pos0, t}; threadgroups of 128 threads, one per (bt, head).
kernel void qk_rope(device const long* qkv [[buffer(0)]], device long* out [[buffer(1)]],
                    device const long* G [[buffer(2)]], device const short* cs [[buffer(3)]],
                    device const short* sn [[buffer(4)]], device const long* prm [[buffer(5)]],
                    uint row [[threadgroup_position_in_grid]], uint i [[thread_position_in_threadgroup]]) {
    threadgroup long red[128];
    threadgroup long Xs[128];
    threadgroup long sh[2];
    const long stride = prm[0], off = prm[1], h = prm[2], T = prm[3], pos0 = prm[4], t = prm[5];
    const long bt = row / h, head = row % h;
    const long x = qkv[bt * stride + off + head * 128 + i];
    red[i] = x < 0 ? -x : x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint w = 64; w > 0; w >>= 1) {
        if (i < w) red[i] = red[i] > red[i + w] ? red[i] : red[i + w];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (i == 0) { long b = bitlen(red[0]) - 18; sh[0] = b > 0 ? b : 0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long xs = fshr(x, sh[0]);
    red[i] = xs * xs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint w = 64; w > 0; w >>= 1) {
        if (i < w) red[i] += red[i + w];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (i == 0) sh[1] = divp(t << 30, isqrt(red[0]) + 1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long X = fshr(xs * sh[1] + (1L << 29), 30);
    Xs[i] = fshr(X * G[i] + (1L << 13), 14);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long pos = pos0 + bt % T;
    const uint j = i & 63;
    const long c = cs[pos * 64 + j], sv = sn[pos * 64 + j];
    const long a = Xs[j], b = Xs[j + 64];
    out[(long)row * 128 + i] = i < 64 ? fshr(a * c - b * sv + (1L << 13), 14) : fshr(b * c + a * sv + (1L << 13), 14);
}

// Decode attention, one threadgroup of 512 threads (16 simdgroups) per (b, kv head hk), query heads 2 hk + j.
// q [B, 16, 128] int64; K, V int16 [B, maxlen, 8, 128]; keys 0 .. Sx - 1 (Sx <= ATT_MAXS); out [B, 2048] int64.
// Scores: a simdgroup per key, lane l holds dims 4l .. 4l + 3; every partial sum of q . k is a sum over a subset of
// dims, so |.| <= ||q|| ||k|| < 2^30 (Cauchy-Schwarz) and int32 (simd_sum) is exact. P . V: also a simdgroup per
// key, in fp32 from v = 256 vh + vl (exact by the bound on sum P; see below), 16 partial sums combined at the end.
#define ATT_MAXS 1536
inline void attn_decode_core(device const long* q, device const short* K, device const short* V,
                             device const long* exp_att, device long* out, long maxlen, long Sx, long M, long S,
                             uint g, uint tid, uint sg, uint ln, threadgroup int* sc0, threadgroup int* sc1,
                             threadgroup long* red0, threadgroup long* red1, threadgroup float* fr) {
    const long b = g / 8, hk = g % 8;
    device const long* q0p = q + (b * 16 + hk * 2) * 128 + 4 * ln;
    const int4 q0 = int4(q0p[0], q0p[1], q0p[2], q0p[3]);
    const int4 q1 = int4(q0p[128], q0p[129], q0p[130], q0p[131]);
    device const short* kb = K + (b * maxlen * 8 + hk) * 128 + 4 * ln;
    for (long s = sg; s < Sx; s += 16) {
        const int4 k = int4(*(device const short4*)(kb + s * 1024));
        const int a0 = simd_sum(q0.x * k.x + q0.y * k.y + q0.z * k.z + q0.w * k.w);
        const int a1 = simd_sum(q1.x * k.x + q1.y * k.y + q1.z * k.z + q1.w * k.w);
        if (ln == 0) { sc0[s] = a0; sc1[s] = a1; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int m0 = -(1 << 30) - 1, m1 = -(1 << 30) - 1;
    for (long s = tid; s < Sx; s += 512) { m0 = max(m0, sc0[s]); m1 = max(m1, sc1[s]); }
    m0 = simd_max(m0); m1 = simd_max(m1);
    if (ln == 0) { red0[sg] = m0; red1[sg] = m1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m0 = (int)red0[0]; m1 = (int)red1[0];
    for (uint w = 1; w < 16; w++) { m0 = max(m0, (int)red0[w]); m1 = max(m1, (int)red1[w]); }
    int e0 = 0, e1 = 0;                          // sum of e <= Sx 2^15 < 2^31
    for (long s = tid; s < Sx; s += 512) {
        long d0 = (long)m0 - sc0[s], d1 = (long)m1 - sc1[s];
        d0 = d0 < 2147483647L ? d0 : 2147483647L; d1 = d1 < 2147483647L ? d1 : 2147483647L;
        long i0 = (d0 * M) >> S, i1 = (d1 * M) >> S;
        const int x0 = (int)exp_att[i0 < 4095 ? i0 : 4095], x1 = (int)exp_att[i1 < 4095 ? i1 : 4095];
        sc0[s] = x0; sc1[s] = x1;
        e0 += x0; e1 += x1;
    }
    e0 = simd_sum(e0); e1 = simd_sum(e1);
    if (ln == 0) { red0[16 + sg] = e0; red1[16 + sg] = e1; }    // own slots: the max slots may still be read
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long E0 = 0, E1 = 0;
    for (uint w = 0; w < 16; w++) { E0 += red0[16 + w]; E1 += red1[16 + w]; }
    const long r0 = divp(1L << 44, E0), r1 = divp(1L << 44, E1);
    // no barrier: each thread rescales the sc entries it wrote itself (same s = tid + 512 j)
    for (long s = tid; s < Sx; s += 512) {
        sc0[s] = (int)(((long)sc0[s] * r0 + (1L << 27)) >> 28);
        sc1[s] = (int)(((long)sc1[s] * r1 + (1L << 27)) >> 28);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // P . V: a simdgroup per key (lane ln: dims 4 ln .. 4 ln + 3, one coalesced short4 load), P unsplit against
    // v = 256 vh + vl in fp32 (sum P |v piece| <= 2^7 (2^16 + Sx / 2) < 2^24 for Sx < 2^17: exact in any order)
    device const short* vb = V + (b * maxlen * 8 + hk) * 128 + 4 * ln;
    float4 ah0 = 0, al0 = 0, ah1 = 0, al1 = 0;
    for (long s = sg; s < Sx; s += 16) {
        const int pi0 = sc0[s], pi1 = sc1[s];
        if ((pi0 | pi1) == 0) continue;              // P = 0 in both heads: skip the V row (uniform per simdgroup)
        const int4 v = int4(*(device const short4*)(vb + s * 1024));
        const int4 vh = (v + 128) >> 8, vl = v - (vh << 8);
        const float p0 = (float)pi0, p1 = (float)pi1;
        const float4 fh = float4(vh), fl = float4(vl);
        ah0 = fma(p0, fh, ah0); al0 = fma(p0, fl, al0); ah1 = fma(p1, fh, ah1); al1 = fma(p1, fl, al1);
    }
    // 16 simdgroups -> 4 slots of [head][piece][128] floats in 4 rounds (sums of integers < 2^24: exact)
    for (uint rnd = 0; rnd < 4; rnd++) {
        if (sg / 4 == rnd) {
            threadgroup float* f = fr + (sg % 4) * 512 + 4 * ln;
            for (uint c = 0; c < 4; c++) {
                const float x0 = ah0[c], x1 = al0[c], x2 = ah1[c], x3 = al1[c];
                if (rnd == 0) { f[c] = x0; f[128 + c] = x1; f[256 + c] = x2; f[384 + c] = x3; }
                else { f[c] += x0; f[128 + c] += x1; f[256 + c] += x2; f[384 + c] += x3; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 256) {
        const uint j = tid >> 7, i = tid & 127;
        float h = 0, l = 0;
        for (uint k = 0; k < 4; k++) { h += fr[k * 512 + j * 256 + i]; l += fr[k * 512 + j * 256 + 128 + i]; }
        out[b * 2048 + (hk * 2 + j) * 128 + i] = (long)h * 256 + (long)l;
    }}

kernel void attn_decode(device const long* q [[buffer(0)]], device const short* K [[buffer(1)]],
                        device const short* V [[buffer(2)]], device const long* exp_att [[buffer(3)]],
                        device long* out [[buffer(4)]], constant long& maxlen [[buffer(5)]], constant long& Sx [[buffer(6)]],
                        constant long& M [[buffer(7)]], constant long& S [[buffer(8)]],
                        uint g [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup int sc[2][ATT_MAXS];
    threadgroup long red[2][32];
    threadgroup float fr[2048];
    attn_decode_core(q, K, V, exp_att, out, maxlen, Sx, M, S, g, tid, sg, ln, sc[0], sc[1], red[0], red[1], fr);
}

// attn_decode, then normalize_h of the output row in the same launch: each of the 8 threadgroups of row b writes its
// 256 outputs, the last one to finish (device counter cnt[b], reset by it) normalizes the row for the o projection
// (normalize_row_h with 512 threads: X, s, s0 and the half split hs). Same integers as attn_decode + normalize_rows_h.
kernel void attn_decode_nh(device const long* q [[buffer(0)]], device const short* K [[buffer(1)]],
                           device const short* V [[buffer(2)]], device const long* exp_att [[buffer(3)]],
                           device long* out [[buffer(4)]], constant long& maxlen [[buffer(5)]], constant long& Sx [[buffer(6)]],
                           constant long& M [[buffer(7)]], constant long& S [[buffer(8)]], device atomic_int* cnt [[buffer(9)]],
                           device float* X [[buffer(10)]], device long* s_out [[buffer(11)]], device long* s0_out [[buffer(12)]],
                           constant long& t [[buffer(13)]], HS_ARGS(14),
                           uint g [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup int sc[2][ATT_MAXS];
    threadgroup long red[2][32];
    threadgroup float fr[2048];
    threadgroup int last;
    threadgroup atomic_int ncl;
    threadgroup int kr[8];
    attn_decode_core(q, K, V, exp_att, out, maxlen, Sx, M, S, g, tid, sg, ln, sc[0], sc[1], red[0], red[1], fr);
    const uint b = g / 8;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        const int old = atomic_fetch_add_explicit(cnt + b, 1, memory_order_relaxed);
        last = old == 7;
        if (last) atomic_store_explicit(cnt + b, 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!last) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    HSplit hs = {Xc, lst_o, lr_o, dpos, hp[0], hp[1], hp[2]};
    normalize_row_h<device const long*, 512>(out, X, s_out, s0_out, 2048, t, hs, b, tid, sg, ln, red[0], &ncl, kr);
}

// lg int32 [R, V], tab [n], w, off [R] -> s, lo, hi [R]. 1024 threads per row, thread t owns j in [t C, t C + C).
kernel void cdf_search(device const int* lg [[buffer(0)]], device const long* tab [[buffer(1)]],
                       device const long* w [[buffer(2)]], device const long* off [[buffer(3)]],
                       device long* s_out [[buffer(4)]], device long* lo_out [[buffer(5)]], device long* hi_out [[buffer(6)]],
                       constant long& V [[buffer(7)]], constant long& ntab [[buffer(8)]],
                       device const long* tok [[buffer(9)]], constant long& given [[buffer(10)]],
                       uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long pre[1024];
    threadgroup long red[32];
    threadgroup long Pq[2];
    device const int* l = lg + (long)row * V;
    const long C = (V + 1023) / 1024, j0 = (long)t * C, j1 = min(j0 + C, V);
    int mx = -2147483647 - 1;
    for (long j = j0; j < j1; j++) mx = max(mx, l[j]);
    mx = simd_max(mx);
    if (ln == 0) red[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) { int m = (int)red[0]; for (uint i = 1; i < 32; i++) m = max(m, (int)red[i]); red[0] = m; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long M = red[0];
    long sum = 0;
    for (long j = j0; j < j1; j++) { long d = M - l[j]; sum += tab[d < ntab - 1 ? d : ntab - 1]; }
    pre[t] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint o = 1; o < 1024; o <<= 1) {          // inclusive scan
        long v = t >= o ? pre[t - o] : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pre[t] += v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const long tot = pre[1023];
    long k = (long)bitlen(tot) - 32; k = k > 0 ? k : 0;
    const long Cs = tot >> k, Bq = (1L << 30) - 2 * V;
    const long T = given ? 0 : (((off[row] + 1) << 30) - 1) / w[row];
    long run = t > 0 ? pre[t - 1] : 0; int cnt = 0;   // run = P[j] after adding e_j
    for (long j = j0; j < j1 && !given; j++) {
        long d = M - l[j]; run += tab[d < ntab - 1 ? d : ntab - 1];
        const long i = j + 1, r = T - 2 * i + 1;
        if (i <= V - 1 && r > 0 && (run >> k) * Bq < r * Cs) cnt++;
    }
    cnt = simd_sum(cnt);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ln == 0) red[sg] = cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) { long c = 0; for (uint i = 0; i < 32; i++) c += red[i]; red[0] = given ? tok[row] : c; Pq[0] = 0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long s = red[0];                            // need P[s - 1] (s >= 1) and P[s]
    if ((s >= 1 && s - 1 >= j0 && s - 1 < j1) || (s >= j0 && s < j1)) {
        long run2 = t > 0 ? pre[t - 1] : 0;
        for (long j = j0; j < j1 && j <= s; j++) {
            long d = M - l[j]; run2 += tab[d < ntab - 1 ? d : ntab - 1];
            if (j == s - 1) Pq[0] = run2;
            if (j == s) Pq[1] = run2;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        s_out[row] = s;
        lo_out[row] = s == 0 ? 0 : ((Pq[0] >> k) * Bq) / Cs + 2 * s;
        hi_out[row] = ((Pq[1] >> k) * Bq) / Cs + 2 * (s + 1);
    }
}

// Two-level cdf_search (same integers): the row is cut in NB blocks of BS tokens. cdf_bmax: block maxima of the logits;
// cdf_bsum: the row maximum M (from the block maxima) and each block's sum of e_j = tab[M - l_j]; cdf_find: one
// threadgroup per row scans the NB block sums, finds the block holding the symbol (the condition of cdf_search is
// monotone in i: P_i grows and r_i shrinks, so the counted i form a prefix and only the block where it turns false
// needs element sums), then scans that block. Grids: bmax / bsum (NB, R) threadgroups of 256; find R of 256.
kernel void cdf_bmax(device const int* lg [[buffer(0)]], device int* bmax [[buffer(1)]], constant long& V [[buffer(2)]],
                     constant long& BS [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint2 t2 [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint ln [[thread_index_in_simdgroup]]) {
    threadgroup int red[8];
    const uint t = t2.x;
    const uint NB = (uint)((V + BS - 1) / BS);
    device const int* l = lg + (long)tg.y * V;
    const long j0 = (long)tg.x * BS, j1 = min(j0 + BS, V);
    int mx = -2147483647 - 1;
    for (long j = j0 + t; j < j1; j += 256) mx = max(mx, l[j]);
    mx = simd_max(mx);
    if (ln == 0) red[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) { int m = red[0]; for (uint i = 1; i < 8; i++) m = max(m, red[i]); bmax[tg.y * NB + tg.x] = m; }
}
kernel void cdf_bsum(device const int* lg [[buffer(0)]], device const int* bmax [[buffer(1)]], device long* bsum [[buffer(2)]],
                     device const long* tab [[buffer(3)]], constant long& V [[buffer(4)]], constant long& BS [[buffer(5)]],
                     constant long& ntab [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint2 t2 [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long red[8];
    const uint t = t2.x;
    const uint NB = (uint)((V + BS - 1) / BS);
    int m = -2147483647 - 1;
    for (uint b = ln; b < NB; b += 32) m = max(m, bmax[tg.y * NB + b]);
    const long M = simd_max(m);                       // every simdgroup computes the row maximum
    device const int* l = lg + (long)tg.y * V;
    const long j0 = (long)tg.x * BS, j1 = min(j0 + BS, V);
    long sum = 0;
    for (long j = j0 + t; j < j1; j += 256) { const long d = M - l[j]; sum += tab[d < ntab - 1 ? d : ntab - 1]; }
    sum = simd_sum_long(sum);
    if (ln == 0) red[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) { long a = 0; for (uint i = 0; i < 8; i++) a += red[i]; bsum[tg.y * NB + tg.x] = a; }
}
#define CF_NB 128
kernel void cdf_find(device const int* lg [[buffer(0)]], device const int* bmax [[buffer(1)]], device const long* bsum [[buffer(2)]],
                     device const long* tab [[buffer(3)]], device const long* w [[buffer(4)]], device const long* off [[buffer(5)]],
                     device long* s_out [[buffer(6)]], device long* lo_out [[buffer(7)]], device long* hi_out [[buffer(8)]],
                     constant long& V [[buffer(9)]], constant long& BS [[buffer(10)]], constant long& ntab [[buffer(11)]],
                     device const long* tok [[buffer(12)]], constant long& given [[buffer(13)]],
                     uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long pb[CF_NB + 1];                   // exclusive prefix of the block sums; pb[NB] = total
    threadgroup long pre[256];
    threadgroup long sh[4];
    threadgroup int cnt_s[8];
    const uint NB = (uint)((V + BS - 1) / BS);
    int m = -2147483647 - 1;
    for (uint b = ln; b < NB; b += 32) m = max(m, bmax[row * NB + b]);
    const long M = simd_max(m);
    if (t == 0) {
        long a = 0;
        for (uint b = 0; b < NB; b++) { pb[b] = a; a += bsum[row * NB + b]; }
        pb[NB] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long tot = pb[NB];
    long k = (long)bitlen(tot) - 32; k = k > 0 ? k : 0;
    const long Cs = tot >> k, Bq = (1L << 30) - 2 * (long)V;
    const long T = given ? 0 : divp(((off[row] + 1) << 30) - 1, w[row]);
    long bs;                                          // the block holding the symbol
    if (given) bs = tok[row] / BS;
    else {
        int c = 0;                                    // blocks whose last i = end satisfies the condition
        if (t < NB) {
            const long i = min((long)(t + 1) * BS, (long)V), r = T - 2 * i + 1;
            c = (i <= V - 1 && r > 0 && (pb[t + 1] >> k) * Bq < r * Cs) ? 1 : 0;
        }
        c = simd_sum(c);
        if (ln == 0) cnt_s[sg] = c;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bs = 0;
        for (uint i = 0; i < 8; i++) bs += cnt_s[i];
    }
    // scan block bs: thread t owns elements [j0 + t C, j0 + t C + C)
    device const int* l = lg + (long)row * V;
    const long j0 = bs * BS, j1 = min(j0 + BS, (long)V), C = (BS + 255) / 256;
    const long a0 = j0 + (long)t * C, a1 = min(a0 + C, j1);
    long sum = 0;
    for (long j = a0; j < a1; j++) { const long d = M - l[j]; sum += tab[d < ntab - 1 ? d : ntab - 1]; }
    pre[t] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint o = 1; o < 256; o <<= 1) {              // inclusive scan
        const long v = t >= o ? pre[t - o] : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pre[t] += v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const long base = pb[bs] + (t > 0 ? pre[t - 1] : 0);
    long s;
    if (given) s = tok[row];
    else {
        long run = base; int cnt = 0;
        for (long j = a0; j < a1; j++) {
            const long d = M - l[j]; run += tab[d < ntab - 1 ? d : ntab - 1];
            const long i = j + 1, r = T - 2 * i + 1;
            if (i <= V - 1 && r > 0 && (run >> k) * Bq < r * Cs) cnt++;
        }
        cnt = simd_sum(cnt);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ln == 0) cnt_s[sg] = cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s = j0;
        for (uint i = 0; i < 8; i++) s += cnt_s[i];
    }
    if (s >= a0 && s < a1) {                          // P through s (Pq1) and through s - 1 (Pq1 - e_s)
        long run = base, es = 0;
        for (long j = a0; j <= s; j++) { const long d = M - l[j]; es = tab[d < ntab - 1 ? d : ntab - 1]; run += es; }
        sh[0] = run - es; sh[1] = run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        s_out[row] = s;
        lo_out[row] = s == 0 ? 0 : divp((sh[0] >> k) * Bq, Cs) + 2 * s;
        hi_out[row] = divp((sh[1] >> k) * Bq, Cs) + 2 * (s + 1);
    }
}

// xfast.VecDecoder.take + the unzip bookkeeping for one step, one thread per row b: narrow [low, high] to the symbol's
// interval [lo, hi) of 2^30, shift out the E1/E2 bits (n12) and the E3 bits (n3) with code bits read from the stream,
// flag a code outside the interval, store the symbol, and write the next window w = high - low + 1, off = code - low.
// Rows with lens[b] <= t are left as they are (their next input is the start token). Same integers as xfast.take.
inline long rc_read(device const uchar* bits, long L, long pos, long n) {   // n <= 32 bits at bit pos, big endian
    long win = 0;
    for (long i = 0; i < 7; i++) { long j = (pos >> 3) + i; j = j < L - 1 ? j : L - 1; win = (win << 8) | (long)bits[j]; }
    return (win >> (56 - (pos & 7) - n)) & ((1L << n) - 1);
}

kernel void rc_step(device const long* s [[buffer(0)]], device const long* lo [[buffer(1)]], device const long* hi [[buffer(2)]],
                    device long* st [[buffer(3)]], device uchar* bad [[buffer(4)]], device const uchar* bits [[buffer(5)]],
                    constant long& L [[buffer(6)]], device const long* lens [[buffer(7)]], constant long& t [[buffer(8)]],
                    device long* toks [[buffer(9)]], constant long& Tmax [[buffer(10)]], device long* cur [[buffer(11)]],
                    constant long& start [[buffer(12)]], device long* w_out [[buffer(13)]], device long* off_out [[buffer(14)]],
                    constant long& B [[buffer(15)]], uint b [[thread_position_in_grid]]) {
    if (b >= B) return;
    long low = st[b], high = st[B + b], code = st[2 * B + b], pos = st[3 * B + b];
    const long sym = s[b];
    toks[b * Tmax + t] = sym;
    if (lens[b] > t) {
        const long width = high - low + 1;
        const long a = (lo[b] * width) >> 30, bb = (hi[b] * width) >> 30, off = code - low;
        if (a >= bb || off < a || off >= bb) bad[b] = 1;
        high = low + bb - 1;
        low = low + a;
        const long n12 = 32 - bitlen(low ^ high);
        long keep = (1L << (32 - n12)) - 1;
        low = (low & keep) << n12;
        high = ((high & keep) << n12) | ((1L << n12) - 1);
        code = ((code & keep) << n12) | rc_read(bits + b * L, L, pos, n12);
        pos += n12;
        const long n3 = 31 - bitlen(~(low & ~high) & 2147483647L);
        keep = (1L << (31 - n3)) - 1;
        low = (low & 2147483648L) | ((low & keep) << n3);
        high = (high & 2147483648L) | ((high & keep) << n3) | ((1L << n3) - 1);
        code = (code & 2147483648L) | ((code & keep) << n3) | rc_read(bits + b * L, L, pos, n3);
        pos += n3;
        st[b] = low; st[B + b] = high; st[2 * B + b] = code; st[3 * B + b] = pos;
        cur[b] = sym;
    } else {
        cur[b] = start;
    }
    w_out[b] = high - low + 1;
    off_out[b] = code - low;
}

// m fp32 [G, 3R, Sx] (G = b * 8 groups; rows q2 | q1 | q0 pieces), row r = j T + t at position pos0 + t sees keys
// 0 .. pos0 + t. Out P fp32 [G, R, Sx] (0 where masked; P <= 2^16 is exact). 256 threads / row.
kernel void softmax_c(device const float* m [[buffer(0)]], device float* out [[buffer(1)]],
                      device const long* exp_att [[buffer(2)]], constant long& R [[buffer(3)]], constant long& T [[buffer(4)]],
                      constant long& Sx [[buffer(5)]], constant long& pos0 [[buffer(6)]], constant long& M [[buffer(7)]],
                      constant long& S [[buffer(8)]],
                      uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    // Rows of nv <= SMC keys: the combined score (|a| < 2^30, an int) is read from the three pieces once into
    // threadgroup memory, then replaced there by its exp_att value (< 2^31 / nv, as their int sum is exact).
    threadgroup long red[8];
    threadgroup int sc[SMC];
    const long G = row / R, r = row % R, nv = pos0 + r % T + 1;
    const bool cached = nv <= SMC;
    device const float* m2 = m + (G * 3 * R + r) * Sx;
    device const float* m1 = m2 + R * Sx;
    device const float* m0 = m1 + R * Sx;
    long mx = -(1L << 40);
    for (long s = tid; s < nv; s += 256) {
        const long a = (long)m2[s] * 1024 + (long)m1[s] * 32 + (long)m0[s];
        if (cached) sc[s] = (int)a;
        mx = a > mx ? a : mx;
    }
    // simd_max has no long overload; scores are below 2^30 in magnitude, so int is exact
    int mi = simd_max((int)(mx < -(1L << 31) ? -(1L << 31) : mx));
    if (ln == 0) red[sg] = mi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long M0 = red[0];
    for (uint i = 1; i < 8; i++) M0 = red[i] > M0 ? red[i] : M0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int es = 0;
    for (long s = tid; s < nv; s += 256) {
        const long a = cached ? (long)sc[s] : (long)m2[s] * 1024 + (long)m1[s] * 32 + (long)m0[s];
        long d = M0 - a; d = d < 2147483647L ? d : 2147483647L;
        long i = (d * M) >> S;
        const int e = (int)exp_att[i < 4095 ? i : 4095];
        if (cached) sc[s] = e;
        es += e;
    }
    es = simd_sum(es);
    if (ln == 0) red[sg] = es;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long E = 0;
    for (uint i = 0; i < 8; i++) E += red[i];
    const long rr = (1L << 44) / E;
    device float* pr = out + (G * R + r) * Sx;
    for (long s = tid; s < Sx; s += 256) {
        long P = 0;
        if (s < nv) {
            long e;
            if (cached) e = sc[s];
            else {
                const long a = (long)m2[s] * 1024 + (long)m1[s] * 32 + (long)m0[s];
                long d = M0 - a; d = d < 2147483647L ? d : 2147483647L;
                long i = (d * M) >> S;
                e = exp_att[i < 4095 ? i : 4095];
            }
            P = (e * rr + (1L << 27)) >> 28;
        }
        pr[s] = (float)P;
    }
}

// Q int64 [B, Tt, 8, 2, 128] queries t0 .. t0 + T - 1 -> fp32 [B, 8, 3R, 128] (R = 2T, row j T + t): pieces
// q >> 10 | (q >> 5) & 31 | q & 31 (floor shifts), the rows of the score GEMM.
kernel void q_pieces(device const long* Q [[buffer(0)]], device float* out [[buffer(1)]], constant long& T [[buffer(2)]],
                     constant long& t0 [[buffer(3)]], constant long& Tt [[buffer(4)]], uint k [[thread_position_in_grid]]) {
    const long R = 2 * T, d = k % 128, r = (k / 128) % R, g = k / (128 * R), b = g / 8, hk = g % 8, j = r / T, t = r % T;
    const long q = Q[((((b * Tt + t0 + t) * 8 + hk) * 2 + j) * 128) + d];
    device float* o = out + (g * 3 * R + r) * 128 + d;
    o[0] = (float)fshr(q, 10); o[R * 128] = (float)(fshr(q, 5) & 31); o[2 * R * 128] = (float)(q & 31);
}

// Half prefill attention (IntModel.attention_ph). Pieces are exact in half: q, k by sign and magnitude,
// q = s (256 a + b) -> qh = s a (|.| <= 127), ql = s b (|.| <= 255); v = 256 vh + vl (|vh| <= 128, -128 <= vl < 128);
// P = 256 ph + pl (ph <= 256, pl <= 255). Every GEMM sum is below 2^24 (see attention_ph).
// K, V int16 [B, maxlen, 8, 128] (first Sx positions) -> Kp half [B, 8, Sx, 256] = [kh | kl], Vt half [B, 8, 256, Sx]
// = [vh ; vl] (transposed). One thread per (b, hk, s, d).
kernel void kv_pieces(device const short* K [[buffer(0)]], device const short* V [[buffer(1)]], device half* Kp [[buffer(2)]],
                      device half* Vt [[buffer(3)]], constant long& maxlen [[buffer(4)]], constant long& Sx [[buffer(5)]],
                      uint3 tg [[threadgroup_position_in_grid]], uint3 tp [[thread_position_in_threadgroup]]) {
    // threadgroup (s block of 32 positions, g = b * 8 + hk) of 128 threads (d); V goes through a [256][32] tile so
    // the transposed Vt rows are written in runs of 32 positions
    threadgroup half tile[256][33];
    const uint d = tp.x, g = tg.z, s0 = tg.y * 32;
    const long b = g >> 3, hk = g & 7;
    const uint ns = min(32u, (uint)Sx - s0);
    for (uint k = 0; k < ns; k++) {
        const uint s = s0 + k;
        const long src = ((b * maxlen + s) * 8 + hk) * 128 + d;
        const int kv = K[src], v = V[src];
        const int ak = abs(kv);
        const half sk = kv < 0 ? -1.0h : 1.0h;
        device half* kp = Kp + ((long)g * Sx + s) * 256;
        kp[d] = sk * (half)(ak >> 8); kp[128 + d] = sk * (half)(ak & 255);
        const int vh = (v + 128) >> 8;
        tile[d][k] = (half)vh; tile[128 + d][k] = (half)(v - (vh << 8));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = d; idx < 256 * 32; idx += 128) {
        const uint row = idx >> 5, k = idx & 31;
        if (k < ns) Vt[((long)g * 256 + row) * Sx + s0 + k] = tile[row][k];
    }
}
kernel void q_pieces_h(device const long* Q [[buffer(0)]], device half* out [[buffer(1)]], constant long& T [[buffer(2)]],
                       constant long& t0 [[buffer(3)]], constant long& Tt [[buffer(4)]], uint3 p [[thread_position_in_grid]]) {
    const uint d = p.x, r = p.y, g = p.z, Tu = (uint)T;           // 32-bit index math (64-bit division is emulated)
    const long R = 2 * T, b = g >> 3, hk = g & 7, j = r / Tu, t = r - (uint)j * Tu;
    const long q = Q[((((long)b * Tt + t0 + t) * 8 + hk) * 2 + j) * 128 + d];
    const long aq = q < 0 ? -q : q;
    const half sq = q < 0 ? -1.0h : 1.0h, qh = sq * (half)(aq >> 8), ql = sq * (half)(aq & 255);
    device half* o = out + ((long)g * R + r) * 256;       // [qh | ql] per query row (gemm_score)
    o[d] = qh; o[128 + d] = ql;
}

// int8 pieces for gemm_score_i8: a 16-bit integer x is 256 xh + xl + 128 with xh = x >> 8, xl = (x & 255) - 128, both
// in [-128, 127]; sums of a = 256 xh + xl = x - 128 over the 128 dims of a row give the rank-1 terms of
// q . k = a_q . a_k + 128 (sum a_q + sum a_k) + 128^3.
kernel void q_pieces_i8(device const long* Q [[buffer(0)]], device char* out [[buffer(1)]], device int* sq [[buffer(2)]],
                        constant long& T [[buffer(3)]], constant long& t0 [[buffer(4)]], constant long& Tt [[buffer(5)]],
                        uint3 p [[thread_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint ln [[thread_index_in_simdgroup]]) {
    threadgroup int part[4];
    const uint d = p.x, r = p.y, g = p.z, Tu = (uint)T;           // one threadgroup of 128 (d) per (r, g)
    const long R = 2 * T, b = g >> 3, hk = g & 7, j = r / Tu, t = r - (uint)j * Tu;
    const int q = (int)Q[((((long)b * Tt + t0 + t) * 8 + hk) * 2 + j) * 128 + d];
    device char* o = out + ((long)g * R + r) * 256;       // [qh | ql] per query row
    o[d] = (char)(q >> 8); o[128 + d] = (char)((q & 255) - 128);
    const int s = simd_sum(q - 128);
    if (ln == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d == 0) sq[(long)g * R + r] = part[0] + part[1] + part[2] + part[3];
}

kernel void kv_pieces_i8(device const short* K [[buffer(0)]], device const short* V [[buffer(1)]], device char* Kp [[buffer(2)]],
                         device half* Vt [[buffer(3)]], device int* sk [[buffer(4)]], constant long& maxlen [[buffer(5)]],
                         constant long& Sx [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],
                         uint3 tp [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint ln [[thread_index_in_simdgroup]]) {
    // kv_pieces with K as int8 pieces [kh | kl] and the per-key sums sk [g, Sx] of k - 128; V as before (half vh, vl)
    threadgroup half tile[256][33];
    threadgroup int ks[32][4];
    const uint d = tp.x, g = tg.z, s0 = tg.y * 32;
    const long b = g >> 3, hk = g & 7;
    const uint ns = min(32u, (uint)Sx - s0);
    for (uint k = 0; k < ns; k++) {
        const uint s = s0 + k;
        const long src = ((b * maxlen + s) * 8 + hk) * 128 + d;
        const int kv = K[src], v = V[src];
        device char* kp = Kp + ((long)g * Sx + s) * 256;
        kp[d] = (char)(kv >> 8); kp[128 + d] = (char)((kv & 255) - 128);
        const int ssum = simd_sum(kv - 128);
        if (ln == 0) ks[k][sg] = ssum;
        const int vh = (v + 128) >> 8;
        tile[d][k] = (half)vh; tile[128 + d][k] = (half)(v - (vh << 8));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < ns) sk[(long)g * Sx + s0 + d] = ks[d][0] + ks[d][1] + ks[d][2] + ks[d][3];
    for (uint idx = d; idx < 256 * 32; idx += 128) {
        const uint row = idx >> 5, k = idx & 31;
        if (k < ns) Vt[((long)g * 256 + row) * Sx + s0 + k] = tile[row][k];
    }
}


// Softmax of the attention_ph scores: m fp32 [G, 3R, Sx] (the three piece sums 65536 m2 + 256 m1 + m0 of each score)
// -> P = (e r + 2^27) >> 28 split as half ph, pl [G, 2R, Sx] (0 where masked). One simdgroup per score row (4 rows per
// threadgroup of 128): no threadgroup barriers, 32-bit index arithmetic, rows of up to 1024 keys cached on chip
// (longer rows re-read the score pieces).
kernel void softmax_ch2(device const float* m [[buffer(0)]], device half* out [[buffer(1)]],
                        device const long* exp_att [[buffer(2)]], constant long& R_ [[buffer(3)]], constant long& T_ [[buffer(4)]],
                        constant long& Sx_ [[buffer(5)]], constant long& pos0 [[buffer(6)]], constant long& M [[buffer(7)]],
                        constant long& S [[buffer(8)]], constant uint& nrows [[buffer(9)]],
                        uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint ln [[thread_index_in_simdgroup]]) {
    threadgroup int scs[4][1024];
    const uint row = tg * 4 + sg;
    if (row >= nrows) return;
    const uint R = (uint)R_, T = (uint)T_, Sx = (uint)Sx_;
    const uint G = row / R, r = row - G * R;
    const uint nv = (uint)pos0 + r % T + 1;
    const bool cached = nv <= 1024;
    threadgroup int* sc = scs[sg];
    device const float* m2 = m + ((long)G * 3 * R + r) * Sx;
    device const float* m1 = m2 + (long)R * Sx;
    device const float* m0 = m1 + (long)R * Sx;
    long mx = -(1L << 40);
    for (uint s = ln; s < nv; s += 32) {
        const long a = (long)m2[s] * 65536 + (long)m1[s] * 256 + (long)m0[s];
        if (cached) sc[s] = (int)a;
        mx = a > mx ? a : mx;
    }
    const long M0 = simd_max((int)(mx < -(1L << 31) ? -(1L << 31) : mx));
    int es = 0;
    for (uint s = ln; s < nv; s += 32) {
        const long a = cached ? (long)sc[s] : (long)m2[s] * 65536 + (long)m1[s] * 256 + (long)m0[s];
        long d = M0 - a; d = d < 2147483647L ? d : 2147483647L;
        const long i = (d * M) >> S;
        const int e = (int)exp_att[i < 4095 ? i : 4095];
        if (cached) sc[s] = e;
        es += e;
    }
    const long E = simd_sum(es);                      // sum of e <= Sx 2^15 < 2^31
    const long rr = divp(1L << 44, E);
    device half* ph = out + ((long)G * 2 * R + r) * Sx;
    device half* pl = ph + (long)R * Sx;
    for (uint s = ln; s < Sx; s += 32) {
        long P = 0;
        if (s < nv) {
            long e;
            if (cached) e = sc[s];
            else {
                const long a = (long)m2[s] * 65536 + (long)m1[s] * 256 + (long)m0[s];
                long d = M0 - a; d = d < 2147483647L ? d : 2147483647L;
                const long i = (d * M) >> S;
                e = exp_att[i < 4095 ? i : 4095];
            }
            P = (e * rr + (1L << 27)) >> 28;
        }
        ph[s] = (half)(P >> 8); pl[s] = (half)(P & 255);
    }
}

// softmax_ch2 for the int32 scores of gemm_score (m int [G, R, Sx]).
kernel void softmax_ci2(device const int* m [[buffer(0)]], device half* out [[buffer(1)]],
                        device const long* exp_att [[buffer(2)]], constant long& R_ [[buffer(3)]], constant long& T_ [[buffer(4)]],
                        constant long& Sx_ [[buffer(5)]], constant long& pos0 [[buffer(6)]], constant long& M [[buffer(7)]],
                        constant long& S [[buffer(8)]], constant uint& nrows [[buffer(9)]], constant int& TM [[buffer(10)]],
                        uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint ln [[thread_index_in_simdgroup]]) {
    threadgroup int scs[4][1024];
    const uint row = tg * 4 + sg;
    if (row >= nrows) return;
    const uint R = (uint)R_, T = (uint)T_, Sx = (uint)Sx_;
    const uint G = row / R, r = row - G * R;
    const uint nv = (uint)pos0 + r % T + 1;
    const bool cached = nv <= 1024;
    threadgroup int* sc = scs[sg];
    device const int* mr = m + ((long)G * R + r) * Sx;   // int32 scores of gemm_score
    long mx = -(1L << 40);
    for (uint s = ln; s < nv; s += 32) {
        const long a = (long)mr[s];
        if (cached) sc[s] = (int)a;
        mx = a > mx ? a : mx;
    }
    const long M0 = simd_max((int)(mx < -(1L << 31) ? -(1L << 31) : mx));
    int es = 0;
    for (uint s = ln; s < nv; s += 32) {
        const long a = cached ? (long)sc[s] : (long)mr[s];
        long d = M0 - a; d = d < 2147483647L ? d : 2147483647L;
        const long i = (d * M) >> S;
        const int e = (int)exp_att[i < 4095 ? i : 4095];
        if (cached) sc[s] = e;
        es += e;
    }
    const long E = simd_sum(es);                      // sum of e <= Sx 2^15 < 2^31
    const long rr = divp(1L << 44, E);
    device half* ph = out + ((long)G * 2 * R + r) * Sx;
    device half* pl = ph + (long)R * Sx;
    // gemm_pv (tiles of TM rows) reads this row only below its tile's key limit kz: write P up to there
    const int r0 = ((int)r / TM) * TM, r1 = min(r0 + TM - 1, (int)R - 1);
    const int tmax = (r0 / (int)T == r1 / (int)T) ? r1 % (int)T : (int)T - 1;
    const uint lim = (uint)min((long)Sx, pos0 + tmax + 1);
    for (uint s = ln; s < lim; s += 32) {
        long P = 0;
        if (s < nv) {
            long e;
            if (cached) e = sc[s];
            else {
                const long a = (long)mr[s];
                long d = M0 - a; d = d < 2147483647L ? d : 2147483647L;
                const long i = (d * M) >> S;
                e = exp_att[i < 4095 ? i : 4095];
            }
            P = (e * rr + (1L << 27)) >> 28;
        }
        ph[s] = (half)(P >> 8); pl[s] = (half)(P & 255);
    }
}


// D fp32 [b, 8, R, 256] = P . [vh | vl] (v = 256 vh + vl; R = 2T rows r = j T + t) -> sum P v = (P vh << 8) + P vl
// into out int64 [B, Tt, 8, 2, 128] at batch offset b0, query offset t0.
kernel void pv_combine(device const float* D [[buffer(0)]], device long* out [[buffer(1)]], constant long& T [[buffer(2)]],
                       constant long& b0 [[buffer(3)]], constant long& t0 [[buffer(4)]], constant long& Tt [[buffer(5)]],
                       uint k [[thread_position_in_grid]]) {
    const long R = 2 * T, d = k % 128, r = (k / 128) % R, g = k / (128 * R);       // g = b * 8 + hk
    device const float* row = D + (g * R + r) * 256;
    const long b = g / 8, hk = g % 8, j = r / T, t = r % T;
    out[((((b0 + b) * Tt + t0 + t) * 8 + hk) * 2 + j) * 128 + d] = ((long)row[d] << 8) + (long)row[128 + d];
}

// acc fp32 [R, N] -> floor((acc m + 2^(sh-1)) / 2^sh); m, sh [N]
kernel void lin_n(device const float* acc [[buffer(0)]], device const long* m [[buffer(1)]], device const long* sh [[buffer(2)]],
                  device long* out [[buffer(3)]], constant long& N [[buffer(4)]], uint k [[thread_position_in_grid]]) {
    const long c = k % N, e = sh[c];
    out[k] = fshr((long)acc[k] * m[c] + (1L << (e - 1)), e);
}
kernel void lin_n32(device const float* acc [[buffer(0)]], device const long* m [[buffer(1)]], device const long* sh [[buffer(2)]],
                    device int* out [[buffer(3)]], constant long& N [[buffer(4)]], uint k [[thread_position_in_grid]]) {
    const long c = k % N, e = sh[c];
    out[k] = (int)fshr((long)acc[k] * m[c] + (1L << (e - 1)), e);
}
// LM-head epilogue for the two-level CDF search: gemm_h output acc fp32 [R, N] (no fix) + its clamped-entry terms
// (lst, lr, wT as in gemm_h_fix) -> lin_n -> int32 logits out [R, N], and the block maxima bmax [R, NB] of cdf_bmax
// (blocks of BS). Grid (NB, R) threadgroups of 256: gemm_h_fix + lin_n32 + cdf_bmax in one pass, same integers.
kernel void lin_n32_fix_bmax(device const float* acc [[buffer(0)]], device const long* m [[buffer(1)]], device const long* sh [[buffer(2)]],
                             device int* out [[buffer(3)]], device int* bmax [[buffer(4)]], device const int* lst [[buffer(5)]],
                             device const int* lr [[buffer(6)]], device const short* wT [[buffer(7)]],
                             constant long& N [[buffer(8)]], constant long& BS [[buffer(9)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint2 t2 [[thread_position_in_threadgroup]]) {
    threadgroup int red[8];
    const uint t = t2.x, sg = t / 32, ln = t % 32;
    const uint NB = (uint)((N + BS - 1) / BS), row = tg.y;
    const long j0 = (long)tg.x * BS, j1 = min(j0 + BS, N);
    const int nc = lst[row * 4];
    int mx = -2147483647 - 1;
    for (long j = j0 + t; j < j1; j += 256) {
        long a = (long)acc[row * N + j];
        for (int i = 0; i < nc; i++) a += (long)lr[row * 3 + i] * (long)wT[(long)lst[row * 4 + 1 + i] * N + j];
        const long e = sh[j];
        const int v = (int)fshr(a * m[j] + (1L << (e - 1)), e);
        out[row * N + j] = v;
        mx = max(mx, v);
    }
    mx = simd_max(mx);
    if (ln == 0) red[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) { int mm = red[0]; for (uint i = 1; i < 8; i++) mm = max(mm, red[i]); bmax[row * NB + tg.x] = mm; }
}
// acc fp32 [R, N], s, s0 [R], m, sh [N] -> requant(acc s m, sh - s0)
kernel void lin_u(device const float* acc [[buffer(0)]], device const long* s [[buffer(1)]], device const long* s0 [[buffer(2)]],
                  device const long* m [[buffer(3)]], device const long* sh [[buffer(4)]], device long* out [[buffer(5)]],
                  constant long& N [[buffer(6)]], uint k [[thread_position_in_grid]]) {
    const long r = k / N, c = k % N, e = sh[c] - s0[r];
    const long p = (long)acc[k] * s[r] * m[c];
    out[k] = e > 0 ? fshr(p + (1L << (e - 1)), e) : p * (1L << (-e));
}

// lin_u plus the residual: out = clamp(x + requant(acc s m, sh - s0), -sat, sat)
kernel void lin_u_res(device const float* acc [[buffer(0)]], device const long* s [[buffer(1)]], device const long* s0 [[buffer(2)]],
                      device const long* m [[buffer(3)]], device const long* sh [[buffer(4)]], device const long* x [[buffer(5)]],
                      device long* out [[buffer(6)]], constant long& N [[buffer(7)]], constant long& sat [[buffer(8)]],
                      uint k [[thread_position_in_grid]]) {
    const long r = k / N, c = k % N, e = sh[c] - s0[r];
    const long p = (long)acc[k] * s[r] * m[c];
    long y = x[k] + (e > 0 ? fshr(p + (1L << (e - 1)), e) : p * (1L << (-e)));
    out[k] = y > sat ? sat : (y < -sat ? -sat : y);
}

// K and V into the int16 cache [B, maxlen, 8, 128] at positions pos0 .. pos0 + T - 1: K = qk_rope of the k part of qkv,
// V = clamp(v part, -vlim, vlim). One threadgroup of 128 per (bt, kv head); prm as qk_rope with off = k offset.
kernel void kv_put(device const long* qkv [[buffer(0)]], device short* Kc [[buffer(1)]], device short* Vc [[buffer(2)]],
                   device const long* G [[buffer(3)]], device const short* cs [[buffer(4)]], device const short* sn [[buffer(5)]],
                   constant long& stride [[buffer(6)]], constant long& off [[buffer(7)]], constant long& T [[buffer(8)]],
                   constant long& pos0 [[buffer(9)]], constant long& t [[buffer(10)]], constant long& maxlen [[buffer(11)]],
                   constant long& vlim [[buffer(12)]],
                   uint row [[threadgroup_position_in_grid]], uint i [[thread_position_in_threadgroup]]) {
    threadgroup long red[128];
    threadgroup long Xs[128];
    threadgroup long sh[2];
    const long bt = row / 8, head = row % 8;
    const long x = qkv[bt * stride + off + head * 128 + i];
    red[i] = x < 0 ? -x : x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint w = 64; w > 0; w >>= 1) {
        if (i < w) red[i] = red[i] > red[i + w] ? red[i] : red[i + w];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (i == 0) { long b = bitlen(red[0]) - 18; sh[0] = b > 0 ? b : 0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long xs = fshr(x, sh[0]);
    red[i] = xs * xs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint w = 64; w > 0; w >>= 1) {
        if (i < w) red[i] += red[i + w];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (i == 0) sh[1] = divp(t << 30, isqrt(red[0]) + 1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long X = fshr(xs * sh[1] + (1L << 29), 30);
    Xs[i] = fshr(X * G[i] + (1L << 13), 14);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long b = bt / T, tt = bt % T, pos = pos0 + tt;
    const uint j = i & 63;
    const long c = cs[pos * 64 + j], sv = sn[pos * 64 + j];
    const long a = Xs[j], bb = Xs[j + 64];
    const long dst = ((b * maxlen + pos) * 8 + head) * 128 + i;
    Kc[dst] = (short)(i < 64 ? fshr(a * c - bb * sv + (1L << 13), 14) : fshr(bb * c + a * sv + (1L << 13), 14));
    long v = qkv[bt * stride + off + 1024 + head * 128 + i];
    Vc[dst] = (short)(v > vlim ? vlim : (v < -vlim ? -vlim : v));
}

// Integer GEMMs for small M with the lin_n epilogue fused (used for the LM head at M <= 8, where it reads half the
// bytes of the fp32 GEMM; MPS's fp32 matmul is faster from M ~ 8 on): acc[m, n] = sum_k X[m, k] W[n, k], X int16 [M, K] (a normalize
// output), W int16 [N, K] (the model's integer weights). Every product and every partial sum (a sum over a subset of
// k) is at most ||X|| ||W_n|| <= 2^24 in magnitude, so int32 lanes and simd_sum are exact in any order. A simdgroup
// owns GNC columns; lane l reads k = 4 l + 128 i (256 contiguous bytes per row per step); rows in chunks of 8.
#define GNC 4
#define GEMM_I16(EPI)                                                                                          \
    const long n0 = ((long)g * 8 + sg) * GNC;                                                                  \
    if (n0 >= N) return;                                                                                       \
    for (long m0 = 0; m0 < M; m0 += 8) {                                                                       \
        int acc[8][GNC];                                                                                       \
        for (int r = 0; r < 8; r++) for (int c = 0; c < GNC; c++) acc[r][c] = 0;                               \
        for (long k = 4 * ln; k < K; k += 128) {                                                               \
            int4 wv[GNC];                                                                                      \
            for (int c = 0; c < GNC; c++)                                                                      \
                wv[c] = n0 + c < N ? int4(*(device const short4*)(W + (n0 + c) * K + k)) : int4(0);            \
            for (int r = 0; r < 8; r++) {                                                                      \
                if (m0 + r >= M) break;                                                                        \
                const int4 xv = int4(*(device const short4*)(X + (m0 + r) * K + k));                           \
                for (int c = 0; c < GNC; c++)                                                                  \
                    acc[r][c] += xv.x * wv[c].x + xv.y * wv[c].y + xv.z * wv[c].z + xv.w * wv[c].w;            \
            }                                                                                                  \
        }                                                                                                      \
        for (int r = 0; r < 8; r++) for (int c = 0; c < GNC; c++) {                                            \
            const int a = simd_sum(acc[r][c]);                                                                 \
            const long mm = m0 + r, n = n0 + c;                                                                \
            if (ln == 0 && mm < M && n < N) { EPI; }                                                           \
        }                                                                                                      \
    }

#define GEMM_ARGS device const short* X [[buffer(0)]], device const short* W [[buffer(1)]],                    \
    device const long* mul [[buffer(2)]], device const long* sh [[buffer(3)]],                                 \
    constant long& M [[buffer(4)]], constant long& N [[buffer(5)]], constant long& K [[buffer(6)]]
#define GEMM_IDS uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],          \
    uint ln [[thread_index_in_simdgroup]]

// fp32 GEMM from int16 weights on the matrix units (simdgroup_float8x8) for M <= 32 (used for the LM head at 9-32 rows,
// where MPS's matmul switches to a slow kernel): acc = X @ W.T with X fp32 [M, K] (exact integers), W int16 [N, K]; a threadgroup of 4 simdgroups per 32 columns;
// k in chunks of 32 staged in threadgroup memory (X rows zero-padded to 8-row tiles, W converted to fp32 and transposed);
// simdgroup sg owns columns n0 + 8 sg .. + 7 for every row tile. Exact for the same reason (integers below 2^24).
kernel void gemm_sm(device const float* X [[buffer(0)]], device const short* W [[buffer(1)]], device float* out [[buffer(2)]],
                    constant long& M [[buffer(3)]], constant long& N [[buffer(4)]], constant long& K [[buffer(5)]],
                    uint g [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float Xs[32 * 64];          // [row][k], k chunk of 64
    threadgroup float Ws[64 * 32];          // [k][col]
    threadgroup float Os[4][8 * 8];
    const long n0 = (long)g * 32;
    const int nt = (int)((M + 7) / 8);
    simdgroup_float8x8 acc[4];
    for (int r = 0; r < 4; r++) acc[r] = simdgroup_float8x8(0);
    for (long k0 = 0; k0 < K; k0 += 64) {
        for (int e = tid; e < 32 * 16; e += 128) {     // 32 rows x 16 float4 / short4
            const int r = e >> 4, k4 = (e & 15) * 4;
            const float4 xv = r < M ? *(device const float4*)(X + r * K + k0 + k4) : float4(0);
            Xs[r * 64 + k4] = xv.x; Xs[r * 64 + k4 + 1] = xv.y; Xs[r * 64 + k4 + 2] = xv.z; Xs[r * 64 + k4 + 3] = xv.w;
            const long n = n0 + r;
            const float4 wv = n < N ? float4(*(device const short4*)(W + n * K + k0 + k4)) : float4(0);
            Ws[k4 * 32 + r] = wv.x; Ws[(k4 + 1) * 32 + r] = wv.y; Ws[(k4 + 2) * 32 + r] = wv.z; Ws[(k4 + 3) * 32 + r] = wv.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 64; kk += 8) {
            simdgroup_float8x8 bm;
            simdgroup_load(bm, Ws + kk * 32 + sg * 8, 32);
            for (int r = 0; r < nt; r++) {
                simdgroup_float8x8 am;
                simdgroup_load(am, Xs + r * 8 * 64 + kk, 64);
                simdgroup_multiply_accumulate(acc[r], am, bm, acc[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint ln = tid & 31;
    for (int r = 0; r < nt; r++) {
        simdgroup_store(acc[r], Os[sg], 8);
        for (int e = ln; e < 64; e += 32) {
            const long m = r * 8 + e / 8, n = n0 + sg * 8 + e % 8;
            if (m < M && n < N) out[m * N + n] = Os[sg][e];
        }
    }
}

kernel void gemm_lin_n(GEMM_ARGS, device long* out [[buffer(7)]], GEMM_IDS) {
    GEMM_I16(out[mm * N + n] = fshr((long)a * mul[n] + (1L << (sh[n] - 1)), sh[n]))
}
kernel void gemm_lin_n32(GEMM_ARGS, device int* out [[buffer(7)]], GEMM_IDS) {
    GEMM_I16(out[mm * N + n] = (int)fshr((long)a * mul[n] + (1L << (sh[n] - 1)), sh[n]))
}
// gu [R, 2F] -> out [R, F]; prm = {F}
// ---- fused layer kernels (fewer launches per step; each is the composition of the kernels above, same integers)
inline long lin_n_val(float a, long m, long sh) { return fshr((long)a * m + (1L << (sh - 1)), sh); }
inline long silu_val(long g, long u, device const long* sig) {
    const long a = g < 0 ? -g : g;
    long idx = a >> 6;
    if (idx > 1024) idx = 1024;
    const long fr = idx >= 1024 ? 0 : (a & 63);
    const long s0 = sig[idx];
    long sg = s0 + fshr((sig[idx + 1] - s0) * fr + 32, 6);
    if (g < 0) sg = 65536 - sg;
    return fshr(fshr(g * sg + (1L << 15), 16) * u + (1L << 11), 12);
}

// qkv GEMM output acc fp32 [R, 4096] (R = B T rows) -> lin_n -> q heads: qk_rope -> q int64 [R, 16, 128];
// k heads: qk_rope -> int16 cache Kc; v heads: clamp -> Vc. One threadgroup of 128 per (row, head of 32).
kernel void qkv_fused(device const float* acc [[buffer(0)]], device const long* mul [[buffer(1)]], device const long* shf [[buffer(2)]],
                      device long* qout [[buffer(3)]], device short* Kc [[buffer(4)]], device short* Vc [[buffer(5)]],
                      device const long* Gq [[buffer(6)]], device const long* Gk [[buffer(7)]],
                      device const short* cs [[buffer(8)]], device const short* sn [[buffer(9)]],
                      constant long& T [[buffer(10)]], constant long& pos0 [[buffer(11)]], constant long& t [[buffer(12)]],
                      constant long& maxlen [[buffer(13)]], constant long& vlim [[buffer(14)]],
                      uint g [[threadgroup_position_in_grid]], uint i [[thread_position_in_threadgroup]]) {
    threadgroup long red[128];
    threadgroup long Xs[128];
    threadgroup long shv[2];
    const long r = g / 32, hd = g % 32, c = hd * 128 + i;
    const long x = lin_n_val(acc[r * 4096 + c], mul[c], shf[c]);
    const long b = r / T, pos = pos0 + r % T;
    if (hd >= 24) {                                   // v
        Vc[((b * maxlen + pos) * 8 + (hd - 24)) * 128 + i] = (short)(x > vlim ? vlim : (x < -vlim ? -vlim : x));
        return;
    }
    red[i] = x < 0 ? -x : x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint w = 64; w > 0; w >>= 1) {
        if (i < w) red[i] = red[i] > red[i + w] ? red[i] : red[i + w];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (i == 0) { long bb = bitlen(red[0]) - 18; shv[0] = bb > 0 ? bb : 0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long xs = fshr(x, shv[0]);
    red[i] = xs * xs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint w = 64; w > 0; w >>= 1) {
        if (i < w) red[i] += red[i + w];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (i == 0) shv[1] = divp(t << 30, isqrt(red[0]) + 1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long X = fshr(xs * shv[1] + (1L << 29), 30);
    Xs[i] = fshr(X * (hd < 16 ? Gq[i] : Gk[i]) + (1L << 13), 14);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint j = i & 63;
    const long cc = cs[pos * 64 + j], sv = sn[pos * 64 + j];
    const long a = Xs[j], bb = Xs[j + 64];
    const long y = i < 64 ? fshr(a * cc - bb * sv + (1L << 13), 14) : fshr(bb * cc + a * sv + (1L << 13), 14);
    if (hd < 16) qout[(r * 16 + hd) * 128 + i] = y;
    else Kc[((b * maxlen + pos) * 8 + (hd - 16)) * 128 + i] = (short)y;
}

// lin_u_res then normalize the new residual row: xo = clamp(x + requant(acc s m, sh - s0)) [R, N], and
// X fp32, sn, s0n = normalize(xo, t). One threadgroup of 256 per row.
kernel void lin_u_res_norm(device const float* acc [[buffer(0)]], device const long* s [[buffer(1)]], device const long* s0 [[buffer(2)]],
                           device const long* mul [[buffer(3)]], device const long* shf [[buffer(4)]], device const long* x [[buffer(5)]],
                           device long* xo [[buffer(6)]], device float* X [[buffer(7)]], device long* sn [[buffer(8)]],
                           device long* s0n [[buffer(9)]], constant long& N [[buffer(10)]], constant long& sat [[buffer(11)]],
                           constant long& t [[buffer(12)]],
                           uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long red[8];
    for (long c = tid; c < N; c += 256) {
        const long k = row * N + c, e = shf[c] - s0[row];
        const long p = (long)acc[k] * s[row] * mul[c];
        long y = x[k] + (e > 0 ? fshr(p + (1L << (e - 1)), e) : p * (1L << (-e)));
        xo[k] = y > sat ? sat : (y < -sat ? -sat : y);
    }
    threadgroup_barrier(mem_flags::mem_device);
    normalize_row<float>(xo, X, sn, s0n, N, t, row, tid, sg, ln, red);
}

// gu GEMM output acc fp32 [R, 2F] -> lin_n -> silu_mul -> h [R, F] (scratch) -> X fp32, s, s0 = normalize(h, t).
kernel void gu_silu_norm(device const float* acc [[buffer(0)]], device const long* mul [[buffer(1)]], device const long* shf [[buffer(2)]],
                         device const long* sig [[buffer(3)]], device long* h [[buffer(4)]], device float* X [[buffer(5)]],
                         device long* s_out [[buffer(6)]], device long* s0_out [[buffer(7)]], constant long& F [[buffer(8)]],
                         constant long& t [[buffer(9)]],
                         uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long red[8];
    for (long c = tid; c < F; c += 256) {
        const long gg = lin_n_val(acc[row * 2 * F + c], mul[c], shf[c]);
        const long u = lin_n_val(acc[row * 2 * F + F + c], mul[F + c], shf[F + c]);
        h[row * F + c] = silu_val(gg, u, sig);
    }
    threadgroup_barrier(mem_flags::mem_device);
    normalize_row<float>(h, X, s_out, s0_out, F, t, row, tid, sg, ln, red);
}

// _h variants: the GEMM output is a gemm_h result whose clamped-entry terms are added here (FIX_ARGS: lst, lr of the
// GEMM input rows and the int16 w^T of the Linear), and the normalized output row is also split for the next half GEMM.
kernel void qkv_fused_h(device const float* acc [[buffer(0)]], device const long* mul [[buffer(1)]], device const long* shf [[buffer(2)]],
                        device long* qout [[buffer(3)]], device short* Kc [[buffer(4)]], device short* Vc [[buffer(5)]],
                        device const long* Gq [[buffer(6)]], device const long* Gk [[buffer(7)]],
                        device const short* cs [[buffer(8)]], device const short* sn [[buffer(9)]],
                        constant long& T [[buffer(10)]], constant long& pos0 [[buffer(11)]], constant long& t [[buffer(12)]],
                        constant long& maxlen [[buffer(13)]], constant long& vlim [[buffer(14)]], FIX_ARGS(15),
                        device const long* ksp [[buffer(18)]], constant uint& units [[buffer(19)]],
                        uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint ln [[thread_index_in_simdgroup]]) {
    // one simdgroup per (row r, head hd) unit, 8 per threadgroup; lane ln holds dims ln, ln + 32, ln + 64, ln + 96, so
    // both RoPE pairs (j, j + 64) are in the lane and the norm needs only simdgroup reductions (no barriers)
    const uint u = tg * 8 + sg;
    if (u >= units) return;
    const uint r = u >> 5, hd = u & 31, Tu = (uint)T;
    const uint bq = r / Tu;
    const long b = bq, pos = pos0 + (long)(r - bq * Tu);
    long x[4];
    for (int k = 0; k < 4; k++) {
        const long c = hd * 128 + ln + 32 * k;
        x[k] = fshr(acc_fix(acc, r, c, 4096, lst_i, lr_i, wT, ksp) * mul[c] + (1L << (shf[c] - 1)), shf[c]);
    }
    if (hd >= 24) {                                   // v
        device short* vo = Vc + ((b * maxlen + pos) * 8 + (hd - 24)) * 128 + ln;
        for (int k = 0; k < 4; k++) vo[32 * k] = (short)(x[k] > vlim ? vlim : (x[k] < -vlim ? -vlim : x[k]));
        return;
    }
    int bl = 0;
    for (int k = 0; k < 4; k++) bl = max(bl, (int)bitlen(x[k] < 0 ? -x[k] : x[k]));
    const long b18 = (long)simd_max(bl) - 18, s0 = b18 > 0 ? b18 : 0;
    long xs[4], n2 = 0;
    for (int k = 0; k < 4; k++) { xs[k] = fshr(x[k], s0); n2 += xs[k] * xs[k]; }
    n2 = simd_sum_long(n2);                           // valid in lane 0
    long Rn = 0;
    if (ln == 0) Rn = divp(t << 30, isqrt(n2) + 1);
    const uint lo = (uint)(ulong)Rn, hi = (uint)((ulong)Rn >> 32);
    Rn = (long)(((ulong)simd_broadcast(hi, 0) << 32) | (ulong)simd_broadcast(lo, 0));
    device const long* G = hd < 16 ? Gq : Gk;
    long X[4];
    for (int k = 0; k < 4; k++) X[k] = fshr(fshr(xs[k] * Rn + (1L << 29), 30) * G[ln + 32 * k] + (1L << 13), 14);
    long y[4];
    for (int k = 0; k < 2; k++) {                     // j = ln + 32 k: a = X[j] (slot k), bb = X[j + 64] (slot k + 2)
        const uint jj = ln + 32 * k;
        const long cc = cs[pos * 64 + jj], sv = sn[pos * 64 + jj];
        const long a = X[k], bb = X[k + 2];
        y[k] = fshr(a * cc - bb * sv + (1L << 13), 14);
        y[k + 2] = fshr(bb * cc + a * sv + (1L << 13), 14);
    }
    if (hd < 16) {
        device long* qo = qout + ((long)r * 16 + hd) * 128 + ln;
        for (int k = 0; k < 4; k++) qo[32 * k] = y[k];
    } else {
        device short* ko = Kc + ((b * maxlen + pos) * 8 + (hd - 16)) * 128 + ln;
        for (int k = 0; k < 4; k++) ko[32 * k] = (short)y[k];
    }
}

template <int NT>
inline void lin_u_res_norm_h_body(device const float* acc, device const long* s, device const long* s0,
                             device const long* mul, device const long* shf, device const long* x,
                             device long* xo, device float* X, device long* sn,
                             device long* s0n, long N, long sat,
                             long t, device const int* lst_i, device const int* lr_i, device const short* wT, device half* Xc, device int* lst_o, device int* lr_o, device const short* dpos, device const long* hp, device const long* ksp,
                             uint row, uint tid,
                             uint sg, uint ln,
        threadgroup long* red, threadgroup atomic_int* cntp, threadgroup int* kr, threadgroup long* xs) {
    for (long c = tid; c < N; c += NT) {
        const long k = row * N + c, e = shf[c] - s0[row];
        const long p = acc_fix(acc, row, c, N, lst_i, lr_i, wT, ksp) * s[row] * mul[c];
        long y = x[k] + (e > 0 ? fshr(p + (1L << (e - 1)), e) : p * (1L << (-e)));
        y = y > sat ? sat : (y < -sat ? -sat : y);
        xo[k] = y; xs[c] = y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    HSplit hs = {Xc, lst_o, lr_o, dpos, hp[0], hp[1], hp[2]};
    normalize_row_h<threadgroup const long*, NT>((threadgroup const long*)xs - (long)row * N, X, sn, s0n, N, t, hs, row, tid, sg, ln, red, cntp, kr);}

kernel void lin_u_res_norm_h(device const float* acc [[buffer(0)]], device const long* s [[buffer(1)]], device const long* s0 [[buffer(2)]],
                             device const long* mul [[buffer(3)]], device const long* shf [[buffer(4)]], device const long* x [[buffer(5)]],
                             device long* xo [[buffer(6)]], device float* X [[buffer(7)]], device long* sn [[buffer(8)]],
                             device long* s0n [[buffer(9)]], constant long& N [[buffer(10)]], constant long& sat [[buffer(11)]],
                             constant long& t [[buffer(12)]], FIX_ARGS(13), HS_ARGS(16), device const long* ksp [[buffer(21)]],
                             uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long red[8];
    threadgroup atomic_int cnt;
    threadgroup int kr[8];
    threadgroup long xs[1024];
    lin_u_res_norm_h_body<256>(acc, s, s0, mul, shf, x, xo, X, sn, s0n, N, sat, t, lst_i, lr_i, wT, Xc, lst_o, lr_o, dpos, hp, ksp, row, tid, sg, ln, red, &cnt, kr, xs);
}
kernel void lin_u_res_norm_h512(device const float* acc [[buffer(0)]], device const long* s [[buffer(1)]], device const long* s0 [[buffer(2)]],
                             device const long* mul [[buffer(3)]], device const long* shf [[buffer(4)]], device const long* x [[buffer(5)]],
                             device long* xo [[buffer(6)]], device float* X [[buffer(7)]], device long* sn [[buffer(8)]],
                             device long* s0n [[buffer(9)]], constant long& N [[buffer(10)]], constant long& sat [[buffer(11)]],
                             constant long& t [[buffer(12)]], FIX_ARGS(13), HS_ARGS(16), device const long* ksp [[buffer(21)]],
                             uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long red[16];
    threadgroup atomic_int cnt;
    threadgroup int kr[8];
    threadgroup long xs[1024];
    lin_u_res_norm_h_body<512>(acc, s, s0, mul, shf, x, xo, X, sn, s0n, N, sat, t, lst_i, lr_i, wT, Xc, lst_o, lr_o, dpos, hp, ksp, row, tid, sg, ln, red, &cnt, kr, xs);
}
kernel void lin_u_res_norm_h128(device const float* acc [[buffer(0)]], device const long* s [[buffer(1)]], device const long* s0 [[buffer(2)]],
                             device const long* mul [[buffer(3)]], device const long* shf [[buffer(4)]], device const long* x [[buffer(5)]],
                             device long* xo [[buffer(6)]], device float* X [[buffer(7)]], device long* sn [[buffer(8)]],
                             device long* s0n [[buffer(9)]], constant long& N [[buffer(10)]], constant long& sat [[buffer(11)]],
                             constant long& t [[buffer(12)]], FIX_ARGS(13), HS_ARGS(16), device const long* ksp [[buffer(21)]],
                             uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long red[4];
    threadgroup atomic_int cnt;
    threadgroup int kr[8];
    threadgroup long xs[1024];
    lin_u_res_norm_h_body<128>(acc, s, s0, mul, shf, x, xo, X, sn, s0n, N, sat, t, lst_i, lr_i, wT, Xc, lst_o, lr_o, dpos, hp, ksp, row, tid, sg, ln, red, &cnt, kr, xs);
}
kernel void lin_u_res_norm_h1k(device const float* acc [[buffer(0)]], device const long* s [[buffer(1)]], device const long* s0 [[buffer(2)]],
                             device const long* mul [[buffer(3)]], device const long* shf [[buffer(4)]], device const long* x [[buffer(5)]],
                             device long* xo [[buffer(6)]], device float* X [[buffer(7)]], device long* sn [[buffer(8)]],
                             device long* s0n [[buffer(9)]], constant long& N [[buffer(10)]], constant long& sat [[buffer(11)]],
                             constant long& t [[buffer(12)]], FIX_ARGS(13), HS_ARGS(16), device const long* ksp [[buffer(21)]],
                             uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long red[32];
    threadgroup atomic_int cnt;
    threadgroup int kr[8];
    threadgroup long xs[1024];
    lin_u_res_norm_h_body<1024>(acc, s, s0, mul, shf, x, xo, X, sn, s0n, N, sat, t, lst_i, lr_i, wT, Xc, lst_o, lr_o, dpos, hp, ksp, row, tid, sg, ln, red, &cnt, kr, xs);
}

template <int NT>
inline void gu_silu_norm_h_body(device const float* acc, device const long* mul, device const long* shf,
                           device const long* sig, device long* h, device float* X,
                           device long* s_out, device long* s0_out, long F,
                           long t, device const int* lst_i, device const int* lr_i, device const short* wT, device half* Xc, device int* lst_o, device int* lr_o, device const short* dpos, device const long* hp, device const long* ksp,
                           uint row, uint tid,
                           uint sg, uint ln,
        threadgroup long* red, threadgroup atomic_int* cntp, threadgroup int* kr, threadgroup long* hs_) {
    for (long c = tid; c < F; c += NT) {
        const long gv = acc_fix(acc, row, c, 2 * F, lst_i, lr_i, wT, ksp), uv = acc_fix(acc, row, F + c, 2 * F, lst_i, lr_i, wT, ksp);
        const long gg = fshr(gv * mul[c] + (1L << (shf[c] - 1)), shf[c]);
        const long u = fshr(uv * mul[F + c] + (1L << (shf[F + c] - 1)), shf[F + c]);
        hs_[c] = silu_val(gg, u, sig);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    HSplit hs = {Xc, lst_o, lr_o, dpos, hp[0], hp[1], hp[2]};
    normalize_row_h<threadgroup const long*, NT>((threadgroup const long*)hs_ - (long)row * F, X, s_out, s0_out, F, t, hs, row, tid, sg, ln, red, cntp, kr);}

kernel void gu_silu_norm_h(device const float* acc [[buffer(0)]], device const long* mul [[buffer(1)]], device const long* shf [[buffer(2)]],
                           device const long* sig [[buffer(3)]], device long* h [[buffer(4)]], device float* X [[buffer(5)]],
                           device long* s_out [[buffer(6)]], device long* s0_out [[buffer(7)]], constant long& F [[buffer(8)]],
                           constant long& t [[buffer(9)]], FIX_ARGS(10), HS_ARGS(13), device const long* ksp [[buffer(18)]],
                           uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long red[8];
    threadgroup atomic_int cnt;
    threadgroup int kr[8];
    threadgroup long hs_[3072];
    gu_silu_norm_h_body<256>(acc, mul, shf, sig, h, X, s_out, s0_out, F, t, lst_i, lr_i, wT, Xc, lst_o, lr_o, dpos, hp, ksp, row, tid, sg, ln, red, &cnt, kr, hs_);
}
kernel void gu_silu_norm_h512(device const float* acc [[buffer(0)]], device const long* mul [[buffer(1)]], device const long* shf [[buffer(2)]],
                           device const long* sig [[buffer(3)]], device long* h [[buffer(4)]], device float* X [[buffer(5)]],
                           device long* s_out [[buffer(6)]], device long* s0_out [[buffer(7)]], constant long& F [[buffer(8)]],
                           constant long& t [[buffer(9)]], FIX_ARGS(10), HS_ARGS(13), device const long* ksp [[buffer(18)]],
                           uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long red[16];
    threadgroup atomic_int cnt;
    threadgroup int kr[8];
    threadgroup long hs_[3072];
    gu_silu_norm_h_body<512>(acc, mul, shf, sig, h, X, s_out, s0_out, F, t, lst_i, lr_i, wT, Xc, lst_o, lr_o, dpos, hp, ksp, row, tid, sg, ln, red, &cnt, kr, hs_);
}
kernel void gu_silu_norm_h128(device const float* acc [[buffer(0)]], device const long* mul [[buffer(1)]], device const long* shf [[buffer(2)]],
                           device const long* sig [[buffer(3)]], device long* h [[buffer(4)]], device float* X [[buffer(5)]],
                           device long* s_out [[buffer(6)]], device long* s0_out [[buffer(7)]], constant long& F [[buffer(8)]],
                           constant long& t [[buffer(9)]], FIX_ARGS(10), HS_ARGS(13), device const long* ksp [[buffer(18)]],
                           uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long red[4];
    threadgroup atomic_int cnt;
    threadgroup int kr[8];
    threadgroup long hs_[3072];
    gu_silu_norm_h_body<128>(acc, mul, shf, sig, h, X, s_out, s0_out, F, t, lst_i, lr_i, wT, Xc, lst_o, lr_o, dpos, hp, ksp, row, tid, sg, ln, red, &cnt, kr, hs_);
}
kernel void gu_silu_norm_h1k(device const float* acc [[buffer(0)]], device const long* mul [[buffer(1)]], device const long* shf [[buffer(2)]],
                           device const long* sig [[buffer(3)]], device long* h [[buffer(4)]], device float* X [[buffer(5)]],
                           device long* s_out [[buffer(6)]], device long* s0_out [[buffer(7)]], constant long& F [[buffer(8)]],
                           constant long& t [[buffer(9)]], FIX_ARGS(10), HS_ARGS(13), device const long* ksp [[buffer(18)]],
                           uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long red[32];
    threadgroup atomic_int cnt;
    threadgroup int kr[8];
    threadgroup long hs_[3072];
    gu_silu_norm_h_body<1024>(acc, mul, shf, sig, h, X, s_out, s0_out, F, t, lst_i, lr_i, wT, Xc, lst_o, lr_o, dpos, hp, ksp, row, tid, sg, ln, red, &cnt, kr, hs_);
}

kernel void silu_mul(device const long* gu [[buffer(0)]], device long* out [[buffer(1)]],
                     device const long* sig [[buffer(2)]], device const long* prm [[buffer(3)]],
                     uint k [[thread_position_in_grid]]) {
    const long F = prm[0];
    const long r = k / F, c = k % F;
    const long g = gu[r * 2 * F + c], u = gu[r * 2 * F + F + c];
    const long a = g < 0 ? -g : g;
    long idx = a >> 6;
    if (idx > 1024) idx = 1024;
    const long fr = idx >= 1024 ? 0 : (a & 63);
    const long s0 = sig[idx];
    long sg = s0 + fshr((sig[idx + 1] - s0) * fr + 32, 6);
    if (g < 0) sg = 65536 - sg;
    out[k] = fshr(fshr(g * sg + (1L << 15), 16) * u + (1L << 11), 12);
}
"""

_LIB = None


def enabled(dev):
    """Apple-silicon GPUs only (the kernels assume 32-wide simdgroups; an Intel Mac's AMD GPU also reports MPS), and
    only if the kernel source compiles here (torch >= 2.6 has torch.mps.compile_shader; an older macOS / Metal
    compiler may reject the source): otherwise the exact torch-op path runs, with a one-time note on stderr."""
    import platform
    if not (torch.device(dev).type == "mps" and os.environ.get("XPLAT_METAL", "1") != "0" and platform.machine() == "arm64"):
        return False
    return _compiles()


_COMPILE_OK = []


def _compiles():
    if not _COMPILE_OK:
        try:
            lib()
            _COMPILE_OK.append(True)
        except Exception as e:
            import sys
            print(f"mps_kernels: Metal kernels unavailable ({type(e).__name__}: {str(e)[:120]}); using the exact torch-op "
                  "path (slower)", file=sys.stderr)
            _COMPILE_OK.append(False)
    return _COMPILE_OK[0]


def lib():
    global _LIB
    if _LIB is None:
        _LIB = torch.mps.compile_shader(SRC)
    return _LIB


_PRM = {}


def _prm(vals, dev):
    """Small constant parameter tensors, made once per value tuple (a host -> device copy per call would cost more
    than the kernel)."""
    key = (tuple(int(v) for v in vals), str(dev))
    if key not in _PRM:
        _PRM[key] = torch.tensor(key[0], dtype=torch.int64, device=dev)
    return _PRM[key]


def idiv(a, b):
    """floor(a / b) for int64 a >= 0, b > 0 (broadcast), exact: Metal long division."""
    a, b = torch.broadcast_tensors(a, b)
    a, b = a.contiguous(), b.contiguous()
    q = torch.empty_like(a)
    if q.numel():
        lib().div_floor(a, b, q)
    return q


def normalize(x, t, f32=False):
    """Same as intops.normalize(x, t) for int64 x on MPS: (X, s, s0), s and s0 with a kept last axis; f32: X as fp32."""
    shape = x.shape
    d = shape[-1]
    xc = x.contiguous().view(-1, d)
    R = xc.shape[0]
    X = torch.empty(xc.shape, dtype=torch.float32 if f32 else torch.int64, device=x.device)
    s = torch.empty(R, dtype=torch.int64, device=x.device)
    s0 = torch.empty(R, dtype=torch.int64, device=x.device)
    (lib().normalize_rows_f if f32 else lib().normalize_rows)(xc, X, s, s0, _prm((d, t), x.device), threads=R * 256, group_size=256)
    return X.view(shape), s.view(*shape[:-1], 1), s0.view(*shape[:-1], 1)


def normalize16(x, t):
    """normalize(x, t) with X as int16 (input of the int16 GEMMs)."""
    shape = x.shape
    d = shape[-1]
    xc = x.contiguous().view(-1, d)
    R = xc.shape[0]
    X = torch.empty(xc.shape, dtype=torch.int16, device=x.device)
    s = torch.empty(R, dtype=torch.int64, device=x.device)
    s0 = torch.empty(R, dtype=torch.int64, device=x.device)
    lib().normalize_rows_s(xc, X, s, s0, _prm((d, t), x.device), threads=R * 256, group_size=256)
    return X.view(shape), s.view(*shape[:-1], 1), s0.view(*shape[:-1], 1)


def qk_rope(qkv, off, h, G, cos, sin, pos0, t):
    """IntModel.qk_norm(qkv[..., off:off + 128 h].reshape(B, T, h, 128), G, pos0) for int64 qkv [B, T, n] on MPS."""
    B, T, n = qkv.shape
    qkv = qkv.contiguous()
    out = torch.empty((B, T, h, 128), dtype=torch.int64, device=qkv.device)
    lib().qk_rope(qkv, out, G, cos, sin, _prm((n, off, h, T, pos0, t), qkv.device), threads=B * T * h * 128, group_size=128)
    return out


def silu_mul(gu, sig):
    """IntModel.silu_mul(gu[..., :F], gu[..., F:]) for int64 gu [..., 2F] on MPS."""
    F = gu.shape[-1] // 2
    gu = gu.contiguous()
    out = torch.empty((*gu.shape[:-1], F), dtype=torch.int64, device=gu.device)
    lib().silu_mul(gu, out, sig, _prm((F,), gu.device), threads=out.numel())
    return out


ATT_MAXS = 1536


def attn_decode(q, K, V, exp_att, Sx, M, S):
    """IntModel.attention(q, K[:, :Sx], V[:, :Sx], Sx - 1, M, S) for q int64 [B, 1, 16, 128] and the int16 cache
    K, V [B, maxlen, 8, 128] (Sx <= ATT_MAXS) on MPS -> int64 [B, 1, 2048]."""
    B = q.shape[0]
    q = q.contiguous()
    out = torch.empty((B, 1, 2048), dtype=torch.int64, device=q.device)
    lib().attn_decode(q, K, V, exp_att, out, K.shape[1], Sx, M, S, threads=B * 8 * 512, group_size=512)
    return out


_CNT = {}


def reset_counters():
    """Zero attn_decode_nh's per-row arrival counters. The kernel leaves them at 0 after every complete launch, but
    an aborted launch (GPU error, interrupt) would leave them non-zero and every later decode would silently go wrong
    (probes/determinism.py counter_leak). The unzip loop calls this before each batch."""
    for c in _CNT.values():
        c.zero_()


def attn_decode_nh(q, K, V, exp_att, Sx, M, S, t, hl, ws=None, key="att"):
    """normalize_h(attn_decode(q, K, V, exp_att, Sx, M, S).view(B, 2048), t, hl, want_x=False) in one launch:
    (HX, s, s0). The 8 head threadgroups of a row meet through a device counter (kept zeroed between calls)."""
    B = q.shape[0]
    dev = q.device
    c = _CNT.get(str(dev))
    if c is None or c.numel() < B:
        c = _CNT[str(dev)] = torch.zeros(max(B, 256), dtype=torch.int32, device=dev)
    out = _e(ws, key + ".out", (B, 2048), torch.int64, dev)
    hx = HX(B, hl, _e(ws, key + ".X", (B, 2048), torch.float32, dev), dev, False, ws, key)
    s = _e(ws, key + ".s", (B,), torch.int64, dev)
    s0 = _e(ws, key + ".s0", (B,), torch.int64, dev)
    lib().attn_decode_nh(q.contiguous(), K, V, exp_att, out, K.shape[1], Sx, M, S, c, hx.X, s, s0, t, *hx.hs(),
                         threads=B * 8 * 512, group_size=512)
    return hx, s.view(B, 1), s0.view(B, 1)



def lin_n(acc, m, sh, int32=False):
    """floor((acc m + 2^(sh - 1)) / 2^sh) for the fp32 GEMM output acc [..., N] (exact integers) on MPS."""
    acc = acc.contiguous()
    out = torch.empty(acc.shape, dtype=torch.int32 if int32 else torch.int64, device=acc.device)
    (lib().lin_n32 if int32 else lib().lin_n)(acc, m, sh, out, acc.shape[-1], threads=acc.numel())
    return out


def lin_u(acc, s, s0, m, sh):
    """intops.requant(acc * s * m, sh - s0) for the fp32 GEMM output acc [..., N], s, s0 [..., 1] on MPS."""
    acc = acc.contiguous()
    out = torch.empty(acc.shape, dtype=torch.int64, device=acc.device)
    lib().lin_u(acc, s.contiguous(), s0.contiguous(), m, sh, out, acc.shape[-1], threads=acc.numel())
    return out


CDF_NB = 64      # blocks per row of the two-level search (cdf_bmax / cdf_bsum / cdf_find); <= CF_NB


def _cdf2(lg, tab, w, off, tok, given, ws=None):
    lg = lg.contiguous()
    R, V = lg.shape
    BS = (V + CDF_NB - 1) // CDF_NB
    NB = (V + BS - 1) // BS
    d = lg.device
    bmax = getattr(lg, "_cdf_bmax", None)            # from logits_h (same blocks), else computed here
    bsum = _e(ws, "cdf.bsum", (R, NB), torch.int64, d)
    s, lo, hi = (_e(ws, "cdf." + k, (R,), torch.int64, d) for k in ("s", "lo", "hi"))
    L = lib()
    if bmax is None or bmax.shape != (R, NB):
        bmax = torch.empty((R, NB), dtype=torch.int32, device=d)
        L.cdf_bmax(lg, bmax, V, BS, threads=[NB * 256, R, 1], group_size=[256, 1, 1])
    L.cdf_bsum(lg, bmax, bsum, tab, V, BS, tab.shape[0], threads=[NB * 256, R, 1], group_size=[256, 1, 1])
    L.cdf_find(lg, bmax, bsum, tab, w, off, s, lo, hi, V, BS, tab.shape[0], tok, given, threads=R * 256, group_size=256)
    return s, lo, hi


def logits_h(X, hl, m, sh):
    """lin_n(gemm_h(X, hl), m, sh, int32=True) for the LM head, with the fix, lin_n and the block maxima of the CDF
    search in one pass (lin_n32_fix_bmax); the maxima ride along as lg._cdf_bmax for cdf_search / cdf_bounds."""
    X = X.contiguous()
    M = X.shape[0]
    L = lib_t()
    Xc = torch.empty((M, hl.K2), dtype=torch.float16, device=X.device)
    lst = torch.empty((M, 4), dtype=torch.int32, device=X.device)
    lr = torch.empty((M, 3), dtype=torch.int32, device=X.device)
    L.split_x(X, Xc, lst, lr, hl.dpos, hl.K, hl.K2, hl.nD, threads=M * 256, group_size=256)
    C = _gemm_h(Xc, hl.wc, M, hl.N, hl.K2, split=False)[0]
    N = hl.N
    BS = (N + CDF_NB - 1) // CDF_NB
    NB = (N + BS - 1) // BS
    out = torch.empty((M, N), dtype=torch.int32, device=X.device)
    bmax = torch.empty((M, NB), dtype=torch.int32, device=X.device)
    lib().lin_n32_fix_bmax(C, m, sh, out, bmax, lst, lr, hl.wT, N, BS, threads=[NB * 256, M, 1], group_size=[256, 1, 1])
    out._cdf_bmax = bmax
    return out


def logits_hx(hx, m, sh, ws=None, reuse_out=False):
    """logits_h for an HX already split for the LM head (the last layer's down epilogue with hl_out = head.hl).
    reuse_out: the logits go to a workspace buffer that the next call overwrites (else a fresh tensor)."""
    hl, M = hx.hl, hx.R
    dev = hx.Xc.device
    C = _gemm_h(hx.Xc, hl.wc, M, hl.N, hl.K2, split=False, ws=ws, key="g_head")[0]
    N = hl.N
    BS = (N + CDF_NB - 1) // CDF_NB
    NB = (N + BS - 1) // BS
    out = _e(ws if reuse_out else None, "head.out", (M, N), torch.int32, dev)
    bmax = _e(ws if reuse_out else None, "head.bmax", (M, NB), torch.int32, dev)
    lib().lin_n32_fix_bmax(C, m, sh, out, bmax, hx.lst, hx.lr, hl.wT, N, BS, threads=[NB * 256, M, 1], group_size=[256, 1, 1])
    out._cdf_bmax = bmax
    return out


def cdf_search(lg, tab, w, off, ws=None):
    """xfast.search(lg, tab, w, off) for int32 logits [R, V] on MPS -> (s, lo, hi) int64 [R] (two-level: cdf_find)."""
    w, off = w.contiguous(), off.contiguous()
    return _cdf2(lg, tab, w, off, w, 0, ws)


def cdf_search1(lg, tab, w, off):
    """cdf_search with one threadgroup per row (the previous kernel; kept for tests)."""
    lg = lg.contiguous()
    R, V = lg.shape
    s, lo, hi = (torch.empty(R, dtype=torch.int64, device=lg.device) for _ in range(3))
    lib().cdf_search(lg, tab, w.contiguous(), off.contiguous(), s, lo, hi, V, tab.shape[0], s, 0,
                     threads=R * 1024, group_size=1024)
    return s, lo, hi


def cdf_bounds(lg, tab, tokens):
    """intcdf.bounds_rows(lg, tokens, tab) for int32 logits [R, V] on MPS -> (lo, hi) int64 [R] (cdf_find with the
    symbol given)."""
    tok = tokens.to(torch.int64).contiguous()
    _, lo, hi = _cdf2(lg, tab, tok, tok, tok, 1)
    return lo, hi


def softmax_c(m, R, T, pos0, exp_att, M, S):
    """m fp32 [b, 8, 3R, Sx] score pieces -> P fp32 [b, 8, R, Sx] on MPS."""
    b, hk, _, Sx = m.shape
    m = m.contiguous()
    out = torch.empty((b, hk, R, Sx), dtype=torch.float32, device=m.device)
    lib().softmax_c(m, out, exp_att, R, T, Sx, pos0, M, S, threads=b * hk * R * 256, group_size=256)
    return out


def q_pieces(Q, t0, T):
    """Q int64 [B, Tt, 2048] (heads 8 x 2) -> the score-GEMM pieces fp32 [B, 8, 6T, 128] of queries t0 .. t0 + T - 1."""
    B, Tt = Q.shape[:2]
    Q = Q.contiguous()
    out = torch.empty((B, 8, 6 * T, 128), dtype=torch.float32, device=Q.device)
    lib().q_pieces(Q, out, T, t0, Tt, threads=B * 8 * 2 * T * 128)
    return out


def pv_combine(D, out, b0, t0):
    """D fp32 [b, 8, 2T, 256] (see IntModel.attention_p) -> sum P v into out int64 [B, Tt, 2048] at batch b0, query t0."""
    D = D.contiguous()
    lib().pv_combine(D, out, D.shape[2] // 2, b0, t0, out.shape[1], threads=D.numel() // 2)


def lin_u_res(acc, s, s0, m, sh, x, sat):
    """clamp(x + intops.requant(acc * s * m, sh - s0), -sat, sat) for the fp32 GEMM output acc [..., N] on MPS."""
    acc = acc.contiguous()
    out = torch.empty(acc.shape, dtype=torch.int64, device=acc.device)
    lib().lin_u_res(acc, s.contiguous(), s0.contiguous(), m, sh, x.contiguous(), out, acc.shape[-1], sat, threads=acc.numel())
    return out


def kv_put(qkv, Kc, Vc, off, G, cos, sin, pos0, t, vlim):
    """Write qk_rope(k part) and clamp(v part) of qkv int64 [B, T, n] into the int16 cache Kc, Vc [B, maxlen, 8, 128]."""
    B, T, n = qkv.shape
    qkv = qkv.contiguous()
    lib().kv_put(qkv, Kc, Vc, G, cos, sin, n, off, T, pos0, t, Kc.shape[1], vlim, threads=B * T * 8 * 128, group_size=128)


GEMM_NC = 4                         # columns per simdgroup (GNC in the kernel); 8 simdgroups per threadgroup


def _gemm(kern, X, W16, mul, sh, out, *extra):
    M, K = X.shape[-2] if X.dim() > 1 else 1, X.shape[-1]
    M = X.numel() // K
    N = W16.shape[0]
    tg = (N + 8 * GEMM_NC - 1) // (8 * GEMM_NC)
    kern(X, W16, mul, sh, M, N, K, out, *extra, threads=tg * 256, group_size=256)
    return out


def gemm_lin_n(X, W16, mul, sh, int32=False):
    """lin_n epilogue of X @ W16.T for int16 X [..., K], W16 [N, K] -> int64 (or int32) [..., N]."""
    X = X.contiguous()
    out = torch.empty((*X.shape[:-1], W16.shape[0]), dtype=torch.int32 if int32 else torch.int64, device=X.device)
    return _gemm(lib().gemm_lin_n32 if int32 else lib().gemm_lin_n, X, W16, mul, sh, out)



def qkv_fused(acc, mul, sh, Gq, Gk, cos, sin, Kc, Vc, pos0, t, vlim):
    """acc fp32 [B, T, 4096] (qkv GEMM output) -> q int64 [B, T, 16, 128]; writes K, V into the int16 cache at pos0..
    Same integers as lin_n + qk_rope + kv_put."""
    B, T, _ = acc.shape
    acc = acc.contiguous()
    q = torch.empty((B, T, 16, 128), dtype=torch.int64, device=acc.device)
    lib().qkv_fused(acc, mul, sh, q, Kc, Vc, Gq, Gk, cos, sin, T, pos0, t, Kc.shape[1], vlim,
                    threads=B * T * 32 * 128, group_size=128)
    return q


def lin_u_res_norm(acc, s, s0, mul, sh, x, sat, t):
    """(x_new, X fp32, s, s0): x_new = lin_u_res(acc, s, s0, mul, sh, x, sat), then normalize(x_new, t, f32=True)."""
    acc = acc.contiguous()
    shape, N = acc.shape, acc.shape[-1]
    R = acc.numel() // N
    xo = torch.empty(shape, dtype=torch.int64, device=acc.device)
    X = torch.empty(shape, dtype=torch.float32, device=acc.device)
    sn = torch.empty(R, dtype=torch.int64, device=acc.device)
    s0n = torch.empty(R, dtype=torch.int64, device=acc.device)
    lib().lin_u_res_norm(acc, s.contiguous(), s0.contiguous(), mul, sh, x.contiguous(), xo, X, sn, s0n, N, sat, t,
                         threads=R * 256, group_size=256)
    return xo, X, sn.view(*shape[:-1], 1), s0n.view(*shape[:-1], 1)


def gu_silu_norm(acc, mul, sh, sig, t):
    """(X fp32 [..., F], s, s0) = normalize(silu_mul(lin_n(acc)), t, f32=True) for the gu GEMM output acc [..., 2F]."""
    acc = acc.contiguous()
    F = acc.shape[-1] // 2
    shape = (*acc.shape[:-1], F)
    R = acc.numel() // (2 * F)
    h = torch.empty(shape, dtype=torch.int64, device=acc.device)
    X = torch.empty(shape, dtype=torch.float32, device=acc.device)
    s = torch.empty(R, dtype=torch.int64, device=acc.device)
    s0 = torch.empty(R, dtype=torch.int64, device=acc.device)
    lib().gu_silu_norm(acc, mul, sh, sig, h, X, s, s0, F, t, threads=R * 256, group_size=256)
    return X, s.view(*shape[:-1], 1), s0.view(*shape[:-1], 1)


def gemm_sm(X, W16):
    """X fp32 [..., K] @ W16.T (int16 [N, K]) -> fp32 [..., N] on the matrix units, M <= 32 rows; exact (GEMM bound)."""
    X = X.contiguous()
    K, N = X.shape[-1], W16.shape[0]
    M = X.numel() // K
    assert M <= 32 and K % 64 == 0
    out = torch.empty((*X.shape[:-1], N), dtype=torch.float32, device=X.device)
    lib().gemm_sm(X, W16, out, M, N, K, threads=((N + 31) // 32) * 128, group_size=128)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Half GEMMs on the GPU matrix units (Metal 4 tensor ops, MetalPerformancePrimitives matmul2d): half x half -> float
# runs at 4.4x the MPS fp32 matmul on the M5 Max (62 vs 14 TFLOPS) and about 3x at 64 rows. Exact for the integer
# model: half holds the integers up to 2048 exactly, every |w| <= 2048 outside a few input dims D (fixed per Linear),
# and every |X| <= 2048 outside D except at most 3 entries per row (||X|| <= 2^12, and 4 entries above 2048 would
# make ||X||^2 > 2^24). With K' = K + 4 |D| (rounded up to 32) columns:
#   X . w = Xc . wc  (one half GEMM [M, K'] x [N, K']^T into fp32)
#         + sum over the <= 3 clamped entries k of (X_k - Xc_k) w_k  (correction from an int16 copy w^T [K, N]),
# where Xc = clamp(X, +-2048) and wc = w on the columns outside D (0 on D), and each D column k becomes 4 columns:
# X_k = s (64 a + b), w_k = t (64 c + d) with a, b, c, d >= 0 (sign-magnitude, so |64 a| + |b| = |X_k|) as
# [64 a s, 64 a s, b s, b s] . [64 c t, d t, 64 c t, d t] (all exact in half; 64 a, 64 c <= 4096).
# The products of a row and a column add up in absolute value to exactly sum_k |X_k| |w_k| (|Xc_k| <= |X_k|), at most
# ||X|| ||w|| <= 2^24, so every partial sum is an integer the fp32 accumulator holds exactly, in any order, as for the
# fp32 GEMMs (this relies on relaxed_precision = false accumulating in fp32; test_kernels.py checks it).
SRC_T = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// X fp32 [M, K] -> Xc half [M, K2] (see above; dpos[k] = index in D or -1; columns past K + 4 nD are 0), lst int
// [M, 4]: count, then the <= 3 columns k outside D with |X_k| > 2048, lr int [M, 3]: X_k - clamp(X_k).
// One threadgroup of 256 per row.
kernel void split_x(device const float* X [[buffer(0)]], device half* Xc [[buffer(1)]], device int* lst [[buffer(2)]],
                    device int* lr [[buffer(3)]], device const short* dpos [[buffer(4)]], constant long& K [[buffer(5)]],
                    constant long& K2 [[buffer(6)]], constant long& nD [[buffer(7)]],
                    uint m [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    threadgroup atomic_int cnt;
    threadgroup int ks[4], rs[4];
    if (tid == 0) atomic_store_explicit(&cnt, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float* x = X + (long)m * K;
    device half* xc = Xc + (long)m * K2;
    for (uint k = tid; k < K; k += 256) {
        const float v = x[k];
        const int d = dpos[k];
        if (d >= 0) {
            const int iv = (int)v, av = abs(iv);
            const half s = iv < 0 ? -1.0h : 1.0h, hi = s * (half)(av & ~63), lo = s * (half)(av & 63);
            xc[k] = 0.0h;
            xc[K + 4 * d] = hi; xc[K + 4 * d + 1] = hi; xc[K + 4 * d + 2] = lo; xc[K + 4 * d + 3] = lo;
            continue;
        }
        const float c = clamp(v, -2048.0f, 2048.0f);
        xc[k] = (half)c;
        if (c != v) {
            const int i = atomic_fetch_add_explicit(&cnt, 1, memory_order_relaxed);
            if (i < 4) { ks[i] = (int)k; rs[i] = (int)(v - c); }
        }
    }
    for (uint j = K + 4 * nD + tid; j < K2; j += 256) xc[j] = 0.0h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        const int n = min(atomic_load_explicit(&cnt, memory_order_relaxed), 3);
        lst[m * 4] = n;
        for (int i = 0; i < 3; i++) { lst[m * 4 + 1 + i] = i < n ? ks[i] : 0; lr[m * 3 + i] = i < n ? rs[i] : 0; }
    }
}

// C fp32 [M, N] = Xc . wc^T (half [M, K] x [N, K], fp32 accumulation); TM x TN tiles, SG simdgroups
// P . V of attention_ph with the combine in the tile: P2 half [g, 2R, n] (rows P >> 8, then P & 255; lda = n) against
// Vt half [g, 256, Sx] (rows vh, then vl) -> the four piece sums ph.vh, ph.vl, pl.vh, pl.vl of a 32 x 32 tile (cooperative
// tensors with the same layout) -> 2^16 ph.vh + 2^8 (ph.vl + pl.vh) + pl.vl written as int64 to out [B, Tt, 8, 2, 128].
// Only keys up to the last query of the tile are summed (P = 0 past it: causal mask).
#define GEMM_PV(NAME, TM, TN, SG) \
kernel void NAME(device half* A [[buffer(0)]], device half* Bv [[buffer(1)]], device long* out [[buffer(2)]], \
                    constant int& R [[buffer(3)]], constant int& n [[buffer(4)]], constant int& Sx [[buffer(5)]], \
                    constant int& Tc [[buffer(6)]], constant int& qpos0 [[buffer(7)]], constant int& b0 [[buffer(8)]], \
                    constant int& t0 [[buffer(9)]], constant int& Tt [[buffer(10)]], \
                    uint3 tg [[threadgroup_position_in_grid]]) { \
    const int r0 = tg.y * TM, d0 = tg.x * TN, r1 = min(r0 + TM - 1, R - 1), g = tg.z; \
    const int tmax = (r0 / Tc == r1 / Tc) ? r1 % Tc : Tc - 1; \
    const int kz = min(n, qpos0 + tmax + 1); \
    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A + (long)g * 2 * R * n, dextents<int32_t, 2>(kz, 2 * R), \
                                                                        array<int32_t, 2>{1, n}); \
    auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(Bv + (long)g * 256 * Sx, dextents<int32_t, 2>(kz, 256), \
                                                                        array<int32_t, 2>{1, Sx}); \
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true, false); \
    matmul2d<desc, execution_simdgroups<SG>> op; \
    auto aT = tA.slice(0, r0); auto aB = tA.slice(0, R + r0); \
    auto bH = tB.slice(0, d0); auto bL = tB.slice(0, 128 + d0); \
    auto hh = op.template get_destination_cooperative_tensor<decltype(aT), decltype(bH), float>(); \
    auto hl = op.template get_destination_cooperative_tensor<decltype(aT), decltype(bH), float>(); \
    auto lh = op.template get_destination_cooperative_tensor<decltype(aT), decltype(bH), float>(); \
    auto ll = op.template get_destination_cooperative_tensor<decltype(aT), decltype(bH), float>(); \
    op.run(aT, bH, hh); op.run(aT, bL, hl); op.run(aB, bH, lh); op.run(aB, bL, ll); \
    const int b = g >> 3, hk = g & 7; \
    _Pragma("unroll") \
    for (uint16_t i = 0; i < hh.get_capacity(); ++i) { \
        if (hh.is_valid_element(i)) { \
            auto ix = hh.get_multidimensional_index(i); \
            const int d = d0 + ix[0], r = r0 + ix[1]; \
            if (r < R && d < 128) { \
                const int j = r / Tc, t = r - j * Tc; \
                const long o = ((long)hh[i] << 16) + (((long)hl[i] + (long)lh[i]) << 8) + (long)ll[i]; \
                out[((((long)(b0 + b) * Tt + t0 + t) * 8 + hk) * 2 + j) * 128 + d] = o; \
            } \
        } \
    } \
}
GEMM_PV(gemm_pv, 32, 32, 1)
GEMM_PV(gemm_pv_64x32s2, 64, 32, 2)
GEMM_PV(gemm_pv_32x64s2, 32, 64, 2)
GEMM_PV(gemm_pv_64x64s4, 64, 64, 4)
GEMM_PV(gemm_pv_32x128s4, 32, 128, 4)
GEMM_PV(gemm_pv_64x32s1, 64, 32, 1)

// Attention scores as int32: O[g, r, s] = q . k = 65536 qh.kh + 256 (qh.kl + ql.kh) + ql.kl for the sign-magnitude
// 8-bit pieces A = [qh | ql] [g, R, 256] and B = [kh | kl] [g, n, 256] (|piece| <= 255): four K = 128 products of a
// 16 x 32 tile, each a sum of at most 128 terms below 2^16 (exact in fp32), as cooperative tensors with the same layout,
// combined in int64 (|q . k| < 2^30 fits int32). Rows r are queries t = r % Tc at absolute position qpos0 + t (two
// heads stacked: R = 2 Tc); a tile whose first key is past every query of the tile is skipped (causal mask: the
// softmax reads only keys <= its query).
kernel void gemm_score(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device int* O [[buffer(2)]],
                       constant int& R [[buffer(3)]], constant int& n [[buffer(4)]], constant int& ldo [[buffer(5)]],
                       constant long& sA [[buffer(6)]], constant long& sB [[buffer(7)]], constant long& sO [[buffer(8)]],
                       constant int& Tc [[buffer(9)]], constant int& qpos0 [[buffer(10)]],
                       uint3 tg [[threadgroup_position_in_grid]]) {
    const int r0 = tg.y * 16, c0 = tg.x * 32, r1 = min(r0 + 15, R - 1);   // 16 x 32 tiles (timed best)
    const int tmax = (r0 / Tc == r1 / Tc) ? r1 % Tc : Tc - 1;
    if (c0 > qpos0 + tmax) return;                                   // uniform over the simdgroup
    device half* a = A + tg.z * sA;
    device half* b = B + tg.z * sB;
    auto tAh = tensor<device half, dextents<int32_t, 2>, tensor_inline>(a, dextents<int32_t, 2>(128, R), array<int32_t, 2>{1, 256});
    auto tAl = tensor<device half, dextents<int32_t, 2>, tensor_inline>(a + 128, dextents<int32_t, 2>(128, R), array<int32_t, 2>{1, 256});
    auto tBh = tensor<device half, dextents<int32_t, 2>, tensor_inline>(b, dextents<int32_t, 2>(128, n), array<int32_t, 2>{1, 256});
    auto tBl = tensor<device half, dextents<int32_t, 2>, tensor_inline>(b + 128, dextents<int32_t, 2>(128, n), array<int32_t, 2>{1, 256});
    constexpr auto desc = matmul2d_descriptor(16, 32, 128, false, true, false);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto ah = tAh.slice(0, r0); auto al = tAl.slice(0, r0); auto bh = tBh.slice(0, c0); auto bl = tBl.slice(0, c0);
    auto hh = op.template get_destination_cooperative_tensor<decltype(ah), decltype(bh), float>();
    auto hl = op.template get_destination_cooperative_tensor<decltype(ah), decltype(bh), float>();
    auto lh = op.template get_destination_cooperative_tensor<decltype(ah), decltype(bh), float>();
    auto ll = op.template get_destination_cooperative_tensor<decltype(ah), decltype(bh), float>();
    op.run(ah, bh, hh); op.run(ah, bl, hl); op.run(al, bh, lh); op.run(al, bl, ll);
    device int* o = O + tg.z * sO;
    #pragma unroll
    for (uint16_t i = 0; i < hh.get_capacity(); ++i) {
        if (hh.is_valid_element(i)) {
            auto ix = hh.get_multidimensional_index(i);
            const int c = c0 + ix[0], r = r0 + ix[1];
            if (r < R && c < n)
                o[(long)r * ldo + c] = (int)((long)hh[i] * 65536 + ((long)hl[i] + (long)lh[i]) * 256 + (long)ll[i]);
        }
    }
}

// gemm_score on int8 pieces (q_pieces_i8 / kv_pieces_i8): the four K = 128 products hh = qh.kh, hl = qh.kl, lh = ql.kh,
// ll = ql.kl as int8 x int8 -> int32 tensor ops (|each| <= 2^21: exact), combined in int64 with the rank-1 terms:
// q . k = 2^16 hh + 2^8 (hl + lh) + ll + 128 (sq[r] + sk[c]) + 2^21. Same tiles and causal skip as gemm_score.
#define GEMM_SCORE_I8(NAME, TM, TN, SG) \
kernel void NAME(device int8_t* A [[buffer(0)]], device int8_t* B [[buffer(1)]], device int* O [[buffer(2)]], \
                          constant int& R [[buffer(3)]], constant int& n [[buffer(4)]], constant int& ldo [[buffer(5)]], \
                          constant long& sA [[buffer(6)]], constant long& sB [[buffer(7)]], constant long& sO [[buffer(8)]], \
                          constant int& Tc [[buffer(9)]], constant int& qpos0 [[buffer(10)]], \
                          device const int* sq [[buffer(11)]], device const int* sk [[buffer(12)]], constant int& Sx [[buffer(13)]], \
                          uint3 tg [[threadgroup_position_in_grid]]) { \
    const int r0 = tg.y * TM, c0 = tg.x * TN, r1 = min(r0 + TM - 1, R - 1); \
    const int tmax = (r0 / Tc == r1 / Tc) ? r1 % Tc : Tc - 1; \
    if (c0 > qpos0 + tmax) return; \
    device int8_t* a = A + tg.z * sA; \
    device int8_t* b = B + tg.z * sB; \
    auto tAh = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(a, dextents<int32_t, 2>(128, R), array<int32_t, 2>{1, 256}); \
    auto tAl = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(a + 128, dextents<int32_t, 2>(128, R), array<int32_t, 2>{1, 256}); \
    auto tBh = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(b, dextents<int32_t, 2>(128, n), array<int32_t, 2>{1, 256}); \
    auto tBl = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(b + 128, dextents<int32_t, 2>(128, n), array<int32_t, 2>{1, 256}); \
    constexpr auto desc = matmul2d_descriptor(TM, TN, 128, false, true, false); \
    matmul2d<desc, execution_simdgroups<SG>> op; \
    auto ah = tAh.slice(0, r0); auto al = tAl.slice(0, r0); auto bh = tBh.slice(0, c0); auto bl = tBl.slice(0, c0); \
    auto hh = op.template get_destination_cooperative_tensor<decltype(ah), decltype(bh), int32_t>(); \
    auto hl = op.template get_destination_cooperative_tensor<decltype(ah), decltype(bh), int32_t>(); \
    auto lh = op.template get_destination_cooperative_tensor<decltype(ah), decltype(bh), int32_t>(); \
    auto ll = op.template get_destination_cooperative_tensor<decltype(ah), decltype(bh), int32_t>(); \
    op.run(ah, bh, hh); op.run(ah, bl, hl); op.run(al, bh, lh); op.run(al, bl, ll); \
    device int* o = O + tg.z * sO; \
    device const int* sqg = sq + (long)tg.z * R; \
    device const int* skg = sk + (long)tg.z * Sx; \
    _Pragma("unroll") \
    for (uint16_t i = 0; i < hh.get_capacity(); ++i) { \
        if (hh.is_valid_element(i)) { \
            auto ix = hh.get_multidimensional_index(i); \
            const int c = c0 + ix[0], r = r0 + ix[1]; \
            if (r < R && c < n) \
                o[(long)r * ldo + c] = (int)((long)hh[i] * 65536 + ((long)hl[i] + (long)lh[i]) * 256 + (long)ll[i] \
                                             + 128L * ((long)sqg[r] + (long)skg[c]) + 2097152L); \
        } \
    } \
}
GEMM_SCORE_I8(gemm_score_i8, 16, 32, 1)
GEMM_SCORE_I8(gemm_score_i8_32x32s2, 32, 32, 2)
GEMM_SCORE_I8(gemm_score_i8_32x64s2, 32, 64, 2)
GEMM_SCORE_I8(gemm_score_i8_64x64s4, 64, 64, 4)
GEMM_SCORE_I8(gemm_score_i8_32x32s1, 32, 32, 1)
GEMM_SCORE_I8(gemm_score_i8_16x64s2, 16, 64, 2)
GEMM_SCORE_I8(gemm_score_i8_32x32s4, 32, 32, 4)
GEMM_SCORE_I8(gemm_score_i8_64x32s2, 64, 32, 2)


// Split-K: C[z] (fp32 [M, N]) = A[:, z Kc : (z + 1) Kc] . B[:, same]^T for z < ks (grid z); the last chunk may be
// shorter. Every partial sum is a subset sum of the full dot product, so it is exact under the same 2^24 bound.
#define GEMM_HS(NAME, TM, TN, SG)                                                                                         \
kernel void NAME(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device float* C [[buffer(2)]],              \
                 constant int& M [[buffer(3)]], constant int& N [[buffer(4)]], constant int& K [[buffer(5)]],           \
                 constant int& Kc [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]]) {                           \
    const int k0 = (int)tg.z * Kc, kz = min(Kc, K - k0);                                                                \
    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A + k0, dextents<int32_t, 2>(kz, M),             \
                                                                        array<int32_t, 2>{1, K});                       \
    auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(B + k0, dextents<int32_t, 2>(kz, N),             \
                                                                        array<int32_t, 2>{1, K});                       \
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C + (long)tg.z * M * N, dextents<int32_t, 2>(N, M)); \
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true, false);            \
    matmul2d<desc, execution_simdgroups<SG>> op;                                                                        \
    auto mA = tA.slice(0, tg.y * TM); auto mB = tB.slice(0, tg.x * TN); auto mC = tC.slice(tg.x * TN, tg.y * TM);       \
    op.run(mA, mB, mC);                                                                                                 \
}
GEMM_HS(gemm_hs_16x16, 16, 16, 1)
GEMM_HS(gemm_hs_32x16, 32, 16, 1)
GEMM_HS(gemm_hs_64x32s2, 64, 32, 2)
GEMM_HS(gemm_hs_64x32s1, 64, 32, 1)

// C[m, n] += sum_i lr[m, i] wT[lst[m, 1 + i], n] for the lst[m, 0] clamped entries of row m (exact: int64, |result|
// <= 2^24 is an fp32 integer). One thread per element.
kernel void gemm_h_fix(device float* C [[buffer(0)]], device const int* lst [[buffer(1)]], device const int* lr [[buffer(2)]],
                       device const short* wT [[buffer(3)]], constant long& N [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
    const uint n = p.x, m = p.y;                       // 2-D grid: no 64-bit division (emulated, slow)
    const int c = lst[m * 4];
    if (c == 0) return;
    device float* cp = C + (long)m * N + n;
    long acc = (long)*cp;
    for (int i = 0; i < c; i++) acc += (long)lr[m * 3 + i] * (long)wT[(long)lst[m * 4 + 1 + i] * N + n];
    *cp = (float)acc;
}
"""

_LIB_T = None
HALF_MAX = 2048
HOT_DIMS = (2, 13, 35)   # input dims where the t_dm-normalized activations of Qwen3-0.6B often exceed 2048 (speed only)


def lib_t():
    """The tensor-op library, or None where Metal 4 / MetalPerformancePrimitives is unavailable or XPLAT_HALF=0."""
    global _LIB_T
    if _LIB_T is None:
        _LIB_T = False
        if os.environ.get("XPLAT_HALF", "1") != "0" and hasattr(torch.mps, "compile_shader"):
            try:
                _LIB_T = torch.mps.compile_shader(SRC_T)
            except Exception:
                _LIB_T = False
    return _LIB_T or None


class HalfLin:
    """Weights of one Linear for gemm_h: wc half [N, K2] (see SRC_T), wT int16 [K, N], dpos int16 [K]."""
    def __init__(self, w, hot=()):
        N, K = w.shape
        big = (w.abs() > HALF_MAX).any(0)
        for d in hot:
            if d < K:
                big[d] = True
        D = big.nonzero()[:, 0]
        self.nD = int(D.numel())
        self.K2 = (K + 4 * self.nD + 31) // 32 * 32
        self.dpos = torch.full((K,), -1, dtype=torch.int16, device=w.device)
        self.dpos[D] = torch.arange(self.nD, dtype=torch.int16, device=w.device)
        wc = torch.zeros((N, self.K2), dtype=torch.float32, device=w.device)
        wc[:, :K] = w
        wc[:, D] = 0
        wd = w[:, D]
        s, a = torch.where(wd < 0, -1.0, 1.0), wd.abs()
        hi, lo = s * (a - a % 64), s * (a % 64)
        for j, piece in enumerate((hi, lo, hi, lo)):
            wc[:, K + j:K + 4 * self.nD:4] = piece
        self.wc = wc.to(torch.float16).contiguous()
        assert bool((self.wc.float() == wc).all())
        self.wT = w.t().to(torch.int16).contiguous()
        self.N, self.K = N, K
        self.hp = torch.tensor([self.K2, self.nD, 0], dtype=torch.int64, device=w.device)     # {K2, nD, write X}
        self.hp_x = torch.tensor([self.K2, self.nD, 1], dtype=torch.int64, device=w.device)


def gemm_h(X, hl):
    """X fp32 [..., K] (integers, ||row|| <= 2^12) . w^T for the HalfLin hl -> fp32 [..., N], exact (see SRC_T)."""
    shp = X.shape
    X = X.reshape(-1, hl.K).contiguous()
    M = X.shape[0]
    L = lib_t()
    Xc = torch.empty((M, hl.K2), dtype=torch.float16, device=X.device)
    lst = torch.empty((M, 4), dtype=torch.int32, device=X.device)
    lr = torch.empty((M, 3), dtype=torch.int32, device=X.device)
    L.split_x(X, Xc, lst, lr, hl.dpos, hl.K, hl.K2, hl.nD, threads=M * 256, group_size=256)
    C = _gemm_h(Xc, hl.wc, M, hl.N, hl.K2, split=False)[0]
    L.gemm_h_fix(C, lst, lr, hl.wT, hl.N, threads=[hl.N, M, 1], group_size=[256, 1, 1])
    return C.view(*shp[:-1], hl.N)


POISON = os.environ.get("XPLAT_POISON", "0") != "0"   # tests: fill new float buffers with garbage (catches reads
                                                     # of entries a kernel never wrote)


def _poison(t):
    if POISON and t.is_floating_point():
        t.fill_(1000.0)
    return t


def _e(ws, key, shape, dtype, dev):
    """torch.empty, or with a workspace dict ws a buffer cached under (key, shape, dtype) and reused by every later call
    with the same key (decode: a fresh MPS allocation per kernel call costs GPU time, ~5 us per call at 21 rows)."""
    if ws is None:
        return _poison(torch.empty(shape, dtype=dtype, device=dev))
    k = (key, tuple(shape), dtype)
    t = ws.get(k)
    if t is None:
        t = ws[k] = _poison(torch.empty(shape, dtype=dtype, device=dev))
    return t


class HX:
    """A half-GEMM input: X fp32 [R, K] (the normalized rows) and its split for one HalfLin: Xc half [R, K2], lst, lr."""
    def __init__(self, R, hl, X, dev, want_x=True, ws=None, key=""):
        self.X, self.R, self.hl, self.want_x = X, R, hl, want_x   # want_x False: X is not written (only Xc is used)
        self.Xc = _e(ws, key + ".Xc", (R, hl.K2), torch.float16, dev)
        self.lst = _e(ws, key + ".lst", (R, 4), torch.int32, dev)
        self.lr = _e(ws, key + ".lr", (R, 3), torch.int32, dev)

    def hs(self):
        return (self.Xc, self.lst, self.lr, self.hl.dpos, self.hl.hp_x if self.want_x else self.hl.hp)


def gemm_hx(hx, ws=None, key=""):
    """The half GEMM of an HX (no correction: the _h epilogues add it) -> fp32 split-K partials [ks, R, N]."""
    hl = hx.hl
    return _gemm_h(hx.Xc, hl.wc, hx.R, hl.N, hl.K2, ws=ws, key=key)


def _ksp(acc):
    """{ks, R N} of a gemm_hx output [ks, R, N] for the epilogue kernels."""
    return _prm((acc.shape[0], acc.shape[1] * acc.shape[2]), acc.device)


KS_NARROW = int(os.environ.get("XPLAT_KS_NARROW", "8"))   # decode o / down GEMMs (N = 1024): K split
KS_WIDE = int(os.environ.get("XPLAT_KS_WIDE", "2"))   # decode qkv / gu GEMMs: K in 2 (B=21 step 7.57 -> 7.38 ms)


def _gemm_h(A, B, M, N, K, split=True, ws=None, key=""):
    """A half [M, K] . B half [N, K]^T -> fp32 [ks, M, N] (ks = 1 unless split). Tiles and splits timed on the M5 Max
    with the weights of all 28 layers in turn (as in a forward; one layer's weights stay in the system cache): the
    N = 1024 Linears (o, down: K = 2048, 3072) have too few output tiles to stream their weights, so K is split in 8
    (4 above 64 rows): o / down at M = 21 28 / 42 -> 10 / 15 us. Not for large M (prefill), where the partials
    would be large and the GEMM is compute bound."""
    L = lib_t()
    ks = 1
    if split and N <= 1024 and M <= 512:
        ks = KS_NARROW if M <= 64 else 4
        tm, tn, sg, f = (32, 16, 1, L.gemm_hs_32x16) if M <= 32 else (64, 32, 2, L.gemm_hs_64x32s2)
    elif split and M <= 64 and KS_WIDE > 1:              # qkv / gu in decode: K split too (more threadgroups)
        ks = KS_WIDE
        tm, tn, sg, f = (16, 16, 1, L.gemm_hs_16x16) if M <= 16 else (32, 16, 1, L.gemm_hs_32x16)
    else:
        tm, tn, sg, f = (16, 16, 1, L.gemm_hs_16x16) if M <= 16 else (32, 16, 1, L.gemm_hs_32x16) if M <= 64 else \
            (64, 32, 2, L.gemm_hs_64x32s2) if M <= 256 else (64, 32, 1, L.gemm_hs_64x32s1)
    Kc = (K + ks - 1) // ks
    Kc = (Kc + 31) // 32 * 32
    ks = (K + Kc - 1) // Kc
    C = _e(ws, key + ".C", (ks, M, N), torch.float32, A.device)
    f(A, B, C, M, N, K, Kc, threads=[N // tn * 32 * sg, (M + tm - 1) // tm, ks], group_size=[32 * sg, 1, 1])
    return C


def normalize_h(x, t, hl, want_x=True, ws=None, key="nh"):
    """normalize(x, t, f32=True) whose output is also split for the HalfLin hl: (HX, s, s0)."""
    d = x.shape[-1]
    xc = x.contiguous().view(-1, d)
    R = xc.shape[0]
    hx = HX(R, hl, _e(ws, key + ".X", xc.shape, torch.float32, x.device), x.device, want_x, ws, key)
    s = _e(ws, key + ".s", (R,), torch.int64, x.device)
    s0 = _e(ws, key + ".s0", (R,), torch.int64, x.device)
    lib().normalize_rows_h(xc, hx.X, s, s0, _prm((d, t), x.device), *hx.hs(), threads=R * 256, group_size=256)
    return hx, s.view(R, 1), s0.view(R, 1)


def qkv_fused_h(acc, hx, mul, sh, Gq, Gk, cos, sin, Kc, Vc, pos0, t, vlim, B, T, ws=None, key="qkv"):
    """qkv_fused for the gemm_hx output acc fp32 [ks, B T, 4096] of hx (adds the partials and clamped-entry terms)."""
    q = _e(ws, key + ".q", (B, T, 16, 128), torch.int64, acc.device)
    lib().qkv_fused_h(acc, mul, sh, q, Kc, Vc, Gq, Gk, cos, sin, T, pos0, t, Kc.shape[1], vlim, hx.lst, hx.lr, hx.hl.wT, _ksp(acc),
                      B * T * 32, threads=(B * T * 32 + 7) // 8 * 256, group_size=256)
    return q


# threads per row of the decode epilogues (each row is one threadgroup; more threads = shorter serial chains)
_NT_NAME = {k: {128: k + "128", 256: k, 512: k + "512", 1024: k + "1k"} for k in ("gu_silu_norm_h", "lin_u_res_norm_h")}
NT_GU = int(os.environ.get("XPLAT_NT_GU", "512"))
NT_LURN = int(os.environ.get("XPLAT_NT_LURN", "512"))
NT_BIG = int(os.environ.get("XPLAT_NT_BIG", "256"))     # rows > 256 (prefill: throughput, not latency)

def lin_u_res_norm_h(acc, hx, s, s0, mul, sh, x, sat, t, hl_out, want_x=True, ws=None, key="lurn"):
    """lin_u_res_norm for the gemm_hx output acc of hx; the new normalized rows are split for hl_out. (x_new, HX)."""
    N = acc.shape[-1]
    R = acc.shape[1]
    assert N <= 1024 and acc.shape[-1] == N
    xo = _e(ws, key + ".xo", x.shape, torch.int64, acc.device)
    ho = HX(R, hl_out, _e(ws, key + ".X", (R, N), torch.float32, acc.device), acc.device, want_x, ws, key)
    sn = _e(ws, key + ".s", (R,), torch.int64, acc.device)
    s0n = _e(ws, key + ".s0", (R,), torch.int64, acc.device)
    nt = NT_LURN if R <= 256 else NT_BIG
    getattr(lib(), _NT_NAME["lin_u_res_norm_h"][nt])(acc, s, s0, mul, sh, x.contiguous(), xo, ho.X, sn, s0n, N, sat, t,
                                                    hx.lst, hx.lr, hx.hl.wT, *ho.hs(), _ksp(acc), threads=R * nt, group_size=nt)
    return xo, ho


def gu_silu_norm_h(acc, hx, mul, sh, sig, t, hl_out, want_x=True, ws=None, key="gu"):
    """gu_silu_norm for the gemm_hx output acc [R, 2F] of hx; output rows split for hl_out. (HX, s, s0)."""
    R, F = acc.shape[1], acc.shape[-1] // 2
    assert F <= 3072
    h = _e(ws, key + ".h", (1,), torch.int64, acc.device)   # unused (h stays in threadgroup memory)
    ho = HX(R, hl_out, _e(ws, key + ".X", (R, F), torch.float32, acc.device), acc.device, want_x, ws, key)
    s = _e(ws, key + ".s", (R,), torch.int64, acc.device)
    s0 = _e(ws, key + ".s0", (R,), torch.int64, acc.device)
    nt = NT_GU if R <= 256 else NT_BIG
    getattr(lib(), _NT_NAME["gu_silu_norm_h"][nt])(acc, mul, sh, sig, h, ho.X, s, s0, F, t, hx.lst, hx.lr, hx.hl.wT,
                                                  *ho.hs(), _ksp(acc), threads=R * nt, group_size=nt)
    return ho, s.view(R, 1), s0.view(R, 1)


def kv_pieces(K, V, Sx):
    """int16 caches K, V [B, maxlen, 8, 128] (first Sx positions) -> Kp half [B, 8, Sx, 256], Vt half [B, 8, 256, Sx]."""
    B = K.shape[0]
    Kp = torch.empty((B, 8, Sx, 256), dtype=torch.float16, device=K.device)
    Vt = torch.empty((B, 8, 256, Sx), dtype=torch.float16, device=K.device)
    lib().kv_pieces(K, V, Kp, Vt, K.shape[1], Sx, threads=[128, (Sx + 31) // 32, B * 8], group_size=[128, 1, 1])
    return Kp, Vt


SCORE_I8 = os.environ.get("XPLAT_SCORE_I8", "1") != "0"   # prefill scores on int8 tensor ops (gemm_score_i8)


def kv_pieces_i8(K, V, Sx):
    """kv_pieces with K as int8 pieces: (Kp int8 [B, 8, Sx, 256], Vt half [B, 8, 256, Sx], sk int32 [B, 8, Sx])."""
    B = K.shape[0]
    Kp = torch.empty((B, 8, Sx, 256), dtype=torch.int8, device=K.device)
    Vt = torch.empty((B, 8, 256, Sx), dtype=torch.float16, device=K.device)
    sk = torch.empty((B, 8, Sx), dtype=torch.int32, device=K.device)
    lib().kv_pieces_i8(K, V, Kp, Vt, sk, K.shape[1], Sx, threads=[128, (Sx + 31) // 32, B * 8], group_size=[128, 1, 1])
    return Kp, Vt, sk


_SC_NAME = {(16, 32, 1): "gemm_score_i8", (32, 32, 2): "gemm_score_i8_32x32s2", (32, 64, 2): "gemm_score_i8_32x64s2",
            (64, 64, 4): "gemm_score_i8_64x64s4", (32, 32, 1): "gemm_score_i8_32x32s1", (16, 64, 2): "gemm_score_i8_16x64s2",
            (32, 32, 4): "gemm_score_i8_32x32s4", (64, 32, 2): "gemm_score_i8_64x32s2"}
SC_TILE = tuple(int(x) for x in os.environ.get("XPLAT_SC_TILE", "32,32,2").split(","))   # rows, keys, simdgroups
_PV_NAME = {(32, 32, 1): "gemm_pv", (64, 32, 2): "gemm_pv_64x32s2", (32, 64, 2): "gemm_pv_32x64s2",
            (64, 64, 4): "gemm_pv_64x64s4", (32, 128, 4): "gemm_pv_32x128s4", (64, 32, 1): "gemm_pv_64x32s1"}
PV_TILE = tuple(int(x) for x in os.environ.get("XPLAT_PV_TILE", "32,64,2").split(","))   # rows, dims, simdgroups

def attention_ph(Q, Kc, Vc, pos0, exp_att, M, S, attn_elems, chunk=256):
    """IntModel.attention_p on the matrix units: Q int64 [B, T, 16, 128] at positions pos0.., the int16 caches
    Kc, Vc [B, maxlen, 8, 128] -> int64 [B, T, 2048]. Scores: one half GEMM of [qh | 0 ; ql | qh ; 0 | ql] (per query
    row) against [kh | kl] (K = 256): every sum has at most 256 terms of at most 255 * 255, below 2^24. P . v: one half
    GEMM of [P >> 8 ; P & 255] against [vh | vl]: sum_s P_s <= 2^16 + Sx / 2 and |vh|, |vl| <= 2^7 keep every sum
    below 2^24 for Sx < 2^17. Causal query chunks as attention_p. Same integers."""
    B, T = Q.shape[:2]
    Sx = pos0 + T
    assert Sx < 1 << 17
    dev = Q.device
    i8 = SCORE_I8 and lib_t() is not None
    if i8:
        Kp, Vt, sk = kv_pieces_i8(Kc, Vc, Sx)
    else:
        Kp, Vt = kv_pieces(Kc, Vc, Sx)
    Qc = Q.reshape(B, T, 2048).contiguous()
    out = torch.empty((B, T, 2048), dtype=torch.int64, device=dev)
    L = lib()
    for t0 in range(0, T, chunk):
        Tc = min(chunk, T - t0)
        n, R = pos0 + t0 + Tc, 2 * Tc
        if i8:
            Qp = torch.empty((B, 8, R, 256), dtype=torch.int8, device=dev)
            sq = torch.empty((B, 8, R), dtype=torch.int32, device=dev)
            L.q_pieces_i8(Qc, Qp, sq, Tc, t0, T, threads=[128, R, B * 8], group_size=[128, 1, 1])
        else:
            Qp = torch.empty((B, 8, R, 256), dtype=torch.float16, device=dev)
            L.q_pieces_h(Qc, Qp, Tc, t0, T, threads=[128, R, B * 8], group_size=[128, 1, 1])
        step = max(1, attn_elems // (8 * R * n))
        for b in range(0, B, step):
            nb = min(step, B - b)
            m = torch.empty((nb * 8, R, n), dtype=torch.int32, device=dev)
            if i8:
                sm_, sn_, ss_ = SC_TILE
                getattr(lib_t(), _SC_NAME[SC_TILE])(Qp[b:b + nb], Kp[b:b + nb], m, R, n, n, R * 256, Sx * 256, R * n, Tc,
                                                    pos0 + t0, sq[b:b + nb], sk[b:b + nb], Sx,
                                                    threads=[(n + sn_ - 1) // sn_ * 32 * ss_, (R + sm_ - 1) // sm_, nb * 8],
                                                    group_size=[32 * ss_, 1, 1])
            else:
                lib_t().gemm_score(Qp[b:b + nb], Kp[b:b + nb], m, R, n, n, R * 256, Sx * 256, R * n, Tc, pos0 + t0,
                                   threads=[(n + 31) // 32 * 32, (R + 15) // 16, nb * 8], group_size=[32, 1, 1])
            P2 = _poison(torch.empty((nb * 8, 2 * R, n), dtype=torch.float16, device=dev))   # softmax writes only what gemm_pv reads
            nr = nb * 8 * R
            L.softmax_ci2(m, P2, exp_att, R, Tc, n, pos0 + t0, M, S, nr, PV_TILE[0], threads=(nr + 3) // 4 * 128,
                          group_size=128)
            del m
            tm, tn, sgp = PV_TILE
            getattr(lib_t(), _PV_NAME[PV_TILE])(P2, Vt[b:b + nb], out, R, n, Sx, Tc, pos0 + t0, b, t0, T,
                                                threads=[128 // tn * 32 * sgp, (R + tm - 1) // tm, nb * 8], group_size=[32 * sgp, 1, 1])
            del P2
    return out


def rc_step(s, lo, hi, state, bad, bits8, lens, t, toks, cur, start, w, off):
    """xfast.VecDecoder.take + token bookkeeping for one unzip step (kernel rc_step): state int64 [4, B] (low, high,
    code, pos), bad uint8 [B], bits8 uint8 [B, L]; writes toks[:, t], cur, and the next window w, off in place."""
    B = s.shape[0]
    lib().rc_step(s, lo, hi, state, bad, bits8, bits8.shape[1], lens, t, toks, toks.shape[1], cur, start, w, off, B,
                  threads=B, group_size=min(B, 256))
