// CPU kernels for the integer model (the counterparts of mps_kernels.py): integer arithmetic only (int64 / int32,
// no float except reading fp32 GEMM outputs that hold exact integers below 2^24), so the results equal the torch
// int64 code in intmodel.py / intcdf.py / xfast.py bit for bit on any CPU. Parallel over rows with at::parallel_for.
// No signed overflow by the format's bounds (Sec. 3 of NOTES.md); right shifts of negatives go through fshr.
#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <cmath>
#include <cstdint>
#include <vector>

using i64 = int64_t;
using i32 = int32_t;

static inline i64 fshr(i64 x, i64 k) { return x >= 0 ? (x >> k) : -((-x + ((i64(1) << k) - 1)) >> k); }
static inline i64 bitlen(i64 m) { i64 n = 0; while (m > 0) { m >>= 1; n++; } return n; }
static inline i64 isqrt(i64 n) {
    if (n <= 0) return 0;
    i64 r = (i64)std::sqrt((double)n);
    while (r * r > n) r--;
    while ((r + 1) * (r + 1) <= n) r++;
    return r;
}

// intops.normalize on rows of x [R, d]: X (int64 or fp32), s, s0 [R]
std::vector<torch::Tensor> normalize(torch::Tensor x, i64 t, bool f32) {
    x = x.contiguous();
    const i64 d = x.size(-1), R = x.numel() / d;
    auto X = torch::empty({R, d}, x.options().dtype(f32 ? torch::kFloat32 : torch::kInt64));
    auto s = torch::empty({R}, x.options()), s0 = torch::empty({R}, x.options());
    const i64* xp = x.data_ptr<i64>();
    i64 *sp = s.data_ptr<i64>(), *s0p = s0.data_ptr<i64>();
    at::parallel_for(0, R, 16, [&](i64 a, i64 b) {
        for (i64 r = a; r < b; r++) {
            const i64* xr = xp + r * d;
            i64 m = 0;
            for (i64 i = 0; i < d; i++) { i64 v = xr[i] < 0 ? -xr[i] : xr[i]; m = v > m ? v : m; }
            i64 sh = bitlen(m) - 18; sh = sh > 0 ? sh : 0;
            i64 n2 = 0;
            for (i64 i = 0; i < d; i++) { i64 v = fshr(xr[i], sh); n2 += v * v; }
            const i64 sv = isqrt(n2) + 1, Rr = (t << 30) / sv;
            sp[r] = sv; s0p[r] = sh;
            if (f32) {
                float* Xr = X.data_ptr<float>() + r * d;
                for (i64 i = 0; i < d; i++) Xr[i] = (float)fshr(fshr(xr[i], sh) * Rr + (i64(1) << 29), 30);
            } else {
                i64* Xr = X.data_ptr<i64>() + r * d;
                for (i64 i = 0; i < d; i++) Xr[i] = fshr(fshr(xr[i], sh) * Rr + (i64(1) << 29), 30);
            }
        }
    });
    return {X, s, s0};
}

// IntModel.qk_norm of one 128-vector x (int64) at position pos into out (via a callback for the dtype)
template <typename F>
static inline void qk_one(const i64* x, i64 t, const i64* G, const int16_t* cs, const int16_t* sn, i64 pos, F put) {
    i64 m = 0;
    for (int i = 0; i < 128; i++) { i64 v = x[i] < 0 ? -x[i] : x[i]; m = v > m ? v : m; }
    i64 sh = bitlen(m) - 18; sh = sh > 0 ? sh : 0;
    i64 n2 = 0;
    for (int i = 0; i < 128; i++) { i64 v = fshr(x[i], sh); n2 += v * v; }
    const i64 Rr = (t << 30) / (isqrt(n2) + 1);
    i64 X[128];
    for (int i = 0; i < 128; i++) X[i] = fshr(fshr(fshr(x[i], sh) * Rr + (i64(1) << 29), 30) * G[i] + (1 << 13), 14);
    const int16_t *c = cs + pos * 64, *s = sn + pos * 64;
    for (int j = 0; j < 64; j++) {
        put(j, fshr(X[j] * c[j] - X[j + 64] * s[j] + (1 << 13), 14));
        put(j + 64, fshr(X[j + 64] * c[j] + X[j] * s[j] + (1 << 13), 14));
    }
}

// qkv int64 [B, T, n] -> out int64 [B, T, h, 128] from columns off + 128 head ..
torch::Tensor qk_rope(torch::Tensor qkv, i64 off, i64 h, torch::Tensor G, torch::Tensor cs, torch::Tensor sn, i64 pos0, i64 t) {
    qkv = qkv.contiguous();
    const i64 B = qkv.size(0), T = qkv.size(1), n = qkv.size(2);
    auto out = torch::empty({B, T, h, 128}, qkv.options());
    const i64* q = qkv.data_ptr<i64>();
    i64* o = out.data_ptr<i64>();
    const i64* Gp = G.data_ptr<i64>();
    const int16_t *c = cs.data_ptr<int16_t>(), *s = sn.data_ptr<int16_t>();
    at::parallel_for(0, B * T * h, 8, [&](i64 a, i64 b) {
        for (i64 r = a; r < b; r++) {
            const i64 bt = r / h, hd = r % h;
            i64* orow = o + r * 128;
            qk_one(q + bt * n + off + hd * 128, t, Gp, c, s, pos0 + bt % T, [&](int i, i64 v) { orow[i] = v; });
        }
    });
    return out;
}

// RoPE'd K and clamped V into the int16 cache Kc, Vc [B, maxlen, 8, 128] at positions pos0 ..
void kv_put(torch::Tensor qkv, torch::Tensor Kc, torch::Tensor Vc, i64 off, torch::Tensor G, torch::Tensor cs,
            torch::Tensor sn, i64 pos0, i64 t, i64 vlim) {
    qkv = qkv.contiguous();
    const i64 B = qkv.size(0), T = qkv.size(1), n = qkv.size(2), maxlen = Kc.size(1);
    const i64* q = qkv.data_ptr<i64>();
    int16_t *K = Kc.data_ptr<int16_t>(), *V = Vc.data_ptr<int16_t>();
    const i64* Gp = G.data_ptr<i64>();
    const int16_t *c = cs.data_ptr<int16_t>(), *s = sn.data_ptr<int16_t>();
    at::parallel_for(0, B * T * 8, 8, [&](i64 a, i64 b) {
        for (i64 r = a; r < b; r++) {
            const i64 bt = r / 8, hd = r % 8, bb = bt / T, pos = pos0 + bt % T;
            const i64 dst = ((bb * maxlen + pos) * 8 + hd) * 128;
            qk_one(q + bt * n + off + hd * 128, t, Gp, c, s, pos, [&](int i, i64 v) { K[dst + i] = (int16_t)v; });
            const i64* vr = q + bt * n + off + 1024 + hd * 128;
            for (int i = 0; i < 128; i++) { i64 v = vr[i]; V[dst + i] = (int16_t)(v > vlim ? vlim : (v < -vlim ? -vlim : v)); }
        }
    });
}

// floor((acc m + 2^(sh-1)) / 2^sh) from the fp32 GEMM output acc [R, N]
torch::Tensor lin_n(torch::Tensor acc, torch::Tensor m, torch::Tensor sh, bool int32) {
    acc = acc.contiguous();
    const i64 N = acc.size(-1), R = acc.numel() / N;
    auto out = torch::empty(acc.sizes(), acc.options().dtype(int32 ? torch::kInt32 : torch::kInt64));
    const float* a = acc.data_ptr<float>();
    const i64 *mp = m.data_ptr<i64>(), *sp = sh.data_ptr<i64>();
    at::parallel_for(0, R, 1, [&](i64 r0, i64 r1) {
        for (i64 r = r0; r < r1; r++) {
            if (int32) {
                i32* o = out.data_ptr<i32>() + r * N;
                for (i64 c = 0; c < N; c++) o[c] = (i32)fshr((i64)a[r * N + c] * mp[c] + (i64(1) << (sp[c] - 1)), sp[c]);
            } else {
                i64* o = out.data_ptr<i64>() + r * N;
                for (i64 c = 0; c < N; c++) o[c] = fshr((i64)a[r * N + c] * mp[c] + (i64(1) << (sp[c] - 1)), sp[c]);
            }
        }
    });
    return out;
}

// clamp(x + requant(acc s m, sh - s0), -sat, sat)
torch::Tensor lin_u_res(torch::Tensor acc, torch::Tensor s, torch::Tensor s0, torch::Tensor m, torch::Tensor sh,
                        torch::Tensor x, i64 sat) {
    acc = acc.contiguous(); s = s.contiguous(); s0 = s0.contiguous(); x = x.contiguous();
    const i64 N = acc.size(-1), R = acc.numel() / N;
    auto out = torch::empty(acc.sizes(), x.options());
    const float* a = acc.data_ptr<float>();
    const i64 *spp = s.data_ptr<i64>(), *s0p = s0.data_ptr<i64>(), *mp = m.data_ptr<i64>(), *shp = sh.data_ptr<i64>();
    const i64* xp = x.data_ptr<i64>();
    i64* o = out.data_ptr<i64>();
    at::parallel_for(0, R, 1, [&](i64 r0, i64 r1) {
        for (i64 r = r0; r < r1; r++)
            for (i64 c = 0; c < N; c++) {
                const i64 k = r * N + c, e = shp[c] - s0p[r];
                const i64 p = (i64)a[k] * spp[r] * mp[c];
                i64 y = xp[k] + (e > 0 ? fshr(p + (i64(1) << (e - 1)), e) : p * (i64(1) << (-e)));
                o[k] = y > sat ? sat : (y < -sat ? -sat : y);
            }
    });
    return out;
}

// IntModel.silu_mul(gu[..., :F], gu[..., F:])
torch::Tensor silu_mul(torch::Tensor gu, torch::Tensor sig) {
    gu = gu.contiguous();
    const i64 F2 = gu.size(-1), F = F2 / 2, R = gu.numel() / F2;
    auto sizes = gu.sizes().vec(); sizes.back() = F;
    auto out = torch::empty(sizes, gu.options());
    const i64 *g = gu.data_ptr<i64>(), *sg = sig.data_ptr<i64>();
    i64* o = out.data_ptr<i64>();
    at::parallel_for(0, R, 1, [&](i64 r0, i64 r1) {
        for (i64 r = r0; r < r1; r++)
            for (i64 c = 0; c < F; c++) {
                const i64 gv = g[r * F2 + c], u = g[r * F2 + F + c], av = gv < 0 ? -gv : gv;
                i64 idx = av >> 6; idx = idx > 1024 ? 1024 : idx;
                const i64 fr = idx >= 1024 ? 0 : (av & 63), s0 = sg[idx];
                i64 sv = s0 + fshr((sg[idx + 1] - s0) * fr + 32, 6);
                if (gv < 0) sv = 65536 - sv;
                o[r * F + c] = fshr(fshr(gv * sv + (1 << 15), 16) * u + (1 << 11), 12);
            }
    });
    return out;
}

// IntModel._softmax of one score row acc[0 .. nv) (keys >= nv masked): P into p[0 .. nv)
static inline void softmax_row(const i64* acc, i64 nv, const i64* ex, i64 M, i64 S, i64* p) {
    i64 mx = acc[0];
    for (i64 s = 1; s < nv; s++) mx = acc[s] > mx ? acc[s] : mx;
    i64 E = 0;
    for (i64 s = 0; s < nv; s++) {
        i64 d = mx - acc[s]; d = d < 2147483647 ? d : 2147483647;
        i64 i = (d * M) >> S;
        p[s] = ex[i < 4095 ? i : 4095]; E += p[s];
    }
    const i64 r = (i64(1) << 44) / E;
    for (i64 s = 0; s < nv; s++) p[s] = (p[s] * r + (i64(1) << 27)) >> 28;
}

// decode attention: q int64 [B, 16, 128], int16 cache K, V [B, maxlen, 8, 128], keys 0 .. Sx-1 -> int64 [B, 1, 2048].
// One task per (b, kv head): both query heads 2 hk, 2 hk + 1 in one pass over K and V. Products in int32
// (q k: |partial sums| <= ||q|| ||k|| < 2^30; P v: P <= 2^16, |v| < 2^15), P.v sums in int64.
torch::Tensor attn_decode(torch::Tensor q, torch::Tensor Kc, torch::Tensor Vc, torch::Tensor ex, i64 Sx, i64 M, i64 S) {
    q = q.contiguous();
    const i64 B = q.size(0), maxlen = Kc.size(1);
    auto out = torch::empty({B, 1, 2048}, q.options());
    const i64* qp = q.data_ptr<i64>();
    const int16_t *K = Kc.data_ptr<int16_t>(), *V = Vc.data_ptr<int16_t>();
    const i64* e = ex.data_ptr<i64>();
    i64* o = out.data_ptr<i64>();
    at::parallel_for(0, B * 8, 1, [&](i64 a, i64 b) {
        std::vector<i64> acc0(Sx), acc1(Sx), P0(Sx), P1(Sx);
        int32_t q0[128], q1[128];
        for (i64 r = a; r < b; r++) {
            const i64 bb = r / 8, hk = r % 8;
            for (int i = 0; i < 128; i++) { q0[i] = (int32_t)qp[(bb * 16 + 2 * hk) * 128 + i]; q1[i] = (int32_t)qp[(bb * 16 + 2 * hk + 1) * 128 + i]; }
            const int16_t* kb = K + (bb * maxlen * 8 + hk) * 128;
            for (i64 s = 0; s < Sx; s++) {
                const int16_t* k = kb + s * 1024;
                int32_t a0 = 0, a1 = 0;
                for (int i = 0; i < 128; i++) { const int32_t kv = k[i]; a0 += q0[i] * kv; a1 += q1[i] * kv; }
                acc0[s] = a0; acc1[s] = a1;
            }
            softmax_row(acc0.data(), Sx, e, M, S, P0.data());
            softmax_row(acc1.data(), Sx, e, M, S, P1.data());
            i64 r0[128] = {0}, r1[128] = {0};
            const int16_t* vb = V + (bb * maxlen * 8 + hk) * 128;
            for (i64 s = 0; s < Sx; s++) {
                const int32_t p0 = (int32_t)P0[s], p1 = (int32_t)P1[s];
                const int16_t* v = vb + s * 1024;
                for (int i = 0; i < 128; i++) { const int32_t vv = v[i]; r0[i] += (i64)(p0 * vv); r1[i] += (i64)(p1 * vv); }
            }
            for (int i = 0; i < 128; i++) { o[bb * 2048 + 2 * hk * 128 + i] = r0[i]; o[bb * 2048 + (2 * hk + 1) * 128 + i] = r1[i]; }
        }
    });
    return out;
}

// prefill: score pieces m fp32 [G, 3R, Sx] (q2 | q1 | q0 rows) -> P fp32 [G, R, Sx] (0 where masked)
torch::Tensor softmax_c(torch::Tensor m, i64 R, i64 T, i64 pos0, torch::Tensor ex, i64 M, i64 S) {
    m = m.contiguous();
    const i64 hk = m.size(1), Sx = m.size(3), G = m.size(0) * hk;
    auto out = torch::zeros({m.size(0), hk, R, Sx}, m.options());
    const float* mp = m.data_ptr<float>();
    float* op = out.data_ptr<float>();
    const i64* e = ex.data_ptr<i64>();
    at::parallel_for(0, G * R, 1, [&](i64 a, i64 b) {
        std::vector<i64> acc(Sx), P(Sx);
        for (i64 row = a; row < b; row++) {
            const i64 g = row / R, r = row % R, nv = pos0 + r % T + 1;
            const float *m2 = mp + (g * 3 * R + r) * Sx, *m1 = m2 + R * Sx, *m0 = m1 + R * Sx;
            for (i64 s = 0; s < nv; s++) acc[s] = (i64)m2[s] * 1024 + (i64)m1[s] * 32 + (i64)m0[s];
            softmax_row(acc.data(), nv, e, M, S, P.data());
            float* pr = op + (g * R + r) * Sx;
            for (i64 s = 0; s < nv; s++) pr[s] = (float)P[s];
        }
    });
    return out;
}

// xfast.search (s, lo, hi) or, with tok given, intcdf.bounds_rows (lo, hi) of int32 logits [R, V]
static void cdf_rows(const i32* lg, i64 R, i64 V, const i64* tab, i64 ntab, const i64* w, const i64* off, const i64* tok,
                     i64* so, i64* lo, i64* hi) {
    at::parallel_for(0, R, 1, [&](i64 a, i64 b) {
        for (i64 r = a; r < b; r++) {
            const i32* l = lg + r * V;
            i32 mx = l[0];
            for (i64 j = 1; j < V; j++) mx = l[j] > mx ? l[j] : mx;
            auto ev = [&](i64 j) { i64 d = (i64)mx - l[j]; return tab[d < ntab - 1 ? d : ntab - 1]; };
            i64 tot = 0;
            for (i64 j = 0; j < V; j++) tot += ev(j);
            i64 k = bitlen(tot) - 32; k = k > 0 ? k : 0;
            const i64 Cs = tot >> k, Bq = (i64(1) << 30) - 2 * V;
            i64 s, Pm, Ps;                                           // P[s - 1], P[s]
            if (tok) {
                s = tok[r];
                i64 P = 0;
                for (i64 j = 0; j < s; j++) P += ev(j);
                Pm = P; Ps = P + ev(s);
            } else {
                const i64 T = (((off[r] + 1) << 30) - 1) / w[r];
                i64 P = ev(0); s = 0;                                // P = P[s]
                for (i64 j = 1; j < V; j++) {                        // cdf[j] <= T is monotone in j
                    const i64 rr = T - 2 * j + 1;
                    if (rr > 0 && (P >> k) * Bq < rr * Cs) { s = j; P += ev(j); } else break;
                }
                Ps = P; Pm = P - ev(s);
                so[r] = s;
            }
            lo[r] = s == 0 ? 0 : ((Pm >> k) * Bq) / Cs + 2 * s;
            hi[r] = ((Ps >> k) * Bq) / Cs + 2 * (s + 1);
        }
    });
}

std::vector<torch::Tensor> cdf_search(torch::Tensor lg, torch::Tensor tab, torch::Tensor w, torch::Tensor off) {
    lg = lg.contiguous(); w = w.contiguous(); off = off.contiguous();
    const i64 R = lg.size(0), V = lg.size(1);
    auto o = torch::TensorOptions().dtype(torch::kInt64);
    auto s = torch::empty({R}, o), lo = torch::empty({R}, o), hi = torch::empty({R}, o);
    cdf_rows(lg.data_ptr<i32>(), R, V, tab.data_ptr<i64>(), tab.size(0), w.data_ptr<i64>(), off.data_ptr<i64>(), nullptr,
             s.data_ptr<i64>(), lo.data_ptr<i64>(), hi.data_ptr<i64>());
    return {s, lo, hi};
}

std::vector<torch::Tensor> cdf_bounds(torch::Tensor lg, torch::Tensor tab, torch::Tensor tok) {
    lg = lg.contiguous(); tok = tok.to(torch::kInt64).contiguous();
    const i64 R = lg.size(0), V = lg.size(1);
    auto o = torch::TensorOptions().dtype(torch::kInt64);
    auto lo = torch::empty({R}, o), hi = torch::empty({R}, o);
    cdf_rows(lg.data_ptr<i32>(), R, V, tab.data_ptr<i64>(), tab.size(0), nullptr, nullptr, tok.data_ptr<i64>(),
             nullptr, lo.data_ptr<i64>(), hi.data_ptr<i64>());
    return {lo, hi};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("normalize", &normalize); m.def("qk_rope", &qk_rope); m.def("kv_put", &kv_put); m.def("lin_n", &lin_n);
    m.def("lin_u_res", &lin_u_res); m.def("silu_mul", &silu_mul); m.def("attn_decode", &attn_decode);
    m.def("softmax_c", &softmax_c); m.def("cdf_search", &cdf_search); m.def("cdf_bounds", &cdf_bounds);
}
