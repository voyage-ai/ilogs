// Sorts many strings that lie in one text, none of which is the start of another, by their bytes: 8 bytes at a time, so
// that a string costs one read of the text per 8 bytes that it shares with others. Used by phrases.hpp.
#pragma once
#include "builders.hpp"
#include <algorithm>
#include <array>

namespace ilogs_search {

// A phrase suffix bucket has a common two-byte prefix. When at most 2^16 suffixes
// remain, replace those bytes by a trailing ordinal, sorting one word per suffix.
// Equal 48-bit keys still need the normal deeper string comparison.
struct Tagged48 {
    static constexpr u64 LOW = 65535, PREFIX = LOW << 48;
    using V = __m512i;
    // AVX-512 bitonic networks. Sentinel and a possible maximum word are interchangeable.
    template <int Distance, int Mask> static inline V cmp(V x) {
        V y;
        if constexpr (Distance == 1)
            y = _mm512_shuffle_epi32(x, _MM_PERM_BADC);
        else if constexpr (Distance == 2)
            y = _mm512_shuffle_i64x2(x, x, _MM_SHUFFLE(2, 3, 0, 1));
        else
            y = _mm512_shuffle_i64x2(x, x, _MM_SHUFFLE(1, 0, 3, 2));
        return _mm512_mask_max_epu64(_mm512_min_epu64(x, y), Mask, x, y);
    }
    static inline V reverse(V x) { return _mm512_permutexvar_epi64(_mm512_set_epi64(0, 1, 2, 3, 4, 5, 6, 7), x); }
    static inline V finish8(V x) { return cmp<1, 0xaa>(cmp<2, 0xcc>(cmp<4, 0xf0>(x))); }
    static inline V sort8(V x) { return finish8(cmp<1, 0x5a>(cmp<2, 0x3c>(cmp<1, 0x66>(x)))); }
    static inline void split(V& a, V& b) {
        V x = _mm512_min_epu64(a, b);
        b = _mm512_max_epu64(a, b);
        a = x;
    }
    static inline void finish16(V& a, V& b) {
        split(a, b);
        a = finish8(a);
        b = finish8(b);
    }
    static inline void sort16(V& a, V& b) {
        a = sort8(a);
        b = reverse(sort8(b));
        finish16(a, b);
    }
    static inline __mmask8 tail(u64 n) { return (__mmask8)((1u << n) - 1); }
    static inline V read(const u64* p, u64 n) { return _mm512_mask_loadu_epi64(_mm512_set1_epi64(-1), tail(n), p); }
    static inline void leaf(u64* p, u64 n) {
        if (n < 2)
            return;
        if (n <= 8) {
            _mm512_mask_storeu_epi64(p, tail(n), sort8(read(p, n)));
            return;
        }
        V a = _mm512_loadu_si512(p);
        if (n <= 16) {
            V b = read(p + 8, n - 8);
            sort16(a, b);
            _mm512_storeu_si512(p, a);
            _mm512_mask_storeu_epi64(p + 8, tail(n - 8), b);
            return;
        }
        V b = _mm512_loadu_si512(p + 8), c = read(p + 16, std::min<u64>(8, n - 16));
        V d = n > 24 ? read(p + 24, n - 24) : _mm512_set1_epi64(-1);
        sort16(a, b);
        sort16(c, d);
        V e = reverse(d), f = reverse(c);
        split(a, e);
        split(b, f);
        finish16(a, b);
        finish16(e, f);
        _mm512_storeu_si512(p, a);
        _mm512_storeu_si512(p + 8, b);
        _mm512_mask_storeu_epi64(p + 16, tail(std::min<u64>(8, n - 16)), e);
        if (n > 24)
            _mm512_mask_storeu_epi64(p + 24, tail(n - 24), f);
    }
    // Scratch has n + 8 slots. Smaller keys remain in situ. A gap of 8 between the
    // other two bands permits a full vector store into the growing upper band.
    static void sort(u64* k, u64 n, u64* scratch) {
        while (n > 32) {
            const V sample = _mm512_i64gather_epi64(
                _mm512_mullo_epi64(_mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1), _mm512_set1_epi64(n / 16)), k, 8);
            const u64 pivot = _mm_cvtsi128_si64(_mm512_extracti64x2_epi64(sort8(sample), 2)) & ~LOW;
            const V P = _mm512_set1_epi64(pivot), Q = _mm512_set1_epi64(pivot | LOW);
            u64 a = 0, b = 0, e = n + 8;
            // A full vector store into the lower partition can reach
            // only the current input vector, which is already in a register.
            // Keep the partial store for the final short input.
            u64 i = 0;
            for (; i + 8 <= n; i += 8) {
                const auto x0 = _mm512_loadu_si512(k + i + 0);
                const __mmask8 l0 = _mm512_cmplt_epu64_mask(x0, P), g0 = _mm512_cmpgt_epu64_mask(x0, Q);
                const __mmask8 m0 = ~(l0 | g0);
                const auto lower0 = _mm512_maskz_compress_epi64(l0, x0);
                const auto upper0 = _mm512_maskz_compress_epi64(g0, x0);
                _mm512_storeu_si512(k + a, lower0);
                _mm512_storeu_si512(scratch + b, upper0);
                a += __builtin_popcount(l0);
                b += __builtin_popcount(g0);
                if (m0) {
                    e -= __builtin_popcount(m0);
                    _mm512_mask_compressstoreu_epi64(scratch + e, m0, x0);
                }
            }
            for (; i < n; i += 8) {
                const __mmask8 valid = n - i >= 8 ? 255 : tail(n - i);
                const V x = _mm512_maskz_loadu_epi64(valid, k + i);
                const __mmask8 lt = _mm512_mask_cmplt_epu64_mask(valid, x, P);
                const __mmask8 gt = _mm512_mask_cmpgt_epu64_mask(valid, x, Q);
                const __mmask8 eq = valid & ~(lt | gt);
                const int l = __builtin_popcount(lt);
                _mm512_mask_storeu_epi64(k + a, tail(l), _mm512_maskz_compress_epi64(lt, x));
                a += l;
                _mm512_storeu_si512(scratch + b, _mm512_maskz_compress_epi64(gt, x));
                b += __builtin_popcount(gt);
                if (eq) {
                    e -= __builtin_popcount(eq);
                    _mm512_mask_compressstoreu_epi64(scratch + e, eq, x);
                }
            }
            const u64 equal = n - a - b;
            memcpy(k + a, scratch + e, equal * sizeof(u64));
            memcpy(k + n - b, scratch, b * sizeof(u64));
            if (a < b) {
                sort(k, a, scratch);
                k += a + equal;
                n = b;
            } else {
                sort(k + n - b, b, scratch);
                n = a;
            }
        }
        leaf(k, n);
    }
    // Use only for the first 8 known bytes, with w initially the identity.
    // A nonuniform prefix falls through without modifying k or w.
    static bool run(u64* k, u64* w, u64 n, u64* scratch) {
        if (n < 32 || n > LOW + 1)
            return false;
        const u64 top = k[0] & PREFIX;
        u64 change = 0;
        for (u64 j = 0; j < n; ++j)
            change |= k[j] ^ k[0];
        if (change & PREFIX)
            return false;
        if (!change)
            return true;
        for (u64 j = 0; j < n; ++j)
            k[j] = (k[j] << 16) | j;
        sort(k, n, scratch);
        for (u64 j = 0; j < n; ++j) {
            const u64 x = k[j];
            w[j] = x & LOW;
            k[j] = top | (x >> 16);
        }
        return true;
    }
};

// Pairs (key, value) by key: quicksort, 8 pairs at a time
struct PairSort {
    static void few(u64* k, u64* v, u64 n) {
        for (u64 i = 1; i < n; i++) {
            const u64 x = k[i], y = v[i];
            u64 j = i;
            for (; j && k[j - 1] > x; j--) {
                k[j] = k[j - 1];
                v[j] = v[j - 1];
            }
            k[j] = x;
            v[j] = y;
        }
    }
    // tk, tv: room for n + 16
    static void sort(u64* k, u64* v, u64 n, u64* tk, u64* tv) {
        while (n > 24) {
            u64 p[9];
            const int m = n > 512 ? 9 : 5;
            for (int i = 0; i < m; i++)
                p[i] = k[(n - 1) * (2 * i + 1) / (2 * m)];
            std::sort(p, p + m);
            // smaller keys stay in front, where the pairs are read already; greater ones go to tk, tv, and the values
            // of equal ones to the end of tv
            const __m512i P = _mm512_set1_epi64((long long)p[m / 2]);
            u64 a = 0, b = 0, e = n + 8;
            for (u64 i = 0; i < n; i += 8) {
                const __mmask8 in = n - i >= 8 ? 0xFF : (__mmask8)((1u << (n - i)) - 1);
                const __m512i x = _mm512_maskz_loadu_epi64(in, k + i), y = _mm512_maskz_loadu_epi64(in, v + i);
                const __mmask8 l = _mm512_mask_cmplt_epu64_mask(in, x, P), g = _mm512_mask_cmpgt_epu64_mask(in, x, P),
                               q = in & ~(l | g);
                const int nl = __builtin_popcount(l), nq = __builtin_popcount(q);
                _mm512_mask_storeu_epi64(k + a, (__mmask8)((1u << nl) - 1), _mm512_maskz_compress_epi64(l, x));
                _mm512_mask_storeu_epi64(v + a, (__mmask8)((1u << nl) - 1), _mm512_maskz_compress_epi64(l, y));
                a += nl;
                _mm512_storeu_si512(tk + b, _mm512_maskz_compress_epi64(g, x));
                _mm512_mask_storeu_epi64(tv + b, (__mmask8)((1u << __builtin_popcount(g)) - 1),
                                         _mm512_maskz_compress_epi64(g, y));
                b += __builtin_popcount(g);
                e -= nq;
                _mm512_mask_storeu_epi64(tv + e, (__mmask8)((1u << nq) - 1), _mm512_maskz_compress_epi64(q, y));
            }
            const u64 z = n + 8 - e;
            std::fill(k + a, k + a + z, p[m / 2]);
            memcpy(v + a, tv + e, z * 8);
            memcpy(k + a + z, tk, b * 8);
            memcpy(v + a + z, tv, b * 8);
            if (a < b) {
                sort(k, v, a, tk, tv);
                k += a + z;
                v += a + z;
                n = b;
            } else {
                sort(k + a + z, v + a + z, b, tk, tv);
                n = a;
            }
        }
        few(k, v, n);
    }
};

// What S says of a string, by its reference (64 bits): fetch(ref): it will be asked for; at(ref): its place in the text
// `T`; BACK: whether it is read backwards from there. Strings that share MOST bytes are compared by order(ref) instead.
// SHARED: each has 64 bits more in more[], and share[i], i > 0, gets how many bytes strings i - 1 and i of the order
// share (255: that or more)
template <class S> struct StringSort {
    static constexpr u32 BITS = 16;
    static constexpr u64 PART = 1 << BITS, TASK = 1 << 12;
    struct Group {  // strings that share `depth` bytes
        u32 at, n;
        u64 depth;
    };
    struct Room {
        std::vector<u64> k, w, r, tk, tw;
        std::vector<Group> g, h;
    };
    const S& s;
    const u8* const T;
    u64* const all;
    u64* const more;  // 64 bits that go with each string, or null
    u8* const share;

    StringSort(const S& s, u64* all, u64* more = nullptr, u8* share = nullptr)
        : s(s), T(s.T), all(all), more(more), share(share) {}

    static Room& room() {
        static thread_local Room b;
        if (b.k.empty())
            for (auto* v : {&b.k, &b.w, &b.r, &b.tk, &b.tw})
                v->resize(PART + 24);
        return b;
    }
    // the 8 bytes from depth on, the first one highest
    u64 load(u64 at, u64 depth) const {
        u64 x = 0;
        if (!S::BACK) {
            memcpy(&x, T + at + depth, 8);
            return __builtin_bswap64(x);
        }
        if (at >= depth + 8)
            memcpy(&x, T + at - depth - 8, 8);
        else if (at > depth)  // the text starts
            memcpy((u8*)&x + 8 - (at - depth), T, at - depth);
        return x;
    }
    void fetch(u64 at, u64 depth) const { __builtin_prefetch(S::BACK ? T + at - depth - 8 : T + at + depth); }
    void shares(const u64* a, u64 bytes) const {
        if (S::SHARED)
            share[a - all] = (u8)std::min<u64>(bytes, 255);
    }

    // n <= PART strings that share `depth` bytes; known: their next 8 bytes, or none. They come back in the new order.
    // then: the 8 bytes after these, if known too
    void part(u64* a, u64 n, u64 depth, u64* known, const u64* then = nullptr) const {
        if (n < 2)
            return;
        Room& b = room();
        // The caller needs the leading keys in sorted order. Sort them
        // in their destination and use private scratch for deeper keys.
        u64 *k = known ? known : b.k.data(), *const w = b.w.data();  // w: place << BITS | number
        for (u64 i = 0; i < n; i++) {
            w[i] = i;
            if (known)  // most of these places are never asked for
                continue;
            if (i + 24 < n)
                s.fetch(a[i + 24]);
            const u64 at = s.at(a[i]);
            fetch(at, depth);
            w[i] |= at << BITS;
        }
        const auto keys = [&](const Group& x) {
            u64 *const kk = k + x.at, *const ww = w + x.at;
            for (u32 j = 0; j < x.n; j++) {
                if (j + 12 < x.n)
                    fetch(ww[j + 12] >> BITS, x.depth);
                kk[j] = x.depth < S::MOST ? load(ww[j] >> BITS, x.depth) : s.order(a[ww[j] & (PART - 1)]);
            }
        };
        // the places of the strings that share the known bytes too
        const auto look_up = [&] {
            u64 m = 0;
            for (const Group& x : b.h)
                for (u32 j = x.at; j < x.at + x.n; j++)
                    b.tk[m++] = j;
            for (u64 i = 0; i < m; i++) {
                if (i + 24 < m)
                    s.fetch(a[w[b.tk[i + 24]]]);
                u64& x = w[b.tk[i]];
                const u64 at = s.at(a[x]);
                fetch(at, depth + (then ? 16 : 8));
                x |= at << BITS;
            }
        };
        bool first = known, second = false;
        b.g.assign(1, {0, (u32)n, depth});
        if (!known)
            keys(b.g[0]);
        while (!b.g.empty()) {
            b.h.clear();
            for (const Group& x : b.g) {
                u64 *const kk = k + x.at, *const ww = w + x.at;
                if (S::SHARED && first && x.at == 0 && x.n == n && Tagged48::run(kk, ww, n, b.tk.data())) {
                    // Equal keys continue through the standard deeper comparison.
                } else if (x.n == 2) {
                    if (kk[0] > kk[1]) {
                        std::swap(kk[0], kk[1]);
                        std::swap(ww[0], ww[1]);
                    }
                } else
                    PairSort::sort(kk, ww, x.n, b.tk.data(), b.tw.data());
                // Boundaries are the number of equal leading bytes in
                // adjacent keys. Each contiguous run of equal pairs needs
                // another comparison. Join the run crossing a 64-pair
                // boundary to the preceding group.
                if constexpr (S::SHARED) {
                    if (x.n >= 32) {
                        const auto base = _mm512_set1_epi64(x.depth);
                        const auto cap = _mm512_set1_epi64(255);
                        for (u32 i = 1; i < x.n; i += 64) {
                            const u32 m = std::min(64u, x.n - i);
                            u64 same = 0;
                            for (u32 j = 0; j < m; j += 8) {
                                const __mmask8 active = m - j >= 8 ? 255 : (1u << (m - j)) - 1;
                                const auto curr = _mm512_maskz_loadu_epi64(active, kk + i + j);
                                const auto prev = _mm512_maskz_loadu_epi64(active, kk + i + j - 1);
                                const auto diff = _mm512_xor_si512(curr, prev);
                                const auto off = _mm512_srli_epi64(_mm512_lzcnt_epi64(diff), 3);
                                const auto lcp = _mm512_min_epu64(_mm512_add_epi64(off, base), cap);
                                _mm512_mask_cvtepi64_storeu_epi8(share + (a - all) + x.at + i + j, active, lcp);
                                same |= u64(active & _mm512_cmpeq_epi64_mask(curr, prev)) << j;
                            }
                            while (same) {
                                const u32 bit = __builtin_ctzll(same);
                                const u64 q = same >> bit;
                                const u32 len = q == ~0ull ? 64 : __builtin_ctzll(~q);
                                const u32 pos = x.at + i + bit;
                                if (!b.h.empty() && b.h.back().at + b.h.back().n == pos)
                                    b.h.back().n += len;
                                else
                                    b.h.push_back({pos - 1, len + 1, x.depth + 8});
                                same &= ~(_bzhi_u64(~0ull, len) << bit);
                            }
                        }
                        continue;
                    }
                }
                for (u32 i = 0; i < x.n;) {
                    u32 j = i + 1;
                    while (j < x.n && kk[j] == kk[i])
                        j++;
                    if (i)
                        shares(a + x.at + i, x.depth + __builtin_clzll(kk[i] ^ kk[i - 1]) / 8);
                    if (j - i > 1)
                        b.h.push_back({x.at + i, j - i, x.depth + 8});
                    i = j;
                }
            }
            if (first) {
                k = b.k.data();
                first = false;
                if (then) {
                    for (const Group& x : b.h)
                        for (u32 j = x.at; j < x.at + x.n; j++)
                            k[j] = then[w[j]];
                    b.g.swap(b.h);
                    second = true;
                    continue;
                }
                look_up();
            } else if (second) {
                look_up();
                second = false;
            }
            const size_t G = b.h.size();
            for (size_t i = 0; i < G; i++) {
                if (i + 8 < G)
                    for (u32 j = 0; j < std::min(b.h[i + 8].n, 16u); j++)
                        fetch(w[b.h[i + 8].at + j] >> BITS, b.h[i + 8].depth);
                Group& x = b.h[i];
                if (x.n <= 8 || (x.depth >= depth + 64 && x.depth % 512 < 8)) {  // pass what they all share at once
                    const u64 *const ww = w + x.at, first = ww[0] >> BITS;
                    u64 l = std::min<u64>(x.depth + 4096, S::MOST);
                    for (u32 j = 1; j < x.n; j++) {
                        if (j + 12 < x.n)
                            fetch(ww[j + 12] >> BITS, x.depth);
                        for (u64 d = x.depth; d < l; d += 8)
                            if (const u64 y = load(first, d) ^ load(ww[j] >> BITS, d))
                                l = std::min<u64>(l, d + __builtin_clzll(y) / 8);
                    }
                    x.depth = std::max(l, x.depth);
                }
                keys(x);
            }
            b.g.swap(b.h);
        }
        const auto permute = [&](u64* x) {
            for (u64 i = 0; i < n; i++)
                b.r[i] = x[w[i] & (PART - 1)];
            memcpy(x, b.r.data(), n * 8);
        };
        permute(a);
        if (S::SHARED)
            permute(more + (a - all));
    }

    // f(from, to) for parts of n, as tasks if there is much
    template <class F> static void parts(u64 n, u64 T, F f) {
#pragma omp taskloop grainsize(1) if (T > 1)
        for (u64 x = 0; x < T; x++)
            f(x, n * x / T, n * (x + 1) / T);
    }

    // n numbers for a while, not set. Where they are many, some of the threads get their pages (see PAGE_THREADS)
    struct Numbers {
        u64* const p;
        const u64 n;
        explicit Numbers(u64 n) : p((u64*)malloc(n * 8)), n(n) {
            if (n >> 24)
                parts(n, PAGE_THREADS, [&](u64, u64 i, u64 e) { get_pages(p + i, (e - i) * 8); });
        }
        Numbers(const Numbers&) = delete;
        ~Numbers() {
            if (n >> 24)
                parts(n / 512 - 1, PAGE_THREADS / 2, [&](u64, u64 i, u64 e) {  // whole pages
                    madvise((u8*)(((u64)p + 4095) & ~4095ULL) + i * 4096, (e - i) * 4096, MADV_DONTNEED);
                });
            free(p);
        }
        operator u64*() const { return p; }
    };

    // Strings and their keys by group: of(key) < 256. Returns where every group starts, then n
    template <class Of> std::vector<u64> spread(u64* a, u64* k, u64 n, Of of) const {
        const u64 P = std::min<u64>(256, n >> 16) + 1;
        std::vector<std::array<u64, 256>> f(P);
        parts(n, P, [&](u64 x, u64 i, u64 e) {
            f[x].fill(0);
            for (; i < e; i++)
                f[x][of(k[i])]++;
        });
        u64 z = 0;
        std::vector<u64> at(257, n);
        bool one = false;
        for (int b = 0; b < 256; b++) {
            at[b] = z;
            for (u64 x = 0; x < P; x++)
                z += std::exchange(f[x][b], z);
            one |= z - at[b] == n;
        }
        if (one)
            return at;
        const Numbers ta(n), tk(n), tm(S::SHARED ? n : 0);
        u64* const m = S::SHARED ? more + (a - all) : nullptr;
        parts(n, P, [&](u64 x, u64 i, u64 e) {
            for (; i < e; i++) {
                const u64 o = f[x][of(k[i])]++;
                ta[o] = a[i];
                tk[o] = k[i];
                if (S::SHARED)
                    tm[o] = m[i];
            }
        });
        parts(n, P, [&](u64, u64 i, u64 e) {
            memcpy(a + i, ta + i, (e - i) * 8);
            memcpy(k + i, tk + i, (e - i) * 8);
            if (S::SHARED)
                memcpy(m + i, tm + i, (e - i) * 8);
        });
        return at;
    }

    // n strings that share `depth` + d bytes; k: their 8 bytes from `depth` on; then: the 8 after these, or null
    void keyed(u64* a, u64* k, u64 n, u64 depth, u32 d, const u64* then = nullptr) const {
        for (;; d++) {
            if (d == 8)
                return sort(a, n, depth + 8);
            if (n <= PART)
                return part(a, n, depth, k, then);
            then = nullptr;  // (they do not move along)
            const u32 shift = 56 - 8 * d;
            const std::vector<u64> at = spread(a, k, n, [=](u64 x) { return x >> shift & 255; });
            for (int b = 1; b < 256; b++)
                if (at[b] && at[b + 1] > at[b])
                    shares(a + at[b], depth + d);
            if (std::adjacent_find(at.begin(), at.end(), [&](u64 x, u64 y) { return y - x == n; }) != at.end())
                continue;
            for (int b = 0; b < 256; b++) {
                const u64 i = at[b], m = at[b + 1] - i;
#pragma omp task firstprivate(i, m) if (m > TASK)
                if (m > 1)
                    keyed(a + i, k + i, m, depth, d + 1);
            }
#pragma omp taskwait
            return;
        }
    }

    // bytes that the strings at x and y share, if the first `depth` are equal; at most `most`
    u64 common(u64 x, u64 y, u64 depth, u64 most) const {
        for (; x != y && depth < most; depth += 8)
            if (const u64 z = load(x, depth) ^ load(y, depth))
                return std::min<u64>(most, depth + __builtin_clzll(z) / 8);
        return most;
    }
    // Strings that share much (long phrases with the same start, runs of one byte) would all be moved for every 8 bytes
    // of it. If most of the n strings share much with one of them, they are put in order by how much that is, up to
    // MUCH bytes, in one pass, and which of the two is smaller. That one is, of a few, the one that shares most with a
    // sample: one whose run ends soon would bring the others hardly further. False: not so
    static constexpr u64 MUCH = 1024;
    bool by_one(u64* a, u64 n, u64 depth) const {
        const u64 most = std::min(S::MOST, depth + MUCH);
        u64 one = 0, best = 0;
        for (u64 j = 4; j < 64; j += 8) {
            const u64 x = s.at(a[n * j / 64]);
            u64 all = 0, much = 0;
            for (u64 i = 0; i < 64; i++) {
                const u64 l = common(s.at(a[n * i / 64]), x, depth, most) - depth;
                all += l;
                much += l >= 64;
            }
            if (much >= 32 && all > best) {
                best = all;
                one = x;
            }
        }
        if (!best)
            return false;
        // smaller strings by what they share, those that share the most, greater ones from the most shared to the least
        const u64 K = 2 * (most - depth) + 1;
        const u64 P = std::min<u64>(256, n >> 16) + 1;
        std::vector<std::vector<u64>> f(P, std::vector<u64>(K, 0));
        std::vector<u64> at(K + 1, n);
        {
            Items<uint16_t> k(n);
            parts(n, P, [&](u64 x, u64 i, u64 e) {
                for (; i < e; i++) {
                    if (i + 24 < e)
                        s.fetch(a[i + 24]);
                    if (i + 12 < e)
                        fetch(s.at(a[i + 12]), depth);
                    const u64 p = s.at(a[i]), l = common(p, one, depth, most);
                    k[i] = (uint16_t)(l < most && load(p, l) > load(one, l) ? K - 1 - (l - depth) : l - depth);
                    f[x][k[i]]++;
                }
            });
            u64 z = 0, before = 0;
            for (u64 b = 0; b < K; b++) {
                at[b] = z;
                for (u64 x = 0; x < P; x++)
                    z += std::exchange(f[x][b], z);
                const u64 l = std::min(b, K - 1 - b);
                if (z > at[b]) {
                    if (at[b])
                        shares(a + at[b], depth + std::min(before, l));
                    before = l;
                }
            }
            const Numbers t(n), tm(S::SHARED ? n : 0);
            u64* const m = S::SHARED ? more + (a - all) : nullptr;
            parts(n, P, [&](u64 x, u64 i, u64 e) {
                for (; i < e; i++) {
                    const u64 o = f[x][k[i]]++;
                    t[o] = a[i];
                    if (S::SHARED)
                        tm[o] = m[i];
                }
            });
            parts(n, P, [&](u64, u64 i, u64 e) {
                memcpy(a + i, t + i, (e - i) * 8);
                if (S::SHARED)
                    memcpy(m + i, tm + i, (e - i) * 8);
            });
        }
        for (u64 b = 0; b < K; b++) {
            const u64 i = at[b], m = at[b + 1] - i, l = depth + std::min(b, K - 1 - b);
#pragma omp task firstprivate(i, m, l) if (m > TASK)
            if (m > 1)
                sort(a + i, m, l);
        }
#pragma omp taskwait
        return true;
    }

    // called in a parallel region by one thread; n strings that share `depth` bytes
    void sort(u64* a, u64 n, u64 depth) const {
        if (n <= PART)
            return part(a, n, depth, nullptr);
        if (depth < S::MOST && by_one(a, n, depth))
            return;
        const Numbers k(n);
        parts(n, std::min<u64>(256, n >> 16) + 1, [&](u64, u64 i, u64 e) {
            for (; i < e; i++) {
                if (i + 24 < e)
                    s.fetch(a[i + 24]);
                if (i + 12 < e)
                    fetch(s.at(a[i + 12]), depth);
                k[i] = depth < S::MOST ? load(s.at(a[i]), depth) : s.order(a[i]);
            }
        });
        keyed(a, k, n, depth, 0);
    }
};

}  // namespace ilogs_search
