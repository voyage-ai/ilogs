// How far a match can reach from one of its pieces to the next: at most so many bytes, or, for a loop such as \w*, as
// far as the bytes of the event go on being of its set. So the text around one piece tells where another can be, and
// of a long event only the places are read where all pieces are near each other (included by automata.hpp)
#pragma once
#include <algorithm>
#include <vector>
#include "core/types.hpp"
namespace ilogs_search {
// at most len bytes; RXINF: any number of bytes of s
struct RxStep {
    u64 len = 0;
    BSet s;
#ifdef __AVX512VBMI__
    // which of the 64 bytes at p are of s
    u64 in(const u8* p) const {
        const __m512i x = _mm512_loadu_si512(p), bits = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)s.w)),
                      of = _mm512_permutexvar_epi8(_mm512_and_si512(_mm512_srli_epi16(x, 3), _mm512_set1_epi8(31)),
                                                   bits),
                      one = _mm512_shuffle_epi8(_mm512_set1_epi64(0x8040201008040201),
                                                _mm512_and_si512(x, _mm512_set1_epi8(7)));
        return _mm512_test_epi8_mask(of, one);
    }
#endif
    // Farther than this a loop has no limit: to walk through a text of 25 MB takes as long as to read it, and a match
    // can be near its start
    static constexpr u64 FAR = 1 << 20;
    // the end of the bytes of s from x on, before n
    u64 on(const u8* p, u64 x, const u64 len) const {
        const u64 n = std::min(len, x + FAR);
#ifdef __AVX512VBMI__
        for (; x + 64 <= n; x += 64)
            if (const u64 m = ~in(p + x))
                return x + __builtin_ctzll(m);
#endif
        while (x < n && s.has(p[x]))
            x++;
        return x < n ? x : len;
    }
    // the start of the bytes of s before x, not before a
    u64 back(const u8* p, u64 x, const u64 first) const {
        const u64 a = std::max(first, x - std::min(x, FAR));
#ifdef __AVX512VBMI__
        for (; x >= a + 64; x -= 64)
            if (const u64 m = ~in(p + x - 64))
                return x - __builtin_clzll(m);
#endif
        while (x > a && s.has(p[x - 1]))
            x--;
        return x > a ? x : first;
    }
};
// Bytes [from, to) of an event that are all of the set of a loop, as far as they go on (from: back, to: forward)
struct RxStretch {
    u64 from = 1, to = 0;
};
struct RxPath {
    std::vector<RxStep> v;
    bool any = false;  // no limit: a loop that ends so seldom that looking for its end would be reading
    typedef std::vector<RxStretch> Seen;  // of one event: two for each step, so that no byte is looked at twice
    void add(const RxStep& x) {
        if (x.len && x.len < RXINF && !v.empty() && v.back().len < RXINF)
            v.back().len += x.len;
        else if (x.len)
            v.push_back(x);
    }
    void add(const RxPath& x) {
        any |= x.any;
        for (auto& y : x.v)
            add(y);
    }
    // C: how often the bytes of T occur. A loop has no limit when it goes on for more than a part of the lists (4 KB)
    // on average
    void limit(const BSet& T, const u64* C) {
        for (auto& x : v)
            if (x.len >= RXINF) {
                u64 all = 0, ends = 0;
                for (int c = 0; c < 256; c++)
                    if (T.has((u8)c)) {
                        all += C[c + 1] - C[c];
                        ends += x.s.has((u8)c) ? 0 : C[c + 1] - C[c];
                    }
                any |= x.s.none() || ends < all / 4096;
            }
    }
    bool same(const RxPath& o) const {
        const auto eq = [](const RxStep& a, const RxStep& b) {
            return a.len == b.len && a.s == b.s;
        };
        return any == o.any && std::equal(v.begin(), v.end(), o.v.begin(), o.v.end(), eq);
    }
    // the last place that can be reached from x or any place before it
    u64 on(const u8* p, u64 n, u64 x, Seen& S) const {
        if (any)
            return n;
        S.resize(std::max(S.size(), 2 * v.size()));
        for (size_t i = 0; i < v.size() && x < n; i++) {
            if (v[i].len < RXINF) {
                x = std::min(n, x + v[i].len);
                continue;
            }
            if (!p)
                return n;
            RxStretch& m = S[2 * i];
            if (x < m.from || x > m.to)
                m = {x, v[i].on(p, x, n)};
            x = m.to;
        }
        return x;
    }
    // the first place from which x or any place after it can be reached
    u64 back(const u8* p, u64 x, Seen& S) const {
        if (any)
            return 0;
        S.resize(std::max(S.size(), 2 * v.size()));
        for (size_t i = v.size(); i-- > 0 && x;) {
            if (v[i].len < RXINF) {
                x -= std::min(x, v[i].len);
                continue;
            }
            if (!p)
                return 0;
            RxStretch& m = S[2 * i + 1];
            if (x < m.from || x > m.to) {
                const bool joins = m.from <= m.to && m.to < x;  // those before x that are known
                const u64 y = v[i].back(p, x, joins ? m.to : 0);
                m = {joins && y == m.to ? m.from : y, x};
            }
            x = m.from;
        }
        return x;
    }
};
}  // namespace ilogs_search
