// Fields as stretches of neighboring events with the same value, and one byte per event for its length; both are made
// when the index is opened (from cols.bin and doff.bin, about 0.1 s and 1.2 bytes per event). The events of a session
// lie together and their times go up, so the numbers of events per session, day or hour are numbers of bits between two
// places. (Included by query.hpp after the fields.)
#pragma once
#include "core/types.hpp"
#include "index/sets.hpp"
#include <map>
#include "index/fields.hpp"
namespace ilogs_search {
struct Runs {
    static constexpr u64 HOUR = 3600;
    struct List {
        Array<u32> at, val, first, low;
        Array<u64> some;
        u64 lo = 0, hi = 0;
    };  // at: first event of every stretch, then the number of events; val: its value; first: per zone of 4096 events
        // the stretch that holds its first event.
    // number fields (seconds): val is the hour; events with 0 (no time) are no part of any stretch, some: a bit for
    // each of the others, low: the least of them per zone, lo, hi: their least and greatest number
    std::map<const Col*, List> of;
    // What Cols::zone says, for 64 zones at a time: the least number (a), the least one but 0 (b) and the greatest (c)
    // of a field, or the codes that occur (a, as bits)
    struct Far {
        u64 a, b, c;
    };
    static constexpr u64 FAR = 64;
    std::map<const Col*, Array<Far>> far;
    Array<u8> len;
    Array<std::pair<u8, u8>> zlen;  // len: class of the length of an event, zlen: per zone the least and greatest
    // up to 256 classes with about as many events each: class c starts at length from[c]. The roundest number in reach
    // starts a class, as people ask for round ones
    Array<u64> from;
    Array<u8> small;  // small: classes of lengths below 65536
    u32 cls(u64 x) const {
        return x < small.size() ? small[x] : (u32)(std::upper_bound(from.begin(), from.end(), x) - from.begin() - 1);
    }
    u64 least(u32 c) const { return c < from.size() ? from[c] : ~0ULL; }
    static u64 round(u64 a, u64 b) {
        for (u64 p = 1000000000000ULL; p > 1; p /= 10)
            for (u64 k : {p, p / 2})
                if (b / k * k > a)
                    return b / k * k;
        return b;
    }  // the roundest of a + 1 .. b
    void classes(std::vector<u64> v) {
        std::sort(v.begin(), v.end());
        std::vector<u64> at{0};
        for (int i = 1; i < 256; i++)
            if (const u64 x = v[i * v.size() / 256]; x > at.back())
                at.push_back(round(at.back(), x));
        from = std::move(at);
        small = {};
        std::vector<u8> t(65536);
        for (u32 i = 0; i < 65536; i++)
            t[i] = (u8)cls(i);
        small = std::move(t);
    }
    void open(Cols& C, const u64* D, u64 end) {
        const u64 n = C.n, nz = (n + 4095) / 4096;
        if (!n)
            return;
        if (C.shelf) {
            made(C.shelf, C);
            return;
        }
        const auto L = [&](u64 d) {
            return (d + 1 < n ? D[d + 1] : end) - D[d] - 1;
        };
        std::vector<u8> len(n + 64);
        std::vector<std::pair<u8, u8>> zlen(nz, {255, 0});
        std::vector<u64> v;
        for (u64 d = 0; d < n; d += n / 65536 + 1)
            v.push_back(L(d));
        classes(std::move(v));
#pragma omp parallel for schedule(static) num_threads(16)
        for (u64 b = 0; b < nz; b++)
            for (u64 d = b * 4096; d < std::min(n, b * 4096 + 4096); d++) {
                const u8 c = len[d] = (u8)cls(L(d));
                zlen[b].first = std::min(zlen[b].first, c);
                zlen[b].second = std::max(zlen[b].second, c);
            }
        this->len = std::move(len);
        this->zlen = std::move(zlen);
        for (auto& [nm, c] : C.c)
            if (c.w == 4) {
                const bool num = c.values.empty();
                const u32* p = (const u32*)c.p;
                struct {
                    std::vector<u32> at, val, first, low;
                    std::vector<u64> some;
                    u64 lo = 0, hi = 0;
                } l;
                if (num) {
                    l.some.assign(n / 64 + 1, 0);
                    l.low.assign(nz, ~0u);
                    l.lo = ~0ULL;
                }
                u32 last = ~0u;
                bool fits = true;
                for (u64 d = 0; d < n && fits; d++) {
                    u32 x = p[d];
                    if (num) {
                        if (!x)
                            continue;
                        l.some[d >> 6] |= 1ULL << (d & 63);
                        l.low[d >> 12] = std::min(l.low[d >> 12], x);
                        l.lo = std::min<u64>(l.lo, x);
                        l.hi = std::max<u64>(l.hi, x);
                        x /= HOUR;
                    }
                    if (x != last || l.at.empty()) {
                        l.at.push_back((u32)d);
                        l.val.push_back(last = x);
                        fits = l.at.size() < n / 16 + 64;
                    }
                }
                if (!fits || l.at.empty())
                    continue;
                l.at[0] = 0;
                l.at.push_back((u32)n);
                u32 i = 0;
                for (u64 b = 0; b < nz; b++) {
                    while (l.at[i + 1] <= b * 4096)
                        i++;
                    l.first.push_back(i);
                }
                of.emplace(&c, List{std::move(l.at), std::move(l.val), std::move(l.first), std::move(l.low),
                                    std::move(l.some), l.lo, l.hi});
            }
        for (auto& [nm, c] : C.c) {
            const auto& z = C.zone.at(nm);
            const List* const l = list(c);
            std::vector<Far> v;
            for (u64 b = 0; b < nz; b++) {
                const u64 low = l && !l->low.empty() ? l->low[b] : z[b].first;
                if (b % FAR == 0)
                    v.push_back({z[b].first, low, z[b].second});
                Far& x = v.back();
                x.a = c.values.empty() ? std::min(x.a, z[b].first) : x.a | z[b].first;
                x.b = std::min(x.b, low);
                x.c = std::max(x.c, z[b].second);
            }
            far[&c] = std::move(v);
        }
    }
    // reads from open.bin or writes to it what open() makes
    template <class S> void made(S& s, const Cols& C) {
        s.take(from);
        s.take(small);
        s.take(len);
        s.take(zlen);
        for (auto& [nm, c] : C.c) {
            s.take(far[&c]);
            if (c.w != 4)
                continue;
            const auto i = of.find(&c);
            List l = i == of.end() ? List() : i->second;
            Array<u64> ends;
            if (!l.at.empty())
                ends = std::vector<u64>{l.lo, l.hi};
            s.take(ends);
            s.take(l.at);
            s.take(l.val);
            s.take(l.first);
            s.take(l.low);
            s.take(l.some);
            if (i == of.end() && !l.at.empty()) {
                l.lo = ends[0];
                l.hi = ends[1];
                of.emplace(&c, std::move(l));
            }
        }
    }
    static u32 stretches(const List& l, u64 b) {
        return (b + 1 < l.first.size() ? l.first[b + 1] : (u32)l.val.size()) - l.first[b];
    }
    const List* list(const Col& c) const {
        const auto i = of.find(&c);
        return i == of.end() ? nullptr : &i->second;
    }
    // f(value, events) for the events m of zone b
    template <class F> static void each(const List& l, u64 b, const u64* m, F f) {
        u32 i = l.first[b];
        u64 a = b * 4096;
        const u64 e = std::min<u64>(l.at.back(), a + 4096);
        if (l.at[i + 1] >= e) {
            if (const u32 n = ones(m))
                f(l.val[i], n);
            return;
        }
        alignas(64) u64 c[64];
        for (int j = 0; j < 64; j += 8)
            _mm512_store_si512(c + j, _mm512_popcnt_epi64(_mm512_loadu_si512(m + j)));
        u32 up[64], k = 0;
        for (int j = 0; j < 64; j++) {
            up[j] = k;
            k += (u32)c[j];
        }
        if (!k)
            return;  // up: events before every word
        for (u32 was = 0; a < e; i++) {
            a = l.at[i + 1];
            const u32 x = (u32)(a - b * 4096),
                      at = a >= e ? k : up[x >> 6] + (u32)__builtin_popcountll(m[x >> 6] & ((1ULL << (x & 63)) - 1));
            if (at != was)
                f(l.val[i], at - was);
            was = at;
        }
    }
    // keeps in m the events of zone b with a number from lo to hi: whole hours at once, the numbers p only for those
    // that lie across lo or hi
    static void range(const List& l, u64 b, u64* m, u64 lo, u64 hi, const u32* p) {
        const u64 A = b * 4096, e = std::min<u64>(l.at.back(), A + 4096);
        u64 t[64] = {};
        const u64* some = &l.some[b * 64];
        const u32 W = (u32)std::min<u64>(64, l.some.size() - b * 64);
        const auto each = [&](u32 x, u32 y, auto f) {
            for (u32 j = x >> 6; j <= (y - 1) >> 6; j++)
                f(j, (j == x >> 6 ? ~0ULL << (x & 63) : ~0ULL) &
                         (j == (y - 1) >> 6 ? ~0ULL >> (63 - ((y - 1) & 63)) : ~0ULL));
        };
        u64 a = A;
        for (u32 i = l.first[b]; a < e; i++) {
            const u64 z = std::min<u64>(l.at[i + 1], e), h = (u64)l.val[i] * HOUR;
            const u32 x = (u32)(a - A), y = (u32)(z - A);
            a = z;
            if (h > hi || h + HOUR - 1 < lo)
                continue;
            const bool in = h >= lo && h + HOUR - 1 <= hi;
            each(x, y, [&](u32 j, u64 w) {
                w &= m[j] & (j < W ? some[j] : 0);
                if (in)
                    t[j] |= w;
                else
                    for (; w; w &= w - 1) {
                        const u32 v = p[A + 64 * j + __builtin_ctzll(w)];
                        if (v >= lo && v <= hi)
                            t[j] |= w & -w;
                    }
            });
        }
        if (!lo)
            for (u32 j = 0; j < 64; j++)
                t[j] |= m[j] & ~(j < W ? some[j] : 0);
        memcpy(m, t, sizeof t);
    }
    // keeps in m the events of zone b with a length from lo to hi. The classes say it, but for the first and the last
    // one
    bool all(u64 b, u64 lo, u64 hi) const {
        const u32 x = zlen[b].first, y = zlen[b].second;
        return least(x) >= lo && least(y + 1) - 1 <= hi;
    }
    bool may(u64 b, u64 lo, u64 hi) const { return lo <= hi && zlen[b].second >= cls(lo) && zlen[b].first <= cls(hi); }
    // the 64 events from a on: those that pass for sure (yes) and those to look at
    struct Range {
        __m512i lo, hi, l, h;
        Range(const Runs& r, u64 a, u64 e) {
            const u32 x = r.cls(a), y = r.cls(e);
            l = _mm512_set1_epi8((char)x);
            h = _mm512_set1_epi8((char)y);
            const u32 p = r.least(x) >= a ? x : x + 1, q = r.least(y + 1) - 1 <= e ? y : y - 1;
            const bool none = p > 255 || (int)q < (int)p;
            lo = _mm512_set1_epi8((char)(none ? 255 : p));
            hi = _mm512_set1_epi8((char)(none ? 0 : q));
        }
        u64 yes(__m512i v) const { return _mm512_cmpge_epu8_mask(v, lo) & _mm512_cmple_epu8_mask(v, hi); }
        u64 may(__m512i v) const { return _mm512_cmpge_epu8_mask(v, l) & _mm512_cmple_epu8_mask(v, h); }
    };
};
// numbers per value. g[x] += k adds to x (g[x] is not the number so far); begin() puts them in order. In one piece, as
// a map takes 0.1 us per value
struct Groups {
    mutable std::vector<std::pair<u64, u64>> v;
    mutable bool sorted = true;
    u64& operator[](u64 x) {
        if (v.empty() || v.back().first != x) {
            sorted &= v.empty() || v.back().first < x;
            v.push_back({x, 0});
        }
        return v.back().second;
    }
    auto begin() const {
        if (!sorted) {
            std::sort(v.begin(), v.end());
            size_t k = 0;
            for (auto& x : v)
                if (k && v[k - 1].first == x.first)
                    v[k - 1].second += x.second;
                else
                    v[k++] = x;
            v.resize(k);
            sorted = true;
        }
        return v.begin();
    }
    auto end() const { return v.end(); }
    bool empty() const { return v.empty(); }
};
}  // namespace ilogs_search
