// The exact events of frequent strings (sets.bin, optional; needs ht.bin), one zone of 4096 events at a time: every
// string of the tree with at least 1 / 200000 of all rows, and a row for every 2048 events, has the set of its events.
// In a zone a set is a list of places (of its events or of the others: up to 64 with 12 bits each; more with a byte
// each after how many there are in each 256 events, 16 bytes) or 4096 bits. The events of a string also hold every
// shorter string inside it, so a set may refer to one that holds it (its string without the last or the first bytes)
// and give less: nothing (the same events), the places that go, or one bit per event of the other; at most DEPTH such
// steps. Directory of a set: per 14 zones 32 bytes, where their data starts and per zone the number of events and the
// kind. So numbers of events need no data. Less frequent strings: the events of all their rows.
#pragma once
#include "index/shard.hpp"
namespace ilogs_search {
static inline u64 nonzero(const u64* m) {
    u64 r = 0;
    for (int i = 0; i < 64; i += 8) {
        const __m512i v = _mm512_loadu_si512(m + i);
        r |= (u64)_mm512_test_epi64_mask(v, v) << i;
    }
    return r;
}  // which of 64 words are not 0
static inline u32 ones(const u64* m) {
    __m512i c = _mm512_setzero_si512();
    for (int i = 0; i < 64; i += 8)
        c = _mm512_add_epi64(c, _mm512_popcnt_epi64(_mm512_loadu_si512(m + i)));
    return (u32)_mm512_reduce_add_epi64(c);
}
constexpr u64 ST_MAGIC = 0x33737465736c69ULL;  // "ilsets3"
struct StHeader {
    u64 magic, n, ndocs, ntop, nsets, at_sets, at_dir, at_data, bytes;
};  // then ntop x StTop; places in the file
struct StTop {
    u64 lo, hi;
    u32 set, docs;
};  // sorted by lo, then from the greatest hi
struct StSet {
    u64 at;
    u32 ref, docs;
};  // at: its data, from at_data; ref: the set it refers to, or NOREF
struct StDir {
    u32 at;
    uint16_t e[14];
};  // e: number of events, 13 bits, then the kind
static_assert(sizeof(StDir) == 32);
// events as a bitmap, and which zones of 4096 events have any. Buffers are kept and given back empty, so a small set
// costs little
struct EvSet {
    static constexpr u64 Z = 4096;
    std::vector<u64> w;
    std::vector<u8> z;
    u64 n = 0;
    void size(u64 docs) {
        n = docs;
        const u64 k = (docs + Z - 1) / Z;
        if (z.size() < k) {
            w.resize(k * 64 + 1, 0);
            z.resize(k, 0);
        }
    }
    u64 zones() const { return (n + Z - 1) / Z; }
    void add(u64 d) {
        w[d >> 6] |= 1ULL << (d & 63);
        z[d >> 12] = 1;
    }
    bool has(u64 d) const { return w[d >> 6] >> (d & 63) & 1; }
    void clear(int T = 1) {
        par(T, (zones() + 255) / 256, [&](size_t i, int) {
            for (u64 b = i * 256; b < std::min(zones(), i * 256 + 256); b++)
                if (z[b]) {
                    memset(&w[b * 64], 0, 512);
                    z[b] = 0;
                }
        });
    }
    static std::vector<std::unique_ptr<EvSet>>& pool() {
        static std::vector<std::unique_ptr<EvSet>> v;
        return v;
    }
    static Lock& lock() {
        static Lock m;
        return m;
    }
    struct Back {
        void operator()(EvSet* s) const {
            s->clear();
            std::lock_guard<Lock> g(lock());
            pool().emplace_back(s);
        }
    };
    typedef std::unique_ptr<EvSet, Back> P;
    static P get(u64 docs) {
        EvSet* s = nullptr;
        {
            std::lock_guard<Lock> g(lock());
            auto& v = pool();
            if (!v.empty()) {
                s = v.back().release();
                v.pop_back();
            }
        }
        if (!s)
            s = new EvSet;
        s->size(docs);
        return P(s);
    }
};
// 16 places of 12 bits from 24 bytes
static inline __m512i places(const u8* p) {
    alignas(64) static const auto X = [] {
        std::array<u8, 64> a;
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 4; j++)
                a[4 * i + j] = (u8)((i * 12 >> 3) + j);
        return a;
    }();
    const __m512i v = _mm512_permutexvar_epi8(_mm512_load_si512(X.data()),
                                              _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)p)));
    return _mm512_and_si512(_mm512_mask_srli_epi32(v, 0xAAAA, v, 4), _mm512_set1_epi32(4095));
}
template <class F> static inline void each_place(const u8* p, u32 n, F f) {
    alignas(64) u32 o[16];
    for (; n; n -= std::min(n, 16u), p += 24) {
        _mm512_store_si512(o, places(p));
        for (u32 i = 0, k = std::min(n, 16u); i < k; i++)
            f(o[i]);
    }
}
// sets the bits of n sorted places in m, which is emptied first. Neighbors often lie in the same word, where each would
// wait for the one before: they go to 4 bitmaps in turn
static inline void mark(const u8* p, u32 n, u64* m) {
    const __m512i zero = _mm512_setzero_si512();
    if (n < 24) {
        for (int i = 0; i < 64; i += 8)
            _mm512_storeu_si512(m + i, zero);
        each_place(p, n, [&](u32 x) { m[x >> 6] |= 1ULL << (x & 63); });
        return;
    }
    alignas(64) u64 t[256];
    for (int i = 0; i < 256; i += 8)
        _mm512_store_si512(t + i, zero);
    alignas(64) u32 o[16];
    const auto put = [&](u32 k, u32 i) {
        const u32 x = o[i];
        t[(k << 6) + (x >> 6)] |= 1ULL << (x & 63);
    };
    for (; n >= 16; n -= 16, p += 24) {
        _mm512_store_si512(o, places(p));
        for (u32 i = 0; i < 16; i += 4) {
            put(0, i);
            put(1, i + 1);
            put(2, i + 2);
            put(3, i + 3);
        }
    }
    if (n) {
        _mm512_store_si512(o, places(p));
        for (u32 i = 0; i < n; i++)
            put(i & 3, i);
    }
    for (int i = 0; i < 64; i += 8)
        _mm512_storeu_si512(
            m + i, _mm512_or_si512(_mm512_ternarylogic_epi64(_mm512_load_si512(t + i), _mm512_load_si512(t + 64 + i),
                                                             _mm512_load_si512(t + 128 + i), 0xFE),
                                   _mm512_load_si512(t + 192 + i)));
}
// keeps those of the ones of m whose bit in p is set: the first one of m goes with the first bit, and so on. The bits
// for 8 words are cut out of p at once: where they start is the number of ones before
static inline void keep_ones(const u8* p, u64* m) {
    const __m512i zero = _mm512_setzero_si512(), seven = _mm512_set1_epi64(7),
                  bytes = _mm512_set1_epi64(0x0706050403020100LL),
                  same = _mm512_set4_epi32(0x08080808, 0x08080808, 0, 0);
    u64 at = 0;
    alignas(64) u64 b[8];
    for (int i = 0; i < 64; i += 8) {
        const __m512i c = _mm512_popcnt_epi64(_mm512_loadu_si512(m + i));
        __m512i s = _mm512_alignr_epi64(c, zero, 7);  // the ones in the words before
        s = _mm512_add_epi64(s, _mm512_alignr_epi64(s, zero, 7));
        s = _mm512_add_epi64(s, _mm512_alignr_epi64(s, zero, 6));
        s = _mm512_add_epi64(s, _mm512_alignr_epi64(s, zero, 4));
        const __m512i o = _mm512_add_epi64(s, _mm512_set1_epi64(at & 7)), k = _mm512_and_si512(o, seven),
                      x = _mm512_add_epi8(_mm512_shuffle_epi8(_mm512_srli_epi64(o, 3), same), bytes);
        const u8* q = p + (at >> 3);
        _mm512_store_si512(b, _mm512_or_si512(_mm512_srlv_epi64(_mm512_permutexvar_epi8(x, _mm512_loadu_si512(q)), k),
                                              _mm512_sllv_epi64(_mm512_permutexvar_epi8(x, _mm512_loadu_si512(q + 1)),
                                                                _mm512_sub_epi64(_mm512_set1_epi64(8), k))));
        at += _mm512_reduce_add_epi64(c);
        for (int j = 0; j < 8; j++)
            m[i + j] = _pdep_u64(b[j], m[i + j]);
    }
}
// lists of events; their memory is kept, as new memory costs more than filling it
struct Lists {
    typedef std::vector<std::vector<u32>> V;
    std::unique_ptr<V> v;
    static std::vector<std::unique_ptr<V>>& kept() {
        static std::vector<std::unique_ptr<V>> k;
        return k;
    }
    Lists() {
        {
            std::lock_guard<Lock> g(EvSet::lock());
            auto& k = kept();
            if (!k.empty()) {
                v = std::move(k.back());
                k.pop_back();
            }
        }
        if (!v)
            v.reset(new V);
    }
    ~Lists() {
        std::lock_guard<Lock> g(EvSet::lock());
        if (kept().size() < 8)
            kept().push_back(std::move(v));
    }
    Lists(const Lists&) = delete;
};
// sets the bits of n sorted places in m, which is emptied first: p holds how many there are in each 256 events (16
// bytes), then a byte for each. All 256 of one stretch (0 in its byte): they are left out, and where the others end
// stands which stretch it is (the n bytes are kept). One loop over the places, as in mark: `up` tells at which of them
// the next stretch of 256 starts
static inline void mark_bytes(const u8* p, u32 n, u64* m) {
    const __m512i zero = _mm512_setzero_si512();
    alignas(64) u64 t[256];
    for (int i = 0; i < 256; i += 8)
        _mm512_store_si512(t + i, zero);
    alignas(64) u8 up[384 + 64];
    for (u32 i = 0; i <= n; i += 64)
        _mm512_store_si512(up + i, zero);
    u32 have = 0;
    for (u32 g = 0; g < 15; g++) {
        have += p[g];
        up[have]++;
    }
    have += p[15];
    const u8* q = p + 16;
    u32 g = 0, i = 0;
    const auto put = [&](u32 k, u32 i) {
        g += up[i];
        const u32 x = q[i];
        t[(k << 6) + 4 * g + (x >> 6)] |= 1ULL << (x & 63);
    };
    for (; i + 4 <= have; i += 4) {
        put(0, i);
        put(1, i + 1);
        put(2, i + 2);
        put(3, i + 3);
    }
    for (; i < have; i++)
        put(i & 3, i);
    if (have != n)
        for (int j = 0; j < 4; j++)
            t[4 * (q[have] & 15) + j] = ~0ULL;
    for (int i = 0; i < 64; i += 8)
        _mm512_storeu_si512(
            m + i, _mm512_or_si512(_mm512_ternarylogic_epi64(_mm512_load_si512(t + i), _mm512_load_si512(t + 64 + i),
                                                             _mm512_load_si512(t + 128 + i), 0xFE),
                                   _mm512_load_si512(t + 192 + i)));
}
struct Sets {
    enum { RAW, SAME, LESS, BITS };
    // SHORT: up to so many places have 12 bits each (a byte each would be smaller from 33 on, but is read as fast
    // only from 64 on); FEW: more places are stored as 4096 bits, which are read faster than any list
    static constexpr u32 NOREF = ~0u, DEPTH = 3, PER = 14, SHORT = 64, FEW = 341;
    Region r;
    const StHeader* h = nullptr;
    const StTop* top = nullptr;
    const StSet* st = nullptr;
    const StDir* dir = nullptr;
    const u8* d = nullptr;
    u64 nz = 0, nd = 0;
    void open(const std::string& f, bool ram, const Shard& s) {
        if (access((f + "/sets.bin").c_str(), F_OK))
            return;
        r.open_file(f + "/sets.bin", ram);
        h = (const StHeader*)r.held(0, sizeof(StHeader));
        if (h->magic != ST_MAGIC || h->n != s.h.n || h->ndocs != s.h.ndocs)
            throw std::runtime_error("bad sets.bin " + f);
        top = (const StTop*)r.held(sizeof(StHeader), h->ntop * sizeof(StTop));
        st = (const StSet*)r.held(h->at_sets, h->nsets * sizeof(StSet));
        dir = (const StDir*)(r.p + h->at_dir);
        d = r.p + h->at_data;
        nz = (h->ndocs + 4095) / 4096;
        nd = (nz + PER - 1) / PER;
    }
    const StTop* stored(u64 lo, u64 hi) const {
        if (!h)
            return nullptr;
        const StTop* e = std::lower_bound(top, top + h->ntop, 0,
                                          [&](const StTop& a, int) { return a.lo != lo ? a.lo < lo : a.hi > hi; });
        return e < top + h->ntop && e->lo == lo && e->hi == hi ? e : nullptr;
    }
    // bytes of a zone with entry e; f: entry of the set it refers to; events: how many the zone has
    static u32 raw_bytes(u32 c, u32 events) {
        const u32 k = std::min(c, events - c);
        return k > FEW ? 512 : k > SHORT ? 16 + k : (3 * k + 1) / 2;
    }
    static u32 bytes(u32 e, u32 f, u32 events) {
        const u32 c = e & 8191, p = f & 8191;
        switch (e >> 13) {
        case RAW:
            return raw_bytes(c, events);
        case SAME:
            return 0;
        case LESS:
            return (3 * (p - c) + 1) / 2;
        default:
            return (p + 7) / 8;
        }
    }
    static void raw(const u8* p, u32 c, u32 all, u64* m) {  // c of a zone's events
        const u32 k = std::min(c, all - c);
        const auto places = [&] {
            k > SHORT ? mark_bytes(p, k, m) : mark(p, k, m);
        };
        if (k > FEW)
            memcpy(m, p, 512);
        else if (c <= all - c)
            places();
        else {
            places();
            for (u32 i = 0; i < 64; i++)
                m[i] = all >= 64 * i + 64 ? ~m[i] : all <= 64 * i ? 0 : ~m[i] & ~0ULL >> (64 - (all & 63));
        }
    }
    // the set of one string, zone by zone
    struct View {
        const StDir* g[DEPTH + 1];
        const u8* d[DEPTH + 1];
        int n = 0;
        u32 docs = 0;
        u64 nz = 0;
        u32 last = 4096;
        u32 count(u64 z) const { return g[0][z / PER].e[z % PER] & 8191; }
        // where the data of zone z lies: at first the set, then those it refers to
        struct At {
            const u8* p[DEPTH + 1];
            u32 e[DEPTH + 1];
            int n = 0;
        };
        void find(u64 z, At& a) const {
            a.n = 0;
            const u64 q = z / PER;
            const u32 j = z % PER;
            const __m256i M = _mm256_set1_epi16(8191), one = _mm256_set1_epi16(1);
            const auto load = [&](int k) {
                return _mm256_maskz_loadu_epi16((__mmask16)((1u << j) - 1), g[k][q].e);
            };
            __m256i e = load(0);
            for (int k = 0; k < n; k++) {
                const u32 x = g[k][q].e[j];
                if (!(x & 8191))
                    return;
                const __m256i f = k + 1 < n ? load(k + 1) : _mm256_setzero_si256(), c = _mm256_and_si256(e, M),
                              p = _mm256_and_si256(f, M), t = _mm256_srli_epi16(e, 13);
                const __m256i few = _mm256_min_epu16(c, _mm256_sub_epi16(_mm256_set1_epi16(4096), c)),
                              l0 = _mm256_mask_blend_epi16(
                                  _mm256_cmpgt_epu16_mask(few, _mm256_set1_epi16(FEW)),
                                  _mm256_mask_blend_epi16(
                                      _mm256_cmpgt_epu16_mask(few, _mm256_set1_epi16(SHORT)),
                                      _mm256_srli_epi16(
                                          _mm256_add_epi16(_mm256_add_epi16(few, few), _mm256_add_epi16(few, one)), 1),
                                      _mm256_add_epi16(few, _mm256_set1_epi16(16))),
                                  _mm256_set1_epi16(512));
                const __m256i w = _mm256_sub_epi16(p, c),
                              l2 = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(w, w), _mm256_add_epi16(w, one)),
                                                     1),
                              l3 = _mm256_srli_epi16(_mm256_add_epi16(p, _mm256_set1_epi16(7)), 3);
                __m256i l = _mm256_maskz_mov_epi16(_mm256_testn_epi16_mask(t, t), l0);
                l = _mm256_mask_mov_epi16(l, _mm256_cmpeq_epi16_mask(t, _mm256_set1_epi16(LESS)), l2);
                l = _mm256_mask_mov_epi16(l, _mm256_cmpeq_epi16_mask(t, _mm256_set1_epi16(BITS)), l3);
                const __m256i s = _mm256_madd_epi16(l, one);
                const __m128i y = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1)),
                              v = _mm_add_epi32(y, _mm_shuffle_epi32(y, 0x4E));
                const u32 at = g[k][q].at + (u32)_mm_cvtsi128_si32(_mm_add_epi32(v, _mm_shuffle_epi32(v, 0xB1)));
                if (x >> 13 != SAME) {
                    const u8* b = d[k] + at;
                    a.p[a.n] = b;
                    a.e[a.n++] = x;
                    const u32 y = x >> 13 == RAW ? raw_bytes(x & 8191, 4096) : 192;
                    for (u32 i = 0; i < y; i += 64)
                        hint(b + i);
                }
                if (x >> 13 == RAW)
                    return;
                e = f;
            }
        }
        // On a disk: asks for all that is stored about the zones [a, e), in two rounds: first the directory
        // (ask_counts; of all sets that are wanted), then the data of the stretches with a zone for which want(z)
        void ask_counts(u64 a, u64 e) const {
            for (int k = 0; k < n && a < e && g_on_disk; k++)
                hint_pages(g[k] + a / PER, ((e - 1) / PER - a / PER + 1) * sizeof(StDir));
        }
        template <class F> void ask(u64 a, u64 e, F want) const {
            for (int k = 0; k < n && a < e && g_on_disk; k++) {
                u64 from = 0, to = 0;  // stretches that follow each other are read in one go
                for (u64 q = a / PER, last = (e - 1) / PER; q <= last; q++) {
                    bool any = false;
                    for (u64 z = std::max(a, q * PER); z < std::min(e, q * PER + PER) && !any; z++)
                        any = count(z) && want(z);
                    if (!any)
                        continue;
                    const u64 x = g[k][q].at, y = q * PER + PER < nz ? g[k][q + 1].at : x + 1;
                    if (x > to + 4096) {
                        hint_pages(d[k] + from, to - from);
                        from = x;
                    }
                    to = y;
                }
                hint_pages(d[k] + from, to - from);
            }
        }
        // adds the events of zone z to m: a list of few goes in event by event
        void add(const At& a, u64 z, u64* m) const {
            const u32 c = a.n ? a.e[0] & 8191 : 0;
            if (a.n == 1 && c <= SHORT && 2 * c <= (z + 1 == nz ? last : 4096)) {
                each_place(a.p[0], c, [&](u32 x) { m[x >> 6] |= 1ULL << (x & 63); });
                return;
            }
            alignas(64) u64 t[64];
            get(a, z, t);
            for (int j = 0; j < 64; j++)
                m[j] |= t[j];
        }
        void get(const At& a, u64 z, u64* m) const {
            int k = a.n - 1;
            if (k < 0) {
                memset(m, 0, 512);
                return;
            }
            const u32 c = a.e[k] & 8191, all = z + 1 == nz ? last : 4096;
            const u8* p = a.p[k];
            raw(p, c, all, m);
            for (u32 have = c; k-- > 0; have = a.e[k] & 8191) {
                p = a.p[k];
                if (a.e[k] >> 13 == LESS) {
                    const u32 go = have - (a.e[k] & 8191);
                    if (go < 48) {
                        each_place(p, go, [&](u32 x) { m[x >> 6] &= ~(1ULL << (x & 63)); });
                        continue;
                    }
                    u64 t[64];
                    mark(p, go, t);
                    for (int i = 0; i < 64; i++)
                        m[i] &= ~t[i];
                    continue;
                }
                keep_ones(p, m);
            }
        }
    };
    View view(u32 set) const {
        View v;
        v.docs = st[set].docs;
        v.nz = nz;
        v.last = (u32)(h->ndocs - (nz - 1) * 4096);
        for (; set != NOREF; set = st[set].ref) {
            v.g[v.n] = dir + (u64)set * nd;
            v.d[v.n++] = d + st[set].at;
        }
        return v;
    }
    // a set as a bitmap whose zones are made when they are asked for; one thread
    struct Lazy {
        View v;
        EvSet::P s;
        std::vector<u8> seen;
        Lazy(const View& a, u64 n) : v(a), s(EvSet::get(n)), seen(s->zones(), 0) {}
        bool has(u64 d) {
            const u64 z = d / EvSet::Z;
            if (!seen[z]) {
                seen[z] = 1;
                if (v.count(z)) {
                    View::At a;
                    v.find(z, a);
                    v.get(a, z, &s->w[z * 64]);
                    s->z[z] = 1;
                }
            }
            return s->has(d);
        }
    };
    // adds the events of the rows in R to o, from the sets of those that have one. may: the zones that are of use, the
    // others may be left out
    void events(const Shard& s, const std::vector<std::pair<u64, u64>>& R, EvSet& o, int T,
                const u8* may = nullptr) const {
        std::vector<std::pair<u64, u64>> rest;
        std::vector<u32> sets;
        for (auto& x : R)
            cut(
                x.first, x.second, (bool)s.row_events, [&](const StTop& t) { sets.push_back(t.set); },
                [&](u64 lo, u64 hi) { rest.push_back({lo, hi}); });
        std::sort(sets.begin(), sets.end());
        sets.erase(std::unique(sets.begin(), sets.end()), sets.end());
        std::vector<View> v;
        u64 docs = 0;
        for (const u32 y : sets) {
            if (st[y].ref != NOREF && std::binary_search(sets.begin(), sets.end(), st[y].ref))
                continue;  // its events are among those of the other
            v.push_back(view(y));
            v.back().ask_counts(0, nz);
            docs += v.back().docs;
        }
        for (auto& x : v)
            x.ask(0, nz, [&](u64 z) { return !may || may[z]; });
        // 64 zones of all sets, then the next ones: so the part of o that is written stays in the cache of the core
        par(docs < 50000 ? 1 : T, v.empty() ? 0 : (nz + 63) / 64, [&](size_t i, int) {
            View::At a[64];
            const u64 z0 = i * 64;
            for (auto& x : v) {
                u64 use = 0;  // the reads of 64 zones overlap
                for (u64 z = z0; z < std::min(nz, z0 + 64); z++)
                    if ((!may || may[z]) && x.count(z)) {
                        x.find(z, a[z - z0]);
                        use |= 1ULL << (z - z0);
                    }
                for (; use; use &= use - 1) {
                    const u32 k = (u32)__builtin_ctzll(use);
                    x.add(a[k], z0 + k, &o.w[(z0 + k) * 64]);
                    o.z[z0 + k] = 1;
                }
            }
        });
        if (!rest.empty())
            fill(s, rest, o, T);
    }
    // Rows [lo, hi) as the strings with a set, the longest ranges first, and the rows between them: a range of an
    // expression ([0-9], or a string that is followed by one of these bytes) is seldom that of one string, but is made
    // of some. set(string), rows(lo, hi). A set that takes longer than its rows stays rows
    template <class S, class F> void cut(u64 lo, u64 hi, bool rt, S set, F rows) const {
        if (!h || hi - lo < h->n / 1000000) {
            if (const StTop* t = stored(lo, hi))
                set(*t);
            else
                rows(lo, hi);
            return;
        }
        const StTop *e = top + h->ntop,
                    *t = std::lower_bound(top, e, lo, [](const StTop& a, u64 x) { return a.lo < x; });
        u64 at = lo;
        while (t < e && t->lo < hi) {
            if (t->hi > hi || cost(t, 0, rt) > cost(nullptr, t->hi - t->lo, rt)) {
                t++;
                continue;
            }
            if (at < t->lo)
                rows(at, t->lo);
            set(*t);
            at = t->hi;
            t = std::lower_bound(t + 1, e, at, [](const StTop& a, u64 x) { return a.lo < x; });
        }
        if (at < hi)
            rows(at, hi);
    }
    // seconds on one thread to find the events of rows [lo, hi)
    // share: of the segment, where a filter leaves only a range of events: of a stored set only that part is read
    double cost(u64 lo, u64 hi, bool rt, double share = 1) const {
        double c = 0;
        cut(
            lo, hi, rt, [&](const StTop& t) { c += cost(&t, 0, rt, share); },
            [&](u64 a, u64 b) { c += cost(nullptr, b - a, rt); });
        return c;
    }
    static double cost(const StTop* t, u64 rows, bool rt, double share = 1) {
        if (t)
            return std::min(cost::STORED_MOST_S, cost::LOOKUP_S + share * t->docs * cost::STORED_EVENT_S);
        return cost::LOOKUP_S + rows * (rt ? cost::ROW_READ_S : cost::ROW_WALK_S);
    }
    // adds the events of the rows in R to o: those in [d0, d1), and in the set only if given. Many rows: each thread
    // sorts its events by their place first, as shared words wait for each other
    static void fill(const Shard& s, const std::vector<std::pair<u64, u64>>& R, EvSet& o, int T, u64 d0 = 0,
                     u64 d1 = ~0ULL, const EvSet* only = nullptr) {
        std::vector<Shard::Span> v;
        std::vector<size_t> job{0};
        u64 n = 0, k = 0;
        const bool late = s.newest.of64 && d0 > 0;
        const u64 J = g_on_disk ? 1 << 18 : T > 1 ? 4096 : 16384;  // the reads of one job overlap
        const auto put = [&](u64 a, u64 e) {
            for (; a < e;) {
                const u64 x = std::min(e, a + J - k);
                if (!v.empty() && v.back().second == a && v.size() > job.back())
                    v.back().second = x;
                else
                    v.push_back({a, x});
                n += x - a;
                if ((k += x - a) == J) {
                    job.push_back(v.size());
                    k = 0;
                }
                a = x;
            }
        };
        for (auto& x : R)
            if (!late)
                put(x.first, x.second);
            else
                for (u64 b = x.first / 64; b * 64 < x.second; b++)
                    if (s.newest.of64[b] >= d0)
                        put(std::max(x.first, b * 64),
                            std::min(x.second, b * 64 + 64));  // the newest event of 64 rows is known
        if (job.back() < v.size())
            job.push_back(v.size());
        const size_t nj = job.size() - 1;
        const u32 lo = (u32)d0, len = (u32)(std::min(d1, o.n) - std::min<u64>(d0, o.n));
        const bool all = !d0 && d1 >= o.n;
        if (!len)
            return;
        const auto read = [&](size_t i, auto f) {
            static thread_local std::vector<u32> d;
            s.docs_of(&v[job[i]], job[i + 1] - job[i], d);
            if (all && !only) {
                for (const u32 x : d)
                    f(x);
                return;
            }
            for (const u32 x : d)
                if (x - lo < len && (!only || (only->z[x >> 12] && only->has(x))))
                    f(x);
        };
        u64* const w = o.w.data();
        u8* const z = o.z.data();
        const auto set = [&](u32 x) {
            w[x >> 6] |= 1ULL << (x & 63);
            z[x >> 12] = 1;
        };
        if (T < 2 || n < 10000) {
            for (size_t i = 0; i < nj; i++)
                read(i, set);
            return;
        }
        const u32 P = 8 * T, by = (u32)(o.zones() / P + 1);
        const Lists L;
        auto& own = *L.v;
        if (own.size() < T * P)
            own.resize(T * P);
        for (auto& x : own)
            x.clear();  // by zones: what a thread found in a stretch of them
        par(T, nj, [&](size_t i, int t) {
            auto* b = &own[t * P];
            read(i, [&](u32 x) { b[(x >> 12) / by].push_back(x); });
        });
        par(T, P, [&](size_t p, int) {
            for (int t = 0; t < T; t++)
                for (const u32 x : own[t * P + p])
                    set(x);
        });
    }
};
}  // namespace ilogs_search
