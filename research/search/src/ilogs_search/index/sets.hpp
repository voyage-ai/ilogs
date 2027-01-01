// The exact events of frequent strings (sets.bin, optional; needs ht.bin), one zone of 4096 events at a time: every
// string of the tree with at least 1 / 200000 of all rows, and a row for every 2048 events, has the set of its events.
// In a zone a set is a list of places (of its events or of the others: up to 16 with 12 bits each, up to 96 as
// WordPlaces, 8 bytes and 7 bits each, more as BytePlaces, 64 bytes and 4 bits each) or 4096 bits. The events of a
// string also hold every shorter string inside it, so a set may refer to one that holds it (its string without the last
// or the first bytes) and give less: nothing (the same events), the places that go, or one bit per event of the other;
// at most DEPTH such steps. Directory of a set: per 14 zones 32 bytes, where their data starts and per zone the number
// of events and the kind, but nothing for 14 zones without any event: a bitmap before these entries tells which there
// are. So numbers of events need no data. Less frequent strings: the events of all their rows.
#pragma once
#include "index/places.hpp"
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
constexpr u64 ST_MAGIC = 0x37737465736c69ULL;  // "ilsets7"
struct StHeader {
    u64 magic, n, ndocs, ntop, nsets, at_sets, at_dir, at_data, bytes;
};  // then ntop x StTop; places in the file
struct StTop {
    u64 lo, hi;
    u32 set, docs;
};  // sorted by lo, then from the greatest hi
struct StSet {
    u64 at, dir;
    u32 ref, docs, ndir, pad;
};  // at: its data, from at_data; dir: its directory, from at_dir: a StSome per 64 x 14 zones, filled up to 32 bytes,
    // then ndir entries; ref: the set it refers to, or NOREF
struct StSome {
    u64 has;
    u32 at, pad;
};  // has: which of 64 entries there are; at: how many there are before them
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
    // the first zone from b on, below end, that may have events, else end. A search often has events in a few zones of
    // many
    u64 next(u64 b, u64 end) const {
        for (; b < end; b += 64) {
            const __mmask64 in = end - b >= 64 ? ~0ULL : (1ULL << (end - b)) - 1;
            const __m512i x = _mm512_maskz_loadu_epi8(in, z.data() + b);
            if (const u64 m = _mm512_test_epi8_mask(x, x))
                return b + __builtin_ctzll(m);
        }
        return end;
    }
    // the last one below b, or ~0
    u64 before(u64 b) const {
        while (b) {
            const u64 k = std::min<u64>(b, 64);
            const __m512i x = _mm512_maskz_loadu_epi8(~0ULL >> (64 - k), z.data() + (b -= k));
            if (const u64 m = _mm512_test_epi8_mask(x, x))
                return b + 63 - __builtin_clzll(m);
        }
        return ~0ULL;
    }
    template <class F> void each(F f) const {
        for (u64 e = zones(), b = next(0, e); b < e; b = next(b + 1, e))
            f(b);
    }
    void add(u64 d) {
        w[d >> 6] |= 1ULL << (d & 63);
        z[d >> 12] = 1;
    }
    bool has(u64 d) const { return w[d >> 6] >> (d & 63) & 1; }
    void clear(int T = 1) {
        par(T, (zones() + 255) / 256, [&](size_t i, int) {
            for (u64 e = std::min(zones(), i * 256 + 256), b = next(i * 256, e); b < e; b = next(b + 1, e)) {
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
// sets the bits of WordPlaces or BytePlaces (Sets::WORDS) in m, which is emptied first
static inline void mark_short(const u8* p, u32 places, bool words, u64* m) {
    u64 which[8];
    if (words) {
        memcpy(which, p, 8);
        WordPlaces::read(which[0], p + 8, places, [&](u32 i, __m512i x) { _mm512_storeu_si512(m + 8 * i, x); });
        return;
    }
    memcpy(which, p, 64);
    BytePlaces::read(which, p + 64, BytePlaces::bytes(places),
                     [&](u32 i, __m512i x) { _mm512_storeu_si512(m + 8 * i, x); });
}
struct Sets {
    enum { RAW, SAME, LESS, BITS };
    // SHORT: up to so many places have 12 bits each, WORDS: up to so many are WordPlaces, FEW: up to so many are
    // BytePlaces; more are stored as 4096 bits, which are read faster
    static constexpr u32 NOREF = ~0u, DEPTH = 3, PER = 14, SHORT = 16, WORDS = 96, FEW = 500;
    Region r;
    const StHeader* h = nullptr;
    const StTop* top = nullptr;
    const StSet* st = nullptr;
    const u8 *dir = nullptr, *d = nullptr;
    u64 nz = 0;
    void open(const std::string& f, bool ram, const Shard& s) {
        if (access((f + "/sets.bin").c_str(), F_OK))
            return;
        r.open_file(f + "/sets.bin", ram);
        h = (const StHeader*)r.held(0, sizeof(StHeader));
        if (h->magic != ST_MAGIC || h->n != s.h.n || h->ndocs != s.h.ndocs)
            throw std::runtime_error(Region::unfit(f + "/sets.bin"));
        top = (const StTop*)r.held(sizeof(StHeader), h->ntop * sizeof(StTop));
        st = (const StSet*)r.held(h->at_sets, h->nsets * sizeof(StSet));
        dir = r.p + h->at_dir;
        d = r.p + h->at_data;
        nz = (h->ndocs + 4095) / 4096;
        if (h->at_data > r.n || h->at_dir > h->at_data)
            throw std::runtime_error("invalid set directory range");
        decoded.reset(new Slot[h->nsets]);
        // Anonymous pages are committed only on first use and returned
        // with the segment. Cap them even after sweeping every set.
        cache.n = std::min<u64>(64ULL << 20, r.n / 16);
        cache.p = big_alloc(cache.n);
        if (cache.n)
            madvise(cache.p, cache.n, MADV_NOHUGEPAGE);
    }
    static u64 most_entries(u64 zones) { return (zones + PER - 1) / PER; }  // of a set, if it had all of them
    static u64 some_bytes(u64 zones) { return (most_entries(zones) + 127) / 128 * 2 * sizeof(StSome); }
    // pad is zero for a flat directory. Otherwise it specifies the
    // packed byte length before alignment. The packed layout contains
    // occupancy bits, {mask, data offset delta} for each line present,
    // and either 1 or 2 bytes per occupied zone on that line.
    static u64 mask_bytes(u64 zones) { return (most_entries(zones) + 63) / 64 * 8; }
    static u64 dir_bytes(u32 n, u32 pad) { return pad ? ((u64)pad + 31) / 32 * 32 : n * sizeof(StDir); }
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
        return k > FEW     ? 512
               : k > WORDS ? 64 + BytePlaces::bytes(k)
               : k > SHORT ? 8 + WordPlaces::bytes(k)
                           : (3 * k + 1) / 2;
    }
    static u32 bytes(u32 e, u32 f, u32 events) {
        const u32 c = e & 8191, p = f & 8191;
        if (e & 32768)
            return 4;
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
    // the same for 16 zones of 4096 events
    static __m256i sizes(__m256i e, __m256i f) {
        const __m256i M = _mm256_set1_epi16(8191), c = _mm256_and_si256(e, M), p = _mm256_and_si256(f, M),
                      t = _mm256_srli_epi16(e, 13);
        const auto up = [](__m256i x, int add, int shift) {
            return _mm256_srli_epi16(_mm256_add_epi16(x, _mm256_set1_epi16((short)add)), shift);
        };
        const auto times3 = [](__m256i x) {
            return _mm256_add_epi16(_mm256_add_epi16(x, x), x);
        };
        const auto over = [](__m256i x, u32 y) {
            return _mm256_cmpgt_epu16_mask(x, _mm256_set1_epi16((short)y));
        };
        const __m256i few = _mm256_min_epu16(c, _mm256_sub_epi16(_mm256_set1_epi16(4096), c));
        __m256i l = up(times3(few), 1, 1);
        l = _mm256_mask_mov_epi16(l, over(few, SHORT), up(_mm256_sub_epi16(_mm256_slli_epi16(few, 3), few), 7 + 64, 3));
        l = _mm256_mask_mov_epi16(l, over(few, WORDS), _mm256_slli_epi16(up(few, 7 + 128, 3), 2));
        l = _mm256_mask_mov_epi16(l, over(few, FEW), _mm256_set1_epi16(512));
        l = _mm256_maskz_mov_epi16(_mm256_testn_epi16_mask(t, t), l);
        l = _mm256_mask_mov_epi16(l, _mm256_cmpeq_epi16_mask(t, _mm256_set1_epi16(LESS)),
                                  up(times3(_mm256_sub_epi16(p, c)), 1, 1));
        l = _mm256_mask_mov_epi16(l, _mm256_cmpeq_epi16_mask(t, _mm256_set1_epi16(BITS)), up(p, 7, 3));
        return _mm256_mask_mov_epi16(l, _mm256_movepi16_mask(e), _mm256_set1_epi16(4));
    }
    static void raw(const u8* p, u32 c, u32 all, u64* m) {  // c of a zone's events
        const u32 k = std::min(c, all - c);
        const auto places = [&] {
            k > SHORT ? mark_short(p, k, k <= WORDS, m) : mark(p, k, m);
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
    // Hot directories are installed once in a bounded, segment-owned
    // region. A full cache never invalidates a live view. The view and its
    // copies then own any further decoded directories they need.
    struct Slot {
        std::atomic<const u8*> p{nullptr};
    };
    struct Transient {
        std::unique_ptr<u8[]> p[DEPTH + 1];
    };
    std::unique_ptr<Slot[]> decoded;
    Region cache;
    mutable Lock install;
    mutable u64 used = 0;
    const u8* directory(u32 set, std::shared_ptr<Transient>& transient, int depth) const {
        const StSet& x = st[set];
        if (!x.pad)
            return dir + x.dir;
        auto& slot = decoded[set].p;
        if (const u8* ready = slot.load(std::memory_order_acquire))
            return ready;
        const u64 bytes = some_bytes(nz);
        const u64 len = x.pad, bitmap = mask_bytes(nz);
        if (x.dir > h->at_data - h->at_dir || len > h->at_data - h->at_dir - x.dir || x.ndir > most_entries(nz) ||
            len < bitmap + 4ULL * x.ndir)
            throw std::runtime_error("invalid set directory");
        const u8* input = dir + x.dir;
        if (__builtin_expect(g_on_disk, 0)) {
            hint_pages(input, len);
            for (u64 p = 0; p < len; p += 4096)
                also_read(input + p);
            also_read(input + len - 1);
        }
        const u64 size = bytes + x.ndir * sizeof(StDir);
        std::unique_ptr<u8[]> tmp(new u8[size]);
        auto* some = (StSome*)tmp.get();
        auto* out = (StDir*)(tmp.get() + bytes);
        u32 nlines = 0;
        for (u64 i = 0; i < bitmap / 8; i++) {
            const u64 mask = ((const u64*)input)[i];
            if (i * 64 + 64 > most_entries(nz) && mask >> (most_entries(nz) % 64))
                throw std::runtime_error("long set directory");
            some[i] = {mask, nlines, 0};
            nlines += __builtin_popcountll(mask);
        }
        if (nlines != x.ndir)
            throw std::runtime_error("wrong set directory line count");
        const u16* line = (const u16*)(input + bitmap);
        const u8* p = input + bitmap + 4ULL * x.ndir;
        u32 at = 0;
        for (u32 i = 0; i < nlines; i++) {
            const u32 code = *line++, delta = *line++;
            const u16 mask = code & 16383;
            const bool tiny = code & 16384;
            const u32 n = __builtin_popcount(mask) * (tiny ? 1 : 2);
            if (!mask || code >> 15 || (u64)(p - input) + n > len || delta > 512 * PER || at > UINT32_MAX - delta)
                throw std::runtime_error("bad set directory entry");
            at += delta;
            out[i].at = at;
            __m256i v;
            if (tiny) {
                const auto a = _mm256_cvtepu8_epi16(_mm_maskz_expandloadu_epi8(mask, p));
                v = _mm256_or_si256(_mm256_and_si256(a, _mm256_set1_epi16(31)),
                                    _mm256_slli_epi16(_mm256_and_si256(a, _mm256_set1_epi16(224)), 8));
            } else
                v = _mm256_maskz_expandloadu_epi16(mask, p);
            _mm256_mask_storeu_epi16(out[i].e, (1u << PER) - 1, v);
            p += n;
        }
        if (p != input + len)
            throw std::runtime_error("wrong set directory size");
        {
            const std::lock_guard<Lock> guard(install);
            if (const u8* ready = slot.load(std::memory_order_relaxed))
                return ready;
            if (size <= cache.n - used) {
                u8* p = cache.p + used;
                used += size;
                memcpy(p, tmp.get(), size);
                slot.store(p, std::memory_order_release);
                return p;
            }
        }
        if (!transient)
            transient = std::make_shared<Transient>();
        transient->p[depth] = std::move(tmp);
        return transient->p[depth].get();
    }
    // the set of one string, zone by zone
    struct View {
        std::shared_ptr<Transient> transient;
        const u8* base = nullptr;
        // Shared residuals are a single backward step to literal bytes. Their
        // meaning is local to the current set and its original parent.
        const u8* resolve(const u8* p) const {
            u32 delta;
            if (__builtin_expect(g_on_disk, 0))
                hint_pages(p, 4);
            memcpy(&delta, p, 4);
            if (!delta || delta > (u64)(p - base))
                throw std::runtime_error("invalid sets.bin block");
            return p - delta;
        }
        const StSome* some[DEPTH + 1];
        const StDir* g[DEPTH + 1];
        const u8* d[DEPTH + 1];
        u32 ndir[DEPTH + 1];
        // A private expanded directory has already been checked in full.
        // Only file-backed directories need per-page validation here.
        bool stored[DEPTH + 1];
        int n = 0;
        u32 docs = 0;
        u64 nz = 0;
        u32 last = 4096;
        // the entry q of set k: how many events its zones have
        const StDir& entry(int k, u64 q) const {
            static constexpr StDir NONE = {};
            const StSome& x = some[k][q / 64];
            const u64 bit = 1ULL << (q & 63);
            if (__builtin_expect(g_on_disk, 0) && stored[k])
                g_disk.sure(&x);
            if (!(x.has & bit))
                return NONE;
            const StDir& y = g[k][x.at + __builtin_popcountll(x.has & (bit - 1))];
            if (__builtin_expect(g_on_disk, 0) && stored[k])
                g_disk.sure(&y);
            return y;
        }
        u32 count(u64 z) const { return entry(0, z / PER).e[z % PER] & 8191; }
        // f(first zone, which of the PER zones from there on have events) for the entries with the zones [a, e)
        template <class F> void entries(u64 a, u64 e, F f) const {
            const __m256i counts = _mm256_maskz_set1_epi16((1 << PER) - 1, 8191);
            const u64 q0 = a / PER, q1 = (e + PER - 1) / PER;
            for (u64 i = q0 / 64; i * 64 < q1; i++) {
                const StSome& x = some[0][i];
                if (__builtin_expect(g_on_disk, 0) && stored[0])
                    g_disk.sure(&x);
                u64 w = x.has;
                if (i == q0 / 64)
                    w &= ~0ULL << q0 % 64;
                w = _bzhi_u64(w, (u32)std::min<u64>(64, q1 - i * 64));
                if (!w)
                    continue;
                const StDir* y = g[0] + x.at + __builtin_popcountll(x.has & ((w & -w) - 1));
                if (__builtin_expect(g_on_disk, 0) && stored[0])
                    hint_pages(y, __builtin_popcountll(w) * sizeof(StDir));
                for (; w; w &= w - 1, y++)
                    f((i * 64 + __builtin_ctzll(w)) * PER,
                      _mm256_test_epi16_mask(_mm256_maskz_loadu_epi16((1 << PER) - 1, y->e), counts));
            }
        }
        // adds the zones of [a, e) with events, and perhaps some next to them, to the bitmap m of all zones, which has
        // a word more than it needs
        void zones(u64 a, u64 e, u64* m) const {
            entries(a, e, [&](u64 z, u64 zones) {
                m[z / 64] |= zones << z % 64;
                m[z / 64 + 1] |= zones >> 1 >> (63 - z % 64);
            });
        }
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
            const __m256i one = _mm256_set1_epi16(1);
            const auto load = [&](const StDir& y) {
                return _mm256_maskz_loadu_epi16((__mmask16)((1u << j) - 1), y.e);
            };
            const StDir* y = &entry(0, q);
            __m256i e = load(*y);
            for (int k = 0; k < n; k++) {
                const StDir& g = *y;
                const u32 x = g.e[j] & 32767;
                if (!(x & 8191))
                    return;
                if (k + 1 < n)
                    y = &entry(k + 1, q);
                const __m256i f = k + 1 < n ? load(*y) : _mm256_setzero_si256();
                const __m256i s = _mm256_madd_epi16(sizes(e, f), one);
                const __m128i y = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1)),
                              v = _mm_add_epi32(y, _mm_shuffle_epi32(y, 0x4E));
                const u32 at = g.at + (u32)_mm_cvtsi128_si32(_mm_add_epi32(v, _mm_shuffle_epi32(v, 0xB1)));
                if (x >> 13 != SAME) {
                    const u8* b = d[k] + at;
                    if (g.e[j] & 32768)
                        b = resolve(b);
                    a.p[a.n] = b;
                    a.e[a.n++] = x;
                    if (__builtin_expect(g_on_disk, 0))
                        hint_pages(b, bytes(x, k + 1 < n ? entry(k + 1, q).e[j] : 0, 4096));
                    const u32 y = x >> 13 == RAW ? raw_bytes(x & 8191, 4096) : 192;
                    for (u32 i = 0; i < y; i += 64)
                        hint(b + i);
                }
                if (x >> 13 == RAW)
                    return;
                e = f;
            }
        }
        // On a disk: asks in two rounds: first for the directory (of all sets that are wanted), then for the data of
        // the stretches of the zones [a, e) with a zone for which want(z)
        void ask_counts() const {
            for (int k = 0; k < n && g_on_disk; k++)
                if (stored[k])
                    hint_pages(some[k], (const u8*)(g[k] + ndir[k]) - (const u8*)some[k]);
        }
        template <class F> void ask(u64 a, u64 e, F want) const {
            if (!g_on_disk)
                return;
            std::vector<u32> use;  // the entries with such a zone
            entries(a, e, [&](u64 z, u32 zones) {
                for (; zones; zones &= zones - 1)
                    if (const u64 x = z + __builtin_ctz(zones); x >= a && x < e && want(x)) {
                        use.push_back((u32)(z / PER));
                        return;
                    }
            });
            for (int k = 0; k < n; k++) {
                u64 from = 0, to = 0;  // stretches that follow each other are read in one go
                for (const u32 q : use) {
                    const StDir* const f = &entry(k, q);
                    const u64 x = f->at, y = f + 1 < g[k] + ndir[k] ? f[1].at : x + 1;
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
        v.base = d;
        if (set >= h->nsets)
            throw std::runtime_error("bad set number");
        v.docs = st[set].docs;
        v.nz = nz;
        v.last = (u32)(h->ndocs - (nz - 1) * 4096);
        for (; set != NOREF; set = st[set].ref) {
            if (v.n > (int)DEPTH || set >= h->nsets)
                throw std::runtime_error("bad set reference");
            const StSet& x = st[set];
            const u8* entries = directory(set, v.transient, v.n);
            v.some[v.n] = (const StSome*)entries;
            v.g[v.n] = (const StDir*)(entries + some_bytes(nz));
            v.ndir[v.n] = x.ndir;
            v.stored[v.n] = !x.pad;
            v.d[v.n++] = d + x.at;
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
        Reading r = open(s, R, may);
        read(s, r, o, T, 1e300, may);
    }
    // The same in parts: read() stops at the time `end`, and goes on from there when it is called again. True: all read
    struct Reading {
        std::vector<View> v;
        std::vector<std::pair<u64, u64>> rest;  // rows without a set
        u64 docs = 0;
        std::atomic<size_t> zones{0};  // done, in 64
        size_t at = 0;                 // of rest
        Reading() = default;
        Reading(Reading&& r) : v(std::move(r.v)), rest(std::move(r.rest)), docs(r.docs) {}
    };
    Reading open(const Shard& s, const std::vector<std::pair<u64, u64>>& R, const u8* may = nullptr) const {
        Reading r;
        auto& rest = r.rest;
        std::vector<u32> sets;
        for (auto& x : R)
            cut(
                x.first, x.second, (bool)s.row_events, [&](const StTop& t) { sets.push_back(t.set); },
                [&](u64 lo, u64 hi) { rest.push_back({lo, hi}); });
        std::sort(sets.begin(), sets.end());
        sets.erase(std::unique(sets.begin(), sets.end()), sets.end());
        auto& v = r.v;
        for (const u32 y : sets) {
            if (st[y].ref != NOREF && std::binary_search(sets.begin(), sets.end(), st[y].ref))
                continue;  // its events are among those of the other
            v.push_back(view(y));
            v.back().ask_counts();
            r.docs += v.back().docs;
        }
        for (auto& x : v)
            x.ask(0, nz, [&](u64 z) { return !may || may[z]; });
        return r;
    }
    bool read(const Shard& s, Reading& r, EvSet& o, int T, double end, const u8* may = nullptr) const {
        const auto& v = r.v;
        const size_t nz64 = v.empty() ? 0 : (nz + 63) / 64;
        // 64 zones of all sets, then the next ones: so the part of o that is written stays in the cache of the core
        const auto zones = [&](size_t i) {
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
        };
        const int U = r.docs < 50000 ? 1 : T;
        if (r.zones < nz64)
            par(U, U, [&](size_t, int) {
                for (size_t i; now() < end && (i = r.zones++) < nz64;)
                    zones(i);
            });
        if (r.zones < nz64)
            return false;
        // as many rows at a time as fill() gives to a thread at most
        for (std::vector<std::pair<u64, u64>> part; r.at < r.rest.size(); part.clear()) {
            if (now() >= end)
                return false;
            for (u64 left = end < 1e300 ? (u64)T << 18 : ~0ULL; left && r.at < r.rest.size();) {
                auto& x = r.rest[r.at];
                const u64 k = std::min(left, x.second - x.first);
                part.push_back({x.first, x.first + k});
                left -= k;
                if ((x.first += k) == x.second)
                    r.at++;
            }
            fill(s, part, o, T);
        }
        return true;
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
