// The events of a frequent string while sets.bin is made: how a zone of 4096 events is written (index/sets.hpp), and a
// growing set of events that takes memory only for the zones it has events in.
#pragma once
#include "builders.hpp"
#include "index/sets.hpp"

namespace ilogs_search {

// the events of a string while the file is made: number per zone, then the zones as in Sets::RAW
struct Raw {
    const uint16_t* c = nullptr;  // both in a Memory, with 64 bytes more
    const u8* d = nullptr;
    u64 size = 0, hash = 0;
    u32 docs = 0;
};
typedef std::shared_ptr<const Raw> RawSet;  // strings may share it

// events in zone z (4096, fewer in the last)
static u32 events_of(u64 z, u64 N) {
    return (u32)std::min<u64>(4096, N - z * 4096);
}
// Word i of a zone, or of its complement (flip)
static inline u64 zone_word(const u64* m, u64 flip, u32 all, u32 i) {
    const u64 y = m[i] ^ flip;
    return !flip || all >= 64 * i + 64 ? y : all <= 64 * i ? 0 : y & ~0ULL >> (64 - (all & 63));
}
// The functions below write to o, where 64 bytes more than they need may be overwritten, and return the end.
// The set bits of a zone (of its complement if flip) as 12-bit numbers
static u8* put_places(const u64* m, u64 flip, u32 all, u8* o) {
    u64 have = 0;
    u32 bits = 0;
    for (u64 w = flip ? ~0ULL : nonzero(m); w; w &= w - 1) {
        const u32 i = (u32)__builtin_ctzll(w);
        for (u64 y = zone_word(m, flip, all, i); y; y &= y - 1) {
            have |= (u64)(64 * i + __builtin_ctzll(y)) << bits;
            bits += 12;
            if (bits >= 48) {
                memcpy(o, &have, 8);
                o += 6;
                have = 0;
                bits = 0;
            }
        }
    }
    memcpy(o, &have, 8);
    return o + (bits + 7) / 8;
}
// the same as how many there are in each 256 events, then a byte each (sets.hpp, mark_bytes)
static u8* put_bytes(const u64* m, u64 flip, u32 all, u8* o) {
    alignas(64) static const auto FIRST = [] {
        std::array<u8, 64> a;
        for (int i = 0; i < 64; i++)
            a[i] = (u8)i;
        return a;
    }();
    const __m512i first = _mm512_load_si512(FIRST.data());
    u8* const number = o;
    o += 16;
    int full = -1;
    for (int g = 0; g < 16; g++) {
        u64 y[4];
        u32 k = 0;
        for (int j = 0; j < 4; j++)
            k += (u32)__builtin_popcountll(y[j] = zone_word(m, flip, all, 4 * g + j));
        number[g] = (u8)k;  // 0 if all 256
        if (k == 256) {
            full = g;
            continue;
        }
        for (int j = 0; j < 4; j++) {
            _mm512_storeu_si512(
                o, _mm512_maskz_compress_epi8(y[j], _mm512_add_epi8(first, _mm512_set1_epi8((char)(64 * j)))));
            o += __builtin_popcountll(y[j]);
        }
    }
    if (full >= 0) {
        *o++ = (u8)full;
        memset(o, 0, 255);
        o += 255;
    }
    return o;
}
// a zone on its own: 512 bytes, or the places of the few events in it or missing from it (Sets::raw_bytes)
static u8* put_raw(const u64* m, u32 c, u32 all, u8* o) {
    const u32 k = std::min(c, all - c);
    if (k > Sets::FEW) {
        memcpy(o, m, 512);
        return o + 512;
    }
    return (k > Sets::SHORT ? put_bytes : put_places)(m, c <= all - c ? 0 : ~0ULL, all, o);
}

// Zones of 512 bytes of one thread, given back empty
struct ZonePool {
    std::vector<u64*> free;
    std::vector<std::pair<u8*, u64>> slabs;
    u64* get() {
        if (free.empty()) {
            constexpr u64 SLAB = 1 << 22;
            u8* p = big_alloc(SLAB);
            get_pages(p, SLAB);
            slabs.push_back({p, SLAB});
            for (u64 a = SLAB; a > 0; a -= 512)
                free.push_back((u64*)(p + a - 512));
        }
        u64* z = free.back();
        free.pop_back();
        return z;
    }
    void put(u64* z) {
        memset(z, 0, 512);
        free.push_back(z);
    }
    ZonePool() = default;
    ZonePool(const ZonePool&) = delete;
    ~ZonePool() {
        for (auto& x : slabs)
            big_free(x.first, x.second);
    }
};
// A set of events. A zone without events is null. A string has most of its events from the strings inside it, so a zone
// that is as it was when it was last written (raw) need not be written again, only copied
struct ZoneSet {
    struct Zone {
        u64* w = nullptr;
        const u8* raw = nullptr;
        u32 n = 0;  // events, if raw
    };
    std::vector<Zone> z;
    RawSet all;  // the whole set as it was last written, if nothing changed since
    void add(const u32* d, size_t n, ZonePool& pool) {  // memory is asked for ahead: first the zone, then its word
        if (n)
            all.reset();
        for (size_t i = 0; i < n; i++) {
            if (i + 32 < n)
                __builtin_prefetch(&z[d[i + 32] >> 12], 1);
            if (i + 16 < n)
                __builtin_prefetch(z[d[i + 16] >> 12].w + (d[i + 16] >> 6 & 63), 1);
            Zone& x = z[d[i] >> 12];
            if (!x.w)
                x.w = pool.get();
            x.w[d[i] >> 6 & 63] |= 1ULL << (d[i] & 63);
            x.raw = nullptr;
        }
    }
    // all of it to `to`; it is empty then
    void move_to(ZoneSet& to, ZonePool& pool) {
        bool same = all != nullptr;  // `to` becomes this set
        for (size_t i = 0; i < z.size(); i++) {
            Zone &a = z[i], &b = to.z[i];
            if (!a.w) {
                same &= !b.w;
                continue;
            }
            if (!b.w) {
                b = a;
                a = Zone();
                continue;
            }
            const u32 in_b = missing(b.w, a.w), in_a = missing(a.w, b.w);
            if (in_b) {
                if (!in_a && a.raw)
                    std::swap(a, b);
                else {
                    for (int k = 0; k < 64; k++)
                        b.w[k] |= a.w[k];
                    b.raw = nullptr;
                }
            }
            same &= !in_a;
            pool.put(a.w);
            a = Zone();
        }
        to.all = same ? all : nullptr;
        all.reset();
    }
    void clear(ZonePool& pool) {
        for (Zone& a : z)
            if (a.w) {
                pool.put(a.w);
                a = Zone();
            }
        all.reset();
    }
    RawSet packed(u64 events, Memory::Part& part) {
        if (all)
            return all;
        const auto o = std::make_shared<Raw>();
        uint16_t* const c = (uint16_t*)part.get((z.size() * 2 + 64 + 63) / 64 * 64);
        o->c = c;
        u64 bytes = 0;
        for (u64 i = 0; i < z.size(); i++)
            if (Zone& x = z[i]; x.w) {
                if (!x.raw)
                    x.n = ones(x.w);
                c[i] = (uint16_t)x.n;
                o->docs += x.n;
                bytes += Sets::raw_bytes(x.n, events_of(i, events));
            }
        u8* at = part.get((bytes + 64 + 63) / 64 * 64);
        o->d = at;
        o->size = bytes;
        const u8 *from = nullptr, *to = nullptr;  // bytes to copy, which come before `at`
        const auto copy = [&] {
            memcpy(at - (to - from), from, to - from);
            from = to = nullptr;
        };
        u64 h = o->docs;
        for (u64 i = 0; i < z.size(); i++)
            if (Zone& x = z[i]; x.w) {
                const u32 of = events_of(i, events), k = Sets::raw_bytes(x.n, of);
                if (x.raw != to || !to) {
                    if (to)
                        copy();
                    from = to = x.raw;
                }
                if (x.raw)
                    to += k;
                else
                    put_raw(x.w, x.n, of, at);
                x.raw = at;
                at += k;
                h = ht_mix(h, i << 16 | x.n);
            }
        if (to)
            copy();
        memset(at, 0, 64);
        for (u64 j = 0; j < bytes; j += 8) {
            u64 x;
            memcpy(&x, &o->d[j], 8);
            h = ht_mix(h, x);
        }
        o->hash = h;
        all = o;
        return o;
    }
    void add(const Raw& r, u64 events, ZonePool& pool) {
        u64 at = 0, x[64];
        all.reset();
        for (u64 i = 0; i < z.size(); i++)
            if (const u32 c = r.c[i]) {
                const u32 of = events_of(i, events), b = Sets::raw_bytes(c, of);
                u8 t[600] = {};
                memcpy(t, &r.d[at], b);
                Sets::raw(t, c, of, x);
                at += b;
                if (!z[i].w)
                    z[i].w = pool.get();
                z[i].raw = nullptr;
                for (int k = 0; k < 64; k++)
                    z[i].w[k] |= x[k];
            }
    }

private:
    static bool missing(const u64* in, const u64* m) {  // whether m has events that `in` has not
        u32 r = 0;
        for (int i = 0; i < 64; i += 8)
            r |= _mm512_test_epi64_mask(_mm512_andnot_si512(_mm512_loadu_si512(in + i), _mm512_loadu_si512(m + i)),
                                        _mm512_set1_epi64(-1));
        return r;
    }
};

}  // namespace ilogs_search
