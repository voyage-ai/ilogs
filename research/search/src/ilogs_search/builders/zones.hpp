// The events of a frequent string while sets.bin is made: how a zone of 4096 events is written (index/sets.hpp), and a
// growing set of events that takes memory only for the zones it has events in.
#pragma once
#include "builders.hpp"
#include "index/sets.hpp"
#include "gram_pack.hpp"

namespace ilogs_search {

// the events of a string while the file is made: number per zone, then the zones as in Sets::RAW
struct Raw {
    const uint16_t* c = nullptr;  // both in a Memory, with 64 bytes more
    const u8* d = nullptr;
    u64 size = 0, hash = 0;
    u32 docs = 0;
};
typedef std::shared_ptr<const Raw> RawSet;  // strings may share it

// Sets by their hash, for all threads: a string and its ends often have the same events, but lie far apart in the
// index. With a copy for each, a build with 235 M events of 12 bytes took 308 GB at its peak, with one for all 172 GB
class KnownSets {
    struct Part {
        std::mutex mu;
        std::unordered_map<u64, RawSet> sets;
    };
    std::vector<Part> part_{256};

public:
    // the first set with these events (o itself if there was none); zones: how many it has
    RawSet first(const RawSet& o, u64 zones) {
        RawSet x;
        {
            Part& p = part_[o->hash % part_.size()];
            const std::lock_guard<std::mutex> l(p.mu);
            x = p.sets.emplace(o->hash, o).first->second;
        }
        return x->size == o->size && !memcmp(x->c, o->c, zones * 2) && !memcmp(x->d, o->d, o->size) ? x : o;
    }
};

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
// the same as WordPlaces or BytePlaces (Sets::WORDS)
static u8* put_short(const u64* m, u32 places, u64 flip, u32 all, u8* o) {
    u64 own[64], which[8];
    if (flip) {
        for (u32 i = 0; i < 64; i++)
            own[i] = zone_word(m, flip, all, i);
        m = own;
    }
    if (places <= Sets::WORDS) {
        const u64 w = WordPlaces::which(m);
        memcpy(o, &w, 8);
        return fast_word_places(m, w, o + 8);
    }
    BytePlaces::which(m, which);
    memcpy(o, which, 64);
    return fast_byte_places(m, places, o + 64);
}
// a zone on its own: 512 bytes, or the places of the few events in it or missing from it (Sets::raw_bytes)
static u8* put_raw(const u64* m, u32 c, u32 all, u8* o) {
    const u32 k = std::min(c, all - c);
    if (k > Sets::FEW) {
        memcpy(o, m, 512);
        return o + 512;
    }
    const u64 flip = c <= all - c ? 0 : ~0ULL;
    return k > Sets::SHORT ? put_short(m, k, flip, all, o) : put_places(m, flip, all, o);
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
    // A prefix can have events in only a few sessions. Walk the occupied
    // zones in event order without rescanning all of its empty zones.
    std::vector<u64> active;
    size_t occupied = 0;
    void note(u64 i) {
        if (active.empty())
            active.resize((z.size() + 63) / 64);
        active[i >> 6] |= 1ULL << (i & 63);
        ++occupied;
    }
    template <class F> void each(F f) {
        for (u64 j = 0; j < active.size(); j++)
            for (u64 b = active[j]; b; b &= b - 1)
                f(j * 64 + __builtin_ctzll(b));
    }
    void reset_bits() {
        std::fill(active.begin(), active.end(), 0);
        occupied = 0;
        all.reset();
    }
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
            if (!x.w) {
                note(d[i] >> 12);
                x.w = pool.get();
            }
            x.w[d[i] >> 6 & 63] |= 1ULL << (d[i] & 63);
            x.raw = nullptr;
        }
    }
    // all of it to `to`; it is empty then
    void move_to(ZoneSet& to, ZonePool& pool) {
        // Merge the smaller set into the larger one. When the smaller
        // set was a subset, its parent already has the right packed copy.
        if (occupied > to.occupied && to.occupied)
            std::swap(*this, to);
        if (!to.occupied) {
            std::swap(z, to.z);
            std::swap(active, to.active);
            std::swap(occupied, to.occupied);
            to.all = std::move(all);
            return;
        }
        bool same = all != nullptr, same_parent = to.all != nullptr;
        each([&](u64 i) {
            Zone &a = z[i], &b = to.z[i];
            if (!b.w) {
                same_parent = false;
                to.note(i);
                b = a;
                a = Zone();
                return;
            }
            const u32 in_b = missing(b.w, a.w), in_a = missing(a.w, b.w);
            if (in_b) {
                same_parent = false;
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
        });
        // If the union has any extra zone it cannot be identical to this set.
        if (!same_parent)
            to.all = same && to.occupied == occupied ? all : nullptr;
        reset_bits();
    }
    void clear(ZonePool& pool) {
        each([&](u64 i) {
            pool.put(z[i].w);
            z[i] = Zone();
        });
        reset_bits();
    }
    RawSet packed(u64 events, Memory::Part& part, KnownSets& known) {
        if (all)
            return all;
        const auto o = std::make_shared<Raw>();
        u64 bytes = 0;
        each([&](u64 i) {
            Zone& x = z[i];
            if (!x.raw)
                x.n = ones(x.w);
            o->docs += x.n;
            bytes += Sets::raw_bytes(x.n, events_of(i, events));
        });
        const u64 counts = (z.size() * 2 + 64 + 63) / 64 * 64;
        u8* const place = part.get(counts + (bytes + 64 + 63) / 64 * 64);
        uint16_t* const c = (uint16_t*)place;
        memset(place, 0, counts);

        u8* at = place + counts;
        o->c = c;
        o->d = at;
        o->size = bytes;
        const u8 *from = nullptr, *to = nullptr;  // bytes to copy, which come before `at`
        const auto copy = [&] {
            memcpy(at - (to - from), from, to - from);
            from = to = nullptr;
        };
        u64 h = o->docs;
        each([&](u64 i) {
            Zone& x = z[i];
            c[i] = (uint16_t)x.n;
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
        });
        if (to)
            copy();
        memset(at, 0, 64);
        // The hash only selects candidates. Equal counts and payload
        // bytes are still checked before a set can be reused.
        u64 j = 0;
        if (bytes >= 32) {
            u64 x[4] = {1, 3, 5, 7};
            for (; j + 32 <= bytes; j += 32) {
                u64 w[4];
                memcpy(w, o->d + j, sizeof(w));
                for (int i = 0; i < 4; i++)
                    x[i] = ht_mix(x[i], w[i]);
            }
            for (u64 v : x)
                h = ht_mix(h, v);
        }
        for (; j < bytes; j += 8) {
            u64 x;
            memcpy(&x, &o->d[j], 8);
            h = ht_mix(h, x);
        }
        o->hash = h;
        all = known.first(o, z.size());
        if (all != o) {
            each([&](u64 i) { z[i].raw = all->d + (z[i].raw - o->d); });
            part.give_back(place);
        }
        return all;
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
                if (!z[i].w) {
                    note(i);
                    z[i].w = pool.get();
                }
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
