// The events of a frequent string while sets.bin is made: how a zone of 4096 events is written (index/sets.hpp), and a
// growing set of events that takes memory only for the zones it has events in.
#pragma once
#include "builders.hpp"
#include "index/sets.hpp"
#include "gram_pack.hpp"

namespace ilogs_search {

// The events of SOME zones while the file is made: number per zone, then the zones as in Sets::RAW, one after another,
// with 64 bytes more. Strings that lie in each other have most of these in common, however far apart they are in the
// index: each is in memory once (KnownSets), so two are the same only if they are at the same place
struct Block {
    static constexpr u32 SOME = 2 * Sets::PER;  // two lines of a directory
    u64 hash;
    u32 docs, size;
    uint16_t c[32];
    u8 d[];
    bool operator==(const Block& o) const {
        return hash == o.hash && size == o.size && !memcmp(c, o.c, sizeof c) && !memcmp(d, o.d, size);
    }
};
// the events of a string: its blocks, null where it has none
struct Raw {
    const Block* const* b = nullptr;  // in a Memory
    u64 size = 0, hash = 0;           // bytes of all zones
    u32 docs = 0;
};
typedef std::shared_ptr<const Raw> RawSet;  // strings may share it

// All blocks, and sets by their hash, for all threads: a string and its ends often have the same events, but lie far
// apart in the index. With a copy for each, a build with 235 M events of 12 bytes took 308 GB at its peak
class KnownSets {
    static_assert(Block::SOME <= 32);
    struct alignas(64) Blocks {
        std::mutex mu;
        std::vector<u64> slot = std::vector<u64>(64, 0);  // the address, and 16 bits of the hash above it
        u64 n = 0;
    };
    struct Whole {
        std::mutex mu;
        std::unordered_map<u64, RawSet> sets;
    };
    std::vector<Blocks> blocks_{1024};
    std::vector<Whole> sets_{256};
    static const Block* at(u64 x) { return (const Block*)(x & ((1ULL << 48) - 1)); }
    static void put(std::vector<u64>& slot, u64 x, u64 hash) {
        u64 i = hash >> 10 & (slot.size() - 1);
        while (slot[i])
            i = (i + 1) & (slot.size() - 1);
        slot[i] = x;
    }

public:
    // the block with these events that is known (o itself if there was none)
    const Block* first(const Block* o) {
        Blocks& p = blocks_[o->hash % 1024];
        const u64 tag = o->hash >> 48;
        const std::lock_guard<std::mutex> l(p.mu);
        for (u64 i = o->hash >> 10 & (p.slot.size() - 1); p.slot[i]; i = (i + 1) & (p.slot.size() - 1))
            if (p.slot[i] >> 48 == tag && *at(p.slot[i]) == *o)
                return at(p.slot[i]);
        if (++p.n * 4 > p.slot.size() * 3) {
            std::vector<u64> more(p.slot.size() * 2, 0);
            for (u64 x : p.slot)
                if (x)
                    put(more, x, at(x)->hash);
            p.slot.swap(more);
        }
        put(p.slot, (u64)o | tag << 48, o->hash);
        return o;
    }
    // the set with these `k` blocks, which a new one copies
    RawSet first(const Raw& o, u64 k, Memory::Part& part) {
        Whole& p = sets_[o.hash % sets_.size()];
        const std::lock_guard<std::mutex> l(p.mu);
        RawSet& x = p.sets[o.hash];
        if (x && !memcmp(x->b, o.b, k * 8))
            return x;
        const auto n = std::make_shared<Raw>(o);
        u8* const to = part.get(k * 8);
        memcpy(to, o.b, k * 8);
        n->b = (const Block* const*)to;
        if (!x)
            x = n;
        return n;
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
    std::vector<const Block*> block;  // as it was last written, if nothing in it changed since
    void size(u64 zones) {
        z.resize(zones);
        block.resize((zones + Block::SOME - 1) / Block::SOME, nullptr);
    }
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
        std::fill(block.begin(), block.end(), nullptr);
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
            block[d[i] / (4096 * Block::SOME)] = nullptr;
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
            std::swap(block, to.block);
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
                to.block[i / Block::SOME] = nullptr;
                to.note(i);
                b = a;
                a = Zone();
                return;
            }
            const u32 in_b = missing(b.w, a.w), in_a = missing(a.w, b.w);
            if (in_b) {
                same_parent = false;
                to.block[i / Block::SOME] = nullptr;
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
        Raw o;
        o.b = block.data();
        for (u64 q = 0; q < block.size(); q++) {
            const u32 in = occupied_in(q);
            if (in && !block[q])
                block[q] = pack(q, in, events, part, known);
            if (const Block* const x = block[q]) {
                o.size += x->size;
                o.docs += x->docs;
                o.hash = ht_mix(ht_mix(o.hash, q), x->hash);
            }
        }
        return all = known.first(o, block.size(), part);
    }
    void add(const Raw& r, u64 events, ZonePool& pool) {
        all.reset();
        for (u64 q = 0; q < block.size(); q++)
            if (const Block* const y = r.b[q]) {
                const u8* at = y->d;
                u64 x[64];
                block[q] = nullptr;
                for (u32 j = 0; j < Block::SOME; j++)
                    if (const u32 c = y->c[j]) {
                        const u64 i = q * Block::SOME + j;
                        const u32 of = events_of(i, events);
                        Sets::raw(at, c, of, x);
                        at += Sets::raw_bytes(c, of);
                        if (!z[i].w) {
                            note(i);
                            z[i].w = pool.get();
                        }
                        z[i].raw = nullptr;
                        for (int k = 0; k < 64; k++)
                            z[i].w[k] |= x[k];
                    }
            }
    }

private:
    u32 occupied_in(u64 q) const {  // a bit per zone of block q
        const u64 a = q * Block::SOME, w = a / 64, k = a % 64;
        if (w >= active.size())
            return 0;
        const u64 x = active[w] >> k | (k > 64 - Block::SOME && w + 1 < active.size() ? active[w + 1] << (64 - k) : 0);
        return (u32)(x & ((1ULL << Block::SOME) - 1));
    }
    // the zones `in` of block q as they are written
    const Block* pack(u64 q, u32 in, u64 events, Memory::Part& part, KnownSets& known) {
        u32 bytes = 0, docs = 0;
        for (u32 b = in; b; b &= b - 1) {
            const u64 i = q * Block::SOME + __builtin_ctz(b);
            Zone& x = z[i];
            if (!x.raw)
                x.n = ones(x.w);
            docs += x.n;
            bytes += Sets::raw_bytes(x.n, events_of(i, events));
        }
        Block* const o = (Block*)part.get(sizeof(Block) + (bytes + 64 + 7) / 8 * 8);
        o->docs = docs;
        o->size = bytes;
        memset(o->c, 0, sizeof o->c);
        u8* at = o->d;
        for (u32 b = in; b; b &= b - 1) {
            const u32 j = __builtin_ctz(b);
            const u64 i = q * Block::SOME + j;
            Zone& x = z[i];
            const u32 of = events_of(i, events);
            o->c[j] = (uint16_t)x.n;
            if (x.raw)
                memcpy(at, x.raw, Sets::raw_bytes(x.n, of));
            else
                put_raw(x.w, x.n, of, at);
            x.raw = at;
            at += Sets::raw_bytes(x.n, of);
        }
        memset(at, 0, 64);
        u64 h = docs, w[4], x[4] = {1, 3, 5, 7};
        for (u32 j = 0; j < 32; j += 4) {
            memcpy(w, &o->c[j], 8);
            h = ht_mix(h, w[0]);
        }
        for (u32 j = 0; j < bytes; j += 32) {  // what comes after the last zone is 0
            memcpy(w, &o->d[j], 32);
            for (int k = 0; k < 4; k++)
                x[k] = ht_mix(x[k], w[k]);
        }
        for (u64 y : x)
            h = ht_mix(h, y);
        o->hash = h;
        const Block* const is = known.first(o);
        if (is != o) {
            for (u32 b = in; b; b &= b - 1) {
                Zone& x = z[q * Block::SOME + __builtin_ctz(b)];
                x.raw = is->d + (x.raw - o->d);
            }
            part.give_back((u8*)o);
        }
        return is;
    }
    static bool missing(const u64* in, const u64* m) {  // whether m has events that `in` has not
        u32 r = 0;
        for (int i = 0; i < 64; i += 8)
            r |= _mm512_test_epi64_mask(_mm512_andnot_si512(_mm512_loadu_si512(in + i), _mm512_loadu_si512(m + i)),
                                        _mm512_set1_epi64(-1));
        return r;
    }
};

}  // namespace ilogs_search
