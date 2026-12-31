// The tree of common strings (ht.bin, ilogs_heavy) with the events of its nodes (ev.bin), and the newest event of
// every block of rows (mx.bin).
#pragma once
#include <unistd.h>
#include "core/files.hpp"

namespace ilogs_search {

// ht.bin: every suffix-tree internal node with at least T rows (every string with >= T
// occurrences has exactly one such node as its locus) that is longer than the strings of listed.bin (listed.hpp, up to
// `above` bytes), found by hashing prefixes of the pattern. A node N spans the
// lengths (pd, d]: strings of those lengths that are prefixes of N's string occur exactly cnt times. Two keys per node,
// both prefixes in its span: length pd + 1 and the 2-fattest length (fat binary search of z-fast tries). 16-byte slots,
// linear probing:
//   a = fingerprint 30 | d 13 | pd 13 | cnt >> 28 (8)     b = (cnt & (2^28 - 1)) << 36 | text position 36
constexpr u64 HT_MAGIC = 0x3265657274687366ULL;  // "fshtree2"
struct HtHeader {
    u64 magic = HT_MAGIC, nslots = 0, nnodes = 0, T = 0, maxd = 0, any_size = 0, above = 0, pad = 0;
};
struct HtSlot {
    u64 a, b;
};
// mx.bin: the newest document of every 64 rows (n1 x u32), then of every 4096 rows (n2 x u32)
constexpr u64 MX_MAGIC = 0x31786d636f647366ULL;
struct MxHeader {
    u64 magic = MX_MAGIC, n = 0, n1 = 0, n2 = 0;
};
// ev.bin: header, the record number of every slot of ht.bin (u32), the records. A record: distinct documents and
// distinct groups (sessions) of the rows of a node, and its newest documents, newest first (0xFFFFFFFF: fewer than 10).
// Those of the nodes with many rows are in counts.bin, with more behind each (query/record.hpp)
struct EvRec {
    uint32_t docs, groups, top[10];
};
constexpr u64 EV_MAGIC = 0x32767365766e6573ULL;
struct EvHeader {
    u64 magic = EV_MAGIC, nslots = 0, nnodes = 0, records = 0;
    u64 full_at = 0, full_shift = 0, full_bytes = 0, pad = 0;  // counts.bin: where its records start, their unit, size
};
constexpr uint32_t HT_MAXD = 4096;
static inline u64 ht_mix(u64 h, u64 w) {
    const unsigned __int128 m = (unsigned __int128)(h ^ w) * 0x9E3779B97F4A7C15ULL;
    return (u64)m ^ (u64)(m >> 64) ^ 0xD6E8FEB86659FD93ULL;
}
static inline u64 ht_tail(u64 h, const u8* p, uint32_t f) {  // h = state after the f / 8 full words of the prefix
    u64 w = 0;
    memcpy(&w, p + (f & ~7u), f & 7);
    h = ht_mix(h, w ^ ((u64)f << 48) ^ ((u64)f << 3));
    return h ^ (h >> 29);
}
static inline u64 ht_hash(const u8* p, uint32_t f) {
    u64 h = 0x243F6A8885A308D3ULL;
    for (uint32_t i = 0; i + 8 <= f; i += 8) {
        u64 w;
        memcpy(&w, p + i, 8);
        h = ht_mix(h, w);
    }
    return ht_tail(h, p, f);
}
// the number in (a, b], a < b, with the most zero bits at its end
static inline uint32_t fattest(uint32_t a, uint32_t b) {
    return b & (~0u << (31 - __builtin_clz(a ^ b)));
}

// A second directory for unusually deep trees. A slot names a path using the text
// at pos. Check all query bytes against that text before using its record. Depths
// are relative to the last depth on a page, so shifted paths can share pages.
struct PathIndex {
    static constexpr u32 PREFIX = 65;
    static constexpr u64 MAGIC = 0x3273687461706c69ULL;
    struct Header {
        u64 id, cap, nsteps, bytes, npages;
    };
    struct Slot {
        u64 pos;
        u32 first, last;
    };
    struct Page {
        u32 offset;
        uint16_t size, end;
    };
    const Page* pages = nullptr;
    u64 npages = 0;
    struct Step {
        uint16_t depth, count;
        u32 record;
    };
    static_assert(sizeof(Slot) == 16 && sizeof(Step) == 8 && sizeof(Page) == 8);
    Region data;
    const Slot* table = nullptr;
    const Step* steps = nullptr;
    u64 cap = 0, n = 0, bytes = 0;
    void open(const std::string& dir, bool ram, const EvHeader& events) {
        const auto file = dir + "/paths.bin";
        if (access(file.c_str(), F_OK)) {
            if (errno == ENOENT)
                return;  // an optional accelerator
            throw std::runtime_error("cannot open " + file);
        }
        data.open_whole(file, ram);
        if (data.n < sizeof(Header))
            throw std::runtime_error("short path directory");
        const auto& h = *(const Header*)data.p;
        if (h.id != MAGIC || h.cap > 8000001 || !h.cap || h.nsteps > UINT32_MAX || h.npages > UINT32_MAX ||
            data.n != sizeof(Header) + 16 * h.cap + 8 * h.nsteps + 8 * h.npages)
            throw std::runtime_error("invalid path directory");
        cap = h.cap;
        n = h.nsteps;
        bytes = h.bytes;
        table = (const Slot*)(&h + 1);
        npages = h.npages;
        pages = (const Page*)(table + cap);
        steps = (const Step*)(pages + npages);
        // The extra directory is optional but must never point beyond the event files.
        const auto invalid = [&]() {
            throw std::runtime_error("invalid prefix directory: " + file);
        };
        if (!n || !npages || events.full_shift >= 32 || events.full_at > events.full_bytes)
            invalid();
        for (u64 i = 0; i < cap; ++i) {
            const auto& x = table[i];
            if (!x.last)
                continue;
            if (x.last > npages || x.first >= x.last || x.pos >= bytes)
                invalid();
            u32 depth = PREFIX - 1;
            for (u32 j = x.first; j < x.last; ++j) {
                const auto& page = pages[j];
                if (!page.size || page.size > 64 || (u64)page.offset + page.size > n || page.end > HT_MAXD ||
                    page.end > bytes - x.pos)
                    invalid();
                for (u32 k = 0; k < page.size; ++k) {
                    const auto& step = steps[page.offset + k];
                    if (depth + step.depth >= page.end)
                        invalid();
                    depth = page.end - step.depth;
                }
                if (depth != page.end)
                    invalid();
            }
        }
        for (u64 i = 0; i < n; ++i) {
            const u32 r = steps[i].record;
            constexpr u32 FULL = 1u << 31;
            if (r & FULL) {
                const u64 offset = (u64)(r & ~FULL) << events.full_shift;
                if (offset + sizeof(EvRec) > events.full_bytes - events.full_at)
                    invalid();
            } else if (r >= events.records)
                invalid();
        }
    }
    template <class Eq> bool find(const u8* q, u64 len, u64& count, u32& record, Eq equal) const {
        if (!cap || len < PREFIX || len > HT_MAXD)
            return false;
        u64 slot = reduce(ht_hash(q, PREFIX), cap);
        for (u64 j = 0; j < cap; j++, slot = slot + 1 == cap ? 0 : slot + 1) {
            const Slot x = table[slot];
            if (!x.last)
                break;
            if (x.last > npages || x.first >= x.last)
                throw std::runtime_error("invalid path range");
            if (len > pages[x.last - 1].end || x.pos > bytes || len > bytes - x.pos || !equal(x.pos))
                continue;
            const auto* p =
                std::lower_bound(pages + x.first, pages + x.last, len, [](const Page& a, u64 v) { return a.end < v; });
            if (p == pages + x.last || (u64)p->offset + p->size > n)
                throw std::runtime_error("bad prefix page");
            const auto* start = steps + p->offset;
            const auto it = std::lower_bound(start, start + p->size, p->end - len,
                                             [](const Step& a, u64 v) { return a.depth > v; });
            if (it == start + p->size || !it->count)
                return false;
            count = it->count;
            record = it->record;
            return true;
        }
        return false;
    }
};

struct HeavyTree {
    PathIndex deep;
    static constexpr uint32_t FULL = 1u << 31;  // of a record's number: it is in counts.bin
    Region file, events_file, full_file;
    const HtHeader* header = nullptr;
    const HtSlot* slots = nullptr;
    const uint32_t* record_of = nullptr;  // of every slot
    const EvRec* records = nullptr;
    const u8* full = nullptr;  // the records of counts.bin
    u64 shift = 0;

    void open(const std::string& dir, bool ram) {
        if (access((dir + "/ht.bin").c_str(), F_OK) != 0)
            return;
        file.open_file(dir + "/ht.bin", ram);
        header = (const HtHeader*)file.held(0, sizeof(HtHeader));
        if (header->magic != HT_MAGIC)
            throw std::runtime_error(Region::unfit(dir + "/ht.bin"));
        slots = (const HtSlot*)(file.p + sizeof(HtHeader));
        if (access((dir + "/ev.bin").c_str(), F_OK) != 0)
            return;
        events_file.open_file(dir + "/ev.bin", ram);
        const EvHeader* eh = (const EvHeader*)events_file.p;
        if (eh->magic != EV_MAGIC || eh->nslots != header->nslots || eh->nnodes != header->nnodes)
            throw std::runtime_error("ev.bin does not belong to ht.bin " + dir +
                                     ": an index of another version of ilogs is to be built again (add.py)");
        record_of = (const uint32_t*)(events_file.p + sizeof(EvHeader));
        records = (const EvRec*)(record_of + (eh->nslots + 1) / 2 * 2);
        deep.open(dir, ram, *eh);
        if (!eh->full_bytes)
            return;
        if (access((dir + "/counts.bin").c_str(), F_OK) != 0)
            throw std::runtime_error("ev.bin needs counts.bin " + dir);
        full_file.open_file(dir + "/counts.bin", ram);
        if (full_file.n != eh->full_bytes)
            throw std::runtime_error("counts.bin does not belong to ev.bin " + dir);
        full = full_file.p + eh->full_at;
        shift = eh->full_shift;
    }
    explicit operator bool() const { return header; }
    // header->any_size = 1: table of any size (slot from the high bits of the hash, fingerprint from the low 30)
    inline u64 slot_of(u64 h) const { return header->any_size ? reduce(h, header->nslots) : h & (header->nslots - 1); }
    inline u64 fingerprint(u64 h) const { return header->any_size ? h & ((1ULL << 30) - 1) : h >> 34; }
    // the slot of a key with this hash, or null. The caller compares the text: fingerprints can collide
    inline const HtSlot* probe(u64 h) const {
        const u64 fp = fingerprint(h), ns = header->nslots;
        for (u64 x = slot_of(h);; x = x + 1 == ns ? 0 : x + 1) {
            also_read(slots + x);
            if (!slots[x].a)
                return nullptr;
            if (slots[x].a >> 34 == fp)
                return &slots[x];
        }
    }
    // The slot of the node that string q belongs to, its number of rows and a place of q; eq(place): q is there. Null:
    // q is not in the tree (or a hash collision): nothing known
    template <class Eq> const HtSlot* find(const u8* q, size_t m, u64& cnt, u64& pos, Eq eq) const {
        if (!header || m > header->maxd)
            return nullptr;
        // the table leaves out the strings that are listed.bin's: those of so many bytes without a separator of events
        uint32_t least = (uint32_t)std::min<u64>(header->above, m);
        for (const u8 end : {0xFF, 0xFA})
            if (const void* const x = memchr(q, end, least))
                least = (uint32_t)((const u8*)x - q);
        if (m <= least)
            return nullptr;
        u64 st[HT_MAXD / 8 + 1];  // hash states after every 8 bytes, extended as longer prefixes are asked for
        st[0] = 0x243F6A8885A308D3ULL;
        uint32_t have = 0;
        auto H = [&](uint32_t f) {
            for (; have < f / 8; have++) {
                u64 w;
                memcpy(&w, q + 8 * have, 8);
                st[have + 1] = ht_mix(st[have], w);
            }
            return ht_tail(st[f / 8], q, f);
        };
        auto check = [&](const HtSlot* z) {  // z is the locus of q?
            const uint32_t d = (z->a >> 21) & 8191, pd = (z->a >> 8) & 8191;
            if (!(pd < m && m <= d))
                return false;
            pos = z->b & ((1ULL << 36) - 1);
            if (g_on_disk && record_of)
                hint(record_of + (z - slots));
            if (!eq(pos))
                return false;
            cnt = ((z->a & 255) << 28) | (z->b >> 36);
            return true;
        };
        // on a disk: all keys that a short string may need in one round; of a longer one those that are tried first
        if (g_on_disk)
            for (uint32_t f = least + 1; f <= m; f++)
                if (m <= 16 || f % 8 == 0 || f == least + 1)
                    ask(H(f));
        // q[0, a) is a node's string, or as long as those that the table leaves out; no key found for the fattest
        // lengths above b
        uint32_t a = least, b = (uint32_t)m;
        while (a < b) {
            const uint32_t f = fattest(a, b);
            const HtSlot* z = probe(H(f));
            if (!z) {
                b = f - 1;
                continue;
            }
            const uint32_t d = (z->a >> 21) & 8191;
            if (d >= m)
                return check(z) ? z : nullptr;
            if (d < f)
                return nullptr;  // collision
            a = d;
        }
        if (a >= m)
            return nullptr;
        const HtSlot* z = probe(H(a + 1));  // the child of q[0, a) that q enters
        return z && check(z) ? z : nullptr;
    }
    // on a disk: the slot of a key, ahead of probe()
    void ask(u64 h) const { hint(slots + slot_of(h)); }
    const EvRec* at(uint32_t number) const {
        const EvRec* const r =
            number & FULL ? (const EvRec*)(full + ((u64)(number & ~FULL) << shift)) : records + number;
        hint(r);  // (many callers ask for more before they read it)
        hint((const u8*)(r + 1) - 1);
        return r;
    }
    // the events of the node of a slot, or null (no slot, or the index has no ev.bin)
    const EvRec* record(const HtSlot* z) const {
        if (!z || !record_of)
            return nullptr;
        also_read(record_of + (z - slots));
        return at(record_of[z - slots]);
    }
    // what follows a record of counts.bin, else null
    const u8* rest(const EvRec* r) const {
        if (!full || (const u8*)r < full || (const u8*)r >= full_file.p + full_file.n)
            return nullptr;
        hint(r + 1);
        hint((const u8*)(r + 1) + 1);
        return (const u8*)(r + 1);
    }
};

struct BlockNewest {
    Region file;
    const uint32_t* of64 = nullptr;    // newest document of rows [64 i, 64 i + 64)
    const uint32_t* of4096 = nullptr;  // and of rows [4096 i, 4096 i + 4096)

    void open(const std::string& dir, bool ram, u64 rows) {
        if (access((dir + "/mx.bin").c_str(), F_OK) != 0)
            return;
        file.open_file(dir + "/mx.bin", ram);
        const MxHeader* m = (const MxHeader*)file.p;
        if (m->magic != MX_MAGIC || m->n != rows)
            throw std::runtime_error(Region::unfit(dir + "/mx.bin"));
        of64 = (const uint32_t*)(file.p + sizeof(MxHeader));
        of4096 = (const uint32_t*)file.held(sizeof(MxHeader) + m->n1 * 4, m->n2 * 4);
    }
    explicit operator bool() const { return of64; }
};

}  // namespace ilogs_search
