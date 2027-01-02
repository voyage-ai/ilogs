// The tree of common strings (ht.bin, ilogs_heavy) with the events of its nodes (ev.bin), and the newest event of
// every block of rows (mx.bin).
#pragma once
#include <unistd.h>
#include "core/files.hpp"

namespace ilogs_search {

// ht.bin: every suffix-tree internal node with at least T rows (every string with >= T
// occurrences has exactly one such node as its locus) that is longer than the strings of listed.bin (listed.hpp, up to
// `above` bytes), found by hashing prefixes of the pattern. A node N spans the
// lengths (pd, d]: strings of those lengths that are prefixes of N's string occur exactly cnt times. Its slot is found
// by the prefix of the 2-fattest length in its span. The prefix of length pd + 1, if that is another one, is a key of
// a second table (HtChild), which only says which slot.
// HtSlim stores the per-segment table. The cross-segment totals file
// still keeps unpacked HtSlots, also used during lookup here.
constexpr u64 HT_MAGIC = 0x4565657274687366ULL;  // "fshtreeE"
struct HtHeader {
    u64 magic = HT_MAGIC, nslots = 0, nnodes = 0, T = 0, maxd = 0, any_size = 0, above = 0, pad = 0;
    u64 children = 0, unused = 0;  // slots of the second table, which comes last
};
struct HtSlot {
    u64 a, b;
};
// A twelve-byte slot retains the text position and the exact depth
// interval. It stores the count up to 65,535, with a full slot in a
// side array for higher counts. HtHeader::pad counts the side slots.
// ctrl = tag (16), home reach (3), 1 (1), depth minus one (12).
// hi:lo = parent depth after listing (12), count (16), text position (36).
// A zero count in an occupied slot uses the position as a side-array index.
struct HtSlim {
    u32 ctrl, lo, hi;
    static u32 tag(u64 h) { return (u16)h; }
    // Home slots remember the longest probe from them, rounded up to
    // 1, 2, 4, 8, 16, 32 or unrestricted. A displaced key can occupy
    // a slot with no keys of its own, in which case a miss costs one load.
    static u32 reach(u32 word) { return (word >> 13) & 7; }
    static u32 distance(u64 d) { return d ? std::min<u32>(7, 65 - __builtin_clzll(d)) : 1; }
};
static_assert(sizeof(HtSlim) == 12);
// Five bytes of the second table: the number of a slot of the first plus one (30 bits; 0: empty), 10 bits of the hash.
// A key goes to the first empty place from its own on. Three of four are used, so that a search ends after a few
struct HtChild {
    static constexpr u32 BYTES = 5, AT = 30;
    static constexpr u64 MOST = (1ULL << AT) - 1;
    static u64 tag(u64 h) { return (h >> 20 & 1023) << AT; }
    static u64 get(const u8* p) {
        u32 x;
        memcpy(&x, p, 4);
        return x | (u64)p[4] << 32;
    }
};
// mx.bin stores upper bounds for the newest event of every 64 and 4096 rows.
// A code is a rounded-down distance from the end, so a smaller code means a
// newer event. A bound may prune a block, but only the unrounded tail may
// contribute an event before we read the block.
constexpr u64 MX_MAGIC = 0x35786d636f647366ULL;
using MxCode = uint16_t;
struct MxHeader {
    u64 magic = MX_MAGIC, n = 0, n1 = 0, n2 = 0;
    u32 last = 0, width = sizeof(MxCode);
    u64 second() const { return sizeof(MxHeader) + (n1 * sizeof(MxCode) + 3) / 4 * 4; }
};

struct MxValues {
    static constexpr u32 bits = 8 * sizeof(MxCode) - 5;
    const MxCode* p = nullptr;
    u32 last = 0;
    explicit operator bool() const { return p != nullptr; }
    const MxCode* operator+(u64 i) const { return p + i; }
    // Keep the highest bits+1 bits. Store the shift in the exponent field,
    // reusing the leading one for all distances with a positive shift.
    MxCode code(u32 id) const {
        const u32 distance = last - id;
        const u32 top = 31 - __builtin_clz(distance | 1);
        const u32 shift = top > bits ? top - bits : 0;
        return (MxCode)((distance >> shift) + (shift << bits));
    }
    u32 bound(MxCode x) const {
        const u32 e = x >> bits, shift = e - (e > 0);
        return last - (((u32)x - (shift << bits)) << shift);
    }
    u32 operator[](u64 i) const { return bound(p[i]); }
    // A decoded value in this tail has exactly one possible original.
    u32 certain_begin() const {
        constexpr u32 width = (2u << bits) - 1;
        return last <= width ? 0 : last - width;
    }
    __m512i get(u64 i) const {
        const auto x = sizeof(MxCode) == 1 ? _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(p + i)))
                                           : _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(p + i)));
        const auto e = _mm512_srli_epi32(x, bits);
        const auto shift = _mm512_sub_epi32(_mm512_max_epu32(e, _mm512_set1_epi32(1)), _mm512_set1_epi32(1));
        const auto y = _mm512_sub_epi32(x, _mm512_slli_epi32(shift, bits));
        return _mm512_sub_epi32(_mm512_set1_epi32(last), _mm512_sllv_epi32(y, shift));
    }
};
// ev.bin: header, one u32 reference per ht.bin slot, zero to align
// to eight bytes, packed records, eight guard bytes. FULL references
// still refer into counts.bin. Other references, including those in
// listed.bin and paths.bin, are scaled offsets in the packed pool.
// EvHeader::records counts units. pad stores the true record count
// in the high 32 bits, the scale exponent in the low 32.
// An unpacked record contains the numbers of distinct documents and
// distinct groups (sessions) of the rows of a node, and its newest documents, newest first (0xFFFFFFFF: fewer than 10).
// Those of the nodes with many rows are in counts.bin, with more behind each (query/record.hpp)
struct EvRec {
    uint32_t docs, groups, top[10];
};
// Event addresses use the smallest unit that fits the non-FULL half
// of a u32. The first two bytes give the record length and the upper
// gap control bits. A 50-byte record keeps the 48 raw bytes after it.
// A compact record uses ten header bytes for its length (6 bits),
// nine gap widths (18), document and group counts (12 each), and
// the first top id (32). A gap stores preceding id - next id - 1.
struct EvGroup {
    static u32 encode(const EvRec& r, u8* out) {
        const auto plain = [&]() {
            out[0] = 0;
            out[1] = 50 << 2;
            memcpy(out + 2, &r, sizeof(r));
            return 50u;
        };
        if (!r.docs || r.docs > 4095 || r.groups > 4095 || r.top[0] == ~0u)
            return plain();
        const u32 n = std::min<u32>(r.docs, 10);
        for (u32 i = n; i < 10; i++)
            if (r.top[i] != ~0u)
                return plain();
        u32 size = 10, ctrl = 0;
        for (u32 i = 1; i < n; i++) {
            if (r.top[i] >= r.top[i - 1])
                return plain();
            const u32 gap = r.top[i - 1] - r.top[i] - 1;
            const u32 s = (31 - __builtin_clz(gap | 1)) / 8;
            ctrl |= s << (2 * (i - 1));
            memcpy(out + size, &gap, 4);
            size += s + 1;
        }
        const u32 meta = r.docs | (r.groups << 12) | ((ctrl & 255) << 24);
        const u16 rest = (ctrl >> 8) | (size << 10);
        memcpy(out, &rest, 2);
        memcpy(out + 2, &meta, 4);
        memcpy(out + 6, r.top, 4);
        return size;
    }
    static void decode(const u8* data, u32 size, EvRec& r) {
        if (size == 50) {
            memcpy(&r, data + 2, sizeof(r));
            return;
        }
        if (size < 10 || size > 46)
            throw std::runtime_error("invalid event-record size");
        u32 meta;
        u16 more;
        memcpy(&meta, data + 2, 4);
        memcpy(&more, data, 2);
        more &= 1023;
        r.docs = meta & 4095;
        r.groups = (meta >> 12) & 4095;
        memcpy(r.top, data + 6, 4);
        u32 ctrl = (meta >> 24) | ((u32)more << 8);
        const u32 n = std::min<u32>(10, r.docs);
        if (!n)
            throw std::runtime_error("empty compact event record");
        const u32 used = _bzhi_u32(ctrl, 2 * (n - 1));
        const u32 need = 10 + n - 1 + __builtin_popcount(used & 0x15555) + 2 * __builtin_popcount(used & 0x2AAAA);
        if (size != need)
            throw std::runtime_error("invalid event widths");
        const u8* p = data + 10;
        for (u32 j = 1; j < n; j++) {
            u32 v;
            memcpy(&v, p, 4);
            const u32 bytes = (ctrl & 3) + 1;
            r.top[j] = r.top[j - 1] - 1 - _bzhi_u32(v, 8 * bytes);
            p += bytes;
            ctrl >>= 2;
        }
        for (u32 i = n; i < 10; i++)
            r.top[i] = ~0u;
    }
};
static_assert(sizeof(EvRec) == 48);
constexpr u64 EV_MAGIC = 0x44767365766e6573ULL;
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
    // Keep the decoded value and the slot index together. Only the
    // latter can be used to address the event directory.
    struct Hit {
        HtSlot node{};
        u64 index = ~0ULL;
        Hit(std::nullptr_t = nullptr) {}
        Hit(HtSlot z, u64 i) : node(z), index(i) {}
        explicit operator bool() const { return index != ~0ULL; }
        const HtSlot* operator->() const { return &node; }
    };
    const HtSlim* slim = nullptr;
    const u8* large = nullptr;
    Hit get(u64 i) const {
        const auto* p = slim + i;
        also_read(p);
        if (!p->ctrl)
            return nullptr;
        also_read((const u8*)(p + 1) - 1);
        const u64 b = p->lo | ((u64)p->hi << 32), n = (b >> 36) & 65535;
        if (!n) {
            const u64 link = b & ((1ULL << 36) - 1);
            if (link >= header->pad)
                throw std::runtime_error("invalid ht.bin item");
            const u8* at = large + link * sizeof(HtSlot);
            HtSlot out;
            also_read(at);
            also_read(at + sizeof(out) - 1);
            memcpy(&out, at, sizeof(out));
            return {out, i};
        }
        const u64 d = (p->ctrl & 4095) + 1, pd = b >> 52;
        return {{((u64)(p->ctrl >> 16) << 34) | (d << 21) | (pd << 8), b & ((1ULL << 52) - 1)}, i};
    }
    Hit compact_probe(u64 h) const {
        const u32 fp = HtSlim::tag(h);
        const u64 ns = header->nslots;
        u64 x = slot_of(h);
        also_read(slim + x);
        const u32 first = slim[x].ctrl;
        const u32 code = HtSlim::reach(first);
        if (!code)
            return nullptr;
        if ((first >> 16) == fp)
            return get(x);
        const u64 limit = code == 7 ? ns : 1u << (code - 1);
        for (u64 i = 1; i < limit; i++) {
            x = x + 1 == ns ? 0 : x + 1;
            also_read(slim + x);
            const u32 word = slim[x].ctrl;
            if (!word)
                return nullptr;
            if ((word >> 16) == fp)
                return get(x);
        }
        return nullptr;
    }
    const u8* child = nullptr;  // the second table
    const u8* child_of(u64 h) const { return child + reduce(h, header->children) * HtChild::BYTES; }
    // The slot of the node whose prefix of length pd + 1 = f has this hash, or null: also if that is its prefix of the
    // 2-fattest length, which the caller has asked for
    Hit probe_child(u64 h, u32 f) const {
        if (!slim)
            return probe(h);
        if (header->children) {
            const u8 *p = child_of(h), *const end = child + header->children * HtChild::BYTES;
            for (;; p = p + HtChild::BYTES == end ? child : p + HtChild::BYTES) {
                also_read(p);
                also_read(p + HtChild::BYTES - 1);
                const u64 x = HtChild::get(p), at = x & HtChild::MOST;
                if (!at)
                    break;
                if (at > header->nslots)
                    throw std::runtime_error("invalid ht.bin item");
                if (x - at == HtChild::tag(h)) {
                    if (g_on_disk)
                        hint(slim + at - 1);
                    const Hit z = get(at - 1);
                    if (z && ((z->a >> 8) & 8191) + 1 == f)
                        return z;
                }
            }
        }
        return nullptr;
    }
    static constexpr uint32_t FULL = 1u << 31;  // of a record's number: it is in counts.bin
    Region file, events_file, full_file;
    const HtHeader* header = nullptr;
    const HtSlot* slots = nullptr;
    const uint32_t* record_of = nullptr;  // of every slot
    u32 record_shift = 0;
    const u8* records = nullptr;
    u64 record_bytes = 0, record_count = 0;
    const u8* full = nullptr;  // the records of counts.bin
    u64 shift = 0;

    void open(const std::string& dir, bool ram) {
        if (access((dir + "/ht.bin").c_str(), F_OK) != 0)
            return;
        file.open_file(dir + "/ht.bin", ram);
        header = (const HtHeader*)file.held(0, sizeof(HtHeader));
        if (header->magic != HT_MAGIC)
            throw std::runtime_error(Region::unfit(dir + "/ht.bin"));
        if (!header->nslots || header->nslots > (1ULL << 42) || header->pad > header->nslots || !header->any_size ||
            header->maxd > HT_MAXD)
            throw std::runtime_error("invalid ht.bin sizes");
        const u64 used = sizeof(HtHeader) + header->nslots * sizeof(HtSlim);
        const u64 side = used + header->pad * sizeof(HtSlot);
        if (file.n != side + header->children * HtChild::BYTES)
            throw std::runtime_error("invalid ht.bin layout");
        slim = (const HtSlim*)(file.p + sizeof(HtHeader));
        large = file.p + used;
        child = file.p + side;
        if (access((dir + "/ev.bin").c_str(), F_OK) != 0)
            return;
        events_file.open_file(dir + "/ev.bin", ram);
        const EvHeader* eh = (const EvHeader*)events_file.held(0, sizeof(EvHeader));
        if (eh->magic != EV_MAGIC || eh->nslots != header->nslots || eh->nnodes != header->nnodes)
            throw std::runtime_error("ev.bin does not belong to ht.bin " + dir +
                                     ": an index of another version of ilogs is to be built again (add.py)");
        record_of = (const uint32_t*)(events_file.p + sizeof(EvHeader));
        record_shift = (u32)eh->pad;
        const u64 data_at = sizeof(EvHeader) + (eh->nslots + 1) / 2 * 8;
        if (eh->records >= FULL || record_shift > 6 || events_file.n != data_at + (eh->records << record_shift) + 8)
            throw std::runtime_error("invalid packed event pool");
        records = events_file.p + data_at;
        record_bytes = eh->records << record_shift;
        record_count = eh->records;
        deep.open(dir, ram, *eh);
        if (!eh->full_bytes)
            return;
        if (access((dir + "/counts.bin").c_str(), F_OK) != 0)
            throw std::runtime_error("ev.bin needs counts.bin " + dir);
        full_file.open_file(dir + "/counts.bin", ram);
        if (full_file.n != eh->full_bytes || eh->full_at > eh->full_bytes || eh->full_shift >= 32)
            throw std::runtime_error("counts.bin does not belong to ev.bin " + dir);
        full = full_file.p + eh->full_at;
        shift = eh->full_shift;
    }
    explicit operator bool() const { return header; }
    // The totals table still uses a 30-bit fingerprint and uncompressed slots.
    inline u64 slot_of(u64 h) const { return header->any_size ? reduce(h, header->nslots) : h & (header->nslots - 1); }
    inline u64 fingerprint(u64 h) const { return header->any_size ? h & ((1ULL << 30) - 1) : h >> 34; }
    // the slot of a key with this hash, or null. The caller compares the text: fingerprints can collide
    inline Hit probe(u64 h) const {
        if (slim)
            return compact_probe(h);
        const u64 fp = fingerprint(h), ns = header->nslots;
        for (u64 x = slot_of(h);; x = x + 1 == ns ? 0 : x + 1) {
            also_read(slots + x);
            if (!slots[x].a)
                return nullptr;
            if (slots[x].a >> 34 == fp)
                return {slots[x], x};
        }
    }
    // The slot of the node that string q belongs to, its number of rows and a place of q; eq(place): q is there. Null:
    // q is not in the tree (or a hash collision): nothing known
    template <class Eq> Hit find(const u8* q, size_t m, u64& cnt, u64& pos, Eq eq) const {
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
        auto check = [&](const Hit& z) {  // z is the locus of q?
            const uint32_t d = (z->a >> 21) & 8191, pd = (z->a >> 8) & 8191;
            if (!(pd < m && m <= d))
                return false;
            pos = z->b & ((1ULL << 36) - 1);
            if (g_on_disk && record_of)
                hint(record_of + z.index);
            if (!eq(pos))
                return false;
            cnt = ((z->a & 255) << 28) | (z->b >> 36);
            return true;
        };
        // on a disk: all keys that a short string may need in one round; of a longer one those that are tried first
        if (g_on_disk)
            for (uint32_t f = least + 1; f <= m; f++)
                if (m <= 16 || f % 8 == 0 || f == least + 1)
                    ask(H(f), f == least + 1);
        // q[0, a) is a node's string, or as long as those that the table leaves out; no key found for the fattest
        // lengths above b
        uint32_t a = least, b = (uint32_t)m;
        while (a < b) {
            const uint32_t f = fattest(a, b);
            const Hit z = probe(H(f));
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
        const Hit z = probe_child(H(a + 1), a + 1);  // the child of q[0, a) that q enters
        return z && check(z) ? z : nullptr;
    }
    // on a disk: the slot of a key, ahead of probe()
    void ask(u64 h, bool first = false) const {
        if (first && slim && header->children)
            hint(child_of(h));
        if (slim)
            hint(slim + slot_of(h));
        else
            hint(slots + slot_of(h));
    }
    // Only counts.bin has class lists immediately following the
    // event header. A caller asking just for that list skips unpacking.
    const EvRec* direct(u32 number) const {
        if (!(number & FULL))
            return nullptr;
        const auto* r = (const EvRec*)(full + ((u64)(number & ~FULL) << shift));
        hint(r);
        hint((const u8*)(r + 1) - 1);
        return r;
    }
    void ask_record(u32 number) const {
        if (number & FULL) {
            direct(number);
            return;
        }
        if (number >= record_count)
            throw std::runtime_error("invalid event number");
        hint(records + ((u64)number << record_shift));
    }
    // The caller owns the decoded short record, so this is reentrant
    // even when one query needs several records at once.
    const EvRec* at(u32 number, EvRec& local) const {
        if (number & FULL)
            return direct(number);
        if (number >= record_count)
            throw std::runtime_error("invalid event number");
        const u64 p = (u64)number << record_shift;
        const auto* data = records + p;
        also_read(data + 1);
        const u32 size = data[1] >> 2;
        if (size > record_bytes - p)
            throw std::runtime_error("invalid event offset");
        hint_pages(data, size + 3);
        also_read(data);
        also_read(data + size + 2);
        EvGroup::decode(data, size, local);
        return &local;
    }
    // what follows a record of counts.bin, else null
    const u8* rest(const EvRec* r) const {
        if (!full || (uintptr_t)r < (uintptr_t)full || (uintptr_t)r >= (uintptr_t)(full_file.p + full_file.n))
            return nullptr;
        hint(r + 1);
        hint((const u8*)(r + 1) + 1);
        return (const u8*)(r + 1);
    }
};

struct BlockNewest {
    Region file;
    MxValues of64;                     // newest upper bounds per 64 rows
    const uint32_t* of4096 = nullptr;  // and of rows [4096 i, 4096 i + 4096)

    void open(const std::string& dir, bool ram, u64 rows) {
        if (access((dir + "/mx.bin").c_str(), F_OK) != 0)
            return;
        file.open_file(dir + "/mx.bin", ram);
        const MxHeader* m = (const MxHeader*)file.p;
        if (file.n < sizeof(MxHeader) || m->magic != MX_MAGIC || m->n != rows || m->width != sizeof(MxCode) ||
            m->n1 != (rows + 63) / 64 || m->n2 != (rows + 4095) / 4096 || file.n != m->second() + m->n2 * 4)
            throw std::runtime_error(Region::unfit(dir + "/mx.bin"));
        of64 = {(const MxCode*)(file.p + sizeof(MxHeader)), m->last};
        of4096 = (const uint32_t*)file.held(m->second(), m->n2 * 4);
    }
    explicit operator bool() const { return bool(of64); }
};

}  // namespace ilogs_search
