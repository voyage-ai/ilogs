// What a ranking by words has to know about every segment before it opens one (ranks.bin; ilogs_words writes that of a
// segment, ilogs_ranks puts those of many into one file): for every word and pair of words.hpp the number of its events
// in each segment and the largest factors there. One lookup then gives the numbers of events over all segments, and
// the highest score that each segment can reach. Every word and pair of the segments is there: one that is not found is
// in none of them.
//
// Layout: RanksHeader, RankedSegment per segment; `starts`: where the words with the same first `bits` bits of their
// hash start in `words`; there, ascending by hash:
//   the low `rest` bytes of the hash
//   one segment: the entry. Several: a byte with the length of the entries, then they; LONG: 6 bytes with their place
//   in `lists` and 4 with their length
//   an entry: how many segments after the one before (not with one segment), events as a varint, largest factor; from
//   PARTED events on 64 bits: the parts of the segment with events of it (PARTS, of equal numbers of events), and the
//   largest factor in each of these. Events = 0: a pair in too many events to be stored, the segment has to be asked
#pragma once
#include "core/files.hpp"
#include "core/switches.hpp"
#include "index/tree.hpp"
#include <cstring>

namespace ilogs_search {

struct RanksHeader {
    static constexpr u64 MAGIC = 0x31736b6e61726c69ULL;
    u64 magic = MAGIC, segments = 1, keys = 0, bits = 1, rest = 8, starts = 0, words = 0, lists = 0, bytes = 0,
        unused[7] = {};
};
struct RankedSegment {
    u64 text = 0, events = 0, id = 0;  // id: of its words
};
struct Ranked {  // a word in a segment
    u32 segment = 0, events = 0, most = 0;
    u64 parts = 0;             // 0: only `most` is known
    const u8* each = nullptr;  // the largest factor in each of the parts
};

struct Ranks {
    static constexpr u32 PARTS = 64, PARTED = 8;
    static constexpr u8 LONG = 255;
    static constexpr size_t SHORT = 64;  // bytes of entries that stay with the hash
    Region file;
    const RanksHeader* h = nullptr;
    const RankedSegment* seg = nullptr;
    const u64* starts = nullptr;
    const u8 *words = nullptr, *lists = nullptr;
    std::string path;

    static u64 bits_for(u64 keys) {  // about 12 words for each start
        u64 b = 12;
        while (b < 32 && (12ULL << b) < keys)
            b++;
        return b;
    }
    static u32 part(u64 event, u64 events) { return (u32)(event * PARTS / events); }

    bool open(const std::string& p, bool ram) {
        if (access(p.c_str(), F_OK) != 0)
            return false;
        path = p;
        file.open_file(p, ram);
        const RanksHeader* x = (const RanksHeader*)file.p;
        if (file.n < sizeof *x || x->magic != RanksHeader::MAGIC || file.n != x->bytes)
            return false;
        h = x;
        seg = (const RankedSegment*)(x + 1);
        starts = (const u64*)(file.p + h->starts);
        words = file.p + h->words;
        lists = file.p + h->lists;
        return true;
    }
    static void put_number(std::vector<u8>& o, u64 x) {
        for (; x > 127; x >>= 7)
            o.push_back((u8)(x | 128));
        o.push_back((u8)x);
    }
    static u64 number(const u8*& p) {
        u64 x = *p & 127;
        for (int s = 7; *p++ & 128; s += 7)
            x |= (u64)(*p & 127) << s;
        return x;
    }
    // an entry without its segment. each: the largest factors of all PARTS
    static void put(std::vector<u8>& o, u64 events, u8 most, const u8* each) {
        put_number(o, events);
        o.push_back(most);
        if (events < PARTED)
            return;
        u64 m = 0;
        for (u32 i = 0; i < PARTS; i++)
            m |= (u64)(each[i] != 0) << i;
        o.insert(o.end(), (const u8*)&m, (const u8*)&m + 8);
        for (u32 i = 0; i < PARTS; i++)
            if (each[i])
                o.push_back(each[i]);
    }
    static const u8* read(const u8* p, Ranked& x) {
        x.events = (u32)number(p);
        x.most = *p++;
        x.parts = 0;
        if (x.events >= PARTED) {
            memcpy(&x.parts, p, 8);
            x.each = p += 8;
            p += __builtin_popcountll(x.parts);
        }
        return p;
    }

    // The entries of a word
    struct List {
        const u8 *p = nullptr, *e = nullptr;
        bool one = false;  // of a file with one segment
        u32 last = 0;
        bool next(Ranked& x) {
            if (p >= e)
                return false;
            x.segment = one ? 0 : last += (u32)number(p);
            p = read(p, x);
            return true;
        }
    };
    // goes through the words from p to e: f(hash, entries); it returns whether to go on. start: the first bits
    template <class F> void each(u64 start, const u8* p, const u8* e, F f) const {
        const u64 low = h->rest == 8 ? ~0ULL : (1ULL << 8 * h->rest) - 1;
        const u64 high = start << (64 - h->bits), mask = low & (~0ULL >> h->bits);
        while (p < e) {
            u64 x;
            memcpy(&x, p, 8);
            p += h->rest;
            List l;
            l.one = h->segments == 1;
            l.p = p;
            if (l.one) {
                Ranked y;
                p = read(p, y);
                l.e = p;
            } else if (*p == LONG) {
                u64 at = 0;
                u32 n;
                memcpy(&at, p + 1, 6);
                memcpy(&n, p + 7, 4);
                p += 11;
                l.p = lists + at;
                l.e = l.p + n;
            } else {
                l.p = p + 1;
                p = l.e = l.p + *p;
            }
            if (!f(high | (x & mask), l))
                return;
        }
    }
    // step 0 and 1: asks for the memory that find reads
    void ahead(u64 q, int step) const {
        const u64* g = &starts[q >> (64 - h->bits)];
        if (!step)
            hint(g);
        else {
            hint(words + *g);
            hint(words + *g + 64);
        }
    }
    List find(u64 q) const {
        const u64 g = q >> (64 - h->bits);
        List o;
        each(g, words + starts[g], words + starts[g + 1], [&](u64 x, const List& l) {
            if (x == q)
                o = l;
            return x < q;
        });
        if (o.p) {
            hint(o.p);
            hint_pages(o.p, o.e - o.p);
        }
        return o;
    }
};

}  // namespace ilogs_search
