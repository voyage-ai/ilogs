// The exact numbers of events of all frequent strings over a group of segments (totals.bin, ilogs_totals), so that a
// count asks one table instead of every segment. The strings are those with at least `rows` rows per segment on the
// average when the table was built, so all that such a string starts with are there too. They form a tree as in ht.bin
// (tree.hpp), whose node (pd, d] stands for the strings of these lengths that have the same events in every segment of
// the group. A string that is not in the table may still occur: then the segments are asked. The table needs no file of
// its segments.
//
// A record: the number of events, then per class (classes.hpp; here one numbering for the whole group) and per day
// (seconds / 86400) the difference to the last number and the number of events, each list after its length, all with 7
// bits per byte. Equal records are stored once; the slots of the tree have the place of the record where those of
// ht.bin have the number of rows. The record of the empty string holds the numbers of all events.
#pragma once
#include "query/classes.hpp"
#include "index/tree.hpp"

namespace ilogs_search {

constexpr u64 TT_MAGIC = 0x31736c61746f74ULL;  // "totals1"
struct TtHeader {
    u64 magic, rows, nseg, nclass, nextra, root, tmin, tmax;                 // root: the record of the empty string
    u64 at_seg, at_class, at_names, at_tree, at_text, at_rec, bytes, early;  // places in the file
};  // early: the table has events of the first day of 1970 that are not at 0 (no time)
// after the header: per segment its mark (segment_mark), the classes, their further tools, the names of the values of
// Counts::FIELDS (per field how many, then length and bytes of each), the tree (HtHeader, slots), texts, records

struct Totals {
    static constexpr u64 DAY = 86400;
    std::string path;
    Region r;
    const TtHeader* h = nullptr;
    const u64* seg = nullptr;
    const CtClass* cl = nullptr;
    const u32* extra = nullptr;
    std::vector<std::string> names[5];
    HeavyTree tree;

    void open(const std::string& file, bool ram) {
        path = file;
        r.open_file(file, ram);
        h = (const TtHeader*)r.p;
        if (r.n < sizeof(TtHeader) || h->magic != TT_MAGIC || h->bytes != r.n)
            throw std::runtime_error(Region::unfit(file));
        seg = (const u64*)(r.p + h->at_seg);
        cl = (const CtClass*)(r.p + h->at_class);
        extra = (const u32*)(cl + h->nclass);
        const u8* p = r.p + h->at_names;
        const auto number = [&] {
            u32 x;
            memcpy(&x, p, 4);
            p += 4;
            return x;
        };
        for (auto& v : names)
            for (u32 k = number(); k--;) {
                const u32 n = number();
                v.emplace_back((const char*)p, n);
                p += n;
            }
        tree.header = (const HtHeader*)(r.p + h->at_tree);
        tree.slots = (const HtSlot*)(tree.header + 1);
    }

    // the record of a string, or null: not known here
    const u8* find(const std::string& q) const {
        if (q.empty())
            return r.p + h->at_rec + h->root;
        u64 at, pos;
        const u8* t = r.p + h->at_text;
        const HtSlot* z = tree.find((const u8*)q.data(), q.size(), at, pos, [&](u64 p) {
            return h->at_text + p + q.size() <= h->at_rec && !memcmp(t + p, q.data(), q.size());
        });
        return z ? r.p + h->at_rec + at : nullptr;
    }
    // the seconds that the events of a day can have
    u64 day_from(u64 d) const { return std::max(h->tmin, d * DAY); }
    u64 day_to(u64 d) const { return std::min(h->tmax, d * DAY + DAY - 1); }
    static u64 events(const u8* rec) { return Counts::num(rec); }
    // on_class(class, events) and on_day(day, events) for every entry of a record
    template <class F, class G> static void each(const u8* p, F on_class, G on_day) {
        Counts::num(p);
        u32 x = 0;
        for (u64 k = Counts::num(p); k--;) {
            x += (u32)Counts::num(p);
            on_class(x, Counts::num(p));
        }
        x = 0;
        for (u64 k = Counts::num(p); k--;) {
            x += (u32)Counts::num(p);
            on_day(x, Counts::num(p));
        }
    }
    template <class F> static void each_class(const u8* p, F f) {
        Counts::num(p);
        Counts::each(p, f);
    }
};

// A number for the events of a segment and their fields: a table is only used for the segments it was built from
static inline u64 segment_mark(const Shard& s, const Cols& C) {
    u64 x = ht_mix(s.h.n, s.h.ndocs);
    for (u64 c : s.h.C)
        x = ht_mix(x, c);
    for (auto* f : Counts::FIELDS) {
        const auto i = C.c.find(f);
        if (i == C.c.end())
            continue;
        for (size_t k = 0; k < i->second.values.size(); k++)
            x = ht_mix(ht_mix(x, i->second.count[k]), i->second.values[k].size());
    }
    const auto z = C.zone.find("time");
    if (z != C.zone.end())
        for (size_t b = 0; b < z->second.size(); b++)
            x = ht_mix(ht_mix(x, z->second[b].first), z->second[b].second);
    return x;
}

}  // namespace ilogs_search
