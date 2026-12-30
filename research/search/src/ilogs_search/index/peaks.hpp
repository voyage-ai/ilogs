// The best events per value of a field (peaks.bin, optional, ilogs_peaks): for every classifier and number field, the
// KEEP events with the highest values among all events and among those with each value of source, role, error, tool and
// model. Highest first, the newer of equal ones first; fewer than KEEP: these are all. The
// first one is the highest value that a search with that filter can find in the segment, so many segments are ruled
// out without opening them, and the best k of a filter are mostly read here.
//  header, ranks (names), fields (name, first row, values), where the list of (row, rank) starts (numbers of 8 bytes,
//  one more at the end), lists: value << 32 | event. Row 0: all events
#pragma once
#include <algorithm>
#include "index/fields.hpp"

namespace ilogs_search {

struct PeaksHeader {
    static constexpr u64 MAGIC = 0x31736b6165706c69ULL;
    u64 magic = MAGIC, ndocs = 0, keep = 0, ranks = 0, fields = 0, rows = 1;
};
struct PeaksName {
    char name[48];
    u64 first, values;
};
struct Peaks {
    static constexpr u64 KEEP = 64;
    struct List {
        const u64* p = nullptr;
        u64 n = 0;
        bool all = false;  // no other event has the value
        long long most() const { return n ? (long long)(p[0] >> 32) : -1; }
    };
    Region r;
    const PeaksHeader* h = nullptr;
    const u32* at = nullptr;
    const u64* lists = nullptr;
    // Has a row per value. Not sessions and the runs and agents of swarms: their events lie together in one segment
    static bool of(const Cols& C, const std::string& name, const Col& c) {
        for (auto& x : C.swarm)
            if (x->p == c.p)
                return false;
        return name != "session" && !c.values.empty() && !c.bm.empty();
    }
    static u64 names_at(const PeaksHeader& h) { return sizeof h + (h.ranks + h.fields) * sizeof(PeaksName); }
    static u64 lists_at(const PeaksHeader& h) { return names_at(h) + (h.rows * h.ranks + 2) / 2 * 8; }
    // Col::peaks of the segment: 1 + number of the rank, or the first row of the field
    void open(const std::string& dir, bool ram, Cols& C) {
        const std::string f = dir + "/peaks.bin";
        if (access(f.c_str(), F_OK) || switches().no_peaks)
            return;
        r.open_whole(f, ram);
        const PeaksHeader* x = (const PeaksHeader*)r.p;
        const PeaksName* v = (const PeaksName*)(x + 1);
        bool good = r.n >= sizeof *x && x->magic == PeaksHeader::MAGIC && x->ndocs == C.n && r.n >= lists_at(*x);
        for (u64 i = 0; good && i < x->ranks + x->fields; i++) {
            const auto c = C.c.find(v[i].name);
            good = c != C.c.end() && c->second.values.size() == v[i].values;
        }
        if (!good)
            return Region::left_aside(f);  // of other fields: as if it had not been built
        for (u64 i = 0; i < x->ranks + x->fields; i++)
            C.c.at(v[i].name).peaks = (u32)v[i].first;
        h = x;
        at = (const u32*)(r.p + names_at(*h));
        lists = (const u64*)(r.p + lists_at(*h));
    }
    // the best events of a row by this number field; none: not known
    List list(u32 row, const Col& rank) const {
        List x;
        if (!h || !rank.values.empty() || !rank.peaks)
            return x;
        const u32* a = at + row * h->ranks + rank.peaks - 1;
        x.p = lists + a[0];
        x.n = a[1] - a[0];
        x.all = x.n < h->keep;
        return x;
    }
};

}  // namespace ilogs_search
