// counts.bin (query/record.hpp) from the records that the pass over the rows made
#pragma once
#include "row_pass.hpp"

namespace ilogs_search {

// The records as they are stored: equal ones once, each at a multiple of 1 << shift so that 31 bits address it, and
// over the border of a page only if it is longer than one.
struct Packed {
    std::vector<u8> data;
    std::vector<u32> number;  // per string, see HeavyTree::at
    u64 shift = 0, records = 0;
};

static Packed pack_records(std::vector<RecordWriter>& from, size_t m) {
    constexpr u64 PAGE = 4096;
    typedef RecordWriter::Rec Rec;
    std::vector<Rec> all;
    for (auto& x : from) {
        all.insert(all.end(), x.recs.begin(), x.recs.end());
        std::vector<Rec>().swap(x.recs);
    }
    if (all.size() != m)
        throw std::runtime_error(std::to_string(all.size()) + " records for " + std::to_string(m) + " strings");
    __gnu_parallel::sort(all.begin(), all.end(), [](const Rec& a, const Rec& b) {
        return a.h != b.h ? a.h < b.h : a.h2 != b.h2 ? a.h2 < b.h2 : a.string < b.string;
    });
    std::vector<u8> fresh(m);
    u64 bad = 0;
#pragma omp parallel for schedule(static) reduction(+ : bad)
    for (u64 i = 0; i < m; i++) {
        const Rec &a = all[i], &b = all[i ? i - 1 : 0];
        fresh[i] = !i || a.h != b.h || a.h2 != b.h2 || a.n != b.n || memcmp(a.at, b.at, a.n);
        if (fresh[i]) {
            u64 events = 0;
            Counts::each(Counts::classes_of(a.at + sizeof(EvRec)), [&](u32, u64 k) { events += k; });
            bad += events != ((const EvRec*)a.at)->docs;
        }
    }
    if (bad)
        throw std::runtime_error(std::to_string(bad) + " records do not add up");
    Packed out;
    std::vector<u64> to(m);
    u64 end;
    for (out.shift = 2;; out.shift++) {
        const u64 step = 1ULL << out.shift;
        end = 0;
        // the pages that still have room: a record goes to the fullest one that it fits into
        struct Page {
            u64 at, room;
        } open[16] = {};
        for (u64 i = 0; i < m; i++) {
            if (!fresh[i]) {
                to[i] = to[i - 1];
                continue;
            }
            const u64 n = (all[i].n + step - 1) / step * step;
            Page *best = nullptr, *least = open;
            for (auto& x : open) {
                if (x.room >= n && (!best || x.room < best->room))
                    best = &x;
                if (x.room < least->room)
                    least = &x;
            }
            if (!best) {
                const u64 pages = (n + PAGE - 1) / PAGE;
                to[i] = end;
                if (const u64 room = pages * PAGE - n; room > least->room)
                    *least = {end + n, room};
                end += pages * PAGE;
                continue;
            }
            to[i] = best->at;
            best->at += n;
            best->room -= n;
        }
        if (end >> out.shift < HeavyTree::FULL - 1)
            break;
    }
    out.number.resize(m);
    out.data.assign(end, 0);
    u64 records = 0;
#pragma omp parallel for schedule(static) reduction(+ : records)
    for (u64 i = 0; i < m; i++) {
        out.number[all[i].string] = HeavyTree::FULL | (u32)(to[i] >> out.shift);
        if (fresh[i])
            memcpy(&out.data[to[i]], all[i].at, all[i].n);
        records += fresh[i];
    }
    out.records = records;
    return out;
}

// counts.bin: header, classes, common values, events per class, records
static CtHeader write_counts(const std::string& out, const Shard& s, u64 min_rows, u64 full_docs,
                             const Classes& classes, const std::vector<CtValue>& values, const Packed& packed) {
    const u32 nc = (u32)classes.list.size();
    CtHeader h{};
    h.magic = CT_MAGIC;
    h.n = s.h.n;
    h.ndocs = s.h.ndocs;
    h.rows = min_rows;
    h.full = full_docs;
    h.nclass = nc;
    h.nextra = classes.extra.size();
    h.nvalue = values.size();
    h.shift = packed.shift;
    const u64 at_extra = sizeof h + nc * sizeof(CtClass), at_values = at_extra + classes.extra.size() * 4;
    h.at_total = (at_values + values.size() * sizeof(CtValue) + 63) / 64 * 64;
    h.at_data = (h.at_total + nc * 8 + 4095) / 4096 * 4096;
    h.bytes = h.at_data + packed.data.size();
    FilePieces to(out, h.bytes);
    to.put(classes.list.data(), nc * sizeof(CtClass), sizeof h);
    to.put(classes.extra.data(), classes.extra.size() * 4, at_extra);
    to.put(values.data(), values.size() * sizeof(CtValue), at_values);
    to.put(classes.events.data(), nc * 8, h.at_total);
    to.put(packed.data.data(), packed.data.size(), h.at_data);
    to.put(&h, sizeof h, 0);
    to.close();
    return h;
}

}  // namespace ilogs_search
