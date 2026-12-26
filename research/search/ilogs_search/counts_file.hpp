// counts.bin (query/classes.hpp) from the lists that the pass over the rows made
#pragma once
#include "row_pass.hpp"

namespace ilogs_search {

// The lists as they are stored: equal lists once, each at a multiple of 1 << shift so that 32 bits address it.
struct Packed {
    std::vector<u8> data;
    std::vector<u32> at;  // per string: where its list starts, in units of 1 << shift
    u64 shift = 0, bytes = 0, lists = 0;
};

static Packed pack_lists(std::vector<ListWriter>& from, size_t m) {
    typedef ListWriter::Rec Rec;
    std::vector<Rec> all;
    for (auto& x : from) {
        all.insert(all.end(), x.recs.begin(), x.recs.end());
        std::vector<Rec>().swap(x.recs);
    }
    if (all.size() != m)
        throw std::runtime_error(std::to_string(all.size()) + " lists for " + std::to_string(m) + " strings");
    __gnu_parallel::sort(all.begin(), all.end(), [](const Rec& a, const Rec& b) {
        return a.h != b.h ? a.h < b.h : a.h2 != b.h2 ? a.h2 < b.h2 : a.string < b.string;
    });
    Packed out;
    u64& bytes = out.bytes;
    u64& shift = out.shift;
    const auto same = [&](const Rec& a, const Rec& b) {
        return a.h == b.h && a.h2 == b.h2 && a.n == b.n && !memcmp(a.at, b.at, a.n);
    };
    u64 raw = 0;
    for (u64 i = 0; i < m; i++)
        if (!i || !same(all[i], all[i - 1]))
            raw += all[i].n + 3;
    while ((raw + (m << shift)) >> shift >> 32)
        shift++;
    out.at.resize(m);
    std::vector<u64> to(m);
    for (u64 i = 0; i < m; i++) {
        if (i && same(all[i], all[i - 1]))
            to[i] = to[i - 1];
        else {
            bytes = (bytes + (1ULL << shift) - 1) >> shift << shift;
            to[i] = bytes;
            bytes += all[i].n;
            out.lists++;
        }
        out.at[all[i].string] = (u32)(to[i] >> shift);
    }
    out.data.assign(bytes + 64, 0);
#pragma omp parallel for schedule(static)
    for (u64 i = 0; i < m; i++)
        if (!i || to[i] != to[i - 1])
            memcpy(&out.data[to[i]], all[i].at, all[i].n);
    return out;
}

// Which slots of ht.bin have a list (a bit each, with the number of bits before every 64) and where it is.
struct SlotMarks {
    std::vector<u64> bits;
    std::vector<u32> rank, ptr;
};

// node_of: the node of every slot; rec: per node, the lists must add up to its events
static SlotMarks mark_slots(const HtSlot* slots, const std::vector<u32>& node_of, const BigArray<EvRec>& rec,
                            const Frequent& counted, const Packed& packed) {
    const u64 ns = node_of.size(), nw = ns / 64 + 1;
    std::vector<u64> is(rec.size() / 64 + 1, 0);  // which nodes have a list
    std::vector<u32> before(is.size(), 0);
    for (u32 x : counted.node)
        is[x >> 6] |= 1ULL << (x & 63);
    for (size_t i = 1; i < is.size(); i++)
        before[i] = before[i - 1] + (u32)__builtin_popcountll(is[i - 1]);
    u64 bad = 0;
#pragma omp parallel for schedule(static) reduction(+ : bad)
    for (size_t i = 0; i < counted.size(); i++) {
        u64 c = 0;
        Counts::each(&packed.data[(u64)packed.at[i] << packed.shift], [&](u32, u64 k) { c += k; });
        bad += c != rec[counted.node[i]].docs;
    }
    if (bad)
        throw std::runtime_error(std::to_string(bad) + " lists do not add up");
    SlotMarks out;
    out.bits.assign(nw, 0);
    out.rank.assign(nw, 0);
#pragma omp parallel for schedule(static)
    for (u64 w = 0; w < nw; w++)
        for (u64 i = 64 * w; i < std::min(ns, 64 * w + 64); i++)
            if (const u32 x = node_of[i]; slots[i].a && is[x >> 6] >> (x & 63) & 1)
                out.bits[w] |= 1ULL << (i & 63);
    u32 k = 0;
    for (u64 w = 0; w < nw; w++) {
        out.rank[w] = k;
        k += (u32)__builtin_popcountll(out.bits[w]);
    }
    out.ptr.resize(k);
#pragma omp parallel for schedule(static)
    for (u64 w = 0; w < nw; w++) {
        u32 at = out.rank[w];
        for (u64 z = out.bits[w]; z; z &= z - 1) {
            const u32 x = node_of[64 * w + __builtin_ctzll(z)];
            out.ptr[at++] = packed.at[before[x >> 6] + __builtin_popcountll(is[x >> 6] & ((1ULL << (x & 63)) - 1))];
        }
    }
    return out;
}

// counts.bin: header, classes, events per class, marks, lists; every part starts at a multiple of 64 bytes
static u64 write_counts(const std::string& out, const Shard& s, u64 nslots, u64 min_rows, const Classes& classes,
                        const SlotMarks& marks, const Packed& packed) {
    const u32 nc = (u32)classes.list.size();
    CtHeader h{};
    h.magic = CT_MAGIC;
    h.n = s.h.n;
    h.ndocs = s.h.ndocs;
    h.nslots = nslots;
    h.rows = min_rows;
    h.nclass = nc;
    h.nextra = classes.extra.size();
    h.nmark = marks.ptr.size();
    h.shift = packed.shift;
    const auto line = [](u64 x) {
        return (x + 63) / 64 * 64;
    };
    h.at_total = line(sizeof h + nc * sizeof(CtClass) + classes.extra.size() * 4);
    h.at_bits = line(h.at_total + nc * 8);
    h.at_rank = line(h.at_bits + marks.bits.size() * 8);
    h.at_ptr = line(h.at_rank + marks.rank.size() * 4);
    h.at_data = line(h.at_ptr + marks.ptr.size() * 4);
    h.bytes = h.at_data + packed.data.size();
    FilePieces to(out, h.bytes);
    const auto put = [&](const void* p, u64 k, u64 o) {
        to.put(p, k, o);
    };
    put(classes.list.data(), nc * sizeof(CtClass), sizeof h);
    put(classes.extra.data(), classes.extra.size() * 4, sizeof h + nc * sizeof(CtClass));
    put(classes.events.data(), nc * 8, h.at_total);
    put(marks.bits.data(), marks.bits.size() * 8, h.at_bits);
    put(marks.rank.data(), marks.rank.size() * 4, h.at_rank);
    put(marks.ptr.data(), marks.ptr.size() * 4, h.at_ptr);
    put(packed.data.data(), packed.data.size(), h.at_data);
    put(&h, sizeof h, 0);
    to.close();
    return h.bytes;
}

}  // namespace ilogs_search
