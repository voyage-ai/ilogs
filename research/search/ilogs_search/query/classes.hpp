// Numbers of events per class for every string of the tree with at least 4096 rows (counts.bin, optional; needs
// ht.bin). A class is one combination of the fields with few values (source, role, error, model, tool, further tools),
// so the number of events of such a string under any filter on them, and its numbers per value of one of them, are sums
// over the classes of its list, without the events themselves. Classes are numbered from the most frequent. A list: how
// many, then per class the difference to the last number and the number of events, 7 bits per byte. Equal lists are
// stored once. (Included by query.hpp after the fields and filters.)
#pragma once
#include "core/types.hpp"
#include "core/files.hpp"
#include "index/shard.hpp"
#include "query/filter.hpp"
namespace ilogs_search {
constexpr u64 CT_MAGIC = 0x31746e756f6c69ULL;  // "ilount1"
struct CtHeader {
    u64 magic, n, ndocs, nslots, rows, nclass, nextra, nmark, shift, at_total, at_bits, at_rank, at_ptr, at_data, bytes;
};  // then nclass x CtClass, the further tools; places in the file
struct CtClass {
    u32 code[5], from, n;
};  // codes of FIELDS; its further tools
struct CtTotal {
    u64 docs;
};
struct Counts {
    static constexpr const char* FIELDS[5] = {"source", "role", "error", "model", "tool"};
    Region r;
    const CtHeader* h = nullptr;
    const CtClass* cl = nullptr;
    const u32 *extra = nullptr, *rank = nullptr, *ptr = nullptr;
    const CtTotal* total = nullptr;
    const u64* bits = nullptr;
    const u8* d = nullptr;
    void open(const std::string& dir, bool ram, const Shard& s) {
        const std::string f = dir + "/counts.bin";
        if (!s.tree.header || access(f.c_str(), F_OK))
            return;
        r.open_file(f, ram);
        h = (const CtHeader*)r.held(0, sizeof(CtHeader));
        if (h->magic != CT_MAGIC || h->n != s.h.n || h->ndocs != s.h.ndocs || h->nslots != s.tree.header->nslots)
            throw std::runtime_error("bad " + f);
        cl = (const CtClass*)r.held(sizeof(CtHeader), h->at_bits - sizeof(CtHeader));  // and all that is per class
        extra = (const u32*)(cl + h->nclass);
        total = (const CtTotal*)((const u8*)cl + h->at_total - sizeof(CtHeader));
        bits = (const u64*)(r.p + h->at_bits);
        rank = (const u32*)(r.p + h->at_rank);
        ptr = (const u32*)(r.p + h->at_ptr);
        d = r.p + h->at_data;
    }
    // the list of the string with slot z of ht.bin, or null
    const u8* list(const HtSlot* z, const HtSlot* HS) const {
        if (!h || !z)
            return nullptr;
        const u64 i = z - HS;
        hint(rank + (i >> 6));
        const u64 w = bits[i >> 6];
        if (!(w >> (i & 63) & 1))
            return nullptr;
        return d + ((u64)ptr[rank[i >> 6] + __builtin_popcountll(w & ((1ULL << (i & 63)) - 1))] << h->shift);
    }
    static u64 num(const u8*& p) {
        u64 v = *p++;
        if (v < 128)
            return v;
        v &= 127;
        for (int s = 7;; s += 7) {
            const u64 b = *p++;
            v |= (b & 127) << s;
            if (b < 128)
                return v;
        }
    }
    template <class F> static void each(const u8* p, F f) {
        u32 c = 0;
        for (u64 k = num(p); k--;) {
            c += (u32)num(p);
            f(c, num(p));
        }
    }
    template <class F> void each_total(F f) const {
        for (u32 c = 0; c < h->nclass; c++)
            f(c, total[c].docs);
    }
    static int field(const std::string& f) {
        for (int i = 0; i < 5; i++)
            if (f == FIELDS[i])
                return i;
        return -1;
    }
    static bool about(const Filt& f, const Cols& C) {
        if (f.k == Filt::ALL)
            return true;
        if (f.k == Filt::SET) {
            for (auto x : FIELDS)
                if (f.col == &C.c.at(x))
                    return true;
            return false;
        }
        if (f.k == Filt::RANGE)
            return false;
        for (auto& s : f.sub)
            if (!about(s, C))
                return false;
        return true;
    }  // only tests of the fields of the classes
    void test(const Filt& f, const Cols& C, std::vector<u8>& ok) const {  // which classes pass
        const u32 m = (u32)h->nclass;
        ok.assign(m, f.k == Filt::ALL || f.k == Filt::AND);
        switch (f.k) {
        case Filt::ALL:
            return;
        case Filt::AND:
        case Filt::OR: {
            std::vector<u8> t;
            for (auto& s : f.sub) {
                test(s, C, t);
                for (u32 c = 0; c < m; c++)
                    ok[c] = f.k == Filt::AND ? ok[c] & t[c] : ok[c] | t[c];
            }
            return;
        }
        case Filt::NOT:
            test(f.sub[0], C, ok);
            for (auto& x : ok)
                x ^= 1;
            return;
        default:
            for (int i = 0; i < 5; i++)
                if (f.col == &C.c.at(FIELDS[i])) {
                    for (u32 c = 0; c < m; c++)
                        ok[c] = f.lut[cl[c].code[i]] != 0;
                    if (i == 4)
                        for (u32 c = 0; c < m; c++)
                            for (u32 j = 0; j < cl[c].n; j++)
                                ok[c] |= f.lut[extra[cl[c].from + j]] != 0;
                }
        }
    }
};
}  // namespace ilogs_search
