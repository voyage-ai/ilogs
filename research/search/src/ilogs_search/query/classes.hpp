// The records of the strings of the tree with at least 4096 rows (counts.bin; ev.bin has the others), each followed by
// the numbers of events per class and more (query/record.hpp). A class is one combination of the fields with few values
// (source, role, error, model, tool, further tools), so the number of events of such a string under any filter on them,
// and its numbers per value of one of them, are sums over the classes of its list, without the events themselves.
// Classes are numbered from the most frequent. A list: how many, then per class the difference to the last number and
// the number of events, 7 bits per byte. Equal records are stored once. (Included by query.hpp after the fields and
// filters.)
#pragma once
#include "core/types.hpp"
#include "core/files.hpp"
#include "index/shard.hpp"
#include "query/filter.hpp"
namespace ilogs_search {
constexpr u64 CT_MAGIC = 0x32746e756f6c69ULL;  // "ilount2"
struct CtHeader {
    u64 magic, n, ndocs, rows, full, nclass, nextra, nvalue, shift, at_total, at_data, bytes;
};  // full: records of so many events are full (record.hpp). Then nclass x CtClass, the further tools, nvalue x
    // CtValue; places in the file
struct CtClass {
    u32 code[5], from, n;
};  // codes of FIELDS; its further tools
struct CtValue {
    u32 field, code;
};  // a value of FIELDS that is common: full records have the newest events with it
struct CtTotal {
    u64 docs;
};
struct Counts {
    static constexpr const char* FIELDS[5] = {"source", "role", "error", "model", "tool"};
    const HeavyTree* tree = nullptr;
    const CtHeader* h = nullptr;
    const CtClass* cl = nullptr;
    const u32* extra = nullptr;
    const CtValue* values = nullptr;
    const CtTotal* total = nullptr;
    std::vector<u32> of_extra;  // the class of each further tool: test() goes over these without a loop per class
    void open(Shard& s) {
        if (!s.tree.full)
            return;
        Region& r = s.tree.full_file;
        const CtHeader* const x = (const CtHeader*)r.held(0, sizeof(CtHeader));
        if (x->magic != CT_MAGIC || x->n != s.h.n || x->ndocs != s.h.ndocs)
            throw std::runtime_error(Region::unfit(s.dir + "/counts.bin"));
        cl = (const CtClass*)r.held(sizeof(CtHeader), x->at_data - sizeof(CtHeader));  // and all that is per class
        extra = (const u32*)(cl + x->nclass);
        values = (const CtValue*)(extra + x->nextra);
        total = (const CtTotal*)((const u8*)cl + x->at_total - sizeof(CtHeader));
        of_extra.resize(x->nextra);
        for (u32 c = 0; c < x->nclass; c++)
            std::fill_n(of_extra.data() + cl[c].from, cl[c].n, c);
        tree = &s.tree;
        h = x;
    }
    // the numbers per class of a string with this record, or null
    const u8* list(const EvRec* r) const {
        const u8* const p = h && r ? tree->rest(r) : nullptr;
        return p ? classes_of(p) : nullptr;
    }
    static const u8* classes_of(const u8* rest) { return rest + (rest[0] | rest[1] << 8); }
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
                        for (size_t j = 0; j < of_extra.size(); j++)
                            ok[of_extra[j]] |= f.lut[extra[j]] != 0;
                }
        }
    }
};
}  // namespace ilogs_search
