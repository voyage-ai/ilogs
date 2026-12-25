// The class of every event (see classes.hpp), for the builders of counts.bin and totals.bin.
#pragma once
#include "query/classes.hpp"

namespace ilogs_search {

// Events with the same values in the five fields (and the same further tools) are one class: a string then needs
// one number per class, and every filter on these fields is a sum over classes.
struct Classes {
    std::vector<u32> of_event;
    std::vector<CtClass> list;  // the class with the most events first
    std::vector<u32> extra;     // the further tools of the classes that have some
    std::vector<u64> events;    // per class
};

// event -> its further tools, for the events that have some
static std::map<u32, std::vector<u32>> further_tools(const Cols& C) {
    std::map<u32, std::vector<u32>> ex;
    for (auto& [t, l] : C.extra)
        for (u32 d : l) {
            auto& v = ex[d];
            if (std::find(v.begin(), v.end(), t) == v.end())
                v.push_back(t);
        }
    return ex;
}

// Classes::list in its order and the class of every event renumbered to it: the largest class first, so that the
// lists store small numbers for the classes that are in most of them
static void order_classes(Classes& out, const std::vector<std::vector<u32>>& key) {
    std::vector<u32>& cls = out.of_event;
    std::vector<u64>& tot = out.events;
    std::vector<u32> o(key.size()), to(key.size());
    for (u32 i = 0; i < o.size(); i++)
        o[i] = i;
    std::sort(o.begin(), o.end(), [&](u32 a, u32 b) { return tot[a] != tot[b] ? tot[a] > tot[b] : a < b; });
    std::vector<u64> t2;
    for (u32 i = 0; i < o.size(); i++) {
        to[o[i]] = i;
        const auto& k = key[o[i]];
        t2.push_back(tot[o[i]]);
        CtClass x;
        for (int j = 0; j < 5; j++)
            x.code[j] = k[j];
        x.from = (u32)out.extra.size();
        x.n = (u32)k.size() - 5;
        out.extra.insert(out.extra.end(), k.begin() + 5, k.end());
        out.list.push_back(x);
    }
    tot = t2;
#pragma omp parallel for schedule(static)
    for (u64 d = 0; d < cls.size(); d++)
        cls[d] = to[cls[d]];
}

static Classes event_classes(const Cols& C, u64 N) {
    Classes out;
    out.of_event.resize(N);
    std::vector<u32>& cls = out.of_event;
    std::vector<u64>& tot = out.events;
    const std::map<u32, std::vector<u32>> ex = further_tools(C);
    const Col* c[5];
    for (int i = 0; i < 5; i++)
        c[i] = &C.c.at(Counts::FIELDS[i]);
    // classes are numbered as they appear; `quick` finds the class of an event without further tools by hash
    std::map<std::vector<u32>, u32> id;
    std::vector<std::vector<u32>> key;
    std::unordered_map<u64, std::vector<u32>> quick;
    for (u64 d = 0; d < N; d++) {
        std::vector<u32> k(5);
        u64 h = 0;
        for (int i = 0; i < 5; i++)
            h = ht_mix(h, k[i] = c[i]->at(d));
        const auto e = ex.find((u32)d);
        if (e != ex.end())
            k.insert(k.end(), e->second.begin(), e->second.end());
        else {
            auto& q = quick[h];
            bool hit = false;
            for (u32 x : q)
                if (key[x] == k) {
                    cls[d] = x;
                    hit = true;
                }
            if (hit) {
                tot[cls[d]]++;
                continue;
            }
        }
        const auto [it, fresh] = id.emplace(k, (u32)key.size());
        if (fresh) {
            key.push_back(k);
            tot.push_back(0);
        }
        if (e == ex.end())
            quick[h].push_back(it->second);
        cls[d] = it->second;
        tot[cls[d]]++;
    }
    order_classes(out, key);
    return out;
}

}  // namespace ilogs_search
