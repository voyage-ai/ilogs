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

// Classes are numbered as they appear: every thread numbers those of its stretch of the events, and the stretches are
// put together in their order
static Classes event_classes(const Cols& C, u64 N) {
    typedef std::array<u32, 5> Codes;
    struct Hash {
        size_t operator()(const Codes& k) const {
            u64 h = 0;
            for (u32 x : k)
                h = ht_mix(h, x);
            return h;
        }
    };
    struct Stretch {
        std::unordered_map<Codes, u32, Hash> plain;  // the classes without further tools
        std::map<std::vector<u32>, u32> further;     // with them
        std::vector<std::vector<u32>> key;
        std::vector<u64> events;
        std::vector<u32> to;  // in all stretches
        u32 add(std::vector<u32> k) {
            key.push_back(std::move(k));
            events.push_back(0);
            return (u32)key.size() - 1;
        }
    };
    Classes out;
    out.of_event.resize(N);
    std::vector<u32>& cls = out.of_event;
    const std::map<u32, std::vector<u32>> ex = further_tools(C);
    const Col* c[5];
    for (int i = 0; i < 5; i++)
        c[i] = &C.c.at(Counts::FIELDS[i]);
    std::vector<Stretch> part(omp_get_max_threads());
    const u64 T = part.size();
#pragma omp parallel for schedule(static, 1)
    for (u64 t = 0; t < T; t++) {
        Stretch& p = part[t];
        auto e = ex.lower_bound((u32)(N * t / T));
        Codes last{};
        u32 of_last = ~0u;
        for (u64 d = N * t / T; d < N * (t + 1) / T; d++) {
            Codes k;
            for (int i = 0; i < 5; i++)
                k[i] = c[i]->at(d);
            u32 x;
            if (e != ex.end() && e->first == d) {
                std::vector<u32> all(k.begin(), k.end());
                all.insert(all.end(), e->second.begin(), e->second.end());
                ++e;
                const auto [it, fresh] = p.further.emplace(all, (u32)p.key.size());
                x = fresh ? p.add(all) : it->second;
            } else if (of_last != ~0u && k == last)
                x = of_last;
            else {
                const auto [it, fresh] = p.plain.emplace(k, (u32)p.key.size());
                x = fresh ? p.add({k.begin(), k.end()}) : it->second;
                last = k;
                of_last = x;
            }
            cls[d] = x;
            p.events[x]++;
        }
    }
    std::map<std::vector<u32>, u32> id;
    std::vector<std::vector<u32>> key;
    for (Stretch& p : part)
        for (size_t x = 0; x < p.key.size(); x++) {
            const auto [it, fresh] = id.emplace(p.key[x], (u32)key.size());
            if (fresh) {
                key.push_back(p.key[x]);
                out.events.push_back(0);
            }
            out.events[it->second] += p.events[x];
            p.to.push_back(it->second);
        }
#pragma omp parallel for schedule(static, 1)
    for (u64 t = 0; t < T; t++)
        for (u64 d = N * t / T; d < N * (t + 1) / T; d++)
            cls[d] = part[t].to[cls[d]];
    order_classes(out, key);
    return out;
}

// The values of role, error and tool that many events have, for the full records of counts.bin (record.hpp); of_class:
// which of them the events of each class have
static std::vector<CtValue> common_values(const Classes& C, u64 N, std::vector<std::vector<u8>>& of_class) {
    constexpr size_t MOST = 32, FEW = 32;
    std::map<std::pair<u32, u32>, u64> events;  // (field, code) -> events
    std::map<u32, size_t> values;               // of a field
    const auto each = [&](const CtClass& x, auto f) {
        for (u32 i : {1u, 2u, 4u})
            f(i, x.code[i]);
        for (u32 j = 0; j < x.n; j++)
            if (C.extra[x.from + j] != x.code[4])
                f(4u, C.extra[x.from + j]);
    };
    for (size_t c = 0; c < C.list.size(); c++)
        each(C.list[c], [&](u32 field, u32 code) {
            const auto [e, fresh] = events.emplace(std::make_pair(field, code), 0);
            e->second += C.events[c];
            values[field] += fresh;
        });
    std::vector<std::pair<u64, std::pair<u32, u32>>> v;
    for (auto& [x, n] : events)
        if (n >= N / 256 + 1 || values[x.first] <= FEW)
            v.push_back({n, x});
    std::sort(v.rbegin(), v.rend());
    v.resize(std::min(v.size(), MOST));
    std::vector<CtValue> out;
    std::map<std::pair<u32, u32>, u8> id;
    for (auto& [n, x] : v) {
        id[x] = (u8)out.size();
        out.push_back({x.first, x.second});
    }
    of_class.assign(C.list.size(), {});
    for (size_t c = 0; c < C.list.size(); c++)
        each(C.list[c], [&](u32 field, u32 code) {
            const auto e = id.find({field, code});
            if (e != id.end())
                of_class[c].push_back(e->second);
        });
    return out;
}

}  // namespace ilogs_search
