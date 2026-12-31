// Helpers for the order of the pieces of an expression, A.*B (included by query.hpp after rxset.hpp)
#pragma once
#include "query/regex/automata.hpp"
#include "index/sets.hpp"
namespace ilogs_search {
// A piece that is one set per byte
struct RxFixed {
    static bool flat(const RxTree& T, int n, std::vector<BSet>& o) {
        const auto& x = T.t[n];
        if (o.size() > 256)
            return false;
        if (x.k == RxTree::SET) {
            o.push_back(x.s & T.P);
            return !o.back().none();
        }
        if (x.k == RxTree::REP && x.lo == x.hi) {
            for (u32 i = 0; i < x.lo; i++)
                if (!flat(T, x.v[0], o))
                    return false;
            return true;
        }
        if (x.k != RxTree::CAT)
            return false;
        for (int c : x.v)
            if (!flat(T, c, o))
                return false;
        return true;
    }
    // how many places close after a match can start another one that overlaps it
    static u32 overlaps(const std::vector<BSet>& v) {
        u32 k = 0;
        for (size_t p = 1; p < v.size(); p++) {
            bool ok = true;
            for (size_t i = 0; i + p < v.size() && ok; i++)
                ok = !(v[i + p] & v[i]).none();
            k += ok;
        }
        return k;
    }
};
// How many of the rows R each event of a has, up to 255: f(first event of a zone of 4096, counts), for the zones of a.
// As in Sets::fill, each thread sorts the events of its rows by zone first
template <class F>
static inline void rows_per_event(const Shard& s, const std::vector<std::pair<u64, u64>>& R, const EvSet& a, int T,
                                  F f) {
    std::vector<Shard::Span> v;
    std::vector<size_t> job{0};
    const u64 J = 4096;
    u64 k = 0;
    for (auto& x : R)
        for (u64 b = x.first; b < x.second;) {
            const u64 e = std::min(x.second, b + J - k);
            v.push_back({b, e});
            if ((k += e - b) == J) {
                job.push_back(v.size());
                k = 0;
            }
            b = e;
        }
    if (job.back() < v.size())
        job.push_back(v.size());
    const u32 P = 8 * T, by = (u32)(a.zones() / P + 1);
    const Lists L;
    auto& own = *L.v;
    if (own.size() < T * P)
        own.resize(T * P);
    for (auto& x : own)
        x.clear();
    par(T, job.size() - 1, [&](size_t i, int t) {
        static thread_local std::vector<u32> d;
        s.docs_bag(&v[job[i]], job[i + 1] - job[i], d);
        auto* b = &own[t * P];
        for (const u32 x : d)
            if (a.has(x))
                b[(x >> 12) / by].push_back(x);
    });
    par(T, P, [&](size_t p, int) {
        const u64 z0 = p * by, z1 = std::min<u64>(a.zones(), z0 + by);
        if (z0 >= z1)
            return;
        static thread_local std::vector<u8> c;
        c.assign((z1 - z0) * EvSet::Z, 0);
        const u32 lo = (u32)(z0 * EvSet::Z);
        for (int t = 0; t < T; t++)
            for (const u32 x : own[t * P + p]) {
                u8& y = c[x - lo];
                y += y < 255;
            }
        for (u64 z = z0; z < z1; z++)
            if (a.z[z])
                f(z, &c[(z - z0) * EvSet::Z]);
    });
}
}  // namespace ilogs_search
