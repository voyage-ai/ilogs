// Runner, an expression with long runs of one kind of byte ([0-9a-f]{40}): from the longest runs of the events
// (index/longest.hpp).
#pragma once
#include "index/shapes.hpp"
#include "query/runner.hpp"
namespace ilogs_search {

// Y: events that match, M: those that may (none: null). false: runs do not tell, or leave most events
inline bool Runner::rx_runs(EvSet::P& Y, EvSet::P& M) const {
    constexpr u32 LEAST = 8;  // shorter runs are in most events
    if (!s.shapes || !s.shapes->longest.h)
        return false;
    const Longest& R = s.shapes->longest;
    RxAlts A;
    try {
        if (!A.open(q.rx->T))
            return false;
    } catch (const std::length_error&) {
        return false;
    }
    const RxTree& T = A.T;
    struct Run {
        const u8* longest;
        u8 least;
    };
    struct Way {
        std::vector<Run> all;       // every match has these
        const u8* sure = nullptr;  // so long a run is a match
        u8 least = 0;
    };
    std::vector<Way> ways;
    const auto kind = [&](size_t k) {
        BSet b;
        memcpy(b.w, R.kind[k].data(), sizeof b.w);
        return b;
    };
    const auto add = [&](Way& w, const RxTree::Node& x) {
        if (x.k != RxTree::REP || x.lo < LEAST || T.t[x.v[0]].k != RxTree::SET)
            return;
        const BSet in = T.t[x.v[0]].s & T.P;
        int best = -1;  // the smallest kind that holds all of these bytes
        for (size_t k = 0; k < R.h->kinds; k++)
            if (in.in(kind(k)) && (best < 0 || kind(k).count() < kind(best).count()))
                best = (int)k;
        if (best >= 0)
            w.all.push_back({R.of(best), (u8)std::min(x.lo, Longest::MOST)});
    };
    const auto way = [&](int n) {
        const RxTree::Node& x = T.t[n];
        Way w;
        add(w, x);
        if (x.k == RxTree::CAT)
            for (int c : x.v)
                add(w, T.t[c]);
        if (x.k == RxTree::REP && !w.all.empty() && x.lo <= Longest::MOST) {
            const BSet in = T.t[x.v[0]].s;
            int best = -1;  // the largest kind of only these bytes
            for (size_t k = 0; k < R.h->kinds; k++)
                if (kind(k).in(in) && (best < 0 || kind(k).count() > kind(best).count()))
                    best = (int)k;
            if (best >= 0) {
                w.sure = R.of(best);
                w.least = (u8)x.lo;
            }
        }
        ways.push_back(w);
        return !w.all.empty();
    };
    for (auto& a : A.v) {
        const RxTree::Node& x = T.t[a.root];
        if (x.k == RxTree::ALT && !x.v.empty()) {
            for (int c : x.v)
                if (!way(c))
                    return false;
        } else if (!way(a.root))
            return false;
    }
    if (ways.empty())
        return false;
    const double t0 = switches().trace ? now() : 0;
    Y = EvSet::get(n);
    M = EvSet::get(n);
    std::atomic<u64> yes{0}, may{0};
    par(q.T, (Y->zones() + 63) / 64, [&](size_t job, int) {
        u64 cy = 0, cm = 0;
        for (u64 z = job * 64; z < std::min(Y->zones(), job * 64 + 64); z++) {
            if ((z + 1) * EvSet::Z <= q.f.d0 || z * EvSet::Z >= q.f.d1)
                continue;
            u64 any_y = 0, any_m = 0;
            for (u64 j = z * 64; j < z * 64 + 64; j++) {
                const auto longer = [&](const u8* p, u8 least) {
                    return _mm512_cmpge_epu8_mask(_mm512_loadu_si512(p + 64 * j), _mm512_set1_epi8((char)least));
                };
                u64 y = 0, m = 0;
                for (const Way& w : ways) {
                    u64 x = ~0ULL;
                    for (const Run& r : w.all)
                        x &= longer(r.longest, r.least);
                    m |= x;
                    if (w.sure)
                        y |= longer(w.sure, w.least);
                }
                any_y |= Y->w[j] = y;
                any_m |= M->w[j] = m &= ~y;
                cy += __builtin_popcountll(y);
                cm += __builtin_popcountll(m);
            }
            Y->z[z] = any_y != 0;
            M->z[z] = any_m != 0;
        }
        yes += cy;
        may += cm;
    });
    if (switches().trace)
        fprintf(stderr, "runs %.2f ms (%lu, perhaps %lu), ", (now() - t0) * 1e3, (u64)yes, (u64)may);
    if (may > n / 4) {
        Y = nullptr;
        M = nullptr;
        return false;
    }
    zones(Y.get(), true, q.T, [](u64, const u64*, int) {});
    if (may)
        zones(M.get(), true, q.T, [](u64, const u64*, int) {});
    else
        M = nullptr;
    return true;
}
}  // namespace ilogs_search
