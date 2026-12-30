// near.bin (near.hpp): which values of the fields it has, and the file from what the pass over the rows found
#pragma once
#include "row_pass.hpp"

namespace ilogs_search {

// The 64 most frequent values, and per event which of them it has (has); not of session: events of one session are
// found by its range, and in a small segment sessions would take the places of the others
static std::vector<NearValue> near_values(const Cols& C, u64 nd, std::vector<u64>& has) {
    std::vector<NearValue> v;
    has.assign(nd, 0);
    std::vector<std::pair<u64, std::pair<const std::string*, u32>>> o;
    for (auto& [nm, k] : C.c)
        for (u32 i = 0; i < k.bm.size(); i++)
            if (nm != "session" && nm.size() < 24 && !k.bm[i].empty() && Near::common(k.count[i], nd, k.bm.size()))
                o.push_back({k.count[i], {&nm, i}});
    std::sort(o.begin(), o.end(), [](auto& a, auto& b) { return a.first > b.first; });
    if (o.size() > 64)
        o.resize(64);
    for (auto& x : o) {
        NearValue y = {};
        memcpy(y.field, x.second.first->data(), x.second.first->size());
        y.code = x.second.second;
        const auto& b = C.c.at(*x.second.first).bm[y.code];
        y.hash = Near::hash(b, nd);
        const int j = (int)v.size();
        v.push_back(y);
#pragma omp parallel for schedule(static)
        for (u64 w = 0; w < (nd + 63) / 64; w++)
            for (u64 z = b[w]; z; z &= z - 1)
                has[64 * w + __builtin_ctzll(z)] |= 1ULL << j;
    }
    return v;
}

// the numbers of one value, group by group: f(group, its numbers, how many)
template <class F>
static void near_groups(const NearGroup* gr, u64 n, int j, const std::vector<std::vector<Chain<u32>>>& numbers, F f) {
    u32 own[Near::L2];
    u32 have = 0;
    u64 g = 0;
    for (auto& x : numbers)
        x[j].each([&](const u32* e, u64 m) {
            while (m) {
                while (!gr[g].has)
                    g++;
                const u32 k = (u32)__builtin_popcountll(gr[g].has), take = (u32)std::min<u64>(k - have, m);
                memcpy(own + have, e, take * 4);
                have += take;
                e += take;
                m -= take;
                if (have == k) {
                    f(g++, own, k);
                    have = 0;
                }
            }
        });
    if (have || g > n)
        abort();
}

// groups, numbers: as RowPass leaves them
static void write_near(const std::string& f, u64 n, u64 nd, const std::vector<NearValue>& v,
                       const std::vector<NearGroup>& groups, const std::vector<std::vector<Chain<u32>>>& numbers) {
    NearHeader h;
    h.n = n;
    h.ndocs = nd;
    h.m = v.size();
    h.n1 = (n + Near::BL - 1) / Near::BL;
    h.n2 = (h.n1 + Near::L2 - 1) / Near::L2;
    std::vector<u8> head(Near::at_numbers(h), 0);
    u64* const st = (u64*)&head[sizeof h + v.size() * sizeof(NearValue)];
    NearGroup* const all = (NearGroup*)&head[Near::at_groups(h)];
    memcpy(&head[sizeof h], v.data(), v.size() * sizeof(NearValue));
    // the bits of every group, and so where its numbers start
#pragma omp parallel for schedule(dynamic, 1)
    for (u64 j = 0; j < h.m; j++) {
        u32* const top = (u32*)&head[Near::at_tops(h)] + j * h.n2;
        NearGroup* const gr = all + j * h.n2;
        for (u64 g = 0; g < h.n2; g++) {
            gr[g] = groups[j * h.n2 + g];
            gr[g].at = 0;
            top[g] = gr[g].top;
        }
        u64 words = 0;
        near_groups(gr, h.n2, (int)j, numbers, [&](u64 g, const u32* e, u32 k) {
            const u32 far = gr[g].top - *std::min_element(e, e + k), bits = far ? 32 - __builtin_clz(far) : 0;
            if (words >= NearGroup::MOST_AT || bits > 31)
                throw std::runtime_error("near.bin: too many numbers");
            gr[g].at = (u32)words << 5 | bits;
            words += NearGroup::words(k, bits);
        });
        st[j + 1] = words;
    }
    for (u64 j = 0; j < h.m; j++)
        st[j + 1] += st[j];
    memcpy(&head[0], &h, sizeof h);
    const u64 B = Near::bytes(h, st[h.m]);
    FilePieces to(f, B);
    to.put(head.data(), head.size(), 0);
#pragma omp parallel for schedule(dynamic, 1) num_threads(WRITERS)
    for (u64 j = 0; j < h.m; j++) {
        std::vector<u64> o;
        u64 at = Near::at_numbers(h) + st[j] * 8;
        const auto flush = [&] {
            to.put(o.data(), o.size() * 8, at);
            at += o.size() * 8;
            o.clear();
        };
        const NearGroup* const gr = all + j * h.n2;
        near_groups(gr, h.n2, (int)j, numbers, [&](u64 g, const u32* e, u32 k) {
            const u32 bits = gr[g].at & 31;
            const size_t a = o.size();
            o.resize(a + NearGroup::words(k, bits), 0);
            for (u32 i = 0; i < k && bits; i++) {
                const u64 x = gr[g].top - e[i];
                const u32 b = i * bits;
                o[a + b / 64] |= x << b % 64;
                if (b % 64 + bits > 64)
                    o[a + b / 64 + 1] |= x >> (64 - b % 64);
            }
            if (o.size() > 1 << 17)
                flush();
        });
        flush();
    }
    const u64 last = 0;
    to.put(&last, 8, B - 8);
    to.close();
}

}  // namespace ilogs_search
