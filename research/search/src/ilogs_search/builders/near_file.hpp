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

// groups, numbers: as RowPass leaves them
static void write_near(const std::string& f, u64 n, u64 nd, const std::vector<NearValue>& v,
                       const std::vector<NearGroup>& groups, const std::vector<std::vector<Chain<u32>>>& numbers) {
    NearHeader h;
    h.n = n;
    h.ndocs = nd;
    h.m = v.size();
    h.n1 = (n + Near::BL - 1) / Near::BL;
    h.n2 = (h.n1 + Near::L2 - 1) / Near::L2;
    std::vector<u64> st(h.m + 1, 0);
    for (u64 j = 0; j < h.m; j++) {
        st[j + 1] = st[j];
        for (auto& x : numbers)
            st[j + 1] += x[j].n;
    }
    const u64 B = Near::bytes(h, st[h.m]);
    std::vector<u8> head(Near::at_numbers(h), 0);
    memcpy(&head[0], &h, sizeof h);
    memcpy(&head[sizeof h], v.data(), v.size() * sizeof(NearValue));
    memcpy(&head[sizeof h + v.size() * sizeof(NearValue)], st.data(), st.size() * 8);
#pragma omp parallel for schedule(dynamic, 1)
    for (u64 j = 0; j < h.m; j++) {
        u32* top = (u32*)&head[Near::at_tops(h)] + j * h.n2;
        NearGroup* gr = (NearGroup*)&head[Near::at_groups(h)] + j * h.n2;
        u32 k = 0;
        for (u64 g = 0; g < h.n2; g++) {
            gr[g] = groups[j * h.n2 + g];
            gr[g].at = k;
            top[g] = gr[g].top;
            k += __builtin_popcountll(gr[g].has);
        }
        if (k != st[j + 1] - st[j])
            abort();
    }
    FilePieces to(f, B);
    to.put(head.data(), head.size(), 0);
#pragma omp parallel for schedule(dynamic, 1) num_threads(WRITERS)
    for (u64 j = 0; j < h.m; j++) {
        u64 at = Near::at_numbers(h) + st[j] * 4;
        for (auto& x : numbers)
            x[j].each([&](const u32* e, u64 m) {
                to.put(e, m * 4, at);
                at += m * 4;
            });
    }
    to.close();
}

}  // namespace ilogs_search
