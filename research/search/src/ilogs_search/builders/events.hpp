// The records of ev.bin (tree.hpp), for ilogs_heavy and ilogs_evunique: the events of every node of the tree of
// frequent strings, equal records once
#pragma once
#include "builders.hpp"
#include <parallel/algorithm>
namespace ilogs_search {
// Strings that always occur together have the same record: each different record is kept once, in order of first use.
// slot: the record of every slot of ht.bin. full: per node the number of its record in counts.bin, or 0 (may be empty)
template <class Records>  // vector, or BigArray
static void unique_records(Records& rec, std::vector<uint32_t>& slot, int T, const std::vector<uint32_t>& full = {}) {
    static_assert(sizeof(EvRec) == 48);
    const u64 n = rec.size();
    if (!n)
        return;
    struct K {
        u64 h;
        uint32_t i;
    };
    std::vector<K> k(n);
    std::vector<uint32_t> to(n);
#pragma omp parallel for schedule(static) num_threads(T)
    for (u64 i = 0; i < n; i++) {
        u64 w[6], h = 0;
        memcpy(w, &rec[i], 48);
        for (u64 x : w)
            h = ht_mix(h, x);
        k[i] = {h, (uint32_t)i};
    }
    __gnu_parallel::sort(k.begin(), k.end(), [](const K& a, const K& b) { return a.h != b.h ? a.h < b.h : a.i < b.i; });
    std::vector<u64> st;
    for (u64 i = 0; i < n; i++)
        if (!i || k[i].h != k[i - 1].h)
            st.push_back(i);
    st.push_back(n);
    const size_t groups = st.size() - 1;
#pragma omp parallel for schedule(dynamic, 4096) num_threads(T)
    for (size_t g = 0; g < groups; g++)
        for (u64 i = st[g]; i < st[g + 1]; i++) {
            const uint32_t a = k[st[g]].i, b = k[i].i;
            to[b] = memcmp(&rec[a], &rec[b], 48) ? b : a;
        }  // equal hashes, different records: both stay
    uint32_t m = 0;
    for (u64 i = 0; i < n; i++)
        if (to[i] == i) {
            rec[m] = rec[i];
            to[i] = m++;
        } else
            to[i] = to[to[i]];  // the first copy comes earlier and has its new place
    rec.resize(m);
#pragma omp parallel for schedule(static) num_threads(T)
    for (u64 i = 0; i < slot.size(); i++)
        slot[i] = !full.empty() && full[slot[i]] ? full[slot[i]] : to[slot[i]];
}
template <class Records>
static bool write_events(const std::string& fn, u64 nnodes, const Records& rec, const std::vector<uint32_t>& slot,
                         const EvHeader& about = {}) {
    EvHeader h = about;
    h.nslots = slot.size();
    h.nnodes = nnodes;
    h.records = rec.size();
    const uint32_t zero = 0;
    FILE* e = fopen((fn + ".tmp").c_str(), "wb");
    const bool ok = e && fwrite(&h, sizeof(h), 1, e) == 1 && fwrite(slot.data(), 4, slot.size(), e) == slot.size() &&
                    (slot.size() % 2 == 0 || fwrite(&zero, 4, 1, e) == 1) &&
                    fwrite(rec.data(), sizeof(EvRec), rec.size(), e) == rec.size();
    if (!e || fclose(e) || !ok)
        return false;
    return !rename((fn + ".tmp").c_str(), fn.c_str());
}
}  // namespace ilogs_search
