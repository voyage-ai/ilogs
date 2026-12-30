// The records of ev.bin (tree.hpp), for ilogs_heavy: the events of every node of the tree of frequent strings, equal
// records once
#pragma once
#include "builders.hpp"
#include <parallel/algorithm>
namespace ilogs_search {
// Strings that always occur together have the same record: each different record is kept once, in order of first use.
// to: the number of the record of every node, or that in `full` where it is not 0 (a record in counts.bin)
template <class Records>  // vector, or BigArray
static void unique_records(Records& rec, const std::vector<uint32_t>& full, std::vector<uint32_t>& to, int T) {
    static_assert(sizeof(EvRec) == 48);
    const u64 n = rec.size();
    to.assign(n + 1, 0);
    if (!n)
        return;
    struct K {
        u64 h;
        uint32_t i;
    };
    Items<K> k(n);
#pragma omp parallel for schedule(static) num_threads(T)
    for (u64 i = 0; i < n; i++) {
        u64 w[6], h = 0;
        memcpy(w, &rec[i], 48);
        for (u64 x : w)
            h = ht_mix(h, x);
        k[i] = {h, (uint32_t)i};
    }
    __gnu_parallel::sort(k.begin(), k.end(), [](const K& a, const K& b) { return a.h != b.h ? a.h < b.h : a.i < b.i; });
    // stretch t of [0, n), up to where the next group of equal hashes starts
    const auto from = [&](int t) {
        u64 i = n * t / T;
        while (i && i < n && k[i].h == k[i - 1].h)
            i++;
        return i;
    };
#pragma omp parallel for schedule(static, 1) num_threads(T)
    for (int t = 0; t < T; t++)
        for (u64 a = from(t), e = from(t + 1), i = a; i < e; i++) {
            if (i > a && k[i].h != k[i - 1].h)
                a = i;
            to[k[i].i] = memcmp(&rec[k[a].i], &rec[k[i].i], 48) ? k[i].i : k[a].i;
        }  // equal hashes, different records: both stay
    // the records that stay, in their order: each goes to its place or before it
    std::vector<u64> before(T + 1, 0);
#pragma omp parallel for schedule(static, 1) num_threads(T)
    for (int t = 0; t < T; t++)
        for (u64 i = n * t / T; i < n * (t + 1) / T; i++)
            before[t + 1] += to[i] == i;
    for (int t = 0; t < T; t++)
        before[t + 1] += before[t];
    const uint32_t m = (uint32_t)before[T];
    Items<K>().swap(k);
    Items<uint32_t> place(n);
    Records kept(m);
#pragma omp parallel for schedule(static, 1) num_threads(T)
    for (int t = 0; t < T; t++)
        for (u64 i = n * t / T, z = before[t]; i < n * (t + 1) / T; i++)
            if (to[i] == i) {
                kept[z] = rec[i];
                place[i] = (uint32_t)z++;
            }
#pragma omp parallel for schedule(static) num_threads(T)
    for (u64 i = 0; i < n; i++)
        to[i] = full[i] ? full[i] : place[to[i]];
    rec.swap(kept);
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
