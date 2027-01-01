// The records of ev.bin (tree.hpp), for ilogs_heavy: the events of every node of the tree of frequent strings, equal
// records once
#pragma once
#include "builders.hpp"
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
    {
        // Each occupied slot stores an index plus one. Duplicate records always
        // race toward the smallest index, retaining the first-use order.
        // Compare the full bytes before accepting an equal hash prefix.
        if (n > UINT32_MAX)
            throw std::runtime_error("too many tree records");
        const u64 ns = std::min<u64>(1ULL << 32, n + n / 3 + 32);
        BigArray<u64> keys(ns);
#pragma omp parallel for schedule(static) num_threads(T)
        for (u64 from = 0; from < n; from += 64) {
            const u32 count = std::min<u64>(64, n - from);
            u64 home[64], tag[64];
            for (u32 j = 0; j < count; j++) {
                const u64 i = from + j;
                u64 w[6], h = 0;
                memcpy(w, &rec[i], 48);
                for (u64 x : w)
                    h = ht_mix(h, x);
                home[j] = reduce(h, ns);
                tag[j] = (h << 32) | (i + 1);
                __builtin_prefetch(keys.data() + home[j]);
            }
            for (u32 j = 0; j < count; j++) {
                const u64 i = from + j;
                const u64 key = tag[j];
                u64 slot = home[j];
                for (;;) {
                    u64* p = keys.data() + slot;
                    u64 old = __atomic_load_n(p, __ATOMIC_RELAXED);
                    if (old) {
                        const u32 other = (u32)old - 1;
                        if ((old >> 32) != (key >> 32) || memcmp(&rec[i], &rec[other], 48) != 0) {
                            slot = slot + 1 == ns ? 0 : slot + 1;
                            continue;
                        }
                        if (other < i)
                            break;
                    }
                    if (__atomic_compare_exchange_n(p, &old, key, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
                        break;
                }
                to[i] = (u32)slot;
            }
        }
#pragma omp parallel for schedule(static) num_threads(T)
        for (u64 i = 0; i < n; i += 128) {
            const u64 end = std::min<u64>(i + 128, n);
            for (u64 j = i; j < end; j++)
                __builtin_prefetch(keys.data() + to[j]);
            for (u64 j = i; j < end; j++)
                to[j] = (u32)keys[to[j]] - 1;
        }
    }
    // the records that stay, in their order: each goes to its place or before it
    std::vector<u64> before(T + 1, 0);
#pragma omp parallel for schedule(static, 1) num_threads(T)
    for (int t = 0; t < T; t++)
        for (u64 i = n * t / T; i < n * (t + 1) / T; i++)
            before[t + 1] += to[i] == i;
    for (int t = 0; t < T; t++)
        before[t + 1] += before[t];
    const uint32_t m = (uint32_t)before[T];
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
// Record numbers are byte offsets measured in the smallest power-of-two
// unit that fits the whole file in the non-FULL half of the address space.
// There is no per-record directory or second random lookup.
struct EvPool {
    u64 count = 0, units = 0;
    u32 shift = 0;
    std::vector<u32> at;
    std::unique_ptr<BigArray<u8>> bytes;
    template <class Records> EvPool(const Records& rec, int threads) {
        count = rec.size();
        at.resize(count);
        u64 hist[51] = {};
#pragma omp parallel for schedule(static) num_threads(threads) reduction(+ : hist[ : 51])
        for (u64 i = 0; i < count; i++) {
            u8 tmp[56];
            const u32 n = EvGroup::encode(rec[i], tmp);
            hist[n]++;
            at[i] = n;
        }
        for (;; shift++) {
            if (shift > 6)
                throw std::runtime_error("too many short event records");
            units = 0;
            for (u32 n = 1; n <= 50; n++)
                units += hist[n] * ((n + (1u << shift) - 1) >> shift);
            if (units < HeavyTree::FULL)
                break;
        }
        const u64 parts = std::min<u64>(count, std::max(1, threads * 8));
        std::vector<u64> prefix(parts + 1, 0);
#pragma omp parallel for schedule(static) num_threads(threads)
        for (u64 j = 0; j < parts; j++) {
            u32 pos = 0;
            for (u64 i = count * j / parts; i < count * (j + 1) / parts; i++) {
                const u32 n = at[i];
                at[i] = pos;
                pos += (n + (1u << shift) - 1) >> shift;
            }
            prefix[j + 1] = pos;
        }
        for (u64 j = 0; j < parts; j++)
            prefix[j + 1] += prefix[j];
        if (prefix.back() != units)
            throw std::runtime_error("event pool length mismatch");
        bytes = std::make_unique<BigArray<u8>>((units << shift) + 8);
#pragma omp parallel for schedule(static) num_threads(threads)
        for (u64 j = 0; j < parts; j++) {
            for (u64 i = count * j / parts; i < count * (j + 1) / parts; i++) {
                const u64 x = (at[i] += prefix[j]);
                u8 tmp[56];
                const u32 n = EvGroup::encode(rec[i], tmp);
                memcpy(bytes->data() + (x << shift), tmp, n);
            }
        }
    }
    u32 docs(u32 x) const {
        const u8* data = bytes->data() + ((u64)x << shift);
        u32 meta;
        memcpy(&meta, data + 2, 4);
        return data[1] >> 2 == 50 ? meta : meta & 4095;
    }
};
static bool write_events(const std::string& fn, u64 nnodes, const EvPool& pool, const std::vector<u32>& slot,
                         const EvHeader& about) {
    EvHeader h = about;
    h.nslots = slot.size();
    h.nnodes = nnodes;
    h.records = pool.units;
    h.pad = (pool.count << 32) | pool.shift;
    const u32 zero = 0;
    FILE* e = fopen((fn + ".tmp").c_str(), "wb");
    if (!e)
        return false;
    bool ok = fwrite(&h, sizeof(h), 1, e) == 1;
    if (!slot.empty())
        ok = ok && fwrite(slot.data(), 4, slot.size(), e) == slot.size();
    if (slot.size() % 2)
        ok = ok && fwrite(&zero, 4, 1, e) == 1;
    ok = ok && fwrite(pool.bytes->data(), 1, pool.bytes->size(), e) == pool.bytes->size();
    if (fclose(e) || !ok)
        return false;
    return !rename((fn + ".tmp").c_str(), fn.c_str());
}
}  // namespace ilogs_search
