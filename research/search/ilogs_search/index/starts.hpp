// Where a backward search starts (starts.bin, optional): the rows of every string of some lengths up to 32 bytes that
// occurs at least T times, in a hash table. The search for a pattern starts at the longest of its ends that is listed;
// the listed string is compared with the text at one of its places, so a hash collision cannot give wrong rows.
#pragma once
#include "core/files.hpp"
#include "index/tree.hpp"  // ht_mix

namespace ilogs_search {
constexpr u64 SB_MAGIC = 0x3174726174736c69ULL;  // "ilstart1"
struct SbHeader {
    u64 magic = SB_MAGIC, n = 0, lines = 0, ent = 0, T = 0, lens = 0, pad[2] = {};
};  // lens: bit L set: strings of L bytes. Then lines of 4 slots
struct SbSlot {
    u64 a, b;
};  // a: hash 28 | first row 36; b: rows 28 | place in the text 36; b = 0: empty. A string goes to the first free slot
    // from its line on
struct Starts {
    Region r;
    const SbHeader* h = nullptr;
    const SbSlot* S = nullptr;
    u32 len[33], nlen = 0;
    static constexpr u64 M36 = (1ULL << 36) - 1, MOST = (1ULL << 28) - 1;
    static u64 hash(const u8* p, u32 L) {
        u64 x, y;
        if (L >= 8) {
            memcpy(&x, p, 8);
            memcpy(&y, p + L - 8, 8);
        } else {
            u32 a, b;
            memcpy(&a, p, 4);
            memcpy(&b, p + L - 4, 4);
            x = a;
            y = b;
        }
        u64 g = ht_mix(ht_mix(L, x), y);
        if (L > 16) {
            memcpy(&x, p + 8, 8);
            memcpy(&y, p + L - 16, 8);
            g = ht_mix(ht_mix(g, x), y);
        }
        g *= 0x9E3779B97F4A7C15ULL;
        return g ^ g >> 32;
    }
    void open(const std::string& f, bool ram, u64 n) {
        if (access(f.c_str(), F_OK))
            return;
        r.open_file(f, ram);
        h = (const SbHeader*)r.p;
        if (r.n < 64 || h->magic != SB_MAGIC || h->n != n || r.n < 64 + h->lines * 64)
            throw std::runtime_error("bad " + f);
        S = (const SbSlot*)(h + 1);
        for (u32 L = 32; L >= 4; L--)
            if (h->lens >> L & 1)
                len[nlen++] = L;
    }
    explicit operator bool() const { return h; }
    // the longest listed end of q[0, m), or null; L: its length
    const SbSlot* find(const u8* q, size_t m, u32& L) const {
        u64 g[33], y[33];
        u32 i = 0;
        while (i < nlen && len[i] > m)
            i++;
        const u32 i0 = i;
        for (; i < nlen; i++) {
            g[i] = hash(q + m - len[i], len[i]);
            y[i] = reduce(g[i], h->lines);
            __builtin_prefetch(S + 4 * y[i]);
        }
        for (i = i0; i < nlen; i++)
            for (u64 x = 4 * y[i]; S[x].b; x = x + 1 == 4 * h->lines ? 0 : x + 1)
                if (S[x].a >> 36 == (g[i] & MOST)) {
                    L = len[i];
                    return S + x;
                }
        return nullptr;
    }
};
}  // namespace ilogs_search
