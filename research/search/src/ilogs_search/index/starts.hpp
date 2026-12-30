// Where a backward search starts (starts.bin, optional): the rows of every string of some lengths up to 32 bytes that
// occurs at least T times, in a hash table. The search for a pattern starts at the longest of its ends that is listed;
// the listed string is compared with the text at one of its places, so a hash collision cannot give wrong rows.
#pragma once
#include "core/files.hpp"
#include "index/tree.hpp"  // ht_mix

namespace ilogs_search {
constexpr u64 SB_MAGIC = 0x3274726174736c69ULL;  // "ilstart2"
struct SbHeader {
    u64 magic = SB_MAGIC, n = 0, lines = 0, ent = 0, T = 0, lens = 0, pad[2] = {};
};  // lens: bit L set: strings of L bytes. Then lines of 64 bytes: 5 slots of 12 bytes and 4 bytes for all of them
// A slot: first row 36 | rows 12 | hash 12 | place in the text 36. A string goes to the first free slot from its line
// on. MANY rows or more: the slot after it holds the number instead of the first row. The last 4 bytes of a line have
// 6 bits per slot: 0: empty, 1: such a second slot, else 2 + (further bits of the hash) % 62, so that a line is
// searched by these 4 bytes
struct Starts {
    Region r;
    const SbHeader* h = nullptr;
    const u8* S = nullptr;
    u32 len[33], nlen = 0;
    static constexpr u64 M36 = (1ULL << 36) - 1, MOST = (1ULL << 28) - 1;
    static constexpr u32 PER = 5, MANY = 4095;
    struct Hit {
        u64 lo, n, at;
    };  // rows [lo, lo + n) and a place of the string in the text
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
    // the two words of a slot, and writing one (a second slot: lo = the number of rows, n = MANY)
    static u64 word(const u8* line, u32 j) {
        u64 a;
        memcpy(&a, line + 12 * j, 8);
        return a;
    }
    static u64 place(const u8* line, u32 j) {
        u32 b;
        memcpy(&b, line + 12 * j + 8, 4);
        return (u64)b << 4 | word(line, j) >> 60;
    }
    static u32 code(u64 g) { return 2 + (u32)((g >> 12) % 62); }
    static void put(u8* line, u32 j, u64 g, u64 lo, u64 n, u64 at, bool second) {
        const u64 a = lo | n << 36 | (g & 4095) << 48 | (at & 15) << 60;
        const u32 b = (u32)(at >> 4);
        memcpy(line + 12 * j, &a, 8);
        memcpy(line + 12 * j + 8, &b, 4);
        u32 t;
        memcpy(&t, line + 60, 4);
        t |= (second ? 1 : code(g)) << (6 * j);
        memcpy(line + 60, &t, 4);
    }
    // the slots of a line with code c (0: the empty ones), as the highest of the 6 bits of each
    static u32 with(u32 t, u32 c) {
        constexpr u32 LOW = 0x1F7DF7DF, HIGH = 0x20820820;
        const u32 x = t ^ c * 0x01041041;
        return ~(((x & LOW) + LOW) | x) & HIGH;
    }
    static bool taken(const u8* line, u32 j) {
        u32 t;
        memcpy(&t, line + 60, 4);
        return t >> (6 * j) & 63;
    }
    // the string with hash g for which ok(hit) holds, from the line y of g on: true if there is one
    template <class F> static bool probe(const u8* S, u64 lines, u64 g, u64 y, Hit& o, F ok) {
        for (;; y = y + 1 == lines ? 0 : y + 1) {
            const u8* p = S + 64 * y;
            u32 t;
            memcpy(&t, p + 60, 4);
            const u32 empty = with(t, 0);
            u32 same = with(t, code(g));
            if (empty)
                same &= (empty & -empty) - 1;
            for (; same; same &= same - 1) {
                const u32 j = __builtin_ctz(same) / 6;
                const u64 a = word(p, j);
                if ((a >> 48 & 4095) != (g & 4095))
                    continue;
                o.lo = a & M36;
                o.n = a >> 36 & 4095;
                o.at = place(p, j);
                if (o.n == MANY)
                    o.n = (j + 1 < PER ? word(p, j + 1) : word(S + 64 * (y + 1 == lines ? 0 : y + 1), 0)) & M36;
                if (ok(o))
                    return true;
            }
            if (empty)
                return false;
        }
    }
    void open(const std::string& f, bool ram, u64 n) {
        if (access(f.c_str(), F_OK))
            return;
        r.open_file(f, ram);
        h = (const SbHeader*)r.p;
        if (r.n < 64 || h->magic != SB_MAGIC || h->n != n || r.n < 64 + h->lines * 64)
            throw std::runtime_error("bad " + f);
        h = (const SbHeader*)r.held(0, sizeof(SbHeader));
        S = r.p + sizeof(SbHeader);
        for (u32 L = 32; L >= 4; L--)
            if (h->lens >> L & 1)
                len[nlen++] = L;
    }
    explicit operator bool() const { return h; }
    // Does every string of 4 bytes with at least T rows (and fewer than MOST) have an entry?
    bool all_from(u64 T) const { return h && h->T <= T && nlen && len[nlen - 1] == 4; }
    // the longest listed end of q[0, m) for which ok(hit, L) holds (the caller compares the text there, as hashes can
    // be equal by chance): true if there is one; L: its length
    template <class F> bool find(const u8* q, size_t m, u32& L, Hit& o, F ok) const {
        u64 g[33], y[33];
        u32 i = 0;
        while (i < nlen && len[i] > m)
            i++;
        const u32 i0 = i;
        for (; i < nlen; i++) {
            g[i] = hash(q + m - len[i], len[i]);
            y[i] = reduce(g[i], h->lines);
            hint(S + 64 * y[i]);
        }
        for (i = i0; i < nlen; i++) {
            L = len[i];
            if (probe(S, h->lines, g[i], y[i], o, [&](const Hit& x) { return ok(x, L); }))
                return true;
        }
        return false;
    }
    // the rows of a string of L bytes by its hash alone (an estimate), 0: not listed
    u64 guess(u64 g, u64 y) const {
        Hit o;
        return probe(S, h->lines, g, y, o, [](const Hit&) { return true; }) ? o.n : 0;
    }
};
}  // namespace ilogs_search
