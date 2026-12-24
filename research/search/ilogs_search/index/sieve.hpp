// sieve.bin (optional, ilogs_sieve): which pieces of g bytes the text of a segment has, so that a query over many
// segments asks only those that can hold its strings. Answers "no" or "maybe" in one read of memory per piece, and the
// reads of all segments wait together; a "no" saves every lookup in that segment.
//
// Not every piece is stored: of every w pieces that follow each other in an event, the one with the lowest hash
// (letters A-Z count as a-z, so the same file serves searches that ignore case). A string of at least g + w - 1 bytes
// that occurs in the text has such a run of w pieces, so the lowest of each of its runs must be stored. Shorter
// strings are never refused.
// Layout: SieveHeader, then `blocks` blocks of 64 bytes; a piece sets 6 bits of the block that its hash names.
#pragma once
#include "core/files.hpp"

namespace ilogs_search {

struct SieveHeader {
    u64 magic = MAGIC, n = 0, blocks = 0, g = 8, w = 1, pieces = 0, unused[2] = {};
    static constexpr u64 MAGIC = 0x3145564549535146ULL;
};
static_assert(sizeof(SieveHeader) == 64, "sieve.bin");

struct Sieve {
    Region file;
    const SieveHeader* h = nullptr;
    const u64* block = nullptr;
    void open(const std::string& dir, bool ram, u64 n) {
        const std::string p = dir + "/sieve.bin";
        if (access(p.c_str(), F_OK) != 0)
            return;
        file.open_file(p, ram);
        const SieveHeader* x = (const SieveHeader*)file.p;
        if (file.n < sizeof(SieveHeader) || x->magic != SieveHeader::MAGIC || x->n != n || !usable(x->g, x->w) ||
            file.n != sizeof(SieveHeader) + x->blocks * 64 || !x->blocks)
            return;  // of another text, or of a layout that is not read: as if it had not been built
        h = x;
        block = (const u64*)(file.p + sizeof(SieveHeader));
    }
    explicit operator bool() const { return h != nullptr; }
    static bool usable(u64 g, u64 w) { return g >= 4 && g <= 8 && w >= 1 && w <= 16; }

    static u8 fold(u8 c) { return c >= 'A' && c <= 'Z' ? c | 32 : c; }
    static u64 mix(u64 x) {
        x ^= x >> 33;
        x *= 0xFF51AFD7ED558CCDULL;
        x ^= x >> 33;
        x *= 0xC4CEB9FE1A85EC53ULL;
        return x ^ (x >> 33);
    }
    // The stored pieces of p[0, m), a stretch of text without the separators of events: f(hash) for the lowest of
    // every w pieces in a row (once where the same piece is the lowest of several runs in a row). plain: only runs
    // that are all ASCII, for a search that ignores case (which other bytes count as letters there is not ours to
    // say, and a byte in another case changes which piece of its run is the lowest)
    template <class F> static void lowest(const u8* p, u64 m, u64 g, u64 w, bool plain, F f) {
        if (m < g + w - 1)
            return;
        const u64 mask = g == 8 ? ~0ULL : (1ULL << 8 * g) - 1;
        u64 v = 0, high = 0, ring[16], bad[16], last = 0;
        bool any = false;
        for (u64 i = 0; i < m; i++) {
            v = (v << 8 | fold(p[i])) & mask;
            high = (high << 8 | (p[i] >= 128)) & mask;
            if (i + 1 < g)
                continue;
            const u64 j = i + 1 - g;  // the piece that ends here
            ring[j % w] = mix(v);
            bad[j % w] = high;
            if (j + 1 < w)
                continue;
            u64 best = 0;
            for (u64 k = 1; k < w; k++)
                if (ring[k] < ring[best])
                    best = k;
            if (any && ring[best] == last)
                continue;
            last = ring[best];
            any = true;
            u64 other = 0;
            for (u64 k = 0; k < w; k++)
                other |= bad[k];
            if (!plain || !other)
                f(mix(~last));  // the lowest hashes are all small: mixed again, they are spread evenly
        }
    }
    const u64* line(u64 x) const { return block + 8 * reduce(x, h->blocks); }
    void fetch(u64 x) const { hint(line(x)); }
    // 6 bits of the 512 of a block, from bits of the hash that do not choose the block
    template <class F> static void bits(u64 x, F f) {
        u64 y = x * 0x9E3779B97F4A7C15ULL;
        y ^= y >> 32;
        for (int k = 0; k < 6; k++, y >>= 9)
            f(y & 511);
    }
    bool has(u64 x) const {
        const u64* b = line(x);
        bool all = true;
        bits(x, [&](u64 i) { all &= b[i >> 6] >> (i & 63) & 1; });
        return all;
    }
};

// The pieces of a query's strings, hashed once for all segments, and which segments they leave.
//   clause: one of its strings must occur (the query needs every clause). A clause with a string too short for the
//   sieve refuses nothing.
struct Sieved {
    struct Str {
        u32 from, to;  // its hashes in h
    };
    struct Clause {
        std::vector<Str> strs;
    };
    u64 g = 0, w = 0;
    bool plain = false;
    std::vector<u64> h;
    std::vector<Clause> clauses;
    static constexpr size_t MOST = 8;  // pieces asked per string: each is a read per segment
    // false: the clause can refuse nothing, and is left out
    bool add(const Strs& any) {
        Clause c;
        const size_t was = h.size();
        for (auto& x : any) {
            const u32 a = (u32)h.size();
            Sieve::lowest((const u8*)x.data(), x.size(), g, w, plain, [&](u64 y) { h.push_back(y); });
            if (h.size() == a) {
                h.resize(was);
                return false;
            }
            few(a);
            c.strs.push_back({a, (u32)h.size()});
        }
        if (c.strs.empty())
            return false;
        clauses.push_back(std::move(c));
        return true;
    }
    // A string with up to `typos` bytes added, dropped or replaced: cut into stretches of g + w - 1 bytes, all but
    // `typos` of them are in the text as they are, each with its lowest piece. False: too short to refuse anything
    bool add_typos(const std::string& x, int typos) {
        const u64 len = g + w - 1;
        if (typos < 0 || x.size() / len <= (u64)typos)
            return false;
        for (u64 a = 0; a + len <= x.size(); a += len)
            Sieve::lowest((const u8*)x.data() + a, len, g, w, false, [&](u64 y) { fuzzy.push_back(y); });
        spare = typos;
        return true;
    }
    std::vector<u64> fuzzy;
    int spare = 0;
    // An expression: every match holds all strings of one of the ways (they are given with A-Z as a-z). False: a way
    // has no string that is long enough, so nothing can be refused
    bool add_ways(const std::vector<Strs>& all) {
        const size_t was = h.size();
        std::vector<Clause> v;
        for (auto& strs : all) {
            Clause c;
            for (auto& x : strs) {
                const u32 a = (u32)h.size();
                Sieve::lowest((const u8*)x.data(), x.size(), g, w, false, [&](u64 y) { h.push_back(y); });
                if (h.size() == a)
                    continue;
                few(a);
                c.strs.push_back({a, (u32)h.size()});
            }
            if (c.strs.empty()) {
                h.resize(was);
                return false;
            }
            v.push_back(std::move(c));
        }
        ways = std::move(v);
        return !ways.empty();
    }
    std::vector<Clause> ways;  // of each: all its strings
    bool empty() const { return clauses.empty() && fuzzy.empty() && ways.empty(); }
    void few(u32 a) {  // at most MOST pieces of the string whose hashes start at h[a], spread over it
        const size_t n = h.size() - a;
        if (n <= MOST)
            return;
        for (size_t k = 0; k < MOST; k++)
            h[a + k] = h[a + k * (n - 1) / (MOST - 1)];
        h.resize(a + MOST);
    }
    void fetch(const Sieve& s) const {
        for (u64 x : h)
            s.fetch(x);
        for (u64 x : fuzzy)
            s.fetch(x);
    }
    // true: no event of the segment can match
    bool refuses(const Sieve& s) const {
        for (auto& c : clauses) {
            bool one = false;
            for (auto& x : c.strs) {
                bool all = true;
                for (u32 i = x.from; i < x.to; i++)
                    all &= s.has(h[i]);  // no early end: the reads of all pieces wait together
                if (all) {
                    one = true;
                    break;
                }
            }
            if (!one)
                return true;
        }
        int lost = 0;
        for (u64 x : fuzzy)
            lost += !s.has(x);
        if (lost > spare)
            return true;
        for (auto& c : ways) {
            bool all = true;
            for (auto& x : c.strs)
                for (u32 i = x.from; i < x.to; i++)
                    all &= s.has(h[i]);
            if (all)
                return false;
        }
        return !ways.empty();
    }
};

}  // namespace ilogs_search
