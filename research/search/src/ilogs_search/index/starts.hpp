// Where a backward search starts (starts.bin): for every string of some lengths up to 32 bytes that is in listed.bin,
// the page there and the 64 bytes in which its block begins. The search for a pattern starts at the longest of its ends
// that is listed. An entry has no text, only some bits of a hash: the block tells whether it is the string, and has its
// rows, so that a lookup takes two waits for memory, and those of all lengths overlap.
#pragma once
#include "core/files.hpp"
#include "index/tree.hpp"  // ht_mix

namespace ilogs_search {
constexpr u64 SB_MAGIC = 0x3374726174736c69ULL;  // "ilstart3"
struct SbHeader {
    u64 magic = SB_MAGIC, n = 0, lines = 0, ent = 0, pages = 0, lens = 0, bits = 0, pad = 0;
};  // lens: bit L set: strings of L bytes; bits: of a place. Then lines of 64 bytes:
// 12 entries, first a byte of each: 1 to 255 by the hash, 0: empty | per entry a u32: the place (page * 64 + line in
// it), above it further bits of the hash | u32: a string that finds its line full goes to the next one, and the lines
// that it passes keep one of 32 bits chosen by its hash, so that a search goes on only for such strings
struct Starts {
    static constexpr u32 LENS[] = {1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 32}, MOST_LENS = sizeof LENS / sizeof *LENS,
                         PER = 12;
    // a listed string of so many bytes or more is nearly always on the page of its beginning of the next shorter length
    static constexpr u32 FROM = 9, SURE = 16;  // SURE: so nearly always that nothing else is fetched meanwhile
    Region r;
    const SbHeader* h = nullptr;
    const u8* S = nullptr;
    u32 len[MOST_LENS], nlen = 0;  // the lengths of 4 bytes or more, from the longest: those that a search starts with
    static u64 hash(const u8* p, u32 L) {
        u64 x, y;
        if (L >= 8) {
            memcpy(&x, p, 8);
            memcpy(&y, p + L - 8, 8);
        } else if (L < 4) {
            x = 0;
            memcpy(&x, p, L);
            y = x;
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
    static u8 first(u64 g) { return (u8)(1 + (g & 255) % 255); }
    static u32 further(u64 g, u32 bits) { return bits == 32 ? 0 : (u32)(g >> 8) << bits; }
    static u32 passed(u64 g) { return 1u << (g >> 40 & 31); }
    static u32 word(const u8* line, u32 j) {
        u32 x;
        memcpy(&x, line + PER + 4 * j, 4);
        return x;
    }
    const u8* line(u64 g) const { return S + 64 * reduce(g, h->lines); }
    // f(place) for the entries with the bits of g, from its line x on, until it returns true; false: it never did
    template <class F> bool each(u64 g, const u8* x, F f) const {
        const u32 bits = (u32)h->bits;
        for (;;) {
            also_read(x);
            u32 same = _mm_cmpeq_epi8_mask(_mm_loadu_si128((const __m128i*)x), _mm_set1_epi8((char)first(g))) &
                       ((1u << PER) - 1);
            for (; same; same &= same - 1) {
                const u32 y = word(x, (u32)__builtin_ctz(same));
                if (bits < 32 && y >> bits << bits != further(g, bits))
                    continue;
                if (f(bits < 32 ? y & ((1u << bits) - 1) : y))
                    return true;
            }
            if (!(word(x, PER) & passed(g)))
                return false;
            x = x + 64 == S + 64 * h->lines ? S : x + 64;
        }
    }
    bool has(u32 L) const { return h && L <= 32 && h->lens >> L & 1; }
    // A partial length has an entry only when the prefix does not
    // already name its block. Query the key and the prefix together.
    bool partial(size_t m) const { return h && m > 8 && m <= 32 && (h->pad >> 63) && (h->pad >> m & 1); }
    static constexpr u32 NONE = ~0u;
    // the first such place, or NONE
    u32 place(u64 g, const u8* x) const {
        u32 at = NONE;
        each(g, x, [&](u32 y) {
            at = y;
            return true;
        });
        return at;
    }
    // to be open before: listed.bin with so many pages
    void open(const std::string& f, bool ram, u64 n, u64 pages) {
        if (access(f.c_str(), F_OK))
            return;
        r.open_file(f, ram);
        const SbHeader* const x = (const SbHeader*)r.p;
        if (r.n < 64 || x->magic != SB_MAGIC || x->n != n || x->pages != pages || r.n < 64 + x->lines * 64)
            throw std::runtime_error(Region::unfit(f));
        h = (const SbHeader*)r.held(0, sizeof(SbHeader));
        S = r.p + sizeof(SbHeader);
        for (u32 L = 32; L >= 4; L--)
            if (h->lens >> L & 1)
                len[nlen++] = L;
    }
    explicit operator bool() const { return h; }
};
}  // namespace ilogs_search
