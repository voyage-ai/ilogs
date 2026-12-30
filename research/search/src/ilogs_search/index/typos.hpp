// Which strings of 8 bytes occur, and the bytes before every string of up to 3 (typos.bin, optional): cuts the search
// for strings with typos early (fuzzy.hpp)
#pragma once
#include "index/shard.hpp"
#include <fstream>
namespace ilogs_search {
constexpr u64 TY_MAGIC = 0x32736f7079746c69ULL;  // "iltypos2"
// "iltypos1": ignored, as if there were no file, until ilogs_typos has run
constexpr u64 TY_OLD = 0x31736f7079746c69ULL;
struct TyHeader {
    u64 magic = TY_MAGIC, n = 0, words = 0, syms = 0, ent = 0, pad[3] = {};
};  // then from byte 4096 on u64 filter[words], u64 split[SPLIT], u8 number of each byte (256; 255: not in the text),
    // u32 first entry of each string (firsts), the entries
struct TyNext {
    uint32_t lo, n, hi;
};  // byte c before a string: the rows of both together. hi: c 8 | lo >> 32 (12) | n >> 32 (12)
struct Typos {
    Region r;
    const TyHeader* h = nullptr;
    const u64 *F = nullptr, *split = nullptr;
    const u8* num = nullptr;
    const uint32_t* at = nullptr;
    const TyNext* e = nullptr;
    static u64 firsts(u64 S) { return S + S * S + S * S * S + 1; }
    void open(const std::string& dir, bool ram, u64 n) {
        const std::string f = dir + "/typos.bin";
        if (access(f.c_str(), F_OK))
            return;
        u64 magic = 0;
        std::ifstream(f, std::ios::binary).read((char*)&magic, 8);
        if (magic == TY_OLD)
            return Region::left_aside(f);
        r.open_file(f, ram);
        if (r.n < PAGE)
            throw std::runtime_error(Region::unfit(f));
        set(r.p);
        if (h->magic != TY_MAGIC || h->n != n || r.n < bytes(*h))
            throw std::runtime_error(Region::unfit(f));
        h = (const TyHeader*)r.held(0, sizeof(TyHeader));
        num = r.held(num - r.p, 256);
        split = (const u64*)r.held((const u8*)split - r.p, SPLIT * 8);
    }
    static u64 bytes(const TyHeader& h) {
        return PAGE + 8 * (h.words + SPLIT) + 256 + (firsts(h.syms) + 1) / 2 * 8 + h.ent * sizeof(TyNext);
    }
    void set(const u8* p) {
        h = (const TyHeader*)p;
        F = (const u64*)(p + PAGE);
        split = F + h->words;
        num = (const u8*)(split + SPLIT);
        at = (const uint32_t*)(num + 256);
        e = (const TyNext*)(at + (firsts(h->syms) + 1) / 2 * 2);
    }
    explicit operator bool() const { return h; }
    // The filter is cut into pages, as a search looks up hundreds of strings that share their first 4 bytes: the page
    // follows from these. So that no page gets much fuller than others, first bytes with more than MOST different
    // strings have 2, 4, 8 .. pages, by the other bytes: split has 4 bits for each hash of 4 bytes, how many times two
    static constexpr u64 PAGE = 4096, SPLIT_BITS = 19, SPLIT = (1ULL << SPLIT_BITS) / 16, MOST = 500;
    // words of the filter for a text of n bytes. Option of the builders: TYPOS_BITS (bits per byte of text, 0.34)
    static u64 filter_words(u64 n) {
        const char* v = getenv("TYPOS_BITS");
        return ((u64)(n * (v ? atof(v) : 0.34) / (8 * PAGE)) + 1) * (PAGE / 8);
    }
    static constexpr u64 K1 = 0x9E3779B97F4A7C15ULL, K2 = 0xD6E8FEB86659FD93ULL;
    static u64 group(u64 w) {  // hash of the first 4 bytes
        w = (w & 0xFFFFFFFF) * K1;
        return w ^ w >> 32;
    }
    static u32 splits(const u64* split, u64 group) {
        const u64 i = group >> (64 - SPLIT_BITS);
        return split[i / 16] >> (4 * (i % 16)) & 15;
    }
    // 8 bytes set one bit, so a string that occurs always has its bit, and about a fourth of the others. The place of
    // its 256 bits depends on all bytes but the fifth: one look there tells which bytes can stand between four and
    // three given ones
    static u64 place(u64 w, u64 words, const u64* split, u32& x) {
        const u64 g = group(w), all = (g ^ w >> 40) * K2, part = all >> 40 & ((1ULL << splits(split, g)) - 1);
        x = (u32)(all >> 32) & 0xF8;
        return reduce((g + part) * K2, words / (PAGE / 8)) * (PAGE / 8) + 4 * (all >> 57);
    }  // x: byte c has bit c ^ x
    u64 place(u64 w, u32& x) const { return place(w, h->words, split, x); }
    // for q with 8 bytes or more: f(place, x, fifth byte) for every 8 bytes, until it says false
    template <class F> bool eights(const u8* q, size_t m, F f) const {
        for (size_t i = 0; i + 8 <= m; i++) {
            u64 w;
            u32 x;
            memcpy(&w, q + i, 8);
            const u64 at = place(w, x);
            if (!f(at, x, q[i + 4]))
                return false;
        }
        return true;
    }
    static void ask_eights(const Typos& t, const u8* q, size_t m) {
        t.eights(q, m, [&](u64 at, u32 x, u8 c) {
            hint(t.F + at + ((c ^ x) >> 6));
            return true;
        });
        all_asked();
    }
    static bool eights_occur(const Typos& t, const u8* q, size_t m) {
        return t.eights(q, m, [&](u64 at, u32 x, u8 c) {
            also_read(t.F + at + ((c ^ x) >> 6));
            return t.has(at, x, c);
        });
    }
    // the bytes at a place, bit c for byte c
    __m256i set(u64 at, u32 x) const {
        __m256i v = _mm256_loadu_si256((const __m256i*)(F + at));
        if (x & 128)
            v = _mm256_permute4x64_epi64(v, 0x4E);
        return _mm256_shuffle_epi8(v, _mm256_xor_si256(_mm256_set1_epi8((char)(x >> 3 & 15)),
                                                       _mm256_broadcastsi128_si256(_mm_setr_epi8(
                                                           0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15))));
    }
    bool has(u64 at, u32 x, u8 c) const {
        const u32 b = c ^ x;
        return F[at + (b >> 6)] >> (b & 63) & 1;
    }
    // the string of len (1 to 3) bytes whose first byte is the lowest of x. Those that differ in the first byte only
    // follow each other: a search puts a byte before a string, and then before each of the strings that this gave
    u64 id(u64 x, int len) const {
        const u64 S = h->syms;
        u64 i = 0;
        for (int k = len; k-- > 0;)
            i = i * S + num[x >> 8 * k & 255];
        return i + (len > 1 ? S : 0) + (len > 2 ? S * S : 0);
    }
    // byte c before string number i, or null
    const TyNext* find(u64 i, u8 c) const {
        const TyNext *a = e + at[i], *b = e + at[i + 1];
        also_read(at + i);
        if (a < b)
            hint_pages(a, (b - a) * sizeof *a);
        const TyNext* x = std::lower_bound(a, b, c, [](const TyNext& t, u8 c) { return (u8)(t.hi >> 24) < c; });
        return x < b && x->hi >> 24 == c ? x : nullptr;
    }
    static u64 lo(const TyNext& t) { return (u64)(t.hi >> 12 & 4095) << 32 | t.lo; }
    static u64 rows(const TyNext& t) { return (u64)(t.hi & 4095) << 32 | t.n; }
};
}  // namespace ilogs_search
