// Which strings of 8 bytes occur, and the bytes before every string of up to 3 (typos.bin, optional): cuts the search
// for strings with typos early (fuzzy.hpp)
#pragma once
#include "index/shard.hpp"
namespace ilogs_search {
constexpr u64 TY_MAGIC = 0x31736f7079746c69ULL;  // "iltypos1"
struct TyHeader {
    u64 magic = TY_MAGIC, n = 0, words = 0, syms = 0, ent = 0, pad[3] = {};
};  // then u64 filter[words], u8 number of each byte (256; 255: not in the text), u32 first entry of each string
    // (firsts), the entries
struct TyNext {
    uint32_t lo, n, hi;
};  // byte c before a string: the rows of both together. hi: c 8 | lo >> 32 (12) | n >> 32 (12)
struct Typos {
    Region r;
    const TyHeader* h = nullptr;
    const u64* F = nullptr;
    const u8* num = nullptr;
    const uint32_t* at = nullptr;
    const TyNext* e = nullptr;
    static u64 firsts(u64 S) { return S + S * S + S * S * S + 1; }
    void open(const std::string& dir, bool ram, u64 n) {
        const std::string f = dir + "/typos.bin";
        if (access(f.c_str(), F_OK))
            return;
        r.open_file(f, ram);
        set(r.p);
        if (r.n < 64 || h->magic != TY_MAGIC || h->n != n || r.n < bytes(*h))
            throw std::runtime_error("bad " + f);
    }
    static u64 bytes(const TyHeader& h) {
        return 64 + 8 * h.words + 256 + (firsts(h.syms) + 1) / 2 * 8 + h.ent * sizeof(TyNext);
    }
    void set(const u8* p) {
        h = (const TyHeader*)p;
        F = (const u64*)(h + 1);
        num = (const u8*)(F + h->words);
        at = (const uint32_t*)(num + 256);
        e = (const TyNext*)(at + (firsts(h->syms) + 1) / 2 * 2);
    }
    explicit operator bool() const { return h; }
    // words of the filter for a text of n bytes. Option of the builders: TYPOS_BITS (bits per byte of text, 0.34)
    static u64 filter_words(u64 n) {
        const char* v = getenv("TYPOS_BITS");
        return ((u64)(n * (v ? atof(v) : 0.34) / 256) + 4) * 4;
    }
    // 8 bytes set one bit, so a string that occurs always has its bit, and about a fourth of the others. The place of
    // its 256 bits depends on all bytes but the fifth: one look there tells which bytes can stand between four and
    // three given ones
    static u64 place(u64 w, u64 words, u32& x) {
        w &= ~(255ULL << 32);
        w *= 0x9E3779B97F4A7C15ULL;
        w ^= w >> 32;
        w *= 0xD6E8FEB86659FD93ULL;
        x = (u32)(w ^ w >> 24) & 0xF8;
        return 4 * reduce(w, words / 4);
    }  // x: byte c has bit c ^ x
    u64 place(u64 w, u32& x) const { return place(w, h->words, x); }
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
    // the string of len (1 to 3) bytes whose first byte is the lowest of x
    u64 id(u64 x, int len) const {
        const u64 S = h->syms;
        u64 i = 0;
        for (int k = 0; k < len; k++)
            i = i * S + num[x >> 8 * k & 255];
        return i + (len > 1 ? S : 0) + (len > 2 ? S * S : 0);
    }
    // byte c before string number i, or null
    const TyNext* find(u64 i, u8 c) const {
        const TyNext *a = e + at[i], *b = e + at[i + 1];
        const TyNext* x = std::lower_bound(a, b, c, [](const TyNext& t, u8 c) { return (u8)(t.hi >> 24) < c; });
        return x < b && x->hi >> 24 == c ? x : nullptr;
    }
    static u64 lo(const TyNext& t) { return (u64)(t.hi >> 12 & 4095) << 32 | t.lo; }
    static u64 rows(const TyNext& t) { return (u64)(t.hi & 4095) << 32 | t.n; }
};
}  // namespace ilogs_search
