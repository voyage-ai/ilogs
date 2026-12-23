// Lists of events for frequent words (words.bin, fsx_words), for ranking by words (BM25). A word: a run of letters, digits, _ and bytes >= 128, 2 to 64 bytes, ASCII letters in
// lower case. Stored for words in at least MIN events; events of rarer words are found through the text index. Per event one byte: the BM25 factor
// tf / (tf + K1 (1 - B + B bytes / mean bytes)), rounded to 1/255 (at least 1). Blocks of 128 events: difference coded, fixed width, with the largest factor of the block.
//  header | dictionary (hash 64 bits, sorted; list start, events; word text start) | word texts | block table | data
#pragma once
#include "fsx.hpp"
#include <cmath>
namespace fsx {
constexpr u64 WD_MAGIC = 0x3164726f77736c69ULL; constexpr double WK1 = 1.2, WB = 0.3; constexpr u32 WBLK = 128;
struct WdHeader { u64 magic = WD_MAGIC, nwords = 0, nblocks = 0, texts = 0, data = 0, min = 0, ndocs = 0, pad = 0; };
struct WdWord { u64 h; u64 block; u32 df; u32 text; };                // block: index of its first block
struct WdBlock { u32 first, last; u64 at : 40, bits : 8, most : 8; };  // at: byte offset in data; n = 128 except in a word's last block
static inline bool wchar(u8 c) { return isalnum(c) || c == '_' || c >= 128; }
static inline u8 wfactor(double tf, double len, double mean) { return (u8)std::max(1.0, std::ceil(255.0 * tf / (tf + WK1 * (1 - WB + WB * len / mean)) - 1e-9)); }
static inline u64 whash(const u8* p, u32 n) { return ht_hash(p, n) | 1; }
// JSON escapes separate words: \\n, \\r, \\t and \\uXXXX. bytes of the escape at p (a backslash), 1 when it is none
static inline u32 escape_len(const u8* p, u64 left) { if (left > 1 && (p[1] == 'n' || p[1] == 'r' || p[1] == 't')) return 2; if (left > 5 && p[1] == 'u' && isxdigit(p[2]) && isxdigit(p[3]) && isxdigit(p[4]) && isxdigit(p[5])) return 6; return 1; }
// f(offset, length) for the words of a text
template <class F> static inline void each_word(const u8* p, u64 n, F f) { u64 i = 0; while (i < n) { while (i < n && !wchar(p[i])) i += p[i] == '\\' ? escape_len(p + i, n - i) : 1; const u64 a = i; while (i < n && wchar(p[i])) i++; if (i > a && i - a >= 2 && i - a <= 64) f(a, (u32)(i - a)); } }
// a word can start at p[i]; p holds at least the 6 bytes before it, or starts with the event's separator
static inline bool word_starts(const u8* p, u64 i, u64 n) {
    if (!i) return true; if (p[i - 1] == '\\') return escape_len(p + i - 1, n - i + 1) == 1; if (!wchar(p[i - 1]) || p[i - 1] == 0xFF) return true;
    return (i >= 2 && p[i - 2] == '\\' && escape_len(p + i - 2, 2) == 2) || (i >= 6 && p[i - 6] == '\\' && escape_len(p + i - 6, 6) == 6);
}
struct Words {
    Region r; const WdHeader* h = nullptr; const WdWord* w = nullptr; const u8* tx = nullptr; const WdBlock* b = nullptr; const u8* d = nullptr;
    void open(const std::string& dir, bool ram, u64 ndocs) { if (access((dir + "/words.bin").c_str(), F_OK)) return; r.open_file(dir + "/words.bin", ram); h = (const WdHeader*)r.p; if (h->magic != WD_MAGIC || h->ndocs != ndocs) throw std::runtime_error("bad words.bin " + dir);
        w = (const WdWord*)(r.p + sizeof(WdHeader)); tx = (const u8*)(w + h->nwords); b = (const WdBlock*)(tx + (h->texts + 15) / 16 * 16); d = (const u8*)(b + h->nblocks); }
    const WdWord* find(const std::string& x) const { if (!h) return nullptr; const u64 q = whash((const u8*)x.data(), (u32)x.size()); const WdWord* e = std::lower_bound(w, w + h->nwords, q, [](const WdWord& a, u64 v) { return a.h < v; });
        for (; e < w + h->nwords && e->h == q; e++) { const u8* t = tx + e->text; if (t[0] == x.size() && !memcmp(t + 1, x.data(), x.size())) return e; } return nullptr; }
    // events of block k of a list with n events in it; 64 bits are read at a time (the data ends with padding)
    struct Unpack { alignas(64) u8 at[26][64]; alignas(64) u32 by[26][16]; Unpack() { for (int z = 0; z < 26; z++) for (int i = 0; i < 16; i++) { by[z][i] = (i * z) & 7; for (int b = 0; b < 4; b++) at[z][4 * i + b] = (u8)std::min(63, (i * z >> 3) + b); } } };
    static const Unpack& unpack() { static const Unpack u; return u; }
    // doc has room for WBLK + 16
    static u32 decode(const WdBlock& k, const u8* data, u32 n, u32* doc, const u8*& fac) { const u8* p = data + k.at; const u32 z = k.bits; u32 v = k.first; doc[0] = v; const u64 mask = z >= 32 ? 0xFFFFFFFFULL : (1ULL << z) - 1; fac = p + ((u64)(n - 1) * z + 7) / 8;
        if (n == WBLK && z <= 25) {  // 16 at a time: their bits start at a whole byte (2 z bytes for 16 numbers)
            const Unpack& U = unpack(); const __m512i P = _mm512_load_si512(U.at[z]), S = _mm512_load_si512(U.by[z]), M = _mm512_set1_epi32((int)mask), I = _mm512_set1_epi32(1), O = _mm512_setzero_si512(); __m512i last = _mm512_set1_epi32((int)v);
            for (u32 i = 1; i < n; i += 16, p += 2 * z) { __m512i x = _mm512_permutexvar_epi8(P, _mm512_loadu_si512(p)); x = _mm512_add_epi32(_mm512_and_si512(_mm512_srlv_epi32(x, S), M), I);
                x = _mm512_add_epi32(x, _mm512_alignr_epi32(x, O, 15)); x = _mm512_add_epi32(x, _mm512_alignr_epi32(x, O, 14)); x = _mm512_add_epi32(x, _mm512_alignr_epi32(x, O, 12)); x = _mm512_add_epi32(x, _mm512_alignr_epi32(x, O, 8)); x = _mm512_add_epi32(x, last); _mm512_storeu_si512(doc + i, x); last = _mm512_permutexvar_epi32(_mm512_set1_epi32(15), x); }
            return n; }
        for (u32 i = 1; i < n; i++) { const u64 bit = (u64)(i - 1) * z; u64 x; memcpy(&x, p + (bit >> 3), 8); v += (u32)((x >> (bit & 7)) & mask) + 1; doc[i] = v; } fac = p + ((u64)(n - 1) * z + 7) / 8; return n; }
};
}  // namespace fsx
