// fsx: FM-index shard for exact substring search (count, locate, snippets) over a byte text.
//
// One shard = the text T of a group of documents, each doc stored as 0xFF + UTF-8 bytes, then one 0xFA sentinel
// (same layout as infini-gram mini's text_data.sdsl; 0xFA and 0xFF never occur in UTF-8). Files of a shard dir:
//   hdr.bin   Header (n, sample rate, C array, Huffman wavelet tree shape)
//   wt.bin    wavelet tree bitvectors over BWT(T), all nodes concatenated, as 64-byte lines {u64 ones-before, 7 x u64 bits}
//             so rank1 touches one cache line
//   samp.bin  samp_mode 0: SA samples SA[k*s] for k = 0..(n-1)/s, sb bytes each (little endian)
//             samp_mode 1: text positions k*s, ordered by their row; marks.bin = bitvector (Line layout) over rows,
//             1 where the row's text position is a multiple of s, so locate needs at most s-1 LF steps
//   text.bin  T itself (snippets are read here directly instead of being decoded with LF steps); or parts.txt = lines
//             "text_base meta_base PREFIX" naming the prepare parts PREFIX.text / PREFIX.meta that hold T and the
//             metadata (the final 0xFA sentinel is not stored)
//   doff.bin  u64 start of each document in T (its 0xFF byte); meta.bin / moff.bin: one JSON line per document + u64 offsets
// Build: libsais (OpenMP) suffix array, BWT and samples in parallel from the SA, wavelet tree built in parallel (byte
// histograms per block give every thread its write offset in every node).
#pragma once
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include "zstd.h"
#include <queue>
#include <array>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>
#include <vector>
#include <omp.h>
#include "pool.hpp"

namespace fsx {

using u8 = uint8_t;
using u64 = uint64_t;

struct Line {
    u64 cnt;   // ones in all earlier lines of this node
    u64 w[7];  // 448 payload bits
};
static_assert(sizeof(Line) == 64, "line");
constexpr u64 LB = 448;

static inline u64 rank1(const Line* L, u64 i) {  // ones in [0, i)
    const Line& l = L[i / LB];
    const u64 o = i % LB, w = o >> 6, b = o & 63;
    u64 r = l.cnt;
    for (u64 k = 0; k < w; k++) r += __builtin_popcountll(l.w[k]);
    if (b) r += __builtin_popcountll(l.w[w] & ((1ULL << b) - 1));
    return r;
}

// bit i and rank1(i) from the same line
static inline u64 bit_rank1(const Line* L, u64 i, u64& bit) {
    const Line& l = L[i / LB];
    const u64 o = i % LB, w = o >> 6, b = o & 63;
    u64 r = l.cnt;
    for (u64 k = 0; k < w; k++) r += __builtin_popcountll(l.w[k]);
    if (b) r += __builtin_popcountll(l.w[w] & ((1ULL << b) - 1));
    bit = (l.w[w] >> b) & 1;
    return r;
}

// 4-ary wavelet tree (Header.arity == 4): a node stores one 2-bit digit per symbol; a 64-byte line holds the counts of
// digits 0, 1, 2 in all earlier lines of the node (40 bits each, packed in h[0..1]; digit 3 = 192 * line - the rest) and
// 192 digits (6 words of 32). Half the levels of the binary tree, so half the dependent cache misses (disk reads when cold)
// per pattern byte; rank of a digit in a word = popcount of a match mask.
struct Line4 {
    u64 h[2];
    u64 w[6];
};
static_assert(sizeof(Line4) == 64, "line4");
constexpr u64 LB4 = 192;
constexpr u64 M40 = (1ULL << 40) - 1, EVEN = 0x5555555555555555ULL;
static inline u64 l4_cnt(const Line4& l, u64 line, u64 c) {
    const u64 c0 = l.h[0] & M40, c1 = (l.h[0] >> 40) | ((l.h[1] & 0xFFFF) << 24), c2 = l.h[1] >> 16;
    return c == 0 ? c0 : c == 1 ? c1 : c == 2 ? c2 : line * LB4 - c0 - c1 - c2;
}
static inline void l4_set(Line4& l, u64 c0, u64 c1, u64 c2) {
    l.h[0] = (c0 & M40) | (c1 << 40);
    l.h[1] = ((c1 >> 24) & 0xFFFF) | (c2 << 16);
}
static inline u64 match4(u64 x, u64 c) {  // bit 2j set iff digit j of x == c
    const u64 y = x ^ (EVEN * c);
    return ~(y | (y >> 1)) & EVEN;
}
static inline u64 rank4(const Line4* L, u64 i, u64 c) {  // digits c in [0, i)
    const u64 li = i / LB4, o = i % LB4, w = o >> 5, b = o & 31;
    const Line4& l = L[li];
    u64 r = l4_cnt(l, li, c);
    for (u64 k = 0; k < w; k++) r += __builtin_popcountll(match4(l.w[k], c));
    if (b) r += __builtin_popcountll(match4(l.w[w], c) & ((1ULL << (2 * b)) - 1));
    return r;
}
static inline u64 digit_rank4(const Line4* L, u64 i, u64& c) {  // digit at i and its rank
    const u64 o = i % LB4;
    c = (L[i / LB4].w[o >> 5] >> (2 * (o & 31))) & 3;
    return rank4(L, i, c);
}

// 16-ary wavelet tree (Header.arity == 16): one 4-bit digit per symbol and node, about 1.2 levels per byte of English text
// instead of 2.4 (4-ary). A 256-byte block (4 lines, one page) holds the counts of digits 0..14 in all earlier blocks of
// the node (15 x 40 bits, byte-aligned; digit 15 = 352 * block - the rest) and 352 digits (22 words of 16).
struct Line16 {
    u8 c[80];
    u64 w[22];
};
static_assert(sizeof(Line16) == 256, "line16");
constexpr u64 LB16 = 352;
constexpr u64 NIB = 0x1111111111111111ULL;
static inline u64 l16_cnt(const Line16& l, u64 line, u64 c) {
    if (c < 15) { u64 v; memcpy(&v, l.c + 5 * c, 8); return v & M40; }
    u64 s = 0;
    for (int j = 0; j < 15; j++) { u64 v; memcpy(&v, l.c + 5 * j, 8); s += v & M40; }
    return line * LB16 - s;
}
static inline void l16_set(Line16& l, const u64* r) {
    memset(l.c, 0, sizeof(l.c));
    for (int j = 0; j < 15; j++) { const u64 v = r[j] & M40; memcpy(l.c + 5 * j, &v, 5); }
}
static inline u64 match16(u64 x, u64 c) {  // bit 4j set iff digit j of x == c
    const u64 y = x ^ (NIB * c);
    return ~(y | (y >> 1) | (y >> 2) | (y >> 3)) & NIB;
}
static inline u64 rank16(const Line16* L, u64 i, u64 c) {  // digits c in [0, i)
    const u64 li = i / LB16, o = i % LB16, w = o >> 4, b = o & 15;
    const Line16& l = L[li];
    u64 r = l16_cnt(l, li, c);
    for (u64 k = 0; k < w; k++) r += __builtin_popcountll(match16(l.w[k], c));
    if (b) r += __builtin_popcountll(match16(l.w[w], c) & ((1ULL << (4 * b)) - 1));
    return r;
}
static inline u64 digit_rank16(const Line16* L, u64 i, u64& c) {
    const u64 o = i % LB16;
    c = (L[i / LB16].w[o >> 4] >> (4 * (o & 15))) & 15;
    return rank16(L, i, c);
}

// Run-length BWT (Header.arity == 1), for repetitive text. wt.bin = super table | block pointers | blocks:
//  super table: for every 65536 rows, 256 x u64: count of each byte in all earlier rows (56 bits) << 8 | its index among the bytes
//    that occur in these rows (255: none; more than 255 distinct bytes: impossible, 0xFF.. is guarded at build time)
//  pointers: u32 per 1024 rows, in units of 16 bytes
//  block: u16 runs (0xFFFF: raw) | u16 number of local bytes | u16 counts of the local bytes since the start of the 65536 rows |
//    u8 run heads, u8 run lengths - 1 (a longer run is split)   or 1024 raw bytes
// A rank reads the super entry and the pointer (independent), then the block (a few adjacent lines).
constexpr u64 RSB = 65536;  // rows per block (1024 or 2048): Header.nlines, 0 = 1024
static inline u64 rl_supers(u64 n) { return n / RSB + 1; }
static inline u64 rl_blocks(u64 n, u64 RBL) { return n / RBL + 1; }
struct RlView {
    const u64* st = nullptr;
    const uint32_t* bp = nullptr;
    const u8* bk = nullptr;
    u64 RBL = 1024; uint32_t sh = 10;
    void init(const u8* p, u64 n, u64 rows) { RBL = rows ? rows : 1024; sh = 63 - __builtin_clzll(RBL); st = (const u64*)p; bp = (const uint32_t*)(st + 256 * rl_supers(n)); bk = (const u8*)bp + (rl_blocks(n, RBL) * 4 + 15) / 16 * 16; }
    // with marks: a block starts with u32 samples before the block, 4 x u16 samples up to the end of each quarter, one byte per sample (row within its
    // quarter; a quarter has 256 rows), padded to 2 bytes; the content follows. One place in memory then gives both the marks and the bytes of a row.
    bool marks = false;
    struct Mk { uint32_t base; uint16_t q[4]; u8 lo[1]; };
    inline const u8* start(u64 i) const { return bk + (u64)bp[(i >> sh)] * 16; }
    inline const u8* block(u64 i) const { const u8* p = start(i); return marks ? p + 12 + ((((const Mk*)p)->q[3] + 1) & ~1) : p; }
    // the run of a block that holds row o (o = rows of the block: one past the last run), and the rows before that run
    static inline uint32_t find_run(const u8* l, uint32_t nr, uint32_t o, uint32_t& at) {
        uint32_t k = 0; at = 0;
        const __m512i Z = _mm512_setzero_si512();
        for (; k < nr; k += 64) {
            const uint32_t left = nr - k; const __mmask64 in = left >= 64 ? ~0ULL : (1ULL << left) - 1;
            alignas(64) u64 g[8];
            const __m512i sum = _mm512_sad_epu8(_mm512_maskz_loadu_epi8(in, l + k), Z);  // rows - runs of every 8 runs
            const uint32_t t = std::min(left, 64u) + (uint32_t)_mm512_reduce_add_epi64(sum);
            if (at + t <= o) { at += t; continue; }
            _mm512_store_si512(g, sum);
            for (int j = 0;; j++) { const uint32_t w = (uint32_t)g[j] + 8; if (j == 7 || at + w > o) { k += 8 * j; break; } at += w; }  // (a group cut by the end of the block holds row o or is not reached)
            while (at + l[k] + 1u <= o) at += l[k++] + 1u;
            return k;
        }
        return nr;
    }
    // rows of runs [0, k) whose byte is c
    static inline u64 count_runs(const u8* h, const u8* l, uint32_t k, u8 c) {
        u64 r = 0;
        const __m512i C = _mm512_set1_epi8((char)c), Z = _mm512_setzero_si512();
        for (uint32_t x = 0; x < k; x += 64) {
            const uint32_t left = k - x; const __mmask64 in = left >= 64 ? ~0ULL : (1ULL << left) - 1;
            const __mmask64 m = _mm512_mask_cmpeq_epi8_mask(in, _mm512_maskz_loadu_epi8(in, h + x), C);
            if (m) r += (u64)__builtin_popcountll(m) + (u64)_mm512_reduce_add_epi64(_mm512_sad_epu8(_mm512_maskz_loadu_epi8(m, l + x), Z));
        }
        return r;
    }
    static inline u64 count_raw(const u8* h, uint32_t o, u8 c) {
        u64 r = 0; uint32_t k = 0;
        const __m512i C = _mm512_set1_epi8((char)c);
        for (; k + 64 <= o; k += 64) r += (u64)__builtin_popcountll(_mm512_cmpeq_epi8_mask(_mm512_loadu_si512(h + k), C));
        if (k < o) { const __mmask64 in = (1ULL << (o - k)) - 1; r += (u64)__builtin_popcountll(_mm512_mask_cmpeq_epi8_mask(in, _mm512_maskz_loadu_epi8(in, h + k), C)); }
        return r;
    }
    // occurrences of c among the first o rows of the block's content
    static inline u64 scan(const u8* b, uint32_t o, u8 c) {
        const uint32_t nr = ((const uint16_t*)b)[0], ns = ((const uint16_t*)b)[1];
        const u8* h = b + 4 + 2 * ns;
        if (nr == 0xFFFF) return count_raw(h, o, c);
        const u8* l = h + nr;
        uint32_t at; const uint32_t k = find_run(l, nr, o, at);
        return count_runs(h, l, k, c) + (k < nr && h[k] == c ? o - at : 0);
    }
    inline u64 rank(u8 c, u64 i) const {  // occurrences of c in rows [0, i)
        const u64 e = st[(i / RSB) * 256 + c];
        const uint32_t x = e & 255;
        if (x == 255) return e >> 8;
        const u8* b = block(i);
        return (e >> 8) + ((const uint16_t*)b)[2 + x] + scan(b, (uint32_t)(i & (RBL - 1)), c);
    }
    // byte of row i and its occurrences in the block before i; the rest of the rank is head(c, i), which reads another line
    inline u8 sym_in(u64 i, u64& in) const {
        const u8* b = block(i); const uint32_t nr = ((const uint16_t*)b)[0], o = (uint32_t)(i & (RBL - 1));
        const u8* h = b + 4 + 2 * ((const uint16_t*)b)[1];
        if (nr == 0xFFFF) { const u8 c = h[o]; in = count_raw(h, o, c); return c; }
        const u8* l = h + nr;
        uint32_t at; const uint32_t k = find_run(l, nr, o, at); const u8 c = h[k];
        in = count_runs(h, l, k, c) + (o - at);
        return c;
    }
    inline u64 head(u8 c, u64 i) const { const u64 e = st[(i / RSB) * 256 + c]; return (e >> 8) + ((const uint16_t*)block(i))[2 + (e & 255)]; }  // c occurs near i
    inline u8 sym(u64 i) const {
        const u8* b = block(i); const uint32_t nr = ((const uint16_t*)b)[0], o = (uint32_t)(i & (RBL - 1));
        const u8* h = b + 4 + 2 * ((const uint16_t*)b)[1];
        if (nr == 0xFFFF) return h[o];
        uint32_t at; return h[find_run(h + nr, nr, o, at)];
    }
    inline void pf1(u8 c, u64 i) const { __builtin_prefetch(st + (i / RSB) * 256 + c); __builtin_prefetch(bp + (i >> sh)); }
    inline void pf2(u64 i) const { const char* b = (const char*)start(i); for (int k = 0; k < (RBL > 1024 ? 9 : marks ? 6 : 5); k++) __builtin_prefetch(b + 64 * k); }
};
struct Node {
    u64 off;        // first line of this node in wt.bin
    u64 len;        // bits
    int32_t child[2];  // >= 0: internal node index; < 0: leaf, symbol = -child - 1
};

constexpr u64 MAGIC = 0x3178736674737866ULL;  // "fxstfsx1"
struct Header {
    u64 magic = MAGIC;
    u64 n = 0;          // |T| including the sentinel
    u64 s = 32;         // SA sample rate (rows k*s are sampled)
    u64 sb = 5;         // bytes per sample
    u64 ndocs = 0;
    u64 nlines = 0;     // lines in wt.bin
    u64 C[257] = {};    // C[c] = number of symbols < c in T
    u64 code[256] = {}; // Huffman code of c, bit d = branch at depth d
    uint32_t code_len[256] = {};
    uint32_t nnodes = 0;
    uint32_t samp_mode = 0;  // 0: SA-order samples (rows k*s); 1: text-order (positions k*s, rows marked in marks.bin)
    Node nodes[256];
    // appended in v4 (older headers are shorter and read as arity 2): 4-ary tree, code = 2 bits per digit,
    // code_len = digits, child4 >= 0 internal node, < 0 leaf (symbol -x - 1), INT32_MIN unused
    uint32_t arity = 2;
    int32_t child4[256][4] = {};
    int32_t child16[256][16] = {};  // appended in v5: 16-ary tree (arity 16), code = 4 bits per digit
    uint32_t samp_unit = 1;  // appended in v6: samp.bin holds position / samp_unit (text-order samples are multiples of s)
    uint32_t rl_marks = 0;  // appended in v7: 1 = every run-length block starts with the sampled rows of its rows (RlView::Marks), no mk8.bin
};

// ---------------------------------------------------------------- file helpers
// bytes a small range must survive before early verification (FSX_EARLY_DELAY, default 4; 0 = check at once)
// (all query parameters start from the environment and can be changed at run time with fsx.set_param)
inline uint32_t g_early_delay = getenv("FSX_EARLY_DELAY") ? (uint32_t)atoi(getenv("FSX_EARLY_DELAY")) : 4;
static inline uint32_t early_delay() { return g_early_delay; }
// chunked search of long patterns (see chunk_search): chunk length in bytes (FSX_CHUNK, 0 = off) and the most rows of
// the rarest chunk that are located and checked (FSX_CHUNK_RMAX)
inline uint32_t g_chunk_w = getenv("FSX_CHUNK") ? (uint32_t)atoi(getenv("FSX_CHUNK")) : 0;
inline uint64_t g_chunk_rmax = getenv("FSX_CHUNK_RMAX") ? (uint64_t)atoll(getenv("FSX_CHUNK_RMAX")) : 32;
static inline uint32_t chunk_w() { return g_chunk_w; }
static inline uint64_t chunk_rmax() { return g_chunk_rmax; }
// chunk_threads > 0: chunks searched and rows located on that many threads (page faults of a cold index block the
// thread that takes them, so only threads overlap them); 0: one thread, interleaved
inline uint32_t g_chunk_threads = getenv("FSX_CHUNK_THREADS") ? (uint32_t)atoi(getenv("FSX_CHUNK_THREADS")) : 0;
// snippets: take rows that carry a position sample first (their position is read directly, no LF steps), scanning at
// most this many rows of the match range (0 = off: the first rows of the range, located)
inline uint64_t g_snip_scan = getenv("FSX_SNIP_SCAN") ? (uint64_t)atoll(getenv("FSX_SNIP_SCAN")) : 0;
inline uint32_t g_chunk_max = getenv("FSX_CHUNK_MAX") ? (uint32_t)atoi(getenv("FSX_CHUNK_MAX")) : 8;  // most chunks per pattern
// cold path: ask the kernel to read the page of p now (madvise WILLNEED); a CPU prefetch does nothing for a page that is
// not in memory, so without this the page faults of interleaved searches run one after another. Off by default (in RAM it
// is a wasted system call).
inline uint32_t g_willneed = getenv("FSX_WILLNEED") ? (uint32_t)atoi(getenv("FSX_WILLNEED")) : 0;
static inline void hint(const void* p) {
    __builtin_prefetch(p);
    if (g_willneed) madvise((void*)((uintptr_t)p & ~(uintptr_t)4095), 64, MADV_WILLNEED);
}
// hint the pages of two lines only when they differ (one page: one fault, nothing to overlap)
static inline void hint2(const void* a, const void* b) {
    if (!g_willneed) { __builtin_prefetch(a); __builtin_prefetch(b); return; }
    if (((uintptr_t)a >> 12) != ((uintptr_t)b >> 12)) { hint(a); hint(b); }
    else { __builtin_prefetch(a); __builtin_prefetch(b); }
}
// sampled k-gram table (kg.bin): on when the shard has one (FSX_KG=0 or set_param("kg", 0) turns it off); a pattern
// whose candidates exceed kg_cap falls back to the FM-index
inline uint32_t g_kg = getenv("FSX_KG") ? (uint32_t)atoi(getenv("FSX_KG")) : 1;
// outcome of the last kg_search (diagnostics, single-threaded callers): 0 not applicable, 1 answered, 2 over the cap
// stage times of one count (built with -DFSX_PROF only): 0 tree, 1 first probes, 2 further probes, 3 second-block filter, 4 gather + fetch text, 5 compare, 6 FM-index
#ifdef FSX_PROF
inline double g_stage[8] = {};
#define ST_BEGIN double st_t = now();
#define ST_END(k) { const double x = now(); g_stage[k] += x - st_t; st_t = x; }
#else
#define ST_BEGIN
#define ST_END(k)
#endif
inline uint32_t g_kg_filter = getenv("FSX_KG_FILTER") ? (uint32_t)atoi(getenv("FSX_KG_FILTER")) : 1;  // second-block filter
inline uint32_t g_kg_deep = getenv("FSX_KG_DEEP") ? (uint32_t)atoi(getenv("FSX_KG_DEEP")) : 1;  // probe past the 5th block
inline uint64_t g_kg_cv = getenv("FSX_KG_CV") ? atoll(getenv("FSX_KG_CV")) : 12, g_kg_cf = getenv("FSX_KG_CF") ? atoll(getenv("FSX_KG_CF")) : 30,
                g_kg_cp = getenv("FSX_KG_CP") ? atoll(getenv("FSX_KG_CP")) : 8;
inline uint32_t g_kg_state = 0;
inline uint64_t g_kg_cands = 0;
inline uint64_t g_kg_cap = getenv("FSX_KG_CAP") ? (uint64_t)atoll(getenv("FSX_KG_CAP")) : 1024;
static inline u64 kg_hash(const u8* p, uint32_t K) {  // same function at build and query time
    u64 h = 0;
    for (uint32_t j = 0; j < K; j += 8) {
        u64 w;
        memcpy(&w, p + j, 8);
        h = (h ^ w) * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 29;
    }
    return h;
}
// q8.bin (fsx_qtab, FSX_Q8_T rows threshold): [lo, hi) of every 4- to 8-byte string with at least T rows, open
// addressing by hash of (bytes, length); a query starts from its longest suffix found here instead of q3
static inline u64 reduce(u64 h, u64 n) { return (u64)(((unsigned __int128)h * n) >> 64); }  // h in [0, 2^64) to [0, n)
constexpr u64 Q8_MAGIC2 = 0x3238717874737866ULL;  // slot = reduce(hash, nslots) instead of hash & (nslots - 1): any table size
constexpr u64 Q8_MAGIC = 0x3138717874737866ULL;
struct Q8Slot { u64 kb; uint32_t len, pad; u64 lo, hi; };  // len 0 = empty slot
struct Q8Header { u64 magic = Q8_MAGIC, nslots = 0, nent = 0, thresh = 0; };
static inline u64 q8_key(const u8* p, uint32_t len) { u64 k = 0; memcpy(&k, p, len); return k; }
static inline u64 q8_hash(u64 kb, uint32_t len) {
    u64 h = (kb ^ ((u64)len << 59)) * 0x9E3779B97F4A7C15ULL;
    return h ^ (h >> 31);
}
inline uint32_t g_q8 = getenv("FSX_Q8") ? (uint32_t)atoi(getenv("FSX_Q8")) : 1;
// Heavy-string tree (ht.bin, fsx_htree): every suffix-tree internal node with at least T rows (every string with >= T
// occurrences has exactly one such node as its locus), found by hashing prefixes of the pattern. A node N spans the lengths
// (pd, d]: strings of those lengths that are prefixes of N's string occur exactly cnt times. Two keys per node, both prefixes
// in its span: length pd + 1 and the 2-fattest length (fat binary search of z-fast tries). 16-byte slots, linear probing:
//   a = fingerprint 30 | d 13 | pd 13 | cnt >> 28 (8)     b = (cnt & (2^28 - 1)) << 36 | text position 36
constexpr u64 HT_MAGIC = 0x3165657274687366ULL;  // "fshtree1"
struct HtHeader { u64 magic = HT_MAGIC, nslots = 0, nnodes = 0, T = 0, maxd = 0, pad[3] = {}; };
struct HtSlot { u64 a, b; };
static inline std::string da_name(const std::string& dir, const std::string& index) {  // see build2 save_docs
    char* r = realpath(index.c_str(), nullptr); std::string x = r ? r : index; free(r);
    for (char& c : x) if (c == '/') c = '_';
    return dir + "/fsx_da" + x;
}
constexpr u64 MX_MAGIC = 0x31786d636f647366ULL;
struct MxHeader { u64 magic = MX_MAGIC, n = 0, n1 = 0, n2 = 0; };  // mx.bin: newest document of every 64 rows (n1 x u32), then of every 4096 rows (n2 x u32)
struct EvRec { uint32_t docs, groups, top[10]; };  // ev.bin: per node; top = newest documents, newest first (0xFFFFFFFF: fewer than 10)
constexpr u64 EV_MAGIC = 0x31767365766e6573ULL;
struct EvHeader { u64 magic = EV_MAGIC, nslots = 0, nnodes = 0, pad[5] = {}; };  // then u32 node of every slot of ht.bin, then the records
constexpr uint32_t HT_MAXD = 4096;
static inline u64 ht_mix(u64 h, u64 w) {
    const unsigned __int128 m = (unsigned __int128)(h ^ w) * 0x9E3779B97F4A7C15ULL;
    return (u64)m ^ (u64)(m >> 64) ^ 0xD6E8FEB86659FD93ULL;
}
static inline u64 ht_tail(u64 h, const u8* p, uint32_t f) {  // h = state after the f / 8 full words of the prefix
    u64 w = 0;
    memcpy(&w, p + (f & ~7u), f & 7);
    h = ht_mix(h, w ^ ((u64)f << 48) ^ ((u64)f << 3));
    return h ^ (h >> 29);
}
static inline u64 ht_hash(const u8* p, uint32_t f) {
    u64 h = 0x243F6A8885A308D3ULL;
    for (uint32_t i = 0; i + 8 <= f; i += 8) { u64 w; memcpy(&w, p + i, 8); h = ht_mix(h, w); }
    return ht_tail(h, p, f);
}
static inline uint32_t fattest(uint32_t a, uint32_t b) { return b & (~0u << (31 - __builtin_clz(a ^ b))); }  // in (a, b], a < b
// 0 off; 1 looked up first; 2 only when the k-gram table gives up (cold index: its probes are dependent page reads)
inline double g_last_s = 0;
inline uint32_t g_loc_groups = getenv("FSX_LOC_G") ? (uint32_t)atoi(getenv("FSX_LOC_G")) : 32;  // groups of rows located together
inline uint32_t g_ev_threads = getenv("FSX_EV_THREADS") ? (uint32_t)atoi(getenv("FSX_EV_THREADS")) : 1;  // threads for the results after the 10th
inline uint32_t g_ev_plan = 0;  // tests: 1 always read back, 2 always locate
inline uint32_t g_seg_threads = getenv("FSX_SEG_THREADS") ? (uint32_t)atoi(getenv("FSX_SEG_THREADS")) : 1;  // threads per query over segments
inline uint32_t g_ht = getenv("FSX_HT") ? (uint32_t)atoi(getenv("FSX_HT")) : 1;
constexpr u64 KG_MAGIC = 0x326d6172676b7366ULL;  // "fskgram2": entries hold the 32 hash bits below the bucket bits, sorted
constexpr u64 KG_MAGIC3 = 0x336d6172676b7366ULL;  // "fskgram3": 6 bytes per entry: all u16 fingerprints (16 hash bits below the bucket), then all u32 blocks
constexpr u64 KG_MAGIC4 = 0x346d6172676b7366ULL;  // "fskgram4": as 3, entries with one fingerprint sorted by block
constexpr u64 KG_MAGIC1 = 0x316d6172676b7366ULL;  // "fskgram1" (older layout: ignored, rebuild with fsx_kgram)
// Anchor table (an.bin, fsx_anchor): positions chosen by content (minimizers), by the hash of the K bytes there. Directory of 2^b buckets, then
// all 16-bit fingerprints (the hash bits below the bucket), then all 5-byte positions; entries with one fingerprint are sorted by position.
typedef uint32_t u32;
constexpr u64 AN_MAGIC = 0x3172686e61787366ULL;  // "fsxanhr1"
struct AnHeader { u64 magic = AN_MAGIC, k = 0, w = 0, b = 0, nent = 0, lim = 0, all = 0, pad = 0; };
static inline u64 an_hash(const u8* p, u32 K) {  // order of the strings
    u64 a, b; memcpy(&a, p, 8); memcpy(&b, p + K - 8, 8);
    if (K > 16) { u64 c; memcpy(&c, p + 8, 8); a ^= c * 0xC2B2AE3D27D4EB4FULL; if (K > 24) { memcpy(&c, p + 16, 8); a ^= (c * 0x165667B19E3779F9ULL) >> 7; } }
    const unsigned __int128 m = (unsigned __int128)(a ^ 0x9E3779B97F4A7C15ULL) * (b ^ 0xD6E8FEB86659FD93ULL ^ a >> 32);
    return (u64)m ^ (u64)(m >> 64);
}
static inline u64 an_key(const u8* p, u32 K) { u64 h = an_hash(p, K) * 0x9E3779B97F4A7C15ULL; h ^= h >> 32; h *= 0xD6E8FEB86659FD93ULL; return h ^ h >> 29; }  // place in the table
// offsets of the anchors of p[0, n), increasing: the leftmost smallest hash of every window of W strings of K bytes
static inline void an_select(const u8* p, u64 n, u32 K, u32 W, std::vector<u32>& out) {
    out.clear();
    if (n < K + W - 1) return;
    const u64 ns = n - K + 1;
    u64 h[512], best = ~0ULL, bi = 0; bool have = false;  // h: ring of the last W hashes
    for (u64 i = 0; i < ns; i++) {
        const u64 x = an_hash(p + i, K); h[i % 512] = x;
        if (!have || x < best) { best = x; bi = i; have = true; }
        else if (bi + W <= i) { best = ~0ULL; bi = i - W + 1; for (u64 j = i - W + 1; j <= i; j++) if (h[j % 512] < best) { best = h[j % 512]; bi = j; } }
        if (i + 1 >= W && (out.empty() || out.back() != bi)) out.push_back((u32)bi);
    }
}
inline uint32_t g_an = getenv("FSX_AN") ? (uint32_t)atoi(getenv("FSX_AN")) : 1;
inline uint32_t g_an_bytes = getenv("FSX_AN_BYTES") ? (uint32_t)atoi(getenv("FSX_AN_BYTES")) : 64;  // bytes of the pattern searched for anchors first
inline uint32_t g_an_few = getenv("FSX_AN_FEW") ? (uint32_t)atoi(getenv("FSX_AN_FEW")) : 64;  // at most this many candidates: checked before the tree is asked
struct KgHeader {
    u64 magic = KG_MAGIC, K = 32, b = 0, nent = 0, nblocks = 0;  // K: low 32 bits; high 32 bits: a block with more entries than this has only
    u64 k() const { return K & 0xFFFFFFFFULL; }                  // this many + 1 stored (0: all stored), so the cap may not exceed it
    u64 cap(u64 want) const { const u64 l = K >> 32; return l && l < want ? l : want; }
};
static inline double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static inline u64 file_size(const std::string& p) {
    struct stat st;
    if (stat(p.c_str(), &st) != 0) throw std::runtime_error("stat " + p);
    return st.st_size;
}

// read a whole file with `threads` parallel preads into dst
static inline void pread_all(const std::string& p, u8* dst, u64 n, int threads) {
    int fd = open(p.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("open " + p);
    const u64 CH = 64ULL << 20;
    const u64 nch = (n + CH - 1) / CH;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (u64 k = 0; k < nch; k++) {
        u64 a = k * CH, b = std::min(n, a + CH);
        while (a < b) {
            ssize_t r = pread(fd, dst + a, b - a, a);
            if (r <= 0) { fprintf(stderr, "pread failed %s\n", p.c_str()); abort(); }
            a += r;
        }
    }
    close(fd);
}

static inline void pwrite_all(const std::string& p, const void* src_, u64 n, int threads) {
    const u8* src = (const u8*)src_;
    int fd = open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) throw std::runtime_error("open w " + p);
    if (n && ftruncate(fd, n) != 0) throw std::runtime_error("ftruncate " + p);
    const u64 CH = 64ULL << 20;
    const u64 nch = (n + CH - 1) / CH;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (u64 k = 0; k < nch; k++) {
        u64 a = k * CH, b = std::min(n, a + CH);
        while (a < b) {
            ssize_t r = pwrite(fd, src + a, b - a, a);
            if (r <= 0) { fprintf(stderr, "pwrite failed %s\n", p.c_str()); abort(); }
            a += r;
        }
    }
    close(fd);
}

static inline u8* big_alloc(u64 n) {  // zeroed, page aligned, huge pages if possible
    void* p = mmap(nullptr, std::max<u64>(n, 1), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) throw std::runtime_error("mmap anon");
    madvise(p, n, MADV_HUGEPAGE);
    return (u8*)p;
}
static inline void big_free(void* p, u64 n) {
    if (p) munmap(p, std::max<u64>(n, 1));
}

// A read-only region. ram: the whole file is in memory when open_file returns. It is mapped, not copied: its pages are those that the system keeps of files, which several processes share. Copied:
// where they cannot be mapped at once (file systems over a network, old kernels), and all if there are huge pages. ram = false: only mapped, read when used
struct Region {
    u8* p = nullptr;
    u64 n = 0; bool mapped = false;
    static bool remote(int fd) { struct statfs s; return fstatfs(fd, &s) || s.f_type == 0x6969 || s.f_type == 0x65735546 || (u32)s.f_type == 0xFF534D42u || s.f_type == 0x0BD00BD0; }  // NFS, FUSE, CIFS, Lustre: their pages can vanish when the file changes elsewhere
    // memory of this process may have huge pages (random reads take half the time), those of files may not: then copying pays
    static bool huge() { char b[64] = {}; const int fd = ::open("/sys/kernel/mm/transparent_hugepage/enabled", O_RDONLY); if (fd < 0) return false; const bool r = read(fd, b, 63) > 0 && !strstr(b, "[never]"); ::close(fd); return r; }
    // all pages of a mapped file into memory and into the page table; false: not possible here
    static bool fill(int fd, u8* p, u64 n, int threads) {
        constexpr u64 C = 16 << 20; std::atomic<bool> bad{false};
#pragma omp parallel for schedule(dynamic, 1) num_threads((int)std::min<u64>(threads, (n + C - 1) / C))
        for (u64 a = 0; a < n; a += C) { const u64 m = std::min(C, n - a); if (bad) continue; static thread_local std::vector<u8> in; in.resize(C / 4096); if (mincore(p + a, m, in.data())) { bad = true; continue; }
            if (std::count_if(in.begin(), in.begin() + (m + 4095) / 4096, [](u8 x) { return !(x & 1); })) { static thread_local std::vector<u8> b; b.resize(1 << 20); for (u64 x = a; x < a + m;) { const ssize_t r = pread(fd, b.data(), std::min<u64>(b.size(), a + m - x), x); if (r <= 0) { bad = true; break; } x += r; } }  // from the disk: in large reads
            if (!bad && madvise(p + a, m, 22 /* MADV_POPULATE_READ */)) bad = true; }
        return !bad; }
    void open_file(const std::string& path, bool ram, int threads = 32) {
        n = file_size(path); static const bool copy = getenv("ILOGS_COPY") || huge();
        if (n && (!ram || !copy)) {
            int fd = ::open(path.c_str(), O_RDONLY); if (fd < 0) throw std::runtime_error("open " + path);
            if (!ram || !remote(fd)) { void* q = mmap(nullptr, n, PROT_READ, MAP_SHARED, fd, 0); if (q == MAP_FAILED) { ::close(fd); throw std::runtime_error("mmap " + path); }
                if (!ram) madvise(q, n, MADV_RANDOM); if (!ram || fill(fd, (u8*)q, n, threads)) { p = (u8*)q; mapped = true; } else munmap(q, n); }
            ::close(fd);
        }
        if (!p) { p = big_alloc(n); pread_all(path, p, n, threads); }
    }
    ~Region() { if (mapped) munmap(p, n); else big_free(p, n); }
};


// Block-compressed bytes (fsx_ztext): NAME.zst = one zstd frame per block of B raw bytes, NAME.zix = u64 header
// {B, n, nb, dict bytes} then nb + 1 offsets of the frames in NAME.zst, optional NAME.zdict (zstd dictionary).
// A read decompresses only the blocks it touches; each thread keeps its last 8 blocks.
struct ZBlocks {
    Region data, idx;
    u64 B = 0, n = 0, nb = 0;
    const u64* off = nullptr;
    ZSTD_DDict* dd = nullptr;
    std::vector<std::string> paths;
    void open(const std::string& name, bool ram) {
        idx.open_file(name + ".zix", ram);
        data.open_file(name + ".zst", ram);
        const u64* hd = (const u64*)idx.p;
        B = hd[0]; n = hd[1]; nb = hd[2];
        off = hd + 4;
        paths = {name + ".zix", name + ".zst"};
        if (hd[3]) {
            Region d; d.open_file(name + ".zdict", true);
            dd = ZSTD_createDDict(d.p, d.n);
            paths.push_back(name + ".zdict");
        }
    }
    ~ZBlocks() { if (dd) ZSTD_freeDDict(dd); }
    // raw bytes of block b (thread-local cache)
    const std::string& block(u64 b) const {
        struct Ent { const ZBlocks* o = nullptr; u64 b = ~0ull; std::string buf; };
        thread_local Ent cache[8];
        thread_local unsigned next = 0;
        thread_local ZSTD_DCtx* dc = ZSTD_createDCtx();
        for (auto& e : cache) if (e.o == this && e.b == b) return e.buf;
        Ent& e = cache[next++ % 8];
        u64 raw = std::min(B, n - b * B);
        e.buf.resize(raw);
        size_t r = dd ? ZSTD_decompress_usingDDict(dc, e.buf.data(), raw, data.p + off[b], off[b + 1] - off[b], dd)
                      : ZSTD_decompressDCtx(dc, e.buf.data(), raw, data.p + off[b], off[b + 1] - off[b]);
        if (ZSTD_isError(r) || r != raw) throw std::runtime_error("zstd block");
        e.o = this; e.b = b;
        return e.buf;
    }
    void copy(u64 pos, u64 len, std::string& out) const {
        u64 e = std::min(n, pos + len);
        while (pos < e) {
            const std::string& blk = block(pos / B);
            u64 o = pos % B, take = std::min<u64>(e - pos, blk.size() - o);
            out.append(blk.data() + o, take);
            pos += take;
        }
    }
};

// Text as 2-byte codes of a dictionary of up to 65,536 strings (fsx_tdict; text.tc). Codes 0..255 are the single bytes. Every 128 raw bytes are
// coded on their own (a block), so any position is found with two reads: a 64-byte line with the start of 28 blocks, then the codes.
//  header | entries (u32 pool offset, u32 length) | pool | lines (u64 first code, 28 x u16 further codes to each block's start) | codes
constexpr u64 TC_MAGIC = 0x3165646f63747366ULL;  // "fstcode1"
// A block that occurs earlier in the text (at any offset) may instead be TC_REF and three codes with that position; the two blocks there are
// coded in full, so there is one jump at most. The dictionary (about 1.5 MB) is always held in memory.
constexpr u64 TCB = 128, TCL = 28;
constexpr uint16_t TC_REF = 0xFFFF;
struct TcHeader { u64 magic = TC_MAGIC, n = 0, entries = 0, pool = 0, ncodes = 0, maxlen = 0, pad[2] = {}; };
struct TcLine { u64 first; uint16_t d[TCL]; };
static_assert(sizeof(TcLine) == 64, "text code line");
struct TextCodes {
    Region r;
    const TcHeader* h = nullptr;
    std::vector<uint32_t> en;  // offset, length
    std::vector<u8> pool;
    const TcLine* ln = nullptr;
    const uint16_t* co = nullptr;
    static u64 up(u64 x) { return (x + 63) / 64 * 64; }
    void open(const std::string& f, bool ram) {
        r.open_file(f, ram);
        h = (const TcHeader*)r.p;
        if (h->magic != TC_MAGIC) throw std::runtime_error("bad " + f);
        u64 o = sizeof(TcHeader);
        en.assign((const uint32_t*)(r.p + o), (const uint32_t*)(r.p + o) + 2 * h->entries); o = up(o + h->entries * 8);
        pool.assign(r.p + o, r.p + o + h->pool + 64); o = up(o + h->pool + 64);
        ln = (const TcLine*)(r.p + o); o += ((h->n + TCB - 1) / TCB / TCL + 1) * sizeof(TcLine);
        co = (const uint16_t*)(r.p + o);
    }
    inline const TcLine& line(u64 pos) const { return ln[pos / (TCB * TCL)]; }
    inline const uint16_t* codes(u64 b) const { const TcLine& l = ln[b / TCL]; return co + l.first + l.d[b % TCL]; }
    static inline u64 target(const uint16_t* c) { return (u64)c[1] | (u64)c[2] << 16 | (u64)c[3] << 32; }  // of a TC_REF block
    // raw bytes of block b into o (room for TCB + maxlen + 16); returns their number
    inline uint32_t block(u64 b, u8* o) const {
        const uint32_t want = (uint32_t)std::min<u64>(TCB, h->n - b * TCB);
        const uint16_t* c = codes(b);
        if (*c == TC_REF) {
            const u64 p = (u64)c[1] | (u64)c[2] << 16 | (u64)c[3] << 32, x = p % TCB;
            u8 t[2 * TCB + 256 + 16];
            block(p / TCB, t);
            if (x) block(p / TCB + 1, t + TCB);
            memcpy(o, t + x, TCB);
            return want;
        }
        uint32_t k = 0;
        while (k < want) {
            const uint32_t e = en[2 * *c], L = en[2 * *c + 1];
            c++;
            memcpy(o + k, &pool[e], 16);
            if (L > 16) memcpy(o + k + 16, &pool[e + 16], L - 16);
            k += L;
        }
        return want;
    }
    bool eq(u64 pos, const u8* q, u64 k) const {
        if (pos + k > h->n) return false;
        u8 buf[TCB + 256 + 16];
        for (u64 b = pos / TCB, o = pos % TCB; k; b++, o = 0) {
            const u64 take = std::min<u64>(block(b, buf) - o, k);
            if (memcmp(buf + o, q, take)) return false;
            q += take; k -= take;
        }
        return true;
    }
    void copy(u64 pos, u64 len, std::string& out) const {
        u8 buf[TCB + 256 + 16];
        const u64 e = std::min(h->n, pos + len);
        while (pos < e) {
            const u64 o = pos % TCB, take = std::min<u64>(block(pos / TCB, buf) - o, e - pos);
            out.append((const char*)buf + o, take);
            pos += take;
        }
    }
};

// Text or metadata bytes of a shard: one file (text.bin / meta.bin), or, when the shard has parts.txt, the prepare
// parts themselves (no copy at build time), or zstd blocks (text.zix); pos is the global offset, parts are consecutive.
struct TextStore {
    ZBlocks* z = nullptr;
    TextCodes* tc = nullptr;  // dictionary-coded text (text.tc)
    std::vector<Region*> parts;
    std::vector<u64> base;  // parts.size() + 1 entries
    std::vector<std::string> paths;
    void add(const std::string& path, u64 b, bool ram) {
        Region* r = new Region();
        r->open_file(path, ram);
        parts.push_back(r); paths.push_back(path);
        if (base.empty()) base.push_back(b);
        base.push_back(b + r->n);
    }
    // the parts in one piece of memory: a place in the text is then an address without a search for its part
    void add_all(const std::vector<std::pair<u64, std::string>>& v, bool ram) {
        u64 at = v.empty() ? 0 : v[0].first; bool next = ram && v.size() > 1; for (auto& x : v) { next = next && x.first == at; at = x.first + file_size(x.second); }
        if (!next) { for (auto& x : v) add(x.second, x.first, ram); return; }
        Region* r = new Region(); r->n = at - v[0].first; r->p = big_alloc(r->n); parts.push_back(r); base = {v[0].first, at};
#pragma omp parallel for schedule(dynamic, 1) num_threads(32)
        for (size_t i = 0; i < v.size(); i++) pread_all(v[i].second, r->p + (v[i].first - base[0]), file_size(v[i].second), 1);
        for (auto& x : v) paths.push_back(x.second);
    }
    void add_z(const std::string& name, bool ram) {
        z = new ZBlocks(); z->open(name, ram);
        paths = z->paths;
    }
    ~TextStore() { for (auto* r : parts) delete r; delete z; }
    u64 end() const { return tc ? tc->h->n : z ? z->n : base.empty() ? 0 : base.back(); }
    // bytes [pos, pos + len) clipped to the stored range, across parts
    void copy(u64 pos, u64 len, std::string& out) const {
        if (tc) return tc->copy(pos, len, out);
        if (z) { z->copy(pos, len, out); return; }
        u64 e = std::min(end(), pos + len);
        while (pos < e) {
            size_t j = std::upper_bound(base.begin(), base.end(), pos) - base.begin() - 1;
            u64 take = std::min(e, base[j + 1]) - pos;
            out.append((const char*)parts[j]->p + (pos - base[j]), take);
            pos += take;
        }
    }
    // address of byte pos (not for zstd text)
    const u8* addr(u64 pos) const {
        if (parts.size() == 1) return parts[0]->p + (pos - base[0]);
        size_t j = std::upper_bound(base.begin(), base.end(), pos) - base.begin() - 1;
        return parts[j]->p + (pos - base[j]);
    }
    // fetch ahead what a comparison at pos reads: first step, then (once that has arrived) second step
    inline void pf1(u64 pos) const { if (tc) hint(&tc->line(pos)); else hint(addr(pos)); }
    inline void pf2(u64 pos) const { if (tc) { const char* p = (const char*)tc->codes(pos / TCB); hint(p); __builtin_prefetch(p + 64); } }
    inline void pf3(u64 pos) const { const uint16_t* c = tc->codes(pos / TCB); if (*c == TC_REF) hint(&tc->line(TextCodes::target(c))); }
    inline void pf4(u64 pos) const {
        const uint16_t* c = tc->codes(pos / TCB);
        if (*c == TC_REF) { const char* p = (const char*)tc->codes(TextCodes::target(c) / TCB); hint(p); __builtin_prefetch(p + 64); __builtin_prefetch(p + 128); }
    }
    bool eq(u64 pos, const u8* q, u64 k) const {
        if (tc) return tc->eq(pos, q, k);
        if (pos + k > end()) return false;
        if (z) { std::string t; z->copy(pos, k, t); return memcmp(t.data(), q, k) == 0; }
        if (parts.size() == 1) return memcmp(parts[0]->p + (pos - base[0]), q, k) == 0;
        size_t j = std::upper_bound(base.begin(), base.end(), pos) - base.begin() - 1;
        if (pos + k <= base[j + 1]) return memcmp(parts[j]->p + (pos - base[j]), q, k) == 0;
        std::string t;
        copy(pos, k, t);
        return memcmp(t.data(), q, k) == 0;
    }
};

// ---------------------------------------------------------------- Huffman shape
// Fills h.code, h.code_len, h.nodes (internal nodes in BFS order, root 0, off/len set) and h.nlines from symbol counts.
static inline void huffman_shape(const u64 freq[256], Header& h) {
    struct Item { u64 f; int id; bool operator>(const Item& o) const { return f != o.f ? f > o.f : id > o.id; } };
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
    std::vector<std::array<int, 2>> kids;  // temp internal nodes, id = 256 + index
    for (int c = 0; c < 256; c++) if (freq[c]) pq.push({freq[c], c});
    if (pq.size() < 2) throw std::runtime_error("need >= 2 distinct symbols");
    while (pq.size() > 1) {
        Item a = pq.top(); pq.pop();
        Item b = pq.top(); pq.pop();
        kids.push_back({a.id, b.id});
        pq.push({a.f + b.f, 256 + (int)kids.size() - 1});
    }
    // BFS numbering
    struct Q { int id; u64 code; uint32_t len; };
    std::vector<Q> q{{pq.top().id, 0, 0}};
    std::vector<int> num(kids.size(), -1);
    num[pq.top().id - 256] = 0;
    h.nnodes = 1;
    for (size_t k = 0; k < q.size(); k++) {
        Q cur = q[k];
        int me = num[cur.id - 256];
        for (int b = 0; b < 2; b++) {
            int ch = kids[cur.id - 256][b];
            u64 code = cur.code | ((u64)b << cur.len);
            uint32_t len = cur.len + 1;
            if (len > 64) throw std::runtime_error("huffman code > 64");
            if (ch < 256) {
                h.nodes[me].child[b] = -ch - 1;
                h.code[ch] = code;
                h.code_len[ch] = len;
            } else {
                num[ch - 256] = h.nnodes++;
                h.nodes[me].child[b] = num[ch - 256];
                q.push_back({ch, code, len});
            }
        }
    }
    for (uint32_t i = 0; i < h.nnodes; i++) h.nodes[i].len = 0;
    for (int c = 0; c < 256; c++) {  // node lengths = symbols passing through
        int nd = 0;
        for (uint32_t d = 0; d < h.code_len[c]; d++) {
            h.nodes[nd].len += freq[c];
            nd = h.nodes[nd].child[(h.code[c] >> d) & 1];
        }
    }
    u64 off = 0;
    for (uint32_t i = 0; i < h.nnodes; i++) { h.nodes[i].off = off; off += h.nodes[i].len / LB + 1; }
    h.nlines = off;
}

// 4-ary Huffman shape: like huffman_shape, merging the 4 smallest (padded with empty leaves so every node has 4 children)
static inline void huffman_shape4(const u64 freq[256], Header& h) {
    struct Item { u64 f; int id; bool operator>(const Item& o) const { return f != o.f ? f > o.f : id > o.id; } };
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
    std::vector<std::array<int, 4>> kids;  // temp internal nodes, id = 256 + index; -1 = empty
    int ns = 0;
    for (int c = 0; c < 256; c++) if (freq[c]) { pq.push({freq[c], c}); ns++; }
    if (ns < 2) throw std::runtime_error("need >= 2 distinct symbols");
    int pad = 0;
    while ((ns + pad - 1) % 3) pad++;
    for (int j = 0; j < pad; j++) pq.push({0, 100000 + j});  // empty leaves
    while (pq.size() > 1) {
        std::array<int, 4> k;
        u64 f = 0;
        for (int j = 0; j < 4; j++) { k[j] = pq.top().id; f += pq.top().f; pq.pop(); }
        kids.push_back(k);
        pq.push({f, 256 + (int)kids.size() - 1});
    }
    struct Q { int id; u64 code; uint32_t len; };
    std::vector<Q> q{{pq.top().id, 0, 0}};
    std::vector<int> num(kids.size(), -1);
    num[pq.top().id - 256] = 0;
    h.nnodes = 1;
    h.arity = 4;
    for (size_t k = 0; k < q.size(); k++) {
        Q cur = q[k];
        int me = num[cur.id - 256];
        for (int b = 0; b < 4; b++) {
            int ch = kids[cur.id - 256][b];
            if (ch >= 100000) { h.child4[me][b] = INT32_MIN; continue; }
            u64 code = cur.code | ((u64)b << (2 * cur.len));
            uint32_t len = cur.len + 1;
            if (len > 32) throw std::runtime_error("huffman4 code > 32 digits");
            if (ch < 256) {
                h.child4[me][b] = -ch - 1;
                h.code[ch] = code;
                h.code_len[ch] = len;
            } else {
                num[ch - 256] = h.nnodes++;
                h.child4[me][b] = num[ch - 256];
                q.push_back({ch, code, len});
            }
        }
    }
    for (uint32_t i = 0; i < h.nnodes; i++) h.nodes[i].len = 0;
    for (int c = 0; c < 256; c++) {
        int nd = 0;
        for (uint32_t d = 0; d < h.code_len[c]; d++) {
            h.nodes[nd].len += freq[c];
            nd = h.child4[nd][(h.code[c] >> (2 * d)) & 3];
        }
    }
    u64 off = 0;
    for (uint32_t i = 0; i < h.nnodes; i++) { h.nodes[i].off = off; off += h.nodes[i].len / LB4 + 1; }
    h.nlines = off;
}

static inline void huffman_shape16(const u64 freq[256], Header& h) {
    struct Item { u64 f; int id; bool operator>(const Item& o) const { return f != o.f ? f > o.f : id > o.id; } };
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
    std::vector<std::array<int, 16>> kids;  // temp internal nodes, id = 256 + index; -1 = empty
    int ns = 0;
    for (int c = 0; c < 256; c++) if (freq[c]) { pq.push({freq[c], c}); ns++; }
    if (ns < 2) throw std::runtime_error("need >= 2 distinct symbols");
    int pad = 0;
    while ((ns + pad - 1) % 15) pad++;
    for (int j = 0; j < pad; j++) pq.push({0, 100000 + j});  // empty leaves
    while (pq.size() > 1) {
        std::array<int, 16> k;
        u64 f = 0;
        for (int j = 0; j < 16; j++) { k[j] = pq.top().id; f += pq.top().f; pq.pop(); }
        kids.push_back(k);
        pq.push({f, 256 + (int)kids.size() - 1});
    }
    struct Q { int id; u64 code; uint32_t len; };
    std::vector<Q> q{{pq.top().id, 0, 0}};
    std::vector<int> num(kids.size(), -1);
    num[pq.top().id - 256] = 0;
    h.nnodes = 1;
    h.arity = 16;
    for (size_t k = 0; k < q.size(); k++) {
        Q cur = q[k];
        int me = num[cur.id - 256];
        for (int b = 0; b < 16; b++) {
            int ch = kids[cur.id - 256][b];
            if (ch >= 100000) { h.child16[me][b] = INT32_MIN; continue; }
            u64 code = cur.code | ((u64)b << (4 * cur.len));
            uint32_t len = cur.len + 1;
            if (len > 16) throw std::runtime_error("huffman16 code > 16 digits");
            if (ch < 256) {
                h.child16[me][b] = -ch - 1;
                h.code[ch] = code;
                h.code_len[ch] = len;
            } else {
                num[ch - 256] = h.nnodes++;
                h.child16[me][b] = num[ch - 256];
                q.push_back({ch, code, len});
            }
        }
    }
    for (uint32_t i = 0; i < h.nnodes; i++) h.nodes[i].len = 0;
    for (int c = 0; c < 256; c++) {
        int nd = 0;
        for (uint32_t d = 0; d < h.code_len[c]; d++) {
            h.nodes[nd].len += freq[c];
            nd = h.child16[nd][(h.code[c] >> (4 * d)) & 15];
        }
    }
    u64 off = 0;
    for (uint32_t i = 0; i < h.nnodes; i++) { h.nodes[i].off = off; off += h.nodes[i].len / LB16 + 1; }
    h.nlines = off;
}

// ---------------------------------------------------------------- build
struct Timer {
    double t = now();
    void step(const char* name) { double u = now(); printf("[step] %s: %.3f s\n", name, u - t); fflush(stdout); t = u; }
};

static inline void put_sample(u8* p, u64 v, u64 sb) { memcpy(p, &v, sb); }  // little endian
static inline u64 get_sample(const u8* p, u64 sb) { u64 v = 0; memcpy(&v, p, sb); return v; }

// Wavelet tree lines from the BWT B[0..n), in parallel.
static inline Line* build_wt(const u8* B, u64 n, Header& h, int threads) {
    Line* L = (Line*)big_alloc(h.nlines * sizeof(Line));
    const int P = threads * 8;
    std::vector<u64> hist((size_t)P * 256, 0);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int p = 0; p < P; p++) {
        u64 a = n * p / P, b = n * (p + 1) / P;
        u64 hh[4][256] = {};
        u64 i = a;
        for (; i + 4 <= b; i += 4) { hh[0][B[i]]++; hh[1][B[i + 1]]++; hh[2][B[i + 2]]++; hh[3][B[i + 3]]++; }
        for (; i < b; i++) hh[0][B[i]]++;
        for (int c = 0; c < 256; c++) hist[(size_t)p * 256 + c] = hh[0][c] + hh[1][c] + hh[2][c] + hh[3][c];
    }
    // path of each symbol, and every part's start bit in every node
    const uint32_t NN = h.nnodes;
    std::vector<std::array<uint8_t, 64>> path(256);
    for (int c = 0; c < 256; c++) {
        int nd = 0;
        for (uint32_t d = 0; d < h.code_len[c]; d++) { path[c][d] = (uint8_t)nd; nd = h.nodes[nd].child[(h.code[c] >> d) & 1]; }
    }
    std::vector<u64> start((size_t)P * NN, 0), run(NN, 0);
    for (int p = 0; p < P; p++) {
        for (uint32_t k = 0; k < NN; k++) start[(size_t)p * NN + k] = run[k];
        for (int c = 0; c < 256; c++) {
            u64 f = hist[(size_t)p * 256 + c];
            if (f) for (uint32_t d = 0; d < h.code_len[c]; d++) run[path[c][d]] += f;
        }
    }
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int p = 0; p < P; p++) {
        u64 pos[256], word[256], acc[256];
        bool first[256];
        for (uint32_t k = 0; k < NN; k++) {
            pos[k] = start[(size_t)p * NN + k]; word[k] = pos[k] >> 6; acc[k] = 0; first[k] = true;
        }
        auto flush = [&](uint32_t k, bool atomic) {
            if (!acc[k]) return;
            u64* tgt = &L[h.nodes[k].off + word[k] / 7].w[word[k] % 7];
            if (atomic) __atomic_fetch_or(tgt, acc[k], __ATOMIC_RELAXED);
            else *tgt = acc[k];
        };
        u64 a = n * p / P, b = n * (p + 1) / P;
        for (u64 i = a; i < b; i++) {
            const u8 c = B[i];
            const u64 code = h.code[c];
            const uint32_t len = h.code_len[c];
            for (uint32_t d = 0; d < len; d++) {
                const uint32_t k = path[c][d];
                const u64 q = pos[k]++;
                if ((q >> 6) != word[k]) {
                    flush(k, first[k]);
                    first[k] = false; word[k] = q >> 6; acc[k] = 0;
                }
                acc[k] |= ((code >> d) & 1) << (q & 63);
            }
        }
        for (uint32_t k = 0; k < NN; k++) flush(k, true);
    }
    // ones-before counts per line, each node scanned on its own
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (uint32_t k = 0; k < NN; k++) {
        u64 r = 0, nl = h.nodes[k].len / LB + 1;
        Line* l = L + h.nodes[k].off;
        for (u64 j = 0; j < nl; j++) {
            l[j].cnt = r;
            for (int w = 0; w < 7; w++) r += __builtin_popcountll(l[j].w[w]);
        }
    }
    return L;
}

// 4-ary wavelet tree lines from the BWT, in parallel (as build_wt: per-part histograms give every part its start digit
// in every node; words shared by two parts are OR-ed atomically), then digit counts per line, one node per task
static inline Line16* build_wt16(const u8* B, u64 n, Header& h, int threads) {
    Line16* L = (Line16*)big_alloc(h.nlines * sizeof(Line16));
    const int P = threads * 8;
    std::vector<u64> hist((size_t)P * 256, 0);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int p = 0; p < P; p++) {
        u64 a = n * p / P, b = n * (p + 1) / P;
        u64 hh[256] = {};
        for (u64 i = a; i < b; i++) hh[B[i]]++;
        for (int c = 0; c < 256; c++) hist[(size_t)p * 256 + c] = hh[c];
    }
    const uint32_t NN = h.nnodes;
    std::vector<std::array<uint8_t, 32>> path(256);
    for (int c = 0; c < 256; c++) {
        int nd = 0;
        for (uint32_t d = 0; d < h.code_len[c]; d++) { path[c][d] = (uint8_t)nd; nd = h.child16[nd][(h.code[c] >> (4 * d)) & 15]; }
    }
    std::vector<u64> start((size_t)P * NN, 0), run(NN, 0);
    for (int p = 0; p < P; p++) {
        for (uint32_t k = 0; k < NN; k++) start[(size_t)p * NN + k] = run[k];
        for (int c = 0; c < 256; c++) {
            u64 f = hist[(size_t)p * 256 + c];
            if (f) for (uint32_t d = 0; d < h.code_len[c]; d++) run[path[c][d]] += f;
        }
    }
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int p = 0; p < P; p++) {
        u64 pos[256], word[256], acc[256];
        bool first[256];
        for (uint32_t k = 0; k < NN; k++) { pos[k] = start[(size_t)p * NN + k]; word[k] = pos[k] >> 4; acc[k] = 0; first[k] = true; }
        auto flush = [&](uint32_t k, bool atomic) {
            if (!acc[k]) return;
            u64* tgt = &L[h.nodes[k].off + word[k] / 22].w[word[k] % 22];
            if (atomic) __atomic_fetch_or(tgt, acc[k], __ATOMIC_RELAXED);
            else *tgt = acc[k];
        };
        u64 a = n * p / P, b = n * (p + 1) / P;
        for (u64 i = a; i < b; i++) {
            const u8 c = B[i];
            const u64 code = h.code[c];
            const uint32_t len = h.code_len[c];
            for (uint32_t d = 0; d < len; d++) {
                const uint32_t k = path[c][d];
                const u64 q = pos[k]++;
                if ((q >> 4) != word[k]) {
                    flush(k, first[k]);
                    first[k] = false; word[k] = q >> 4; acc[k] = 0;
                }
                acc[k] |= ((code >> (4 * d)) & 15) << (4 * (q & 15));
            }
        }
        for (uint32_t k = 0; k < NN; k++) flush(k, true);
    }
    // padding digits past a node's end are 0: they never enter a rank below len, so counts stay exact
    for (uint32_t k = 0; k < NN; k++) {
        const u64 nl = h.nodes[k].len / LB16 + 1;
        Line16* l = L + h.nodes[k].off;
        const int PP = nl > 4096 ? threads * 4 : 1;
        std::vector<std::array<u64, 15>> part(PP + 1, std::array<u64, 15>{});
#pragma omp parallel for schedule(static) num_threads(threads) if (PP > 1)
        for (int pp = 0; pp < PP; pp++) {
            u64 a = nl * pp / PP, b = nl * (pp + 1) / PP;
            std::array<u64, 15> r{};
            for (u64 j = a; j < b; j++)
                for (int w = 0; w < 22; w++) for (int c = 0; c < 15; c++) r[c] += __builtin_popcountll(match16(l[j].w[w], c));
            part[pp + 1] = r;
        }
        for (int pp = 0; pp < PP; pp++) for (int c = 0; c < 15; c++) part[pp + 1][c] += part[pp][c];
#pragma omp parallel for schedule(static) num_threads(threads) if (PP > 1)
        for (int pp = 0; pp < PP; pp++) {
            u64 a = nl * pp / PP, b = nl * (pp + 1) / PP;
            std::array<u64, 15> r = part[pp];
            for (u64 j = a; j < b; j++) {
                l16_set(l[j], r.data());
                for (int w = 0; w < 22; w++) for (int c = 0; c < 15; c++) r[c] += __builtin_popcountll(match16(l[j].w[w], c));
            }
        }
    }
    return L;
}

// run-length BWT of B[0, n): codes set so that a backward-search step is two "levels" (Shard::level); bytes = size of wt.bin
static inline u8* build_rl(const u8* B, u64 n, const u64 freq[256], Header& h, int threads, u64& bytes) {
    h.arity = 1; h.nnodes = 1;
    for (int c = 0; c < 256; c++) { h.code_len[c] = freq[c] ? 2 : 0; h.code[c] = c; }
    const u64 RBL = getenv("FSX_RL_ROWS") ? strtoull(getenv("FSX_RL_ROWS"), nullptr, 10) : 1024;
    if (RBL != 1024 && RBL != 2048) { fprintf(stderr, "FSX_RL_ROWS: 1024 or 2048\n"); abort(); }
    const u64 ns = rl_supers(n), nb = rl_blocks(n, RBL);
    std::vector<u64> st(ns * 256, 0);
    std::vector<uint32_t> sz(nb, 0);
    std::vector<std::string> out(ns);
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads)
    for (u64 k = 0; k < ns; k++) {
        const u64 a = k * RSB, e = std::min(n, a + RSB);
        u64 f[256] = {};
        for (u64 i = a; i < e; i++) f[B[i]]++;
        uint32_t loc[256], nl = 0;
        for (int c = 0; c < 256; c++) loc[c] = f[c] ? nl++ : 255;
        if (nl > 255) { fprintf(stderr, "all 256 byte values within 65536 rows\n"); abort(); }
        for (int c = 0; c < 256; c++) st[k * 256 + c] = f[c] << 8 | loc[c];
        std::vector<uint16_t> cnt(nl, 0);
        std::string& o = out[k];
        for (u64 b = k * (RSB / RBL); b < std::min(nb, (k + 1) * (RSB / RBL)); b++) {
            const u64 x = b * RBL, y = std::min(n, x + RBL);
            std::string hd, ln;
            for (u64 i = x; i < y;) { u64 j = i + 1; while (j < y && B[j] == B[i] && j - i < 256) j++; hd += (char)B[i]; ln += (char)(j - i - 1); i = j; }
            const size_t s0 = o.size();
            const bool raw = 2 * hd.size() >= y - x && y > x;
            const uint16_t w[2] = {raw ? (uint16_t)0xFFFF : (uint16_t)hd.size(), (uint16_t)nl};
            o.append((const char*)w, 4);
            o.append((const char*)cnt.data(), 2 * nl);
            if (raw) o.append((const char*)B + x, y - x); else { o += hd; o += ln; }
            for (u64 i = x; i < y; i++) cnt[loc[B[i]]]++;
            while (o.size() % 16) o += '\0';
            sz[b] = (uint32_t)((o.size() - s0) / 16);
        }
    }
    u64 acc[256] = {};
    for (u64 k = 0; k < ns; k++) for (int c = 0; c < 256; c++) { u64& e = st[k * 256 + c]; const u64 f = e >> 8; e = acc[c] << 8 | (e & 255); acc[c] += f; }
    u64 tot = 0;
    std::vector<uint32_t> bp(nb);
    for (u64 b = 0; b < nb; b++) { if (tot >> 32) { fprintf(stderr, "run-length BWT over 64 GB\n"); abort(); } bp[b] = (uint32_t)tot; tot += sz[b]; }
    const u64 o1 = ns * 256 * 8, o2 = o1 + (nb * 4 + 15) / 16 * 16;
    bytes = o2 + tot * 16 + 512;  // readers may load a little past the last block
    u8* p = big_alloc(bytes);
    memcpy(p, st.data(), o1); memcpy(p + o1, bp.data(), nb * 4);
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads)
    for (u64 k = 0; k < ns; k++) if (!out[k].empty()) memcpy(p + o2 + (u64)bp[k * (RSB / RBL)] * 16, out[k].data(), out[k].size());
    h.nlines = RBL;
    return p;
}
static inline Line4* build_wt4(const u8* B, u64 n, Header& h, int threads) {
    Line4* L = (Line4*)big_alloc(h.nlines * sizeof(Line4));
    const int P = threads * 8;
    std::vector<u64> hist((size_t)P * 256, 0);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int p = 0; p < P; p++) {
        u64 a = n * p / P, b = n * (p + 1) / P;
        u64 hh[256] = {};
        for (u64 i = a; i < b; i++) hh[B[i]]++;
        for (int c = 0; c < 256; c++) hist[(size_t)p * 256 + c] = hh[c];
    }
    const uint32_t NN = h.nnodes;
    std::vector<std::array<uint8_t, 32>> path(256);
    for (int c = 0; c < 256; c++) {
        int nd = 0;
        for (uint32_t d = 0; d < h.code_len[c]; d++) { path[c][d] = (uint8_t)nd; nd = h.child4[nd][(h.code[c] >> (2 * d)) & 3]; }
    }
    std::vector<u64> start((size_t)P * NN, 0), run(NN, 0);
    for (int p = 0; p < P; p++) {
        for (uint32_t k = 0; k < NN; k++) start[(size_t)p * NN + k] = run[k];
        for (int c = 0; c < 256; c++) {
            u64 f = hist[(size_t)p * 256 + c];
            if (f) for (uint32_t d = 0; d < h.code_len[c]; d++) run[path[c][d]] += f;
        }
    }
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int p = 0; p < P; p++) {
        u64 pos[256], word[256], acc[256];
        bool first[256];
        for (uint32_t k = 0; k < NN; k++) { pos[k] = start[(size_t)p * NN + k]; word[k] = pos[k] >> 5; acc[k] = 0; first[k] = true; }
        auto flush = [&](uint32_t k, bool atomic) {
            if (!acc[k]) return;
            u64* tgt = &L[h.nodes[k].off + word[k] / 6].w[word[k] % 6];
            if (atomic) __atomic_fetch_or(tgt, acc[k], __ATOMIC_RELAXED);
            else *tgt = acc[k];
        };
        u64 a = n * p / P, b = n * (p + 1) / P;
        for (u64 i = a; i < b; i++) {
            const u8 c = B[i];
            const u64 code = h.code[c];
            const uint32_t len = h.code_len[c];
            for (uint32_t d = 0; d < len; d++) {
                const uint32_t k = path[c][d];
                const u64 q = pos[k]++;
                if ((q >> 5) != word[k]) {
                    flush(k, first[k]);
                    first[k] = false; word[k] = q >> 5; acc[k] = 0;
                }
                acc[k] |= ((code >> (2 * d)) & 3) << (2 * (q & 31));
            }
        }
        for (uint32_t k = 0; k < NN; k++) flush(k, true);
    }
    // padding digits past a node's end are 0: they never enter a rank below len, so counts stay exact
    // per-line counts: each node in parallel chunks (two passes) so the root of a large shard is not one long scan
    for (uint32_t k = 0; k < NN; k++) {
        const u64 nl = h.nodes[k].len / LB4 + 1;
        Line4* l = L + h.nodes[k].off;
        const int PP = nl > 4096 ? threads * 4 : 1;
        std::vector<std::array<u64, 3>> part(PP + 1, {0, 0, 0});
#pragma omp parallel for schedule(static) num_threads(threads) if (PP > 1)
        for (int pp = 0; pp < PP; pp++) {
            u64 a = nl * pp / PP, b = nl * (pp + 1) / PP, r[3] = {0, 0, 0};
            for (u64 j = a; j < b; j++)
                for (int w = 0; w < 6; w++) for (int c = 0; c < 3; c++) r[c] += __builtin_popcountll(match4(l[j].w[w], c));
            part[pp + 1] = {r[0], r[1], r[2]};
        }
        for (int pp = 0; pp < PP; pp++) for (int c = 0; c < 3; c++) part[pp + 1][c] += part[pp][c];
#pragma omp parallel for schedule(static) num_threads(threads) if (PP > 1)
        for (int pp = 0; pp < PP; pp++) {
            u64 a = nl * pp / PP, b = nl * (pp + 1) / PP, r[3] = {part[pp][0], part[pp][1], part[pp][2]};
            for (u64 j = a; j < b; j++) {
                l4_set(l[j], r[0], r[1], r[2]);
                for (int w = 0; w < 6; w++) for (int c = 0; c < 3; c++) r[c] += __builtin_popcountll(match4(l[j].w[w], c));
            }
        }
    }
    return L;
}

// ones-before counts of a single bitvector in Line layout (nl lines), parallel two-pass scan
static inline void line_counts(Line* l, u64 nl, int threads) {
    const int P = threads * 4;
    std::vector<u64> part(P + 1, 0);
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int p = 0; p < P; p++) {
        u64 a = nl * p / P, b = nl * (p + 1) / P, r = 0;
        for (u64 j = a; j < b; j++) for (int w = 0; w < 7; w++) r += __builtin_popcountll(l[j].w[w]);
        part[p + 1] = r;
    }
    for (int p = 0; p < P; p++) part[p + 1] += part[p];
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int p = 0; p < P; p++) {
        u64 a = nl * p / P, b = nl * (p + 1) / P, r = part[p];
        for (u64 j = a; j < b; j++) { l[j].cnt = r; for (int w = 0; w < 7; w++) r += __builtin_popcountll(l[j].w[w]); }
    }
}

// ---------------------------------------------------------------- query
}  // namespace fsx
#include "rows.hpp"
#include "starts.hpp"
namespace fsx {
struct Shard {
    Header h;
    RowTab RT;  // rows.bin (fsx_rows): the event of every row
    Starts SB;  // starts.bin (fsx_starts): where backward searches start
    Region wt, samp, doff, moff, marks, qt, kgr, q8r, htr, anr;
    const AnHeader* AH = nullptr;
    const u32* AD = nullptr;
    const uint16_t* AF = nullptr;
    const u8* AP = nullptr;
    inline u64 an_pos(u64 y) const { u64 v = 0; memcpy(&v, AP + 5 * y, 5); return v; }
    const HtHeader* HT = nullptr;
    const HtSlot* HS = nullptr;
    Region evr;
    const uint32_t* EI = nullptr;
    const EvRec* ER = nullptr;
    Region mxr;
    const uint32_t *X1 = nullptr, *X2 = nullptr;
    const Q8Header* Q8H = nullptr;
    const Q8Slot* Q8S = nullptr;
    const KgHeader* KH = nullptr;  // kg.bin (fsx_kgram): K-byte blocks at every K-th text position, by hash
    const uint32_t* KD = nullptr;  // bucket directory: entries of bucket x are [KD[x], KD[x + 1])
    const uint16_t* KF = nullptr;  // layout 3: fingerprints
    const uint32_t* KB = nullptr;  // layout 3: blocks
    const u64* KE = nullptr;       // entries: (32-bit fingerprint << 32) | block index
    const u64* Q2 = nullptr;  // q3.bin (fsx_qtab): [lo, hi) of every 2-byte prefix (65536 pairs), then
    const u64* Q3 = nullptr;  // of every 3-byte prefix (2^24 pairs), index = bytes in text order
    TextStore text, meta;
    const Line* L = nullptr;
    const Line4* L4 = nullptr;  // the same lines when h.arity == 4
    RlView R;  // h.arity == 1
    const Line16* L16 = nullptr;  // 256-byte blocks when h.arity == 16
    const Line* MK = nullptr;  // marks (samp_mode 1)
    const uint32_t* MB = nullptr;  // or mk8.bin (fsx_compact): sampled rows before each 256 rows, then
    const u8* MO = nullptr;        // the low 8 bits of every sampled row
    const u64* D = nullptr;   // doc starts
    // set when the index has grams.bin (grams.hpp): offsets in the text of event d, len bytes long, where q may start (first, past the last), from the lists of 3 bytes
    const struct Grams* GR = nullptr; void (*narrow)(const Grams&, const u8* q, size_t m, u64 d, u64 len, std::vector<std::pair<u64, u64>>&) = nullptr; static constexpr u64 BIG = 12288;
    std::vector<uint32_t> DB;  // DB[b] = first document starting after byte b << 20 (built at load, 4 bytes per MB of text)
    const u64* M = nullptr;   // meta starts, ndocs + 1 entries
    std::string dir;

    void open(const std::string& d, bool ram) {
        dir = d;
        FILE* f = fopen((d + "/hdr.bin").c_str(), "rb");
        if (!f || fread(&h, 1, sizeof(h), f) < offsetof(Header, arity)) throw std::runtime_error("hdr " + d);  // older: binary
        fclose(f);
        if (h.magic != MAGIC) throw std::runtime_error("bad magic " + d);
        if (!h.samp_unit) h.samp_unit = 1;  // headers written before this field have padding there
        wt.open_file(d + "/wt.bin", ram);
        samp.open_file(d + "/samp.bin", ram);
        FILE* pf = fopen((d + "/parts.txt").c_str(), "r");
        bool zt = access((d + "/text.zix").c_str(), F_OK) == 0, zm = access((d + "/meta.zix").c_str(), F_OK) == 0;
        const bool tcf = access((d + "/text.tc").c_str(), F_OK) == 0 && !getenv("FSX_RAW_TEXT");
        if (tcf) { text.tc = new TextCodes(); text.tc->open(d + "/text.tc", ram); text.paths.push_back(d + "/text.tc"); }
        if (zt) text.add_z(d + "/text", ram);
        if (zm) meta.add_z(d + "/meta", ram);
        if ((zt || tcf) && zm) { if (pf) fclose(pf); pf = nullptr; }
        else if (pf) {  // text and metadata live in the prepare parts
            char path[4096];
            unsigned long long tb, mb; std::vector<std::pair<u64, std::string>> tx, me;
            while (fscanf(pf, "%llu %llu %4095s", &tb, &mb, path) == 3) {
                if (!zt && !tcf) tx.push_back({tb, std::string(path) + ".text"});
                if (!zm) me.push_back({mb, std::string(path) + ".meta"});
            }
            const std::string one = d + "/text.bin";  // the texts of all parts in one file: mapped at once, where the parts must be copied to follow each other in memory
            if (tx.size() > 1 && !tx[0].first && access(one.c_str(), F_OK) == 0 && file_size(one) == tx.back().first + file_size(tx.back().second)) text.add(one, 0, ram); else text.add_all(tx, ram);
            meta.add_all(me, ram);
            fclose(pf);
        } else {
            if (!zt && !tcf) text.add(d + "/text.bin", 0, ram);
            if (!zm) meta.add(d + "/meta.bin", 0, ram);
        }
        doff.open_file(d + "/doff.bin", ram);
        moff.open_file(d + "/moff.bin", ram);
        if (h.samp_mode == 1 && h.rl_marks) {
        } else if (h.samp_mode == 1 && access((d + "/mk8.bin").c_str(), F_OK) == 0) {
            marks.open_file(d + "/mk8.bin", ram);
            MB = (const uint32_t*)marks.p; MO = marks.p + ((h.n >> 8) + 2) * 4;
        } else if (h.samp_mode == 1) { marks.open_file(d + "/marks.bin", ram); MK = (const Line*)marks.p; }
        if (access((d + "/kg.bin").c_str(), F_OK) == 0) {
            kgr.open_file(d + "/kg.bin", ram);
            KH = (const KgHeader*)kgr.p;
            if (KH->magic == KG_MAGIC1) { fprintf(stderr, "%s: kg.bin has the old layout, ignored\n", d.c_str()); KH = nullptr; }
            else if (KH->magic != KG_MAGIC && KH->magic != KG_MAGIC3 && KH->magic != KG_MAGIC4) throw std::runtime_error("bad kg.bin " + d);
            if (KH) {
                KD = (const uint32_t*)(kgr.p + sizeof(KgHeader));
                KE = (const u64*)(kgr.p + sizeof(KgHeader) + (((1ULL << KH->b) + 1) * 4 + 7) / 8 * 8);
                if (KH->magic == KG_MAGIC3 || KH->magic == KG_MAGIC4) { KF = (const uint16_t*)KE; KB = (const uint32_t*)(KF + (KH->nent + 3) / 4 * 4); }
            }
        }
        if (access((d + "/an.bin").c_str(), F_OK) == 0 && g_an) {
            anr.open_file(d + "/an.bin", ram);
            AH = (const AnHeader*)anr.p;
            if (AH->magic != AN_MAGIC) throw std::runtime_error("bad an.bin " + d);
            AD = (const u32*)(anr.p + sizeof(AnHeader)); AF = (const uint16_t*)(AD + (1ULL << AH->b) + 2); AP = (const u8*)(AF + (AH->nent + 3) / 4 * 4);
        }
        if (access((d + "/mx.bin").c_str(), F_OK) == 0) {
            mxr.open_file(d + "/mx.bin", ram);
            const MxHeader* m = (const MxHeader*)mxr.p;
            if (m->magic != MX_MAGIC || m->n != h.n) throw std::runtime_error("bad mx.bin " + d);
            X1 = (const uint32_t*)(mxr.p + sizeof(MxHeader)); X2 = X1 + m->n1;
        }
        if (access((d + "/ht.bin").c_str(), F_OK) == 0) {
            htr.open_file(d + "/ht.bin", ram);
            HT = (const HtHeader*)htr.p;
            if (HT->magic != HT_MAGIC) throw std::runtime_error("bad ht.bin " + d);
            HS = (const HtSlot*)(htr.p + sizeof(HtHeader));
            if (access((d + "/ev.bin").c_str(), F_OK) == 0) {
                evr.open_file(d + "/ev.bin", ram);
                const EvHeader* eh = (const EvHeader*)evr.p;
                if (eh->magic != EV_MAGIC || eh->nslots != HT->nslots || eh->nnodes != HT->nnodes) throw std::runtime_error("ev.bin does not belong to ht.bin " + d);
                EI = (const uint32_t*)(evr.p + sizeof(EvHeader)); ER = (const EvRec*)(EI + (eh->nslots + 1) / 2 * 2);
            }
        }
        if (access((d + "/q8.bin").c_str(), F_OK) == 0) {
            q8r.open_file(d + "/q8.bin", ram);
            Q8H = (const Q8Header*)q8r.p;
            if (Q8H->magic != Q8_MAGIC && Q8H->magic != Q8_MAGIC2) throw std::runtime_error("bad q8.bin " + d);
            Q8S = (const Q8Slot*)(q8r.p + sizeof(Q8Header));
        }
        if (access((d + "/q3.bin").c_str(), F_OK) == 0) {
            qt.open_file(d + "/q3.bin", ram);
            Q2 = (const u64*)qt.p; Q3 = Q2 + 2 * 65536;
        }
        L = (const Line*)wt.p;
        L4 = (const Line4*)wt.p;
        L16 = (const Line16*)wt.p;
        if (h.arity == 1) { R.init(wt.p, h.n, h.nlines); R.marks = h.rl_marks == 1; if (R.marks && R.RBL != 1024) throw std::runtime_error("marks need blocks of 1024 rows " + d); }
        else if (h.arity != 4 && h.arity != 16) h.arity = 2;
        D = (const u64*)doff.p;
        DB.resize((h.n >> 20) + 2);
        for (u64 b = 0; b < DB.size(); b++) DB[b] = (uint32_t)(std::upper_bound(D, D + h.ndocs, b << 20) - D);
        M = (const u64*)moff.p;
        if (!getenv("ILOGS_NOROWS")) RT.open(d + "/rows.bin", ram, h.n, h.ndocs);
        if (!getenv("ILOGS_NOSTARTS")) SB.open(d + "/starts.bin", ram, h.n);
    }

    // one wavelet-tree level of a backward-search step for code digit/bit d: lo and hi walk together so their misses overlap
    inline void level(int& nd, u64 code, uint32_t d, u64& lo, u64& hi) const {
        if (h.arity == 1) {  // two steps per byte: fetch the blocks (their pointers were prefetched), then count
            if (d == 0) { R.pf2(lo); if (hi >> R.sh != lo >> R.sh) R.pf2(hi); return; }
            lo = R.rank((u8)code, lo); hi = R.rank((u8)code, hi);
            return;
        }
        const Node& N = h.nodes[nd];
        if (h.arity == 16) {
            const Line16* B = L16 + N.off;
            const u64 g = (code >> (4 * d)) & 15;
            lo = rank16(B, lo, g); hi = rank16(B, hi, g);
            nd = h.child16[nd][g];
        } else if (h.arity == 4) {
            const Line4* B = L4 + N.off;
            const u64 g = (code >> (2 * d)) & 3;
            lo = rank4(B, lo, g); hi = rank4(B, hi, g);
            nd = h.child4[nd][g];
        } else {
            const Line* B = L + N.off;
            const u64 r1 = rank1(B, lo), r2 = rank1(B, hi);
            if ((code >> d) & 1) { lo = r1; hi = r2; } else { lo -= r1; hi -= r2; }
            nd = N.child[(code >> d) & 1];
        }
    }
    inline const void* line_of(int nd, u64 i) const {
        if (h.arity == 1) return R.bp + (i >> R.sh);
        if (h.arity == 16) return (const void*)(L16 + h.nodes[nd].off + i / LB16);
        return h.arity == 4 ? (const void*)(L4 + h.nodes[nd].off + i / LB4) : (const void*)(L + h.nodes[nd].off + i / LB);
    }
    // prefetch what a rank at row i of node nd reads (a 16-ary block is 4 lines; the counts line and the digits up to i)
    inline void pf(int nd, u64 i) const {
        if (h.arity == 1) { hint(R.bp + (i >> R.sh)); return; }
        const char* p = (const char*)line_of(nd, i);
        hint(p);
        if (h.arity == 16) {
            const u64 last = (80 + 8 * ((i % LB16) >> 4) + 7) / 64;  // the rank reads lines 0..last of the block
            for (u64 k = 1; k <= std::min<u64>(last, 3); k++) __builtin_prefetch(p + 64 * k);
        }
    }

    // one backward-search step with character c (empty range: lo = hi = 0)
    inline void bstep(u8 c, u64& lo, u64& hi) const {
        const uint32_t len = h.code_len[c];
        if (!len) { lo = hi = 0; return; }
        int nd = 0;
        for (uint32_t d = 0; d < len; d++) level(nd, h.code[c], d, lo, hi);
        lo += h.C[c]; hi += h.C[c];
        if (lo >= hi) lo = hi = 0;
    }
    // range of the last 3 (or 2, or 1) pattern bytes from q3.bin or C; returns the pattern bytes still to consume
    inline size_t start(const u8* q, size_t m, u64& lo, u64& hi) const {
        if (SB && !text.z && m >= 4) {
            u32 L; const SbSlot* z = SB.find(q, m, L);
            if (z && text.eq(z->b & Starts::M36, q + m - L, L)) { lo = z->a & Starts::M36; hi = lo + (z->b >> 36); return m - L; }
        }
        if (Q8H && g_q8 && m >= 4) {  // longest suffix of 8..4 bytes in q8.bin (all slots fetched at once)
            const uint32_t Lm = (uint32_t)std::min<size_t>(m, 8);
            u64 kb[9], sl[9];
            const u64 ns = Q8H->nslots;
            const bool any = Q8H->magic == Q8_MAGIC2;
            for (uint32_t L = Lm; L >= 4; L--) {
                kb[L] = q8_key(q + m - L, L);
                sl[L] = any ? reduce(q8_hash(kb[L], L), ns) : q8_hash(kb[L], L) & (ns - 1);
                hint(Q8S + sl[L]);
            }
            for (uint32_t L = Lm; L >= 4; L--) {
                for (u64 x = sl[L];; x = x + 1 == ns ? 0 : x + 1) {
                    const Q8Slot& z = Q8S[x];
                    if (!z.len) break;
                    if (z.len == L && z.kb == kb[L]) { lo = z.lo; hi = z.hi; return m - L; }
                }
            }
        }
        if (Q3 && m >= 3) {
            const u64 g = ((u64)q[m - 3] << 16) | ((u64)q[m - 2] << 8) | q[m - 1];
            lo = Q3[2 * g]; hi = Q3[2 * g + 1];
            return m - 3;
        }
        if (Q2 && m >= 2) {
            const u64 g = ((u64)q[m - 2] << 8) | q[m - 1];
            lo = Q2[2 * g]; hi = Q2[2 * g + 1];
            return m - 2;
        }
        lo = h.C[q[m - 1]]; hi = h.C[q[m - 1] + 1];
        return m - 1;
    }

    // [lo, hi) of rows whose suffix starts with q
    inline std::pair<u64, u64> find(const u8* q, size_t m) const {
        if (m == 0) return {0, h.n};
        u64 lo, hi;
        const size_t k0 = start(q, m, lo, hi);  // last bytes: their range comes from C or q3.bin directly
        if (lo >= hi) return {0, 0};
        for (size_t k = k0; k-- > 0;) {
            const u8 c = q[k];
            const uint32_t len = h.code_len[c];
            if (!len) return {0, 0};
            const u64 code = h.code[c];
            int nd = 0;
            for (uint32_t d = 0; d < len; d++) level(nd, code, d, lo, hi);
            lo += h.C[c]; hi += h.C[c];
            if (lo >= hi) return {0, 0};
        }
        return {lo, hi};
    }

    inline u64 lf(u64 i) const {
        if (h.arity == 1) { u64 in; const u8 c = R.sym_in(i, in); return h.C[c] + R.head(c, i) + in; }
        int nd = 0;
        if (h.arity == 16) {
            for (;;) {
                u64 g;
                i = digit_rank16(L16 + h.nodes[nd].off, i, g);
                const int ch = h.child16[nd][g];
                if (ch < 0) return h.C[-ch - 1] + i;
                nd = ch;
            }
        }
        if (h.arity == 4) {
            for (;;) {
                u64 g;
                i = digit_rank4(L4 + h.nodes[nd].off, i, g);
                const int ch = h.child4[nd][g];
                if (ch < 0) return h.C[-ch - 1] + i;
                nd = ch;
            }
        }
        for (;;) {
            const Node& N = h.nodes[nd];
            u64 b;
            const u64 r1 = bit_rank1(L + N.off, i, b);
            i = b ? r1 : i - r1;
            const int ch = N.child[b];
            if (ch < 0) return h.C[-ch - 1] + i;
            nd = ch;
        }
    }

    // text position of row i
    inline u64 locate(u64 i) const {
        u64 k = 0;
        if (MB || R.marks) {
            u64 sl;
            while (!sampled(i, sl)) { i = lf(i); k++; }
            return (get_sample(samp.p + sl * h.sb, h.sb) * h.samp_unit + k) % h.n;
        }
        if (h.samp_mode == 1) {
            u64 b;
            u64 r = bit_rank1(MK, i, b);
            while (!b) {  // the marks line of the next row is fetched while its LF step walks the tree
                i = lf(i); k++;
                __builtin_prefetch(MK + i / LB);
                r = bit_rank1(MK, i, b);
            }
            return (get_sample(samp.p + r * h.sb, h.sb) * h.samp_unit + k) % h.n;
        }
        while (i % h.s) { i = lf(i); k++; }
        return (get_sample(samp.p + (i / h.s) * h.sb, h.sb) + k) % h.n;
    }

    // Backward search that stops early: once the rows left are few and many pattern bytes remain, locate those rows and
    // compare the rest of the pattern with text.bin directly.
    struct Hits {
        u64 lo = 0, hi = 0;        // exact row range (direct == false)
        bool direct = false;
        std::vector<u64> pos;      // verified text positions of full matches (direct == true)
        u64 count() const { return direct ? pos.size() : hi - lo; }
    };
    bool parts_fit(const u8* q, size_t m) const { return m >= LONG && SB && RT && !text.z && !text.tc && !memchr(q, 0xFF, m) && !memchr(q, 0xFA, m); }
    Hits search(const u8* q, size_t m, bool early = true, bool part = true) const {
        Hits H;
        if (m == 0) { H.hi = h.n; return H; }
        u64 lo, hi; const bool ev = early && RT && !text.z && !text.tc && !memchr(q, 0xFF, m) && !memchr(q, 0xFA, m);
        const bool an = an_fits(LONG + 8);  // with an.bin long strings are found there before this
        if (part && !an && ev && parts_fit(q, m) && by_part(q, m, H.pos)) { H.direct = true; return H; }
        const size_t k0 = start(q, m, lo, hi);
        if (lo >= hi) return H;
        if (k0 == 0) { H.lo = lo; H.hi = hi; return H; }
        uint32_t run = 0; u64 few = ev ? an ? 32 : FEW : 0;
        for (size_t k = k0; k-- > 0;) {
            if (hi - lo <= few && 700 + (hi - lo) * 250 < (k + 1) * 500) { if (by_events(q, m, k + 1, lo, hi, H.pos)) { H.direct = true; return H; } few = (hi - lo) / 2; }
            const u8 c = q[k];
            const uint32_t len = h.code_len[c];
            if (!len) return H;
            const u64 code = h.code[c];
            int nd = 0;
            for (uint32_t d = 0; d < len; d++) {
                if (g_willneed) hint2(line_of(nd, lo), line_of(nd, hi));  // two pages: their faults overlap
                level(nd, code, d, lo, hi);
            }
            lo += h.C[c]; hi += h.C[c];
            if (lo >= hi) return H;
            run = hi - lo <= 4 ? run + 1 : 0;
            // a locate is ~s LF steps (SA-order samples), so verify only a few rows and only when far more pattern is left;
            // an absent pattern usually ends within a few more steps, so a loose trigger would cost it locates for nothing
            if (early && !RT && this->early(lo, hi, k, run)) {  // rows [lo, hi) match q[k..m); check q[0..k) in the text
                H.direct = true;
                for (u64 r = lo; r < hi; r++) {
                    u64 p = locate(r);
                    if (p >= k && text.eq(p - k, q, k)) H.pos.push_back(p - k);
                }
                std::sort(H.pos.begin(), H.pos.end());
                return H;
            }
        }
        H.lo = lo; H.hi = hi;
        return H;
    }
    // rows [lo, hi) match q[k..m), and a step back costs about 500 ns: when it is faster, finds all occurrences of q in the text of the events of these rows. q must lie within an event
    bool by_events(const u8* q, size_t m, size_t k, u64 lo, u64 hi, std::vector<u64>& pos) const {
        const u64 r = hi - lo; const double most = k * 500. - 700; uint32_t d[FEW + 8]; RT.docs(lo, hi, d); std::sort(d, d + r); const size_t nd = std::unique(d, d + r) - d; double t = 0;
        for (size_t i = 0; i < nd; i++) __builtin_prefetch(D + d[i]);
        const auto end = [&](u64 x) { return x + 1 < h.ndocs ? D[x + 1] : h.n - 1; };
        for (size_t i = 0; i < nd; i++) { const u64 n = end(d[i]) - D[d[i]]; t += 150 + std::min(n / 12., GR && n > BIG ? 2500 : 1e18); if (t > most) return false; }
        pos.clear(); in_events(q, m, d, nd, pos); return true; }
    // all places of q, which holds no separator, in the texts of nd events, added to pos; in order for ascending events
    void in_events(const u8* q, size_t m, const uint32_t* d, size_t nd, std::vector<u64>& pos) const {
        const auto end = [&](u64 x) { return x + 1 < h.ndocs ? D[x + 1] : h.n - 1; }; constexpr size_t AH = 32;
        for (size_t i = 0; i < std::min(nd, AH); i++) { const u8* p = text.addr(D[d[i]]); __builtin_prefetch(p); __builtin_prefetch(p + 64); }
        const auto f = [&](size_t i) { return h.C[q[i] + 1] - h.C[q[i]]; }; size_t a = 0, b = m - 1; for (size_t i = 1; i < m; i++) if (f(i) < f(a)) a = i; if (a == b) b = 0; for (size_t i = 0; i < m; i++) if (i != a && f(i) < f(b)) b = i;  // the two rarest bytes
        const __m512i A = _mm512_set1_epi8((char)q[a]), Z = _mm512_set1_epi8((char)q[b]); std::string own; std::vector<std::pair<u64, u64>> part;
        for (size_t i = 0; i < nd; i++) { if (i + AH < nd) { if (i + 2 * AH < nd) __builtin_prefetch(D + d[i + 2 * AH]); const u8* p = text.addr(D[d[i + AH]]); __builtin_prefetch(p); __builtin_prefetch(p + 64); } const u64 at = D[d[i]], n = end(d[i]) - at; if (n < m) continue; const u8* p = text.addr(at); if (text.parts.size() > 1 && std::upper_bound(text.base.begin(), text.base.end(), at) != std::upper_bound(text.base.begin(), text.base.end(), at + n - 1)) { own.clear(); text.copy(at, n, own); p = (const u8*)own.data(); }
            part.assign(1, {0, n - m + 1}); if (GR && n > BIG && m >= 3 && q[0] != 0xFF) { narrow(*GR, q, m, d[i], n - 1, part); for (auto& x : part) { x.first++; x.second++; } }  // (the text starts after the separator)
            for (auto& [from, e] : part) for (u64 x = from; x < e; x += 64) { const u64 l = e - x; const __mmask64 in = l >= 64 ? ~0ULL : (1ULL << l) - 1; __mmask64 y = _mm512_mask_cmpeq_epi8_mask(in, _mm512_maskz_loadu_epi8(in, p + x + a), A); if (!y) continue;
                y = _mm512_mask_cmpeq_epi8_mask(y, _mm512_maskz_loadu_epi8(in, p + x + b), Z); for (; y; y &= y - 1) { const u64 w = x + (u64)__builtin_ctzll(y); if (!memcmp(p + w, q, m)) pos.push_back(at + w); } } }
    }
    static constexpr u64 FEW = 256, LONG = 44;
    // a long string: of some parts of it the one with the fewest rows is looked up, and q in the events of these rows. false: too many, pos empty
    bool by_part(const u8* q, size_t m, std::vector<u64>& pos) const {
        constexpr u32 N = 8; const u32 L = SB.len[0], n = (u32)std::min<size_t>(N, 2 + (m - L) / 12); size_t end = m; u64 least = ~0ULL, g[N], y[N];
        for (u32 i = 0; i < n; i++) { const size_t e = m - (m - L) * i / (n - 1); g[i] = Starts::hash(q + e - L, L); y[i] = 4 * reduce(g[i], SB.h->lines); __builtin_prefetch(SB.S + y[i]); }
        for (u32 i = 0; i < n; i++) { u64 c = 0; for (u64 x = y[i]; SB.S[x].b; x = x + 1 == 4 * SB.h->lines ? 0 : x + 1) if (SB.S[x].a >> 36 == (g[i] & Starts::MOST)) { c = SB.S[x].b >> 36; break; } if (c < least) { least = c; end = m - (m - L) * i / (n - 1); } if (!c) break; }  // not listed: rare
        if (least > 4 * FEW) return false; u64 lo, hi; size_t k = start(q, end, lo, hi); u64 few = FEW;
        for (u32 st = 0; lo < hi; st++) { const u64 r = hi - lo; if (r <= few && 700 + r * 250 < m * 500) { if (by_events(q, m, m, lo, hi, pos)) return true; few = r / 2; } if (!k || st >= 24) return false; bstep(q[--k], lo, hi); }
        return true; }
    // events of places in the text
    void docs_at(std::vector<u64>& p) const {
        const size_t n = p.size(); const auto b = [&](size_t i) { return D + DB[std::min<u64>(p[i] >> 20, DB.size() - 1)]; };
        for (size_t i = 0; i < n; i++) { if (i + 16 < n) __builtin_prefetch(&DB[p[i + 16] >> 20]); if (i + 8 < n) { const u64* a = b(i + 8); __builtin_prefetch(a); const u64* e = D + DB[std::min<u64>((p[i + 8] >> 20) + 1, DB.size() - 1)]; __builtin_prefetch(a + (e - a) / 2); __builtin_prefetch(a + (e - a) / 4); __builtin_prefetch(a + (e - a) * 3 / 4); } p[i] = doc_of(p[i]); }
    }
    // full matches among rows [lo, hi) that match q[k..m): positions p - k with q[0..k) == T[p-k..p)
    u64 verify(const u8* q, size_t k, u64 lo, u64 hi, std::vector<u64>* pos = nullptr) const {
        u64 c = 0;
        for (u64 r = lo; r < hi; r++) {
            u64 p = locate(r);
            if (p >= k && text.eq(p - k, q, k)) { c++; if (pos) pos->push_back(p - k); }
        }
        return c;
    }
    // (not with a zstd text store: a check would decompress a block, slower than the remaining LF steps). run = pattern
    // bytes consumed since the range got small: a pattern absent from the shard usually empties within a few more bytes
    // (median 2-4 on FineWeb-Edu), far cheaper than the locates, so the check waits early_delay() bytes.
    // row i sampled? slot = its sample index
    inline const u8* marks_of(u64 i, uint32_t& a, uint32_t& n) const {  // low bytes of the sampled rows of the 256 rows around i; a = slot of the first (0: relative)
        if (R.marks) {
            const RlView::Mk* m = (const RlView::Mk*)R.start(i); const uint32_t q = (uint32_t)(i & (R.RBL - 1)) >> 8, f = q ? m->q[q - 1] : 0;
            a = m->base + f; n = m->q[q] - f; return m->lo + f;
        }
        a = MB[i >> 8]; n = MB[(i >> 8) + 1] - a; return MO + a;
    }
    inline bool sampled(u64 i, u64& slot) const {
        if (MB || R.marks) {
            uint32_t a, n; const u8* MO = marks_of(i, a, n);
            const __m512i v = _mm512_set1_epi8((char)(i & 255));
            for (uint32_t j = 0; j < n; j += 64) {
                const __mmask64 in = n - j >= 64 ? ~0ULL : (1ULL << (n - j)) - 1;
                const __mmask64 m = _mm512_mask_cmpeq_epi8_mask(in, _mm512_maskz_loadu_epi8(in, MO + j), v);
                if (m) { slot = a + j + (u64)__builtin_ctzll(m); return true; }
            }
            return false;
        }
        if (h.samp_mode == 1) { u64 b; slot = bit_rank1(MK, i, b); return b; }
        slot = i / h.s;
        return i % h.s == 0;
    }
    // text positions of rows [lo, hi), the LF walks of all rows advanced together one tree level at a time with the next
    // line prefetched, so their cache misses overlap (locate() walks one row: one dependent miss after another)
    void locate_many(u64 lo, u64 hi, std::vector<u64>& out) const {
        std::vector<u64> rows;
        for (u64 r = lo; r < hi; r++) rows.push_back(r);
        locate_rows(rows, out);
    }
    // locate_rows for the run-length index with compact marks. Neighboring rows with the same byte before them stay neighbors after an LF step, and in repetitive
    // text most do so for many steps: a group of up to 64 rows (mask: those still to locate) takes one step with the reads of one row, and splits where the
    // bytes differ. Up to G groups advance together, each step in three waits (mark counts and block pointer; marks and block; counts of the byte).
    void locate_runs(const u64* rows, size_t n, u64* out) const {
        struct Gr { u64 row, mask; uint32_t base, k; };      // row + j is slot base + j of out
        struct Ch { u64 row, mask, in; uint32_t base, k; u8 c; };  // a part of a group before its step
        const size_t G = g_loc_groups;
        static thread_local std::vector<Gr> wait, act; static thread_local std::vector<Ch> ch;
        wait.clear(); act.clear();
        for (size_t e = n; e > 0;) {  // groups of consecutive rows, first ones on top
            size_t a = e - 1;
            while (a > 0 && rows[a - 1] + 1 == rows[a] && e - a < 64) a--;
            wait.push_back({rows[a], e - a == 64 ? ~0ULL : (1ULL << (e - a)) - 1, (uint32_t)a, 0});
            e = a;
        }
        auto take = [&](const Gr& g) { act.push_back(g); if (MB) hint(MB + (g.row >> 8)); hint(R.bp + (g.row >> R.sh)); };
        while (!act.empty() || !wait.empty()) {
            while (act.size() < G && !wait.empty()) { const Gr g = wait.back(); wait.pop_back(); take(g); }
            for (size_t x = 0; x < act.size(); x++) {
                Gr& g = act[x];
                const uint32_t top = 63 - __builtin_clzll(g.mask), o = (uint32_t)(g.row & 255);
                if (o + top > 255) {  // within one 256-row block of the marks (and so one block of runs)
                    const uint32_t w = 256 - o; const u64 hi = g.mask >> w, lo = g.mask & ((1ULL << w) - 1);
                    wait.push_back({g.row + w, hi, g.base + w, g.k}); g.mask = lo;
                }
                if (MB) hint(MO + MB[g.row >> 8]);
                R.pf2(g.row); if (g_willneed) hint(R.start(g.row));
            }
            ch.clear();
            for (Gr& g : act) {
                if (!g.mask) continue;
                uint32_t a, e; const u8* lo8 = marks_of(g.row, a, e);
                const uint32_t o = (uint32_t)(g.row & 255);
                for (uint32_t y = 0; y < e; y += 64) {  // sampled rows of the group
                    const uint32_t left = e - y; const __mmask64 in = left >= 64 ? ~0ULL : (1ULL << left) - 1;
                    const __m512i v = _mm512_sub_epi8(_mm512_maskz_loadu_epi8(in, lo8 + y), _mm512_set1_epi8((char)o));  // offset in the group, wraps for rows before it
                    __mmask64 m = _mm512_mask_cmplt_epu8_mask(in, v, _mm512_set1_epi8(64));
                    if (!m) continue;
                    for (; m; m &= m - 1) {
                        const uint32_t t = (uint32_t)__builtin_ctzll(m); const int j = (int)lo8[y + t] - (int)o;
                        if (j < 0 || !(g.mask >> j & 1)) continue;
                        g.mask &= ~(1ULL << j);
                        const u64 sl = (u64)a + y + t; __builtin_prefetch(samp.p + sl * h.sb);
                        out[g.base + j] = sl << 16 | g.k;
                    }
                }
                if (!g.mask) continue;
                const u8* b = R.block(g.row); const uint32_t nr = ((const uint16_t*)b)[0]; const u8* H = b + 4 + 2 * ((const uint16_t*)b)[1];
                const uint32_t bo = (uint32_t)(g.row & (R.RBL - 1));
                auto put = [&](uint32_t f, u64 part, u8 c, u64 in) { ch.push_back({g.row + f, part, in, g.base + f, g.k, c}); hint(R.st + ((g.row + f) / RSB) * 256 + c); };
                if (nr == 0xFFFF) {
                    while (g.mask) {
                        const uint32_t f = (uint32_t)__builtin_ctzll(g.mask); const u8 c = H[bo + f]; uint32_t t = f + 1;
                        while (t < 64 && (g.mask >> t & 1) && H[bo + t] == c) t++;
                        const u64 part = (g.mask >> f) & (t - f == 64 ? ~0ULL : (1ULL << (t - f)) - 1);
                        put(f, part, c, RlView::count_raw(H, bo + f, c));
                        g.mask &= ~(part << f);
                    }
                } else {
                    const u8* L = H + nr; uint32_t at, f = (uint32_t)__builtin_ctzll(g.mask), k = RlView::find_run(L, nr, bo + f, at);
                    while (true) {
                        const uint32_t end = at + L[k] + 1u - bo;  // the run holds rows [f, end) of the group
                        const u64 part = (g.mask >> f) & (end - f >= 64 ? ~0ULL : (1ULL << (end - f)) - 1);
                        put(f, part, H[k], RlView::count_runs(H, L, k, H[k]) + (bo + f - at));
                        g.mask &= ~(part << f);
                        if (!g.mask) break;
                        f = (uint32_t)__builtin_ctzll(g.mask);
                        while (at + L[k] + 1u <= bo + f) at += L[k++] + 1u;
                    }
                }
            }
            act.clear();
            for (const Ch& c : ch) {
                const Gr g{h.C[c.c] + R.head(c.c, c.row) + c.in, c.mask, c.base, c.k + 1};
                if (act.size() < 2 * G) take(g); else wait.push_back(g);
            }
        }
        for (size_t x = 0; x < n; x++) { if (x + 16 < n) hint(samp.p + (out[x + 16] >> 16) * h.sb); out[x] = (get_sample(samp.p + (out[x] >> 16) * h.sb, h.sb) * h.samp_unit + (out[x] & 0xFFFF)) % h.n; }
    }
    void locate_rows(const std::vector<u64>& rows, std::vector<u64>& out) const {
        if (h.arity == 1 && (MB || R.marks) && h.s < 65536) { out.resize(rows.size()); locate_runs(rows.data(), rows.size(), out.data()); return; }
        struct St { u64 i, k, slot; int nd; u8 c = 0; u64 in = 0; };
        std::vector<St> act;
        out.assign(rows.size(), 0);
        for (size_t x = 0; x < rows.size(); x++) {
            act.push_back({rows[x], 0, x, -1});
            if (MB) hint(MB + (rows[x] >> 8)); else if (h.samp_mode == 1) hint(MK + rows[x] / LB);
        }
        while (!act.empty()) {
            for (size_t j = 0; j < act.size();) {
                St& a = act[j];
                if (a.nd < 0) {  // at a row: sampled, or start its LF step
                    if (MB && a.nd == -1) { hint(MO + MB[a.i >> 8]); a.nd = -2; j++; continue; }
                    u64 sl;
                    if (sampled(a.i, sl)) {
                        out[a.slot] = (get_sample(samp.p + sl * h.sb, h.sb) * h.samp_unit + a.k) % h.n;
                        a = act.back(); act.pop_back();
                        continue;
                    }
                    a.nd = 0;
                    pf(0, a.i);
                    j++;
                    continue;
                }
                int ch;
                if (h.arity == 1) {
                    if (a.nd == 0) { R.pf2(a.i); a.nd = 1; j++; continue; }
                    if (a.nd == 1) { a.c = R.sym_in(a.i, a.in); __builtin_prefetch(R.st + (a.i / RSB) * 256 + a.c); a.nd = 2; j++; continue; }
                    a.i = R.head(a.c, a.i) + a.in; ch = -(int)a.c - 1;
                } else if (h.arity == 16) {
                    u64 g;
                    a.i = digit_rank16(L16 + h.nodes[a.nd].off, a.i, g);
                    ch = h.child16[a.nd][g];
                } else if (h.arity == 4) {
                    u64 g;
                    a.i = digit_rank4(L4 + h.nodes[a.nd].off, a.i, g);
                    ch = h.child4[a.nd][g];
                } else {
                    const Node& N = h.nodes[a.nd];
                    u64 b;
                    const u64 r1 = bit_rank1(L + N.off, a.i, b);
                    a.i = b ? r1 : a.i - r1;
                    ch = N.child[b];
                }
                if (ch < 0) {
                    a.i = h.C[-ch - 1] + a.i; a.k++; a.nd = -1;
                    if (MB) hint(MB + (a.i >> 8)); else if (h.samp_mode == 1) hint(MK + a.i / LB);
                } else {
                    a.nd = ch;
                    pf(ch, a.i);
                }
                j++;
            }
        }
    }
    // positions of up to k occurrences among rows [lo, hi): sampled rows first (within the first g_snip_scan rows), then
    // the first other rows, located together
    void positions(u64 lo, u64 hi, size_t k, std::vector<u64>& pos) const {
        pos.clear();
        const u64 e = std::min(hi, lo + g_snip_scan);
        if (MB || R.marks) {
            for (u64 b = lo >> 8; b << 8 < e && pos.size() < k; b++) {
                uint32_t a, n; const u8* m = marks_of(b << 8, a, n);
                for (uint32_t x = 0; x < n && pos.size() < k; x++) {
                    const u64 r = b << 8 | m[x];
                    if (r >= lo && r < e) pos.push_back(get_sample(samp.p + (u64)(a + x) * h.sb, h.sb) * h.samp_unit % h.n);
                }
            }
        } else if (h.samp_mode == 1) {
            for (u64 i = lo; i < e && pos.size() < k;) {  // marks words, set bits in [i, e)
                const Line& l = MK[i / LB];
                const u64 o = i % LB, wi = o >> 6;
                u64 w = l.w[wi] >> (o & 63);
                const u64 span = std::min<u64>(64 - (o & 63), e - i);
                if (span < 64) w &= (1ULL << span) - 1;
                while (w && pos.size() < k) {
                    const u64 r = i + __builtin_ctzll(w);
                    w &= w - 1;
                    u64 b, sl = bit_rank1(MK, r, b);
                    pos.push_back(get_sample(samp.p + sl * h.sb, h.sb) * h.samp_unit % h.n);
                }
                i += span;
            }
        } else if (h.s) {
            for (u64 r = (lo + h.s - 1) / h.s * h.s; r < e && pos.size() < k; r += h.s)
                pos.push_back(get_sample(samp.p + (r / h.s) * h.sb, h.sb) % h.n);
        }
        if (pos.size() >= k || pos.size() >= hi - lo) return;
        // not enough sampled rows: locate the first rows that are not sampled
        std::vector<u64> rows, p;
        for (u64 r = lo; r < hi && pos.size() + rows.size() < k; r++) {
            u64 sl;
            if (r < e && sampled(r, sl)) continue;
            rows.push_back(r);
        }
        locate_rows(rows, p);
        pos.insert(pos.end(), p.begin(), p.end());
    }
    // HT->pad[0] = 1: table of any size (slot from the high bits of the hash, fingerprint from the low 30)
    inline u64 ht_slot(u64 h) const { return HT->pad[0] ? reduce(h, HT->nslots) : h & (HT->nslots - 1); }
    inline u64 ht_fp(u64 h) const { return HT->pad[0] ? h & ((1ULL << 30) - 1) : h >> 34; }
    inline const HtSlot* ht_probe(u64 h) const {
        const u64 fp = ht_fp(h), ns = HT->nslots;
        for (u64 x = ht_slot(h);; x = x + 1 == ns ? 0 : x + 1) {
            if (!HS[x].a) return nullptr;
            if (HS[x].a >> 34 == fp) return &HS[x];
        }
    }
    // Count of q if it has at least T occurrences, and one of them. Exact: the pattern equals the text at the node's position,
    // and its length lies in the node's span, both checked whatever the hashes say. false: not found (fewer than T
    // occurrences, too deep, or a hash collision), nothing known.
    const HtSlot* ht_find(const u8* q, size_t m, u64& cnt, u64& pos) const {
        if (!HT || text.z || m < 1 || m > HT->maxd) return nullptr;
        u64 st[HT_MAXD / 8 + 1];  // hash states after every 8 bytes, extended as longer prefixes are asked for
        st[0] = 0x243F6A8885A308D3ULL;
        uint32_t have = 0;
        auto H = [&](uint32_t f) {
            for (; have < f / 8; have++) { u64 w; memcpy(&w, q + 8 * have, 8); st[have + 1] = ht_mix(st[have], w); }
            return ht_tail(st[f / 8], q, f);
        };
        auto check = [&](const HtSlot* z) {  // z is the locus of q?
            const uint32_t d = (z->a >> 21) & 8191, pd = (z->a >> 8) & 8191;
            if (!(pd < m && m <= d)) return false;
            pos = z->b & ((1ULL << 36) - 1);
            if (!text.eq(pos, q, m)) return false;
            cnt = ((z->a & 255) << 28) | (z->b >> 36);
            return true;
        };
        uint32_t a = 0, b = (uint32_t)m;  // q[0, a) is a node's string (or empty); no key found for the fattest lengths above b
        while (a < b) {
            const uint32_t f = fattest(a, b);
            const HtSlot* z = ht_probe(H(f));
            if (!z) { b = f - 1; continue; }
            const uint32_t d = (z->a >> 21) & 8191;
            if (d >= m) return check(z) ? z : nullptr;
            if (d < f) return nullptr;  // collision
            a = d;
        }
        if (a >= m) return nullptr;
        const HtSlot* z = ht_probe(H(a + 1));  // the child of q[0, a) that q enters
        return z && check(z) ? z : nullptr;
    }
    bool ht_count(const u8* q, size_t m, u64& cnt, u64& pos) const { return m >= 2 && ht_find(q, m, cnt, pos); }
    // Events of a string with at least T occurrences, stored with its node: distinct documents, distinct groups (sessions), the newest 10 documents
    const EvRec* record(const HtSlot* z) const { return z && EI ? ER + EI[z - HS] : nullptr; }
    const EvRec* ht_events(const u8* q, size_t m, u64& cnt) const {
        u64 pos;
        if (!EI) return nullptr;
        const HtSlot* z = ht_find(q, m, cnt, pos);
        return z ? ER + EI[z - HS] : nullptr;
    }
    // The rarest anchors of a pattern of at least K + W - 1 bytes. n = entries of the best one: 0: the pattern does not occur; more than the table's
    // limit: unusable. Every occurrence of the pattern has an entry of each of its anchors.
    struct AnRun { u64 y0 = 0; u32 n = 0, off = 0; };
    bool an_fits(size_t m) const { return AH && !text.z && m >= AH->k + AH->w - 1; }
    void an_probe(const u8* q, size_t m, AnRun& r1, AnRun& r2) const {
        static thread_local std::vector<u32> sel;
        const u32 K = (u32)AH->k, b = (u32)AH->b, lim = (u32)AH->lim + 1;
        const size_t A = std::min<size_t>(m, std::max<size_t>(g_an_bytes, K + AH->w - 1));  // the first bytes give enough anchors for most patterns
        an_select(q, A, K, (u32)AH->w, sel);
        r1 = AnRun(); r2 = AnRun(); r1.n = r2.n = ~0u;
        u32 na = (u32)sel.size(); const u32 G = 6;
        bool more = A < m;
        for (u32 done = 0, round = 0; round < 3; round++) {  // 6 at a time, spread over those bytes, until one is rare; then the next 512 bytes
            if (done >= na || (round == 1 && more)) {
                if (!more) return;
                more = false; done = 0; round = 0;
                const size_t from = A - (K + AH->w - 2), len = std::min<size_t>(m - from, 512);
                an_select(q + from, len, K, (u32)AH->w, sel); na = (u32)sel.size();
                for (u32& x : sel) x += (u32)from;
            }
            struct { u64 a, e, g; u32 fp, off; } p[G]; u32 np = 0;
            const u32 st = std::max<u32>(1, na / G);
            for (u32 x = round; x < na && np < G; x += st) {
                const u64 h = an_key(q + sel[x], K); p[np].a = h >> (64 - b); p[np].fp = (u32)(h >> (48 - b)) & 0xFFFF; p[np].off = sel[x]; hint(AD + p[np].a); np++;
            }
            done += np;
            for (u32 i = 0; i < np; i++) { const u64 x = p[i].a; p[i].a = AD[x]; p[i].e = AD[x + 1]; p[i].g = p[i].a + ((p[i].e - p[i].a) * p[i].fp >> 16); if (p[i].e > p[i].a) { hint(AF + p[i].g); __builtin_prefetch(AP + 5 * p[i].g); } }
            for (u32 i = 0; i < np; i++) {
                AnRun r; r.off = p[i].off;
                const u64 a = p[i].a, e = p[i].e, g = p[i].g; const uint16_t f = (uint16_t)p[i].fp;
                if (e > a) {
                    if (AF[g] == f && ((e - g > lim && AF[g + lim] == f) || (g - a >= lim && AF[g - lim] == f))) { r.y0 = g; r.n = lim; }
                    else {
                        u64 lo = a, hi = e;
                        if (AF[g] < f) { lo = g + 1; for (u64 s = 1; g + s < e; s <<= 1) { if (AF[g + s] >= f) { hi = g + s; break; } lo = g + s + 1; } }
                        else { hi = g; for (u64 s = 1; g >= a + s; s <<= 1) { if (AF[g - s] < f) { lo = g - s + 1; break; } hi = g - s; } }
                        while (lo < hi) { const u64 md = lo + (hi - lo) / 2; if (AF[md] < f) lo = md + 1; else hi = md; }
                        u64 z = lo; const u64 zm = std::min<u64>(e, lo + lim);  // end of the run, 32 fingerprints at a time
                        const __m512i F = _mm512_set1_epi16((short)f);
                        while (z < zm) {
                            const u64 left = zm - z; const __mmask32 in = left >= 32 ? ~0u : (1u << left) - 1;
                            const u32 ne = ~_mm512_mask_cmpeq_epi16_mask(in, _mm512_maskz_loadu_epi16(in, AF + z), F);
                            if (ne) { z += (u64)__builtin_ctz(ne); break; }
                            z += 32;
                        }
                        z = std::min(z, zm);
                        r.y0 = lo; r.n = (u32)(z - lo);
                    }
                }
                if (r.n < r1.n) { r2 = r1; r1 = r; } else if (r.n < r2.n) r2 = r;
            }
            if (r1.n <= g_an_few) return;
        }
    }
    // all occurrences of a long pattern whose rarest anchor has few entries
    bool an_rare(const u8* q, size_t m, std::vector<u64>& pos) const {
        if (!an_fits(m)) return false;
        AnRun a, b; an_probe(q, m, a, b);
        return a.n <= g_an_few && an_check(q, m, a, b, pos, g_an_few);
    }
    // occurrences among the entries of r1; a second anchor's entries must hold the position r2.off - r1.off further on. false: too many to check
    bool an_check(const u8* q, size_t m, const AnRun& r1, const AnRun& r2, std::vector<u64>& pos, u64 most) const {
        pos.clear(); g_kg_state = 1; g_kg_cands = 0;
        if (!r1.n) return true;
        if (r1.n > AH->lim) { g_kg_state = 2; g_kg_cands = r1.n; return false; }
        static thread_local std::vector<u64> c; c.clear();
        hint(AP + 5 * r1.y0);
        const bool two = r1.n > 3 && r2.n <= AH->lim && r2.n < 32 * r1.n;
        if (two) hint(AP + 5 * r2.y0);
        const int64_t d = (int64_t)r2.off - r1.off;
        for (u64 y = r1.y0, z = r2.y0, ze = r2.y0 + (two ? r2.n : 0); y < r1.y0 + r1.n; y++) {
            const u64 p = an_pos(y);
            if (two) { while (z < ze && (int64_t)an_pos(z) < (int64_t)p + d) z++; if (z == ze || (int64_t)an_pos(z) != (int64_t)p + d) continue; }
            if (p < r1.off || p - r1.off + m > text.end()) continue;
            c.push_back(p - r1.off);
        }
        g_kg_cands = c.size();
        if (c.size() > most) { g_kg_state = 2; return false; }
        if (!text.tc) {  // the lines of the next candidates are fetched while one is compared: about 8 KB ahead
            const size_t len = std::min<size_t>(m, 2048), far = std::max<size_t>(1, 128 / (len / 64 + 2)); size_t x = 0; const auto more = [&](size_t e) { for (; x < std::min(c.size(), e); x++) { const u8* p = text.addr(c[x]); for (size_t y = 0; y < len; y += 64) __builtin_prefetch(p + y); __builtin_prefetch(p + len - 1); } };
            for (size_t i = 0; i < c.size(); i++) { more(i + far); if (text.eq(c[i], q, m)) pos.push_back(c[i]); } return true;
        }
        for (u64 t : c) text.pf1(t);
        if (text.tc) {
            for (u64 t : c) text.pf2(t);
            for (u64 t : c) text.pf3(t);  // where blocks that are pointers lead
            for (u64 t : c) text.pf4(t);
        }
        for (u64 t : c) if (text.eq(t, q, m)) pos.push_back(t);
        return true;  // (entries are in order of position, so pos is sorted)
    }
    // Exact count (and positions) of a pattern of m >= 2K-1 bytes from the k-gram table: an occurrence at t contains the
    // block at the next multiple a of K (phase o = a - t in [0, K)), so probe the K blocks q[o..o+K), keep entries whose
    // fingerprint matches, and compare the whole pattern with the text at a - o. Each occurrence is found once (by its phase).
    // Three rounds of independent reads (directory, entries, text) instead of a chain of dependent ones.
    // false: no table, pattern too short, or more than g_kg_cap candidates (the caller uses the FM-index).
    bool kg_search(const u8* q, size_t m, std::vector<u64>& pos) const {
        if (!KH || !g_kg || text.z) return false;
        const uint32_t K = (uint32_t)KH->k(), sh = 64 - (uint32_t)KH->b;
        const u64 kcap = KH->cap(g_kg_cap);
        if (m < 2 * (size_t)K - 1 || K > 64) return false;
        // bucket = top b bits of the hash (directory of 2^b u32 starts, small enough to stay mostly in cache); entries of a
        // bucket sorted by the next 32 bits (fp), so the position of fp is interpolated: one line of entries per probe.
        // Probe (o, j) = the aligned block q[o + jK, o + (j+1)K) of phase o; all blocks of a phase must occur at aligned text
        // positions, so a phase whose first block is frequent (a common phrase) takes its candidates from its rarest block.
        struct Pr { uint32_t o, j, a, e, g, fp, y0, y1; };
        Pr pr[64 * 5];
        size_t np = 0;
        auto issue = [&](uint32_t o, uint32_t j) {
            const u64 hh = kg_hash(q + o + (size_t)j * K, K);
            Pr& r = pr[np++];
            r.o = o; r.j = j; r.fp = KF ? (uint32_t)(hh >> (48 - KH->b)) & 0xFFFF : (uint32_t)(hh >> (32 - KH->b));
            r.a = (uint32_t)(hh >> sh);  // bucket id for now
            hint(KD + r.a);
        };
        auto fetch = [&](size_t a0, size_t a1) {  // directory, then the guessed entry line, of probes a0..a1
            for (size_t x = a0; x < a1; x++) {
                Pr& r = pr[x];
                const u64 bk = r.a;
                r.a = KD[bk]; r.e = KD[bk + 1];
                r.g = r.a + (uint32_t)(((u64)(r.e - r.a) * r.fp) >> (KF ? 16 : 32));
                if (r.e > r.a) hint(KF ? (const void*)(KF + r.g) : (const void*)(KE + r.g));
            }
            for (size_t x = a0; x < a1; x++) {  // run of entries with this fingerprint
                Pr& r = pr[x];
                // gallop from the guess: a common block (a run of spaces in logs) has millions of entries, and it also skews
                // the guess for its whole bucket, so stepping entry by entry took milliseconds
                auto fpa = [&](uint32_t y) { return KF ? (uint32_t)KF[y] : (uint32_t)(KE[y] >> 32); };
                const uint32_t cp = (uint32_t)kcap + 1;
                if (r.g < r.e && fpa(r.g) == r.fp && ((r.e - r.g > cp && fpa(r.g + cp) == r.fp) || (r.g - r.a >= cp && fpa(r.g - cp) == r.fp))) {
                    r.y0 = r.g - r.a >= cp && fpa(r.g - cp) == r.fp ? r.g - cp : r.g;  // over the cap: its ends do not matter
                    r.y1 = r.y0 + cp;
                    continue;
                }
                uint32_t lo = r.a, hi = r.e;  // first entry >= fp is in [lo, hi]
                if (r.g < r.e && fpa(r.g) < r.fp) {
                    lo = r.g + 1;
                    for (u64 st = 1; (u64)r.g + st < r.e; st <<= 1) {
                        if (fpa((uint32_t)(r.g + st)) >= r.fp) { hi = (uint32_t)(r.g + st); break; }
                        lo = (uint32_t)(r.g + st + 1);
                    }
                } else if (r.g < r.e) {
                    hi = r.g;
                    for (u64 st = 1; r.g >= r.a + st; st <<= 1) {
                        if (fpa((uint32_t)(r.g - st)) < r.fp) { lo = (uint32_t)(r.g - st + 1); break; }
                        hi = (uint32_t)(r.g - st);
                    }
                }
                while (lo < hi) { const uint32_t md = lo + (hi - lo) / 2; if (fpa(md) < r.fp) lo = md + 1; else hi = md; }
                // run length, not counted past the cap (such a block is unusable whatever its exact count)
                const uint32_t lim = (uint32_t)std::min<u64>(r.e, (u64)lo + kcap + 1);
                uint32_t z = lo;
                if (lo < lim && lim - lo > kcap && fpa(lim - 1) == r.fp) z = lim;
                else while (z < lim && fpa(z) == r.fp) z++;
                r.y0 = lo; r.y1 = z;
            }
        };
        ST_BEGIN
        for (uint32_t o = 0; o < K; o++) issue(o, 0);
        fetch(0, K);
        ST_END(1)
        Pr best[64];
        for (uint32_t o = 0; o < K; o++) best[o] = pr[o];
        // Cost model (units of 0.01 us): checking a candidate g_kg_cv, a backward-search step g_kg_cf, a probe g_kg_cp. Probe further
        // aligned blocks only while the better of (check the candidates, search the FM-index) costs more than the probes, and
        // leave to the FM-index the patterns it answers faster (all their blocks are common).
        auto total = [&]() { u64 t = 0; for (uint32_t o = 0; o < K; o++) t += best[o].y1 - best[o].y0; return t; };
        const u64 fm = (u64)m * g_kg_cf;
        u64 sum = total();
        const uint32_t step = g_kg_deep ? 2 : 4;
        for (uint32_t j0 = 1; j0 < (g_kg_deep ? UINT32_MAX - 8 : 5); j0 += step) {
            np = 0;
            u64 want = 0;
            for (uint32_t o = 0; o < K; o++) {
                const uint32_t J = (uint32_t)((m - o) / K);
                if (best[o].y1 - best[o].y0 > 8 && j0 < J) want += std::min<uint32_t>(J - j0, step);
            }
            if (!want || std::min(sum * g_kg_cv, fm) <= want * g_kg_cp) break;
            for (uint32_t o = 0; o < K; o++)
                if (best[o].y1 - best[o].y0 > 8)
                    for (uint32_t j = j0; j < std::min<uint32_t>((uint32_t)((m - o) / K), j0 + step); j++) issue(o, j);
            fetch(0, np);
            for (size_t x = 0; x < np; x++)
                if (pr[x].y1 - pr[x].y0 < best[pr[x].o].y1 - best[pr[x].o].y0) best[pr[x].o] = pr[x];
            const u64 s2 = total();
            if (s2 * 10 > sum * 9 && sum * g_kg_cv > fm) { sum = s2; break; }  // no progress on a pattern the FM-index wins
            sum = s2;
        }
        // Entries with one fingerprint are sorted by block (layout 4). A match of phase o has every aligned block of the pattern at its place, so
        // blocks of the best list stay candidates only if the list of a second aligned block holds the block j2 - j further on.
        ST_END(2)
        std::vector<uint32_t> keep; uint32_t kn[65]; bool over = false;
        for (uint32_t o = 0; o < K; o++) over |= best[o].y1 - best[o].y0 > kcap;
        const bool filter = !over && KB && KH->magic == KG_MAGIC4 && g_kg_filter && m >= 2 * (size_t)K + 1;
        if (filter) {
            np = 0;
            int at[64];
            for (uint32_t o = 0; o < K; o++) {
                const uint32_t J = (uint32_t)((m - o) / K);
                at[o] = -1;
                if (J >= 2 && best[o].y1 - best[o].y0 >= 2) { at[o] = (int)np; issue(o, best[o].j == J - 1 ? 0 : J - 1); }
            }
            fetch(0, np);
            for (uint32_t o = 0; o < K; o++) { if (best[o].y1 > best[o].y0) hint(KB + best[o].y0); if (at[o] >= 0 && pr[at[o]].y1 > pr[at[o]].y0) hint(KB + pr[at[o]].y0); }
            for (uint32_t o = 0; o < K; o++) {
                kn[o] = (uint32_t)keep.size();
                const Pr& r = best[o];
                const Pr* q2 = at[o] >= 0 ? &pr[at[o]] : nullptr;
                if (!q2 || q2->y1 - q2->y0 > kcap) { keep.insert(keep.end(), KB + r.y0, KB + r.y1); continue; }
                const int64_t d = (int64_t)q2->j - r.j;
                uint32_t z = q2->y0;
                for (uint32_t y = r.y0; y < r.y1; y++) {
                    const int64_t w = (int64_t)KB[y] + d;
                    while (z < q2->y1 && (int64_t)KB[z] < w) z++;
                    if (z < q2->y1 && (int64_t)KB[z] == w) keep.push_back(KB[y]);
                }
            }
            kn[K] = (uint32_t)keep.size();
            sum = keep.size();
        }
        ST_END(3)
        if (sum > kcap || sum * g_kg_cv > fm) { g_kg_state = 2; g_kg_cands = sum; return false; }
        std::vector<u64> cand;
        if (KB && !filter) for (uint32_t o = 0; o < K; o++) if (best[o].y1 > best[o].y0) hint(KB + best[o].y0);
        for (uint32_t o = 0; o < K; o++) {
            const Pr& r = best[o];
            const u64 off = o + (u64)r.j * K;  // pattern offset of the probed block
            const uint32_t y0 = filter ? kn[o] : r.y0, y1 = filter ? kn[o + 1] : r.y1;
            for (uint32_t y = y0; y < y1; y++) {
                const u64 blk = (filter ? (u64)keep[y] : KB ? (u64)KB[y] : KE[y] & 0xFFFFFFFFULL) * K;
                if (blk < off) continue;
                const u64 t = blk - off;
                if (t + m > text.end()) continue;
                cand.push_back(t);
                text.pf1(t);
            }
        }
        if (text.tc) for (u64 t : cand) text.pf2(t);
        pos.clear();
        g_kg_state = 1; g_kg_cands = cand.size();
        ST_END(4)
        for (u64 t : cand) if (text.eq(t, q, m)) pos.push_back(t);
        ST_END(5)
        std::sort(pos.begin(), pos.end());
        return true;
    }
    inline bool early(u64 lo, u64 hi, size_t k, uint32_t run) const {
        return !text.z && hi - lo <= 4 && run >= early_delay() && k >= (hi - lo) * 2 * h.s;
    }

    // the document of pos lies among those starting in pos's MB of text: a binary search in one or two pages of doff.bin
    inline u64 doc_of(u64 pos) const {
        const u64 b = pos >> 20;
        if (b + 1 >= DB.size()) return (u64)(std::upper_bound(D, D + h.ndocs, pos) - D) - 1;
        return (u64)(std::upper_bound(D + DB[b], D + DB[b + 1], pos) - D) - 1;
    }

    typedef std::pair<u64, u64> Span;
    // events of the rows of n ranges, in the order of the rows
    void docs_of(const Span* v, size_t n, std::vector<uint32_t>& o) const {
        u64 t = 0; for (size_t i = 0; i < n; i++) t += v[i].second - v[i].first;
        if (RT) { o.resize(t + 8); RT.docs(v, n, o.data()); o.resize(t); return; }
        static thread_local std::vector<u64> r, p; r.clear(); for (size_t i = 0; i < n; i++) for (u64 x = v[i].first; x < v[i].second; x++) r.push_back(x);
        locate_rows(r, p); o.resize(t); for (u64 i = 0; i < t; i++) o[i] = (uint32_t)doc_of(p[i]);
    }
    // the event of every row, in the order of the rows, repeated when an event has several: rows [lo, hi), or a list in any order; on T threads. Works without rows.bin too, through locate_rows
    void docs_of(u64 lo, u64 hi, std::vector<uint32_t>& o, int T = 1) const { docs_split(hi > lo ? hi - lo : 0, o, T, [&](u64 a, u64 e, std::vector<Span>& v) { v.push_back({lo + a, lo + e}); }); }
    void docs_of(const std::vector<u64>& rows, std::vector<uint32_t>& o, int T = 1) const { docs_split(rows.size(), o, T, [&](u64 a, u64 e, std::vector<Span>& v) { for (; a < e; a++) if (!v.empty() && v.back().second == rows[a]) v.back().second++; else v.push_back({rows[a], rows[a] + 1}); }); }
    // of the rows number a to e of several ranges; at: how many come before each range, and all
    void docs_part(const std::vector<Span>& v, const std::vector<u64>& at, u64 a, u64 e, std::vector<uint32_t>& o) const { std::vector<Span> w; o.clear(); if (a >= e) return; for (size_t i = std::upper_bound(at.begin(), at.end(), a) - at.begin() - 1; i < v.size() && at[i] < e; i++) { const u64 l = std::max(a, at[i]), h = std::min(e, at[i + 1]); if (l < h) w.push_back({v[i].first + l - at[i], v[i].first + h - at[i]}); } docs_of(w.data(), w.size(), o); }
    template <class F> void docs_split(u64 n, std::vector<uint32_t>& o, int T, F spans) const {
        const u64 step = RT ? 16384 : 512; if (n <= step) { std::vector<Span> v; if (n) spans(0, n, v); docs_of(v.data(), v.size(), o); return; } o.resize(n);
        par(T, (n + step - 1) / step, [&](size_t i, int) { static thread_local std::vector<Span> v; static thread_local std::vector<uint32_t> d; const u64 a = i * step; { const u64 e = std::min(n, a + step); v.clear(); spans(a, e, v); docs_of(v.data(), v.size(), d); std::copy(d.begin(), d.end(), o.begin() + a); } });
    }

    // places in the text of the string q with rows [lo, hi), in the order of the text; hi - lo < 2^32. With rows.bin the texts of its events are searched: no position samples are read
    void places(const u8* q, size_t m, u64 lo, u64 hi, std::vector<u64>& pos, int T = 1) const {
        pos.clear(); if (lo >= hi) return; if (!RT || text.z || text.tc || memchr(q, 0xFF, m) || memchr(q, 0xFA, m)) { std::vector<u64> r(hi - lo), p; for (u64 i = lo; i < hi; i++) r[i - lo] = i; const u64 G = 512, n = (r.size() + G - 1) / G; pos.resize(r.size());
#pragma omp parallel for schedule(dynamic, 1) num_threads(T) if (T > 1 && n > 1)
            for (u64 g = 0; g < n; g++) { const std::vector<u64> a(r.begin() + g * G, r.begin() + std::min<u64>(r.size(), g * G + G)); std::vector<u64> b; locate_rows(a, b); std::copy(b.begin(), b.end(), pos.begin() + g * G); } std::sort(pos.begin(), pos.end()); return; }
        std::vector<uint32_t> d; docs_of(lo, hi, d, T); std::sort(d.begin(), d.end()); d.erase(std::unique(d.begin(), d.end()), d.end()); const size_t G = 64, n = (d.size() + G - 1) / G; std::vector<std::vector<u64>> part(n);
#pragma omp parallel for schedule(dynamic, 1) num_threads(T) if (T > 1 && n > 1)
        for (size_t g = 0; g < n; g++) in_events(q, m, &d[g * G], std::min(G, d.size() - g * G), part[g]);
        for (auto& x : part) pos.insert(pos.end(), x.begin(), x.end()); }

    struct Snip { u64 doc, pos, needle_off; std::string text, meta; };
    Snip snippet(u64 row, u64 qlen, u64 ctx) const { return snippet_at(locate(row), qlen, ctx); }
    Snip snippet_at(u64 pos, u64 qlen, u64 ctx) const {
        Snip s;
        s.pos = pos;
        s.doc = doc_of(s.pos);
        u64 ds = D[s.doc] + 1, de = s.doc + 1 < h.ndocs ? D[s.doc + 1] : h.n - 1;
        u64 a = std::max(ds, s.pos >= ctx ? s.pos - ctx : 0), b = std::min(de, s.pos + qlen + ctx);
        if (a < b) text.copy(a, b - a, s.text);
        s.needle_off = s.pos - a;
        u64 ms = M[s.doc], me = M[s.doc + 1];
        if (me > ms) meta.copy(ms, me - ms - 1, s.meta);  // drop the trailing newline
        return s;
    }
};

// Interleaved counting: one thread advances G independent (query, shard) backward searches one wavelet-tree level at a
// time, prefetching the two lines each search needs next, so their cache misses overlap instead of queueing.
// Same result as Shard::find (no early verification).
struct Task { const Shard* sh; const u8* q; uint32_t k; uint32_t d; int nd; u64 lo, hi; size_t out; uint32_t run = 0; };

static inline void task_prefetch(const Task& t) {
    if (t.sh->h.arity == 1) {
        if (t.d == 0) { const u8 c = t.q[t.k - 1]; t.sh->R.pf1(c, t.lo); t.sh->R.pf1(c, t.hi); }
    } else if (t.sh->h.arity == 16) { t.sh->pf(t.nd, t.lo); t.sh->pf(t.nd, t.hi); }
    else hint2(t.sh->line_of(t.nd, t.lo), t.sh->line_of(t.nd, t.hi));
}

// returns false when the task is finished (count in t.hi - t.lo, or empty). With early = true a task whose range got
// small is finished by verification in the text (count stored as hi - lo with lo = 0).
static inline bool task_step(Task& t, bool early = false) {
    const Header& h = t.sh->h;
    const u8 c = t.q[t.k - 1];
    t.sh->level(t.nd, h.code[c], t.d, t.lo, t.hi);
    if (++t.d < h.code_len[c]) return true;
    t.lo += h.C[c]; t.hi += h.C[c];  // character done
    if (t.lo >= t.hi) { t.lo = t.hi = 0; return false; }
    if (--t.k == 0) return false;
    t.run = t.hi - t.lo <= 4 ? t.run + 1 : 0;
    if (early && t.sh->early(t.lo, t.hi, t.k, t.run)) {
        t.hi = t.sh->verify(t.q, t.k, t.lo, t.hi); t.lo = 0;
        return false;
    }
    const u8 c2 = t.q[t.k - 1];
    if (!h.code_len[c2]) { t.lo = t.hi = 0; return false; }
    t.d = 0; t.nd = 0;
    return true;
}

// false: already finished (empty query: all rows; one character or absent last character: C range)
static inline bool task_init(Task& t, size_t m) {
    const Header& h = t.sh->h;
    t.d = 0; t.nd = 0;
    if (m == 0) { t.lo = 0; t.hi = h.n; t.k = 0; return false; }
    t.k = (uint32_t)t.sh->start(t.q, m, t.lo, t.hi);
    if (t.lo >= t.hi) { t.lo = t.hi = 0; return false; }
    if (t.k == 0) return false;
    if (!h.code_len[t.q[t.k - 1]]) { t.lo = t.hi = 0; return false; }
    return true;
}

// run tasks with up to G in flight; done(task) is called for every finished task
template <class Next, class Done>
static inline void run_tasks(int G, bool early, Next next, Done done) {
    std::vector<Task> act;
    act.reserve(G);
    Task t;
    for (;;) {
        while ((int)act.size() < G && next(t)) {
            if (task_init(t, t.k)) { task_prefetch(t); act.push_back(t); } else done(t);
        }
        if (act.empty()) return;
        for (size_t j = 0; j < act.size();) {
            if (task_step(act[j], early)) { task_prefetch(act[j]); j++; }
            else { done(act[j]); act[j] = act.back(); act.pop_back(); }
        }
    }
}

// Chunked search for a long pattern: a single backward search is a chain of m dependent steps. Cut the pattern into
// chunks of W bytes and run their backward searches interleaved (their misses overlap); an empty chunk means no match;
// otherwise locate the rows of the rarest chunk together (locate_many) and compare the whole pattern with the text.
// Exact. false: chunking off, pattern short, or no chunk with at most chunk_rmax() rows (the caller runs Shard::search).
static inline bool chunk_search(const Shard& s, const u8* q, size_t m, std::vector<u64>& pos) {
    const size_t W = chunk_w();
    if (!W || m < 2 * W || s.text.z) return false;
    // J chunks spread evenly over the pattern, the first at its start and the last at its end (they may overlap)
    const size_t J = std::min<size_t>(std::max<uint32_t>(2, std::min<uint32_t>(g_chunk_max, 64)), (m + W - 1) / W);
    size_t off[64];
    Task t[64];
    u64 lo[64], hi[64];
    size_t act[64], na = 0;
    pos.clear();
    for (size_t j = 0; j < J; j++) {
        off[j] = (m - W) * j / (J - 1);
        t[j] = Task{&s, q + off[j], (uint32_t)W, 0, 0, 0, 0, j};
        if (task_init(t[j], W)) { task_prefetch(t[j]); act[na++] = j; }
        else if (t[j].lo >= t[j].hi) return true;  // a chunk does not occur
        lo[j] = t[j].lo; hi[j] = t[j].hi;
    }
    if (g_chunk_threads && na) {  // one chunk per thread (a thread stops early once some chunk came out empty)
        volatile bool empty = false;
#pragma omp parallel for schedule(dynamic, 1) num_threads(std::min<size_t>(na, g_chunk_threads))
        for (size_t x = 0; x < na; x++) {
            Task& u = t[act[x]];
            while (!empty && task_step(u, false)) {}
            if (u.lo >= u.hi) empty = true;
            lo[u.out] = u.lo; hi[u.out] = u.hi;
        }
        if (empty) return true;
        na = 0;
    }
    while (na) {  // advance all chunks one tree level at a time; stop as soon as one is empty
        for (size_t x = 0; x < na;) {
            Task& u = t[act[x]];
            if (task_step(u, false)) { task_prefetch(u); x++; continue; }
            if (u.lo >= u.hi) return true;
            lo[u.out] = u.lo; hi[u.out] = u.hi;
            act[x] = act[--na];
        }
    }
    size_t b = 0;
    for (size_t j = 1; j < J; j++) if (hi[j] - lo[j] < hi[b] - lo[b]) b = j;
    if (hi[b] - lo[b] > chunk_rmax()) return false;
    const u64 o = off[b];
    std::vector<u64> p;
    if (g_chunk_threads && hi[b] - lo[b] > 1) {
        p.assign(hi[b] - lo[b], 0);
#pragma omp parallel for schedule(dynamic, 1) num_threads(std::min<u64>(hi[b] - lo[b], g_chunk_threads))
        for (u64 r = lo[b]; r < hi[b]; r++) p[r - lo[b]] = s.locate(r);
    } else {
        s.locate_many(lo[b], hi[b], p);
    }
    for (u64 x : p) if (x >= o && s.text.eq(x - o, q, m)) pos.push_back(x - o);
    std::sort(pos.begin(), pos.end());
    return true;
}
// count: heavy-string tree (>= T occurrences), else k-gram table (long patterns), else FM-index
static inline Shard::Hits search2(const Shard& s, const u8* q, size_t m);
// long patterns with the anchor table: rare ones from its entries at once, common ones from the heavy-string tree, the rest from the entries or, when
// those are too many, the FM-index
static inline u64 count_anchor(const Shard& s, const u8* q, size_t m) {
    static thread_local std::vector<u64> pos;
    Shard::AnRun a, b; u64 c, p;
    ST_BEGIN
    s.an_probe(q, m, a, b);
    ST_END(1)
    if (a.n > g_an_few && g_ht && s.ht_count(q, m, c, p)) { ST_END(0) return c; }
    ST_END(0)
    const bool ok = s.an_check(q, m, a, b, pos, std::max<u64>(g_an_few, m * g_kg_cf / g_kg_cv));
    ST_END(5)
    if (ok) return pos.size();
    c = s.search(q, m).count();
    ST_END(6)
    return c;
}
// different events, newest first. From 100 on by 3 passes over 9 bits each (5 us for 1,000 events, std::sort 25)
template <class V> static inline void newest_first(V& d) {
    const size_t n = d.size(); typedef typename V::value_type X; u64 any = 0; for (X x : d) any |= x;
    if (n < 100 || any >> 27) std::sort(d.begin(), d.end(), std::greater<X>());
    else { static thread_local V t; t.resize(n); uint32_t c[3][512] = {}; for (X x : d) { c[0][x & 511]++; c[1][x >> 9 & 511]++; c[2][x >> 18]++; } for (auto& h : c) { uint32_t a = 0; for (int i = 512; i-- > 0;) { const uint32_t y = h[i]; h[i] = a; a += y; } }
        X *a = d.data(), *b = t.data(); for (int k = 0; k < 3; k++) { for (size_t i = 0; i < n; i++) b[c[k][a[i] >> 9 * k & 511]++] = a[i]; std::swap(a, b); } d.swap(t); }
    d.erase(std::unique(d.begin(), d.end()), d.end()); }
// One string by the fastest way there is: anchors (long ones), the table of starts, the tree of common strings, backward search. rec: also the tree's slot of a common string
struct One { u64 occ = 0; const HtSlot* z = nullptr; Shard::Hits H; };  // H: not set when only the tree answered
static inline void find_one(const Shard& s, const u8* q, size_t m, bool rec, One& o) {
    u64 pos; o.occ = 0; o.z = nullptr; o.H.lo = o.H.hi = 0; o.H.direct = false; o.H.pos.clear();
    if (g_ht != 1 || !m) { o.H = search2(s, q, m); o.occ = o.H.count(); if (rec && s.HT) o.z = s.ht_find(q, m, o.occ, pos); return; }
    if (s.an_fits(m)) {
        Shard::AnRun a, b; s.an_probe(q, m, a, b);
        if (a.n > g_an_few && (o.z = s.ht_find(q, m, o.occ, pos))) return;
        // a step back costs about 600 ns, a comparison 40 and 10 per line
        if (s.an_check(q, m, a, b, o.H.pos, std::max<u64>(g_an_few, s.text.tc ? m * g_kg_cf / g_kg_cv : (m - 24) * 600 / (40 + m / 6)))) { o.H.direct = true; o.occ = o.H.pos.size(); return; }
        o.H = s.search(q, m); o.occ = o.H.count(); return;
    }
    const bool part = s.parts_fit(q, m); if (part && s.by_part(q, m, o.H.pos)) { o.H.direct = true; o.occ = o.H.pos.size(); return; }
    bool tree = s.HT && (rec || m >= 2); const u64 T = s.HT ? s.HT->T : 0;
    if (s.SB && m >= 4 && !s.text.z) { u32 L; if (const SbSlot* x = s.SB.find(q, m, L)) { const u64 n = x->b >> 36, at = x->b & Starts::M36;
        if (L == m && (n < T || !rec || !tree)) { if (s.text.eq(at, q, m)) { o.H.lo = x->a & Starts::M36; o.H.hi = o.H.lo + n; o.occ = n; return; } }
        else if (tree && n < T && s.text.eq(at, q + m - L, L)) tree = false; } }
    if (tree && (rec || m > 8) && (o.z = s.ht_find(q, m, o.occ, pos))) return;
    o.H = s.search(q, m, true, !part); o.occ = o.H.count();
}
static inline u64 count2(const Shard& s, const u8* q, size_t m) {
    if (g_ht == 1) { static thread_local One o; find_one(s, q, m, false, o); return o.occ; }
    if (s.an_fits(m)) return count_anchor(s, q, m);
    u64 c, p;
    if (g_ht == 1 && m > 8 && s.ht_count(q, m, c, p)) return c;
    if (g_ht == 2 && s.HT) {
        std::vector<u64> pos;
        if (s.kg_search(q, m, pos)) return pos.size();
        if (s.KH && m >= 2 * s.KH->k() - 1 && s.ht_count(q, m, c, p)) return c;
        return s.search(q, m).count();
    }
    return search2(s, q, m).count();
}
// Shard::search with chunked search first when it applies
static inline Shard::Hits search2(const Shard& s, const u8* q, size_t m) {
    Shard::Hits H;
    if (s.an_fits(m)) {
        Shard::AnRun a, b;
        s.an_probe(q, m, a, b);
        if (s.an_check(q, m, a, b, H.pos, std::max<u64>(g_an_few, m * g_kg_cf / g_kg_cv))) { H.direct = true; return H; }
        H.pos.clear();
        return s.search(q, m);
    }
    if (s.kg_search(q, m, H.pos)) { H.direct = true; return H; }
    if (chunk_search(s, q, m, H.pos)) { H.direct = true; return H; }
    return s.search(q, m);
}

// Counts of a block of queries on one shard by one thread, as count2 but with G queries in flight: the lookups of the
// heavy-string tree advance in turn, each prefetching its next slot (or text line), so the misses of different queries overlap;
// long patterns not in the tree go through the k-gram table (whose probes already overlap), all others through interleaved
// FM-index searches. Adds to cnt[].
struct BQ { const u8* q; uint32_t m; };
static inline void count_block(const Shard& s, const BQ* Q, size_t n, int G, u64* cnt) {
    std::vector<uint32_t> rest;
    rest.reserve(n);
    const bool ht = s.HT && g_ht && !s.text.z;
    if (!ht) for (size_t i = 0; i < n; i++) rest.push_back((uint32_t)i);
    else {
        struct W { uint32_t i, a, b, f, have, last; u64 h; const HtSlot* z; std::array<u64, HT_MAXD / 8 + 1> st; };
        std::vector<W> w(G);
        std::vector<uint32_t> act;
        size_t nx = 0;
        auto ask = [&](W& x) {  // choose the next prefix length, hash it, fetch its slot
            const BQ& q = Q[x.i];
            x.last = x.a >= x.b;
            x.f = x.last ? x.a + 1 : fattest(x.a, x.b);
            for (; x.have < x.f / 8; x.have++) { u64 v; memcpy(&v, q.q + 8 * x.have, 8); x.st[x.have + 1] = ht_mix(x.st[x.have], v); }
            x.h = ht_tail(x.st[x.f / 8], q.q, x.f);
            __builtin_prefetch(&s.HS[s.ht_slot(x.h)]);
        };
        auto next = [&](W& x) {
            while (nx < n) {
                const uint32_t i = (uint32_t)nx++;
                if (s.an_fits(Q[i].m)) { cnt[i] += count_anchor(s, Q[i].q, Q[i].m); continue; }
                if (Q[i].m <= 8 || Q[i].m > s.HT->maxd) { rest.push_back(i); continue; }
                x.i = i; x.a = 0; x.b = Q[i].m; x.have = 0; x.z = nullptr; x.st[0] = 0x243F6A8885A308D3ULL;
                ask(x);
                return true;
            }
            return false;
        };
        for (int g = 0; g < G; g++) if (next(w[g])) act.push_back(g);
        while (!act.empty()) {
            for (size_t j = 0; j < act.size();) {
                W& x = w[act[j]];
                const uint32_t m = Q[x.i].m;
                bool done = false;
                if (x.z) {  // text line fetched: confirm
                    const u64 p = x.z->b & ((1ULL << 36) - 1);
                    if (s.text.eq(p, Q[x.i].q, m)) cnt[x.i] += ((x.z->a & 255) << 28) | (x.z->b >> 36);
                    else rest.push_back(x.i);
                    done = true;
                } else {
                    const HtSlot* z = s.ht_probe(x.h);
                    const uint32_t d = z ? (z->a >> 21) & 8191 : 0, pd = z ? (z->a >> 8) & 8191 : 0;
                    if (z && d >= m) {  // locus candidate
                        if (pd < m) { x.z = z; s.text.pf1(z->b & ((1ULL << 36) - 1)); }
                        else { rest.push_back(x.i); done = true; }
                    } else if (x.last || (z && d < x.f)) { rest.push_back(x.i); done = true; }
                    else {
                        if (z) x.a = d; else x.b = x.f - 1;
                        ask(x);
                    }
                }
                if (done && !next(x)) { act[j] = act.back(); act.pop_back(); } else j++;
            }
        }
    }
    std::vector<uint32_t> fm;
    std::vector<u64> pos;
    for (uint32_t i : rest) {
        if (s.an_fits(Q[i].m)) { cnt[i] += count_anchor(s, Q[i].q, Q[i].m); continue; }
        if (s.KH && Q[i].m >= 2 * s.KH->k() - 1 && s.kg_search(Q[i].q, Q[i].m, pos)) cnt[i] += pos.size();
        else fm.push_back(i);
    }
    size_t k = 0;
    run_tasks(G, true,
        [&](Task& t) {
            if (k >= fm.size()) return false;
            const uint32_t i = fm[k++];
            t = Task{&s, Q[i].q, Q[i].m, 0, 0, 0, 0, i};
            return true;
        },
        [&](const Task& t) { cnt[t.out] += t.hi - t.lo; });
}

}  // namespace fsx
