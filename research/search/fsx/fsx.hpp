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
#include <unistd.h>
#include <vector>
#include <omp.h>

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
inline uint32_t g_seg_threads = getenv("FSX_SEG_THREADS") ? (uint32_t)atoi(getenv("FSX_SEG_THREADS")) : 1;  // threads per query over segments
inline uint32_t g_ht = getenv("FSX_HT") ? (uint32_t)atoi(getenv("FSX_HT")) : 1;
constexpr u64 KG_MAGIC = 0x326d6172676b7366ULL;  // "fskgram2": entries hold the 32 hash bits below the bucket bits, sorted
constexpr u64 KG_MAGIC1 = 0x316d6172676b7366ULL;  // "fskgram1" (older layout: ignored, rebuild with fsx_kgram)
struct KgHeader { u64 magic = KG_MAGIC, K = 32, b = 0, nent = 0, nblocks = 0; };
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

// A read-only region: file mmapped (ram=false) or read into anonymous memory (ram=true)
struct Region {
    u8* p = nullptr;
    u64 n = 0;
    void open_file(const std::string& path, bool ram, int threads = 32) {
        n = file_size(path);
        if (ram) {
            p = big_alloc(n);
            pread_all(path, p, n, threads);
        } else {
            int fd = ::open(path.c_str(), O_RDONLY);
            if (fd < 0) throw std::runtime_error("open " + path);
            void* q = mmap(nullptr, std::max<u64>(n, 1), PROT_READ, MAP_SHARED, fd, 0);
            ::close(fd);
            if (q == MAP_FAILED) throw std::runtime_error("mmap " + path);
            madvise(q, n, MADV_RANDOM);
            p = (u8*)q;
        }
    }
    ~Region() { big_free(p, n); }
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

// Text or metadata bytes of a shard: one file (text.bin / meta.bin), or, when the shard has parts.txt, the prepare
// parts themselves (no copy at build time), or zstd blocks (text.zix); pos is the global offset, parts are consecutive.
struct TextStore {
    ZBlocks* z = nullptr;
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
    void add_z(const std::string& name, bool ram) {
        z = new ZBlocks(); z->open(name, ram);
        paths = z->paths;
    }
    ~TextStore() { for (auto* r : parts) delete r; delete z; }
    u64 end() const { return z ? z->n : base.empty() ? 0 : base.back(); }
    // bytes [pos, pos + len) clipped to the stored range, across parts
    void copy(u64 pos, u64 len, std::string& out) const {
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
        size_t j = std::upper_bound(base.begin(), base.end(), pos) - base.begin() - 1;
        return parts[j]->p + (pos - base[j]);
    }
    bool eq(u64 pos, const u8* q, u64 k) const {
        if (pos + k > end()) return false;
        if (z) { std::string t; z->copy(pos, k, t); return memcmp(t.data(), q, k) == 0; }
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
struct Shard {
    Header h;
    Region wt, samp, doff, moff, marks, qt, kgr, q8r, htr;
    const HtHeader* HT = nullptr;
    const HtSlot* HS = nullptr;
    const Q8Header* Q8H = nullptr;
    const Q8Slot* Q8S = nullptr;
    const KgHeader* KH = nullptr;  // kg.bin (fsx_kgram): K-byte blocks at every K-th text position, by hash
    const uint32_t* KD = nullptr;  // bucket directory: entries of bucket x are [KD[x], KD[x + 1])
    const u64* KE = nullptr;       // entries: (32-bit fingerprint << 32) | block index
    const u64* Q2 = nullptr;  // q3.bin (fsx_qtab): [lo, hi) of every 2-byte prefix (65536 pairs), then
    const u64* Q3 = nullptr;  // of every 3-byte prefix (2^24 pairs), index = bytes in text order
    TextStore text, meta;
    const Line* L = nullptr;
    const Line4* L4 = nullptr;  // the same lines when h.arity == 4
    const Line16* L16 = nullptr;  // 256-byte blocks when h.arity == 16
    const Line* MK = nullptr;  // marks (samp_mode 1)
    const u64* D = nullptr;   // doc starts
    std::vector<uint32_t> DB;  // DB[b] = first document starting after byte b << 20 (built at load, 4 bytes per MB of text)
    const u64* M = nullptr;   // meta starts, ndocs + 1 entries
    std::string dir;

    void open(const std::string& d, bool ram) {
        dir = d;
        FILE* f = fopen((d + "/hdr.bin").c_str(), "rb");
        if (!f || fread(&h, 1, sizeof(h), f) < offsetof(Header, arity)) throw std::runtime_error("hdr " + d);  // older: binary
        fclose(f);
        if (h.magic != MAGIC) throw std::runtime_error("bad magic " + d);
        wt.open_file(d + "/wt.bin", ram);
        samp.open_file(d + "/samp.bin", ram);
        FILE* pf = fopen((d + "/parts.txt").c_str(), "r");
        bool zt = access((d + "/text.zix").c_str(), F_OK) == 0, zm = access((d + "/meta.zix").c_str(), F_OK) == 0;
        if (zt) text.add_z(d + "/text", ram);
        if (zm) meta.add_z(d + "/meta", ram);
        if (zt && zm) { if (pf) fclose(pf); pf = nullptr; }
        else if (pf) {  // text and metadata live in the prepare parts
            char path[4096];
            unsigned long long tb, mb;
            while (fscanf(pf, "%llu %llu %4095s", &tb, &mb, path) == 3) {
                if (!zt) text.add(std::string(path) + ".text", tb, ram);
                if (!zm) meta.add(std::string(path) + ".meta", mb, ram);
            }
            fclose(pf);
        } else {
            if (!zt) text.add(d + "/text.bin", 0, ram);
            if (!zm) meta.add(d + "/meta.bin", 0, ram);
        }
        doff.open_file(d + "/doff.bin", ram);
        moff.open_file(d + "/moff.bin", ram);
        if (h.samp_mode == 1) { marks.open_file(d + "/marks.bin", ram); MK = (const Line*)marks.p; }
        if (access((d + "/kg.bin").c_str(), F_OK) == 0) {
            kgr.open_file(d + "/kg.bin", ram);
            KH = (const KgHeader*)kgr.p;
            if (KH->magic == KG_MAGIC1) { fprintf(stderr, "%s: kg.bin has the old layout, ignored\n", d.c_str()); KH = nullptr; }
            else if (KH->magic != KG_MAGIC) throw std::runtime_error("bad kg.bin " + d);
            if (KH) {
                KD = (const uint32_t*)(kgr.p + sizeof(KgHeader));
                KE = (const u64*)(kgr.p + sizeof(KgHeader) + (((1ULL << KH->b) + 1) * 4 + 7) / 8 * 8);
            }
        }
        if (access((d + "/ht.bin").c_str(), F_OK) == 0) {
            htr.open_file(d + "/ht.bin", ram);
            HT = (const HtHeader*)htr.p;
            if (HT->magic != HT_MAGIC) throw std::runtime_error("bad ht.bin " + d);
            HS = (const HtSlot*)(htr.p + sizeof(HtHeader));
        }
        if (access((d + "/q8.bin").c_str(), F_OK) == 0) {
            q8r.open_file(d + "/q8.bin", ram);
            Q8H = (const Q8Header*)q8r.p;
            if (Q8H->magic != Q8_MAGIC) throw std::runtime_error("bad q8.bin " + d);
            Q8S = (const Q8Slot*)(q8r.p + sizeof(Q8Header));
        }
        if (access((d + "/q3.bin").c_str(), F_OK) == 0) {
            qt.open_file(d + "/q3.bin", ram);
            Q2 = (const u64*)qt.p; Q3 = Q2 + 2 * 65536;
        }
        L = (const Line*)wt.p;
        L4 = (const Line4*)wt.p;
        L16 = (const Line16*)wt.p;
        if (h.arity != 4 && h.arity != 16) h.arity = 2;
        D = (const u64*)doff.p;
        DB.resize((h.n >> 20) + 2);
        for (u64 b = 0; b < DB.size(); b++) DB[b] = (uint32_t)(std::upper_bound(D, D + h.ndocs, b << 20) - D);
        M = (const u64*)moff.p;
    }

    // one wavelet-tree level of a backward-search step for code digit/bit d: lo and hi walk together so their misses overlap
    inline void level(int& nd, u64 code, uint32_t d, u64& lo, u64& hi) const {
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
        if (h.arity == 16) return (const void*)(L16 + h.nodes[nd].off + i / LB16);
        return h.arity == 4 ? (const void*)(L4 + h.nodes[nd].off + i / LB4) : (const void*)(L + h.nodes[nd].off + i / LB);
    }
    // prefetch what a rank at row i of node nd reads (a 16-ary block is 4 lines; the counts line and the digits up to i)
    inline void pf(int nd, u64 i) const {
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
        if (Q8H && g_q8 && m >= 4) {  // longest suffix of 8..4 bytes in q8.bin (all slots fetched at once)
            const uint32_t Lm = (uint32_t)std::min<size_t>(m, 8);
            u64 kb[9], sl[9];
            const u64 mask = Q8H->nslots - 1;
            for (uint32_t L = Lm; L >= 4; L--) { kb[L] = q8_key(q + m - L, L); sl[L] = q8_hash(kb[L], L) & mask; hint(Q8S + sl[L]); }
            for (uint32_t L = Lm; L >= 4; L--) {
                for (u64 x = sl[L];; x = (x + 1) & mask) {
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
        if (h.samp_mode == 1) {
            u64 b;
            u64 r = bit_rank1(MK, i, b);
            while (!b) {  // the marks line of the next row is fetched while its LF step walks the tree
                i = lf(i); k++;
                __builtin_prefetch(MK + i / LB);
                r = bit_rank1(MK, i, b);
            }
            return (get_sample(samp.p + r * h.sb, h.sb) + k) % h.n;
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
    Hits search(const u8* q, size_t m, bool early = true) const {
        Hits H;
        if (m == 0) { H.hi = h.n; return H; }
        u64 lo, hi;
        const size_t k0 = start(q, m, lo, hi);
        if (lo >= hi) return H;
        if (k0 == 0) { H.lo = lo; H.hi = hi; return H; }
        uint32_t run = 0;
        for (size_t k = k0; k-- > 0;) {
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
            if (early && this->early(lo, hi, k, run)) {  // rows [lo, hi) match q[k..m); check q[0..k) in the text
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
    inline bool sampled(u64 i, u64& slot) const {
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
    void locate_rows(const std::vector<u64>& rows, std::vector<u64>& out) const {
        struct St { u64 i, k, slot; int nd; };
        std::vector<St> act;
        out.assign(rows.size(), 0);
        for (size_t x = 0; x < rows.size(); x++) {
            act.push_back({rows[x], 0, x, -1});
            if (h.samp_mode == 1) hint(MK + rows[x] / LB);
        }
        while (!act.empty()) {
            for (size_t j = 0; j < act.size();) {
                St& a = act[j];
                if (a.nd < 0) {  // at a row: sampled, or start its LF step
                    u64 sl;
                    if (sampled(a.i, sl)) {
                        out[a.slot] = (get_sample(samp.p + sl * h.sb, h.sb) + a.k) % h.n;
                        a = act.back(); act.pop_back();
                        continue;
                    }
                    a.nd = 0;
                    pf(0, a.i);
                    j++;
                    continue;
                }
                int ch;
                if (h.arity == 16) {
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
                    if (h.samp_mode == 1) hint(MK + a.i / LB);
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
        if (h.samp_mode == 1) {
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
                    pos.push_back(get_sample(samp.p + sl * h.sb, h.sb) % h.n);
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
    inline const HtSlot* ht_probe(u64 h) const {
        const u64 mask = HT->nslots - 1, fp = h >> 34;
        for (u64 x = h & mask;; x = (x + 1) & mask) {
            if (!HS[x].a) return nullptr;
            if (HS[x].a >> 34 == fp) return &HS[x];
        }
    }
    // Count of q if it has at least T occurrences, and one of them. Exact: the pattern equals the text at the node's position,
    // and its length lies in the node's span, both checked whatever the hashes say. false: not found (fewer than T
    // occurrences, too deep, or a hash collision), nothing known.
    bool ht_count(const u8* q, size_t m, u64& cnt, u64& pos) const {
        if (!HT || text.z || m < 2 || m > HT->maxd) return false;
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
            if (d >= m) return check(z);
            if (d < f) return false;  // collision
            a = d;
        }
        if (a >= m) return false;
        const HtSlot* z = ht_probe(H(a + 1));  // the child of q[0, a) that q enters
        return z && check(z);
    }
    // Exact count (and positions) of a pattern of m >= 2K-1 bytes from the k-gram table: an occurrence at t contains the
    // block at the next multiple a of K (phase o = a - t in [0, K)), so probe the K blocks q[o..o+K), keep entries whose
    // fingerprint matches, and compare the whole pattern with the text at a - o. Each occurrence is found once (by its phase).
    // Three rounds of independent reads (directory, entries, text) instead of a chain of dependent ones.
    // false: no table, pattern too short, or more than g_kg_cap candidates (the caller uses the FM-index).
    bool kg_search(const u8* q, size_t m, std::vector<u64>& pos) const {
        if (!KH || !g_kg || text.z) return false;
        const uint32_t K = (uint32_t)KH->K, sh = 64 - (uint32_t)KH->b;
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
            r.o = o; r.j = j; r.fp = (uint32_t)(hh >> (32 - KH->b));
            r.a = (uint32_t)(hh >> sh);  // bucket id for now
            hint(KD + r.a);
        };
        auto fetch = [&](size_t a0, size_t a1) {  // directory, then the guessed entry line, of probes a0..a1
            for (size_t x = a0; x < a1; x++) {
                Pr& r = pr[x];
                const u64 bk = r.a;
                r.a = KD[bk]; r.e = KD[bk + 1];
                r.g = r.a + (uint32_t)(((u64)(r.e - r.a) * r.fp) >> 32);
                if (r.e > r.a) hint(KE + r.g);
            }
            for (size_t x = a0; x < a1; x++) {  // run of entries with this fingerprint
                Pr& r = pr[x];
                // gallop from the guess: a common block (a run of spaces in logs) has millions of entries, and it also skews
                // the guess for its whole bucket, so stepping entry by entry took milliseconds
                auto fpa = [&](uint32_t y) { return (uint32_t)(KE[y] >> 32); };
                const uint32_t cp = (uint32_t)g_kg_cap + 1;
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
                const uint32_t lim = (uint32_t)std::min<u64>(r.e, (u64)lo + g_kg_cap + 1);
                uint32_t z = lo;
                if (lo < lim && lim - lo > g_kg_cap && fpa(lim - 1) == r.fp) z = lim;
                else while (z < lim && fpa(z) == r.fp) z++;
                r.y0 = lo; r.y1 = z;
            }
        };
        for (uint32_t o = 0; o < K; o++) issue(o, 0);
        fetch(0, K);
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
        if (sum > g_kg_cap || sum * g_kg_cv > fm) { g_kg_state = 2; g_kg_cands = sum; return false; }
        std::vector<u64> cand;
        for (uint32_t o = 0; o < K; o++) {
            const Pr& r = best[o];
            const u64 off = o + (u64)r.j * K;  // pattern offset of the probed block
            for (uint32_t y = r.y0; y < r.y1; y++) {
                const u64 blk = (KE[y] & 0xFFFFFFFFULL) * K;
                if (blk < off) continue;
                const u64 t = blk - off;
                if (t + m > text.end()) continue;
                cand.push_back(t);
                if (cand.size() > g_kg_cap) { g_kg_state = 2; g_kg_cands = cand.size(); return false; }
                hint(text.addr(t));
            }
        }
        pos.clear();
        g_kg_state = 1; g_kg_cands = cand.size();
        for (u64 t : cand) if (text.eq(t, q, m)) pos.push_back(t);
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
    if (t.sh->h.arity == 16) { t.sh->pf(t.nd, t.lo); t.sh->pf(t.nd, t.hi); }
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
static inline u64 count2(const Shard& s, const u8* q, size_t m) {
    u64 c, p;
    if (g_ht == 1 && m > 8 && s.ht_count(q, m, c, p)) return c;
    if (g_ht == 2 && s.HT) {
        std::vector<u64> pos;
        if (s.kg_search(q, m, pos)) return pos.size();
        if (s.KH && m >= 2 * s.KH->K - 1 && s.ht_count(q, m, c, p)) return c;
        return s.search(q, m).count();
    }
    return search2(s, q, m).count();
}
// Shard::search with chunked search first when it applies
static inline Shard::Hits search2(const Shard& s, const u8* q, size_t m) {
    Shard::Hits H;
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
        const u64 mask = s.HT->nslots - 1;
        auto ask = [&](W& x) {  // choose the next prefix length, hash it, fetch its slot
            const BQ& q = Q[x.i];
            x.last = x.a >= x.b;
            x.f = x.last ? x.a + 1 : fattest(x.a, x.b);
            for (; x.have < x.f / 8; x.have++) { u64 v; memcpy(&v, q.q + 8 * x.have, 8); x.st[x.have + 1] = ht_mix(x.st[x.have], v); }
            x.h = ht_tail(x.st[x.f / 8], q.q, x.f);
            __builtin_prefetch(&s.HS[x.h & mask]);
        };
        auto next = [&](W& x) {
            while (nx < n) {
                const uint32_t i = (uint32_t)nx++;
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
                        if (pd < m) { x.z = z; __builtin_prefetch(s.text.addr(z->b & ((1ULL << 36) - 1))); }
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
        if (s.KH && Q[i].m >= 2 * s.KH->K - 1 && s.kg_search(Q[i].q, Q[i].m, pos)) cnt[i] += pos.size();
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
