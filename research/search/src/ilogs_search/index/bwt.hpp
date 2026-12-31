// The BWT of the text in runs (wt.bin), for repetitive text: rank of a byte and the byte of a row, which is all
// that backward search and the walk from a row to its text position need.
//   wt.bin = super table | block pointers | blocks
//   super table  per 65536 rows, each u64 holds a 40-bit global prefix, 12-bit local counter offset,
//                4-bit width minus one, and 8-bit symbol index (255 = absent).
//   pointers     u32 per block of 1024 rows, in units of 16 bytes
//   block        marks | u16 runs (0xFFFF: raw) | u16 number of count words | packed counts | run data
// A rank reads the super entry and the pointer (independent of each other), then the block (a few adjacent lines).
#pragma once
#include "core/disk.hpp"

namespace ilogs_search {

constexpr u64 RSB = 65536;  // rows per entry of the super table
static inline u64 rl_supers(u64 n) {
    return n / RSB + 1;
}
static inline u64 rl_blocks(u64 n, u64 block_rows) {
    return n / block_rows + 1;
}
struct RunLengthBwt {
    static inline uint32_t runs_of(const u8* b) { return ((const uint16_t*)b)[0]; }
    static inline uint32_t run_bytes(uint32_t n, uint32_t raw, const u8*) { return n == 0xffff ? raw : 2 * n; }
    struct Lengths {
        // One byte per run, containing its length minus one, immediately after the symbols.
        static inline const u8* get(const u8*, const u8* h, uint32_t n) { return n == 0xffff ? nullptr : h + n; }
    };
    // A 32-bit load covers any 1..16-bit counter at any bit position.
    static inline uint32_t local(const u8* b, u64 e) {
        const uint32_t off = (e >> 12) & 4095;
        uint32_t x;
        memcpy(&x, b + 4 + (off >> 3), 4);
        return _bzhi_u32(x >> (off & 7), ((e >> 8) & 15) + 1);
    }

    const u64* supers = nullptr;
    const uint32_t* pointers = nullptr;
    // The same in a fourth of the memory (open.bin), for files on a disk: 60 blocks per line, the pointer of the first
    // one and the sizes of all, in the same units
    struct PointerLine {
        static constexpr u64 BLOCKS = 60;
        uint32_t first;
        u8 size[BLOCKS];
    };
    const PointerLine* lines = nullptr;
    const u8* blocks = nullptr;
    u64 block_rows = 1024;  // 1024 or 2048: Header.nlines (0: 1024)
    uint32_t block_shift = 10;
    void init(const u8* p, u64 n, u64 rows) {
        block_rows = rows ? rows : 1024;
        block_shift = 63 - __builtin_clzll(block_rows);
        supers = (const u64*)p;
        pointers = (const uint32_t*)(supers + 256 * rl_supers(n));
        blocks = (const u8*)pointers + (rl_blocks(n, block_rows) * 4 + 15) / 16 * 16;
    }
    // with marks: a block starts with u32 samples before the block, 4 x u16 samples up to the end of each quarter, one
    // byte per sample (row within its quarter; a quarter has 256 rows), padded to 2 bytes; the content follows. One
    // place in memory then gives both the marks and the bytes of a row.
    bool marks = false;
    struct Marks {
        uint32_t base;
        uint16_t q[4];
        u8 lo[1];
    };
    inline const void* pointer_of(u64 i) const {
        if (__builtin_expect(lines != nullptr, 0))
            return lines + (i >> block_shift) / PointerLine::BLOCKS;
        return pointers + (i >> block_shift);
    }
    inline const u8* block_start(u64 i) const {
        const u64 b = i >> block_shift;
        if (__builtin_expect(lines != nullptr, 0)) {
            const PointerLine& l = lines[b / PointerLine::BLOCKS];
            const __m512i v = _mm512_maskz_loadu_epi8((1ULL << b % PointerLine::BLOCKS) - 1, l.size);
            return blocks + (l.first + (u64)_mm512_reduce_add_epi64(_mm512_sad_epu8(v, _mm512_setzero_si512()))) * 16;
        }
        return blocks + (u64)pointers[b] * 16;
    }
    // on a disk: the pages of the block at p, with row i, are compared before its numbers are used (at most 2.5 KB)
    [[gnu::noinline, gnu::cold]] void sure_block(const u8* p, u64 i) const {
        also_read(p);
        also_read(p + std::max(std::min(block_units(i), 160u), 1u) * 16 - 1);
    }
    uint32_t block_units(u64 i) const {
        const u64 b = i >> block_shift;
        return lines ? lines[b / PointerLine::BLOCKS].size[b % PointerLine::BLOCKS] : pointers[b + 1] - pointers[b];
    }
    // empty: a block is too large for a byte
    std::vector<PointerLine> pointer_lines(u64 n) const {
        const u64 m = rl_blocks(n, block_rows), B = PointerLine::BLOCKS;
        std::vector<PointerLine> v((m + B - 1) / B);
        for (u64 b = 0; b < m; b++) {
            PointerLine& l = v[b / B];
            if (b % B == 0)
                l.first = pointers[b];
            const u64 size = b + 1 < m ? pointers[b + 1] - pointers[b] : 160;
            if (size > 255)
                return {};
            l.size[b % B] = (u8)size;
        }
        return v;
    }
    inline const u8* block_runs(u64 i) const {
        const u8* p = block_start(i);
        if (__builtin_expect(g_on_disk, 0))
            sure_block(p, i);
        return marks ? p + 12 + ((((const Marks*)p)->q[3] + 1) & ~1) : p;
    }
    // the run of a block that holds row o (o = rows of the block: one past the last run), and the rows before that run
    static inline uint32_t find_run(const u8* l, uint32_t nr, uint32_t o, uint32_t& at) {
        uint32_t k = 0;
        at = 0;
        const __m512i Z = _mm512_setzero_si512();
        for (; k < nr; k += 64) {
            const uint32_t left = nr - k;
            const __mmask64 in = left >= 64 ? ~0ULL : (1ULL << left) - 1;
            alignas(64) u64 g[8];
            const __m512i sum = _mm512_sad_epu8(_mm512_maskz_loadu_epi8(in, l + k), Z);  // rows - runs of every 8 runs
            const uint32_t t = std::min(left, 64u) + (uint32_t)_mm512_reduce_add_epi64(sum);
            if (at + t <= o) {
                at += t;
                continue;
            }
            _mm512_store_si512(g, sum);
            for (int j = 0;; j++) {
                const uint32_t w = (uint32_t)g[j] + 8;
                if (j == 7 || at + w > o) {
                    k += 8 * j;
                    break;
                }
                at += w;
            }  // (a group cut by the end of the block holds row o or is not reached)
            while (at + l[k] + 1u <= o)
                at += l[k++] + 1u;
            return k;
        }
        return nr;
    }
    // rows of runs [0, k) whose byte is c
    static inline u64 count_runs(const u8* h, const u8* l, uint32_t k, u8 c) {
        u64 r = 0;
        const __m512i C = _mm512_set1_epi8((char)c), Z = _mm512_setzero_si512();
        for (uint32_t x = 0; x < k; x += 64) {
            const uint32_t left = k - x;
            const __mmask64 in = left >= 64 ? ~0ULL : (1ULL << left) - 1;
            const __mmask64 m = _mm512_mask_cmpeq_epi8_mask(in, _mm512_maskz_loadu_epi8(in, h + x), C);
            if (m)
                r += (u64)__builtin_popcountll(m) +
                     (u64)_mm512_reduce_add_epi64(_mm512_sad_epu8(_mm512_maskz_loadu_epi8(m, l + x), Z));
        }
        return r;
    }
    static inline u64 count_raw(const u8* h, uint32_t o, u8 c) {
        u64 r = 0;
        uint32_t k = 0;
        const __m512i C = _mm512_set1_epi8((char)c);
        for (; k + 64 <= o; k += 64)
            r += (u64)__builtin_popcountll(_mm512_cmpeq_epi8_mask(_mm512_loadu_si512(h + k), C));
        if (k < o) {
            const __mmask64 in = (1ULL << (o - k)) - 1;
            r += (u64)__builtin_popcountll(_mm512_mask_cmpeq_epi8_mask(in, _mm512_maskz_loadu_epi8(in, h + k), C));
        }
        return r;
    }
    // occurrences of c among the first o rows of the block's content
    static inline u64 scan(const u8* b, uint32_t o, u8 c) {
        const uint32_t nr = ((const uint16_t*)b)[0], ns = ((const uint16_t*)b)[1];
        const u8* h = b + 4 + 2 * ns;
        if (nr == 0xFFFF)
            return count_raw(h, o, c);
        const u8* l = h + nr;
        uint32_t at;
        const uint32_t k = find_run(l, nr, o, at);
        return count_runs(h, l, k, c) + (k < nr && h[k] == c ? o - at : 0);
    }
    inline u64 rank(u8 c, u64 i) const {  // occurrences of c in rows [0, i)
        also_read(&supers[(i / RSB) * 256 + c]);
        const u64 e = supers[(i / RSB) * 256 + c];
        const uint32_t x = e & 255;
        if (x == 255)
            return e >> 24;
        const u8* b = block_runs(i);
        return (e >> 24) + RunLengthBwt::local(b, e) + scan(b, (uint32_t)(i & (block_rows - 1)), c);
    }
    // byte of row i and its occurrences in the block before i; the rest of the rank is head(c, i), which reads another
    // line
    inline u8 sym_in(u64 i, u64& in) const {
        const u8* b = block_runs(i);
        const uint32_t nr = RunLengthBwt::runs_of(b), o = (uint32_t)(i & (block_rows - 1));
        const u8* h = b + 4 + 2 * ((const uint16_t*)b)[1];
        if (nr == 0xFFFF) {
            const u8 c = h[o];
            in = count_raw(h, o, c);
            return c;
        }
        Lengths tmp;
        const u8* l = tmp.get(b, h, nr);
        uint32_t at;
        const uint32_t k = find_run(l, nr, o, at);
        const u8 c = h[k];
        in = count_runs(h, l, k, c) + (o - at);
        return c;
    }
    inline u64 prefix(u8 c, u64 i) const {
        const u64* p = supers + (i / RSB) * 256 + c;
        also_read(p);
        const u64 e = *p;
        return (e >> 24) + ((e & 255) == 255 ? 0 : local(block_runs(i), e));
    }
    inline u64 head(u8 c, u64 i) const {
        also_read(&supers[(i / RSB) * 256 + c]);
        const u64 e = supers[(i / RSB) * 256 + c];
        return (e >> 24) + RunLengthBwt::local(block_runs(i), e);
    }  // c occurs near i
    inline u8 sym(u64 i) const {
        const u8* b = block_runs(i);
        const uint32_t nr = RunLengthBwt::runs_of(b), o = (uint32_t)(i & (block_rows - 1));
        const u8* h = b + 4 + 2 * ((const uint16_t*)b)[1];
        if (nr == 0xFFFF)
            return h[o];
        uint32_t at;
        Lengths tmp;
        return h[find_run(tmp.get(b, h, nr), nr, o, at)];
    }
    inline void fetch_counts(u8 c, u64 i) const {
        hint(supers + (i / RSB) * 256 + c);
        hint(pointer_of(i));
    }
    inline void fetch_block(u64 i) const {
        const char* b = (const char*)block_start(i);
        if (g_on_disk)
            hint_pages(b, std::min(block_units(i), 160u) * 16);  // (all of it: at most 2.5 KB)
        for (int k = 0; k < (block_rows > 1024 ? 9 : marks ? 6 : 5); k++)
            __builtin_prefetch(b + 64 * k);
    }
};

}  // namespace ilogs_search
