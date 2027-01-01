// The BWT of the text in runs (wt.bin), for repetitive text: rank of a byte and the byte of a row, which is all
// that backward search and the walk from a row to its text position need.
//   wt.bin = super table | block pointers | blocks
//   super table  per 65,536 rows, per byte, low 16 bits of the global count,
//                12-bit local counter offset and 4-bit width minus one.
//                FFFF replaces both counter fields for an absent byte.
//                Per 32 supers and byte, a base and carry mask recover high bits.
//   pointers     u32 per block of 1024 rows, in units of 16 bytes
//   block        marks | u16 runs (0xFFFF: raw) | u16 number of count words | packed counts | run data
// A rank reads its super entry, carry word and pointer independently, then the data block.
#pragma once
#include "core/disk.hpp"
#include <array>

namespace ilogs_search {

constexpr u64 RSB = 65536;  // rows per entry of the super table
static inline u64 rl_supers(u64 n) {
    return n / RSB + 1;
}
static inline u64 rl_blocks(u64 n, u64 block_rows) {
    return n / block_rows + 1;
}
static inline u64 rl_super_bytes(u64 n) {
    const u64 ns = rl_supers(n);
    return 256 * (ns * 4 + ((ns + 31) / 32) * 8);
}
struct RunLengthBwt {
    // High bit in the run count: the payload begins with two 16-bit byte
    // offsets (total size, start of length exceptions), followed by one
    // code per run, escaped symbols and escaped lengths minus one.
    // If the second offset has its high bit set, Codes below unpacks
    // a local 15-entry palette before decoding these same joint codes.
    // 0..96: a single printable ASCII byte, tab or newline. 97: any other
    // singleton. Adding 98 gives a run with an explicit length. The last
    // 60 codes each stand for two copies of a common symbol.
    static constexpr auto alphabet = [] {
        std::array<u8, 256> a = {};
        for (uint32_t j = 0; j < 95; j++)
            a[j] = 32 + j;
        a[95] = 9;
        a[96] = 10;
        for (uint32_t j = 0; j < 98; j++)
            a[98 + j] = a[j];
        constexpr char common[] = " abcdefghijklmnopqrstuvwxyz0123456789\n_./,-:=\"()[]{}\\+*'<>;@";
        static_assert(sizeof common == 61);
        for (uint32_t j = 0; j < 60; j++)
            a[196 + j] = common[j];
        return a;
    }();
    static constexpr auto idx = [] {
        std::array<u8, 512> z = {};
        for (uint32_t i = 0; i < 256; i++)
            z[i] = 97;
        for (uint32_t i = 0; i < 97; i++)
            z[alphabet[i]] = i;
        for (uint32_t i = 196; i < 256; i++)
            z[256 + alphabet[i]] = i;
        return z;
    }();
    static inline uint32_t runs_of(const u8* b) {
        const uint32_t field = ((const uint16_t*)b)[0];
        return field == 0xffff ? field : field & 32767;
    }
    static inline uint32_t run_bytes(uint32_t field, uint32_t raw, const u8* payload) {
        if (field == 0xffff)
            return raw;
        if (!(field & 0x8000))
            return 2 * field;
        uint16_t len;
        memcpy(&len, payload, 2);
        return len;
    }
    // A separate high bit on the exception offset denotes a block-specific
    // palette for the joint codes. Nibble 15 means a literal joint code.
    struct Codes {
        const u8* base;
        const u8* escapes = nullptr;
        const u8* symbols;
        const u8* lengths;
        __m512i table;
        Codes(const u8* p, uint32_t n) {
            uint16_t off;
            memcpy(&off, p + 2, 2);
            lengths = p + (off & 32767);
            if (!(off & 0x8000)) {
                base = p + 4;
                symbols = base + n;
            } else {
                uint16_t sym;
                memcpy(&sym, p + 4, 2);
                symbols = p + sym;
                table = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)(p + 6)));
                base = p + 22;
                escapes = base + (n + 1) / 2;
            }
        }
        inline __m512i next(uint32_t i, u64 on) {
            if (!escapes)
                return _mm512_maskz_loadu_epi8(on, base + i);
            const __mmask32 bytes = (__mmask32)_bzhi_u64(~0ULL, (__builtin_popcountll(on) + 1) / 2);
            const __m512i z = _mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(bytes, base + i / 2));
            const __m512i mask = _mm512_set1_epi8(15);
            const __m512i digit = _mm512_and_si512(_mm512_or_si512(z, _mm512_slli_epi16(z, 4)), mask);
            const __mmask64 exceptions = _mm512_mask_cmpeq_epi8_mask(on, digit, mask);
            const __m512i values = _mm512_maskz_shuffle_epi8(on, table, digit);
            const __m512i result = _mm512_mask_expandloadu_epi8(values, exceptions, escapes);
            escapes += __builtin_popcountll(exceptions);
            return result;
        }
    };
    struct Lengths {
        // At most one run per row and 1024 rows per newly encoded block.
        alignas(64) u8 head[1024], len[1024];
        inline const u8* get(const u8* b, const u8*& h, uint32_t n) {
            if (n == 0xffff)
                return nullptr;
            if (!(b[1] & 128))
                return h + n;
            if (n > 1024)
                throw std::runtime_error("invalid coded BWT block");
            const __m512i t0 = _mm512_loadu_si512(alphabet.data()), t1 = _mm512_loadu_si512(alphabet.data() + 64),
                          t2 = _mm512_loadu_si512(alphabet.data() + 128),
                          t3 = _mm512_loadu_si512(alphabet.data() + 192);
            Codes codes(h, n);
            const u8 *s = codes.symbols, *l = codes.lengths;
            for (uint32_t i = 0; i < n; i += 64) {
                const u64 m = n - i >= 64 ? ~0ULL : _bzhi_u64(~0ULL, n - i);
                const __m512i code = codes.next(i, m);
                const __m512i lo = _mm512_permutex2var_epi8(t0, code, t1);
                const __m512i hi = _mm512_permutex2var_epi8(t2, code, t3);
                const __m512i raw = _mm512_mask_blend_epi8(_mm512_movepi8_mask(code), lo, hi);
                const u64 mh = _mm512_cmpeq_epi8_mask(raw, _mm512_setzero_si512());
                const u64 two = _mm512_cmpge_epu8_mask(code, _mm512_set1_epi8((char)196));
                const u64 ml = _mm512_mask_cmpge_epu8_mask(~two, code, _mm512_set1_epi8(98));
                const __m512i ll = _mm512_maskz_set1_epi8(two, 1);
                const __m512i x = _mm512_mask_expandloadu_epi8(raw, mh, s);
                const __m512i y = _mm512_mask_expandloadu_epi8(ll, ml, l);
                _mm512_store_si512(head + i, x);
                _mm512_store_si512(len + i, y);
                s += __builtin_popcountll(mh);
                l += __builtin_popcountll(ml);
            }
            h = head;
            return len;
        }
    };
    // A 32-bit load covers any 1..16-bit counter at any bit position.
    static inline uint32_t local(const u8* b, u64 e) {
        const uint32_t off = (e >> 12) & 4095;
        uint32_t x;
        memcpy(&x, b + 4 + (off >> 3), 4);
        return _bzhi_u32(x >> (off & 7), ((e >> 8) & 15) + 1);
    }

    // A 65,536-row super advances any one cumulative frequency by at
    // most 65,536. The top bits can therefore change at most once.
    // A shared carry word gives 32 consecutive supers one base and one
    // bit per transition. Both addresses depend only on row and byte.
    const uint32_t* supers = nullptr;
    const u64* carries = nullptr;
    struct PrefixPage {
        const uint32_t* words;
        const u64* high;
        uint32_t take;
        inline bool operator==(PrefixPage y) const { return words == y.words; }
        inline u64 operator[](uint32_t c) const {
            const uint32_t w = words[c];
            const u64 h = high[c];
            const u64 top = (h >> 32) + __builtin_popcount(_bzhi_u32((uint32_t)h, take));
            const u64 count = (top << 16) | (w >> 16);
            const u64 desc = (w & 65535) == 65535 ? 255 : (w & 65535) << 8;
            return (count << 24) | desc;
        }
    };
    inline PrefixPage prefix_page(u64 i) const {
        const u64 k = i / RSB;
        return {supers + 256 * k, carries + 256 * (k / 32), (uint32_t)(k & 31) + 1};
    }
    inline PrefixPage all_prefixes(u64 i) const {
        const PrefixPage page = prefix_page(i);
        also_read(page.words);
        also_read(page.words + 255);
        also_read(page.high);
        also_read(page.high + 255);
        return page;
    }
    inline u64 descriptor(u64 i, uint32_t c) const {
        const PrefixPage page = prefix_page(i);
        also_read(page.words + c);
        also_read(page.high + c);
        return page[c];
    }
    inline void ask_prefix(u64 i, uint32_t c) const {
        const PrefixPage page = prefix_page(i);
        hint(page.words + c);
        hint(page.high + c);
    }
    inline void ask_prefixes(u64 i) const {
        const PrefixPage page = prefix_page(i);
        hint_pages(page.words, 1024);
        hint_pages(page.high, 2048);
    }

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
        supers = (const uint32_t*)p;
        carries = (const u64*)(supers + 256 * rl_supers(n));
        pointers = (const uint32_t*)(p + rl_super_bytes(n));
        blocks = (const u8*)pointers + (rl_blocks(n, block_rows) * 4 + 15) / 16 * 16;
    }
    // Most blocks store a single sample. The four cumulative quarter counts
    // fit in one word through fourteen samples. FFFF precedes four full
    // counters on denser blocks. The low bytes of the sampled rows follow.
    bool marks = false;
    struct Marks {
        uint32_t base;
        uint16_t quarters;
        static uint32_t bytes(uint32_t n) { return (n < 15 ? 6u : 14u) + ((n + 1) & ~1u); }
        inline uint32_t size() const {
            if (quarters != 0xffff)
                return 6 + (((quarters >> 12) + 1) & ~1u);
            return bytes(((const uint16_t*)this)[6]);
        }
        // The low bytes already start at offset six. Make room for the
        // extended counts only on unusually crowded blocks.
        static uint32_t seal(u8* p, uint32_t before, const uint16_t* q) {
            memcpy(p, &before, 4);
            const uint32_t n = q[3];
            uint16_t word = 0xffff;
            if (n < 15)
                word = q[0] | q[1] << 4 | q[2] << 8 | q[3] << 12;
            else {
                memmove(p + 14, p + 6, n);
                memcpy(p + 6, q, 8);
            }
            memcpy(p + 4, &word, 2);
            if (n & 1)
                p[bytes(n) - 1] = 0;
            return bytes(n);
        }
        inline const u8* find(uint32_t q, uint32_t& a, uint32_t& n) const {
            const u8* low = (const u8*)this + 6;
            uint32_t before, after;
            if (quarters != 0xffff) {
                before = ((uint32_t)quarters << 4 >> (4 * q)) & 15;
                after = quarters >> (4 * q) & 15;
            } else {
                const auto* wide = (const uint16_t*)low;
                before = q ? wide[q - 1] : 0;
                after = wide[q];
                low += 8;
            }
            a = base + before;
            n = after - before;
            return low + before;
        }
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
        return marks ? p + ((const Marks*)p)->size() : p;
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
    static inline uint32_t prefix64(__m512i lengths64, __m512i groups, u64 match, uint32_t n, uint32_t o) {
        if (!match || !o)
            return 0;
        const __m512i Z = _mm512_setzero_si512();
        alignas(64) uint64_t sums[8];
        alignas(64) u8 lens[64];
        _mm512_store_si512(sums, groups);
        _mm512_store_si512(lens, lengths64);
        uint32_t i = 0;
        for (; i < 56 && sums[i >> 3] + 8 <= o; i += 8)
            o -= (uint32_t)sums[i >> 3] + 8;
        while (i < n && lens[i] + 1u <= o)
            o -= lens[i++] + 1u;
        uint32_t count = (i < n && ((match >> i) & 1)) ? o : 0;
        match = _bzhi_u64(match, i);
        if (match)
            count += __builtin_popcountll(match) +
                     (uint32_t)_mm512_reduce_add_epi64(_mm512_sad_epu8(_mm512_maskz_mov_epi8(match, lengths64), Z));
        return count;
    }
    template <bool pair>
    static inline u64 coupled(const u8* data, uint32_t nr, uint32_t o, u8 c, uint32_t a, uint32_t& first) {
        // Compare codes without expanding all the symbols. Only a search
        // for an escaped symbol needs to read symbol exceptions.
        const uint32_t k = idx[c];
        const __m512i one = _mm512_set1_epi8(k), other = _mm512_set1_epi8(k + 98);
        const __m512i twice = _mm512_set1_epi8(idx[256 + c]);
        const u64 have = idx[256 + c] ? ~0ULL : 0;
        const __m512i Z = _mm512_setzero_si512();
        Codes codes(data, nr);
        const u8 *symbols = codes.symbols, *lengths = codes.lengths;
        uint32_t count = 0;
        for (uint32_t i = 0; i < nr && o; i += 64) {
            const uint32_t n = std::min(nr - i, 64u);
            const u64 on = _bzhi_u64(~0ULL, n);
            const __m512i code = codes.next(i, on);
            u64 match = on & (_mm512_cmpeq_epi8_mask(code, one) | _mm512_cmpeq_epi8_mask(code, other) |
                              _mm512_mask_cmpeq_epi8_mask(have, code, twice));
            if (k == 97) {
                const __m512i s = _mm512_maskz_expandloadu_epi8(match, symbols);
                symbols += __builtin_popcountll(match);
                match = _mm512_mask_cmpeq_epi8_mask(match, s, _mm512_set1_epi8(c));
            }
            if (!match && (o <= n || i + n == nr)) {
                if constexpr (pair)
                    if (a)
                        first = count;
                return count;
            }
            const u64 two = _mm512_cmpge_epu8_mask(code, _mm512_set1_epi8((char)196));
            const u64 extra = _mm512_mask_cmpge_epu8_mask(~two, code, _mm512_set1_epi8(98));
            const __m512i ll = _mm512_maskz_set1_epi8(two, 1);
            const __m512i lengths64 = _mm512_mask_expandloadu_epi8(ll, extra, lengths);
            lengths += __builtin_popcountll(extra);
            const __m512i groups = _mm512_sad_epu8(lengths64, Z);
            const uint32_t size = n + (uint32_t)_mm512_reduce_add_epi64(groups);
            if constexpr (pair) {
                if (a && a < size) {
                    first = count + prefix64(lengths64, groups, match, n, a);
                    a = 0;
                }
            }
            if (o < size)
                return count + prefix64(lengths64, groups, match, n, o);
            if (match)
                count += __builtin_popcountll(match) +
                         (uint32_t)_mm512_reduce_add_epi64(_mm512_sad_epu8(_mm512_maskz_mov_epi8(match, lengths64), Z));
            if constexpr (pair) {
                if (a) {
                    a -= size;
                    if (!a)
                        first = count;
                }
            }
            o -= size;
        }
        return count;
    }
    // One run pass when the endpoints are in the same coded block.
    inline void rank_pair(u8 c, u64& lo, u64& hi) const {
        if ((lo >> block_shift) != (hi >> block_shift)) {
            lo = rank(c, lo);
            hi = rank(c, hi);
            return;
        }
        const u64 e = descriptor(lo, c);
        if ((e & 255) == 255) {
            lo = hi = e >> 24;
            return;
        }
        const u8* b = block_runs(lo);
        const u64 base = (e >> 24) + local(b, e);
        const uint32_t field = ((const uint16_t*)b)[0];
        const uint32_t end = hi & (block_rows - 1), begin = lo & (block_rows - 1);
        const u8* h = b + 4 + 2 * ((const uint16_t*)b)[1];
        if (field == 0xffff) {
            lo = base + count_raw(h, begin, c);
            hi = lo + count_raw(h + begin, end - begin, c);
        } else if (field & 0x8000) {
            uint32_t first = 0;
            hi = base + coupled<true>(h, field & 32767, end, c, begin, first);
            lo = base + first;
        } else {
            lo = base + scan(b, begin, c);
            hi = base + scan(b, end, c);
        }
    }
    // occurrences of c among the first o rows of the block's content
    static inline u64 scan(const u8* b, uint32_t o, u8 c) {
        const uint32_t nr = runs_of(b), ns = ((const uint16_t*)b)[1];
        const u8* h = b + 4 + 2 * ns;
        if (nr == 0xFFFF)
            return count_raw(h, o, c);
        if (b[1] & 128) {
            uint32_t ignored = 0;
            return coupled<false>(h, nr, o, c, 0, ignored);
        }
        const u8* l = h + nr;
        uint32_t at;
        const uint32_t k = find_run(l, nr, o, at);
        return count_runs(h, l, k, c) + (k < nr && h[k] == c ? o - at : 0);
    }
    inline u64 rank(u8 c, u64 i) const {  // occurrences of c in rows [0, i)
        const u64 e = descriptor(i, c);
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
        const u64 e = descriptor(i, c);
        return (e >> 24) + ((e & 255) == 255 ? 0 : local(block_runs(i), e));
    }
    inline u64 head(u8 c, u64 i) const {
        const u64 e = descriptor(i, c);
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
        const u8* l = tmp.get(b, h, nr);
        return h[find_run(l, nr, o, at)];
    }
    inline void fetch_counts(u8 c, u64 i) const {
        ask_prefix(i, c);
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
