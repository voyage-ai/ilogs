// The frequent strings in alphabetical order, each with its rows and its number of events (listed.bin): where the
// search for a string starts. In memory a string is found with about three waits (the last level of the keys, the page,
// the block in it); on a disk the first bytes of a string tell the one page that has all of this.
//
// Listed are the nodes of the suffix tree (tree.hpp) with FEW rows or more, those with MANY or more up to a length of
// LONG bytes, the others up to SHORT; a longer one is cut there, and none has a separator. A string q with that many
// rows starts exactly one node that comes first among those that are not before q, and has the same rows and events.
// If that node does not start with q, then q has fewer rows, and they lie between those of its neighbors.
//
// File: header with the codes | pages of 4096 bytes | the keys of the pages, a tree of numbers.
// Codes: every byte has a code of 1 to 32 bits, short for a frequent one, so that strings and their codes put one after
// the other have the same order (no code is a start of another one, or all zeros). So 64 bits tell about 11 bytes.
// The key of a page (and of a block) is the shortest string that is after the last string of the page before and not
// after its own first string: q can only be in the last page whose key is not after q.
// A key is kept as a number of 64 bits, the start of its code, and one of 32: 31 more bits, and whether the key is
// longer than both. Above the numbers of 64 bits are levels with every 16th of the level below. After these numbers:
// how many longer keys the pages before every 64th one have (u32), and all of these keys, so that a search on a disk
// need not read the pages to compare them.
//
// A page: PageHead | the bytes that all strings start with | per block 31 bits of its key's code, from the bit `skip`
// on (after the bytes that all start with), and one that tells if the key is longer (u32) | per block where it ends
// (u16) | the nodes around the first string, the outermost first: length (u8), first row, number of rows | the blocks.
// A block, up to BLOCK strings: BlockHead (u64) | per string (u8) how many bytes it shares with the one before (6 bits;
// the first of a block: with all of the page) and how many it has more, less 1 (2 bits), if 3 or more also in a further
// byte, less 3 | the first of the bytes that it has more, per string | these further bytes | the other bytes of all
// strings | if there are any strings with MANY rows or more, for each a place in the text (5 bytes) and then its record
// (u32), both from the last to the first, and a bit for each of these strings (u32) | per string, in as few bits as the
// largest one of the block needs: its first row less that of the block, its rows, how many rows it has more than
// events. Other numbers without a size have 7 bits per byte.
#pragma once
#include "core/files.hpp"

namespace ilogs_search {
constexpr u64 LS_MAGIC = 0x346474736c676c69ULL;  // "ilglstd4"
struct ListingHeader {
    static constexpr u32 LEVELS = 8;
    u64 magic = LS_MAGIC, n = 0, pages = 0, strings = 0, records = 0, key_bytes = 0, longer = 0, pad = 0;
    u32 code[256] = {};  // from the highest bit on
    u8 bits[256] = {};
};
static_assert(sizeof(ListingHeader) <= 4096);

struct Listing {
    static constexpr u64 PAGE = 4096, FEW = 32, MANY = 256;
    static constexpr u32 SHORT = 32, LONG = 47, BLOCK = 32, NO_RECORD = ~0u, FAN = 16;
    struct Hit {
        u64 lo = 0, hi = 0;  // its rows, or without `found` the rows that it can only be in
        u32 docs = 0, record = NO_RECORD;
        const u8* place = nullptr;  // with a record: where a place of the string in the text is stored (five)
        bool found = false;
    };
    struct __attribute__((packed)) PageHead {
        u8 blocks, key;  // key: so many bytes of the first string are the key of the page
        u8 same;         // bytes that all strings start with
        u8 unused;
        u16 skip, first;         // first: where the first block starts
        u8 before[5], after[5];  // the rows that a string has that is before the first one or after the last one
    };
    static_assert(sizeof(PageHead) == 18);
    // BlockHead: first row 36 | bits of the three numbers 6, 6, 6 | strings - 1 5
    struct BlockHead {
        u64 lo;
        u32 w0, w1, w2, n;
        explicit BlockHead(u64 x)
            : lo(x & ((1ULL << 36) - 1)), w0(x >> 36 & 63), w1(x >> 42 & 63), w2(x >> 48 & 63), n((x >> 54 & 31) + 1) {}
        static u64 make(u64 lo, u32 w0, u32 w1, u32 w2, u32 n) {
            return lo | (u64)w0 << 36 | (u64)w1 << 42 | (u64)w2 << 48 | (u64)(n - 1) << 54;
        }
        u32 number_bytes() const { return (n * (w0 + w1 + w2) + 7) / 8; }
    };

    Region r;
    const ListingHeader* h = nullptr;
    const u8* pages = nullptr;
    const u64* level[ListingHeader::LEVELS];  // 0: a number per page
    u64 size[ListingHeader::LEVELS];
    const u32* more = nullptr;  // the second number per page
    u32 levels = 0;
    struct Key {
        u8 n, s[47];  // its length and bytes
    };
    static constexpr u64 STEP = 64;
    const u32* longer_before = nullptr;  // per STEP pages
    const Key* longer = nullptr;

    // the levels of p pages: their sizes, all together
    static u32 plan(u64 p, u64* size) {
        u32 k = 0;
        for (size[k++] = p; size[k - 1] > FAN; k++)
            size[k] = (size[k - 1] + FAN - 1) / FAN;
        return k;
    }
    static u64 padded(u64 x) { return (x + FAN - 1) / FAN * FAN; }  // a level ends with a whole group
    static u64 longer_bytes(u64 p, u64 longer) { return (p + STEP - 1) / STEP * 4 + longer * sizeof(Key); }
    static u64 key_bytes(u64 p) {
        u64 s[ListingHeader::LEVELS], all = padded(p) * 4;
        for (u32 k = plan(p, s); k-- > 0;)
            all += padded(s[k]) * 8;
        return all;
    }
    void open(const std::string& f, bool ram, u64 n) {
        if (access(f.c_str(), F_OK))
            return;
        r.open_file(f, ram);
        const ListingHeader* const x = (const ListingHeader*)r.p;
        if (r.n < PAGE || x->magic != LS_MAGIC || x->n != n ||
            x->key_bytes != key_bytes(x->pages) + longer_bytes(x->pages, x->longer) ||
            r.n < PAGE + x->pages * PAGE + x->key_bytes)
            throw std::runtime_error(Region::unfit(f));
        const u8* p = r.held(PAGE + x->pages * PAGE, x->key_bytes);
        levels = plan(x->pages, size);
        for (u32 k = 0; k < levels; k++) {
            level[k] = (const u64*)p;
            p += padded(size[k]) * 8;
        }
        more = (const u32*)p;
        longer_before = (const u32*)(p + padded(x->pages) * 4);
        longer = (const Key*)(longer_before + (x->pages + STEP - 1) / STEP);
        pages = r.p + PAGE;
        h = (const ListingHeader*)r.held(0, sizeof(ListingHeader));
    }
    explicit operator bool() const { return h; }

    // ---- numbers and strings in a page
    static void put(u64 x, std::vector<u8>& o) {
        for (; x > 127; x >>= 7)
            o.push_back((u8)(x | 128));
        o.push_back((u8)x);
    }
    static u64 num(const u8*& p) {
        u64 v = *p++;
        if (v < 128)
            return v;
        v &= 127;
        for (int s = 7;; s += 7) {
            const u64 b = *p++;
            v |= (b & 127) << s;
            if (b < 128)
                return v;
        }
    }
    static u64 five(const u8* p) {
        u64 v = 0;
        memcpy(&v, p, 5);
        return v;
    }
    // w < 58 bits at p, from bit `at` on
    static u64 bits(const u8* p, u32 at, u32 w) {
        u64 v;
        memcpy(&v, p + at / 8, 8);
        return v >> at % 8 & ((1ULL << w) - 1);
    }

    // strings that can be looked up; the shorter ones with FEW rows or more are all listed
    static bool fits(const u8* q, size_t m) { return m && m <= LONG && !memchr(q, 0xFF, m) && !memchr(q, 0xFA, m); }

    // the code of a string and of all its ends
    struct Coded {
        static constexpr u32 WORDS = (LONG + 1) * 32 / 64 + 4;
        u64 w[WORDS];
        u16 from[LONG + 1];  // where the code of each byte starts
        u8 q[64];            // the string
        u32 m, used;
        Coded() = default;
        Coded(const ListingHeader& h, const u8* text, u32 m) : m(m) {
            _mm512_storeu_si512(q, _mm512_maskz_loadu_epi8((1ULL << m) - 1, text));
            u64 x = 0;  // the word that is filled, from its highest bit on
            u32 have = 0, k = 0;
            for (u32 i = 0; i < m; i++) {
                from[i] = (u16)(64 * k + have);
                const u64 c = (u64)h.code[q[i]] << 32;
                const u32 n = h.bits[q[i]];
                x |= c >> have;
                have += n;
                if (have >= 64) {
                    w[k++] = x;
                    have -= 64;
                    x = have ? c << (n - have) : 0;
                }
            }
            w[k++] = x;
            w[k++] = 0;
            w[k++] = 0;
            used = k * 64;
        }
        // 64 bits from bit `at` on; zeros after the end
        u64 get(u32 at) const {
            if (at + 128 > used)
                return at + 64 > used ? 0 : w[at / 64] << at % 64;
            const u64 x = w[at / 64] << at % 64;
            return at % 64 ? x | w[at / 64 + 1] >> (64 - at % 64) : x;
        }
    };
    static u32 second(u64 bits, bool longer) { return (u32)(bits >> 33 << 1) | longer; }

    // the last page with a number not above x, or 0: at each level the last such number of a group of FAN
    u64 last_page(u64 x) const { return last_in(0, group_of(x), x); }
    // the group of the last level that has it, fetched ahead
    u64 group_of(u64 x) const {
        u64 at = 0;
        for (u32 k = levels; k-- > 1;) {
            at = last_in(k, at, x);
            hint_line(level[k - 1] + at * FAN);
        }
        return at;
    }
    u64 last_in(u32 k, u64 group, u64 x) const {
        const __m512i X = _mm512_set1_epi64((long long)x);
        const u64* const p = level[k] + group * FAN;
        const u32 le = _mm512_cmple_epu64_mask(_mm512_loadu_si512(p), X) |
                       (u32)_mm512_cmple_epu64_mask(_mm512_loadu_si512(p + 8), X) << 8;
        return std::min(group * FAN + std::max(1, __builtin_popcount(le)) - 1, size[k] - 1);
    }
    static void hint_line(const u64* p) {
        __builtin_prefetch(p);
        __builtin_prefetch(p + 8);
    }
    const u8* page(u64 i) const { return pages + i * PAGE; }
    // the only page that can have c.q[i, m)
    u64 page_of(const Coded& c, u32 i) const {
        const u64 x = c.get(c.from[i]);
        return page_of(c, i, x, last_page(x));
    }
    // the same when the last page with a number not above x, the start of its code, is known: p
    u64 page_of(const Coded& c, u32 i, u64 x, u64 p) const {
        if (level[0][p] != x || !p)
            return p;
        // some pages with the same start of 64 bits: [a, p]
        u64 a = p;
        if (level[0][p - 1] == x)
            a = x ? last_page(x - 1) + (level[0][0] < x) : 0;
        const u32 y = second(c.get(c.from[i] + 64), true);
        // the last one whose second number is not after that of q; when equal and longer, its first string tells
        u64 lo = a, n = p - a + 1;  // of [lo, lo + n) the first ones are not after q
        while (n) {
            const u64 k = lo + n / 2;
            const bool before = more[k] < y || (more[k] == y && !key_after(k, c.q + i, c.m - i));
            if (before) {
                lo = k + 1;
                n -= n / 2 + 1;
            } else
                n /= 2;
        }
        return lo ? lo - 1 : 0;
    }
    // the lengths and the bytes of the strings of a block
    struct Strings {
        const u8* lengths;
        __m256i same, start, more;  // start: the first of the bytes that a string has more; more: how many follow it
        u32 n, longer;
        const u8* bytes;
        explicit Strings(const u8* block) : lengths(block + 8), n(BlockHead(*(const u64*)block).n) {
            const __mmask32 all = ~0u >> (32 - n);
            const __m256i x = _mm256_maskz_loadu_epi8(all, lengths), three = _mm256_set1_epi8(3);
            same = _mm256_and_si256(x, _mm256_set1_epi8(63));
            start = _mm256_maskz_loadu_epi8(all, lengths + n);
            const __m256i two = _mm256_and_si256(_mm256_srli_epi16(x, 6), three);
            longer = _mm256_mask_cmpeq_epi8_mask(all, two, three);
            more = _mm256_add_epi8(
                two, _mm256_maskz_expand_epi8(longer, _mm256_loadu_si256((const __m256i*)(lengths + 2 * n))));
            bytes = lengths + 2 * n + __builtin_popcount(longer);
        }
        u32 shares(u32 i) const { return lengths[i] & 63; }
        u32 adds(u32 i) const {
            const u32 k = lengths[i] >> 6;
            return 1 + (k < 3 ? k : 3 + lengths[2 * n + __builtin_popcount(longer & ((1u << i) - 1))]);
        }
        u32 length(u32 i) const { return shares(i) + adds(i); }
        // where the bytes of string i after its first new one are
        const u8* at(u32 i) const {
            const __m256i x = _mm256_sad_epu8(_mm256_maskz_mov_epi8((1u << i) - 1, more), _mm256_setzero_si256());
            const __m128i y = _mm_add_epi64(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
            return bytes + _mm_cvtsi128_si64(y) + _mm_extract_epi64(y, 1);
        }
        // string i, to o, which has the one before it (or what the page has in common); how long it is
        u32 copy(u32 i, u8* o) const {
            const u32 j = shares(i), k = adds(i);
            o[j] = lengths[n + i];
            memcpy(o + j + 1, at(i), k - 1);
            return j + k;
        }
    };
    // the first string of a page, to o; how long it is
    static u32 first_of(const u8* p, u8* o) {
        const PageHead& h = *(const PageHead*)p;
        memcpy(o, p + sizeof h, h.same);
        return Strings(p + h.first).copy(0, o);
    }
    bool key_after(u64 k, const u8* q, u32 m) const {
        u8 s[LONG + 1];
        const u8* key = s;
        u32 n;
        if (g_on_disk) {  // more[k] is odd: the key is one of the longer ones
            u64 at = longer_before[k / STEP];
            for (u64 i = k / STEP * STEP; i < k; i++)
                at += more[i] & 1;
            key = longer[at].s;
            n = longer[at].n;
        } else {
            first_of(page(k), s);
            n = ((const PageHead*)page(k))->key;
        }
        const int x = memcmp(key, q, std::min(n, m));
        return x > 0 || (!x && n > m);
    }

    // ---- in a page
    static const u8* keys(const u8* p) { return p + sizeof(PageHead) + ((const PageHead*)p)->same; }
    struct Page {
        const u8* p;
        const PageHead& h;
        const u8* first;  // the first block
        explicit Page(const u8* p) : p(p), h(*(const PageHead*)p), first(p + h.first) {}
        const u8* block(u32 b) const { return b ? p + end(b - 1) : first; }
        u32 end(u32 b) const {
            u16 x;
            memcpy(&x, keys(p) + 4 * h.blocks + 2 * b, 2);
            return x;
        }
        // the numbers of string i of a block
        static void numbers(const BlockHead& x, const u8* end, u32 i, Hit& o) {
            const u8* const z = end - x.number_bytes();
            const u32 w = x.w0 + x.w1 + x.w2, at = i * w;
            o.lo = x.lo + bits(z, at, x.w0);
            const u64 rows = bits(z, at + x.w0, x.w1);
            o.hi = o.lo + rows;
            o.docs = (u32)(rows - bits(z, at + x.w0 + x.w1, x.w2));
        }
        // of a string with MANY rows or more
        static void record(const BlockHead& x, const u8* end, u32 i, Hit& o) {
            const u8* const z = end - x.number_bytes() - 4;
            u32 has;  // a bit per string with a record
            memcpy(&has, z, 4);
            const u32 k = _mm_popcnt_u32(has << (31 - i));
            memcpy(&o.record, z - 4 * k, 4);
            o.place = z - 4 * _mm_popcnt_u32(has) - 5 * k;
        }
    };
    // how many bytes a and b share, at most n < 64; a can be read for 64 bytes
    static u32 common(const u8* a, const u8* b, u32 n) {
        const __mmask64 in = (1ULL << n) - 1;
        const __m512i B = _mm512_maskz_loadu_epi8(in, b);
        return (u32)__builtin_ctzll(_mm512_mask_cmpneq_epi8_mask(in, _mm512_loadu_si512(a), B) | 1ULL << n);
    }
    // In a block of a page, all of whose strings start with the same j bytes as q: the first one that is not before
    // q[0, m): its number, or that of the strings; starts: it starts with q. j: then what q shares with the one before
    // it; shared: with one of the block, if not more
    static u32 seek(const Strings& s, const u8* q, u32 m, u32& j, bool& starts, u32& shared) {
        shared = j;
        for (u32 left = ~0u >> (32 - s.n); left;) {
            // next are the strings that share j bytes with the one before them, up to one that shares fewer; those
            // that share more are before q as the one before them is
            const __m256i J = _mm256_set1_epi8((char)j);
            const u32 end = left & _mm256_cmplt_epu8_mask(s.same, J);
            const u32 k = left & (end - 1) & ~end & _mm256_cmpeq_epi8_mask(s.same, J) &
                          _mm256_cmpge_epu8_mask(s.start, _mm256_set1_epi8((char)q[j]));
            if (!k)
                return end ? (u32)__builtin_ctz(end) : s.n;
            const u32 i = (u32)__builtin_ctz(k);
            if (s.lengths[s.n + i] != q[j])
                return i;
            const u8* const x = s.at(i);
            const u32 n = s.adds(i) - 1, m1 = m - j - 1, same = common(x, q + j + 1, std::min(n, m1));
            starts = same == m1;
            shared = j + 1 + same;
            if (starts || (same < n && x[same] > q[j + 1 + same]))
                return i;
            j += 1 + same;
            left &= ~1u << i;
        }
        return s.n;
    }
    // the last block that is surely not after q, which starts with the same bytes as all strings of the page
    static u32 block_of(const u8* p, u64 bits) {
        const PageHead& h = *(const PageHead*)p;
        const u32 y = second(bits, false);
        const __m512i Y = _mm512_set1_epi32((int)y);
        u32 below = 0;
        for (u32 i = 0; i < h.blocks; i += 16) {
            const u32 left = h.blocks - i;
            const __mmask16 in = left >= 16 ? 0xFFFF : (__mmask16)((1u << left) - 1);
            const __m512i x = _mm512_maskz_loadu_epi32(in, keys(p) + 4 * i);
            const u32 le = _mm512_mask_cmple_epu32_mask(in, x, Y);
            below += (u32)__builtin_popcount(le);
            if (le != in)
                break;
        }
        return below ? below - 1 : 0;
    }
    // where the first string of a page that is not before q is, or would be: before string k of block b
    struct Place {
        u32 b = 0, k = 0;
        bool within = false;  // q starts with the string before it
        u32 shared = 0;       // a listed string starts with so many first bytes of q, if not with more
    };
    // `at` is after all strings of the page
    static bool last(const u8* p, const Place& at) {
        const Page g(p);
        return at.b + 1 == g.h.blocks && at.k == BlockHead(*(const u64*)g.block(at.b)).n;
    }
    // the block to look at first, its bytes fetched ahead
    static u32 open_block(const u8* p, const Coded& c, u32 i) {
        const u32 b = block_of(p, c.get(c.from[i] + ((const PageHead*)p)->skip));
        const Page g(p);
        fetch(g.block(b), p + g.end(b));
        return b;
    }
    static void fetch(const u8* a, const u8* e) {
        for (; a < e; a += 64)
            __builtin_prefetch(a);
    }
    static void fetch_head(const u8* p) { fetch(p, p + 256); }
    // Is c.q[i, m) listed? If so, o is set; if not, `at` is where it would be. b: from open_block
    static bool look(const u8* p, const Coded& c, u32 i, u32 b, Hit& o, Place& at) {
        const Page g(p);
        const u32 m = c.m - i, same = common(p + sizeof(PageHead), c.q + i, std::min<u32>(g.h.same, m));
        if (same == m)
            b = 0;  // all strings start with it: the first one
        else if (same < g.h.same) {
            at = Place();
            if (p[sizeof(PageHead) + same] < c.q[i + same])
                at = {g.h.blocks - 1u, BlockHead(*(const u64*)g.block(g.h.blocks - 1u)).n, false, 0};
            at.shared = same;
            return false;
        }
        const u32 longer = second(c.get(c.from[i] + g.h.skip), true);
        u32 most = same;
        for (;; b++) {
            const u8 *const x = g.block(b), *const e = p + g.end(b);
            const Strings s(x);
            bool starts = same == m;
            u32 j = same, shared = same;
            const u32 k = starts ? 0 : seek(s, c.q + i, m, j, starts, shared);
            most = std::max(most, shared);
            const BlockHead z(*(const u64*)x);
            at = {b, k, k && !starts && s.length(k - 1) == j, most};
            if (starts) {
                found(z, e, k, o);
                return true;
            }
            // the key of the next block may be too long for its number
            if (k < z.n || b + 1 == g.h.blocks)
                return false;
            u32 next;
            memcpy(&next, keys(p) + 4 * (b + 1), 4);
            if (next != longer)
                return false;
        }
    }
    // A string that is looked for, alone or with others, so that their waits for memory overlap: an end of c.q
    static constexpr u32 TOGETHER = 16;
    struct End {
        const Coded* c = nullptr;
        u32 i = 0;
        const u8* page = nullptr;
        Place at;
        Hit hit;
        End() = default;
        End(const Coded& c, u32 i) : c(&c), i(i) {}
    };
    // Is c.q on page number n?
    bool look(const Coded& c, u64 n, Hit& o) const {
        const u8* const p = page(n);
        also_read(p);
        fetch_head(p);
        Place unused;
        return look(p, c, 0, open_block(p, c, 0), o, unused);
    }
    bool look(End& v) const {
        v.page = page(page_of(*v.c, v.i));
        also_read(v.page);
        fetch_head(v.page);
        return look(v.page, *v.c, v.i, open_block(v.page, *v.c, v.i), v.hit, v.at);
    }
    void look(End* v, u32 n) const {
        for (; n > TOGETHER; v += TOGETHER, n -= TOGETHER)
            look(v, TOGETHER);
        u64 x[TOGETHER], at[TOGETHER] = {};
        u32 b[TOGETHER];
        for (u32 j = 0; j < n; j++)
            x[j] = v[j].c->get(v[j].c->from[v[j].i]);
        for (u32 k = levels; k-- > 0;)
            for (u32 j = 0; j < n; j++) {
                at[j] = last_in(k, at[j], x[j]);
                if (k)
                    hint_line(level[k - 1] + at[j] * FAN);
            }
        for (u32 j = 0; j < n; j++) {
            v[j].page = page(page_of(*v[j].c, v[j].i, x[j], at[j]));
            if (g_on_disk)
                hint(v[j].page);
            fetch_head(v[j].page);
        }
        for (u32 j = 0; j < n; j++) {
            also_read(v[j].page);
            b[j] = open_block(v[j].page, *v[j].c, v[j].i);
        }
        for (u32 j = 0; j < n; j++) {
            v[j].hit = Hit();
            look(v[j].page, *v[j].c, v[j].i, b[j], v[j].hit, v[j].at);
        }
    }
    // The rows that a string that is not listed and belongs at `at` can only be in, by the strings beside it: sometimes
    // more than find() gives
    static void around(const u8* p, const Place& at, Hit& o) {
        const Page g(p);
        const u8* const x = g.block(at.b);
        const BlockHead z(*(const u64*)x);
        const u8* const e = p + g.end(at.b);
        Hit k;
        o.lo = z.lo;
        o.hi = five(g.h.after);
        if (at.k) {
            Page::numbers(z, e, at.k - 1, k);
            o.lo = at.within ? k.lo : k.hi;
            if (at.within)
                o.hi = k.hi;
        } else
            o.lo = at.b ? BlockHead(*(const u64*)g.block(at.b - 1)).lo : five(g.h.before);
        if (at.k < z.n) {
            Page::numbers(z, e, at.k, k);
            o.hi = std::min(o.hi, k.lo);
        } else if (at.b + 1 < g.h.blocks)
            o.hi = std::min(o.hi, BlockHead(*(const u64*)g.block(at.b + 1)).lo);
        o.hi = std::max(o.lo, o.hi);
    }
    // string k of block b, to o (room for LONG bytes); how long it is
    static u32 string(const u8* p, const Place& at, u8* o) {
        const Page g(p);
        const Strings s(g.block(at.b));
        memcpy(o, p + sizeof(PageHead), g.h.same);
        u32 n = 0;
        for (u32 i = 0; i <= at.k; i++) {
            n = s.copy(i, o);
        }
        return n;
    }
    static void found(const BlockHead& z, const u8* end, u32 i, Hit& o) {
        Page::numbers(z, end, i, o);
        o.record = NO_RECORD;
        if (o.hi - o.lo >= MANY)
            Page::record(z, end, i, o);
        o.found = true;
    }
    // ---- by a place from starts.bin: page * 64 + the 64 bytes of it in which the block begins
    static constexpr u32 BLOCK_LINES = 6;  // as many as most blocks touch
    // head: so much of the head of the page; its first two lines are nearly always enough, for many strings at once
    void fetch_at(u32 at, u32 head = 256) const {
        const u8 *const p = page(at / 64), *const x = p + at % 64 * 64;
        fetch(p, p + head);
        fetch(x, std::min(x + 64 * BLOCK_LINES, p + PAGE));
        if (__builtin_expect(g_on_disk, 0))
            hint(p);
    }
    // Is q[0, m), up to SHORT bytes, there? If so, o is set
    bool find_at(u32 at, const u8* q, u32 m, Hit& o) const {
        const u8* const p = page(at / 64);
        also_read(p);
        const Page g(p);
        const u32 same = common(p + sizeof(PageHead), q, std::min<u32>(g.h.same, m));
        if (same < std::min<u32>(g.h.same, m))
            return false;
        const u32 line = at % 64;
        const u8* const ends = keys(p) + 4 * g.h.blocks;
        u32 b = 0;
        if (g.h.first / 64 != line) {  // block b begins where the one before it ends
            const __m512i L = _mm512_set1_epi16((short)line);
            u32 k = 0;
            for (;; k += 32) {
                if (k >= g.h.blocks)
                    return false;
                const __mmask32 in = g.h.blocks - k >= 32 ? ~0u : (1u << (g.h.blocks - k)) - 1;
                const u32 x = _mm512_mask_cmpeq_epi16_mask(
                    in, _mm512_srli_epi16(_mm512_maskz_loadu_epi16(in, ends + 2 * k), 6), L);
                if (x) {
                    b = k + (u32)__builtin_ctz(x) + 1;
                    break;
                }
            }
        }
        for (; b < g.h.blocks; b++) {
            const u8 *const x = g.block(b), *const e = p + g.end(b);
            if ((x - p) / 64 != line)
                return false;
            const Strings s(x);
            bool starts = same == m;
            u32 j = same, shared;
            const u32 k = starts ? 0 : seek(s, q, m, j, starts, shared);
            if (starts) {
                // A tag collision could name a later block containing
                // descendants of the key. Accept only its first block.
                if (!k) {
                    if (!b && m < g.h.key)
                        return false;
                    if (b) {
                        if (same == m)
                            return false;
                        u32 prior = same, prior_shared;
                        bool earlier = false;
                        seek(Strings(g.block(b - 1)), q, m, prior, earlier, prior_shared);
                        if (earlier)
                            return false;
                    }
                }
                found(BlockHead(*(const u64*)x), e, k, o);
                return true;
            }
        }
        return false;
    }
    // f(string, pd, d, rows) for every string of a page: its first pd + 1 to d bytes have the same rows as all of it
    template <class F> static void each(const u8* p, F f) {
        each_of(p, [&](const u8* x, u32 pd, u32 d, const Hit& k, u32) { f(x, pd, d, k.hi - k.lo); });
    }
    // f(string, pd, d, line): the same with the 64 bytes in which its block begins
    template <class F> static void each_at(const u8* p, F f) {
        each_of(p, [&](const u8* x, u32 pd, u32 d, const Hit&, u32 line) { f(x, pd, d, line); });
    }
    template <class F> static void each_of(const u8* p, F f) {
        const Page g(p);
        u8 last[LONG + 1], x[LONG + 1];
        u32 n = 0;
        memcpy(x, p + sizeof(PageHead), g.h.same);
        for (u32 b = 0; b < g.h.blocks; b++) {
            const u8* const block = g.block(b);
            const BlockHead z(*(const u64*)block);
            const Strings s(block);
            for (u32 i = 0; i < z.n; i++) {
                const u32 d = s.copy(i, x);
                u32 pd = 0;
                while (pd < n && pd < d && x[pd] == last[pd])
                    pd++;
                if (!n)
                    pd = std::max<u32>(g.h.key, 1) - 1;
                memcpy(last, x, n = d);
                Hit k;
                Page::numbers(z, p + g.end(b), i, k);
                f(x, pd, d, k, (u32)(block - p) / 64);
            }
        }
    }
    // q[0, m) in the page that can only have it: as a listed string, or the rows that it can only be in
    static Hit find(const u8* p, const u8* q, u32 m) {
        const Page g(p);
        Hit o;
        o.lo = five(g.h.before);
        o.hi = five(g.h.after);
        // the nodes around the first string whose strings q starts with give a range each, the last the smallest
        const u8* x = keys(p) + 6 * g.h.blocks;
        u8 str[LONG + 1];
        u32 same = 0;
        const u32 len = first_of(p, str);
        while (same < std::min(m, len) && str[same] == q[same])
            same++;
        while (x < g.first) {
            const u32 n = *x++;
            const u64 lo = num(x), rows = num(x);
            if (n <= same) {
                o.lo = std::max(o.lo, lo);
                o.hi = std::min(o.hi, lo + rows);
            }
        }
        for (u32 b = 0; b < g.h.blocks; b++) {
            const u8 *const x = g.block(b), *const e = p + g.end(b);
            const BlockHead z(*(const u64*)x);
            const Strings s(x);
            for (u32 i = 0; i < z.n; i++) {
                const u32 n = s.copy(i, str);
                const int y = memcmp(str, q, std::min(n, m));
                Hit k;
                Page::numbers(z, e, i, k);
                if (!y && n >= m) {
                    found(z, e, i, k);
                    return k;
                }
                if (y > 0) {
                    o.hi = std::max(o.lo, std::min(o.hi, k.lo));
                    return o;
                }
                if (!y) {  // q starts with it
                    o.lo = std::max(o.lo, k.lo);
                    o.hi = std::min(o.hi, k.hi);
                } else
                    o.lo = std::max(o.lo, k.hi);
            }
        }
        o.hi = std::max(o.lo, o.hi);
        return o;
    }
    // asks for the page of q if it is on a disk
    void ask(const u8* q, size_t m) const { hint(page(page_of(Coded(*h, q, (u32)m), 0))); }
    Hit find(const u8* q, size_t m) const {
        const u8* const p = page(page_of(Coded(*h, q, (u32)m), 0));
        also_read(p);
        return find(p, q, (u32)m);
    }
};
}  // namespace ilogs_search
