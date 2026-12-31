// Anchor table (an.bin, ilogs_anchor): select a position by content in each K + W - 1 byte window.
// The table is keyed by the hash of all K bytes at that position. A long pattern holds an anchor wherever it
// occurs, so its occurrences are among the positions of its rarest anchor, and are found by comparing the text there.
// Layout: header; directory of 2^b buckets (how many strings with several positions and with one come before each);
// the buckets, each in one piece; the lists. A bucket of S strings with several positions and O with one:
//   the first 8 bits of the fingerprints (the 12 hash bits below the bucket) of the S, then of the O, each sorted
//   S times 10 bytes: the first position (36 bits), the last 4 bits of the fingerprint; 36 bits more, 4 bits for the
//                     number of positions (count_of)
//   O times 5 bytes: the position, the last 4 bits of the fingerprint
// so a string with several takes 11 bytes, one with one 6, and a bucket starts at 11 and 6 times the directory's
// numbers. Repeated text makes most strings occur several times, and the positions of many of them differ by the same
// amounts, so these are stored once for all strings that share them. The 36 bits more are the place of this list, or
// the second position minus the first for a string with two. A list: the number of positions (u16) if the 4 bits do not
// tell it | per position after the first 2 bits, how many bytes less 2 its distance to the one before takes | these
// distances.
#pragma once
#include <unistd.h>
#include "core/files.hpp"

namespace ilogs_search {

constexpr u64 AN_MAGIC = 0x3772686e61787366ULL;            // "fsxanhr7"
constexpr u64 AN_M36 = (1ULL << 36) - 1, AN_MOST = 65534;  // AN_MOST: the highest limit of positions per string
struct AnHeader {
    // nent: positions of all strings (at most lim + 1 each); units: bytes of the lists
    u64 magic = AN_MAGIC, k = 0, w = 0, b = 0, nent = 0, lim = 0, all = 0, multi = 0, single = 0, units = 0;
};
struct AnBucket {
    u32 multi, single;  // strings before this bucket
};
static inline u64 an_hash(const u8* p, u32 K) {  // order of the strings
    u64 a, b;
    memcpy(&a, p, 8);
    memcpy(&b, p + K - 8, 8);
    if (K > 16) {
        u64 c;
        memcpy(&c, p + 8, 8);
        a ^= c * 0xC2B2AE3D27D4EB4FULL;
        if (K > 24) {
            memcpy(&c, p + 16, 8);
            a ^= (c * 0x165667B19E3779F9ULL) >> 7;
        }
    }
    const unsigned __int128 m = (unsigned __int128)(a ^ 0x9E3779B97F4A7C15ULL) * (b ^ 0xD6E8FEB86659FD93ULL ^ a >> 32);
    return (u64)m ^ (u64)(m >> 64);
}
static inline u64 an_key(u64 hash) {  // place in the table
    u64 h = hash * 0x9E3779B97F4A7C15ULL;
    h ^= h >> 32;
    h *= 0xD6E8FEB86659FD93ULL;
    return h ^ h >> 29;
}
static inline u64 an_key(const u8* p, u32 K) {
    return an_key(an_hash(p, K));
}
// an_hash of the 8 strings that start at p[0..7]; left: bytes that can be read at p
static inline __m512i an_hash8(const u8* p, u64 left, u32 K) {
    const __m512i x = _mm512_maskz_loadu_epi8(left >= 64 ? ~0ULL : (1ULL << left) - 1, p);
    const __m512i step =
        _mm512_set_epi64(0x0E0D0C0B0A090807, 0x0D0C0B0A09080706, 0x0C0B0A0908070605, 0x0B0A090807060504,
                         0x0A09080706050403, 0x0908070605040302, 0x0807060504030201, 0x0706050403020100);
    const auto word = [&](u32 at) {  // the 8 bytes at p[i + at] for each i
        return _mm512_permutexvar_epi8(_mm512_add_epi8(step, _mm512_set1_epi8((char)at)), x);
    };
    const auto num = [](u64 v) {
        return _mm512_set1_epi64((long long)v);
    };
    __m512i a = word(0);
    if (K > 16)
        a = _mm512_xor_si512(a, _mm512_mullo_epi64(word(8), num(0xC2B2AE3D27D4EB4FULL)));
    if (K > 24)
        a = _mm512_xor_si512(a, _mm512_srli_epi64(_mm512_mullo_epi64(word(16), num(0x165667B19E3779F9ULL)), 7));
    const __m512i u = _mm512_xor_si512(a, num(0x9E3779B97F4A7C15ULL));
    const __m512i v =
        _mm512_xor_si512(_mm512_xor_si512(word(K - 8), num(0xD6E8FEB86659FD93ULL)), _mm512_srli_epi64(a, 32));
    // the 128 bits of u * v from four products of 32 bits
    const __m512i u1 = _mm512_srli_epi64(u, 32), v1 = _mm512_srli_epi64(v, 32), low = num(0xFFFFFFFFULL);
    const __m512i ll = _mm512_mul_epu32(u, v), hh = _mm512_mul_epu32(u1, v1);
    const __m512i m = _mm512_add_epi64(_mm512_mul_epu32(u1, v), _mm512_srli_epi64(ll, 32));
    const __m512i n = _mm512_add_epi64(_mm512_mul_epu32(u, v1), _mm512_and_si512(m, low));
    const __m512i lo = _mm512_or_si512(_mm512_slli_epi64(n, 32), _mm512_and_si512(ll, low));
    const __m512i hi = _mm512_add_epi64(hh, _mm512_add_epi64(_mm512_srli_epi64(m, 32), _mm512_srli_epi64(n, 32)));
    return _mm512_xor_si512(lo, hi);
}
// f(offset, hash) for the anchors of p[0, n), increasing: the leftmost smallest hash of every window of W strings of K
// bytes. Windows are taken in blocks: all hashes, the smallest of every window, then the windows where it changes
template <class F> static inline void an_original(const u8* p, u64 n, u32 K, u32 W, F f) {
    if (n < K + W - 1)
        return;
    constexpr u64 BLOCK = 1024;
    const u64 windows = n - K - W + 2;
    u64 h[BLOCK + 512 + 8], least[BLOCK + 512 + 16];
    u64 best = 0, at = 0;  // of the window before
    bool have = false;
    for (u64 a = 0; a < windows; a += BLOCK) {
        const u64 m = std::min(BLOCK, windows - a), nh = m + W - 1;  // windows and strings of this block
        for (u64 i = 0; i < nh; i += 8) {
            const __m512i x = an_hash8(p + a + i, n - a - i, K);
            _mm512_storeu_si512(h + i, x);
            _mm512_storeu_si512(least + i, x);
        }
        u32 s = 1;  // least[i]: of s strings
        for (; 2 * s <= W; s *= 2)
            for (u64 i = 0; i + s < nh; i += 8)
                _mm512_storeu_si512(least + i,
                                    _mm512_min_epu64(_mm512_loadu_si512(least + i), _mm512_loadu_si512(least + i + s)));
        if (s < W)
            for (u64 i = 0; i < m; i += 8)
                _mm512_storeu_si512(
                    least + i, _mm512_min_epu64(_mm512_loadu_si512(least + i), _mm512_loadu_si512(least + i + W - s)));
        for (u64 i = 0; i < m;) {
            const u64 until = have ? std::min(m, at + 1 - std::min(at + 1, a)) : 0;  // the anchor is in these windows
            const __m512i b = _mm512_set1_epi64((long long)best);
            while (i < until) {
                const u32 other = _mm512_cmpneq_epu64_mask(_mm512_loadu_si512(least + i), b);
                if (other) {
                    i += (u32)__builtin_ctz(other);
                    break;
                }
                i += 8;
            }
            if (i < until)  // a smaller one came in, at the end of the window
                at = a + i + W - 1;
            else {
                i = until;
                if (i == m)
                    break;
                const __m512i want = _mm512_set1_epi64((long long)least[i]);
                u64 j = i;
                u32 eq;
                while (!(eq = _mm512_cmpeq_epu64_mask(_mm512_loadu_si512(h + j), want)))
                    j += 8;
                at = a + j + (u32)__builtin_ctz(eq);
            }
            best = least[i];
            have = true;
            f(at, best);
            i++;
        }
    }
}

static inline __m512i an_short16(const u8* p, u64 left) {
    const auto data = _mm512_maskz_loadu_epi8(left >= 64 ? ~0ULL : (1ULL << left) - 1, p);
    const auto shifts = _mm512_set_epi32(0x1211100f, 0x11100f0e, 0x100f0e0d, 0x0f0e0d0c, 0x0e0d0c0b, 0x0d0c0b0a,
                                         0x0c0b0a09, 0x0b0a0908, 0x0a090807, 0x09080706, 0x08070605, 0x07060504,
                                         0x06050403, 0x05040302, 0x04030201, 0x03020100);
    auto v = _mm512_permutexvar_epi8(shifts, data);
    v = _mm512_mullo_epi32(_mm512_xor_si512(v, _mm512_srli_epi32(v, 16)), _mm512_set1_epi32(0x7feb352d));
    v = _mm512_mullo_epi32(_mm512_xor_si512(v, _mm512_srli_epi32(v, 15)), _mm512_set1_epi32(0x846ca68b));
    return _mm512_xor_si512(v, _mm512_srli_epi32(v, 16));
}
// Project the lowest 4-byte tag in a complete window to a K-byte key.
// If its seed is on the left, start the key there, otherwise end it there.
// K - 4 <= W keeps the whole key inside the window. The low 11 bits
// break ties leftmost within a block. On a one-byte slide the winner
// persists, enters at the right or replaces a winner leaving at the left,
// so the projected positions never decrease. Hash all K bytes for lookup.
template <class F> static inline void an_each(const u8* p, u64 n, u32 K, u32 W, F f) {
    if (n < K + W - 1)
        return;
    constexpr u32 SEED = 4;
    const u32 H = K - SEED, D = W + H;
    if (K < 8 || K > 32 || W > 512 || H > W) {
        an_original(p, n, K, W, f);
        return;
    }
    constexpr u64 BLOCK = 1024;
    const u64 windows = n - K - W + 2;
    alignas(64) u32 least[BLOCK + 512 + 96], changes[BLOCK + 32];
    u64 previous = ~0ULL;
    for (u64 a = 0; a < windows; a += BLOCK) {
        const u64 m = std::min(BLOCK, windows - a), nh = m + D - 1;

        for (u64 i = 0; i < nh; i += 16) {
            const auto seq = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
            const auto index = _mm512_add_epi32(seq, _mm512_set1_epi32(i));
            auto v = an_short16(p + a + i, n - a - i);
            const auto tag = _mm512_or_si512(_mm512_and_si512(v, _mm512_set1_epi32(~2047)), index);
            _mm512_store_si512(least + i, tag);
        }
        _mm512_store_si512(least + ((nh + 15) & ~15ull), _mm512_set1_epi32(-1));
        const auto least_of = [&](u64 distance, u64 count) {
            for (u64 i = 0; i < count; i += 16)
                _mm512_store_si512(least + i, _mm512_min_epu32(_mm512_load_si512(least + i),
                                                               _mm512_loadu_si512(least + i + distance)));
        };
        u64 width = 1;
        for (; width * 2 <= D; width *= 2)
            least_of(width, nh - 2 * width + 1);
        if (width < D)
            least_of(D - width, m);
        for (u64 i = 0; i < m; i += 16) {
            const auto seq = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
            const auto cut = _mm512_add_epi32(seq, _mm512_set1_epi32(i + D / 2));
            const auto winner = _mm512_and_si512(_mm512_load_si512(least + i), _mm512_set1_epi32(2047));
            const auto from_right = _mm512_cmpge_epu32_mask(winner, cut);
            const auto key = _mm512_mask_sub_epi32(winner, from_right, winner, _mm512_set1_epi32(H));
            _mm512_store_si512(least + i, key);
        }

        u32 used = 1;
        changes[0] = least[0];
        for (u64 i = 1; i < m; i += 16) {
            const auto v = _mm512_loadu_si512(least + i);
            const auto prior = _mm512_load_si512(least + i - 1);
            const __mmask16 take =
                _mm512_cmpneq_epu32_mask(v, prior) & _bzhi_u32(0xffff, (u32)std::min<u64>(16, m - i));
            _mm512_mask_compressstoreu_epi32(changes + used, take, v);
            used += __builtin_popcount(take);
        }
        for (u32 j = 0; j < used; j++) {
            const u64 at = a + (changes[j] & 2047);
            if (at == previous)
                continue;
            previous = at;
            f(at, an_hash(p + at, K));
        }
    }
}
static inline void an_select(const u8* p, u64 n, u32 K, u32 W, std::vector<u32>& out, bool legacy = false) {
    out.clear();
    auto emit = [&](u64 at, u64) {
        out.push_back((u32)at);
    };
    if (legacy)
        an_original(p, n, K, W, emit);
    else
        an_each(p, n, K, W, emit);
}

struct Anchors {
    Region file;
    const AnHeader* header = nullptr;
    const AnBucket* buckets = nullptr;
    const u8 *strings = nullptr, *lists = nullptr;

    void open(const std::string& dir, bool ram) {
        if (access((dir + "/an.bin").c_str(), F_OK) != 0 || !g_params.anchors)
            return;
        file.open_file(dir + "/an.bin", ram);
        header = (const AnHeader*)file.held(0, sizeof(AnHeader));
        if (header->magic != AN_MAGIC && header->magic != 0x3372686e61787366ULL)
            throw std::runtime_error("an.bin of an older layout (build it again with ilogs_anchor): " + dir);
        buckets = (const AnBucket*)(file.p + sizeof(AnHeader));
        strings = (const u8*)(buckets + (1ULL << header->b) + 1);
        lists = strings + table_bytes(header->multi, header->single);
    }
    explicit operator bool() const { return header; }
    // the shortest pattern that surely holds an anchor
    size_t min_length() const { return header->k + header->w - 1; }
    static inline u64 unit(const u8* p) {
        u64 v = 0;
        memcpy(&v, p, 5);
        return v;
    }
    static constexpr u32 MULTI = 11, SINGLE = 6, FP_BITS = 12;  // bytes per string
    // the buckets before a place with so many strings before it, and all of them
    static u64 place(u64 multi, u64 single) { return MULTI * multi + SINGLE * single; }
    static u64 table_bytes(u64 multi, u64 single) { return (place(multi, single) + 7) / 8 * 8; }
    // The number of positions in 4 bits: itself up to 12, or the first of 64, 256 and AN_MOST that is not less (the
    // list starts with the number then); 0: more than the limit
    static u32 count_code(u64 n) { return n <= 12 ? (u32)n : n <= 64 ? 13 : n <= 256 ? 14 : 15; }
    static u32 count_of(u32 code, u32 lim) {
        return code <= 12 ? code : std::min(lim, code == 13 ? 64u : code == 14 ? 256u : lim);
    }
    // The positions of one anchor of a pattern; off: where the anchor starts in the pattern
    struct Run {
        u32 n = 0, off = 0;        // n: at most so many positions
        u64 first = 0, step = 0;   // step: the second position minus the first when there are two
        const u8* more = nullptr;  // the list (three or more)
        bool counted = false;      // the list starts with their number
        // all of them, increasing
        void get(std::vector<u64>& o) const {
            u32 k = n;
            const u8* p = more;
            if (counted) {
                k = p[0] | (u32)p[1] << 8;
                p += 2;
            }
            o.resize(k);
            if (!k)
                return;
            u64 x = o[0] = first;
            if (!more) {
                if (k == 2)
                    o[1] = first + step;
                return;
            }
            const u8 *size = p, *d = p + (k + 2) / 4;
            for (u32 i = 1; i < k; i++) {
                const u32 s = size[(i - 1) / 4] >> 2 * ((i - 1) % 4) & 3;
                u64 v;
                memcpy(&v, d, 8);
                o[i] = x += v & ((1ULL << (16 + 8 * s)) - 1);
                d += 2 + s;
            }
            hint_pages(more, d + 6 - more);  // on a disk: all that was read is compared
        }
        // the bytes of a list of these positions, to o
        static void put(const u64* x, u32 n, std::string& o) {
            if (count_code(n) > 12) {
                o.push_back((char)n);
                o.push_back((char)(n >> 8));
            }
            const size_t sizes = o.size();
            o.resize(sizes + (n + 2) / 4);
            for (u32 i = 1; i < n; i++) {
                const u64 v = x[i] - x[i - 1];
                const u32 s = v < 1ULL << 16 ? 0 : v < 1ULL << 24 ? 1 : v < 1ULL << 32 ? 2 : 3;
                o[sizes + (i - 1) / 4] = (char)((u8)o[sizes + (i - 1) / 4] | s << 2 * ((i - 1) % 4));
                o.append((const char*)&v, 2 + s);
            }
        }
        static u64 bytes(const u64* x, u32 n) {
            u64 k = (count_code(n) > 12 ? 2 : 0) + (n + 2) / 4;
            for (u32 i = 1; i < n; i++) {
                const u64 v = x[i] - x[i - 1];
                k += 2 + (v >= 1ULL << 16) + (v >= 1ULL << 24) + (v >= 1ULL << 32);
            }
            return k;
        }
    };
    // the strings among the n of a bucket whose fingerprints start with the 8 bits f, a bit each: from i on, up to 64
    static inline u64 like(const u8* p, u32 i, u32 n, u8 f) {
        const u64 in = n - i >= 64 ? ~0ULL : (1ULL << (n - i)) - 1;
        return _mm512_mask_cmpeq_epi8_mask(in, _mm512_maskz_loadu_epi8(in, p + i), _mm512_set1_epi8((char)f));
    }
    // The two rarest anchors of a pattern of at least min_length() bytes. n of the best one: 0: the pattern does not
    // occur; more than the table's limit: unusable. Every occurrence of the pattern has an entry of each of its
    // anchors.
    void probe(const u8* q, size_t m, Run& r1, Run& r2) const {
        static thread_local std::vector<u32> sel;
        const u32 K = (u32)header->k, b = (u32)header->b, lim = (u32)header->lim + 1;
        const size_t A = std::min<size_t>(
            m, std::max<size_t>(g_params.anchor_bytes,
                                K + header->w - 1));  // the first bytes give enough anchors for most patterns
        an_select(q, A, K, (u32)header->w, sel, header->magic != AN_MAGIC);
        r1 = Run();
        r2 = Run();
        r1.n = r2.n = ~0u;
        u32 na = (u32)sel.size();
        const u32 G = 6;
        bool more = A < m;
        for (u32 done = 0, round = 0; round < 3;
             round++) {  // 6 at a time, spread over those bytes, until one is rare; then the next 512 bytes
            if (done >= na || (round == 1 && more)) {
                if (!more)
                    return;
                more = false;
                done = 0;
                round = 0;
                const size_t from = A - (K + header->w - 2), len = std::min<size_t>(m - from, 512);
                an_select(q + from, len, K, (u32)header->w, sel, header->magic != AN_MAGIC);
                na = (u32)sel.size();
                for (u32& x : sel)
                    x += (u32)from;
            }
            struct {
                u64 x;
                const u8* at;
                u32 fp, off, nm, ns;
            } p[G];
            u32 np = 0;
            const u32 st = std::max<u32>(1, na / G);
            for (u32 x = round; x < na && np < G; x += st) {
                const u64 h = an_key(q + sel[x], K);
                p[np].x = h >> (64 - b);
                p[np].fp = (u32)(h >> (64 - FP_BITS - b)) & ((1u << FP_BITS) - 1);
                p[np].off = sel[x];
                hint(buckets + p[np].x);
                np++;
            }
            done += np;
            for (u32 i = 0; i < np; i++) {  // the whole bucket: about 120 bytes
                const AnBucket a = buckets[p[i].x], e = buckets[p[i].x + 1];
                p[i].nm = e.multi - a.multi;
                p[i].ns = e.single - a.single;
                p[i].at = strings + place(a.multi, a.single);
                also_read(&buckets[p[i].x + 1]);
                const u32 len = (u32)place(p[i].nm, p[i].ns);
                if (len) {
                    hint_pages(p[i].at, len);
                    hint(p[i].at);
                    for (u32 y = 64; y < std::min<u32>(len, 384); y += 64)
                        hint(p[i].at + y);
                    hint(p[i].at + std::min<u32>(len, 384) - 1);
                }
            }
            Run found[G];
            u32 least = ~0u;
            for (u32 i = 0; i < np; i++) {
                Run& r = found[i];
                r.off = p[i].off;
                const u32 nm = p[i].nm, nb = nm + p[i].ns, last = p[i].fp & 15;
                const u8* const z = p[i].at + nb;
                for (u32 a = 0; a < nb && !r.n; a += 64)
                    for (u64 eq = like(p[i].at, a, nb, (u8)(p[i].fp >> 4)); eq; eq &= eq - 1) {
                        const u32 y = a + (u32)__builtin_ctzll(eq);
                        const u64 v = unit(y < nm ? z + 10 * y : z + 10 * nm + 5 * (y - nm));
                        if (v >> 36 != last)
                            continue;
                        r.first = v & AN_M36;
                        r.n = 1;
                        if (y < nm) {
                            const u64 w = unit(z + 10 * y + 5);
                            const u32 c = (u32)(w >> 36);
                            r.n = c ? count_of(c, lim - 1) : lim;  // 0: too common
                            r.counted = c > 12;
                            if (c == 2)
                                r.step = w & AN_M36;
                            else if (c)
                                r.more = lists + (w & AN_M36);
                        }
                        break;
                    }
                if (r.n <= 1) {  // nothing is rarer: the others need no look
                    r1 = r;
                    return;
                }
                least = std::min(least, r.n);
            }
            if (least > 12) {  // none is rare: the exact numbers, at the start of the lists, tell the best
                for (u32 i = 0; i < np; i++)
                    if (found[i].counted)
                        hint(found[i].more);
                for (u32 i = 0; i < np; i++)
                    if (found[i].counted)
                        found[i].n = found[i].more[0] | (u32)found[i].more[1] << 8;
            }
            for (u32 i = 0; i < np; i++) {
                const Run& r = found[i];
                if (r.n < r1.n) {
                    r2 = r1;
                    r1 = r;
                } else if (r.n < r2.n)
                    r2 = r;
            }
            if (r1.more)
                hint(r1.more);
            if (r2.more && r2.n != ~0u)
                hint(r2.more);
            if (r1.n <= g_params.anchor_few)
                return;
        }
    }
};

}  // namespace ilogs_search
