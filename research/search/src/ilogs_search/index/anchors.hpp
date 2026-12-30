// Anchor table (an.bin, ilogs_anchor): positions in the text chosen by content (minimizers: the smallest hash of every
// window of W strings of K bytes), by the hash of the K bytes there. A long pattern holds an anchor wherever it
// occurs, so its occurrences are among the positions of its rarest anchor, and are found by comparing the text there.
// Layout: header; directory of 2^b buckets (how many strings with several positions and with one come before each);
// the buckets, each in one piece; the lists. A bucket of S strings with several positions and O with one:
//   16-bit fingerprints (the hash bits below the bucket) of the S, then of the O, each sorted
//   S times 2 bytes: the number of positions (0: more than the limit)
//   S times 9 bytes: the first position (36 bits) and 36 bits more
//   O times 5 bytes: the position
// so a string with several takes 13 bytes, one with one 7, and a bucket starts at 13 and 7 times the directory's
// numbers. Repeated text makes most strings occur several times, and the positions of many of them differ by the same
// amounts: a list holds positions 1.. minus the first one, 5 bytes each, once for all strings that share it. The 36
// bits more are the place of the list, or the second position minus the first for a string with two.
#pragma once
#include <unistd.h>
#include "core/files.hpp"

namespace ilogs_search {

constexpr u64 AN_MAGIC = 0x3272686e61787366ULL;            // "fsxanhr2"
constexpr u64 AN_M36 = (1ULL << 36) - 1, AN_MOST = 65534;  // AN_MOST: the highest limit of positions per string
struct AnHeader {
    // nent: positions of all strings (at most lim + 1 each); units: 5-byte units of the lists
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
template <class F> static inline void an_each(const u8* p, u64 n, u32 K, u32 W, F f) {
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
static inline void an_select(const u8* p, u64 n, u32 K, u32 W, std::vector<u32>& out) {
    out.clear();
    an_each(p, n, K, W, [&](u64 at, u64) { out.push_back((u32)at); });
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
        if (header->magic != AN_MAGIC)
            throw std::runtime_error("an.bin of an older layout (build it again with ilogs_anchor): " + dir);
        buckets = (const AnBucket*)(file.p + sizeof(AnHeader));
        strings = (const u8*)(buckets + (1ULL << header->b) + 1);
        lists = strings + (13 * header->multi + 7 * header->single + 7) / 8 * 8;
    }
    explicit operator bool() const { return header; }
    // the shortest pattern that surely holds an anchor
    size_t min_length() const { return header->k + header->w - 1; }
    static inline u64 unit(const u8* p) {
        u64 v = 0;
        memcpy(&v, p, 5);
        return v;
    }
    // The positions of one anchor of a pattern, increasing; off: where the anchor starts in the pattern
    struct Run {
        u32 n = 0, off = 0;
        u64 first = 0, step = 0;   // step: the second position minus the first when there are two
        const u8* more = nullptr;  // positions 1.. minus the first (three or more)
        inline u64 at(u32 i) const { return !i ? first : more ? first + unit(more + 5 * (i - 1)) : first + step; }
    };
    // where fingerprint f stands among the n of a bucket (each occurs once), or n
    static inline u32 find(const u8* p, u32 n, uint16_t f) {
        const __m512i F = _mm512_set1_epi16((short)f);
        for (u32 i = 0; i < n; i += 32) {
            const u32 left = n - i;
            const __mmask32 in = left >= 32 ? ~0u : (1u << left) - 1;
            const u32 eq = _mm512_mask_cmpeq_epi16_mask(in, _mm512_maskz_loadu_epi16(in, p + 2 * i), F);
            if (eq)
                return i + (u32)__builtin_ctz(eq);
        }
        return n;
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
        an_select(q, A, K, (u32)header->w, sel);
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
                an_select(q + from, len, K, (u32)header->w, sel);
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
                p[np].fp = (u32)(h >> (48 - b)) & 0xFFFF;
                p[np].off = sel[x];
                hint(buckets + p[np].x);
                np++;
            }
            done += np;
            for (u32 i = 0; i < np; i++) {  // the whole bucket: about 150 bytes
                const AnBucket a = buckets[p[i].x], e = buckets[p[i].x + 1];
                p[i].nm = e.multi - a.multi;
                p[i].ns = e.single - a.single;
                p[i].at = strings + 13 * (u64)a.multi + 7 * (u64)a.single;
                const u32 len = 13 * p[i].nm + 7 * p[i].ns;
                if (len) {
                    hint(p[i].at);
                    for (u32 y = 64; y < std::min<u32>(len, 384); y += 64)
                        hint(p[i].at + y);
                    hint(p[i].at + std::min<u32>(len, 384) - 1);
                }
            }
            for (u32 i = 0; i < np; i++) {
                Run r;
                r.off = p[i].off;
                const u32 nm = p[i].nm, nb = nm + p[i].ns, y = nb ? find(p[i].at, nb, (uint16_t)p[i].fp) : 0;
                const u8* z = p[i].at + 2 * nb;
                if (y < nm) {
                    u64 v;
                    uint16_t c;
                    memcpy(&c, z + 2 * y, 2);
                    memcpy(&v, z + 2 * nm + 9 * y, 8);
                    const u64 w = v >> 36 | (u64)z[2 * nm + 9 * y + 8] << 28;
                    r.first = v & AN_M36;
                    r.n = c ? c : lim;  // 0: too common
                    if (c == 2)
                        r.step = w;
                    else if (c)
                        r.more = lists + 5 * w;
                } else if (y < nb) {
                    r.n = 1;
                    r.first = unit(z + 11 * nm + 5 * (y - nm));
                }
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
