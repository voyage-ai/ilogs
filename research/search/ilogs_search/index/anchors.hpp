// Anchor table (an.bin, ilogs_anchor): positions in the text chosen by content (minimizers: the smallest hash of every
// window of W strings of K bytes), by the hash of the K bytes there. A long pattern holds an anchor wherever it
// occurs, so its occurrences are among the entries of its rarest anchor, and are found by comparing the text there.
// Layout: header, directory of 2^b buckets, all 16-bit fingerprints (the hash bits below the bucket), all 5-byte
// positions; entries with one fingerprint are sorted by position.
#pragma once
#include <unistd.h>
#include "core/files.hpp"

namespace ilogs_search {

constexpr u64 AN_MAGIC = 0x3172686e61787366ULL;  // "fsxanhr1"
struct AnHeader {
    u64 magic = AN_MAGIC, k = 0, w = 0, b = 0, nent = 0, lim = 0, all = 0, pad = 0;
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
static inline u64 an_key(const u8* p, u32 K) {
    u64 h = an_hash(p, K) * 0x9E3779B97F4A7C15ULL;
    h ^= h >> 32;
    h *= 0xD6E8FEB86659FD93ULL;
    return h ^ h >> 29;
}  // place in the table
// offsets of the anchors of p[0, n), increasing: the leftmost smallest hash of every window of W strings of K bytes
static inline void an_select(const u8* p, u64 n, u32 K, u32 W, std::vector<u32>& out) {
    out.clear();
    if (n < K + W - 1)
        return;
    const u64 ns = n - K + 1;
    u64 h[512], best = ~0ULL, bi = 0;
    bool have = false;  // h: ring of the last W hashes
    for (u64 i = 0; i < ns; i++) {
        const u64 x = an_hash(p + i, K);
        h[i % 512] = x;
        if (!have || x < best) {
            best = x;
            bi = i;
            have = true;
        } else if (bi + W <= i) {
            best = ~0ULL;
            bi = i - W + 1;
            for (u64 j = i - W + 1; j <= i; j++)
                if (h[j % 512] < best) {
                    best = h[j % 512];
                    bi = j;
                }
        }
        if (i + 1 >= W && (out.empty() || out.back() != bi))
            out.push_back((u32)bi);
    }
}

struct Anchors {
    Region file;
    const AnHeader* header = nullptr;
    const u32* buckets = nullptr;
    const uint16_t* fingerprints = nullptr;
    const u8* positions = nullptr;

    void open(const std::string& dir, bool ram) {
        if (access((dir + "/an.bin").c_str(), F_OK) != 0 || !g_params.anchors)
            return;
        file.open_file(dir + "/an.bin", ram);
        header = (const AnHeader*)file.p;
        if (header->magic != AN_MAGIC)
            throw std::runtime_error("bad an.bin " + dir);
        buckets = (const u32*)(file.p + sizeof(AnHeader));
        fingerprints = (const uint16_t*)(buckets + (1ULL << header->b) + 2);
        positions = (const u8*)(fingerprints + (header->nent + 3) / 4 * 4);
    }
    explicit operator bool() const { return header; }
    // the shortest pattern that surely holds an anchor
    size_t min_length() const { return header->k + header->w - 1; }
    inline u64 position(u64 entry) const {
        u64 v = 0;
        memcpy(&v, positions + 5 * entry, 5);
        return v;
    }
    // The entries of one anchor of a pattern: n entries from number y0 on; off: where the anchor starts in the pattern
    struct Run {
        u64 y0 = 0;
        u32 n = 0, off = 0;
    };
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
                u64 a, e, g;
                u32 fp, off;
            } p[G];
            u32 np = 0;
            const u32 st = std::max<u32>(1, na / G);
            for (u32 x = round; x < na && np < G; x += st) {
                const u64 h = an_key(q + sel[x], K);
                p[np].a = h >> (64 - b);
                p[np].fp = (u32)(h >> (48 - b)) & 0xFFFF;
                p[np].off = sel[x];
                hint(buckets + p[np].a);
                np++;
            }
            done += np;
            for (u32 i = 0; i < np; i++) {
                const u64 x = p[i].a;
                p[i].a = buckets[x];
                p[i].e = buckets[x + 1];
                p[i].g = p[i].a + ((p[i].e - p[i].a) * p[i].fp >> 16);
                if (p[i].e > p[i].a) {
                    hint(fingerprints + p[i].g);
                    __builtin_prefetch(positions + 5 * p[i].g);
                }
            }
            for (u32 i = 0; i < np; i++) {
                Run r;
                r.off = p[i].off;
                const u64 a = p[i].a, e = p[i].e, g = p[i].g;
                const uint16_t f = (uint16_t)p[i].fp;
                if (e > a) {
                    if (fingerprints[g] == f &&
                        ((e - g > lim && fingerprints[g + lim] == f) || (g - a >= lim && fingerprints[g - lim] == f))) {
                        r.y0 = g;
                        r.n = lim;
                    } else {
                        u64 lo = a, hi = e;
                        if (fingerprints[g] < f) {
                            lo = g + 1;
                            for (u64 s = 1; g + s < e; s <<= 1) {
                                if (fingerprints[g + s] >= f) {
                                    hi = g + s;
                                    break;
                                }
                                lo = g + s + 1;
                            }
                        } else {
                            hi = g;
                            for (u64 s = 1; g >= a + s; s <<= 1) {
                                if (fingerprints[g - s] < f) {
                                    lo = g - s + 1;
                                    break;
                                }
                                hi = g - s;
                            }
                        }
                        while (lo < hi) {
                            const u64 md = lo + (hi - lo) / 2;
                            if (fingerprints[md] < f)
                                lo = md + 1;
                            else
                                hi = md;
                        }
                        u64 z = lo;
                        const u64 zm = std::min<u64>(e, lo + lim);  // end of the run, 32 fingerprints at a time
                        const __m512i F = _mm512_set1_epi16((short)f);
                        while (z < zm) {
                            const u64 left = zm - z;
                            const __mmask32 in = left >= 32 ? ~0u : (1u << left) - 1;
                            const u32 ne =
                                ~_mm512_mask_cmpeq_epi16_mask(in, _mm512_maskz_loadu_epi16(in, fingerprints + z), F);
                            if (ne) {
                                z += (u64)__builtin_ctz(ne);
                                break;
                            }
                            z += 32;
                        }
                        z = std::min(z, zm);
                        r.y0 = lo;
                        r.n = (u32)(z - lo);
                    }
                }
                if (r.n < r1.n) {
                    r2 = r1;
                    r1 = r;
                } else if (r.n < r2.n)
                    r2 = r;
            }
            if (r1.n <= g_params.anchor_few)
                return;
        }
    }
};

}  // namespace ilogs_search
