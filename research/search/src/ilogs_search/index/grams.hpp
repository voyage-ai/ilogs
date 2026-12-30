// Which events hold which 3 bytes, in the order of events (grams.bin, optional): tells which events can meet all
// conditions on the text before any text is read. Events longer than PART + OVER bytes are cut into parts that share
// OVER bytes, so a string of at most OVER bytes lies in one part, and only that part has to be read to check it. Bytes
// are mapped to 64 classes (case is ignored, rare bytes share one), so there are 2^18 keys. Per key and zone of 4096
// parts (all parts of an event are in one zone; unused parts at the end of a zone):
//   up to 16 parts: 12 bits each, the last one again when the size has room for more | 16 counts (parts per 256) and
//   one byte per part | the bitmap without its empty bytes: 512 bits, which bytes there are, then those bytes | 512
//   bytes: the bitmap. The size tells which: <= 24; a multiple of 4; not a multiple of 4; 512 (all are even)
// A key's zones: dense: u32 offsets[nz + 1]; else u32 offsets[zones + 1], u16 zone numbers (padded to 4 bytes; u32 if
// the segment has more than 2^16 zones). Offsets count 2 bytes from the end of this directory.
#pragma once
#include "index/shard.hpp"
namespace ilogs_search {
typedef uint32_t u32;
typedef uint16_t u16;
constexpr u64 GR_MAGIC = 0x336d617267736c69ULL;  // "ilsgram3"
constexpr u32 GKEYS = 1u << 18, GZ = 4096, GW = GZ / 64;
struct GrHeader {
    u64 magic, ndocs, nz, bytes, part, first, start, x;
};  // then GKEYS x GrKey, u32 first event of each zone (nz + 1, at byte first), a bitmap per zone of the parts that
    // start an event (at byte start), the keys' directories and data
struct GrKey {
    u64 at;
    u32 df;
    u32 zones;
};  // at: byte in the file; zones: listed ones, DENSE: all; df 0: no event has it
constexpr u32 DENSE = 0xFFFFFFFF;
#ifndef ILOGS_FEW_ZONES  // tests compile with 0, so that small segments have the wide numbers too
#define ILOGS_FEW_ZONES 65536
#endif
constexpr u32 OVER = 64;
// parts of an event with len bytes, and the bytes from one part to the next
static inline void gparts(u64 len, u64 part, u32& n, u64& step) {
    step = part;
    if (len <= part + OVER) {
        n = 1;
        return;
    }
    u64 k = (len - OVER + step - 1) / step;
    if (k > GZ) {
        step = (len - OVER + GZ - 1) / GZ;
        k = (len - OVER + step - 1) / step;
    }
    n = (u32)k;
}
struct GrMap {
    u8 c[256];
    constexpr GrMap() : c() {
        for (int i = 0; i < 256; i++)
            c[i] = 63;
        for (int i = 0; i < 26; i++)
            c['a' + i] = c['A' + i] = (u8)i;
        for (int i = 0; i < 10; i++)
            c['0' + i] = (u8)(26 + i);
        const char o[] = " \n\"\\/_-.:,()={}[]'<>;*|#$@+&";
        for (int i = 0; o[i]; i++)
            c[(u8)o[i]] = (u8)(36 + (i < 27 ? i : 26));
    }
};
inline constexpr GrMap GMAP;
static inline u32 gkey(const u8* p) {
    return (u32)GMAP.c[p[0]] << 12 | (u32)GMAP.c[p[1]] << 6 | GMAP.c[p[2]];
}
struct Grams {
    Region r;
    const GrHeader* h = nullptr;
    const GrKey* k = nullptr;
    const u32* first = nullptr;
    const u64* starts = nullptr;
    void open(const std::string& dir, bool ram, u64 ndocs, const char* name = "/grams.bin") {
        if (access((dir + name).c_str(), F_OK))
            return;
        r.open_file(dir + name, ram);
        h = (const GrHeader*)r.held(0, sizeof(GrHeader));
        if (h->magic != GR_MAGIC || h->ndocs != ndocs)
            throw std::runtime_error("bad " + dir + name);
        k = (const GrKey*)r.held(sizeof(GrHeader), GKEYS * sizeof(GrKey));
        first = (const u32*)r.held(h->first, (h->nz + 1) * 4);
        starts = (const u64*)r.held(h->start, h->nz * GW * 8);
    }
    u64 zone_of(u64 d) const { return std::upper_bound(first, first + h->nz + 1, (u32)d) - first - 1; }
    struct Numbers {  // of zones
        const u8* p;
        bool wide;
        explicit operator bool() const { return p; }
        static u64 bytes(u64 n, bool wide) { return wide ? 4 * n : (n + 1) / 2 * 4; }
        u32 operator[](u32 i) const { return wide ? ((const u32*)p)[i] : ((const u16*)p)[i]; }
        const void* at(u64 i) const { return p + (i << (1 + wide)); }
        // the first of the numbers [0, n) above z
        u32 after(u32 n, u64 z) const {
            return (u32)(wide ? std::upper_bound((const u32*)p, (const u32*)p + n, (u32)z) - (const u32*)p
                              : std::upper_bound((const u16*)p, (const u16*)p + n, (u16)z) - (const u16*)p);
        }
    };
    static bool wide(u64 nz) { return nz > ILOGS_FEW_ZONES; }
    struct Cur {
        const u32* o;
        Numbers z;
        const u8* d;
        u32 n, i, df;
    };  // one key, read from the last zone to the first: i zones are left (sparse)
    Cur cur(u32 key) const {
        const GrKey& x = k[key];
        Cur c;
        c.o = (const u32*)(r.p + x.at);
        c.df = x.df;
        if (x.zones == DENSE) {
            c.z = {nullptr, false};
            c.n = c.i = 0;
            c.d = (const u8*)(c.o + h->nz + 1);
        } else {
            c.n = c.i = x.zones;
            c.z = {(const u8*)(c.o + c.n + 1), wide(h->nz)};
            c.d = c.z.p + Numbers::bytes(c.n, c.z.wide);
        }
        return c;
    }
    // the container of zone z, or 0 bytes. Sparse keys: any order works, descending is fast
    static const u8* at(Cur& c, u64 z, u32& bytes) {
        u32 i;
        if (!c.z)
            i = (u32)z;
        else {
            if (c.i < c.n && c.z[c.i] <= z)
                c.i = c.n;
            u32 t = 0;
            while (c.i && c.z[c.i - 1] > z) {
                if (++t > 8) {
                    c.i = c.z.after(c.i, z);
                    break;
                }
                c.i--;
            }
            if (!c.i || c.z[c.i - 1] != z) {
                bytes = 0;
                return nullptr;
            }
            i = c.i - 1;
        }
        bytes = (c.o[i + 1] - c.o[i]) * 2;
        return c.d + 2 * (u64)c.o[i];
    }
    // on a disk: where the directory of a key has zone z, or about there
    void ask(const Cur& c, u64 z) const {
        const u64 i = c.z ? z * c.n / h->nz : z;
        hint(c.o + i);
        if (c.z)
            hint(c.z.at(i));
    }
    // then the container that `at` gives (c: a copy, as `at` moves it)
    static void ask_data(Cur c, u64 z) {
        u32 b;
        const u8* const p = at(c, z, b);
        hint_pages(p, b);
    }
    static void ahead(const Cur& c, u64 z) {
        if (!c.z) {
            const u8* p = c.d + 2 * (u64)c.o[z];
            hint(p);
            hint(p + 64);
            hint(p + 128);
        }
    }  // of a dense key
    enum Form { FEW, COUNTS, BYTES, ALL };
    static constexpr u32 FEW_BYTES = 24;  // 16 parts of 12 bits
    static Form form(u32 b) { return b <= FEW_BYTES ? FEW : b == 512 ? ALL : b & 3 ? BYTES : COUNTS; }
    // the parts of a container of the form FEW as 16-bit numbers; returns how many
    static u32 few(const u8* p, u32 b, __m256i& v) {
        alignas(32) static const auto X = [] {
            std::array<u8, 32> a;
            for (int i = 0; i < 16; i++) {
                a[2 * i] = (u8)(i * 12 >> 3);
                a[2 * i + 1] = (u8)((i * 12 >> 3) + 1);
            }
            return a;
        }();
        v = _mm256_permutexvar_epi8(_mm256_load_si256((const __m256i*)X.data()),
                                    _mm256_maskz_loadu_epi8((1u << b) - 1, p));
        v = _mm256_and_si256(_mm256_mask_srli_epi16(v, 0xAAAA, v, 4), _mm256_set1_epi16(4095));
        return b * 2 / 3;
    }
    // f(i, x): words 8i .. 8i + 7 of the bitmap of a container of the form BYTES. The file has 64 bytes after the last
    // container, which may be read
    template <class F> static void spread(const u8* p, F f) {
        const u8* q = p + 64;
        for (u32 i = 0; i < 8; i++) {
            u64 k;
            memcpy(&k, p + 8 * i, 8);
            f(i, _mm512_maskz_expand_epi8(k, _mm512_loadu_si512(q)));
            q += __builtin_popcountll(k);
        }
    }
    static void set(const u8* p, u32 b, u64* m) {  // adds the parts in a container to the bitmap m
        if (b <= FEW_BYTES) {
            alignas(32) u16 v[16];
            __m256i x;
            const u32 n = few(p, b, x);
            _mm256_store_si256((__m256i*)v, x);
            for (u32 i = 0; i < n; i++)
                m[v[i] >> 6] |= 1ULL << (v[i] & 63);
        } else if (form(b) == BYTES) {
            spread(p, [&](u32 i, __m512i x) {
                _mm512_storeu_si512(m + 8 * i, _mm512_or_si512(x, _mm512_loadu_si512(m + 8 * i)));
            });
        } else if (b == 512) {
            const u64* v = (const u64*)p;
            for (u32 i = 0; i < GW; i++)
                m[i] |= v[i];
        } else {
            const u8* q = p + 16;
            for (int g = 0; g < 16; g++) {
                u64* w = m + 4 * g;
                for (u32 n = p[g]; n; n--, q++)
                    w[*q >> 6] |= 1ULL << (*q & 63);
            }
        }
    }
    // which of the parts u .. u + n - 1 (at most 64) are in a container
    static u64 some(const u8* p, u32 b, u32 u, u32 n) {
        const u64 all = n >= 64 ? ~0ULL : (1ULL << n) - 1;
        if (b == 512) {
            const u64* v = (const u64*)p;
            const u32 k = u & 63;
            u64 x = v[u >> 6] >> k;
            if (k && (u >> 6) + 1 < GW)
                x |= v[(u >> 6) + 1] << (64 - k);
            return x & all;
        }
        u64 r = 0;
        if (b <= FEW_BYTES) {
            alignas(32) u16 v[16];
            __m256i y;
            const u32 k = few(p, b, y);
            _mm256_store_si256((__m256i*)v, y);
            for (u32 i = 0; i < k; i++) {
                const u32 x = v[i] - u;
                if (x < n)
                    r |= 1ULL << x;
            }
            return r;
        }
        if (form(b) == BYTES) {
            for (u32 i = u >> 3; i <= (u + n - 1) >> 3; i++) {  // up to 9 bytes of the bitmap
                u64 k[8];
                memcpy(k, p, 64);
                if (!(k[i >> 6] >> (i & 63) & 1))
                    continue;
                u32 at = 64 + __builtin_popcountll(k[i >> 6] & ((1ULL << (i & 63)) - 1));
                for (u32 j = 0; j < i >> 6; j++)
                    at += __builtin_popcountll(k[j]);
                const int d = (int)(8 * i) - (int)u;
                r |= d >= 0 ? (u64)p[at] << d : (u64)p[at] >> -d;
            }
            return r & all;
        }
        u32 at = 16, g = 0;
        for (; g < u >> 8; g++)
            at += p[g];
        for (const u32 e = (u + n - 1) >> 8; g <= e; at += p[g++]) {
            const int d = (int)(g << 8) - (int)u;
            const u32 lo = d < 0 ? -d : 0, hi = std::min<u32>(255, u + n - 1 - (g << 8));
            const __m512i L = _mm512_set1_epi8((char)lo), H = _mm512_set1_epi8((char)hi);
            for (u32 j = 0; j < p[g]; j += 64) {
                const u32 left = p[g] - j;
                const __mmask64 k = left >= 64 ? ~0ULL : (1ULL << left) - 1;
                const __m512i V = _mm512_maskz_loadu_epi8(k, p + at + j);
                for (u64 q = _mm512_mask_cmpge_epu8_mask(_mm512_mask_cmple_epu8_mask(k, V, H), V, L); q; q &= q - 1)
                    r |= 1ULL << (p[at + j + __builtin_ctzll(q)] + d);
            }
        }
        return r;
    }
    static bool cut(const u8* p, u32 b, u64* m) {  // keeps in m only the parts in a container; false: none left
        if (b == 512) {
            u64 any = 0;
            const u64* v = (const u64*)p;
            for (u32 i = 0; i < GW; i++)
                any |= m[i] &= v[i];
            return any;
        }
        u32 n = 0;
        for (u32 i = 0; i < GW; i++)
            n += __builtin_popcountll(m[i]);
        if ((n <= 16 || n * 4 <= b) && form(b) != BYTES) {  // few parts: each is looked up
            u64 any = 0;
            if (b <= FEW_BYTES) {
                __m256i v;
                const __mmask16 in = (__mmask16)((1u << few(p, b, v)) - 1);
                for (u32 i = 0; i < GW; i++)
                    for (u64 x = m[i]; x; x &= x - 1)
                        if (_mm256_mask_cmpeq_epi16_mask(in, v,
                                                         _mm256_set1_epi16((short)(64 * i + __builtin_ctzll(x)))))
                            any = 1;
                        else
                            m[i] &= ~(x & -x);
                return any;
            }
            u32 at = 16, g = 0;
            for (u32 i = 0; i < GW; i++)
                for (u64 x = m[i]; x; x &= x - 1) {
                    const u32 v = 64 * i + __builtin_ctzll(x);
                    while (g < v >> 8)
                        at += p[g++];
                    const __m512i V = _mm512_set1_epi8((char)v);
                    bool in = false;
                    for (u32 j = 0; j < p[g] && !in; j += 64) {
                        const u32 left = p[g] - j;
                        const __mmask64 k = left >= 64 ? ~0ULL : (1ULL << left) - 1;
                        in = _mm512_mask_cmpeq_epi8_mask(k, _mm512_maskz_loadu_epi8(k, p + at + j), V);
                    }
                    if (in)
                        any = 1;
                    else
                        m[i] &= ~(x & -x);
                }
            return any;
        }
        u64 t[GW] = {};
        set(p, b, t);
        u64 any = 0;
        for (u32 i = 0; i < GW; i++)
            any |= m[i] &= t[i];
        return any;
    }
    // Shard::narrow: at most OVER bytes of q lie in one part, which has all their keys; the last part goes to the end
    // of the event
    static void places(const Grams& G, const u8* q, size_t m, u64 d, u64 len, std::vector<std::pair<u64, u64>>& o) {
        o.clear();
        if (len < m)
            return;
        u32 n;
        u64 step;
        gparts(len, G.h->part, n, step);
        const size_t w = std::min<size_t>(m, 512);
        size_t r = 0;
        for (size_t i = 0; i + 3 <= w; i++)
            if (G.k[gkey(q + i)].df < G.k[gkey(q + r)].df)
                r = i;
        const size_t a = m <= OVER ? 0 : std::min(r > OVER / 2 ? r - OVER / 2 : 0, m - OVER),
                     z = std::min<size_t>(m, a + OVER);
        std::pair<u32, u32> v[OVER];
        u32 k = 0;
        for (size_t i = a; i + 3 <= z; i++) {
            const u32 g = gkey(q + i);
            v[k++] = {G.k[g].df, g};
        }
        std::sort(v, v + k);
        k = (u32)(std::unique(v, v + k) - v);
        k = std::min(k, 5u);
        if (!v[0].first)
            return;
        const u64 zone = G.zone_of(d);
        const u64* st = G.starts + zone * GW;
        u32 u;
        {
            u64 i = d - G.first[zone];
            u32 x = 0;
            for (u32 c; i >= (c = __builtin_popcountll(st[x])); x++)
                i -= c;
            u = 64 * x + __builtin_ctzll(_pdep_u64(1ULL << i, st[x]));
        }
        Cur c[5];
        const u8* p[5];
        u32 b[5];
        for (u32 i = 0; i < k; i++) {
            c[i] = G.cur(v[i].second);
            hint(c[i].z ? c[i].z.at(c[i].n / 2) : (const void*)(c[i].o + zone));
        }
        for (u32 i = 0; i < k; i++) {
            p[i] = at(c[i], zone, b[i]);
            if (!b[i])
                return;
            hint(p[i]);
            hint(p[i] + 64);
            hint(p[i] + 128);
        }
        for (u32 s = 0; s < n; s += 64) {
            const u32 y = std::min(64u, n - s);
            u64 x = y == 64 ? ~0ULL : (1ULL << y) - 1;
            for (u32 i = 0; i < k && x; i++)
                x &= some(p[i], b[i], u + s, y);
            for (; x; x &= x - 1) {
                const u32 j = s + __builtin_ctzll(x);
                const u64 g = j * step, lo = g > a ? g - a : 0,
                          hi = j + 1 == n ? len - m + 1 : std::min(len - m + 1, g + step > a ? g + step - a : 0);
                if (lo >= hi)
                    continue;
                if (!o.empty() && o.back().second == lo)
                    o.back().second = hi;
                else
                    o.push_back({lo, hi});
            }
        }
    }
};
}  // namespace ilogs_search
