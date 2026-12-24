// Which events hold which 3 bytes, in the order of events (grams.bin, optional): tells which events can meet all
// conditions on the text before any text is read. Events longer than PART + OVER bytes are cut into parts that share
// OVER bytes, so a string of at most OVER bytes lies in one part, and only that part has to be read to check it. Bytes
// are mapped to 64 classes (case is ignored, rare bytes share one), so there are 2^18 keys. Per key and zone of 4096
// parts (all parts of an event are in one zone; unused parts at the end of a zone):
//   up to 16 parts: u16 each | 16 counts (parts per 256) and one byte per part, padded to 2 | 512 bytes: a bitmap. The
//   size tells which (<= 32, < 512, 512).
// A key's zones: dense: u32 offsets[nz + 1]; else u32 offsets[zones + 1], u16 zone numbers (padded to 4 bytes). Offsets
// count 2 bytes from the end of this directory.
#pragma once
#include "index/shard.hpp"
namespace ilogs_search {
typedef uint32_t u32;
typedef uint16_t u16;
constexpr u64 GR_MAGIC = 0x326d617267736c69ULL;  // "ilsgram2"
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
        h = (const GrHeader*)r.p;
        if (h->magic != GR_MAGIC || h->ndocs != ndocs)
            throw std::runtime_error("bad " + dir + name);
        k = (const GrKey*)(h + 1);
        first = (const u32*)(r.p + h->first);
        starts = (const u64*)(r.p + h->start);
    }
    u64 zone_of(u64 d) const { return std::upper_bound(first, first + h->nz + 1, (u32)d) - first - 1; }
    struct Cur {
        const u32* o;
        const u16* z;
        const u8* d;
        u32 n, i, df;
    };  // one key, read from the last zone to the first: i zones are left (sparse)
    Cur cur(u32 key) const {
        const GrKey& x = k[key];
        Cur c;
        c.o = (const u32*)(r.p + x.at);
        c.df = x.df;
        if (x.zones == DENSE) {
            c.z = nullptr;
            c.n = c.i = 0;
            c.d = (const u8*)(c.o + h->nz + 1);
        } else {
            c.n = c.i = x.zones;
            c.z = (const u16*)(c.o + c.n + 1);
            c.d = (const u8*)(c.z + (c.n + 1) / 2 * 2);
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
                    c.i = (u32)(std::upper_bound(c.z, c.z + c.i, (u16)z) - c.z);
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
    static void ahead(const Cur& c, u64 z) {
        if (!c.z) {
            const u8* p = c.d + 2 * (u64)c.o[z];
            __builtin_prefetch(p);
            __builtin_prefetch(p + 64);
            __builtin_prefetch(p + 128);
        }
    }  // of a dense key
    static void set(const u8* p, u32 b, u64* m) {  // adds the parts in a container to the bitmap m
        if (b <= 32) {
            const u16* v = (const u16*)p;
            for (u32 i = 0; i < b / 2; i++)
                m[v[i] >> 6] |= 1ULL << (v[i] & 63);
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
        if (b <= 32) {
            const u16* v = (const u16*)p;
            for (u32 i = 0; i < b / 2; i++) {
                const u32 x = v[i] - u;
                if (x < n)
                    r |= 1ULL << x;
            }
            return r;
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
        if (n <= 16 || n * 4 <= b) {  // few parts: each is looked up
            u64 any = 0;
            if (b <= 32) {
                const __m512i v = _mm512_maskz_loadu_epi8((1ULL << b) - 1, p);
                const __mmask32 in = (__mmask32)((1ULL << (b / 2)) - 1);
                for (u32 i = 0; i < GW; i++)
                    for (u64 x = m[i]; x; x &= x - 1)
                        if (_mm512_mask_cmpeq_epi16_mask(in, v,
                                                         _mm512_set1_epi16((short)(64 * i + __builtin_ctzll(x)))))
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
            __builtin_prefetch(c[i].z ? (const void*)(c[i].z + c[i].n / 2) : (const void*)(c[i].o + zone));
        }
        for (u32 i = 0; i < k; i++) {
            p[i] = at(c[i], zone, b[i]);
            if (!b[i])
                return;
            __builtin_prefetch(p[i]);
            __builtin_prefetch(p[i] + 64);
            __builtin_prefetch(p[i] + 128);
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
