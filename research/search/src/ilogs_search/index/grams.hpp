// Which events hold which 3 bytes, in the order of events (grams.bin, optional): tells which events can meet all
// conditions on the text before any text is read. Events longer than PART + OVER bytes are cut into parts that share
// OVER bytes, so a string of at most OVER bytes lies in one part, and only that part has to be read to check it. Bytes
// are mapped to 64 classes (case is ignored, rare bytes share one), so there are 2^18 keys. Per key and zone of 4096
// parts (all parts of an event are in one zone; unused parts at the end of a zone):
//   FEW, up to 16 parts: 12 bits each, the last one again when the size has room for more | WORDS: 64 bits, which
//   words of the bitmap there are, then 7 bits per part as in WordPlaces | BYTES: the bitmap without its empty bytes:
//   512 bits, which bytes there are, but those too without their empty bytes, after 64 bits, which of them there are;
//   then the bytes of the bitmap | PLACES: 64 and 512 bits as before, then 4 bits per part as in BytePlaces | ALL: the
//   bitmap, 512 bytes. All sizes are even. INLINE: a singleton in a directory entry, decoded as FEW.
// Ordinary large segments (h.x != 0 in grams.bin): a GrAlias per zone at h.x maps logical part numbers to
// physical positions. A list and its directory use physical positions. The df counts logical occurrences,
// including multiple copies of the same part. best.bin keeps its own rank layout and never uses this map.
// A key's zones: dense: all nz; else those with a list, whose numbers follow the places (u16, padded to 4 bytes; u32 if
// the segment has more than 2^16 zones). With GrRanks::FLAG in the count this array is a rank dictionary instead.
// The places of the lists: 64 bytes for PER zones (GrPlaces). They count 2 bytes
// from the end of this directory.
#pragma once
#include "index/places.hpp"
#include "index/shard.hpp"
namespace ilogs_search {
typedef uint32_t u32;
typedef uint16_t u16;
// best.bin only. The first GR_FINE_RANKS events per classifier use GR_FINE_BYTES
// parts. The next ranks use GR_MID_BYTES, then the header supplies the
// width. Only whole events of equal bytes and width can share a slot.
constexpr u64 GR_RANKED = 0x38726d617267736cULL;  // "lsgramr8"
constexpr u64 GR_FINE_RANKS = 8192, GR_FINE_BYTES = 4096;
constexpr u64 GR_MID_RANKS = 32768, GR_MID_BYTES = 16384;
inline u64 ranked_part(u64 rank, u64 tail) {
    return rank < GR_FINE_RANKS ? GR_FINE_BYTES : rank < GR_MID_RANKS ? GR_MID_BYTES : tail;
}
constexpr u64 GR_MAGIC = 0x396d617267736c69ULL;     // "ilsgram9"
constexpr u64 GR_FEW_KEYS = 0x73346d617267736cULL;  // "lsgram4s": of a small segment, only the keys that occur
constexpr u32 GKEYS = 1u << 18, GZ = 4096, GW = GZ / 64;
struct GrHeader {
    u64 magic, ndocs, nz, bytes, part, first, start, x;
};  // then the table of keys (GrKeys), u32 first event of each zone (nz + 1, at byte first), a bitmap per zone of the
    // parts that start an event (at byte start), the keys' directories and data
struct GrKey {
    u64 at;
    u32 df;
    u32 zones;
};  // at: byte in the file; zones: listed ones, DENSE: all; df 0: no event has it
constexpr u32 DENSE = 0xFFFFFFFF;
// The table of keys: GKEYS x GrKey. That is 4 MB, more than the text of a small segment, which has instead a line for
// PER keys that follow each other, with a bit for each that occurs, and then a GrKey for each of those, in order
struct GrKeys {
    struct Line {
        static constexpr u32 PER = 480, LINES = (GKEYS + PER - 1) / PER;
        u32 before;  // keys that occur in the lines before
        u32 has[PER / 32];
    };
    const GrKey* k = nullptr;
    const Line* lines = nullptr;  // null: all keys are in k
    GrKey operator[](u32 key) const {
        if (!lines)
            return k[key];
        const Line& l = lines[key / Line::PER];
        const u32 i = key % Line::PER, bits = l.has[i / 32], bit = 1u << i % 32;
        if (!(bits & bit))
            return {0, 0, 0};
        u32 at = l.before + __builtin_popcount(bits & (bit - 1));
        for (u32 j = 0; j < i / 32; j++)
            at += __builtin_popcount(l.has[j]);
        return k[at];
    }
};
static_assert(sizeof(GrKeys::Line) == 64);
// where the lists of PER zones that follow each other are: 13 bits: from `base` on, 3 bits: the form. The last one is
// the end of the others
struct GrPlaces {
    static constexpr u32 PER = 29, FORM = 13, AT = (1u << FORM) - 1;
    u32 base;
    u16 at[PER + 1];
    static u64 lines(u64 zones) { return (zones + PER - 1) / PER; }
};
static_assert(sizeof(GrPlaces) == 64 && GrPlaces::PER * 256 <= GrPlaces::AT);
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
// One descriptor covers 192 consecutive zones. The high byte of jump
// marks a descriptor touched by the builder. The remaining three bytes
// count entries from base to each of the three 64-zone words.
struct GrRanks {
    static constexpr u32 FLAG = 1u << 31, PER = 192;
    u32 base, jump, words[6];
    static u64 bytes(u64 n) { return ((n + PER - 1) / PER) * sizeof(GrRanks); }
    u64 word(u32 i) const {
        u64 x;
        memcpy(&x, words + 2 * i, 8);
        return x;
    }
    void set(u32 z, u32 i) {
        if (!jump) {
            jump = 1u << 24;
            base = i;
        }
        const u32 w = (z / 64) % 3;
        if (!word(w))
            jump |= (i - base) << (8 * w);
        words[(z / 32) % 6] |= 1u << (z & 31);
    }
    bool find(u32 z, u32& i) const {
        const u32 w = (z / 64) % 3;
        const u64 bits = word(w);
        const u64 bit = 1ull << (z & 63);
        if (!(bits & bit))
            return false;
        const u64 at = (u64)base + ((jump >> (8 * w)) & 255) + __builtin_popcountll(bits & (bit - 1));
        if (at >= FLAG)
            throw std::runtime_error("bad gram rank");
        i = (u32)at;
        return true;
    }
};
static_assert(sizeof(GrRanks) == 32 && alignof(GrRanks) == 4);
// A row of 64 logical parts is restored by selecting the byte of each
// physical part, then testing its own bit within this byte. Four pairs
// of registers suffice for 4096 physical parts. Most zones use one pair.
struct GrAlias {
    struct Block {
        u8 byte[64], bit[64];
    };
    struct Header {
        u32 parts;
        u32 reserved[15];
    };
    Header head;
    u64 high[64];
    Block b[64];
    void set(u32 i, u32 x) {
        b[i >> 6].byte[i & 63] = (u8)(x >> 3);
        b[i >> 6].bit[i & 63] = (u8)(1u << (x & 7));
        high[i >> 6] |= (u64)(x >= 2048) << (i & 63);
    }
    u32 get(u32 i) const {
        const u32 bit = b[i >> 6].bit[i & 63];
        if (!bit)
            return GZ;
        const u32 x = 2048 * ((high[i >> 6] >> (i & 63)) & 1) + 8 * b[i >> 6].byte[i & 63] + __builtin_ctz(bit);
        if ((bit & (bit - 1)) || x >= head.parts)
            throw std::runtime_error("bad gram part");
        return x;
    }
    template <unsigned K> bool restore(const u64* bits, u64* lim) const {
        const auto a0 = _mm512_loadu_si512(bits), a1 = _mm512_loadu_si512(bits + 8);
        __m512i b0, b1, c0, c1, d0, d1;
        if constexpr (K >= 2) {
            b0 = _mm512_loadu_si512(bits + 16);
            b1 = _mm512_loadu_si512(bits + 24);
        }
        if constexpr (K >= 3) {
            c0 = _mm512_loadu_si512(bits + 32);
            c1 = _mm512_loadu_si512(bits + 40);
            d0 = _mm512_loadu_si512(bits + 48);
            d1 = _mm512_loadu_si512(bits + 56);
        }
        u64 any = 0;
        for (u32 i = 0; i < GW; ++i) {
            if (!lim[i])
                continue;
            const auto x = _mm512_loadu_si512(b[i].byte);
            const auto m = _mm512_loadu_si512(b[i].bit);
            auto y = _mm512_permutex2var_epi8(a0, x, a1);
            if constexpr (K >= 2) {
                const auto hi = _mm512_permutex2var_epi8(b0, x, b1);
                y = _mm512_mask_blend_epi8(_mm512_movepi8_mask(x), y, hi);
            }
            if constexpr (K >= 3) {
                const auto lo = _mm512_permutex2var_epi8(c0, x, c1);
                const auto hi = _mm512_permutex2var_epi8(d0, x, d1);
                y = _mm512_mask_blend_epi8(high[i], y, _mm512_mask_blend_epi8(_mm512_movepi8_mask(x), lo, hi));
            }
            any |= lim[i] &= _mm512_test_epi8_mask(y, m);
        }
        return any;
    }
    bool run(const u64* bits, u64* lim) const {
        if (head.parts <= 1024)
            return restore<1>(bits, lim);
        return head.parts <= 2048 ? restore<2>(bits, lim) : restore<4>(bits, lim);
    }
};
static_assert(sizeof(GrAlias) == 64 + 512 + 8192);
struct Grams {
    Region r;
    const GrHeader* h = nullptr;
    GrKeys k;
    const u32* first = nullptr;
    const u64* starts = nullptr;
    // Physical part ids are private to one zone. A shared id denotes
    // byte-identical parts. Restore the original logical ordinals before
    // evaluating any filter, phrase boundary, exclusion or score.
    const GrAlias* alias = nullptr;
    // Mapped indexes keep the alias table in the file. Ask for and
    // verify every page of a zone before reading any selected slot.
    const GrAlias& mapping(u64 z) const {
        if (z >= h->nz)
            throw std::runtime_error("bad gram zone");
        const auto* a = alias + z;
        if (__builtin_expect(r.on_disk, 0)) {
            hint_pages(a, sizeof *a);
            const u8* p = (const u8*)a;
            for (u32 i = 0; i < sizeof *a; i += 4096)
                also_read(p + i);
            if (((uintptr_t)a & 4095) > 4096 - sizeof(*a) % 4096)
                also_read(p + sizeof(*a) - 1);
        }
        if (!a->head.parts || a->head.parts > GZ)
            throw std::runtime_error("bad gram alias width");
        return *a;
    }
    u32 physical(u64 z, u32 u) const { return alias ? mapping(z).get(u) : u; }
    bool logical(u64 z, const u64* bits, u64* lim) const { return mapping(z).run(bits, lim); }
    u64 event_some(const u8* p, u32 b, u64 z, u32 u, u32 n) const {
        if (!alias)
            return some(p, b, u, n);
        // end() for the last event of a zone may include unoccupied
        // logical slots. They have no corresponding physical part.
        const auto& map = mapping(z);
        while (n && map.get(u + n - 1) == GZ)
            --n;
        if (!n)
            return 0;
        const u32 first = map.get(u);
        if (first + n > map.head.parts)
            throw std::runtime_error("bad gram event range");
        return some(p, b, first, n);
    }
    void open(const std::string& dir, bool ram, u64 ndocs, const char* name = "/grams.bin") {
        if (access((dir + name).c_str(), F_OK))
            return;
        r.open_file(dir + name, ram);
        if (r.n < sizeof(GrHeader))
            throw std::runtime_error(Region::unfit(dir + name));
        h = (const GrHeader*)r.held(0, sizeof(GrHeader));
        const bool ranked = h->magic == GR_RANKED && h->x && !strcmp(name, "/best.bin") && h->part >= GR_FINE_BYTES;
        if ((h->magic != GR_MAGIC && h->magic != GR_FEW_KEYS && !ranked) || h->ndocs != ndocs)
            throw std::runtime_error(Region::unfit(dir + name));
        if (h->magic == GR_MAGIC && !strcmp(name, "/grams.bin")) {
            // The ordinary large layout ends in exactly one alias map per
            // zone and 64 bytes of padding. Bound nz before multiplication.
            if (!h->part || h->bytes != r.n || h->nz >= GrRanks::FLAG || h->nz > ndocs ||
                h->first != sizeof(GrHeader) + GKEYS * sizeof(GrKey) ||
                h->start != h->first + (((h->nz + 1) * 4 + 63) & ~63ULL) || h->x < h->start + h->nz * GW * 8 ||
                (h->x & 63) || h->x > r.n || r.n - h->x != h->nz * sizeof(GrAlias) + 64)
                throw std::runtime_error(Region::unfit(dir + name));
            alias = (const GrAlias*)(r.p + h->x);
        }
        u64 at = sizeof(GrHeader), n = GKEYS;
        if (h->magic == GR_FEW_KEYS) {
            constexpr u32 LINES = GrKeys::Line::LINES;
            k.lines = (const GrKeys::Line*)r.held(at, LINES * sizeof(GrKeys::Line));
            at += LINES * sizeof(GrKeys::Line);
            n = k.lines[LINES - 1].before;
            for (u32 x : k.lines[LINES - 1].has)
                n += __builtin_popcount(x);
        }
        k.k = (const GrKey*)r.held(at, n * sizeof(GrKey));
        first = (const u32*)r.held(h->first, (h->nz + 1) * 4);
        starts = (const u64*)r.held(h->start, h->nz * GW * 8);
    }
    u64 zone_of(u64 d) const { return std::upper_bound(first, first + h->nz + 1, (u32)d) - first - 1; }
    struct Numbers {  // of zones
        const u8* p;
        bool wide, ranked = false;
        explicit operator bool() const { return p; }
        static u64 bytes(u64 n, bool wide) { return wide ? 4 * n : (n + 1) / 2 * 4; }
        u32 operator[](u32 i) const { return wide ? ((const u32*)p)[i] : ((const u16*)p)[i]; }
        const void* at(u64 i) const {
            return ranked ? (const void*)((const GrRanks*)p + i / GrRanks::PER) : (const void*)(p + (i << (1 + wide)));
        }
        // the first of the numbers [0, n) above z
        u32 after(u32 n, u64 z) const {
            return (u32)(wide ? std::upper_bound((const u32*)p, (const u32*)p + n, (u32)z) - (const u32*)p
                              : std::upper_bound((const u16*)p, (const u16*)p + n, (u16)z) - (const u16*)p);
        }
    };
    static bool wide(u64 nz) { return nz > ILOGS_FEW_ZONES; }
    struct Cur {
        const GrPlaces* o;
        Numbers z;
        const u8* d;
        u32 n, i, df, units = ~0u;
    };  // one key, read from the last zone to the first: i zones are left (sparse)
    Cur cur(u32 key) const {
        const GrKey x = k[key];
        Cur c;
        if (alias) {
            const u64 next = key + 1 < GKEYS ? k[key + 1].at : h->x;
            const bool dense = x.zones == DENSE;
            const u32 count = dense ? (u32)h->nz : x.zones & ~GrRanks::FLAG;
            const u64 ids = dense                       ? 0
                            : (x.zones & GrRanks::FLAG) ? GrRanks::bytes(h->nz)
                                                        : Numbers::bytes(count, wide(h->nz));
            const u64 prefix = GrPlaces::lines(count) * sizeof(GrPlaces) + ids;
            if (count > h->nz || x.at < h->start + h->nz * GW * 8 || (x.at & 3) || x.at > next || next > h->x ||
                prefix > next - x.at)
                throw std::runtime_error("bad gram directory");
            c.units = (u32)std::min<u64>((next - x.at - prefix) / 2, ~0u);
        }
        c.o = (const GrPlaces*)(r.p + x.at);
        c.df = x.df;
        if (x.zones == DENSE) {
            c.z = {nullptr, false};
            c.n = c.i = 0;
            c.d = (const u8*)(c.o + GrPlaces::lines(h->nz));
        } else {
            c.n = c.i = x.zones & ~GrRanks::FLAG;
            c.z = {(const u8*)(c.o + GrPlaces::lines(c.n)), wide(h->nz), bool(x.zones & GrRanks::FLAG)};
            c.d = c.z.p + (c.z.ranked ? GrRanks::bytes(h->nz) : Numbers::bytes(c.n, c.z.wide));
        }
        return c;
    }
    enum Form { FEW, WORDS, BYTES, PLACES, ALL, INLINE };
    static Form form(u32 b) { return (Form)(b >> 16); }
    static u32 size(u32 b) { return b & 0xFFFF; }
    template <class T> static void directory(const T* p) {
        if (__builtin_expect(g_on_disk, 0)) {
            also_read(p);
            if (((uintptr_t)p & 4095) > 4096 - sizeof(T))
                also_read((const u8*)p + sizeof(T) - 1);
        }
    }
    // the container of zone z; bytes: its size and, from bit 16 on, its form; 0: there is none. Sparse keys: any order
    // works, descending is fast
    static const u8* at(Cur& c, u64 z, u32& bytes) {
        u32 i;
        if (!c.z)
            i = (u32)z;
        else if (c.z.ranked) {
            const auto* r = (const GrRanks*)c.z.at(z);
            directory(r);
            if (!r->find((u32)z, i)) {
                bytes = 0;
                return nullptr;
            }
            if (i >= c.n)
                throw std::runtime_error("bad gram rank");
        } else {
            if (c.i < c.n && c.z[c.i] <= z)
                c.i = c.n;
            u32 t = 0;
            if (c.i)
                also_read(c.z.at(c.i - 1));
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
        const GrPlaces& l = c.o[i / GrPlaces::PER];
        directory(&l);
        const u16* const a = &l.at[i % GrPlaces::PER];
        // One part fits directly in the directory entry. The FEW decoder
        // reads only the low 12 bits, so it can use the entry in place.
        if ((a[0] >> GrPlaces::FORM) == INLINE) {
            if ((a[0] & GrPlaces::AT) >= GZ)
                throw std::runtime_error("bad gram singleton");
            bytes = 2;
            return (const u8*)a;
        }
        const u16* end = a + 1;
        while (end < l.at + GrPlaces::PER && (*end >> GrPlaces::FORM) == INLINE)
            ++end;
        const u32 at = a[0] & GrPlaces::AT, n = (*end & GrPlaces::AT) - at;
        const u32 kind = a[0] >> GrPlaces::FORM;
        if (n > 256 || (u64)l.base + at + n > c.units || kind > ALL || (kind == ALL && n != 256) ||
            (kind == FEW && n > 12) || (*end >> GrPlaces::FORM) == INLINE)
            throw std::runtime_error("bad gram container");
        bytes = n ? n * 2 | kind << 16 : 0;
        const u8* const p = c.d + 2 * ((u64)l.base + at);
        if (__builtin_expect(g_on_disk, 0)) {
            if (c.z && !c.z.ranked)
                also_read(c.z.at(i));
            hint(p);  // (the caller asks for more before it reads them)
            hint(p + 2 * n - (n > 0));
        }
        return p;
    }
    // on a disk: where the directory of a key has zone z, or about there
    void ask(const Cur& c, u64 z) const {
        const u64 i = c.z ? z * c.n / h->nz : z;
        hint(c.o + i / GrPlaces::PER);
        if (c.z)
            hint(c.z.at(c.z.ranked ? z : i));
    }
    // then the container that `at` gives (c: a copy, as `at` moves it)
    static void ask_data(Cur c, u64 z) {
        u32 b;
        const u8* const p = at(c, z, b);
        hint_pages(p, size(b));
    }
    // the same, in a round
    void ask(const Cur& c, u64 z, Round& r) const {
        const u64 i = c.z ? z * c.n / h->nz : z;
        r.add(c.o + i / GrPlaces::PER, sizeof *c.o);
        if (c.z)
            r.add(c.z.at(c.z.ranked ? z : i), c.z.ranked ? sizeof(GrRanks) : 1);
    }
    static void ask_data(Cur c, u64 z, Round& r) {
        u32 b;
        const u8* const p = at(c, z, b);
        r.add(p, size(b));
    }
    static void ahead(const Cur& c, u64 z) {
        if (!c.z) {
            const GrPlaces& l = c.o[z / GrPlaces::PER];
            if ((l.at[z % GrPlaces::PER] >> GrPlaces::FORM) == INLINE)
                return;
            const u8* p = c.d + 2 * ((u64)l.base + (l.at[z % GrPlaces::PER] & GrPlaces::AT));
            hint(p);
            hint(p + 64);
            hint(p + 128);
        }
    }  // of a dense key
    // the parts of a container of the form FEW as 16-bit numbers; returns how many
    static u32 few(const u8* p, u32 b, __m256i& v) {
        b = size(b);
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
    // BYTES, PLACES: which bytes of the bitmap there are to k, 8 words; returns where the rest starts. The file has 64
    // bytes after the last container, which may be read
    static const u8* which(const u8* p, u64* k) {
        u64 top;
        memcpy(&top, p, 8);
        _mm512_storeu_si512(k, _mm512_maskz_expand_epi8(top, _mm512_loadu_si512(p + 8)));
        return p + 8 + __builtin_popcountll(top);
    }
    // f(i, x): words 8i .. 8i + 7 of the bitmap of a container of these forms
    template <class F> static void spread(const u8* p, u32 b, F f) {
        alignas(64) u64 k[8];
        if (form(b) == WORDS) {  // there may be a part too many at the end: it is 0, so not the last of a word
            memcpy(k, p, 8);
            WordPlaces::read(k[0], p + 8, (size(b) - 8) * 8 / 7, f);
            return;
        }
        const u8* q = which(p, k);
        if (form(b) == PLACES) {
            BytePlaces::read(k, q, (u32)(p + size(b) - q) & ~3u, f);
            return;
        }
        for (u32 i = 0; i < 8; i++) {
            f(i, _mm512_maskz_expand_epi8(k[i], _mm512_loadu_si512(q)));
            q += __builtin_popcountll(k[i]);
        }
    }
    static void set(const u8* p, u32 b, u64* m) {  // adds the parts in a container to the bitmap m
        if (form(b) == FEW) {
            alignas(32) u16 v[16];
            __m256i x;
            const u32 n = few(p, b, x);
            _mm256_store_si256((__m256i*)v, x);
            for (u32 i = 0; i < n; i++)
                m[v[i] >> 6] |= 1ULL << (v[i] & 63);
        } else if (form(b) == ALL) {
            // A container starts on a two-byte boundary, including ALL.
            for (u32 i = 0; i < GW; i += 8) {
                const auto x = _mm512_loadu_si512(p + 8 * i);
                _mm512_storeu_si512(m + i, _mm512_or_si512(x, _mm512_loadu_si512(m + i)));
            }
        } else {
            spread(p, b, [&](u32 i, __m512i x) {
                _mm512_storeu_si512(m + 8 * i, _mm512_or_si512(x, _mm512_loadu_si512(m + 8 * i)));
            });
        }
    }
    // which of the parts u .. u + n - 1 (at most 64) are in a container
    static u64 some(const u8* p, u32 b, u32 u, u32 n) {
        const u64 all = n >= 64 ? ~0ULL : (1ULL << n) - 1;
        if (form(b) == ALL) {
            const u32 k = u & 63, i = u >> 6;
            u64 x;
            memcpy(&x, p + 8 * i, 8);
            x >>= k;
            if (k && i + 1 < GW) {
                u64 y;
                memcpy(&y, p + 8 * (i + 1), 8);
                x |= y << (64 - k);
            }
            return x & all;
        }
        u64 r = 0;
        if (form(b) == FEW) {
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
        if (form(b) != BYTES) {
            alignas(64) u64 m[GW];
            spread(p, b, [&](u32 i, __m512i x) { _mm512_store_si512(m + 8 * i, x); });
            return some((const u8*)m, (u32)ALL << 16, u, n);
        }
        u64 k[8];
        const u8* const q = which(p, k);
        for (u32 i = u >> 3; i <= (u + n - 1) >> 3; i++) {  // up to 9 bytes of the bitmap
            if (!(k[i >> 6] >> (i & 63) & 1))
                continue;
            u32 at = __builtin_popcountll(k[i >> 6] & ((1ULL << (i & 63)) - 1));
            for (u32 j = 0; j < i >> 6; j++)
                at += __builtin_popcountll(k[j]);
            const int d = (int)(8 * i) - (int)u;
            r |= d >= 0 ? (u64)q[at] << d : (u64)q[at] >> -d;
        }
        return r & all;
    }
    static bool cut(const u8* p, u32 b, u64* m) {  // keeps in m only the parts in a container; false: none left
        if (form(b) == ALL) {
            auto any = _mm512_setzero_si512();
            for (u32 i = 0; i < GW; i += 8) {
                const auto x = _mm512_and_si512(_mm512_loadu_si512(p + 8 * i), _mm512_loadu_si512(m + i));
                _mm512_storeu_si512(m + i, x);
                any = _mm512_or_si512(any, x);
            }
            return _mm512_test_epi64_mask(any, any);
        }
        if (form(b) == FEW) {  // each part of m is looked up, if they are not many
            u32 n = 0;
            for (u32 i = 0; i < GW; i++)
                n += __builtin_popcountll(m[i]);
            if (n <= 16) {
                u64 any = 0;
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
            hint(c[i].z ? c[i].z.at(c[i].z.ranked ? zone : c[i].n / 2) : (const void*)(c[i].o + zone / GrPlaces::PER));
        }
        for (u32 i = 0; i < k; i++) {
            p[i] = at(c[i], zone, b[i]);
            if (!b[i])
                return;
            hint(p[i]);
            hint(p[i] + 64);
            hint(p[i] + 128);
        }
        u = G.physical(zone, u);
        if (u + n > GZ)
            throw std::runtime_error("bad gram event width");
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
