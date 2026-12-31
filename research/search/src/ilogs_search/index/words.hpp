// Lists of events for words and pairs of neighboring words (words.bin, ilogs_words), for ranking by words (BM25). A
// word: a run of letters, digits, _ and bytes >= 128, 2 to 64 bytes, ASCII letters in lower case. A pair: two words of
// 3 to 40 ASCII letters, digits, _ that do not start with a digit, as they are written, with the 1 or 2 other bytes
// between them (no backslash); the second one can also have a digit before it, after 1 other byte (parts of ids). Per
// event one byte: the BM25 factor tf / (tf + K1 (1 - B + B bytes / mean bytes)), rounded up to 1/255.
//  frequent (in at least MIN events; pairs up to MAXP): blocks of 128 events, difference coded, fixed width, with the
//  largest factor of the block very frequent (at least one event per zone of 4096 events on average): the largest
//  factor per zone and a record for each zone with events of it, read a slot of SL = 64 events at a time
//   without what comes before: 64 bits, the slots with events; for each of these its largest factor and its size in
//   bytes; then for each its events and their factors, in order. Events: one byte each, the place in the slot, or a
//   bitmap of 8 bytes when there are 8 or more
//  rare (2 to MIN - 1 events), in the order of the hash: 40 bits of the hash after the first rbits, number, first
//  event, differences as varints, factors in one event: 8 bits of the hash after the first obits, and the event, which
//  is read to be sure. What is found nowhere here is in no event, except pairs in MAXP events or more
#pragma once
#include "index/shard.hpp"
#include <exception>
#include <cmath>
#include <functional>
#include <mutex>
namespace ilogs_search {
constexpr u64 WD_MAGIC = 0x3464726f77736c69ULL;
constexpr double WK1 = 1.2, WB = 0.3;
constexpr u32 WBLK = 128;
constexpr u32 WZ = 4096, MAXP = 20000, SL = 64;  // SL: events of a slot
struct WdHeader {
    u64 magic = WD_MAGIC, nwords = 0, nblocks = 0, texts = 0, data = 0, min = 0, ndocs = 0, ntops = 0, nrare = 0,
        lists = 0, wbits = 0, rbits = 0, obits = 0, nones = 0,
        stored_max = 0;  // 1: an optional table follows the posting data
    double mean = 0;
};  // mean: bytes per event that the factors were made with (0: that of the segment)
struct __attribute__((packed)) WdOne {
    u8 fp;
    u32 doc;
};
struct WdWord {
    u64 h;
    u64 block;
    u32 df;
    u32 text;
    u32 top;
    u32 pad;
};  // top: 1 + number of its factors per zone, 0: none; block: index of its first block, or with top the offset of its
    // records in data
struct WdBlock {
    u32 first, last;
    u64 at : 40, bits : 8, most : 8;
};  // at: byte offset in data; n = 128 except in a word's last block
static inline bool wchar(u8 c) {
    return isalnum(c) || c == '_' || c >= 128;
}
static inline u8 wfactor(double tf, double len, double mean) {
    return (u8)std::max(1.0, std::ceil(255.0 * tf / (tf + WK1 * (1 - WB + WB * len / mean)) - 1e-9));
}
static inline u64 whash(const u8* p, u32 n) {
    return ht_hash(p, n) | 1;
}
// JSON escapes separate words: \\n, \\r, \\t and \\uXXXX. bytes of the escape at p (a backslash), 1 when it is none
static inline u32 escape_len(const u8* p, u64 left) {
    if (left > 1 && (p[1] == 'n' || p[1] == 'r' || p[1] == 't'))
        return 2;
    if (left > 5 && p[1] == 'u' && isxdigit(p[2]) && isxdigit(p[3]) && isxdigit(p[4]) && isxdigit(p[5]))
        return 6;
    return 1;
}
// f(offset, length) for the words of a text
template <class F> static inline void each_word(const u8* p, u64 n, F f) {
    u64 i = 0;
    while (i < n) {
        while (i < n && !wchar(p[i]))
            i += p[i] == '\\' ? escape_len(p + i, n - i) : 1;
        const u64 a = i;
        while (i < n && wchar(p[i]))
            i++;
        if (i > a && i - a >= 2 && i - a <= 64)
            f(a, (u32)(i - a));
    }
}
// a word can start at p[i]; p holds at least the 6 bytes before it, or starts with the event's separator
static inline bool word_starts(const u8* p, u64 i, u64 n) {
    if (!i)
        return true;
    if (p[i - 1] == '\\')
        return escape_len(p + i - 1, n - i + 1) == 1;
    if (!wchar(p[i - 1]) || p[i - 1] == 0xFF)
        return true;
    return (i >= 2 && p[i - 2] == '\\' && escape_len(p + i - 2, 2) == 2) ||
           (i >= 6 && p[i - 6] == '\\' && escape_len(p + i - 6, 6) == 6);
}
// a pair as stored: f(first word's offset, length in all) for the pairs of a text
static inline bool pair_word(const u8* p, u32 n) {
    if (n < 3 || n > 40 || isdigit(p[0]))
        return false;
    for (u32 i = 0; i < n; i++)
        if (p[i] >= 128)
            return false;
    return true;
}
template <class F> static inline void each_word_pair(const u8* p, u64 n, F word, F pair) {
    u64 a = 0;
    u32 an = 0;
    bool have = false;
    each_word(p, n, [&](u64 o, u32 m) {
        word(o, m);
        const u64 gap = o - (a + an);
        const bool good = pair_word(p + o, m);
        if (have && gap <= 2 && (good || (gap == 1 && isdigit(p[o]) && pair_word(p + o + 1, m - 1))) &&
            p[a + an] != '\\' && p[o - 1] != '\\' && !wchar(p[a + an]) && !wchar(p[o - 1]))
            pair(a, (u32)(o + m - a));
        have = good;
        a = o;
        an = m;
    });
}
static inline bool is_pair(const std::string& x) {
    const u8* p = (const u8*)x.data();
    u32 i = 0, n = (u32)x.size(), j;
    while (i < n && wchar(p[i]))
        i++;
    j = i;
    while (j < n && !wchar(p[j]) && p[j] != '\\')
        j++;
    if (j == i || j - i > 2 || j >= n || !pair_word(p, i) ||
        !(pair_word(p + j, n - j) || (j == i + 1 && isdigit(p[j]) && pair_word(p + j + 1, n - j - 1))))
        return false;
    for (u32 k = j; k < n; k++)
        if (!wchar(p[k]))
            return false;
    return true;
}
struct Words {
    Region r;
    const WdHeader* h = nullptr;
    const WdWord* w = nullptr;
    const u8* tx = nullptr;
    const WdBlock* b = nullptr;
    const u8* d = nullptr;
    const u32* wf = nullptr;
    const u64* rf = nullptr;
    const u32* of = nullptr;
    const WdOne* one = nullptr;
    const u8 *ls = nullptr, *tops = nullptr;
    u64 nz = 0, tsize = 0;
    const u8* cached16 = nullptr;
    std::vector<u8> most16;  // of every word with factors per zone: the largest of every 16 zones, made when opened
    static u64 zones(u64 ndocs) { return ndocs / WZ + 1; }
    static u64 top_bytes(u64 nz) {
        return (nz + 63) / 64 * 64 + (nz + 15) / 16 * 64;
    }  // factors per zone, then where the records start
    void open(const std::string& dir, bool ram, u64 ndocs) {
        if (access((dir + "/words.bin").c_str(), F_OK))
            return;
        r.open_file(dir + "/words.bin", ram);
        h = (const WdHeader*)r.p;
        if (h->magic != WD_MAGIC || h->ndocs != ndocs)
            throw std::runtime_error(Region::unfit(dir + "/words.bin"));
        h = (const WdHeader*)r.held(0, sizeof(WdHeader));
        nz = zones(ndocs);
        tsize = top_bytes(nz);
        const u8* p = r.p + sizeof(WdHeader);
        const auto part = [&](u64 n) {
            const u8* x = p;
            p += (n + 63) / 64 * 64;
            return x;
        };  // every part starts at 64 bytes
        w = (const WdWord*)part(h->nwords * sizeof(WdWord));
        wf = (const u32*)part(((1ULL << h->wbits) + 1) * 4);
        tx = part(h->texts);
        b = (const WdBlock*)part(h->nblocks * sizeof(WdBlock));
        tops = part(h->ntops * tsize);
        rf = (const u64*)part(((1ULL << h->rbits) + 1) * 8);
        ls = part(h->lists + 8);
        of = (const u32*)part(((1ULL << h->obits) + 1) * 4);
        one = (const WdOne*)part(h->nones * sizeof(WdOne));
        d = p;
        // The postings and offsets are unchanged. With a stored table the opening of a disk index
        // reads one byte per 16 zones instead of the whole area of factors and offsets.
        if (h->stored_max) {
            const u64 start = (d - r.p) + (h->data + 127) / 64 * 64, bytes = h->ntops * size16();
            if (h->stored_max != 1 || start > r.n || bytes != r.n - start)
                throw std::runtime_error(Region::unfit(dir + "/words.bin"));
            cached16 = r.held(start, bytes);
            return;
        }
        most16.assign(h->ntops * size16(), 0);
        // rows of 2 MB at a time, by several threads: this is the largest part that opening an index reads
        const u64 rows = std::max<u64>(1, (2 << 20) / tsize);
        std::exception_ptr failed;
#pragma omp parallel num_threads(16)
        {
            std::vector<u8> room;
#pragma omp for schedule(dynamic, 1)
            for (u64 t0 = 0; t0 < h->ntops; t0 += rows)
                try {
                    const u64 t1 = std::min(h->ntops, t0 + rows);
                    const u8* x = r.piece(tops - r.p + t0 * tsize, (t1 - t0) * tsize, room);
                    for (u64 t = t0; t < t1; t++, x += tsize)
                        for (u64 z = 0; z < nz; z++) {
                            u8& m = most16[t * size16() + z / 16];
                            m = std::max(m, x[z]);
                        }
                } catch (...) {
#pragma omp critical(words_open)
                    failed = std::current_exception();
                }
        }
        if (failed)
            std::rethrow_exception(failed);
    }
    const WdWord* find(const std::string& x) const {
        if (!h || !h->nwords)
            return nullptr;
        const u64 q = whash((const u8*)x.data(), (u32)x.size()), g = q >> (64 - h->wbits);
        hint(wf + g);
        hint(w + wf[g]);
        also_read(w + wf[g + 1]);
        for (const WdWord *e = w + wf[g], *z = w + wf[g + 1]; e < z; e++)
            if (e->h == q) {
                const u8* t = tx + e->text;
                hint(t);
                if (t[0] == x.size() && !memcmp(t + 1, x.data(), x.size()))
                    return e;
            }
        return nullptr;
    }
    // asks for the memory of find and find_rare for a hash: first where the words of the hash start, then those,
    // then what a word found has: its text and largest factors
    void ahead(u64 q, int step) const {
        if (!h || !h->nwords)
            return;
        const u32* g = &wf[q >> (64 - h->wbits)];
        const u64* r = h->nrare ? &rf[q >> (64 - h->rbits)] : nullptr;
        if (!step) {
            hint(g);
            if (r)
                hint(r);
        } else if (step == 1) {
            hint(w + *g);
            if (r)
                hint(ls + *r);
        } else
            for (const WdWord *e = w + *g, *z = w + g[1]; e < z; e++)
                if (e->h == q) {
                    hint(tx + e->text);
                    if (e->top)
                        for (u64 i = 0; i < size16(); i += 64)
                            hint(top16(*e) + i);
                }
    }
    // the stored list of a rare word or pair (its number of events, then what read_rare reads), or nullptr
    const u8* find_rare(const std::string& x) const {
        if (!h || !h->nrare)
            return nullptr;
        const u64 q = whash((const u8*)x.data(), (u32)x.size()), g = q >> (64 - h->rbits), f = (q << h->rbits) >> 24;
        hint(rf + g);
        also_read(rf + g + 1);
        hint(ls + rf[g]);
        hint(ls + rf[g + 1]);
        hint_pages(ls + rf[g], rf[g + 1] - rf[g] + 8);
        for (const u8 *p = ls + rf[g], *e = ls + rf[g + 1]; p < e;) {
            u64 y;
            memcpy(&y, p, 8);
            p += 5;
            if ((y & 0xFFFFFFFFFFULL) == f)
                return p;
            const u32 n = *p;
            p += 5;
            for (u32 i = 1; i < n; i++)
                while (*p++ & 128) {
                }
            p += n;
        }
        return nullptr;
    }
    // events that may be the only one with a word or pair that is in no list
    void find_one(const std::string& x, std::vector<u64>& d) const {
        if (!h || !h->nones)
            return;
        const u64 q = whash((const u8*)x.data(), (u32)x.size()), g = q >> (64 - h->obits);
        const u8 f = (u8)((q << h->obits) >> 56);
        hint(of + g);
        hint(one + of[g]);
        for (u32 i = of[g]; i < of[g + 1]; i++)
            if (one[i].fp == f)
                d.push_back(one[i].doc);
    }
    static void read_rare(const u8* p, u32* doc, u8* fac) {
        const u32 n = *p++;
        u32 v;
        memcpy(&v, p, 4);
        p += 4;
        doc[0] = v;
        for (u32 i = 1; i < n; i++) {
            u32 x = 0, s = 0;
            do {
                x |= (u32)(*p & 127) << s;
                s += 7;
            } while (*p++ & 128);
            doc[i] = v += x + 1;
        }
        memcpy(fac, p, n);
    }
    template <class A, class B> static void write_rare(std::vector<u8>& o, u64 fp, size_t n, A doc, B fac) {
        u32 v = doc(0);
        o.insert(o.end(), (const u8*)&fp, (const u8*)&fp + 5);
        o.push_back((u8)n);
        o.insert(o.end(), (const u8*)&v, (const u8*)&v + 4);
        for (size_t i = 1; i < n; i++) {
            u32 y = doc(i) - v - 1;
            v = doc(i);
            while (y > 127) {
                o.push_back((u8)(y | 128));
                y >>= 7;
            }
            o.push_back((u8)y);
        }
        for (size_t i = 0; i < n; i++)
            o.push_back(fac(i));
    }
    const u8* top(const WdWord& x) const { return tops + (x.top - 1) * tsize; }
    const u32* top_at(const WdWord& x) const { return (const u32*)(top(x) + (nz + 63) / 64 * 64); }
    const u8* top16(const WdWord& x) const { return (cached16 ? cached16 : most16.data()) + (x.top - 1) * size16(); }
    u64 size16() const { return (nz + 1023) / 1024 * 64; }
    // the record of a zone
    static u32 bytes_of(u32 n) { return n < 8 ? 2 * n : 8 + n; }
    static void write_zone(std::vector<u8>& o, const u32* doc, const u8* fac, u32 n, u64 base) {
        u64 m = 0;
        u8 most[WZ / SL], size[WZ / SL];
        std::vector<u8> v;
        u32 k = 0;
        for (u32 i = 0; i < n; k++) {
            const u32 s = (u32)(doc[i] - base) / SL;
            u32 j = i;
            u64 b = 0;
            u8 f = 0;
            for (; j < n && (doc[j] - base) / SL == s; j++) {
                b |= 1ULL << (doc[j] % SL);
                f = std::max(f, fac[j]);
            }
            m |= 1ULL << s;
            most[k] = f;
            size[k] = (u8)bytes_of(j - i);
            if (j - i < 8)
                for (u32 x = i; x < j; x++)
                    v.push_back((u8)(doc[x] % SL));
            else
                v.insert(v.end(), (const u8*)&b, (const u8*)&b + 8);
            v.insert(v.end(), fac + i, fac + j);
            i = j;
        }
        o.insert(o.end(), (const u8*)&m, (const u8*)&m + 8);
        o.insert(o.end(), most, most + k);
        o.insert(o.end(), size, size + k);
        o.insert(o.end(), v.begin(), v.end());
    }
    // where the events of slot a are in it. a is one of its slots m
    static const u8* slot(const u8* r, u64 m, u32 a, u32& bytes) {
        const u32 k = __builtin_popcountll(m), i = __builtin_popcountll(m & ((1ULL << a) - 1));
        const u8* s = r + 8 + k;
        bytes = s[i];
        return s + k +
               _mm512_reduce_add_epi64(
                   _mm512_sad_epu8(_mm512_maskz_loadu_epi8((1ULL << i) - 1, s), _mm512_setzero_si512()));
    }
    // the factors of its events, each at its place; 0: no event
    static __m512i factors(const u8* p, u32 bytes) {
        u64 b;
        memcpy(&b, p, 8);
        if (bytes >= 16)
            return _mm512_maskz_expandloadu_epi8(b, p + 8);
        const u32 n = bytes / 2;
        b = _mm512_reduce_or_epi64(_mm512_maskz_sllv_epi64((__mmask8)((1u << n) - 1), _mm512_set1_epi64(1),
                                                           _mm512_cvtepu8_epi64(_mm_cvtsi64_si128((long long)b))));
        return _mm512_maskz_expandloadu_epi8(b, p + n);
    }
    // events of block k of a list with n events in it; 64 bits are read at a time (the data ends with padding)
    struct Unpack {
        alignas(64) u8 at[26][64];
        alignas(64) u32 by[26][16];
        Unpack() {
            for (int z = 0; z < 26; z++)
                for (int i = 0; i < 16; i++) {
                    by[z][i] = (i * z) & 7;
                    for (int b = 0; b < 4; b++)
                        at[z][4 * i + b] = (u8)std::min(63, (i * z >> 3) + b);
                }
        }
    };
    static const Unpack& unpack() {
        static const Unpack u;
        return u;
    }
    // doc has room for WBLK + 16
    static u32 decode(const WdBlock& k, const u8* data, u32 n, u32* doc, const u8*& fac) {
        const u8* p = data + k.at;
        const u32 z = k.bits;
        hint(p);
        hint(p + ((u64)n * z >> 3) + n);
        u32 v = k.first;
        doc[0] = v;
        const u64 mask = z >= 32 ? 0xFFFFFFFFULL : (1ULL << z) - 1;
        fac = p + ((u64)(n - 1) * z + 7) / 8;
        if (n == WBLK && z <= 25) {  // 16 at a time: their bits start at a whole byte (2 z bytes for 16 numbers)
            const Unpack& U = unpack();
            const __m512i P = _mm512_load_si512(U.at[z]), S = _mm512_load_si512(U.by[z]),
                          M = _mm512_set1_epi32((int)mask), I = _mm512_set1_epi32(1), O = _mm512_setzero_si512();
            __m512i last = _mm512_set1_epi32((int)v);
            for (u32 i = 1; i < n; i += 16, p += 2 * z) {
                __m512i x = _mm512_permutexvar_epi8(P, _mm512_loadu_si512(p));
                x = _mm512_add_epi32(_mm512_and_si512(_mm512_srlv_epi32(x, S), M), I);
                x = _mm512_add_epi32(x, _mm512_alignr_epi32(x, O, 15));
                x = _mm512_add_epi32(x, _mm512_alignr_epi32(x, O, 14));
                x = _mm512_add_epi32(x, _mm512_alignr_epi32(x, O, 12));
                x = _mm512_add_epi32(x, _mm512_alignr_epi32(x, O, 8));
                x = _mm512_add_epi32(x, last);
                _mm512_storeu_si512(doc + i, x);
                last = _mm512_permutexvar_epi32(_mm512_set1_epi32(15), x);
            }
            return n;
        }
        for (u32 i = 1; i < n; i++) {
            const u64 bit = (u64)(i - 1) * z;
            u64 x;
            memcpy(&x, p + (bit >> 3), 8);
            v += (u32)((x >> (bit & 7)) & mask) + 1;
            doc[i] = v;
        }
        fac = p + ((u64)(n - 1) * z + 7) / 8;
        return n;
    }
};
}  // namespace ilogs_search
