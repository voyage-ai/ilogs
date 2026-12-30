// Counting with the stored sets of frequent strings (sets.hpp), one zone of 4096 events at a time, without writing out
// every set as 4096 bits. A zone of a set is taken as what is cheaper: a list of up to 341 places, or bits.
//   ZoneAt    where the data of a zone lies. The places of all 14 zones of a line of the directory are worked out
//             at once, as counts go through neighboring zones
//   places    the zone as a sorted list, if it has few events (false: only as bits)
//   hits      how many events of a zone are also in given bits: events that only leave the set at a later step
//             (LESS) are counted and subtracted, so the bits of the set itself are never made
#pragma once
#include "index/sets.hpp"
namespace ilogs_search {
// which zones have events in a set: 14 bits per line of the directory
static inline u32 zones_with(const StDir& x) {
    const __m256i e = _mm256_maskz_loadu_epi16(0x3FFF, x.e);
    return _mm256_test_epi16_mask(e, _mm256_set1_epi16(8191));
}
// ORs 14 bits into a bitmap at bit i
static inline void put14(u64* m, u64 i, u64 bits) {
    m[i >> 6] |= bits << (i & 63);
    if ((i & 63) > 50)
        m[(i >> 6) + 1] |= bits >> (64 - (i & 63));
}

struct Places {
    static constexpr u32 MOST = 341;
    u32 n = 0;
    alignas(64) uint16_t p[MOST + 96];  // room for whole vectors
};

// 32 places of 12 bits from 48 bytes
static inline __m512i places32(const u8* p) {
    alignas(64) static const auto X = [] {
        std::array<u8, 64> a;
        for (int i = 0; i < 32; i++)
            for (int j = 0; j < 2; j++)
                a[2 * i + j] = (u8)((i * 12 >> 3) + j);
        return a;
    }();
    const __m512i v =
        _mm512_permutexvar_epi8(_mm512_load_si512(X.data()), _mm512_maskz_loadu_epi8((1ULL << 48) - 1, p));
    return _mm512_and_si512(_mm512_mask_srli_epi16(v, 0xAAAAAAAA, v, 4), _mm512_set1_epi16(4095));
}
static inline void unpack12(const u8* p, u32 n, uint16_t* o) {
    for (u32 i = 0; i < n; i += 32, p += 48)
        _mm512_storeu_si512(o + i, places32(p));
}
// which of 32 places are in some bits
struct InBits {
    __m512i t[8];
    explicit InBits(const u64* m) {
        for (int i = 0; i < 8; i++)
            t[i] = _mm512_loadu_si512(m + 8 * i);
    }
    u32 operator()(__m512i x) const {
        const __m512i w = _mm512_srli_epi16(x, 4);  // the word of 16 bits
        const __mmask32 b6 = _mm512_test_epi16_mask(w, _mm512_set1_epi16(64)),
                        b7 = _mm512_test_epi16_mask(w, _mm512_set1_epi16(128));
        const __m512i a = _mm512_mask_mov_epi16(_mm512_permutex2var_epi16(t[0], w, t[1]), b6,
                                                _mm512_permutex2var_epi16(t[2], w, t[3])),
                      b = _mm512_mask_mov_epi16(_mm512_permutex2var_epi16(t[4], w, t[5]), b6,
                                                _mm512_permutex2var_epi16(t[6], w, t[7]));
        return _mm512_test_epi16_mask(
            _mm512_mask_mov_epi16(a, b7, b),
            _mm512_sllv_epi16(_mm512_set1_epi16(1), _mm512_and_si512(x, _mm512_set1_epi16(15))));
    }
};
// how many of the places are in the bits m
static inline u32 probe(const uint16_t* p, u32 n, const u64* m) {
    u32 c = 0;
    if (n <= 16) {
        for (u32 i = 0; i < n; i++)
            c += m[p[i] >> 6] >> (p[i] & 63) & 1;
        return c;
    }
    const InBits in(m);
    for (u32 i = 0; i < n; i += 32) {
        const u32 x = in(_mm512_loadu_si512(p + i));
        c += __builtin_popcount(n - i < 32 ? x & ((1u << (n - i)) - 1) : x);
    }
    return c;
}
static inline u32 ones_of_both(const u64* a, const u64* b) {
    __m512i c = _mm512_setzero_si512();
    for (int i = 0; i < 64; i += 8)
        c = _mm512_add_epi64(
            c, _mm512_popcnt_epi64(_mm512_and_si512(_mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i))));
    return (u32)_mm512_reduce_add_epi64(c);
}

// one set, read zone after zone
struct ZoneAt {
    Sets::View v;
    u64 line = ~0ULL;                              // of the directory: `at` is for it
    alignas(32) uint16_t at[Sets::DEPTH + 1][16];  // where the data of its zones starts, from that of the first
    explicit ZoneAt(const Sets::View& x) : v(x) {}
    u32 count(u64 z) const { return v.count(z); }

    // bytes of 14 zones with entries e; f: those of the sets that these refer to (Sets::bytes, 14 at a time)
    static __m256i sizes(__m256i e, __m256i f) {
        const __m256i M = _mm256_set1_epi16(8191), one = _mm256_set1_epi16(1), c = _mm256_and_si256(e, M),
                      p = _mm256_and_si256(f, M), t = _mm256_srli_epi16(e, 13),
                      few = _mm256_min_epu16(c, _mm256_sub_epi16(_mm256_set1_epi16(4096), c));
        const auto packed = [&](__m256i x) { /* 12 bits each */
                                             return _mm256_srli_epi16(
                                                 _mm256_add_epi16(_mm256_add_epi16(x, x), _mm256_add_epi16(x, one)), 1);
        };
        __m256i l = packed(few);
        l = _mm256_mask_add_epi16(l, _mm256_cmpgt_epu16_mask(few, _mm256_set1_epi16(Sets::SHORT)), few,
                                  _mm256_set1_epi16(16));
        l = _mm256_mask_mov_epi16(l, _mm256_cmpgt_epu16_mask(few, _mm256_set1_epi16(Sets::FEW)),
                                  _mm256_set1_epi16(512));
        l = _mm256_maskz_mov_epi16(_mm256_testn_epi16_mask(t, t), l);
        l = _mm256_mask_mov_epi16(l, _mm256_cmpeq_epi16_mask(t, _mm256_set1_epi16(Sets::LESS)),
                                  packed(_mm256_sub_epi16(p, c)));
        return _mm256_mask_mov_epi16(l, _mm256_cmpeq_epi16_mask(t, _mm256_set1_epi16(Sets::BITS)),
                                     _mm256_srli_epi16(_mm256_add_epi16(p, _mm256_set1_epi16(7)), 3));
    }
    void read_line(u64 q) {
        line = q;
        const auto load = [&](int k) {
            return k < v.n ? _mm256_maskz_loadu_epi16(0x3FFF, v.g[k][q].e) : _mm256_setzero_si256();
        };
        __m256i e = load(0);
        for (int k = 0; k < v.n; k++) {
            const __m256i f = load(k + 1);
            __m256i s = sizes(e, f);  // then the sums of those before
            s = _mm256_permutexvar_epi16(_mm256_set_epi16(14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 15),
                                         s);  // (zones 14, 15: 0)
            const auto up = [&](__m256i x, __mmask16 m, __m256i by) {
                return _mm256_add_epi16(x, _mm256_maskz_permutexvar_epi16(m, by, x));
            };
            const __m256i i = _mm256_set_epi16(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
            s = up(s, 0xFFFE, _mm256_sub_epi16(i, _mm256_set1_epi16(1)));
            s = up(s, 0xFFFC, _mm256_sub_epi16(i, _mm256_set1_epi16(2)));
            s = up(s, 0xFFF0, _mm256_sub_epi16(i, _mm256_set1_epi16(4)));
            s = up(s, 0xFF00, _mm256_sub_epi16(i, _mm256_set1_epi16(8)));
            _mm256_store_si256((__m256i*)at[k], s);
            e = f;
        }
    }
    // as View::find
    void find(u64 z, Sets::View::At& a) {
        const u64 q = z / Sets::PER;
        const u32 j = z % Sets::PER;
        if (q != line)
            read_line(q);
        a.n = 0;
        for (int k = 0; k < v.n; k++) {
            const u32 x = v.g[k][q].e[j];
            if (!(x & 8191))
                return;
            const u32 t = x >> 13;
            if (t == Sets::SAME)
                continue;
            const u8* b = v.d[k] + v.g[k][q].at + at[k][j];
            a.p[a.n] = b;
            a.e[a.n++] = x;
            hint(b);
            if (t == Sets::RAW) {
                const u32 y = Sets::raw_bytes(x & 8191, 4096);
                for (u32 i = 64; i < y; i += 64)
                    hint(b + i);
                return;
            }
        }
    }
};

struct ZoneSets {
    typedef Sets::View::At At;
    // is the zone a list of places at its first step?
    static bool is_list(const At& a, u32 all) {
        const u32 c = a.n ? a.e[a.n - 1] & 8191 : 0;
        return c <= Sets::FEW && 2 * c <= all;
    }
    // the zone as a list. false: it has no such list
    static bool places(const At& a, Places& o) {
        int k = a.n - 1;
        if (k < 0) {
            o.n = 0;
            return true;
        }
        const u32 c = a.e[k] & 8191;
        const u8* p = a.p[k];
        if (c > Sets::FEW)
            return false;
        if (!raw_list(p, c, o.p))
            return false;
        o.n = c;
        while (k-- > 0) {
            const u32 left = a.e[k] & 8191;
            p = a.p[k];
            u32 n = 0;
            if (a.e[k] >> 13 == Sets::BITS) {
                for (u32 i = 0; i < o.n; i += 32) {
                    u32 b;
                    memcpy(&b, p + i / 8, 4);
                    if (o.n - i < 32)
                        b &= (1u << (o.n - i)) - 1;
                    _mm512_storeu_si512(o.p + n, _mm512_maskz_compress_epi16(b, _mm512_loadu_si512(o.p + i)));
                    n += __builtin_popcount(b);
                }
            } else {
                alignas(64) uint16_t go[Places::MOST + 96];
                const u32 w = o.n - left;
                unpack12(p, w, go);
                alignas(64) u64 m[64] = {};
                for (u32 i = 0; i < w; i++)
                    m[go[i] >> 6] |= 1ULL << (go[i] & 63);
                const InBits in(m);
                for (u32 i = 0; i < o.n; i += 32) {
                    const __m512i x = _mm512_loadu_si512(o.p + i);
                    u32 b = ~in(x);
                    if (o.n - i < 32)
                        b &= (1u << (o.n - i)) - 1;
                    _mm512_storeu_si512(o.p + n, _mm512_maskz_compress_epi16(b, x));
                    n += __builtin_popcount(b);
                }
            }
            o.n = n;
        }
        return true;
    }
    // how many events of the zone are in the bits m. all: events that the zone can have; t: room for 64 words
    static u32 hits(const At& a, u32 all, const u64* m, Places& room, u64* t) {
        if (!a.n)
            return 0;
        if (is_list(a, all) && places(a, room))
            return probe(room.p, room.n, m);
        int k = a.n - 1, last = k;  // last: the last step that needs the bits of those before
        for (int i = 0; i < k; i++)
            if (a.e[i] >> 13 == Sets::BITS) {
                last = i;
                break;
            }
        const u32 c = a.e[k] & 8191, few = all - c;
        u32 h;
        if (last == k) {
            if (std::min(c, few) > Sets::FEW)
                h = ones_of_both((const u64*)a.p[k], m);
            else if (few <= Sets::SHORT && c > few) {  // all but some
                unpack12(a.p[k], few, room.p);
                h = ones(m) - probe(room.p, few, m);
            } else {
                Sets::raw(a.p[k], c, all, t);
                h = ones_of_both(t, m);
            }
        } else {
            bits(a, last, all, t);
            h = ones_of_both(t, m);
        }
        for (int i = last; i-- > 0;) {
            const u32 w = (a.e[i + 1] & 8191) - (a.e[i] & 8191);
            for (u32 j = 0; j < w; j += Places::MOST / 32 * 32) {
                const u32 y = std::min(w - j, Places::MOST / 32 * 32);
                unpack12(a.p[i] + j / 2 * 3, y, room.p);
                h -= probe(room.p, y, m);
            }
        }
        return h;
    }
    // those of k places that are in the bits m stay in p, in their order
    static u32 keep_in(uint16_t* p, u32 k, const u64* m) {
        u32 c = 0;
        for (u32 j = 0; j < k; j++) {
            const uint16_t x = p[j];
            p[c] = x;
            c += m[x >> 6] >> (x & 63) & 1;
        }
        return c;
    }
    // How many of k places are in the zone, without making its bits: at each step only where a place stands among the
    // events that are left, which is the number of the bit that tells whether it stays. p gets those, in
    // the same order
    static u32 hits_of(uint16_t* p, u32 k, const At& a, u32 all, Places& room) {
        if (!a.n)
            return 0;
        int i = a.n - 1;
        const u32 c = a.e[i] & 8191, few = all - c;
        uint16_t* const r = room.p;  // the number of each place among the events of the step
        alignas(64) u64 before[64];
        const auto keep = [&](auto in) {
            u32 m = 0;
            for (u32 j = 0; j < k; j++) {
                uint16_t rank = r[j];
                const u32 y = in(p[j], rank);
                p[m] = p[j];
                r[m] = rank;
                m += y;
            }
            k = m;
        };
        const auto in_bits = [&](const u8* w, bool rank) {
            const auto word = [w](u32 x) {
                u64 y;
                memcpy(&y, w + (x >> 6) * 8, 8);
                return y;
            };
            if (!rank) {
                keep([&](uint16_t, uint16_t& x) { return (u32)(word(x) >> (x & 63) & 1); });
                return;
            }
            keep([&](uint16_t, uint16_t& x) {
                const u64 y = word(x), b = 1ULL << (x & 63);
                const u32 in = (y & b) != 0;
                x = (uint16_t)(before[x >> 6] + __builtin_popcountll(y & (b - 1)));
                return in;
            });
        };
        alignas(64) uint16_t list[Places::MOST + 96];
        const auto below = [&](uint16_t x, u32 n) {  // how many of the first n of `list`, sorted, are less than x
            const __m512i X = _mm512_set1_epi16((short)x);
            u32 m = 0;
            for (u32 j = 0; j < n; j += 32) {
                const u32 y = _mm512_cmplt_epu16_mask(_mm512_load_si512(list + j), X);
                m += __builtin_popcount(n - j < 32 ? y & ((1u << (n - j)) - 1) : y);
            }
            return m;
        };
        memcpy(r, p, k * 2);
        if (std::min(c, few) > Sets::FEW) {
            if (i)
                ones_before(a.p[i], 64, before);
            in_bits(a.p[i], i > 0);
        } else {
            const bool no = c > few;
            const u32 m = no ? few : c;
            if (!raw_list(a.p[i], m, list)) {
                alignas(64) u64 t[64];
                bits(a, 0, all, t);
                return keep_in(p, k, t);
            }
            list[m] = 0xFFFF;
            keep([&](uint16_t x, uint16_t& rank) {
                const u32 b = below(x, m);
                const bool in = list[b] == x;
                rank = (uint16_t)(no ? x - b : b);
                return (u32)(in != no);
            });
        }
        for (u32 have = c; i-- > 0 && k; have = a.e[i] & 8191) {
            if (a.e[i] >> 13 == Sets::BITS) {
                if (i)
                    ones_before(a.p[i], (have + 63) / 64, before);
                in_bits(a.p[i], i > 0);
                continue;
            }
            const u32 go = have - (a.e[i] & 8191);
            for (u32 j = 0; j < go && k; j += 320) {  // the ranks count those that went in the parts before, too
                const u32 m = std::min(go - j, 320u);
                unpack12(a.p[i] + j / 2 * 3, m, list);
                list[m] = 0xFFFF;
                keep([&](uint16_t x, uint16_t& rank) {
                    const u32 b = below(x, m);
                    rank = (uint16_t)(rank - b);
                    return (u32)(list[b] != x);
                });
            }
        }
        return k;
    }
    // the ones before each of the first n words of p
    static void ones_before(const u8* p, u32 n, u64* o) {
        const __m512i zero = _mm512_setzero_si512();
        u64 at = 0;
        for (u32 i = 0; i < n; i += 8) {
            const __m512i c = _mm512_popcnt_epi64(_mm512_loadu_si512(p + 8 * i));
            __m512i s = _mm512_alignr_epi64(c, zero, 7);
            s = _mm512_add_epi64(s, _mm512_alignr_epi64(s, zero, 7));
            s = _mm512_add_epi64(s, _mm512_alignr_epi64(s, zero, 6));
            s = _mm512_add_epi64(s, _mm512_alignr_epi64(s, zero, 4));
            _mm512_store_si512(o + i, _mm512_add_epi64(s, _mm512_set1_epi64(at)));
            at += _mm512_reduce_add_epi64(c);
        }
    }
    // c places as they are stored at the first step, up to FEW. false: all 256 of a stretch are left out there
    static bool raw_list(const u8* p, u32 c, uint16_t* o) {
        if (c <= Sets::SHORT) {
            unpack12(p, c, o);
            return true;
        }
        const u8* q = p + 16;
        u32 at = 0;
        for (u32 g = 0; g < 16; g++) {
            const __m512i G = _mm512_set1_epi16((short)(g << 8));
            for (u32 i = 0; i < p[g]; i += 32)
                _mm512_storeu_si512(
                    o + at + i,
                    _mm512_or_si512(G, _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(q + at + i)))));
            at += p[g];
        }
        return at == c;
    }
    // the bits of the zone after the steps down to `to`
    static void bits(const At& a, int to, u32 all, u64* m) {
        Sets::View w;
        w.nz = 1;
        w.last = all;
        At b;
        b.n = a.n - to;
        for (int i = 0; i < b.n; i++) {
            b.p[i] = a.p[i + to];
            b.e[i] = a.e[i + to];
        }
        w.get(b, 0, m);
    }
};
}  // namespace ilogs_search
