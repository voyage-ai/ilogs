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
    u64 line = ~0ULL;  // of the directory: `entry` and `at` are for it
    const StDir* entry[Sets::DEPTH + 1];
    alignas(32) uint16_t at[Sets::DEPTH + 1][16];  // where the data of its zones starts, from that of the first
    explicit ZoneAt(const Sets::View& x) : v(x) {}
    u32 count(u64 z) const { return v.count(z); }

    void read_line(u64 q) {
        line = q;
        for (int k = 0; k < v.n; k++)
            entry[k] = &v.entry(k, q);
        const auto load = [&](int k) {
            return k < v.n ? _mm256_maskz_loadu_epi16(0x3FFF, entry[k]->e) : _mm256_setzero_si256();
        };
        __m256i e = load(0);
        for (int k = 0; k < v.n; k++) {
            const __m256i f = load(k + 1);
            __m256i s = Sets::sizes(e, f);  // then the sums of those before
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
            const u32 x = entry[k]->e[j] & 32767;
            if (!(x & 8191))
                return;
            const u32 t = x >> 13;
            if (t == Sets::SAME)
                continue;
            const u8* b = v.d[k] + entry[k]->at + at[k][j];
            if (entry[k]->e[j] & 32768)
                b = v.resolve(b);
            a.p[a.n] = b;
            a.e[a.n++] = x;
            hint(b);
            if (__builtin_expect(g_on_disk, 0))
                hint_pages(b, Sets::bytes(x, k + 1 < v.n ? entry[k + 1]->e[j] : 0, 4096));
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
        return c <= Places::MOST && 2 * c <= all;
    }
    // is it better taken as a list than as bits? One that is stored alone with more places than WordPlaces hold gives
    // its bits as fast as a list; with more steps the bits take longer
    static bool as_list(const At& a, u32 all) { return is_list(a, all) && (a.n > 1 || (a.e[0] & 8191) <= Sets::WORDS); }
    // its events
    static u32 count(const At& a) { return a.n ? a.e[0] & 8191 : 0; }
    // the zone as a list. false: it has no such list
    static bool places(const At& a, Places& o) {
        int k = a.n - 1;
        if (k < 0) {
            o.n = 0;
            return true;
        }
        const u32 c = a.e[k] & 8191;
        const u8* p = a.p[k];
        if (c > Places::MOST)
            return false;
        if (c <= Sets::SHORT)
            unpack12(p, c, o.p);
        else
            short_list(p, c, c <= Sets::WORDS, o.p);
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
        if (as_list(a, all) && places(a, room))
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
            if (m > Sets::SHORT) {
                alignas(64) u64 t[64];
                Sets::raw(a.p[i], c, all, t);
                if (i)
                    ones_before((const u8*)t, 64, before);
                in_bits((const u8*)t, i > 0);
            } else {
                unpack12(a.p[i], m, list);
                list[m] = 0xFFFF;
                keep([&](uint16_t x, uint16_t& rank) {
                    const u32 b = below(x, m);
                    const bool in = list[b] == x;
                    rank = (uint16_t)(no ? x - b : b);
                    return (u32)(in != no);
                });
            }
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
    // how many of the bits up to each of the 64 are set, that bit too
    static __m512i ranks(u64 m) {
        const __m512i byte = _mm512_set_epi64(0x0707070707070707LL, 0x0606060606060606LL, 0x0505050505050505LL,
                                              0x0404040404040404LL, 0x0303030303030303LL, 0x0202020202020202LL,
                                              0x0101010101010101LL, 0),
                      up_to = _mm512_set1_epi64((long long)0xFF7F3F1F0F070301ULL);
        const u64 below = (u64)_mm_cvtsi128_si64(_mm_popcnt_epi8(_mm_cvtsi64_si128((long long)m))) * 0x0101010101010100;
        return _mm512_add_epi8(
            _mm512_popcnt_epi8(_mm512_and_si512(_mm512_shuffle_epi8(_mm512_set1_epi64((long long)m), byte), up_to)),
            _mm512_shuffle_epi8(_mm512_set1_epi64((long long)below), byte));
    }
    static __m512i iota8() {
        alignas(64) static const auto I = [] {
            std::array<u8, 64> x;
            for (int i = 0; i < 64; i++)
                x[i] = (u8)i;
            return x;
        }();
        return _mm512_load_si512(I.data());
    }
    // c places that are stored as WordPlaces or BytePlaces, 64 at a time: the words (bytes) that begin up to a place
    // are counted, and the number tells which of those that are not empty is its own
    static void short_list(const u8* p, u32 c, bool words, uint16_t* o) {
        words ? word_list(p, c, o) : byte_list(p, c, o);
    }
    static void word_list(const u8* p, u32 c, uint16_t* o) {
        alignas(64) static const auto SEVEN = [] {  // to each word the 7 bytes with its 8 places
            std::array<u8, 64> a;
            for (int i = 0; i < 64; i++)
                a[i] = (u8)(i / 8 * 7 + std::min(i % 8, 6));
            return a;
        }();
        u64 which;
        memcpy(&which, p, 8);
        const __m512i own = _mm512_maskz_compress_epi8(which, iota8()), low6 = _mm512_set1_epi8(63);
        u64 ended = 1;  // the place before was the last of its word
        u32 have = 0;   // words that began before
        p += 8;
        for (u32 i = 0; i < c; i += 64, p += 56, o += 64) {
            const __m512i x = _mm512_multishift_epi64_epi8(
                _mm512_set1_epi64(0x312A231C150E0700LL),
                _mm512_permutexvar_epi8(_mm512_load_si512(SEVEN.data()), _mm512_loadu_si512(p)));
            const u64 last = _mm512_test_epi8_mask(x, _mm512_set1_epi8(64)), first = last << 1 | ended;
            ended = last >> 63;
            const __m512i w =
                _mm512_permutexvar_epi8(_mm512_add_epi8(ranks(first), _mm512_set1_epi8((char)(have - 1))), own);
            have += (u32)__builtin_popcountll(first);
            const auto put = [&](uint16_t* o, __m256i w, __m256i x) {
                _mm512_storeu_si512(
                    o, _mm512_or_si512(_mm512_slli_epi16(_mm512_cvtepu8_epi16(w), 6), _mm512_cvtepu8_epi16(x)));
            };
            const __m512i l = _mm512_and_si512(x, low6);
            put(o, _mm512_castsi512_si256(w), _mm512_castsi512_si256(l));
            if (c - i > 32)
                put(o + 32, _mm512_extracti64x4_epi64(w, 1), _mm512_extracti64x4_epi64(l, 1));
        }
    }
    static void byte_list(const u8* p, u32 c, uint16_t* o) {
        alignas(64) static const auto THREE = [] {  // to each word the 3 bytes with its 8 places
            std::array<u8, 64> a;
            for (int i = 0; i < 64; i++)
                a[i] = (u8)(i / 8 * 3 + std::min(i % 8, 2));
            return a;
        }();
        // the bytes that are not empty, without the highest of their 9 bits: those from number `half` on have it
        u8 own[1 + 512 + 64];
        own[0] = 0;
        u32 n = 1, half = 0;
        for (u32 i = 0; i < 8; i++) {
            u64 k;
            memcpy(&k, p + 8 * i, 8);
            if (i == 4)
                half = n;
            _mm512_storeu_si512(
                own + n, _mm512_maskz_compress_epi8(k, _mm512_add_epi8(iota8(), _mm512_set1_epi8((char)(i << 6)))));
            n += (u32)__builtin_popcountll(k);
        }
        p += 64;
        const u8* low = p + BytePlaces::bytes(c) / 4;
        u64 ended = 1;  // the place before was the last of its byte
        u32 at = 0;     // the number of its byte
        for (u32 i = 0; i < c; i += 64, p += 8, low += 24, o += 64) {
            const __m512i x = _mm512_and_si512(
                _mm512_multishift_epi64_epi8(
                    _mm512_set1_epi64(0x15120F0C09060300LL),
                    _mm512_permutexvar_epi8(_mm512_load_si512(THREE.data()),
                                            _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)low)))),
                _mm512_set1_epi8(7));
            u64 last;
            memcpy(&last, p, 8);
            const u64 first = last << 1 | ended;
            ended = last >> 63;
            const u32 one = first & 1;
            const __m512i r = _mm512_sub_epi8(ranks(first), _mm512_set1_epi8((char)one)),
                          b = _mm512_permutexvar_epi8(r, _mm512_loadu_si512(own + at + one));
            const u64 high = half <= at + one ? ~0ULL
                             : half - at - one > 63
                                 ? 0
                                 : _mm512_cmpge_epu8_mask(r, _mm512_set1_epi8((char)(half - at - one)));
            at += (u32)__builtin_popcountll(first);
            const auto put = [&](uint16_t* o, __m256i b, __m256i x, u32 high) {
                const __m512i y =
                    _mm512_or_si512(_mm512_slli_epi16(_mm512_cvtepu8_epi16(b), 3), _mm512_cvtepu8_epi16(x));
                _mm512_storeu_si512(o, _mm512_mask_add_epi16(y, high, y, _mm512_set1_epi16(2048)));
            };
            put(o, _mm512_castsi512_si256(b), _mm512_castsi512_si256(x), (u32)high);
            if (c - i > 32)
                put(o + 32, _mm512_extracti64x4_epi64(b, 1), _mm512_extracti64x4_epi64(x, 1), (u32)(high >> 32));
        }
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
