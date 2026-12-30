// A sorted set of places in 4096 in short: a bitmap of 512 bits tells which bytes of the set's own bitmap are not
// empty; then per place 1 bit, whether it is the last one of its byte, and 3 bits, its place in the byte. The places
// are filled up to a multiple of 8, so that 8 of them take 4 bytes: first all single bits, then all numbers of 3 bits.
// Used for some hundred places (sets.hpp, grams.hpp): smaller than a list with a byte each, and no loop over the places
// is needed to read them: 64 at a time become one bit each, and the bits of a byte are added up.
#pragma once
#include "core/types.hpp"
#include <array>

namespace ilogs_search {

struct BytePlaces {
    // the 512 bits of the bitmap m
    static void which(const u64* m, u64* w) {
        for (u32 i = 0; i < 8; i++) {
            const __m512i x = _mm512_loadu_si512(m + 8 * i);
            w[i] = _mm512_test_epi8_mask(x, x);
        }
    }
    static constexpr u32 bytes(u32 places) { return (places + 7) / 8 * 4; }  // without the 512 bits

    // the places of the bitmap m, `places` in all; o: bytes(places), and 8 more that may be overwritten
    static u8* put(const u64* m, u32 places, u8* o) {
        struct Byte {
            u32 low, n;
        };
        static const auto OF = [] {  // of a byte: the numbers of its bits, 3 bits each, and how many
            std::array<Byte, 256> a{};
            for (u32 x = 1; x < 256; x++)
                for (u32 y = x; y; y &= y - 1)
                    a[x].low |= (u32)__builtin_ctz(y) << 3 * a[x].n++;
            return a;
        }();
        const u32 part = (places + 7) / 8;
        u8 *last = o, *low = o + part;
        memset(o, 0, 4 * part);
        u64 have = 0, at = 0;  // bits of `low` that are not written yet; places so far
        u32 bits = 0;
        for (u32 i = 0; i < 64; i++)
            for (u64 w = m[i]; w;) {
                const u32 b = (u32)__builtin_ctzll(w) & ~7u;
                const Byte& x = OF[w >> b & 255];
                w &= ~(255ULL << b);
                at += x.n;
                last[(at - 1) >> 3] |= (u8)(1 << ((at - 1) & 7));
                have |= (u64)x.low << bits;
                bits += 3 * x.n;
                for (; bits >= 8; bits -= 8, have >>= 8)
                    *low++ = (u8)have;
            }
        if (bits)
            *low = (u8)have;
        return o + 4 * part;
    }

    // f(i, x): words 8i .. 8i + 7 of the bitmap. which: the 512 bits; p: the places, in `size` bytes, of which up to 32
    // more are read. The bits of a byte differ, so their sum is the byte: it is the difference of two of the sums of
    // all bits so far, of which only the last 8 bits count
    template <class F> static void read(const u64* which, const u8* p, u32 size, F f) {
        alignas(64) static const auto THREE = [] {  // to each word the 3 bytes with its 8 numbers
            std::array<u8, 64> a;
            for (int i = 0; i < 64; i++)
                a[i] = (u8)(i / 8 * 3 + std::min(i % 8, 2));
            return a;
        }();
        const __m512i three = _mm512_load_si512(THREE.data()), shift = _mm512_set1_epi64(0x15120F0C09060300LL),
                      bit = _mm512_set1_epi64(0x8040201008040201LL), top = _mm512_set1_epi8(63);
        const u32 places = 2 * size;
        u8 sums[4096 + 128];  // at the last place of every byte, after a 0
        u8* o = sums;
        *o++ = 0;
        const u8 *last = p, *low = p + size / 4;
        __m512i before = _mm512_setzero_si512();
        for (u32 i = 0; i < places; i += 64, last += 8, low += 24) {
            __m512i x = _mm512_permutexvar_epi8(three, _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)low)));
            x = _mm512_and_si512(_mm512_multishift_epi64_epi8(shift, x), _mm512_set1_epi8(7));
            x = _mm512_add_epi8(sum(_mm512_shuffle_epi8(bit, x)), before);
            before = _mm512_permutexvar_epi8(top, x);
            u64 k;
            memcpy(&k, last, 8);
            k = _bzhi_u64(k, std::min(64u, places - i));
            _mm512_storeu_si512(o, _mm512_maskz_compress_epi8(k, x));
            o += __builtin_popcountll(k);
        }
        const u8* q = sums + 1;
        for (u32 i = 0; i < 8; i++) {
            f(i, _mm512_maskz_expand_epi8(which[i], _mm512_sub_epi8(_mm512_loadu_si512(q), _mm512_loadu_si512(q - 1))));
            q += __builtin_popcountll(which[i]);
        }
    }

private:
    // of every byte the sum of all up to it
    static __m512i sum(__m512i x) {
        const __m512i zero = _mm512_setzero_si512();
        for (int s : {8, 16, 32})
            x = _mm512_add_epi8(x, _mm512_slli_epi64(x, s));
        __m512i t = _mm512_alignr_epi64(_mm512_srli_epi64(x, 56), zero, 7);  // of the word before
        t = _mm512_add_epi8(t, _mm512_alignr_epi64(t, zero, 7));
        t = _mm512_add_epi8(t, _mm512_alignr_epi64(t, zero, 6));
        t = _mm512_add_epi8(t, _mm512_alignr_epi64(t, zero, 4));
        const __m512i to_all = _mm512_set_epi64(0x0808080808080808LL, 0, 0x0808080808080808LL, 0, 0x0808080808080808LL,
                                                0, 0x0808080808080808LL, 0);
        return _mm512_add_epi8(x, _mm512_shuffle_epi8(t, to_all));
    }
};

// The same for fewer places (some ten): 64 bits tell which words of 64 bits of the set's bitmap are not empty; then 7
// bits per place, first its place in the word, 6 bits, then whether it is the last one of its word
struct WordPlaces {
    static constexpr u32 bytes(u32 places) { return (7 * places + 7) / 8; }  // without the 64 bits

    static u64 which(const u64* m) {
        u64 w = 0;
        for (u32 i = 0; i < 64; i += 8) {
            const __m512i x = _mm512_loadu_si512(m + i);
            w |= (u64)_mm512_test_epi64_mask(x, x) << i;
        }
        return w;
    }
    // the places of the bitmap m, whose words `which` are not empty; o: up to 8 more bytes than needed may be
    // overwritten
    static u8* put(const u64* m, u64 which, u8* o) {
        u64 have = 0;
        u32 bits = 0;
        for (; which; which &= which - 1)
            for (u64 w = m[__builtin_ctzll(which)]; w;) {
                const u64 low = (u64)__builtin_ctzll(w);
                w &= w - 1;
                have |= (low | (u64)!w << 6) << bits;
                if ((bits += 7) == 56) {
                    memcpy(o, &have, 8);
                    o += 7;
                    have = bits = 0;
                }
            }
        memcpy(o, &have, 8);
        return o + (bits + 7) / 8;
    }
    // f(i, x): words 8i .. 8i + 7 of the bitmap, as in BytePlaces::read. Up to 7 bytes after p are read
    template <class F> static void read(u64 which, const u8* p, u32 places, F f) {
        const __m128i shift = _mm_set1_epi64x(0x312A231C150E0700LL);
        const __m512i zero = _mm512_setzero_si512(), one = _mm512_set1_epi64(1), top = _mm512_set1_epi64(7);
        __m512i before = zero;
        u64 sums[1 + 64 + 8 + 8];
        u64* o = sums;
        *o++ = 0;
        for (u32 i = 0; i < places; i += 8, p += 7) {
            const __m128i x = _mm_multishift_epi64_epi8(shift, _mm_loadl_epi64((const __m128i*)p));
            const u32 last = _bzhi_u32(_mm_test_epi8_mask(x, _mm_set1_epi8(64)) & 255, std::min(8u, places - i));
            __m512i y = _mm512_sllv_epi64(one, _mm512_cvtepu8_epi64(_mm_and_si128(x, _mm_set1_epi8(63))));
            y = _mm512_add_epi64(y, _mm512_alignr_epi64(y, zero, 7));
            y = _mm512_add_epi64(y, _mm512_alignr_epi64(y, zero, 6));
            y = _mm512_add_epi64(y, _mm512_alignr_epi64(y, zero, 4));
            y = _mm512_add_epi64(y, before);
            before = _mm512_permutexvar_epi64(top, y);
            _mm512_storeu_si512(o, _mm512_maskz_compress_epi64((__mmask8)last, y));
            o += __builtin_popcount(last);
        }
        const u64* q = sums + 1;
        for (u32 i = 0; i < 8; i++) {
            const u32 k = which >> 8 * i & 255;
            f(i, _mm512_maskz_expand_epi64((__mmask8)k,
                                           _mm512_sub_epi64(_mm512_loadu_si512(q), _mm512_loadu_si512(q - 1))));
            q += __builtin_popcount(k);
        }
    }
};

}  // namespace ilogs_search
