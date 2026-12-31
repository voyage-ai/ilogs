// Vector encoders for the existing byte and word list formats.
// Both callers provide 64 bytes of scratch space after the output.
#pragma once
#include "index/places.hpp"
namespace ilogs_search {
static inline u8* fast_byte_places(const u64* m, u32 count, u8* o) {
    // One byte per set bit. Bits 0..2 encode the position in its byte and
    // the sign bit indicates the last set bit of each nonempty byte.
    alignas(64) u8 tmp[4096 + 64];
    const auto index = _mm512_set1_epi64(0x0706050403020100ULL);
    const auto final = _mm512_set1_epi64(0x8786858483828180ULL);
    u32 n = 0;
    for (u32 i = 0; i < 64; i++) {
        const u64 x = m[i];
        if (!x)
            continue;
        u64 y = x | ((x >> 1) & 0x7f7f7f7f7f7f7f7full);
        y |= (y >> 2) & 0x3f3f3f3f3f3f3f3full;
        y |= (y >> 4) & 0x0f0f0f0f0f0f0f0full;
        const u64 last = y & ~((y >> 1) & 0x7f7f7f7f7f7f7f7full);
        const auto tags = _mm512_mask_mov_epi8(index, last, final);
        _mm512_storeu_si512(tmp + n, _mm512_maskz_compress_epi8(x, tags));
        n += __builtin_popcountll(x);
    }
    const u32 part = (count + 7) / 8;
    for (u32 i = 0; i < n; i += 64) {
        const u32 left = std::min(64u, n - i);
        const auto raw = _mm512_maskz_loadu_epi8(_bzhi_u64(~0ull, left), tmp + i);
        const u64 last = _mm512_movepi8_mask(raw);
        const u32 len = (left + 7) / 8;
        memcpy(o + (i / 8), &last, len);
        const auto positions = _mm512_and_si512(raw, _mm512_set1_epi8(7));
        const auto pairs = _mm512_maddubs_epi16(positions, _mm512_set1_epi16(0x0801));
        const auto quads = _mm512_madd_epi16(pairs, _mm512_set1_epi32(0x00400001));
        const auto octets = _mm512_or_si512(quads, _mm512_srli_epi64(quads, 20));
        const auto packed = _mm512_maskz_compress_epi8(0x0707070707070707ull, octets);
        _mm512_mask_storeu_epi8(o + part + 3 * (i / 8), _bzhi_u64(~0ull, 3 * len), packed);
    }
    return o + 4 * part;
}
static inline u8* fast_word_places(const u64* m, u64 which, u8* o) {
    alignas(64) static const auto index = []() {
        std::array<u8, 64> t{};
        for (u32 i = 0; i < 64; i++)
            t[i] = i;
        return t;
    }();
    const auto pos = _mm512_load_si512(index.data());
    const auto final = _mm512_or_si512(pos, _mm512_set1_epi8(64));
    alignas(64) u8 tmp[4096 + 64];
    u32 n = 0;
    for (u64 w = which; w; w &= w - 1) {
        const u64 x = m[__builtin_ctzll(w)];
        const u64 last = 1ull << (63 - __builtin_clzll(x));
        const auto tags = _mm512_mask_mov_epi8(pos, last, final);
        _mm512_storeu_si512(tmp + n, _mm512_maskz_compress_epi8(x, tags));
        n += __builtin_popcountll(x);
    }
    for (u32 i = 0; i < n; i += 8) {
        u64 raw;
        memcpy(&raw, tmp + i, 8);
        raw = _bzhi_u64(raw, 8 * std::min(n - i, 8u));
        u64 bits = _pext_u64(raw, 0x7f7f7f7f7f7f7f7full);
        memcpy(o + 7 * (i / 8), &bits, 8);
    }
    return o + WordPlaces::bytes(n);
}
}  // namespace ilogs_search
