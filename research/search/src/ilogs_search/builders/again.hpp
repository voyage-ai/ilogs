// What a step found for the short texts that came before: logs repeat them, as "{}" or "ok", in most of the events
// where these are short. Each thread has its own; a text takes the place of another one with the same hash, and is
// compared whole
#pragma once
#include "core/types.hpp"
#include <immintrin.h>
#include <vector>

namespace ilogs_search {
template <class V> class Again {
public:
    static constexpr u64 MOST = 128;  // bytes of a text: longer ones come again too seldom
    struct alignas(64) Slot {
        u8 text[MOST];
        V found;
        u32 n = ~0u;
    };
    // the slot for p[0, n), n <= MOST; known: it has this text, else it has it from now on, and `found` is to be set
    Slot& of(const u8* p, u64 n, bool& known) {
        const __m512i a = _mm512_maskz_loadu_epi8(_bzhi_u64(~0ULL, (u32)std::min<u64>(64, n)), p),
                      b = _mm512_maskz_loadu_epi8(n > 64 ? _bzhi_u64(~0ULL, (u32)(n - 64)) : 0, p + 64);
        const __m512i odd = _mm512_set_epi64(
            0x9E3779B97F4A7C15, 0x589965CC75374CC3, 0x1D8E4E27C47D124F, (long long)0xE7037ED1A0B428DB,
            (long long)0x8EBC6AF09C88C6E3, (long long)0xA0761D6478BD642F, 0x2D358DCCAA6C78A5, 0x4BE98134A5976FD3);
        const __m512i x = _mm512_mullo_epi64(_mm512_xor_si512(a, _mm512_rol_epi64(b, 23)), odd);
        u64 h = (u64)_mm512_reduce_add_epi64(_mm512_xor_si512(x, _mm512_srli_epi64(x, 32))) + n;
        h = (h ^ h >> 29) * 0x9E3779B97F4A7C15ULL;
        Slot& s = slots_[h >> (64 - BITS)];
        known = s.n == n && !_mm512_cmpneq_epi8_mask(a, _mm512_load_si512(s.text)) &&
                !_mm512_cmpneq_epi8_mask(b, _mm512_load_si512(s.text + 64));
        if (!known) {
            _mm512_store_si512(s.text, a);
            _mm512_store_si512(s.text + 64, b);
            s.n = (u32)n;
        }
        return s;
    }

private:
    static constexpr int BITS = 12;  // 0.8 MB: what a thread has of the second cache
    std::vector<Slot> slots_ = std::vector<Slot>(1 << BITS);
};
}  // namespace ilogs_search
