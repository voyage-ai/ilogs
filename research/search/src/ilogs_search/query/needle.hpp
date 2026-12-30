// Needle: a string to look for in texts.
#pragma once
#include <cstring>
#include <string>
#include "core/types.hpp"

namespace ilogs_search {

// memmem with 64 bytes compared at a time at two places of the string: its rarest byte and the rarest other one (freq:
// counts of the bytes, or first and last)
struct Needle {
    std::string x;
    size_t a = 0, b = 0;
    Needle() {}
    Needle(const std::string& s, const u64* C) : x(s) {
        if (x.empty())
            return;
        b = x.size() - 1;
        if (!C)
            return;
        const auto f = [&](size_t i) {
            const u8 c = (u8)x[i];
            return C[c + 1] - C[c];
        };
        for (size_t i = 0; i < x.size(); i++)
            if (f(i) < f(a))
                a = i;
        if (a == b)
            b = 0;
        for (size_t i = 0; i < x.size(); i++)
            if (i != a && f(i) < f(b))
                b = i;
    }
    bool in(const u8* p, size_t n) const {
        const size_t m = x.size();
        if (!m)
            return true;
        if (m > n)
            return false;
        const size_t e = n - m + 1;
        const __m512i A = _mm512_set1_epi8(x[a]), B = _mm512_set1_epi8(x[b]);
        for (size_t i = 0; i < e; i += 64) {
            const size_t l = e - i;
            const __mmask64 in = l >= 64 ? ~0ULL : (1ULL << l) - 1;
            __mmask64 k = _mm512_mask_cmpeq_epi8_mask(in, _mm512_maskz_loadu_epi8(in, p + i + a), A);
            if (!k)
                continue;
            k = _mm512_mask_cmpeq_epi8_mask(k, _mm512_maskz_loadu_epi8(in, p + i + b), B);
            for (; k; k &= k - 1)
                if (!memcmp(p + i + __builtin_ctzll(k), x.data(), m))
                    return true;
        }
        return false;
    }
    // f(place) for every place, also where they overlap
    template <class F> void each(const u8* p, size_t n, F f) const {
        const size_t m = x.size();
        if (!m || m > n)
            return;
        const size_t e = n - m + 1;
        const __m512i A = _mm512_set1_epi8(x[a]), B = _mm512_set1_epi8(x[b]);
        for (size_t i = 0; i < e; i += 64) {
            const size_t l = e - i;
            const __mmask64 in = l >= 64 ? ~0ULL : (1ULL << l) - 1;
            __mmask64 k = _mm512_mask_cmpeq_epi8_mask(in, _mm512_maskz_loadu_epi8(in, p + i + a), A);
            if (!k)
                continue;
            k = _mm512_mask_cmpeq_epi8_mask(k, _mm512_maskz_loadu_epi8(in, p + i + b), B);
            for (; k; k &= k - 1)
                if (m < 3 || !memcmp(p + i + __builtin_ctzll(k), x.data(), m))
                    f(i + __builtin_ctzll(k));
        }
    }
    size_t next(const u8* p, size_t n, size_t at) const {
        const size_t m = x.size();
        if (!m || m > n)
            return n;
        const size_t e = n - m + 1;
        const __m512i A = _mm512_set1_epi8(x[a]), B = _mm512_set1_epi8(x[b]);  // the first place from `at` on, or n
        for (size_t i = at; i < e; i += 64) {
            const size_t l = e - i;
            const __mmask64 in = l >= 64 ? ~0ULL : (1ULL << l) - 1;
            __mmask64 k = _mm512_mask_cmpeq_epi8_mask(in, _mm512_maskz_loadu_epi8(in, p + i + a), A);
            if (!k)
                continue;
            k = _mm512_mask_cmpeq_epi8_mask(k, _mm512_maskz_loadu_epi8(in, p + i + b), B);
            for (; k; k &= k - 1)
                if (!memcmp(p + i + __builtin_ctzll(k), x.data(), m))
                    return i + __builtin_ctzll(k);
        }
        return n;
    }
};

}  // namespace ilogs_search
