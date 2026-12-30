// One bit per row in lines of 64 bytes with the number of ones before each line (marks.bin while an index is built:
// which rows have a stored text position), and the stored positions themselves (samp.bin).
#pragma once
#include "core/types.hpp"

namespace ilogs_search {

struct Line {
    u64 cnt;   // ones in all earlier lines
    u64 w[7];  // 448 payload bits
};
static_assert(sizeof(Line) == 64, "line");
constexpr u64 LB = 448;

static inline u64 rank1(const Line* L, u64 i) {  // ones in [0, i)
    const Line& l = L[i / LB];
    const u64 o = i % LB, w = o >> 6, b = o & 63;
    u64 r = l.cnt;
    for (u64 k = 0; k < w; k++)
        r += __builtin_popcountll(l.w[k]);
    if (b)
        r += __builtin_popcountll(l.w[w] & ((1ULL << b) - 1));
    return r;
}

// bit i and rank1(i) from the same line
static inline u64 bit_rank1(const Line* L, u64 i, u64& bit) {
    const Line& l = L[i / LB];
    const u64 o = i % LB, w = o >> 6, b = o & 63;
    u64 r = l.cnt;
    for (u64 k = 0; k < w; k++)
        r += __builtin_popcountll(l.w[k]);
    if (b)
        r += __builtin_popcountll(l.w[w] & ((1ULL << b) - 1));
    bit = (l.w[w] >> b) & 1;
    return r;
}

// a stored position of sb bytes, little endian
static inline void put_sample(u8* p, u64 v, u64 sb) {
    memcpy(p, &v, sb);
}
static inline u64 get_sample(const u8* p, u64 sb) {
    u64 v = 0;
    memcpy(&v, p, sb);
    return v;
}

// ones-before counts of a single bitvector in Line layout (nl lines), parallel two-pass scan
static inline void line_counts(Line* l, u64 nl, int threads) {
    const int P = threads * 4;
    std::vector<u64> part(P + 1, 0);
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int p = 0; p < P; p++) {
        u64 a = nl * p / P, b = nl * (p + 1) / P, r = 0;
        for (u64 j = a; j < b; j++)
            for (int w = 0; w < 7; w++)
                r += __builtin_popcountll(l[j].w[w]);
        part[p + 1] = r;
    }
    for (int p = 0; p < P; p++)
        part[p + 1] += part[p];
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int p = 0; p < P; p++) {
        u64 a = nl * p / P, b = nl * (p + 1) / P, r = part[p];
        for (u64 j = a; j < b; j++) {
            l[j].cnt = r;
            for (int w = 0; w < 7; w++)
                r += __builtin_popcountll(l[j].w[w]);
        }
    }
}

}  // namespace ilogs_search
