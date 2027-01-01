// Build from src with g++ -std=c++17 -O3 -march=native -fopenmp -Iilogs_search -I ZSTD/lib
// tests/test_table_builders.cpp ZSTD/lib/libzstd.a -o test_table_builders
#include "query.hpp"
#include "builders/gram_pack.hpp"
#include <random>
using namespace ilogs_search;
// Compare the vector encoders to the scalar implementations.
static void pack_compare() {
    std::mt19937_64 rng(434554);
    for (u32 t = 0; t < 2048; t++) {
        u64 mask[64] = {};
        for (u32 i = 0; i < 64; i++) {
            if (i >= t % 65)
                break;
            auto x = ~0ull;
            for (u32 j = 0; j < t / 65 % 13; j++)
                x &= rng();
            mask[i] = x;
        }
        u32 n = 0;
        for (u64 w : mask)
            n += __builtin_popcountll(w);
        u8 a[4096 + 64], b[4096 + 64];
        memset(a, 0x11, sizeof a);
        memset(b, 0x22, sizeof b);
        const auto w = WordPlaces::which(mask);
        const auto c = WordPlaces::put(mask, w, a) - a;
        const auto d = fast_word_places(mask, w, b) - b;
        if (c != d || memcmp(a, b, c))
            throw std::runtime_error("word packing differs");
        const auto e = BytePlaces::put(mask, n, a) - a;
        const auto f = fast_byte_places(mask, n, b) - b;
        if (e != f || memcmp(a, b, e))
            throw std::runtime_error("byte packing differs");
    }
}

// Verify the chosen positions independently, including block boundaries, ties and the legacy fallback.
static void an_verify_tags() {
    std::vector<u8> text(3091);
    u32 seed = 241579;
    for (u32 alphabet : {1u, 3u, 26u, 256u}) {
        for (u8& x : text) {
            seed = seed * 1664525u + 1013904223u;
            x = (u8)((seed >> 16) % alphabet);
        }
        for (u32 K : {8u, 16u, 18u, 20u, 22u, 24u, 26u, 28u, 31u, 32u})
            for (u32 W : {1u, 11u, 20u, 22u, 24u, 26u, 28u, 32u, 63u, 256u, 512u}) {
                std::vector<u32> winners;
                an_select(text.data(), text.size(), K, W, winners);

                constexpr u32 SEED = 4;
                const u32 H = K - SEED;
                const u32 D = W + H;
                if (H > W) {
                    std::vector<u32> legacy;
                    for (u32 i = 0; i + K + W - 1 <= text.size(); i++) {
                        u32 best = i;
                        for (u32 j = i + 1; j < i + W; j++)
                            if (an_hash(text.data() + j, K) < an_hash(text.data() + best, K))
                                best = j;
                        if (legacy.empty() || legacy.back() != best)
                            legacy.push_back(best);
                    }
                    if (winners != legacy)
                        throw std::runtime_error("unexpected legacy fallback");
                    continue;
                }
                const auto short4 = [&](u32 i) {
                    u32 v;
                    memcpy(&v, text.data() + i, 4);
                    v = (v ^ (v >> 16)) * 0x7feb352du;
                    v = (v ^ (v >> 15)) * 0x846ca68bu;
                    return v ^ (v >> 16);
                };
                const auto tag = [&](u32 i) {
                    auto x = short4(i);
                    return x >> 11;
                };
                std::vector<u32> want;
                for (u32 i = 0; i + K + W - 1 <= text.size(); i++) {
                    u32 low = i;
                    for (u32 j = i + 1; j < i + D; j++)
                        if (tag(j) < tag(low))
                            low = j;
                    const u32 at = low >= i + D / 2 ? low - H : low;
                    if (K == 26 && W == 22) {
                        std::vector<u32> single;
                        an_select(text.data() + i, 47, K, W, single);
                        if (single.size() != 1 || single[0] != at - i)
                            throw std::runtime_error("single-window anchor differs");
                    }
                    if (at < i || at >= i + W || (!want.empty() && at < want.back()))
                        throw std::runtime_error("not a monotone sampler");
                    if (want.empty() || want.back() != at)
                        want.push_back(at);
                }
                if (winners != want)
                    throw std::runtime_error("anchor tag mismatch");
            }
    }
}

int main() {
    pack_compare();
    an_verify_tags();
    puts("ok gram packing and anchor selection");
}
