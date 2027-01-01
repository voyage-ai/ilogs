// No corpus is required. Build with the test-gram-codec target.
#include "index/grams.hpp"
#include <cassert>
#include <random>
#ifdef NDEBUG
#error "The gram codec test requires assertions."
#endif
using namespace ilogs_search;

// ALL containers may start at any even offset. A typed u64 load here
// can become an aligned vector load under optimization.
static void unaligned(std::mt19937_64& rng) {
    alignas(64) u8 raw[640];
    for (auto& x : raw)
        x = (u8)rng();
    const u32 bytes = (Grams::ALL << 16) | 512;
    for (u32 offset = 0; offset < 64; offset += 2) {
        const u8* p = raw + offset;
        alignas(64) u64 want[GW], added[GW], kept[GW], before[GW];
        memcpy(want, p, sizeof want);
        for (u32 i = 0; i < GW; ++i)
            added[i] = kept[i] = before[i] = rng();
        Grams::set(p, bytes, added);
        bool any = Grams::cut(p, bytes, kept), expected = false;
        for (u32 i = 0; i < GW; ++i) {
            assert(added[i] == (before[i] | want[i]));
            assert(kept[i] == (before[i] & want[i]));
            expected |= kept[i] != 0;
            assert(Grams::some(p, bytes, 64 * i, 64) == want[i]);
            if (i + 1 < GW)
                assert(Grams::some(p, bytes, 64 * i + 9, 64) == ((want[i] >> 9) | (want[i + 1] << 55)));
        }
        assert(any == expected);
    }
}

// Compare all SIMD widths with scalar expansion. Include repeated slots,
// padding and both sparse and full logical masks.
static void aliases(std::mt19937_64& rng) {
    for (u32 width : {1, 63, 64, 65, 511, 512, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096}) {
        for (u32 t = 0; t < 16; ++t) {
            GrAlias zone{};
            zone.head.parts = width;
            const u32 count = t < 2 ? GZ : width + rng() % (GZ - width + 1);
            u64 bits[GW], lim[GW], want[GW] = {};
            for (u32 w = 0; w < GW; ++w) {
                bits[w] = rng();
                lim[w] = t == 0 ? ~0ULL : t == 1 ? 0 : rng();
            }
            for (u32 i = 0; i < count; ++i) {
                const u32 v = i < width ? i : rng() % width;
                zone.set(i, v);
                assert(zone.get(i) == v);
                if ((bits[v >> 6] >> (v & 63)) & 1)
                    want[i >> 6] |= lim[i >> 6] & (1ULL << (i & 63));
            }
            for (u32 i = count; i < GZ; ++i)
                assert(zone.get(i) == GZ);
            bool any = zone.run(bits, lim), expected = false;
            for (u32 w = 0; w < GW; ++w) {
                assert(lim[w] == want[w]);
                expected |= want[w] != 0;
            }
            assert(any == expected);
        }
    }
}

static void ranks(std::mt19937_64& rng) {
    for (u32 n : {1, 63, 64, 65, 191, 192, 193, 65535, 65536, 65537}) {
        std::vector<GrRanks> tab((n + GrRanks::PER - 1) / GrRanks::PER);
        std::vector<u32> expected(n, ~0u);
        u32 count = 0;
        for (u32 z = 0; z < n; ++z)
            if (rng() % 3 && !(z >= 64 && z < 128)) {
                expected[z] = count;
                tab[z / GrRanks::PER].set(z, count++);
            }
        for (u32 z = n; z-- > 0;) {
            u32 i;
            const bool hit = tab[z / GrRanks::PER].find(z, i);
            assert(hit == (expected[z] != ~0u));
            assert(!hit || expected[z] == i);
        }
    }
}

int main() {
    std::mt19937_64 rng(142512);
    unaligned(rng);
    aliases(rng);
    ranks(rng);
    puts("ok unaligned bitmaps, alias expansion and sparse ranks");
}
