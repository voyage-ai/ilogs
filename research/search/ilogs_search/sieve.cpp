// ilogs_sieve SHARD THREADS: writes sieve.bin (index/sieve.hpp) from the text of the segment.
// Options: SIEVE_G (bytes of a piece, 8), SIEVE_W (pieces of which the lowest is stored, 1: all), SIEVE_BITS (bits of
// the file per stored piece, 10)
#include "index/shard.hpp"
#include "index/sieve.hpp"
#include "builders.hpp"
#include <cmath>
using namespace ilogs_search;

struct Options {
    u64 g = option("SIEVE_G", 8), w = option("SIEVE_W", 1), bits = option("SIEVE_BITS", 10);
};

// how many different hashes there are, within about 1% (HyperLogLog with 2^16 registers)
struct Different {
    static constexpr int P = 16;
    std::vector<u8> r = std::vector<u8>(1 << P, 0);
    void add(u64 x) {
        const u64 i = x >> (64 - P);
        const u8 z = (u8)(__builtin_clzll(x << P | 1ULL << (P - 1)) + 1);
        if (z > r[i])
            r[i] = z;
    }
    void merge(const Different& o) {
        for (size_t i = 0; i < r.size(); i++)
            r[i] = std::max(r[i], o.r[i]);
    }
    double count() const {
        const double m = (double)r.size();
        double sum = 0;
        u64 zero = 0;
        for (u8 x : r) {
            sum += std::ldexp(1.0, -x);
            zero += !x;
        }
        const double e = 0.7213 / (1 + 1.079 / m) * m * m / sum;
        return e <= 2.5 * m && zero ? m * std::log(m / zero) : e;
    }
};

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "ilogs_sieve SHARD THREADS\n");
        return 1;
    }
    const std::string dir = argv[1];
    const int T = std::max(1, atoi(argv[2]));
    const Options o;
    if (!Sieve::usable(o.g, o.w) || !o.bits) {
        fprintf(stderr, "sieve: SIEVE_G 4 to 8, SIEVE_W 1 to 16, SIEVE_BITS at least 1\n");
        return 1;
    }
    omp_set_num_threads(T);
    Timer timer;
    Shard s;
    s.open(dir, false);
    const u64 nd = s.h.ndocs;
    const bool direct = !s.text.z && s.text.parts.size() == 1;
    // f(hash) for every stored piece of event d
    const auto event = [&](u64 d, std::string& own, const auto& f) {
        const u64 a = s.doc_start[d] + 1, len = (d + 1 < nd ? s.doc_start[d + 1] : s.h.n - 1) - a;
        const u8* p;
        if (direct)
            p = s.text.addr(a);
        else {
            own.clear();
            s.text.copy(a, len, own);
            p = (const u8*)own.data();
        }
        Sieve::lowest(p, len, o.g, o.w, false, f);
    };
    std::vector<Different> seen(T);
#pragma omp parallel num_threads(T)
    {
        Different& mine = seen[omp_get_thread_num()];
        std::string own;
#pragma omp for schedule(dynamic, 64)
        for (u64 d = 0; d < nd; d++)
            event(d, own, [&](u64 x) { mine.add(x); });
    }
    for (int t = 1; t < T; t++)
        seen[0].merge(seen[t]);
    SieveHeader h;
    h.n = s.h.n;
    h.g = o.g;
    h.w = o.w;
    h.pieces = (u64)seen[0].count();
    h.blocks = std::max<u64>(1, (h.pieces * o.bits + 511) / 512);
    timer.step("pieces counted");
    const u64 bytes = sizeof h + h.blocks * 64;
    u8* m = big_alloc(bytes);
    memcpy(m, &h, sizeof h);
    u64* block = (u64*)(m + sizeof h);
#pragma omp parallel num_threads(T)
    {
        std::string own;
#pragma omp for schedule(dynamic, 64)
        for (u64 d = 0; d < nd; d++)
            event(d, own, [&](u64 x) {
                u64* b = block + 8 * reduce(x, h.blocks);
                Sieve::bits(x, [&](u64 i) {
                    const u64 bit = 1ULL << (i & 63);
                    if (!(__atomic_load_n(&b[i >> 6], __ATOMIC_RELAXED) & bit))
                        __atomic_fetch_or(&b[i >> 6], bit, __ATOMIC_RELAXED);
                });
            });
    }
    timer.step("bits set");
    pwrite_all(dir + "/sieve.bin.tmp", m, bytes, T);
    if (rename((dir + "/sieve.bin.tmp").c_str(), (dir + "/sieve.bin").c_str())) {
        perror("sieve.bin");
        return 1;
    }
    printf("sieve.bin: %.1f MB, %lu different pieces of %lu bytes (%.3f per byte of text)\n", bytes / 1e6,
           (unsigned long)h.pieces, (unsigned long)h.g, (double)h.pieces / std::max<u64>(1, s.h.n));
    return 0;
}
