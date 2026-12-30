// ilogs_compact SHARD THREADS STRIDE
// Position samples in less space: marks.bin (a bit and counts per row) becomes mk8.bin (per 256 rows a u32 count, per
// sampled row its low 8 bits), and only the positions that are multiples of STRIDE (a multiple of the index's stride)
// are kept. Rewrites samp.bin and hdr.bin; removes marks.bin.
#include "builders.hpp"
using namespace ilogs_search;
int main(int argc, char** argv) {
    if (argc < 4)
        return 1;
    const std::string d = argv[1];
    const int T = atoi(argv[2]);
    const u64 S = strtoull(argv[3], nullptr, 10);
    const double t0 = now();
    Shard* s = new Shard();
    s->open(d, false);
    if (!s->mark_bits || S % s->h.s) {
        fprintf(stderr, "needs marks.bin and a multiple of stride %llu\n", (unsigned long long)s->h.s);
        return 1;
    }
    const u64 n = s->h.n, nb = (n >> 8) + 1, sb = s->h.sb, unit = s->h.samp_unit;
    std::vector<uint32_t> base(nb + 1, 0);
    auto each = [&](u64 b, auto f) {
        for (u64 i = b << 8, e = std::min(n, (b + 1) << 8); i < e;) {
            const Line& l = s->mark_bits[i / LB];
            const u64 o = i % LB, span = std::min<u64>(64 - (o & 63), e - i);
            u64 w = l.w[o >> 6] >> (o & 63);
            if (span < 64)
                w &= (1ULL << span) - 1;
            for (; w; w &= w - 1) {
                const u64 r = i + __builtin_ctzll(w);
                u64 x;
                const u64 p = get_sample(s->samp.p + bit_rank1(s->mark_bits, r, x) * sb, sb) * unit;
                if (p % S == 0)
                    f(r, p);
            }
            i += span;
        }
    };
#pragma omp parallel for schedule(static) num_threads(T)
    for (u64 b = 0; b < nb; b++) {
        uint32_t c = 0;
        each(b, [&](u64, u64) { c++; });
        base[b + 1] = c;
    }
    u64 tot = 0;
    for (u64 b = 0; b <= nb; b++) {
        tot += base[b];
        if (tot >> 32) {
            fprintf(stderr, "over 2^32 samples\n");
            return 1;
        }
        base[b] = (uint32_t)tot;
    }
    u64 nsb = 1;
    while ((1ULL << (8 * nsb)) <= n / S)
        nsb++;
    std::vector<u8> off(tot + 64, 0), sp(tot * nsb + 8, 0);
#pragma omp parallel for schedule(static) num_threads(T)
    for (u64 b = 0; b < nb; b++) {
        u64 k = base[b];
        each(b, [&](u64 r, u64 p) {
            off[k] = (u8)r;
            put_sample(sp.data() + k * nsb, p / S, nsb);
            k++;
        });
    }
    Header h = s->h;
    h.s = S;
    h.samp_unit = (uint32_t)S;
    h.sb = nsb;
    delete s;
    auto wr = [&](const std::string& f, std::initializer_list<std::pair<const void*, u64>> v) {
        FILE* g = fopen((f + ".tmp").c_str(), "wb");
        bool ok = g;
        for (auto& x : v)
            ok = ok && fwrite(x.first, 1, x.second, g) == x.second;
        if (!g || fclose(g) || !ok) {
            fprintf(stderr, "write %s failed\n", f.c_str());
            exit(1);
        }
    };
    wr(d + "/mk8.bin", {{base.data(), (nb + 1) * 4}, {off.data(), tot + 64}});
    wr(d + "/samp.bin", {{sp.data(), tot * nsb}});
    wr(d + "/hdr.bin", {{&h, sizeof(h)}});
    for (const char* f : {"/samp.bin", "/hdr.bin", "/mk8.bin"})
        if (rename((d + f + ".tmp").c_str(), (d + f).c_str())) {
            perror(f);
            exit(1);
        }
    unlink((d + "/marks.bin").c_str());
    printf("{\"stride\": %llu, \"samples\": %llu, \"marks_bytes\": %llu, \"samples_bytes\": %llu, \"seconds\": %.1f}\n",
           (unsigned long long)S, (unsigned long long)tot, (unsigned long long)((nb + 1) * 4 + tot + 64),
           (unsigned long long)(tot * nsb), now() - t0);
}
