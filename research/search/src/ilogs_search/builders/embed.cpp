// ilogs_embed SHARD THREADS [STRIDE]
// Moves the marks of the position samples (mk8.bin) into the blocks of the run-length BWT (wt.bin,
// RunLengthBwt::Marks), so that locating a match reads one place per step instead of three. STRIDE (half the index's
// stride) also adds the samples in between, found by walking back from the existing ones. Rewrites wt.bin, hdr.bin (and
// samp.bin); removes mk8.bin. On an index whose marks are in the blocks already, STRIDE is a multiple of its stride:
// only those samples are kept (the last step of a build: searches take events from rows.bin and need no positions; the
// builders before it do).
#include "builders.hpp"
#include <parallel/algorithm>
using namespace ilogs_search;

// a position sample: the row of the suffix that starts at pos
struct Sample {
    u64 row, pos;
};

static void expect_samples(const std::vector<Sample>& v, u64 n, u64 S) {
    if (v.size() != (n - 1) / S + 1)
        throw std::runtime_error("samples: " + std::to_string(v.size()) + ", expected " +
                                 std::to_string((n - 1) / S + 1));
}

// the samples of an index with the marks in its blocks whose position is a multiple of S, in the order of the rows
static std::vector<Sample> thinned_samples(const Shard& s, u64 S) {
    const u64 n = s.h.n;
    std::vector<Sample> v;
    std::vector<std::vector<Sample>> part(1024);
#pragma omp parallel for schedule(dynamic, 1)
    for (u64 c = 0; c < 1024; c++)
        for (u64 a = (n + 255) / 256 * c / 1024, e = (n + 255) / 256 * (c + 1) / 1024; a < e; a++) {
            uint32_t f, k;
            const u8* lo = s.marks_of(a << 8, f, k);
            for (uint32_t x = 0; x < k; x++) {
                const u64 p = get_sample(s.samp.p + (u64)(f + x) * s.h.sb, s.h.sb) * s.h.samp_unit;
                if (p % S == 0)
                    part[c].push_back({a << 8 | lo[x], p});
            }
        }
    for (auto& x : part) {
        v.insert(v.end(), x.begin(), x.end());
        std::vector<Sample>().swap(x);
    }
    expect_samples(v, n, S);
    return v;
}

// the samples of an index with its marks in mk8.bin, in the order of the rows
static std::vector<Sample> marked_samples(const Shard& s) {
    const u64 n = s.h.n;
    std::vector<Sample> v(s.mark_count[(n >> 8) + 1]);
#pragma omp parallel for schedule(static)
    for (u64 b = 0; b < (n >> 8) + 1; b++)
        for (uint32_t x = s.mark_count[b]; x < s.mark_count[b + 1]; x++)
            v[x] = {b << 8 | s.mark_low[x], get_sample(s.samp.p + (u64)x * s.h.sb, s.h.sb) * s.h.samp_unit};
    return v;
}

// Half the stride: the row of position p - S is S steps back from the row of p. 32 samples walk together so that
// their memory reads overlap. Sorts v by row again.
static void add_samples_between(const Shard& s, u64 S, std::vector<Sample>& v) {
    const u64 n = s.h.n, n0 = v.size();
    v.resize(2 * n0);
    constexpr u64 G = 32;
#pragma omp parallel for schedule(dynamic, 64)
    for (u64 g = 0; g < (n0 + G - 1) / G; g++) {
        const u64 a = g * G, e = std::min(n0, a + G);
        u64 r[G], in[G];
        u8 c[G];
        for (u64 x = a; x < e; x++)
            r[x - a] = v[x].row;
        for (u64 k = 0; k < S; k++) {
            for (u64 x = 0; x < e - a; x++)
                if (v[a + x].pos)
                    __builtin_prefetch(s.bwt.pointers + (r[x] >> s.bwt.block_shift));
            for (u64 x = 0; x < e - a; x++)
                if (v[a + x].pos)
                    s.bwt.fetch_block(r[x]);
            for (u64 x = 0; x < e - a; x++)
                if (v[a + x].pos) {
                    c[x] = s.bwt.sym_in(r[x], in[x]);
                    __builtin_prefetch(s.bwt.supers + (r[x] / RSB) * 256 + c[x]);
                }
            for (u64 x = 0; x < e - a; x++)
                if (v[a + x].pos)
                    r[x] = s.h.C[c[x]] + s.bwt.head(c[x], r[x]) + in[x];
        }
        for (u64 x = a; x < e; x++)
            v[n0 + x] = v[x].pos ? Sample{r[x - a], v[x].pos - S} : Sample{~0ULL, 0};  // nothing before position 0
    }
    // the last positions of the text, after the last old sample
    const u64 last = (n - 1) / S * S;
    if (last % s.h.s) {
        u64 r = s.h.C[0xFA], p = n - 1;
        if (s.h.C[0xFB] - r != 1)
            throw std::runtime_error("terminator is not unique");
        while (p > last) {
            r = s.lf(r);
            p--;
        }
        v.push_back({r, p});
    }
    __gnu_parallel::sort(v.begin(), v.end(), [](const Sample& a, const Sample& b) { return a.row < b.row; });
    while (!v.empty() && v.back().row == ~0ULL)
        v.pop_back();
    expect_samples(v, n, S);
}

// wt.bin again with the marks of samples v before the runs of every block; returns it, its size in bytes
static u8* blocks_with_marks(const Shard& s, const std::vector<Sample>& v, u64& bytes) {
    const u64 n = s.h.n, R = s.bwt.block_rows, nb = rl_blocks(n, R), hs = rl_supers(n) * 256 * 8;
    std::vector<u64> f(nb + 1);  // first sample of every block
#pragma omp parallel for schedule(static)
    for (u64 b = 0; b <= nb; b++)
        f[b] =
            std::lower_bound(v.begin(), v.end(), b * R, [](const Sample& a, u64 r) { return a.row < r; }) - v.begin();
    auto old = [&](u64 b) {
        return s.bwt.block_runs(b * R);
    };
    auto olen = [&](u64 b) -> u64 {
        const u8* p = old(b);
        const uint32_t nr = ((const uint16_t*)p)[0], ns = ((const uint16_t*)p)[1];
        return 4 + 2 * ns + RunLengthBwt::run_bytes(nr, std::min(R, n - b * R), p + 4 + 2 * ns);
    };
    auto mlen = [&](u64 b) -> u64 {
        return 12 + ((f[b + 1] - f[b] + 1) & ~1ULL);
    };
    std::vector<uint32_t> bp(nb);  // where every block starts, in units of 16 bytes
    u64 tot = 0;
    {
        std::vector<uint32_t> z(nb);
#pragma omp parallel for schedule(static)
        for (u64 b = 0; b < nb; b++)
            z[b] = (uint32_t)((mlen(b) + olen(b) + 15) / 16);
        for (u64 b = 0; b < nb; b++) {
            if (tot >> 32)
                throw std::runtime_error("over 64 GB");
            bp[b] = (uint32_t)tot;
            tot += z[b];
        }
    }
    const u64 o2 = hs + (nb * 4 + 15) / 16 * 16;
    bytes = o2 + tot * 16 + 512;
    u8* p = big_alloc(bytes);
    memcpy(p, s.wt.p, hs);
    memcpy(p + hs, bp.data(), nb * 4);
#pragma omp parallel for schedule(static)
    for (u64 b = 0; b < nb; b++) {
        u8* q = p + o2 + (u64)bp[b] * 16;
        RunLengthBwt::Marks* k = (RunLengthBwt::Marks*)q;
        k->base = (uint32_t)f[b];
        uint32_t c = 0;
        for (int x = 0; x < 4; x++) {  // the low byte of every sampled row, by quarter of the block
            while (f[b] + c < f[b + 1] && ((v[f[b] + c].row & (R - 1)) >> 8) == (u64)x) {
                k->lo[c] = (u8)v[f[b] + c].row;
                c++;
            }
            k->q[x] = (uint16_t)c;
        }
        memcpy(q + mlen(b), old(b), olen(b));
    }
    return p;
}

int main(int argc, char** argv) {
    if (argc < 3)
        return 1;
    const std::string d = argv[1];
    const int T = atoi(argv[2]);
    const double t0 = now();
    omp_set_num_threads(T);
    Shard s;
    s.open(d, false);
    const u64 n = s.h.n, S = argc > 3 ? strtoull(argv[3], nullptr, 10) : s.h.s;
    const bool thin = s.h.rl_marks;
    if (thin && (!S || S % s.h.s || S >= 65536)) {
        fprintf(stderr, "needs a multiple of stride %llu below 65536\n", (unsigned long long)s.h.s);
        return 1;
    }
    if (!thin && (!s.mark_count || (S != s.h.s && S * 2 != s.h.s))) {
        fprintf(stderr, "needs mk8.bin (ilogs_compact); stride %llu or half\n", (unsigned long long)s.h.s);
        return 1;
    }
    if (s.bwt.block_rows != 1024) {
        fprintf(stderr, "needs blocks of 1024 rows (the marks of a block have four quarters)\n");
        return 1;
    }
    std::vector<Sample> v;
    u64 bytes = 0;
    u8* p;
    try {
        v = thin ? thinned_samples(s, S) : marked_samples(s);
        if (S != s.h.s && !thin)
            add_samples_between(s, S, v);
        if (v.size() >> 32)
            return 1;
        p = blocks_with_marks(s, v, bytes);
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    const u64 m = v.size();
    u64 sb = 1;  // bytes per position
    while ((1ULL << (8 * sb)) <= n / S)
        sb++;
    std::vector<u8> sp(m * sb + 8, 0);
#pragma omp parallel for schedule(static)
    for (u64 x = 0; x < m; x++)
        for (u64 y = 0; y < sb; y++)
            sp[x * sb + y] = (u8)(v[x].pos / S >> (8 * y));
    Header h = s.h;
    h.s = S;
    h.samp_unit = (uint32_t)S;
    h.sb = sb;
    h.rl_marks = 1;
    // all three files are complete before one of them replaces the old one
    auto wr = [&](const char* name, const void* q, u64 z) {
        const std::string g = d + name + ".tmp";
        FILE* o = fopen(g.c_str(), "wb");
        const bool ok = o && fwrite(q, 1, z, o) == z;
        if (!o || fclose(o) || !ok) {
            fprintf(stderr, "write %s failed\n", name);
            exit(1);
        }
    };
    wr("/wt.bin", p, bytes);
    wr("/samp.bin", sp.data(), m * sb);
    wr("/hdr.bin", &h, sizeof(h));
    for (const char* x : {"/wt.bin", "/samp.bin", "/hdr.bin"})
        if (rename((d + x + ".tmp").c_str(), (d + x).c_str())) {
            perror(x);
            exit(1);
        }
    unlink((d + "/mk8.bin").c_str());
    printf("{\"stride\": %llu, \"samples\": %llu, \"wt_bytes\": %llu, \"samples_bytes\": %llu, \"seconds\": %.1f}\n",
           (unsigned long long)S, (unsigned long long)m, (unsigned long long)bytes, (unsigned long long)(m * sb),
           now() - t0);
}
