// fsx_embed SHARD THREADS [STRIDE]
// Moves the marks of the position samples (mk8.bin) into the blocks of the run-length BWT (wt.bin, RlView::Mk), so that locating a match reads one place per
// step instead of three. STRIDE (half the index's stride) also adds the samples in between, found by walking back from the existing ones. Rewrites wt.bin,
// hdr.bin (and samp.bin); removes mk8.bin. On an index whose marks are in the blocks already, STRIDE is a multiple of its stride: only those samples are kept (the last step of a build:
// searches take events from rows.bin and need no positions; the builders before it do).
#include "fsx.hpp"
#include <parallel/algorithm>
using namespace fsx;
int main(int argc, char** argv) {
    if (argc < 3) return 1;
    setenv("FSX_RAW_TEXT", "1", 1);
    const std::string d = argv[1]; const int T = atoi(argv[2]); const double t0 = now(); omp_set_num_threads(T);
    Shard s; s.open(d, false);
    const u64 n = s.h.n, S = argc > 3 ? strtoull(argv[3], nullptr, 10) : s.h.s;
    const bool thin = s.h.rl_marks; if (thin && (s.h.arity != 1 || !S || S % s.h.s || S >= 65536)) { fprintf(stderr, "needs a multiple of stride %llu below 65536\n", (unsigned long long)s.h.s); return 1; }
    if (!thin && (s.h.arity != 1 || !s.MB || (S != s.h.s && S * 2 != s.h.s))) { fprintf(stderr, "needs a run-length index with mk8.bin; stride %llu or half\n", (unsigned long long)s.h.s); return 1; }
    if (s.R.RBL != 1024) { fprintf(stderr, "needs blocks of 1024 rows (the marks of a block have four quarters)\n"); return 1; }
    struct E { u64 row, pos; };
    std::vector<E> v; if (thin) {
        std::vector<std::vector<E>> part(1024);
#pragma omp parallel for schedule(dynamic, 1)
        for (u64 c = 0; c < 1024; c++) for (u64 a = (n + 255) / 256 * c / 1024, e = (n + 255) / 256 * (c + 1) / 1024; a < e; a++) { uint32_t f, k; const u8* lo = s.marks_of(a << 8, f, k); for (uint32_t x = 0; x < k; x++) { const u64 p = get_sample(s.samp.p + (u64)(f + x) * s.h.sb, s.h.sb) * s.h.samp_unit; if (p % S == 0) part[c].push_back({a << 8 | lo[x], p}); } }
        for (auto& x : part) { v.insert(v.end(), x.begin(), x.end()); std::vector<E>().swap(x); } if (v.size() != (n - 1) / S + 1) { fprintf(stderr, "samples: %zu, expected %llu\n", v.size(), (unsigned long long)((n - 1) / S + 1)); return 1; } }
    const u64 n0 = thin ? v.size() : s.MB[(n >> 8) + 1]; if (!thin) { v.resize(n0);
#pragma omp parallel for schedule(static)
    for (u64 b = 0; b < (n >> 8) + 1; b++) for (uint32_t x = s.MB[b]; x < s.MB[b + 1]; x++) v[x] = {b << 8 | s.MO[x], get_sample(s.samp.p + (u64)x * s.h.sb, s.h.sb) * s.h.samp_unit}; }
    if (S != s.h.s && !thin) {
        v.resize(2 * n0);
        constexpr u64 G = 32;
#pragma omp parallel for schedule(dynamic, 64)
        for (u64 g = 0; g < (n0 + G - 1) / G; g++) {
            const u64 a = g * G, e = std::min(n0, a + G); u64 r[G], in[G]; u8 c[G];
            for (u64 x = a; x < e; x++) r[x - a] = v[x].row;
            for (u64 k = 0; k < S; k++) {
                for (u64 x = 0; x < e - a; x++) if (v[a + x].pos) __builtin_prefetch(s.R.bp + (r[x] >> s.R.sh));
                for (u64 x = 0; x < e - a; x++) if (v[a + x].pos) s.R.pf2(r[x]);
                for (u64 x = 0; x < e - a; x++) if (v[a + x].pos) { c[x] = s.R.sym_in(r[x], in[x]); __builtin_prefetch(s.R.st + (r[x] / RSB) * 256 + c[x]); }
                for (u64 x = 0; x < e - a; x++) if (v[a + x].pos) r[x] = s.h.C[c[x]] + s.R.head(c[x], r[x]) + in[x];
            }
            for (u64 x = a; x < e; x++) v[n0 + x] = v[x].pos ? E{r[x - a], v[x].pos - S} : E{~0ULL, 0};
        }
        // the last positions of the text, after the last old sample
        const u64 last = (n - 1) / S * S; if (last % s.h.s) { u64 r = s.h.C[0xFA], p = n - 1; if (s.h.C[0xFB] - r != 1) { fprintf(stderr, "terminator is not unique\n"); return 1; } while (p > last) { r = s.lf(r); p--; } v.push_back({r, p}); }
        __gnu_parallel::sort(v.begin(), v.end(), [](const E& a, const E& b) { return a.row < b.row; });
        while (!v.empty() && v.back().row == ~0ULL) v.pop_back();
        if (v.size() != (n - 1) / S + 1) { fprintf(stderr, "samples: %zu, expected %llu\n", v.size(), (unsigned long long)((n - 1) / S + 1)); return 1; }
    }
    const u64 m = v.size(), R = s.R.RBL, nb = rl_blocks(n, R), hs = rl_supers(n) * 256 * 8; if (m >> 32) return 1;
    std::vector<u64> f(nb + 1); // first sample of every block
#pragma omp parallel for schedule(static)
    for (u64 b = 0; b <= nb; b++) f[b] = std::lower_bound(v.begin(), v.end(), b * R, [](const E& a, u64 r) { return a.row < r; }) - v.begin();
    auto old = [&](u64 b) { return s.R.block(b * R); };
    auto olen = [&](u64 b) -> u64 { const u8* p = old(b); const uint32_t nr = ((const uint16_t*)p)[0], ns = ((const uint16_t*)p)[1]; return 4 + 2 * ns + (nr == 0xFFFF ? std::min(R, n - b * R) : 2 * nr); };
    auto mlen = [&](u64 b) -> u64 { return 12 + ((f[b + 1] - f[b] + 1) & ~1ULL); };
    std::vector<uint32_t> bp(nb); u64 tot = 0;
    { std::vector<uint32_t> z(nb);
#pragma omp parallel for schedule(static)
      for (u64 b = 0; b < nb; b++) z[b] = (uint32_t)((mlen(b) + olen(b) + 15) / 16);
      for (u64 b = 0; b < nb; b++) { if (tot >> 32) { fprintf(stderr, "over 64 GB\n"); return 1; } bp[b] = (uint32_t)tot; tot += z[b]; } }
    const u64 o2 = hs + (nb * 4 + 15) / 16 * 16, bytes = o2 + tot * 16 + 512; u8* p = big_alloc(bytes);
    memcpy(p, s.wt.p, hs); memcpy(p + hs, bp.data(), nb * 4);
#pragma omp parallel for schedule(static)
    for (u64 b = 0; b < nb; b++) {
        u8* q = p + o2 + (u64)bp[b] * 16; RlView::Mk* k = (RlView::Mk*)q; k->base = (uint32_t)f[b]; uint32_t c = 0;
        for (int x = 0; x < 4; x++) { while (f[b] + c < f[b + 1] && ((v[f[b] + c].row & (R - 1)) >> 8) == (u64)x) { k->lo[c] = (u8)v[f[b] + c].row; c++; } k->q[x] = (uint16_t)c; }
        memcpy(q + mlen(b), old(b), olen(b));
    }
    u64 sb = 1; while ((1ULL << (8 * sb)) <= n / S) sb++;
    std::vector<u8> sp(m * sb + 8, 0);
#pragma omp parallel for schedule(static)
    for (u64 x = 0; x < m; x++) for (u64 y = 0; y < sb; y++) sp[x * sb + y] = (u8)(v[x].pos / S >> (8 * y));
    Header h = s.h; h.s = S; h.samp_unit = (uint32_t)S; h.sb = sb; h.rl_marks = 1;
    auto wr = [&](const char* name, const void* q, u64 z) { const std::string g = d + name + ".tmp"; FILE* o = fopen(g.c_str(), "wb"); const bool ok = o && fwrite(q, 1, z, o) == z; if (!o || fclose(o) || !ok) { fprintf(stderr, "write %s failed\n", name); exit(1); } };
    wr("/wt.bin", p, bytes); wr("/samp.bin", sp.data(), m * sb); wr("/hdr.bin", &h, sizeof(h));
    for (const char* x : {"/wt.bin", "/samp.bin", "/hdr.bin"}) rename((d + x + ".tmp").c_str(), (d + x).c_str());
    unlink((d + "/mk8.bin").c_str());
    printf("{\"stride\": %llu, \"samples\": %llu, \"wt_bytes\": %llu, \"samples_bytes\": %llu, \"seconds\": %.1f}\n", (unsigned long long)S, (unsigned long long)m, (unsigned long long)bytes, (unsigned long long)(m * sb), now() - t0);
}
