// fsx_anchor SHARD THREADS K W
// Writes an.bin (Shard::an_*): positions chosen by content. In every window of W consecutive K-byte strings the one with the smallest hash (the
// leftmost on ties) is an anchor (a minimizer); its position is stored under its content. A pattern of at least K + W - 1 bytes contains a
// whole window, whose anchor is stored for every occurrence of the pattern: one lookup finds them all, whatever the alignment.
// About 2 / (W + 1) of all positions. Strings with more than LIM entries keep LIM + 1 (recognised as too common, never used).
#include "fsx.hpp"
#include <parallel/algorithm>
using namespace fsx;
int main(int argc, char** argv) {
    if (argc < 5) return 1;
    setenv("FSX_RAW_TEXT", "1", 1);
    const std::string dir = argv[1]; const int T = atoi(argv[2]); const uint32_t K = atoi(argv[3]), W = atoi(argv[4]);
    if (K < 8 || K > 32 || W < 2 || W > 512) { fprintf(stderr, "K 8 to 32, W 2 to 512\n"); return 1; }
    omp_set_num_threads(T); unlink((dir + "/an.bin").c_str());
    Shard s; s.open(dir, false);
    const u64 n = s.text.end(), CH = 1 << 22, LIM = getenv("FSX_AN_LIM") ? strtoull(getenv("FSX_AN_LIM"), nullptr, 10) : 1024; const double t0 = now();
    if (n < K + W) return 1;
    struct E { u64 k, p; };
    const u64 nw = n - K - W + 2, nc = (nw + CH - 1) / CH;  // windows start at 0 .. nw - 1
    std::vector<std::vector<E>> per(nc);
#pragma omp parallel for schedule(dynamic, 1)
    for (u64 c = 0; c < nc; c++) {
        const u64 a = c * CH, e = std::min(nw, a + CH), a0 = a ? a - 1 : 0;  // one window earlier: its anchor belongs to the previous chunk
        std::string t; s.text.copy(a0, e - a0 + K + W - 2, t); std::vector<u32> off; an_select((const u8*)t.data(), t.size(), K, W, off);
        u64 skip = ~0ULL; if (a) { std::vector<u32> o1; an_select((const u8*)t.data(), K + W - 1, K, W, o1); skip = o1[0]; }
        auto& o = per[c]; o.reserve(off.size());
        for (u32 x : off) if (x != skip) o.push_back({an_key((const u8*)t.data() + x, K), a0 + x});
    }
    std::vector<E> v; { u64 z = 0; std::vector<u64> o; for (auto& x : per) { o.push_back(z); z += x.size(); } v.resize(z);
#pragma omp parallel for schedule(dynamic, 1)
      for (u64 c = 0; c < nc; c++) { std::copy(per[c].begin(), per[c].end(), v.begin() + o[c]); std::vector<E>().swap(per[c]); } }
    const u64 all = v.size(); const double t1 = now();
    auto less = [](const E& x, const E& y) { return x.k != y.k ? x.k < y.k : x.p < y.p; };
    __gnu_parallel::sort(v.begin(), v.end(), less);
    { u64 w = 0, st = 0, key = 0; for (u64 i = 0; i < all; i++) { const E x = v[i]; if (!i || x.k != key) { st = i; key = x.k; } if (i - st <= LIM) v[w++] = x; } v.resize(w); }
    const u64 m = v.size(); if (m >> 32) { fprintf(stderr, "over 2^32 anchors\n"); return 1; }
    uint32_t b = 8; while ((1ULL << b) * 64 < m && b < 31) b++;
    __gnu_parallel::sort(v.begin(), v.end(), [&](const E& x, const E& y) { const u64 p = x.k >> (48 - b), q = y.k >> (48 - b); return p != q ? p < q : x.p < y.p; });
    AnHeader h; h.k = K; h.w = W; h.b = b; h.nent = m; h.lim = LIM; h.all = all;
    std::vector<uint32_t> D((1ULL << b) + 2, 0); { u64 y = 0; for (u64 x = 0; x < 1ULL << b; x++) { D[x] = (uint32_t)y; while (y < m && v[y].k >> (64 - b) == x) y++; } D[1ULL << b] = (uint32_t)m; }
    const u64 nf = (m + 3) / 4 * 4; std::vector<uint16_t> F(nf, 0); std::vector<u8> P(m * 5 + 8, 0);
#pragma omp parallel for schedule(static)
    for (u64 i = 0; i < m; i++) F[i] = (uint16_t)(v[i].k >> (48 - b));
    for (int par = 0; par < 1; par++)  // 5-byte writes of neighbours do not overlap
#pragma omp parallel for schedule(static)
        for (u64 i = 0; i < m; i++) memcpy(&P[i * 5], &v[i].p, 5);
    const std::string fn = dir + "/an.bin"; FILE* f = fopen((fn + ".tmp").c_str(), "wb"); bool ok = f;
    ok = ok && fwrite(&h, sizeof(h), 1, f) == 1 && fwrite(D.data(), 4, D.size(), f) == D.size() && fwrite(F.data(), 2, nf, f) == nf && fwrite(P.data(), 1, P.size(), f) == P.size();
    const u64 bytes = f ? ftell(f) : 0; if (!f || fclose(f) || !ok) { fprintf(stderr, "write failed\n"); return 1; } rename((fn + ".tmp").c_str(), fn.c_str());
    printf("{\"k\": %u, \"w\": %u, \"anchors\": %llu, \"entries\": %llu, \"bytes\": %llu, \"select_s\": %.1f, \"seconds\": %.1f}\n", K, W, (unsigned long long)all, (unsigned long long)m, (unsigned long long)bytes, t1 - t0, now() - t0);
}
