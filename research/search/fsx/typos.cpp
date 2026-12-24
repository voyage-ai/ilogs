// fsx_typos SHARD THREADS: writes typos.bin (typos.hpp) from the index and its text
#include "typos.hpp"
#include <omp.h>
#include <random>
using namespace fsx;
int main(int argc, char** argv) {
    if (argc < 3) return 1;
    const std::string dir = argv[1], out = argc > 3 ? argv[3] : dir; const int P = atoi(argv[2]); setenv("FSX_RAW_TEXT", "1", 1); Shard s; s.open(dir, false); if (s.h.arity != 1 || s.h.n >> 44) throw std::runtime_error("typos: needs the run-length index"); const double t0 = now(); const u64 n = s.h.n;
    const double per = getenv("TYPOS_BITS") ? atof(getenv("TYPOS_BITS")) : 0.34;  // bits of the filter per byte of text
    TyHeader h; h.n = n; h.words = ((u64)(n * per / 256) + 4) * 4; std::vector<u64> F(h.words, 0); std::vector<u8> num(256, 255), sy; for (int c = 0; c < 0xFA; c++) if (s.h.C[c + 1] > s.h.C[c] && s.h.code_len[c]) { num[c] = (u8)sy.size(); sy.push_back((u8)c); } const u64 S = h.syms = sy.size(), B = 1 << 22;
#pragma omp parallel num_threads(P)
    { std::string y; u64 q[32], b[32]; 
#pragma omp for schedule(dynamic, 1)
      for (u64 z = 0; z <= n / B; z++) { const u64 a = z * B; if (a + 1 >= n) continue; y.clear(); s.text.copy(a, std::min(B + 7, n - 1 - a), y); if (y.size() < 8) continue; const u64 m = y.size() - 7; const auto put = [&](u64 i) { if (!(__atomic_load_n(&F[q[i]], __ATOMIC_RELAXED) & b[i])) __atomic_fetch_or(&F[q[i]], b[i], __ATOMIC_RELAXED); };
        for (u64 i = 0; i < m; i++) { u64 w; memcpy(&w, &y[i], 8); if (i >= 32) put(i & 31); u32 x; q[i & 31] = Typos::place(w, h.words, x); x ^= w >> 32 & 255; q[i & 31] += x >> 6; b[i & 31] = 1ULL << (x & 63); __builtin_prefetch(&F[q[i & 31]], 1); } for (u64 i = 0; i < std::min<u64>(m, 32); i++) put(i); } }
    const double t1 = now(); u64 set = 0; for (u64 x : F) set += __builtin_popcountll(x);
    // the strings of 1, 2, 3 bytes and what comes before them, in the order of their numbers
    std::vector<uint32_t> at(1, 0); std::vector<TyNext> ent; std::vector<std::pair<u64, u64>> lv, nx; for (u8 c : sy) lv.push_back({s.h.C[c], s.h.C[c + 1]}); u64 bad = 0;
    for (int len = 1; len <= 3; len++) {  // lv: rows of all strings of len bytes, those that do not occur too
        // number of c + x: c * S^len + number of x
        nx.assign(len < 3 ? S * lv.size() : 0, {0, 0}); std::vector<std::vector<TyNext>> o(256); std::vector<std::vector<uint32_t>> cn(256); const u64 K = lv.size();
#pragma omp parallel for schedule(dynamic, 1) num_threads(P)
        for (int p = 0; p < 256; p++) for (u64 x = K * p / 256; x < K * (p + 1) / 256; x++) { uint32_t k = 0; if (lv[x].first < lv[x].second) for (u64 c = 0; c < S; c++) { u64 lo = lv[x].first, hi = lv[x].second; s.bstep(sy[c], lo, hi); if (lo >= hi) continue; k++; const u64 m = hi - lo; o[p].push_back({(uint32_t)lo, (uint32_t)m, (uint32_t)sy[c] << 24 | (uint32_t)(lo >> 32) << 12 | (uint32_t)(m >> 32)}); if (len < 3) nx[c * K + x] = {lo, hi}; } cn[p].push_back(k); }
        for (int p = 0; p < 256; p++) { ent.insert(ent.end(), o[p].begin(), o[p].end()); for (uint32_t k : cn[p]) at.push_back(at.back() + k); } lv.swap(nx); }
    h.ent = ent.size(); if (at.size() != Typos::firsts(S) || ent.size() >> 32) throw std::runtime_error("typos: too many strings"); if (at.size() & 1) at.push_back(at.back()); const double t2 = now();
    const u64 T = Typos::bytes(h); u8* m = big_alloc(T); memcpy(m, &h, 64); u8* w = m + 64; const auto add = [&](const void* p, u64 b) { memcpy(w, p, b); w += b; }; add(F.data(), 8 * h.words); add(num.data(), 256); add(at.data(), 4 * at.size()); add(ent.data(), ent.size() * sizeof(TyNext)); if (w != m + T) throw std::runtime_error("typos: size");
    Typos R; R.set(m); std::mt19937_64 rnd(7); std::string y; for (int i = 0; i < 1000000 && n > 20; i++) { const u64 p = rnd() % (n - 9); y.clear(); s.text.copy(p, 8, y); u64 v; u32 x; memcpy(&v, y.data(), 8); const u64 q = R.place(v, x); bad += !R.has(q, x, (u8)y[4]);  // look up a sample again
        const int l = 1 + i % 3; bool ok = true; for (int j = 0; j <= l; j++) ok &= num[(u8)y[j]] != 255; if (!ok || i >= 30000) continue; u64 lo = 0, hi = n; for (int j = l; j >= 0; j--) s.bstep((u8)y[j], lo, hi); const u64 z = R.id(v >> 8, l); bool got = false; for (u64 e = R.at[z]; e < R.at[z + 1]; e++) { const TyNext& t = R.e[e]; if (t.hi >> 24 == (u8)y[0]) got = ((u64)(t.hi >> 12 & 4095) << 32 | t.lo) == lo && ((u64)(t.hi & 4095) << 32 | t.n) == hi - lo; } bad += !got; }
    if (bad) throw std::runtime_error("typos: entries missing");
    const std::string f = out + "/typos.bin"; pwrite_all(f + ".tmp", m, T, std::min(P, 32)); rename((f + ".tmp").c_str(), f.c_str());
    printf("typos.bin %.2f GB: filter %.2f GB, %.0f%% of its bits set, in %.1f s; %.1fM short strings in %.1f s; written in %.1f s\n", T / 1e9, h.words * 8 / 1e9, 100. * set / (64. * h.words), t1 - t0, ent.size() / 1e6, t2 - t1, now() - t2);
}
