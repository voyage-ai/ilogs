// fsx_starts SHARD THREADS: writes starts.bin (starts.hpp) from the index alone
#include "fsx.hpp"
using namespace fsx;
int main(int argc, char** argv) {
    if (argc < 3) return 1;
    const std::string dir = argv[1]; const int P = atoi(argv[2]); const u64 T = getenv("STARTS_T") ? atoll(getenv("STARTS_T")) : 32; std::vector<u32> lens{4, 6, 8, 10, 12, 16, 20, 24, 32}; if (const char* x = getenv("STARTS_LENS")) { lens.clear(); for (; *x; x += *x == ',') lens.push_back((u32)strtoul(x, (char**)&x, 10)); }
    setenv("FSX_RAW_TEXT", "1", 1); Shard s; s.open(dir, false); for (auto* r : {&s.wt, &s.samp}) madvise(r->p, r->n, MADV_NORMAL); if (s.h.arity != 1 || s.h.n >> 36) throw std::runtime_error("starts: needs the run-length index with fewer than 2^36 bytes"); const double t0 = now();
    SbHeader h; h.n = s.h.n; h.T = T; for (u32 L : lens) h.lens |= 1ULL << L; const u32 most = lens.back();
    struct St { u64 lo, hi; u32 k; u8 t[32]; }; struct E { u64 g, a, b; };  // t: the string, at the end of t
    const auto kids = [&](const St& x, std::vector<St>& o) { const auto put = [&](u8 c) { St y; y.lo = x.lo; y.hi = x.hi; s.bstep(c, y.lo, y.hi); if (y.hi - y.lo < T) return; y.k = x.k + 1; memcpy(y.t + 32 - x.k, x.t + 32 - x.k, x.k); y.t[31 - x.k] = c; o.push_back(y); };
        if (x.hi - x.lo > 4096) { for (int c = 0; c < 256; c++) if (s.h.code_len[c]) put((u8)c); return; }
        bool seen[256] = {}; for (u64 a = x.lo; a < x.hi;) { const u64 B = a / s.R.RBL * s.R.RBL, e = std::min(x.hi, B + s.R.RBL); const u8* b = s.R.block(a); const u32 nr = ((const uint16_t*)b)[0]; const u8* H = b + 4 + 2 * ((const uint16_t*)b)[1];
            if (nr == 0xFFFF) for (u64 i = a; i < e; i++) seen[H[i - B]] = true; else { u32 at, k = RlView::find_run(H + nr, nr, (u32)(a - B), at); for (; k < nr && B + at < e; k++) { seen[H[k]] = true; at += H[nr + k] + 1u; } } a = e; }
        for (int c = 0; c < 256; c++) if (seen[c]) put((u8)c); };
    std::vector<St> top(1); top[0].lo = 0; top[0].hi = s.h.n; top[0].k = 0; std::vector<std::vector<E>> all(P); const auto keep = [&](const St& x, std::vector<St>& w) { if (x.k <= 32 && h.lens >> x.k & 1 && x.hi - x.lo < Starts::MOST) w.push_back(x); };
    const auto flush = [&](std::vector<St>& w, std::vector<E>& o) { std::vector<u64> r, p; for (auto& x : w) r.push_back(x.lo); s.locate_rows(r, p); for (size_t i = 0; i < w.size(); i++) { const St& x = w[i]; const u64 g = Starts::hash(x.t + 32 - x.k, x.k); o.push_back({g, (g & Starts::MOST) << 36 | x.lo, (x.hi - x.lo) << 36 | p[i]}); } w.clear(); };
    std::vector<St> w0; for (int d = 0; d < 3 && d < (int)most; d++) { std::vector<St> nx;
#pragma omp parallel num_threads(P)
        { std::vector<St> o;
#pragma omp for schedule(dynamic, 16)
          for (size_t i = 0; i < top.size(); i++) kids(top[i], o);
#pragma omp critical
          nx.insert(nx.end(), o.begin(), o.end()); }
        top.swap(nx); for (auto& x : top) keep(x, w0); }
    flush(w0, all[0]);
#pragma omp parallel num_threads(P)
    { std::vector<St> st, w; auto& o = all[omp_get_thread_num()];
#pragma omp for schedule(dynamic, 4)
      for (size_t i = 0; i < top.size(); i++) { st.push_back(top[i]); while (!st.empty()) { const St x = st.back(); st.pop_back(); const size_t a = st.size(); kids(x, st); for (size_t j = a; j < st.size();) { keep(st[j], w); if (st[j].k >= most) { st[j] = st.back(); st.pop_back(); } else j++; } if (w.size() >= 512) flush(w, o); } }
      flush(w, o); }
    for (auto& v : all) h.ent += v.size(); h.lines = h.ent * 10 / 33 + 2; const double t1 = now(); const u64 B = 64 + h.lines * 64; u8* m = big_alloc(B); memcpy(m, &h, 64); SbSlot* S = (SbSlot*)(m + 64);  // slots 0.82 full
#pragma omp parallel for schedule(dynamic, 1) num_threads(P)
    for (int t = 0; t < P; t++) for (auto& e : all[t]) for (u64 x = 4 * reduce(e.g, h.lines);; x = x + 1 == 4 * h.lines ? 0 : x + 1) { u64 z = 0; if (__atomic_compare_exchange_n(&S[x].b, &z, e.b, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) { S[x].a = e.a; break; } }
    const double t2 = now(); u64 bad = 0; Starts R; R.h = &h; R.S = S; for (u32 L = 32; L >= 4; L--) if (h.lens >> L & 1) R.len[R.nlen++] = L;  // look up a sample again
#pragma omp parallel for schedule(dynamic, 1) num_threads(P) reduction(+ : bad)
    for (int t = 0; t < P; t++) for (size_t i = 0; i < all[t].size(); i += 1009) { const E& e = all[t][i]; bool ok = false; for (u64 x = 4 * reduce(e.g, h.lines); S[x].b; x = x + 1 == 4 * h.lines ? 0 : x + 1) ok |= S[x].a == e.a && S[x].b == e.b; bad += !ok; }
    if (bad) throw std::runtime_error("starts: entries missing");
    const std::string f = dir + "/starts.bin"; pwrite_all(f + ".tmp", m, B, std::min(P, 32)); rename((f + ".tmp").c_str(), f.c_str());
    printf("starts.bin %.2f GB: %.1fM strings with %llu matches or more; found in %.1f s, table %.1f s, written %.1f s\n", B / 1e9, h.ent / 1e6, (long long unsigned)T, t1 - t0, t2 - t1, now() - t2);
}
