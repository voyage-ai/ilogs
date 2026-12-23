// fsx_sets SHARD THREADS [check]: writes sets.bin (sets.hpp) from the documents of the rows (the file of fsx_build2 in FSX_DA_DIR, else from the index); needs ht.bin for the most frequent
// strings. check: compares it with the index. SET_ROWS: rows per block
#include "sets.hpp"
#include "events.hpp"
#include <fcntl.h>
using namespace fsx;
int main(int argc, char** argv) {
    if (argc < 3) return 1;
    setenv("FSX_RAW_TEXT", "1", 1); const std::string dir = argv[1]; const int T = atoi(argv[2]); omp_set_num_threads(T); const double t0 = now(); Shard s; s.open(dir, false); const u64 n = s.h.n, N = s.h.ndocs, B0 = getenv("SET_ROWS") ? atoll(getenv("SET_ROWS")) : 512, B = B0 ? B0 : 512, nw = (N + 63) / 64; const bool only = B0 == 0;  // SET_ROWS=0: only the bitmaps of frequent strings (rows.bin has the rest)
    if (argc > 3) { Sets S; S.open(dir, false, s); u64 bad = 0, rows = 0; const u64 b = S.h->block;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : bad, rows)
        for (int i = 0; i < (S.h->nblocks ? 4000 : 0); i++) { const u64 x = (u64)i * 0x9E3779B97F4A7C15ULL % S.h->nblocks; std::vector<u64> r, p; for (u64 y = x * b; y < std::min(n, x * b + b); y++) r.push_back(y); s.locate_rows(r, p); for (u64& y : p) y = s.doc_of(y); std::sort(p.begin(), p.end()); p.erase(std::unique(p.begin(), p.end()), p.end()); std::vector<u64> q; block_docs(S.d + S.at[x], [&](const uint32_t* v, uint32_t m) { q.insert(q.end(), v, v + m); }); bad += p != q; rows += r.size(); }
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : bad)
        for (u64 i = 0; i < S.h->ntop; i++) { EvSet a; a.size(N); const StTop& x = S.top[i]; for (u64 y = x.lo / b; y <= (x.hi - 1) / b; y++) if (S.h->nblocks && y * b >= x.lo && y * b + b <= x.hi) block_docs(S.d + S.at[y], [&](const uint32_t* v, uint32_t m) { for (uint32_t j = 0; j < m; j++) a.add(v[j]); }); else for (u64 r = std::max(x.lo, y * b); r < std::min(x.hi, y * b + b); r++) a.add(s.doc_of(s.locate(r))); u64 c = 0; for (u64 w : a.w) c += __builtin_popcountll(w); bad += c != x.docs || memcmp(a.w.data(), S.bm + i * nw, nw * 8); }
        printf("%lu rows, %lu frequent strings checked, %lu wrong\n", rows, S.h->ntop, bad); return bad != 0; }
    std::unique_ptr<RowDocs> dp; if (!only || !s.RT) dp.reset(new RowDocs(s, T)); const double t1 = now(); const u64 nb = only ? 0 : (n + B - 1) / B, TOP = std::max<u64>(n / (getenv("SET_TOP") ? atoll(getenv("SET_TOP")) : 3000), 8 * B); std::vector<StTop> top; std::vector<u64> bm; std::vector<size_t> order;
    {   std::vector<std::pair<u64, u64>> v;  // strings of the tree with that many rows
        if (s.HT) {
#pragma omp parallel for schedule(dynamic, 65536)
            for (u64 i = 0; i < s.HT->nslots; i++) { const HtSlot& z = s.HS[i]; if (!z.a || (((z.a & 255) << 28) | (z.b >> 36)) < TOP) continue; std::string t; s.text.copy(z.b & ((1ULL << 36) - 1), (z.a >> 21) & 8191, t); u64 lo = 0, hi = n; for (size_t k = t.size(); k-- > 0 && lo < hi;) s.bstep((u8)t[k], lo, hi);
#pragma omp critical
                v.push_back({lo, hi}); } }
        std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); bm.assign(v.size() * nw, 0);
        std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.first != b.first ? a.first < b.first : a.second > b.second; }); std::vector<std::vector<size_t>> sub(v.size()); std::vector<size_t> st; std::vector<u64> cnt(v.size());  // longer strings lie inside shorter ones: every row is read once
        for (size_t i = 0; i < v.size(); i++) { while (!st.empty() && v[st.back()].second <= v[i].first) st.pop_back(); if (!st.empty()) sub[st.back()].push_back(i); st.push_back(i); }
        for (size_t i = v.size(); i-- > 0;) { u64* m = &bm[i * nw]; std::vector<std::pair<u64, u64>> own; u64 at = v[i].first, c = 0; const auto gap = [&](u64 e) { for (; at < e; at += 65536) own.push_back({at, std::min(e, at + 65536)}); }; for (size_t k : sub[i]) { gap(v[k].first); at = v[k].second; } gap(v[i].second);
#pragma omp parallel if (own.size() > 16 || nw > 100000)
            {
#pragma omp for schedule(dynamic, 1)
              for (size_t k = 0; k < own.size(); k++) { static thread_local std::vector<uint32_t> d; if (!dp) s.docs_of(own[k].first, own[k].second, d); for (u64 r = own[k].first; r < own[k].second; r++) { const uint32_t x = dp ? (*dp)[r] : d[r - own[k].first]; const u64 b = 1ULL << (x & 63); if (!(__atomic_load_n(&m[x >> 6], __ATOMIC_RELAXED) & b)) __atomic_fetch_or(&m[x >> 6], b, __ATOMIC_RELAXED); } }
#pragma omp for schedule(static) reduction(+ : c)
              for (u64 w = 0; w < nw; w++) { for (size_t k : sub[i]) m[w] |= bm[k * nw + w]; c += __builtin_popcountll(m[w]); } }
            cnt[i] = c; }
        std::vector<size_t> o(v.size()); for (size_t i = 0; i < o.size(); i++) o[i] = i; std::sort(o.begin(), o.end(), [&](size_t a, size_t b) { return v[a] < v[b]; }); order = o; for (size_t i : o) top.push_back({v[i].first, v[i].second, cnt[i]}); }
    const double t2 = now(); const std::string out = dir + "/sets.bin"; const int fd = open((out + ".tmp").c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644); if (fd < 0) throw std::runtime_error("cannot write " + out);
    const auto put = [&](const void* p, u64 k, u64 o) { while (k) { const ssize_t w = pwrite(fd, p, std::min<u64>(k, 1 << 30), o); if (w <= 0) { perror("write"); exit(1); } p = (const u8*)p + w; k -= w; o += w; } };
    StHeader h{ST_MAGIC, n, N, B, nb, top.size(), 0, 0}; h.at_top = (sizeof h + (nb + 1) * 8 + 63) / 64 * 64; h.at_data = (h.at_top + top.size() * sizeof(StTop) + bm.size() * 8 + 63) / 64 * 64; put(top.data(), top.size() * sizeof(StTop), h.at_top);
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t i = 0; i < top.size(); i++) put(&bm[order[i] * nw], nw * 8, h.at_top + top.size() * sizeof(StTop) + i * nw * 8);
    std::vector<u64> at(nb + 1, 0); u64 e = 0; const u64 C = 1024, W = C * T * 8;  // C blocks per piece, W blocks at a time
    for (u64 a = 0; a < nb; a += W) { const u64 k = std::min(nb - a, W); std::vector<std::vector<u8>> o((k + C - 1) / C); std::vector<u64> to(o.size());
#pragma omp parallel
        { std::vector<uint32_t> v, t;
#pragma omp for schedule(dynamic, 1)
          for (size_t i = 0; i < o.size(); i++) for (u64 b = a + i * C; b < std::min(a + k, a + i * C + C); b++) { const u64 r0 = b * B, r1 = std::min(n, r0 + B); v.resize(r1 - r0); t.resize(r1 - r0); for (u64 r = r0; r < r1; r++) v[r - r0] = (*dp)[r];
              if (r1 - r0 < 256) std::sort(v.begin(), v.end()); else for (int sh = 0; sh < 32 && (N >> sh); sh += 9) { uint32_t c[513] = {}; for (uint32_t x : v) c[(x >> sh & 511) + 1]++; for (int j = 0; j < 512; j++) c[j + 1] += c[j]; for (uint32_t x : v) t[c[x >> sh & 511]++] = x; v.swap(t); }
              v.erase(std::unique(v.begin(), v.end()), v.end()); at[b] = o[i].size(); block_put(v.data(), (uint32_t)v.size(), o[i]); }
#pragma omp single
          for (size_t i = 0; i < o.size(); i++) { to[i] = e; e += o[i].size(); }
#pragma omp for schedule(dynamic, 1)
          for (size_t i = 0; i < o.size(); i++) { for (u64 b = a + i * C; b < std::min(a + k, a + i * C + C); b++) at[b] += to[i]; put(o[i].data(), o[i].size(), h.at_data + to[i]); } } }
    at[nb] = e; const char pad[64] = {}; put(pad, 64, h.at_data + e); put(at.data(), at.size() * 8, sizeof h); put(&h, sizeof h, 0); if (close(fd) || rename((out + ".tmp").c_str(), out.c_str())) { perror("rename"); return 1; }
    printf("{\"set_bytes\": %lu, \"frequent\": %zu, \"frequent_bytes\": %lu, \"rows_to_events_s\": %.1f, \"frequent_s\": %.1f, \"seconds\": %.1f}\n", h.at_data + e + 64, top.size(), bm.size() * 8, t1 - t0, t2 - t1, now() - t0);
}
