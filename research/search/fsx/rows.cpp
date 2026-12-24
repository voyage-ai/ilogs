// fsx_rows SHARD THREADS [DOCS]: writes rows.bin (rows.hpp) from the index alone. DOCS: a file with the event of every row (u32), else they are computed (events.hpp)
#include "events.hpp"
#include <memory>
using namespace fsx;
static const u64 SHORT = getenv("ROWS_SHORT") ? atoi(getenv("ROWS_SHORT")) : 8, EVERY = getenv("ROWS_EVERY") ? atoi(getenv("ROWS_EVERY")) : 32, LEAST = 3, FAR = 4000;  // runs shorter than SHORT have own entries; one 4-byte string of EVERY too; pieces of LEAST rows or more; most steps
struct Run { u8 c; u64 a, e; };
struct Bwt { const Shard& s;
    // runs of rows [lo, hi), cut there
    void runs(u64 lo, u64 hi, std::vector<Run>& o) const { o.clear(); const auto put = [&](u8 c, u64 a, u64 e) { if (!o.empty() && o.back().c == c) o.back().e = e; else o.push_back({c, a, e}); };
        while (lo < hi) { const u64 Z = s.R.RBL, B = lo / Z * Z, E = std::min(hi, B + Z); const u8* b = s.R.block(lo); const u32 nr = ((const uint16_t*)b)[0]; const u8* H = b + 4 + 2 * ((const uint16_t*)b)[1];
            if (nr == 0xFFFF) for (u64 i = lo; i < E; i++) put(H[i - B], i, i + 1); else { const u8* L = H + nr; u32 at, k = RlView::find_run(L, nr, (u32)(lo - B), at); for (u64 i = lo; i < E; k++) { const u64 z = std::min(E, B + at + L[k] + 1); put(H[k], i, z); at += L[k] + 1; i = z; } }
            lo = E; } }
    u64 back(u8 c, u64 i) const { return s.h.C[c] + s.R.rank(c, i); } };
static inline u64 bits(const std::vector<u64>& m, u64 a, u32 n) { const u64 w = a >> 6; const u32 k = a & 63; u64 x = m[w] >> k; if (k) x |= m[w + 1] << (64 - k); return n >= 64 ? x : x & ((1ULL << n) - 1); }
static inline void fill(std::vector<u64>& m, u64 a, u64 e) { while (a < e) { const u64 z = std::min(e, (a | 63) + 1); __atomic_fetch_or(&m[a >> 6], (z - a == 64 ? ~0ULL : ((1ULL << (z - a)) - 1) << (a & 63)), __ATOMIC_RELAXED); a = z; } }
int main(int argc, char** argv) {
    if (argc < 3) return 1;
    setenv("ILOGS_NOROWS", "1", 1); setenv("ILOGS_NOSTARTS", "1", 1); struct Ln { u64 own[RT_LW], st[RT_LW], e, p; };  // a line while it is built
    const std::string dir = argv[1]; const int T = atoi(argv[2]); omp_set_num_threads(T); Shard s; s.open(dir, false); for (auto* r : {&s.wt, &s.samp, &s.doff}) madvise(r->p, r->n, MADV_NORMAL); if (s.h.arity != 1) throw std::runtime_error("rows: needs the run-length index");
    const u64 n = s.h.n; double t0 = now(); const auto say = [&](const char* w) { fprintf(stderr, "rows: %s %.1f s\n", w, now() - t0); t0 = now(); };
    Region file; std::unique_ptr<RowDocs> own; const u32* da; if (argc > 3) { file.open_file(argv[3], false); madvise(file.p, file.n, MADV_NORMAL); if (file.n != n * 4) throw std::runtime_error("DOCS has another size"); da = (const u32*)file.p; } else { own.reset(new RowDocs(s, T)); da = own->p; } say("events of the rows");
    const Bwt W{s}; std::vector<u64> X(n / 64 + 5, 0); const u64 nb = (n + 1023) / 1024;  // X: rows with own entries that pieces may point at
#pragma omp parallel
    { std::vector<Run> r;
#pragma omp for schedule(dynamic, 1024)
      for (u64 b = 0; b < nb; b++) { const u64 a = b * 1024, e = std::min(n, a + 1024), lo = a - std::min(a, SHORT); W.runs(lo, std::min(n, e + SHORT), r); for (auto& x : r) if (x.e > a && x.a < e && (x.e - x.a < SHORT || x.c >= 0xFA)) fill(X, std::max(a, x.a), std::min(e, x.e)); } }
    fill(X, s.h.C[0xFA], n);  // the first bytes of the events: a step back leads to the event before
    say("short runs");
    {   struct St { u64 lo, hi; u32 g, k; }; std::vector<St> top;  // strings of 4 bytes with SHORT to n / 4096 rows, one in EVERY
        const auto down = [&](St x, std::vector<St>& o) { for (int c = 0; c < 0xFA; c++) { u64 lo = x.lo, hi = x.hi; s.bstep((u8)c, lo, hi); if (hi - lo >= SHORT) o.push_back({lo, hi, x.g << 8 | (u32)c, x.k + 1}); } };
        { std::vector<St> one; down({0, n, 0, 0}, one); for (auto& x : one) down(x, top); }
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < top.size(); i++) { std::vector<St> a, b; down(top[i], a); for (auto& x : a) { b.clear(); down(x, b); for (auto& y : b) if (y.hi - y.lo <= n / 4096 && (y.g * 0x9E3779B97F4A7C15ULL >> 32) % EVERY == 0) fill(X, y.lo, y.hi); } } }
    say("chosen strings");
    RtHeader h; h.n = n; h.ndocs = s.h.ndocs; h.lines = (n + RowTab::LR - 1) / RowTab::LR; h.w = 64 - __builtin_clzll(std::max<u64>(s.h.ndocs, 2) - 1); std::vector<Ln> L(h.lines); constexpr u64 CH = 2048; std::vector<std::vector<u64>> pc((h.lines + CH - 1) / CH); std::atomic<u64> far{0}, steps{0};
#pragma omp parallel
    { struct J { u64 row, at; u32 n, k; }; std::vector<J> todo; std::vector<Run> r; struct Pc { u32 row, n; u64 at; }; std::vector<Pc> v; u64 st = 0, fr = 0;
#pragma omp for schedule(dynamic, 1)
      for (size_t c = 0; c < pc.size(); c++) { auto& out = pc[c]; for (u64 l = c * CH; l < std::min(h.lines, (c + 1) * CH); l++) {
          const u64 a = l * RowTab::LR, e = std::min(n, a + RowTab::LR); Ln& x = L[l]; x = Ln(); v.clear(); const auto mine = [&](u64 row, u32 m) { for (u64 i = row - a; m--; i++) x.own[i >> 6] |= 1ULL << (i & 63); };
          // rows [row, row + m) of the line have the events of rows at ..: own entries there end the walk, the rest goes on
          const auto look = [&](u64 row, u64 at, u32 m, u32 k) { for (u32 i = 0; i < m;) { const bool on = bits(X, at + i, 1); u32 len = 0; while (i + len < m) { const u32 q = std::min(64u, m - i - len); const u64 b = bits(X, at + i + len, q) ^ (on ? ~0ULL >> (64 - q) : 0); if (b) { len += __builtin_ctzll(b); break; } len += q; }
                  if (on) { if (!k || len < LEAST) mine(row + i, len); else v.push_back({(u32)(row + i - a), len, at + i}); }
                  else { W.runs(at + i, at + i + len, r); for (auto& y : r) { const u32 z = (u32)(y.e - y.a); const u64 w = row + (y.a - at); if (z < LEAST || k >= FAR) { mine(w, z); fr += k >= FAR ? z : 0; } else { todo.push_back({w, W.back(y.c, y.a), z, k + 1}); st++; } } }
                  i += len; } };
          look(a, a, (u32)(e - a), 0); while (!todo.empty()) { const J j = todo.back(); todo.pop_back(); look(j.row, j.at, j.n, j.k); }
          std::sort(v.begin(), v.end(), [](const Pc& a, const Pc& b) { return a.row < b.row; }); u32 end = ~0u; u64 to = 0; for (auto& p : v) { if (p.row != end || p.at != to) { x.st[p.row >> 6] |= 1ULL << (p.row & 63); out.push_back(p.at); } end = p.row + p.n; to = p.at + p.n; } } }
      far += fr; steps += st; }
    say("pieces"); std::vector<u64> pb(pc.size() + 1, 0); for (size_t c = 0; c < pc.size(); c++) pb[c + 1] = pb[c] + pc[c].size(); u64 ne = 0, np = 0; for (auto& x : L) { x.e = ne; x.p = np; for (u32 j = 0; j < RT_LW; j++) { ne += __builtin_popcountll(x.own[j]); np += __builtin_popcountll(x.st[j]); } } h.ne = ne; h.np = np; if (np != pb.back()) throw std::runtime_error("rows: pieces");
    std::vector<RtLine> Z(h.lines); std::vector<std::vector<RtBits>> ov(pc.size());  // the lines as stored
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t c = 0; c < pc.size(); c++) for (u64 l = c * CH; l < std::min(h.lines, (c + 1) * CH); l++) { const Ln& x = L[l]; RtLine& z = Z[l]; memset(&z, 0, sizeof z); memcpy(z.e, &x.e, 5); memcpy(z.p, &x.p, 5); u32 k = 0; u64 own = 0, prev = 0; bool low = false;
        for (u32 j = 0; j < RT_LW && k <= RT_K; j++) { const u64 o = x.own[j]; for (u64 m = x.st[j] | ((o ^ (o << 1 | prev)) & o); m && k <= RT_K; m &= m - 1) { const u32 r = 64 * j + __builtin_ctzll(m); if (k == RT_K) { k++; break; } if (k) z.at[k - 1] = (u8)r; if (r >= 256 && !low) { z.low = (u8)k; low = true; } own |= (u64)(o >> (r & 63) & 1) << k; k++; } prev = o >> 63; }
        if (!low) z.low = (u8)k; z.k = (u8)k; if (k > RT_K) { memset(z.at, 0, sizeof z.at); z.k = 255; const u64 at = ov[c].size(); memcpy(z.at, &at, 5); RtBits b; memcpy(b.own, x.own, sizeof b.own); memcpy(b.st, x.st, sizeof b.st); ov[c].push_back(b); } else memcpy(z.own, &own, 6); }
    std::vector<u64> ob(pc.size() + 1, 0); for (size_t c = 0; c < pc.size(); c++) ob[c + 1] = ob[c] + ov[c].size(); h.over = ob.back(); const u32 pw = RowTab::bits(h.ne);
    const std::string f = dir + "/rows.bin"; const u64 B = RowTab::bytes(h); const int fd = ::open((f + ".tmp").c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644); if (fd < 0 || ftruncate(fd, B)) throw std::runtime_error("cannot write " + f); u8* m = big_alloc(B); memcpy(m, &h, sizeof h); u8 *P = m + RowTab::at_p(h), *E = m + RowTab::at_e(h);
    const auto entry = [&](u64 row) { const Ln& x = L[row / RowTab::LR]; const u32 i = row % RowTab::LR; u64 e = x.e; for (u32 j = 0; j < i / 64; j++) e += __builtin_popcountll(x.own[j]); return e + __builtin_popcountll(x.own[i / 64] & ((1ULL << (i & 63)) - 1)); };
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t c = 0; c < pc.size(); c++) { const u64 a = c * CH, e = std::min(h.lines, a + CH); for (u64 l = a; l < e; l++) if (Z[l].k == 255) { const u64 y = RowTab::get5(Z[l].at) + ob[c]; memcpy(Z[l].at, &y, 5); } memcpy(m + sizeof h + a * sizeof(RtLine), &Z[a], (e - a) * sizeof(RtLine)); if (!ov[c].empty()) memcpy(m + sizeof h + h.lines * sizeof(RtLine) + ob[c] * sizeof(RtBits), ov[c].data(), ov[c].size() * sizeof(RtBits));
        const auto num = [](u8* to, u64 at, u32 w, u64 v) { for (u32 k = 0; k < w;) { const u32 t = std::min<u32>(8 - (at & 7), w - k); __atomic_fetch_or(to + (at >> 3), (u8)((v >> k & ((1u << t) - 1)) << (at & 7)), __ATOMIC_RELAXED); at += t; k += t; } };
        for (size_t i = 0; i < pc[c].size(); i++) { if (i + 8 < pc[c].size()) __builtin_prefetch(&L[pc[c][i + 8] / RowTab::LR]); num(P, (pb[c] + i) * pw, pw, entry(pc[c][i])); } std::vector<u64>().swap(pc[c]);
        u64 at = L[a].e * h.w; const auto put = [&](u64 v) { num(E, at, (u32)h.w, v); at += h.w; };
        for (u64 l = a; l < e; l++) for (u32 j = 0; j < RT_LW; j++) for (u64 x = L[l].own[j]; x; x &= x - 1) put(da[l * RowTab::LR + 64 * j + __builtin_ctzll(x)]); }
    say("entries"); RowTab R; R.set(m); u64 bad = 0;
#pragma omp parallel for schedule(dynamic, 64) reduction(+ : bad)
    for (u64 a = 0; a < n; a += 65536) { static thread_local std::vector<u32> o(65536 + 8); const u64 e = std::min(n, a + 65536); R.docs(a, e, o.data()); bad += memcmp(o.data(), da + a, 4 * (e - a)) != 0; }
    say("every row compared"); if (bad) { fprintf(stderr, "rows: %llu wrong stretches\n", (long long unsigned)bad); ::close(fd); unlink((f + ".tmp").c_str()); return 1; }
    ::close(fd); pwrite_all(f + ".tmp", m, B, std::min(T, 32)); rename((f + ".tmp").c_str(), f.c_str()); say("written");
    printf("rows.bin %.2f GB (lines %.2f, bitmaps %.2f, pieces %.2f, entries %.2f): %.4f of the rows with own entries (%llu bits), %.2f pieces per 64 rows, %.1f steps per 64 rows, %.5f of the rows after most steps\n", B / 1e9, h.lines * 64 / 1e9, h.over * sizeof(RtBits) / 1e9, h.np * pw / 8e9, h.ne * h.w / 8e9, (double)ne / n, (long long unsigned)h.w, np * 64.0 / n, (double)steps * 64 / n, (double)far / n);
}
