// Ranking by words (included by query.hpp)
#pragma once
namespace fsx {
// ---- ranking by words (BM25, words.hpp). score = sum over the words of weight * idf * factor / 255. A frequent word has its events stored; those of a rare one (or of any string,
// such as a pair of words) come from the rows of the text index. Events are scored 4096 at a time, the group with the highest possible score first, until no group can enter the best k.
struct Word { std::string text; bool phrase = false; double weight = 1, idf = 0; const WdWord* w = nullptr; std::vector<std::pair<u32, u8>> own; u64 df = 0; };  // phrase: exact string, as typed
struct Ranker {
    const Runner& R; const Shard& s; const Words& W; std::vector<Word> w; const u64 N; const int T; std::string plan; double mean;
    Ranker(const Runner& R, const Words& W, std::vector<Word> words) : R(R), s(R.s), W(W), w(std::move(words)), N(R.n), T(R.q.T) { mean = (double)s.h.n / std::max<u64>(1, N); for (auto& x : w) list(x); }
    void list(Word& x) const {
        if (!x.phrase) { for (char& c : x.text) if (c >= 'A' && c <= 'Z') c |= 32; x.w = W.find(x.text); if (x.w) { x.df = x.w->df; return; } }
        Strs forms; if (x.phrase) forms.push_back(x.text); else if (!case_forms(x.text, forms)) return; std::vector<u32> d;  // rare: every spelling that occurs
        for (auto& f : forms) { u64 lo, hi; if (f.empty() || !R.rows(f, lo, hi) || hi - lo > 5000000) continue; const bool L = !x.phrase || wchar(f[0]), E = !x.phrase || wchar(f.back());
            std::vector<std::vector<u32>> part(T);
#pragma omp parallel for schedule(dynamic, 1) num_threads(T) if (T > 1 && hi - lo > 2048)
            for (u64 g = lo; g < hi; g += 512) { std::vector<u64> r, p; for (u64 y = g; y < std::min(hi, g + 512); y++) r.push_back(y); s.locate_rows(r, p); std::string t; for (u64 y : p) { t.clear(); const u64 a = y > 8 ? y - 8 : 0, i = y - a; s.text.copy(a, i + f.size() + 6, t); const u8* z = (const u8*)t.data(); const u8 c = i + f.size() < t.size() ? z[i + f.size()] : 0xFF; if ((L && !word_starts(z, i, t.size())) || (E && c != 0xFF && c != 0xFA && wchar(c))) continue; part[omp_get_thread_num() % T].push_back((u32)s.doc_of(y)); } }
            for (auto& p : part) d.insert(d.end(), p.begin(), p.end()); }
        std::sort(d.begin(), d.end()); for (size_t i = 0; i < d.size();) { size_t j = i; while (j < d.size() && d[j] == d[i]) j++; const u64 k = d[i]; x.own.push_back({d[i], wfactor(j - i, (k + 1 < N ? s.D[k + 1] : s.h.n - 1) - s.D[k] - 1, mean)}); i = j; } x.df = x.own.size(); }
    bool case_forms(const std::string& x, Strs& out) const;
    std::vector<std::pair<double, u64>> top(size_t k) {
        typedef std::pair<double, u64> P; const Query& q = R.q; std::vector<P> best; constexpr u32 Z = 4096; const auto better = std::greater<P>(); if (q.f.d1 <= q.f.d0 || !k) return best;
        w.erase(std::remove_if(w.begin(), w.end(), [](const Word& x) { return !x.df || x.weight * x.idf <= 0; }), w.end()); if (w.empty()) return best; const u64 nz = N / Z + 1; std::vector<float> bound(nz, 0); std::vector<std::vector<u32>> at(w.size());  // highest possible score per group; at: first block (or entry) that reaches into it
        std::vector<std::vector<u8>> tops(w.size()); for (size_t i = 0; i < w.size(); i++) { std::vector<u8>& m = tops[i]; m.resize(nz); const Word& x = w[i]; const float g = (float)(x.weight * x.idf / 255); at[i].assign(nz + 1, 0);
            if (x.w) { const WdBlock* b = W.b + x.w->block; const u32 nb = (x.df + WBLK - 1) / WBLK; u64 z = 0; for (u32 y = 0; y < nb; y++) { const u64 a = b[y].first / Z, e = b[y].last / Z; while (z <= a) at[i][z++] = y; for (u64 c = a; c <= e; c++) m[c] = std::max<u8>(m[c], b[y].most); while (z <= e) at[i][z++] = y; } while (z <= nz) at[i][z++] = nb; }
            else { u64 z = 0; for (u32 y = 0; y < x.own.size(); y++) { const u64 a = x.own[y].first / Z; while (z <= a) at[i][z++] = y; m[a] = std::max(m[a], x.own[y].second); } while (z <= nz) at[i][z++] = (u32)x.own.size(); }
            for (u64 z = 0; z < nz; z++) bound[z] += g * m[z]; }
        std::vector<std::pair<float, u32>> ord; for (u64 z = q.f.d0 / Z; z <= (q.f.d1 - 1) / Z; z++) if (bound[z] > 0 && q.f.zone_may(z)) ord.push_back({bound[z] * 1.00001f, (u32)z}); std::sort(ord.rbegin(), ord.rend()); std::atomic<size_t> nx{0}; std::atomic<double> bar{-1}; std::atomic<u64> did{0};
        // in a group the words with the lowest bounds, together below the k-th best score, cannot bring in an event alone: they are only looked up for the events of the other words
#pragma omp parallel num_threads(T) if (T > 1)
        { const size_t W0 = w.size(); std::vector<P> h, c; std::vector<float> sc(Z + 16, 0); Runner::Th t; struct Lst { float top, g; size_t i; }; std::vector<Lst> L; std::vector<float> below(W0 + 1); std::vector<std::array<u32, WBLK + 16>> doc(W0); std::vector<u32> cur(W0), have(W0); std::vector<const u8*> fac(W0); std::vector<u32> cs;
          const auto load = [&](size_t i, u32 y) { const Word& x = w[i]; if (have[i] == y) return; have[i] = y; const WdBlock* b = W.b + x.w->block; const u32 nb = (x.df + WBLK - 1) / WBLK, n = y + 1 < nb ? WBLK : x.df - y * WBLK; Words::decode(b[y], W.d, n, doc[i].data(), fac[i]); for (u32 a = n; a < WBLK + 16; a++) doc[i][a] = ~0u; };
          const auto factor = [&](size_t i, u32 d) -> u32 { const Word& x = w[i]; if (!x.w) { u32& y = cur[i]; while (y < x.own.size() && x.own[y].first < d) y++; return y < x.own.size() && x.own[y].first == d ? x.own[y].second : 0; }
              const WdBlock* b = W.b + x.w->block; const u32 nb = (x.df + WBLK - 1) / WBLK; u32& y = cur[i]; while (y < nb && b[y].last < d) y++; if (y >= nb || b[y].first > d) return 0; load(i, y); const __m512i D = _mm512_set1_epi32((int)d); for (u32 a = 0; a < WBLK; a += 16) { const __mmask16 m = _mm512_cmpge_epu32_mask(_mm512_loadu_si512(&doc[i][a]), D); if (m) { const u32 q = a + __builtin_ctz(m); return q < WBLK && doc[i][q] == d ? fac[i][q] : 0; } } return 0; };
          std::fill(have.begin(), have.end(), ~0u);
          for (size_t o; (o = nx++) < ord.size();) { const double lim = bar.load(); if (ord[o].first < lim) break; did++; const u64 z = ord[o].second, base = z * Z, end = base + Z;
              L.clear(); for (size_t i = 0; i < W0; i++) if (tops[i][z]) { const float g = (float)(w[i].weight * w[i].idf / 255); L.push_back({g * tops[i][z], g, i}); } std::sort(L.begin(), L.end(), [](const Lst& a, const Lst& b) { return a.top < b.top; }); below[0] = 0; for (size_t j = 0; j < L.size(); j++) below[j + 1] = below[j] + L[j].top; size_t e = 0; while (e < L.size() && below[e + 1] * 1.0001f < lim) e++;
              for (size_t j = e; j < L.size(); j++) { const size_t i = L[j].i; const Word& x = w[i]; const float g = L[j].g; if (!x.w) { for (u32 y = at[i][z]; y < x.own.size() && x.own[y].first < end; y++) sc[x.own[y].first - base] += g * x.own[y].second; continue; }
                  const WdBlock* b = W.b + x.w->block; const u32 nb = (x.df + WBLK - 1) / WBLK; for (u32 y = at[i][z]; y < nb && b[y].first < end; y++) { load(i, y); const u32 n = y + 1 < nb ? WBLK : x.df - y * WBLK; const u32* q = doc[i].data(); const u8* f = fac[i]; if (b[y].first >= base && b[y].last < end) for (u32 a = 0; a < n; a++) sc[q[a] - base] += g * f[a]; else for (u32 a = 0; a < n; a++) if (q[a] >= base && q[a] < end) sc[q[a] - base] += g * f[a]; } }
              cs.clear(); { const float need = lim > 0 ? (float)((lim - below[e]) * 0.9999 - 1e-6) : 0; const __m512 V = _mm512_set1_ps(need), O = _mm512_setzero_ps(); for (u32 a = 0; a < Z; a += 16) { const __m512 x = _mm512_loadu_ps(&sc[a]); __mmask16 m = _mm512_cmp_ps_mask(x, O, _CMP_GT_OQ); if (!m) continue; m &= _mm512_cmp_ps_mask(x, V, _CMP_GE_OQ); for (u32 y = m; y; y &= y - 1) cs.push_back(a + __builtin_ctz(y)); } }
              for (size_t i = 0; i < W0; i++) cur[i] = at[i][z]; c.clear();
              for (u32 a : cs) { float v = sc[a]; const u32 d = (u32)(base + a); bool good = true; for (size_t j = e; j-- > 0;) { if ((v + below[j + 1]) * 1.0001f < lim) { good = false; break; } v += L[j].g * factor(L[j].i, d); } if (!good || v * 1.0001f < lim) continue;
                  double S = 0; for (size_t i = 0; i < W0; i++) if (tops[i][z]) S += w[i].weight * w[i].idf / 255 * factor(i, d); if (S >= lim) c.push_back({S, d}); }
              std::fill(sc.begin(), sc.end(), 0.f); std::sort(c.begin(), c.end(), better);
              for (auto& x : c) { if (h.size() >= k && !(x > h.front())) break; if (!R.ok(x.second, -1, t)) continue; if (h.size() == k) { std::pop_heap(h.begin(), h.end(), better); h.pop_back(); } h.push_back(x); std::push_heap(h.begin(), h.end(), better); }
              if (h.size() >= k) { double v = bar.load(); while (h.front().first > v && !bar.compare_exchange_weak(v, h.front().first)) {} } }
#pragma omp critical
          best.insert(best.end(), h.begin(), h.end()); }
        std::sort(best.begin(), best.end(), better); if (best.size() > k) best.resize(k); plan = std::to_string(did.load()) + " of " + std::to_string(nz) + " groups"; return best;
    }
};
}  // namespace fsx
