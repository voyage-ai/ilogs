// Strings with typos (included by query.hpp)
#pragma once
namespace fsx {
// strings within k edits (a byte added, dropped or replaced) of p, at most 64 bytes. One of any k + 1 pieces of p occurs unchanged: the split with the fewest matches is looked up,
// and the events are checked with Myers' bit-parallel comparison
struct Fuzzy {
    std::string p; int k; u64 eq[256] = {}; std::vector<Needle> pc;  // pc: pieces of p, one of which is unchanged in every match (Variants)
    Fuzzy(const std::string& p, int k) : p(p), k(k) { if (k < 1 || p.size() > 64 || p.size() < 3 * (size_t)(k + 1)) throw std::runtime_error("strings with typos: 3 bytes per piece (typos + 1 pieces) to 64 bytes"); for (size_t i = 0; i < p.size(); i++) eq[(u8)p[i]] |= 1ULL << i; }
    bool in(const u8* t, u64 n) const { if (pc.empty()) return near(t, n); const u64 w = p.size() + k; for (auto& x : pc) for (u64 i = 0; (i = x.next(t, n, i)) < n; i++) { const u64 a = i > w ? i - w : 0; if (near(t + a, std::min(n, i + w) - a)) return true; } return false; }  // only around the pieces
    bool near(const u8* t, u64 n) const { u64 P = ~0ULL, M = 0; const u64 top = 1ULL << (p.size() - 1); int sc = (int)p.size(); for (u64 i = 0; i < n; i++) { const u64 E = eq[t[i]], V = E | M, H = (((E & P) + P) ^ P) | E; u64 a = M | ~(H | P), b = P & H; if (a & top) sc++; if (b & top) sc--; if (sc <= k) return true; a <<= 1; b <<= 1; P = b | ~(V | a); M = a & V; } return false; }
};
// The shortest strings within k edits that occur, by backward search with edits, one step per string and not per way to get it: an event has a match exactly if it holds one of them.
// A match that starts or ends with an edit holds a shorter one that does not, so the first and last byte are always unchanged, and only bytes of p can be left out at the ends.
// A state holds the places of p it can stand at after 0 .. k edits, as bits (bit j: j + 1 bytes of p are used, from its end). What is left of p at a place needs as many edits as it has
// pieces side by side that occur nowhere: places that need too many are dropped, which leaves few states (typos make pieces that occur nowhere)
struct Variants {
    struct Hit { std::string x; u64 lo, hi; }; struct Nd { u64 lo, hi, R[3]; u32 par; u8 c; }; struct Work { std::vector<Nd> nd; std::vector<u32> st, end; u64 steps = 0; };  // nd: strings by their first byte and the rest (par); st: to go on with; end: matches
    const Shard& s; const Fuzzy& f; const int m, k; u64 B[256] = {}, A[3] = {}, total = 0; bool none = false, done = false; Work W; std::vector<Hit> hits; std::vector<double> pre; int left = 0; std::vector<u8> by; Strs pieces; u64 rows = 0;  // hits: total rows; pre: rows of the first bytes of p; pieces: one of them is unchanged in every match, rows in all
    Variants(const Shard& s, const Fuzzy& f) : s(s), f(f), m((int)f.p.size()), k(f.k) {
        const std::string& p = f.p; if (k > 2) { for (const auto& x : cut(nullptr)) pieces.push_back(x); return; } for (int j = 0; j < m; j++) B[(u8)p[m - 1 - j]] |= 1ULL << j;
        // rows of p[i, j), all ends j at once, until none is left
        std::vector<std::vector<double>> c(m + 1, std::vector<double>(m + 1, 0)); std::vector<int> D(m + 1, 0), at(m + 1); struct E { int j; u64 lo, hi; }; std::vector<E> a, b; for (int j = 1; j <= m; j++) { a.push_back({j, 0, s.h.n}); at[j] = j; }
        for (int len = 1; !a.empty(); len++) { b.clear(); for (int w = 0; w < 2 && s.h.arity == 1; w++) for (auto& x : a) { if (!w) { s.R.pf1((u8)p[x.j - len], x.lo); s.R.pf1((u8)p[x.j - len], x.hi); } else { s.R.pf2(x.lo); if (x.hi >> s.R.sh != x.lo >> s.R.sh) s.R.pf2(x.hi); } }
            for (auto& x : a) { s.bstep((u8)p[x.j - len], x.lo, x.hi); if (x.lo >= x.hi) continue; c[x.j - len][x.j] = x.hi - x.lo; at[x.j] = x.j - len; if (x.j > len) b.push_back(x); } a.swap(b); }
        for (int j = 1; j <= m; j++) D[j] = std::max(D[j - 1], at[j] ? 1 + D[at[j] - 1] : 0);
        if (D[m] > k) { none = done = true; return; } pieces = cut(&c); pre = c[0]; for (int e = 0; e <= k; e++) for (int j = 1; j <= m; j++) if (e + D[m - j] <= k) A[e] |= 1ULL << (j - 1);
        for (int x = 0; x < 0xFA; x++) if (s.h.C[x + 1] > s.h.C[x] && s.h.code_len[x]) by.push_back((u8)x);
        for (u8 x : by) { u64 R[3] = {}; for (int e = 0; e <= k; e++) R[e] = (B[x] & ((2ULL << e) - 1)) | (e ? R[e - 1] << 1 : 0); add(W, ~0u, x, s.h.C[x], s.h.C[x + 1], R); }
    }
    void add(Work& w, u32 par, u8 c, u64 lo, u64 hi, const u64* R) const { Nd x{lo, hi, {}, par, c}; u64 any = 0; for (int e = 0; e <= k; e++) any |= x.R[e] = R[e] & A[e]; if (!any) return; w.nd.push_back(x); ((x.R[0] | x.R[1] | x.R[2]) >> (m - 1) & 1 ? w.end : w.st).push_back((u32)w.nd.size() - 1); }
    // places of p whose byte can come next; any: other bytes can too
    u64 places(const Nd& a, bool& any) const { u64 w = 0; for (int e = 1; e <= k; e++) w |= (a.R[e - 1] | a.R[e - 1] << 1) & A[e]; any = w; return (a.R[0] | a.R[1] | a.R[2]) << 1; }
    void next(Work& w, u32 id, const Nd& a, u8 c, u64 lo, u64 hi) const { u64 R[3]; const u64 b = B[c]; R[0] = a.R[0] << 1 & b; for (int e = 1; e <= k; e++) R[e] = (a.R[e] << 1 & b) | a.R[e - 1] | a.R[e - 1] << 1 | R[e - 1] << 1; add(w, id, c, lo, hi, R); }
    // f(byte, rows) for every byte before the rows [lo, hi)
    template <class F> void all(u64 lo, u64 hi, F f) const {
        const RlView& V = s.R; if (s.h.arity != 1) { for (u8 c : by) { u64 a = lo, b = hi; s.bstep(c, a, b); if (a < b) f(c, a, b); } return; }
        const auto runs = [&](const u8* b, u32 to, u32* n) { const u32 nr = ((const uint16_t*)b)[0]; const u8* h = b + 4 + 2 * ((const uint16_t*)b)[1]; if (nr == 0xFFFF) { for (u32 i = 0; i < to; i++) n[h[i]]++; return; }  // the first rows of a block, by byte
            const u8* l = h + nr; for (u32 i = 0, at = 0; at < to; i++) { const u32 e = std::min(at + l[i] + 1, to); n[h[i]] += e - at; at = e; } };
        const u64 *H = V.st + (lo / RSB) * 256, *H2 = V.st + (hi / RSB) * 256; const u8 *b = V.block(lo), *b2 = V.block(hi); u32 x[256] = {}, y[256] = {}; runs(b, (u32)(lo & (V.RBL - 1)), x); runs(b2, (u32)(hi & (V.RBL - 1)), y);
        for (u8 c : by) { const u64 e = H[c], e2 = H2[c]; const u64 a = (e >> 8) + ((e & 255) == 255 ? 0 : ((const uint16_t*)b)[2 + (e & 255)]) + x[c], z = (e2 >> 8) + ((e2 & 255) == 255 ? 0 : ((const uint16_t*)b2)[2 + (e2 & 255)]) + y[c]; if (a < z) f(c, s.h.C[c] + a, s.h.C[c] + z); } }
    struct Go { u32 i, n; u64 lo; u8 c; };  // state i goes on with byte c, which is before n of its rows; lo: rows of c in the block before them
    // the same for rows in one block, only the bytes that lead to a state: which ones is read from the block alone
    void few(u32 i, const Nd& a, u64 want, bool any, std::vector<Go>& go) const {  // want: places of p
        const RlView& V = s.R; const u8* b = V.block(a.lo); const u32 nr = ((const uint16_t*)b)[0], o = (u32)(a.lo & (V.RBL - 1)), e = o + (u32)(a.hi - a.lo); const u8* h = b + 4 + 2 * ((const uint16_t*)b)[1]; const size_t g0 = go.size();
        if (!any) {  // a few bytes: 64 runs (or rows) at a time
            u32 at = o, k0 = o, k1 = e, d = 0, over = 0; const u8* l = nullptr; if (nr != 0xFFFF) { l = h + nr; k0 = RlView::find_run(l, nr, o, at); d = o - at; u32 k = k0; for (;;) { const u32 left = nr - k; if (left < 64) break; const u32 t = 64 + (u32)_mm512_reduce_add_epi64(_mm512_sad_epu8(_mm512_loadu_si512(l + k), _mm512_setzero_si512())); if (at + t >= e) break; at += t; k += 64; } while (at + l[k] + 1u < e) at += l[k++] + 1u; k1 = k + 1; over = at + l[k] + 1 - e; }  // runs [k0, k1) hold the rows; d, over: rows of the first and last run outside
            for (u64 w = want & (m < 64 ? (1ULL << m) - 1 : ~0ULL); w;) { const u8 c = (u8)f.p[m - 1 - __builtin_ctzll(w)]; w &= ~B[c]; const __m512i C = _mm512_set1_epi8((char)c); u32 n = 0; for (u32 x = k0; x < k1; x += 64) { const u32 left = k1 - x; const __mmask64 in = left >= 64 ? ~0ULL : (1ULL << left) - 1, q = _mm512_mask_cmpeq_epi8_mask(in, _mm512_maskz_loadu_epi8(in, h + x), C); if (q) n += (u32)__builtin_popcountll(q) + (l ? (u32)_mm512_reduce_add_epi64(_mm512_sad_epu8(_mm512_maskz_loadu_epi8(q, l + x), _mm512_setzero_si512())) : 0); }
                if (!n) continue; if (l) { if (h[k0] == c) n -= d; if (h[k1 - 1] == c) n -= over; } go.push_back({i, n, l ? RlView::count_runs(h, l, k0, c) + (h[k0] == c ? d : 0) : RlView::count_raw(h, o, c), c}); __builtin_prefetch(V.st + (a.lo / RSB) * 256 + c); }
            return; }
        const auto put = [&](u8 c, u32 n, u32 before) { for (size_t q = g0; q < go.size(); q++) if (go[q].c == c) { go[q].n += n; return; } if (c < 0xFA) go.push_back({i, n, before, c}); };
        if (nr == 0xFFFF) { for (u32 r = o; r < e; r++) put(h[r], 1, r); for (size_t q = g0; q < go.size(); q++) go[q].lo = RlView::count_raw(h, o, go[q].c); }
        else { const u8* l = h + nr; u32 at; u32 k = RlView::find_run(l, nr, o, at); const u32 k0 = k, d = o - at; for (; at < e; k++) { const u32 z = at + l[k] + 1; put(h[k], std::min(z, e) - std::max(at, o), 0); at = z; } for (size_t q = g0; q < go.size(); q++) go[q].lo = RlView::count_runs(h, l, k0, go[q].c) + (h[k0] == go[q].c ? d : 0); }
        for (size_t q = g0; q < go.size(); q++) __builtin_prefetch(V.st + (a.lo / RSB) * 256 + go[q].c); }
    // goes on until no state is left (true) or w.steps reaches most. Many states at a time: what each needs from memory is fetched ahead
    bool walk(Work& w, u64 most) const {
        auto& nd = w.nd; auto& st = w.st; constexpr size_t G = 32; u32 id[G]; Nd a[G]; u64 at[G]; bool any[G]; std::vector<Go> go; const RlView& V = s.R; const bool rl = s.h.arity == 1;
        while (!st.empty()) { if (w.steps >= most) return false; const size_t g = std::min(G, st.size()); w.steps += g; for (size_t i = 0; i < g; i++) { id[i] = st.back(); st.pop_back(); a[i] = nd[id[i]]; for (int e = 0; e <= k; e++) a[i].R[e] &= A[e]; at[i] = places(a[i], any[i]); if (rl) { __builtin_prefetch(V.bp + (a[i].lo >> V.sh)); __builtin_prefetch(V.bp + (a[i].hi >> V.sh)); } }
            if (rl) for (size_t i = 0; i < g; i++) { V.pf2(a[i].lo); if (a[i].hi >> V.sh != a[i].lo >> V.sh) { V.pf2(a[i].hi); for (u64 r : {a[i].lo / RSB, a[i].hi / RSB}) { const u64* H = V.st + r * 256; if (any[i]) { u32 l = ~0u; for (u8 c : by) if (c / 8u != l) __builtin_prefetch(H + (l = c / 8u) * 8); } else for (u64 x = at[i]; x; x &= x - 1) __builtin_prefetch(H + (u8)f.p[m - 1 - __builtin_ctzll(x)]); } } }
            if (rl) for (size_t i = 0; i < g; i++) for (u64 r : {a[i].lo, a[i].hi}) { const u8 *b = V.block(r), *b0 = V.start(r); const u32 nr = ((const uint16_t*)b)[0]; const u8* e = b + 4 + 2 * ((const uint16_t*)b)[1] + (nr == 0xFFFF ? V.RBL : 2 * nr); for (const u8* q = b0 + 384; q < e; q += 64) __builtin_prefetch(q); if (a[i].hi >> V.sh == a[i].lo >> V.sh) break; }
            go.clear(); for (size_t i = 0; i < g; i++) { if (rl && a[i].hi >> V.sh == a[i].lo >> V.sh) { few((u32)i, a[i], at[i], any[i], go); continue; }
                if (any[i]) { all(a[i].lo, a[i].hi, [&](u8 c, u64 lo, u64 hi) { next(w, id[i], a[i], c, lo, hi); }); continue; }  // any byte, or no edit left: only those of p
                for (u64 x = at[i]; x;) { const u8 c = (u8)f.p[m - 1 - __builtin_ctzll(x)]; u64 lo = a[i].lo, hi = a[i].hi; x &= ~B[c]; s.bstep(c, lo, hi); if (lo < hi) next(w, id[i], a[i], c, lo, hi); } }
            for (auto& q : go) { const u64 lo = s.h.C[q.c] + V.head(q.c, a[q.i].lo) + q.lo; next(w, id[q.i], a[q.i], q.c, lo, lo + q.n); } }
        return true; }
    Hit hit(const Work& w, u32 e) const { Hit h; h.lo = w.nd[e].lo; h.hi = w.nd[e].hi; const Work* v = &w; for (u32 x = e;;) { h.x += (char)v->nd[x].c; const u32 y = v->nd[x].par; if (y == ~0u) return h; if (y & OUT) { v = &W; x = y & ~OUT; } else x = y; } }  // OUT: a string of W
    static constexpr u32 OUT = 1u << 31;
    // all strings found (true), or about `most` states looked at so far
    bool run(u64 most, int T) {
        if (done) return true; if (k > 2) return false; static const u64 soon = getenv("ILOGS_TYPO_SPLIT") ? strtoull(getenv("ILOGS_TYPO_SPLIT"), nullptr, 10) : 4000;  // tests: 0: always split
        if (!left) { const u64 at = std::min(most, soon); if (!(at ? walk(W, at) : W.st.empty())) { if (W.steps < soon) return false;
                // most states have used all edits in the last bytes of p. Those are left out: what they lead to starts with the other bytes of p unchanged, which few rows do
                left = m; for (int j = m - 1; j > m / 4; j--) if (pre[j] > 0 && pre[j] <= 10000) left = j; else if (pre[j] > 10000) break; if (left < m) A[k] &= ~((1ULL << (m - left)) - 1); } }
        if (T > 1 && !walk(W, std::min(most, 2 * soon)) && W.steps < most && W.st.size() >= 8) {  // the states that are left, some at a time, on any thread
            std::vector<u32> st; st.swap(W.st); const size_t some = std::max<size_t>(1, std::min<size_t>(32, st.size() / (2 * T))); std::atomic<size_t> nx{0}; std::atomic<u64> sum{W.steps};
#pragma omp parallel num_threads(T)
            { std::vector<Hit> mine; std::vector<u32> back; Work w; for (size_t i; (i = nx.fetch_add(some)) < st.size();) { const size_t e = std::min(st.size(), i + some); const u64 was = sum; if (was >= most) { back.insert(back.end(), &st[i], &st[0] + e); continue; } w.nd.clear(); w.st.clear(); w.end.clear(); w.steps = 0; for (size_t x = i; x < e; x++) { const Nd& a = W.nd[st[x]]; add(w, a.par == ~0u ? ~0u : a.par | OUT, a.c, a.lo, a.hi, a.R); }
                  const bool all = walk(w, most - was); sum += w.steps; if (all) for (u32 e : w.end) mine.push_back(hit(w, e)); else back.insert(back.end(), &st[i], &st[0] + e); }
#pragma omp critical
              { hits.insert(hits.end(), mine.begin(), mine.end()); W.st.insert(W.st.end(), back.begin(), back.end()); } }
            W.steps = sum; if (!W.st.empty()) return false; }
        else if (!walk(W, most)) return false;
        for (u32 e : W.end) hits.push_back(hit(W, e)); if (left && left < m) rest(T); for (auto& h : hits) total += h.hi - h.lo; return done = true; }
    // the strings that start with the first `left` bytes of p and have k edits after them, from the text after every row of those
    void rest(int T) {
        std::vector<u64> r; u64 lo = 0, hi = s.h.n; for (int i = left; i-- > 0;) s.bstep((u8)f.p[i], lo, hi); for (u64 x = lo; x < hi; x++) r.push_back(x); u64 F[256] = {}; for (int j = 0; j < m; j++) F[(u8)f.p[j]] |= 1ULL << j; Strs v; const int U = (int)std::min<size_t>(T, (r.size() + 511) / 512);
#pragma omp parallel for schedule(static, 1) num_threads(U) if (U > 1)
        for (int u = 0; u < U; u++) { const std::vector<u64> a(r.begin() + r.size() * u / U, r.begin() + r.size() * (u + 1) / U); std::vector<u64> p; std::string y; Strs o; s.locate_rows(a, p);
            for (u64 x : p) { const u64 n = std::min<u64>(m - left + k, s.h.n - 1 - std::min(s.h.n - 1, x + left)); y.clear(); s.text.copy(x + left, n, y); u64 R[3] = {}; for (int e = 0; e <= k; e++) R[e] = (left + e < 64 ? 1ULL << (left + e) : 0) - (1ULL << (left - 1));  // bit j: j + 1 bytes used
                for (u64 i = 0; i <= n; i++) { if (R[k] >> (m - 1) & 1) { o.push_back(f.p.substr(0, left) + y.substr(0, i)); break; } if (i == n || (u8)y[i] >= 0xFA) break; const u64 b = F[(u8)y[i]]; u64 Q[3]; Q[0] = R[0] << 1 & b; for (int e = 1; e <= k; e++) Q[e] = (R[e] << 1 & b) | R[e - 1] | R[e - 1] << 1 | Q[e - 1] << 1; memcpy(R, Q, sizeof R); } }
            std::sort(o.begin(), o.end()); o.erase(std::unique(o.begin(), o.end()), o.end());
#pragma omp critical
            v.insert(v.end(), o.begin(), o.end()); }
        for (auto& h : hits) v.push_back(h.x); std::sort(v.begin(), v.end()); std::vector<Hit> all; std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) { return a.x < b.x; }); size_t q = 0;
        for (size_t i = 0; i < v.size(); i++) { if (i && v[i] == v[i - 1]) continue; while (q < hits.size() && hits[q].x < v[i]) q++; if (q < hits.size() && hits[q].x == v[i]) { all.push_back(hits[q]); continue; } u64 lo = 0, hi = s.h.n; for (size_t j = v[i].size(); j-- > 0 && lo < hi;) s.bstep((u8)v[i][j], lo, hi); if (lo < hi) all.push_back({v[i], lo, hi}); }
        hits.swap(all); }
    // the split of p into k + 1 pieces with the fewest rows (c: rows of p[i, j))
    Strs cut(const std::vector<std::vector<double>>* c) {
        const std::string& p = f.p; const int q = k + 1; std::vector<std::vector<double>> own, g(q + 1, std::vector<double>(m + 1, 1e300)); std::vector<std::vector<int>> from(q + 1, std::vector<int>(m + 1, 0)); g[0][0] = 0;
        if (!c) { own.assign(m + 1, std::vector<double>(m + 1, 0)); for (int j = 1; j <= m; j++) { u64 lo = 0, hi = s.h.n; for (int i = j - 1; i >= 0 && lo < hi; i--) { s.bstep((u8)p[i], lo, hi); own[i][j] = lo < hi ? hi - lo : 0; } } c = &own; }
        for (int x = 1; x <= q; x++) for (int j = 2 * x; j <= m; j++) for (int i = 2 * (x - 1); i + 2 <= j; i++) if (g[x - 1][i] + (*c)[i][j] < g[x][j]) { g[x][j] = g[x - 1][i] + (*c)[i][j]; from[x][j] = i; }
        Strs o; rows = (u64)g[q][m]; for (int x = q, j = m; x; x--) { const int i = from[x][j]; const std::string y = p.substr(i, j - i); if (std::find(o.begin(), o.end(), y) == o.end()) o.push_back(y); j = i; } return o;
    }
};
}  // namespace fsx
