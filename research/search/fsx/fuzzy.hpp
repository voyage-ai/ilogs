// Strings with typos (included by query.hpp)
#pragma once
namespace fsx {
// strings within k edits (a byte added, dropped or replaced) of p, at most 64 bytes. One of any k + 1 pieces of p occurs unchanged: the split with the fewest matches is looked up,
// and the events are checked with Myers' bit-parallel comparison
struct Fuzzy {
    std::string p; int k; u64 eq[256] = {};
    Fuzzy(const std::string& p, int k) : p(p), k(k) { if (k < 1 || p.size() > 64 || p.size() < 3 * (size_t)(k + 1)) throw std::runtime_error("strings with typos: 3 bytes per piece (typos + 1 pieces) to 64 bytes"); for (size_t i = 0; i < p.size(); i++) eq[(u8)p[i]] |= 1ULL << i; }
    bool in(const u8* t, u64 n) const { u64 P = ~0ULL, M = 0; const u64 top = 1ULL << (p.size() - 1); int sc = (int)p.size(); for (u64 i = 0; i < n; i++) { const u64 E = eq[t[i]], V = E | M, H = (((E & P) + P) ^ P) | E; u64 a = M | ~(H | P), b = P & H; if (a & top) sc++; if (b & top) sc--; if (sc <= k) return true; a <<= 1; b <<= 1; P = b | ~(V | a); M = a & V; } return false; }
    // The shortest strings within k edits that occur, by backward search with edits: an event has a match exactly if it holds one of them. A match that starts or ends with an edit
    // holds a shorter one that does not, so the first and last byte are always unchanged, and only bytes of p can be left out at the ends. false: more than most steps
    bool variants(const Shard& s, u64 most, Strs& out) const {
        struct St { u64 lo, hi; int i, e; bool same; std::string t; }; std::vector<St> st; u64 steps = 0; const int m = (int)p.size();  // the first i bytes of p are left; e edits so far; same: the last byte taken is one of p
        const auto step = [&](const St& a, u8 c, int i, int e, bool same) { steps++; u64 lo = a.lo, hi = a.hi; s.bstep(c, lo, hi); if (lo < hi) st.push_back({lo, hi, i, e, same, a.t + (char)c}); };
        const St all{0, s.h.n, m, 0, false, ""}; for (int d = 0; d <= k; d++) step(all, (u8)p[m - d - 1], m - d - 1, d, true);
        while (!st.empty()) {
            const St a = std::move(st.back()); st.pop_back(); if (steps > most) return false;
            if (a.same && a.i <= k - a.e) { out.emplace_back(a.t.rbegin(), a.t.rend()); continue; } if (!a.i) continue;
            step(a, (u8)p[a.i - 1], a.i - 1, a.e, true); if (a.e == k) continue;
            for (int c = 0; c < 0xFA; c++) { if (!s.h.C[c + 1] || s.h.C[c + 1] == s.h.C[c]) continue; if (c != (u8)p[a.i - 1]) step(a, (u8)c, a.i - 1, a.e + 1, false); step(a, (u8)c, a.i, a.e + 1, false); }
            for (int d = 1; d <= k - a.e && d < a.i; d++) step(a, (u8)p[a.i - d - 1], a.i - d - 1, a.e + d, true);  // d bytes left out, then one of p
        }
        std::sort(out.begin(), out.end()); out.erase(std::unique(out.begin(), out.end()), out.end()); return true;
    }
    Strs pieces(const Shard& s) const {
        const int m = (int)p.size(), q = k + 1; std::vector<std::vector<double>> c(m + 1, std::vector<double>(m + 1, 0)), f(q + 1, std::vector<double>(m + 1, 1e300)); std::vector<std::vector<int>> from(q + 1, std::vector<int>(m + 1, 0)); f[0][0] = 0;  // c: matches of p[i, j)
        for (int j = 1; j <= m; j++) { u64 lo = 0, hi = s.h.n; for (int i = j - 1; i >= 0 && lo < hi; i--) { s.bstep((u8)p[i], lo, hi); c[i][j] = lo < hi ? hi - lo : 0; } }
        for (int x = 1; x <= q; x++) for (int j = 2 * x; j <= m; j++) for (int i = 2 * (x - 1); i + 2 <= j; i++) if (f[x - 1][i] + c[i][j] < f[x][j]) { f[x][j] = f[x - 1][i] + c[i][j]; from[x][j] = i; }
        Strs o; for (int x = q, j = m; x; x--) { const int i = from[x][j]; const std::string y = p.substr(i, j - i); if (std::find(o.begin(), o.end(), y) == o.end()) o.push_back(y); j = i; } return o;
    }
};
}  // namespace fsx
