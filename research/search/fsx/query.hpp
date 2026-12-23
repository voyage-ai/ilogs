// Queries over events: conditions on their text (every clause must hold; a clause is one of several strings), strings that must not occur, a regular expression,
// and a filter on their fields (cols.bin, fields.py). Results: the newest k events, on request the exact number of events and their numbers per value of a field.
// One plan for all: the clause with the fewest matches (known exactly in microseconds) leads to candidate events, everything else is checked on those. Where the
// better way depends on where the matches lie, two ways take turns with growing budgets, so the time stays within a small factor of the better one.
#pragma once
#include "fsx.hpp"
#include "words.hpp"
#include "grams.hpp"
#include <array>
#include <functional>
#include <dlfcn.h>
#include <parallel/algorithm>
#include <fstream>
#include <map>
#include <memory>
#include <unordered_map>
namespace fsx {
// memmem with 64 bytes compared at a time at two places of the string: its rarest byte and the rarest other one (freq: counts of the bytes, or first and last)
struct Needle { std::string x; size_t a = 0, b = 0; Needle() {}
    Needle(const std::string& s, const u64* C) : x(s) { if (x.empty()) return; b = x.size() - 1; if (!C) return; const auto f = [&](size_t i) { const u8 c = (u8)x[i]; return C[c + 1] - C[c]; }; for (size_t i = 0; i < x.size(); i++) if (f(i) < f(a)) a = i; if (a == b) b = 0; for (size_t i = 0; i < x.size(); i++) if (i != a && f(i) < f(b)) b = i; }
    bool in(const u8* p, size_t n) const { const size_t m = x.size(); if (!m) return true; if (m > n) return false; const size_t e = n - m + 1; const __m512i A = _mm512_set1_epi8(x[a]), B = _mm512_set1_epi8(x[b]);
        for (size_t i = 0; i < e; i += 64) { const size_t l = e - i; const __mmask64 in = l >= 64 ? ~0ULL : (1ULL << l) - 1; __mmask64 k = _mm512_mask_cmpeq_epi8_mask(in, _mm512_maskz_loadu_epi8(in, p + i + a), A); if (!k) continue; k = _mm512_mask_cmpeq_epi8_mask(k, _mm512_maskz_loadu_epi8(in, p + i + b), B);
            for (; k; k &= k - 1) if (!memcmp(p + i + __builtin_ctzll(k), x.data(), m)) return true; }
        return false; }
};
// ---- fields of the events
struct Col { std::string type; const u8* p = nullptr; std::vector<std::string> values; std::unordered_map<std::string, u32> code; std::vector<u64> count; int w = 0;
    u32 at(u64 d) const { return w == 1 ? p[d] : w == 2 ? ((const uint16_t*)p)[d] : ((const uint32_t*)p)[d]; } };
struct Cols {
    Region r, r2; std::map<std::string, Col> c; u64 n = 0; std::vector<std::pair<u32, u32>> ses;  // first and last + 1 document of every session number
    std::map<u32, std::vector<u32>> extra;  // tool code -> events that call it after another one
    static constexpr u64 Z = 4096; std::map<std::string, std::vector<std::pair<u64, u64>>> zone;  // per 4096 documents: which codes occur (code mod 64), or least and greatest number
    std::map<std::string, std::vector<u32>> best;  // the BEST events with the highest score of each classifier, newest first among equals
    static constexpr u64 BEST = 65536;
    void find_best() {
        std::vector<std::pair<const Col*, std::vector<u32>*>> v; for (auto& [nm, k] : c) if (k.w == 1 && k.values.empty()) v.push_back({&k, &best[nm]});
#pragma omp parallel for schedule(dynamic, 1) num_threads(16)
        for (size_t i = 0; i < v.size(); i++) { const u8* p = v[i].first->p; u64 h[256] = {}; for (u64 d = 0; d < n; d++) h[p[d]]++; u64 at[256], t = 0; int lo = 256; while (lo > 0 && t < BEST) { lo--; at[lo] = t; t += h[lo]; } std::vector<u32>& o = *v[i].second; o.resize(std::min(t, BEST)); for (u64 d = n; d-- > 0;) if (p[d] >= lo && at[p[d]] < o.size()) o[at[p[d]]++] = (u32)d; }
    }
    void open(const std::string& dir, bool ram, u64 ndocs) { read(dir, ram, ndocs); find_best(); }
    void read(const std::string& dir, bool ram, u64 ndocs) {
        {   std::ifstream f(dir + "/scores.txt"); std::string nm, ty; u64 off, cnt, nv; if (f) r2.open_file(dir + "/scores.bin", ram);  // classifier scores (scores.py)
            while (f >> nm >> ty >> off >> cnt >> nv) { if (cnt != ndocs) throw std::runtime_error("scores.bin does not belong to the index " + dir); Col k; k.type = ty; k.p = r2.p + off; k.w = 1; c.emplace(nm, std::move(k)); n = ndocs; } }
        std::ifstream f(dir + "/cols.txt"); if (!f && !n) return;  // name type offset n nvalues
        if (f) r.open_file(dir + "/cols.bin", ram);
        n = ndocs; std::ifstream v(dir + "/cols.vals", std::ios::binary);
        std::string name, type; u64 off, cnt, nv; const u32 *xt = nullptr, *xo = nullptr, *xd = nullptr; u64 nx = 0;
        while (f >> name >> type >> off >> cnt >> nv) {
            Col k; k.type = type; k.p = r.p + off; k.w = type == "uint8" ? 1 : type == "uint16" ? 2 : 4;
            for (u64 i = 0; i < nv; i++) { u32 l; v.read((char*)&l, 4); std::string s(l, 0); v.read(&s[0], l); k.code.emplace(s, (u32)k.values.size()); k.values.push_back(s); }
            if (name == "extra_tool") { xt = (const u32*)k.p; nx = cnt; continue; } if (name == "extra_off") { xo = (const u32*)k.p; continue; } if (name == "extra_doc") { xd = (const u32*)k.p; continue; }
            if (cnt != ndocs) throw std::runtime_error("cols.bin does not belong to the index " + dir);
            c.emplace(name, std::move(k));
        }
        for (u64 i = 0; i < nx; i++) extra[xt[i]] = std::vector<u32>(xd + xo[i], xd + xo[i + 1]);
        for (auto& [nm, k] : c) {
            auto& z = zone[nm]; z.assign((n + Z - 1) / Z, {0, 0}); const bool num = k.values.empty(); k.count.assign(k.values.size(), 0);
            for (u64 b = 0; b < z.size(); b++) { u64 m = 0, lo = ~0ULL, hi = 0; for (u64 d = b * Z; d < std::min(n, (b + 1) * Z); d++) { const u32 x = k.at(d); if (num) { lo = std::min<u64>(lo, x); hi = std::max<u64>(hi, x); } else { m |= 1ULL << (x & 63); k.count[x]++; } } z[b] = num ? std::make_pair(lo, hi) : std::make_pair(m, (u64)0); }
        }
        if (c.count("session")) { const Col& s = c.at("session"); ses.assign(s.values.size(), {~0u, 0}); for (u64 d = 0; d < n; d++) { auto& x = ses[s.at(d)]; x.first = std::min(x.first, (u32)d); x.second = (u32)d + 1; } }
        for (auto& [t, l] : extra) for (u32 d : l) zone["tool"][d / Z].first |= 1ULL << (t & 63);
    }
};
// ---- filter: And / Or / Not over tests of one field
struct Dead { std::vector<u64> bits; std::vector<u32> list; bool has(u64 d) const { return bits[d >> 6] >> (d & 63) & 1; } };  // deleted events of a segment
struct Filt {
    const Dead* dead = nullptr;  // only on the outermost filter
    enum K { ALL, AND, OR, NOT, SET, RANGE } k = ALL; std::vector<Filt> sub; const Col* col = nullptr; const std::vector<std::pair<u64, u64>>* zone = nullptr;
    std::vector<u8> lut; u64 zmask = 0, lo = 0, hi = ~0ULL; std::vector<u32> also; bool len = false; const u64* D = nullptr; u64 nd = 0, end = 0; u64 d0 = 0, d1 = ~0ULL; double est = 1;
    bool test(u64 d) const {
        if (dead && dead->has(d)) return false;
        switch (k) {
            case ALL: return true;
            case AND: for (auto& s : sub) if (!s.test(d)) return false; return true;
            case OR: for (auto& s : sub) if (s.test(d)) return true; return false;
            case NOT: return !sub[0].test(d);
            case SET: return lut[col->at(d)] || (!also.empty() && std::binary_search(also.begin(), also.end(), (u32)d));
            default: { const u64 x = len ? (d + 1 < nd ? D[d + 1] : end) - D[d] - 1 : col->at(d); return x >= lo && x <= hi; }
        }
    }
    bool zone_may(u64 b) const {  // can the 4096 documents of zone b hold a match?
        switch (k) {
            case AND: for (auto& s : sub) if (!s.zone_may(b)) return false; return true;
            case OR: for (auto& s : sub) if (s.zone_may(b)) return true; return false;
            case SET: return (*zone)[b].first & zmask;
            case RANGE: return len || ((*zone)[b].second >= lo && (*zone)[b].first <= hi);
            default: return true;
        }
    }
    void finish(u64 n) {  // documents that can match lie in [d0, d1); est: guess of the share that does
        d1 = std::min(d1, n); for (auto& s : sub) s.finish(n);
        if (k == AND) { for (auto& s : sub) { d0 = std::max(d0, s.d0); d1 = std::min(d1, s.d1); est = std::min(est, s.est); } if (d1 < d0) d1 = d0; }
        if (k == OR && !sub.empty()) { d0 = n; d1 = 0; est = 0; for (auto& s : sub) { d0 = std::min(d0, s.d0); d1 = std::max(d1, s.d1); est += s.est; } est = std::min(est, 1.0); if (d1 < d0) d1 = d0; }
        if (k == NOT) est = 1 - sub[0].est;
    }
};
}  // namespace fsx
#include "regex.hpp"
namespace fsx {
// ---- the query on one shard
typedef std::vector<std::string> Strs;
}  // namespace fsx
#include "fuzzy.hpp"
namespace fsx {
}  // namespace fsx
#include "gate.hpp"
namespace fsx {
struct Query { std::shared_ptr<Fuzzy> fz; std::string rank; std::vector<Strs> all; Strs none; std::shared_ptr<Regex> re; bool re_implies = false; Filt f; size_t k = 10; bool count = false; std::string group; u64 per = 1; int T = 1; };
struct Out { std::vector<u64> score; std::vector<u64> top; long long docs = -1; std::map<u64, u64> groups; std::string plan; };
inline const Grams NOGRAMS;
struct Runner {
    const Shard& s; const Cols& C; const Query& q; int drv = -1; u64 n; const Grams* G = nullptr; std::vector<std::vector<Needle>> all_n; std::vector<Needle> none_n;
    std::vector<u64> occ; std::vector<const EvRec*> rec; u64 total = 0;  // of the driving clause: matches and stored events per string
    Runner(const Shard& s, const Cols& C, const Query& q, const Grams* G = nullptr) : s(s), C(C), q(q), n(s.h.ndocs), G(G) { for (auto& c : q.all) { all_n.emplace_back(); for (auto& x : c) all_n.back().push_back(needle(x)); } for (auto& x : q.none) none_n.push_back(Needle(x, s.h.C)); }
    Needle needle(const std::string& x) const { return !x.empty() && ((u8)x[0] == 0xFF || (u8)x.back() == 0xFF || (u8)x.back() == 0xFA) ? Needle(x, nullptr) : Needle(x, s.h.C); }
    struct Th { std::string own; std::unique_ptr<Regex::Th> re; };
    const u8* text(u64 d, u64& len, Th& t) const { const u64 a = s.D[d] + 1, e = d + 1 < n ? s.D[d + 1] : s.text.end() - (s.text.end() == s.h.n ? 1 : 0); len = e - a; const auto& B = s.text.base;
        if (!s.text.z && !s.text.tc) { const size_t j = std::upper_bound(B.begin(), B.end(), a) - B.begin() - 1; if (e <= B[j + 1]) return s.text.addr(a); } t.own.clear(); s.text.copy(a, len, t.own); return (const u8*)t.own.data(); }
    // x occurs in the event; a first byte 0xFF or last byte 0xFF / 0xFA stands for the start or end of the event
    static bool has(const u8* p, u64 n, const Needle& N) { const std::string& x = N.x;
        const size_t a = !x.empty() && (u8)x[0] == 0xFF, z = x.size() > a && ((u8)x.back() == 0xFF || (u8)x.back() == 0xFA), m = x.size() - a - z; const char* y = x.data() + a;
        if (!a && !z) return N.in(p, n); if (m > n) return false; if (a && z) return m == n && !memcmp(p, y, m); return !memcmp(a ? p : p + n - m, y, m);
    }
    // the conditions on the text; skip: clause known to hold
    bool text_ok(u64 d, int skip, Th& t) const {
        const bool more = q.re || q.fz || !q.none.empty() || (int)q.all.size() > (skip >= 0 ? 1 : 0); if (!more) return true;
        u64 len; const u8* p = text(d, len, t);
        for (int c = 0; c < (int)q.all.size(); c++) { if (c == skip || (q.re && q.re_implies && skip >= 0)) continue; bool any = false; for (auto& x : all_n[c]) if (has(p, len, x)) { any = true; break; } if (!any) return false; }
        for (auto& x : none_n) if (x.in(p, len)) return false;
        if (q.fz && !q.fz->in(p, len)) return false;
        if (q.re) { if (!t.re) t.re.reset(new Regex::Th(*q.re)); if (!q.re->test(p, len, *t.re)) return false; }
        return true;
    }
    bool ok(u64 d, int skip, Th& t) const { return d >= q.f.d0 && d < q.f.d1 && q.f.test(d) && text_ok(d, skip, t); }
    const Strs& D() const { return q.all[drv]; }
    u64 dead_with(const std::string& x) const { if (!q.f.dead) return 0; u64 c = 0; Th t; const Needle N = needle(x); for (u32 d : q.f.dead->list) { u64 len; const u8* p = text(d, len, t); c += has(p, len, N); } return c; }  // deleted events that hold x: stored counts include them
    void pick() {  // the clause with the fewest matches drives
        std::vector<u64> o; for (int c = 0; c < (int)q.all.size(); c++) { u64 t = 0; o.clear(); for (auto& x : q.all[c]) { o.push_back(x.empty() ? s.h.n : count2(s, (const u8*)x.data(), x.size())); t += o.back(); } if (drv < 0 || t < total) { drv = c; total = t; occ = o; } }
    }
    bool rows(const std::string& x, u64& lo, u64& hi) const { int k = (int)x.size(); lo = 0; hi = s.h.n; while (k > 0 && lo < hi) s.bstep((u8)x[--k], lo, hi); return lo < hi; }
    // documents of the driving clause, all of them, sorted from the newest
    std::vector<u64> locate_docs() const {
        std::vector<u64> d; std::vector<u64> r, p;
        for (size_t i = 0; i < D().size(); i++) if (occ[i]) { const Shard::Hits H = search2(s, (const u8*)D()[i].data(), D()[i].size()); if (H.direct) { for (u64 x : H.pos) d.push_back(s.doc_of(x)); continue; } r.clear(); for (u64 x = H.lo; x < H.hi; x++) r.push_back(x); s.locate_rows(r, p); for (u64 x : p) d.push_back(s.doc_of(x)); }
        std::sort(d.begin(), d.end(), std::greater<u64>()); d.erase(std::unique(d.begin(), d.end()), d.end()); return d;
    }
    // newest matches before document `from`: reading events back, checking the fields first. false: budget (bytes of text, or fields at 16 bytes each) used up
    bool back(u64& from, std::vector<u64>& out, int T, double budget) const {
        double used = 0; const u64 stop = q.f.d0;
        while (from > stop && out.size() < q.k) {
            if (used > budget) return false;
            std::vector<u64> cut{from}; for (int i = 0; i < T && cut.back() > stop; i++) { u64 e = cut.back(), z = (e - 1) / Cols::Z; if (C.n) while (z * Cols::Z > stop && !q.f.zone_may(z)) z--; e = std::min(e, (z + 1) * Cols::Z); if (e != cut.back()) { if (cut.size() > 1) break; from = e; cut[0] = e; } cut.push_back(std::max(stop, e > 1024 ? std::max(z * Cols::Z, e - 1024) : 0)); }
            const int m = (int)cut.size() - 1; std::vector<std::vector<u64>> hit(m); std::vector<double> u(m, 0);
#pragma omp parallel for schedule(static, 1) num_threads(T) if (T > 1)
            for (int i = 0; i < m; i++) { Th t; for (u64 d = cut[i]; d-- > cut[i + 1];) { u[i] += 16; if (d >= q.f.d1 || !q.f.test(d)) continue; u[i] += 200 + (d + 1 < n ? s.D[d + 1] : s.text.end()) - s.D[d]; if (text_ok(d, -1, t)) { hit[i].push_back(d); if (T == 1 && out.size() + hit[i].size() >= q.k) break; } } }
            for (int i = 0; i < m; i++) { used += u[i] / m; for (u64 d : hit[i]) if (out.size() < q.k) out.push_back(d); }
            from = cut.back();
        }
        return true;
    }
    // the same from the rows of the driving clause: opens the 64 rows with the newest event first. false: budget (seconds) used up; can go on later, also from an older event
    struct Rows { struct It { u32 m; u32 lev; u64 b; u32 r; bool operator<(const It& o) const { return m < o.m; } }; std::vector<It> h; std::vector<u64> found, seen; bool begun = false; size_t batch = 0; };
    bool from_rows(Rows& S, const std::vector<std::pair<u64, u64>>& R, u64 from, std::vector<u64>& out, int T, double budget) const {
        typedef Rows::It It; auto& h = S.h; auto &found = S.found, &seen = S.seen; size_t& batch = S.batch; const double t0 = now(); const size_t want = q.k - out.size();
        if (!S.begun) { u64 blocks = 0; for (auto& x : R) blocks += (x.second - x.first) / 4096; if (blocks * 1e-8 > budget) return false; S.begun = true; batch = 4 * T;
            for (u32 i = 0; i < R.size(); i++) for (u64 b = R[i].first / 64; b * 64 < R[i].second;) { if (b % 64 == 0 && b * 64 >= R[i].first && (b + 64) * 64 <= R[i].second) { h.push_back({s.X2[b / 64], 2, b / 64, i}); b += 64; } else { h.push_back({s.X1[b], 1, b, i}); b++; } }
            std::make_heap(h.begin(), h.end()); }
        else { found.erase(found.begin(), std::partition_point(found.begin(), found.end(), [&](u64 d) { return d >= from; })); if (found.size() > want) found.resize(want); }
        std::vector<u64> r;
        while (!h.empty()) {
            const u64 bar = std::max<u64>(found.size() >= want ? found[want - 1] + 1 : 0, q.f.d0); if (h.front().m < bar) break; const double left = budget - (now() - t0); if (left < 0) return false; r.clear(); size_t nb = 0; const size_t most = std::min<size_t>(batch, (size_t)std::max(4.0, std::min(1e6, left * 3e4 * T)));  // 64 rows: about 30 us
            while (!h.empty() && nb < most && h.front().m >= bar) { const It x = h.front(); std::pop_heap(h.begin(), h.end()); h.pop_back(); if (x.lev == 2) { for (u64 b = x.b * 64; b < x.b * 64 + 64; b++) { h.push_back({s.X1[b], 1, b, x.r}); std::push_heap(h.begin(), h.end()); } continue; }
                for (u64 y = std::max(R[x.r].first, x.b * 64); y < std::min(R[x.r].second, x.b * 64 + 64); y++) r.push_back(y); nb++; }
            if (r.empty()) break;
            std::sort(r.begin(), r.end()); const int U = (int)std::min<size_t>(T, (r.size() + 127) / 128); std::vector<std::vector<u64>> part(U);
#pragma omp parallel for schedule(static, 1) num_threads(U) if (U > 1)
            for (int u = 0; u < U; u++) { std::vector<u64> a(r.begin() + r.size() * u / U, r.begin() + r.size() * (u + 1) / U), p; s.locate_rows(a, p); for (u64 x : p) { const u64 d = s.doc_of(x); if (d < from && d >= bar) part[u].push_back(d); } }
            std::vector<u64> c; for (auto& p : part) c.insert(c.end(), p.begin(), p.end()); std::sort(c.begin(), c.end(), std::greater<u64>()); c.erase(std::unique(c.begin(), c.end()), c.end());
            std::vector<u64> fresh; std::set_difference(c.begin(), c.end(), seen.begin(), seen.end(), std::back_inserter(fresh), std::greater<u64>()); std::vector<u8> good(fresh.size(), 0);
#pragma omp parallel num_threads(T) if (T > 1 && fresh.size() > 256)
            { Th t;
#pragma omp for schedule(dynamic, 64)
              for (size_t i = 0; i < fresh.size(); i++) good[i] = ok(fresh[i], drv, t); }
            const size_t k0 = seen.size(); seen.insert(seen.end(), fresh.begin(), fresh.end()); std::inplace_merge(seen.begin(), seen.begin() + k0, seen.end(), std::greater<u64>());
            for (size_t i = 0; i < fresh.size(); i++) if (good[i]) found.push_back(fresh[i]); std::sort(found.begin(), found.end(), std::greater<u64>()); if (found.size() > want) found.resize(want);
            batch = std::min<size_t>(batch * 2, 4096);
        }
        out.insert(out.end(), found.begin(), found.end()); return true;
    }
    // the conditions on the text of a candidate. sure: those on strings hold
    bool gate_ok(const Gate& g, const Cand& c, int skip, bool sure, Th& t) const {
        if (sure && !q.re && !q.fz) return true; u64 len; const u8* p = text(c.d, len, t);
        if (!sure) { const u32 z = g.end(c.u); u64 done = 0;
            for (auto& C : g.all) { if (C.id < 64) done |= 1ULL << C.id; if (C.id == skip || C.exact()) continue; bool any = false; for (auto& x : C.v) if (g.in(x, p, len, c.u, z) && (x.plain || has(p, len, needle(x.x)))) { any = true; break; } if (!any) return false; }
            for (auto& x : g.none) if (x.rare != ~0ULL ? !x.exact && x.seen && g.in(x, p, len, c.u, z) : x.nd.in(p, len)) return false;
            if (g.rest) for (int i = 0; i < (int)q.all.size(); i++) { if (i == skip || (i < 64 && done >> i & 1)) continue; bool any = false; for (auto& x : all_n[i]) if (has(p, len, x)) { any = true; break; } if (!any) return false; } }
        if (q.fz && !(g.fz ? g.fuzzy_in(p, len, c.u, g.end(c.u)) : q.fz->in(p, len))) return false;
        if (q.re) { if (!t.re) t.re.reset(new Regex::Th(*q.re)); if (!q.re->test(p, len, *t.re)) return false; }
        return true;
    }
    // the candidates in v, in this order, that pass; f returns false to stop. Memory of the next ones is fetched ahead. Returns how many were checked (all, or fewer when the deadline passed or f stopped)
    template <class F> size_t check(const Gate& g, const std::vector<Cand>& v, int skip, bool sure, Th& t, double end, F f, const std::function<bool()>& stop = nullptr) const {
        const bool raw = !(sure && !q.re && !q.fz) && !s.text.z && !s.text.tc; if (raw) for (size_t i = 0; i < std::min<size_t>(v.size(), 24); i++) __builtin_prefetch(&s.D[v[i].d]);
        const auto pf = [&](size_t i) { const u64 a = s.D[v[i].d] + 1; const auto& B = s.text.base; const size_t j = std::upper_bound(B.begin(), B.end(), a) - B.begin() - 1; if (a + 640 <= B[j + 1]) { const u8* p = s.text.addr(a); for (int l = 0; l < 10; l++) __builtin_prefetch(p + 64 * l); } };
        if (raw) for (size_t i = 0; i < std::min<size_t>(v.size(), 6); i++) pf(i);
        for (size_t i = 0; i < v.size(); i++) { if (raw) { if (i + 24 < v.size()) __builtin_prefetch(&s.D[v[i + 24].d]); if (i + 6 < v.size()) pf(i + 6); if (i % 8 == 7 && (now() > end || (stop && stop()))) return i; } if (gate_ok(g, v[i], skip, sure, t) && !f(v[i].d)) return i + 1; }
        return v.size();
    }
    // candidates of a zone of the lists in [lo, hi) that pass the filter, newest first. bits: only these events (a bitmap over all)
    bool cands(Gate& g, u64 z, u64 lo, u64 hi, std::vector<Cand>& v, const u64* bits = nullptr, int skip = -1) const {
        v.clear(); const u64 a = G->first[z], e = G->first[z + 1]; lo = std::max({lo, a, q.f.d0}); hi = std::min({hi, e, q.f.d1}); if (hi <= lo) return false;
        if (C.n) { bool may = false; for (u64 b = lo / Cols::Z; b <= (hi - 1) / Cols::Z; b++) may |= q.f.zone_may(b); if (!may) return false; }
        const u64* st = G->starts + z * GW; Gate::Map m; u32 pre[GW]; { u32 c = 0; for (u32 w = 0; w < GW; w++) { pre[w] = c; c += __builtin_popcountll(st[w]); } }
        if (bits) { u64 any = 0; for (u32 w = 0; w < GW; w++) { const u64 d = a + pre[w]; const u32 k = d & 63; u64 x = bits[d >> 6] >> k; if (k) x |= bits[(d >> 6) + 1] << (64 - k); any |= m[w] = _pdep_u64(x, st[w]); } if (!any) return false; } else memcpy(m.data(), st, sizeof m);
        if (lo > a || hi < e) for (u32 w = 0; w < GW; w++) { const u64 d = a + pre[w]; const int c = __builtin_popcountll(st[w]); if (d >= hi || d + c <= lo) { m[w] = 0; continue; } u64 k = ~0ULL; if (d < lo) k &= ~0ULL << (lo - d); if (d + c > hi) k &= ~0ULL >> (64 - (hi - d)); m[w] &= _pdep_u64(k, st[w]); }
        if (!g.zone(z, m.data(), skip)) return false; const bool any = q.f.k == Filt::ALL && !q.f.dead;
        for (int w = GW - 1; w >= 0; w--) for (u64 x = m[w]; x;) { const int i = 63 - __builtin_clzll(x); x ^= 1ULL << i; const u64 d = a + pre[w] + __builtin_popcountll(st[w] & ((1ULL << i) - 1)); if (any || q.f.test(d)) v.push_back({d, (u32)(64 * w + i)}); }
        return !v.empty();
    }
    // newest matches before `from` through the gate; false: `budget` seconds used up, from: where to go on
    bool gated(Gate& g, u64& from, std::vector<u64>& out, int T, double budget) const {
        const double end = now() + budget; int batch = 1; std::vector<Gate> gs; if (T > 1) gs.assign(T, g); const bool sure = g.sure();
        while (from > q.f.d0 && out.size() < q.k) { if (now() >= end) return false; const u64 z1 = G->zone_of(from - 1), z0 = G->zone_of(q.f.d0);
            if (T == 1) { std::vector<Cand> v; Th t; for (u64 z = z1 + 1; z-- > z0 && out.size() < q.k && now() < end;) { if (cands(g, z, 0, from, v)) { const size_t c = check(g, v, -1, sure, t, end, [&](u64 d) { out.push_back(d); return out.size() < q.k; }); if (c < v.size()) { from = v[c].d + 1; break; } } from = std::max<u64>(q.f.d0, G->first[z]); } continue; }
            const int m = (int)std::min<u64>(batch, z1 - z0 + 1); std::vector<std::vector<u64>> hit(m); std::vector<u64> to(m); std::atomic<int> nx{0}; std::unique_ptr<std::atomic<u32>[]> cnt(new std::atomic<u32>[m]()); const size_t want = q.k - out.size();
#pragma omp parallel num_threads(std::min(T, m)) if (m > 1)
            { std::vector<Cand> v; Th t; Gate& h = gs[omp_get_thread_num()]; for (int i; (i = nx++) < m;) { const auto stop = [&] { size_t c = 0; for (int j = 0; j < i; j++) c += cnt[j].load(std::memory_order_relaxed); return c >= want; }; if (stop()) break; to[i] = std::max<u64>(q.f.d0, G->first[z1 - i]); if (cands(h, z1 - i, 0, from, v)) { const size_t c = check(h, v, -1, sure, t, end, [&](u64 d) { hit[i].push_back(d); cnt[i].fetch_add(1, std::memory_order_relaxed); return hit[i].size() < want; }, stop); if (c < v.size()) to[i] = v[c].d + 1; } } }
            for (int i = 0; i < m; i++) { for (u64 d : hit[i]) if (out.size() < q.k) out.push_back(d); from = to[i]; if (out.size() >= q.k || from > std::max<u64>(q.f.d0, G->first[z1 - i])) break; }
            batch = std::min(batch * 4, 32 * T); }
        return true;
    }
    void add_group(std::vector<u64>& g, u64 d, const Col& c) const { const u64 x = c.at(d) / q.per; if (x < g.size()) g[x]++; }
    // the k events with the highest value of a number field (newest first among equals) that meet all conditions: 4096 events at a time, highest maximum first
    void ranked(Out& o) const {
        const Col& c = C.c.at(q.rank); const auto& z = C.zone.at(q.rank); std::vector<std::pair<u64, u64>> ord; if (q.f.d1 <= q.f.d0) { o.docs = 0; return; }
        if (C.best.count(q.rank)) {  // the highest scores of all events, while matches are frequent enough among them
            const std::vector<u32>& B = C.best.at(q.rank); const bool words = !q.all.empty() || !q.none.empty() || q.re || q.fz; const double t1 = now() + (words ? 1e-3 : 1); if (drv < 0 || total > 20 * q.k * (n / Cols::BEST + 1) / 10) {
                Th t; size_t i = 0; for (; i < B.size() && o.top.size() < q.k; i++) { if (words && i % 16 == 15 && now() > t1) break; if (i + 8 < B.size()) __builtin_prefetch(&s.D[B[i + 8]]); if (ok(B[i], -1, t)) { o.top.push_back(B[i]); o.score.push_back(c.at(B[i])); } }
                o.plan = "best"; if (o.top.size() >= q.k || (i == B.size() && i == n)) return; o.top.clear(); o.score.clear(); } }
        Gate gate(s, G ? *G : NOGRAMS, q.all, q.none);
        if (gate.on && total > 4000) {  // the lists: the highest score of a candidate in every zone, then the zones from the highest
            typedef std::pair<u64, u64> P; const u64 z0 = G->zone_of(q.f.d0), z1 = G->zone_of(q.f.d1 - 1); std::vector<std::pair<u32, u32>> ord(z1 - z0 + 1); std::vector<P> best; std::atomic<size_t> nx{0}; std::atomic<u64> bar{0}; const int T = q.T; const bool sure = gate.sure(); o.plan = "rank lists";
#pragma omp parallel num_threads(T) if (T > 1)
            { Gate g = gate; std::vector<Cand> v; Th t; std::vector<P> h; std::vector<std::pair<u64, size_t>> w;
#pragma omp for schedule(dynamic, 16)
              for (u64 z = z0; z <= z1; z++) { u32 m = 0; if (cands(g, z, 0, n, v)) for (auto& x : v) m = std::max(m, c.at(x.d) + 1); ord[z - z0] = {m, (u32)z}; }
#pragma omp single
              std::sort(ord.rbegin(), ord.rend());
              for (size_t i; (i = nx++) < ord.size();) { if (!ord[i].first || ord[i].first - 1 < bar.load()) break; cands(g, ord[i].second, 0, n, v); w.clear(); const u64 b0 = bar.load(); for (size_t j = 0; j < v.size(); j++) if (c.at(v[j].d) >= b0) w.push_back({(u64)c.at(v[j].d) << 32 | v[j].d, j}); std::sort(w.rbegin(), w.rend());
                  for (auto& x : w) { const P y{x.first >> 32, v[x.second].d}; if (y.first < bar.load() || (h.size() >= q.k && y < h.back())) break; if (!gate_ok(g, v[x.second], -1, sure, t)) continue; h.insert(std::upper_bound(h.begin(), h.end(), y, std::greater<P>()), y); if (h.size() > q.k) h.pop_back(); if (h.size() == q.k) { u64 b = bar.load(); while (h.back().first > b && !bar.compare_exchange_weak(b, h.back().first)) {} } } }
#pragma omp critical
              best.insert(best.end(), h.begin(), h.end()); }
            std::sort(best.rbegin(), best.rend()); if (best.size() > q.k) best.resize(q.k); for (auto& x : best) { o.top.push_back(x.second); o.score.push_back(x.first); } return;
        }
        std::vector<u64> cand; bool have = false; if (drv >= 0 && total <= 200000) { cand = locate_docs(); have = true; }  // few matches: only those
        typedef std::pair<u64, u64> P; std::vector<P> best; auto worse = std::greater<P>(); const auto put = [&](std::vector<P>& h, P x) { if (h.size() < q.k) { h.push_back(x); std::push_heap(h.begin(), h.end(), worse); } else if (x > h.front()) { std::pop_heap(h.begin(), h.end(), worse); h.back() = x; std::push_heap(h.begin(), h.end(), worse); } };
        if (have) { Th t; std::vector<P> v; for (u64 d : cand) if (d >= q.f.d0 && d < q.f.d1) v.push_back({c.at(d), d}); std::sort(v.rbegin(), v.rend()); for (auto& x : v) { if (best.size() >= q.k) break; if (ok(x.second, drv, t)) best.push_back(x); } o.plan = "rank rare"; }
        else {
            for (u64 b = q.f.d0 / 4096; b <= (q.f.d1 - 1) / 4096; b++) if (q.f.zone_may(b)) ord.push_back({z[b].second, b}); std::sort(ord.rbegin(), ord.rend()); o.plan = "rank zones"; std::atomic<size_t> nx{0}; std::atomic<u64> bar{0}; const int T = q.T;
#pragma omp parallel num_threads(T) if (T > 1)
            { Th t; std::vector<P> h, v; for (size_t i; (i = nx++) < ord.size();) { const u64 lim = bar.load(); if (ord[i].first < lim) break; v.clear(); for (u64 d = std::max(q.f.d0, ord[i].second * 4096); d < std::min(q.f.d1, ord[i].second * 4096 + 4096); d++) { const u64 x = c.at(d); if (x >= lim && q.f.test(d)) v.push_back({x, d}); }
                  std::sort(v.rbegin(), v.rend()); for (auto& x : v) { if (h.size() >= q.k && x < h.front()) break; if (text_ok(x.second, -1, t)) put(h, x); }
                  if (h.size() >= q.k) { u64 b = bar.load(); while (h.front().first > b && !bar.compare_exchange_weak(b, h.front().first)) {} } }
#pragma omp critical
              for (auto& x : h) put(best, x); }
        }
        std::sort(best.rbegin(), best.rend()); for (auto& x : best) { o.top.push_back(x.second); o.score.push_back(x.first); }
    }
    // newest events with a string within some typos of q.fz (q.all: without its pieces), through the lists only. false: not enough of them in the time given; from: where to go on
    bool typos_first(Out& o, u64& from, double budget) const { from = q.f.d1; if (!G || !G->h || q.f.d1 <= q.f.d0) return false; Gate g(s, *G, q.all, q.none); g.fuzzy(*q.fz); if (!g.fz) return false; o.plan = "pieces"; const double e = now() + budget; return gated(g, from, o.top, 1, budget / 8) || gated(g, from, o.top, q.T, e - now()); }
    void run(Out& o) {
        if (!q.rank.empty()) { pick(); if (drv >= 0 && !total) { o.docs = 0; return; } ranked(o); return; }
        const Col* gc = q.group.empty() ? nullptr : &C.c.at(q.group); const bool all = q.count || gc; const int T = q.T; static const bool trace = getenv("ILOGS_TRACE"); double tr = trace ? now() : 0; const auto TR = [&](const char* w) { if (trace) { const double x = now(); fprintf(stderr, "%s %.1f ms, ", w, (x - tr) * 1e3); tr = x; } }; if (q.f.d1 <= q.f.d0) { o.docs = 0; o.plan = "empty"; return; }
        pick(); if (drv >= 0 && !total) { o.docs = 0; o.plan = "no match"; return; }
        TR("pick"); const bool plain = q.f.k == Filt::ALL && (!q.f.dead || q.f.dead->list.size() <= 20000) && !q.re && !q.fz && q.none.empty() && q.all.size() == 1 && q.all[0].size() == 1; Th t0;
        static const int force = getenv("ILOGS_PLAN") ? atoi(getenv("ILOGS_PLAN")) : 0;  // tests: 1: always the lists, 2: also prove first
        if (drv >= 0 && total <= (all ? 4096 : 256) && !force) {  // few matches: all of them
            const std::vector<u64> d = locate_docs(); long long c = 0; o.plan = "rare"; for (u64 x : d) if (ok(x, drv, t0)) { c++; if (o.top.size() < q.k) o.top.push_back(x); if (gc) o.groups[gc->at(x) / q.per]++; if (!all && o.top.size() >= q.k) return; } o.docs = c; return;
        }
        u64 from = q.f.d1; Gate gate(s, G ? *G : NOGRAMS, plain && !gc && o.docs >= 0 ? std::vector<Strs>() : q.all, q.none);
        if (plain && !gc) { u64 c; if (const EvRec* r = s.ht_events((const u8*)D()[0].data(), D()[0].size(), c)) { o.docs = r->docs - (all ? dead_with(D()[0]) : 0); if (!all && q.f.dead) o.docs = -1; if (!q.k) { o.plan = "stored"; return; } } }  // the number of events is stored too
        if (drv >= 0 && q.k) {  // the newest 10 events stored with every common string
            u64 hor = 0; std::vector<u64> d; for (size_t i = 0; i < D().size(); i++) if (occ[i]) { u64 c; const EvRec* r = s.ht_events((const u8*)D()[i].data(), D()[i].size(), c); if (plain && r && !q.f.dead) o.docs = r->docs; if (!r) { hor = n; break; } int m = 0; while (m < 10 && r->top[m] != ~0u) d.push_back(r->top[m++]); if (r->docs > 10) hor = std::max<u64>(hor, r->top[9]); }
            if (hor < n) { std::sort(d.begin(), d.end(), std::greater<u64>()); d.erase(std::unique(d.begin(), d.end()), d.end()); for (u64 x : d) if (x >= hor && o.top.size() < q.k && ok(x, drv, t0)) o.top.push_back(x); from = std::min(from, hor); o.plan = "stored"; }
        }
        if (o.top.size() < q.k && from > q.f.d0) {
            if (gate.on) {  // in turns, with growing budgets: the lists, zone by zone, and the rows of the driving clause (0.5 us each)
                std::vector<std::pair<u64, u64>> R; if (drv >= 0 && s.X1) for (size_t i = 0; i < D().size(); i++) { u64 lo, hi; if (occ[i] && rows(D()[i], lo, hi)) R.push_back({lo, hi}); } double b = force ? 1e9 : 5e-4, spent = 0; Rows S; if (force == 2 && !q.re && !q.fz) gate.prove(s, T);
                if (!R.empty() && total <= 4000 && !force && from_rows(S, R, from, o.top, T, 1e9)) o.plan += "+rows"; else for (;; b *= 4) { const bool fin = gated(gate, from, o.top, spent > 0 ? T : 1, b); TR("lists"); if (fin) { o.plan += "+lists"; break; } if (!R.empty() && from_rows(S, R, from, o.top, T, b)) { TR("rows"); o.plan += "+rows"; break; } TR("rows"); if ((spent += 2 * b) > 1.5e-2 * gate.strings / T && !q.re && !q.fz && !gate.proved) { gate.prove(s, T); TR("prove"); if (gate.sure()) o.plan += " exact"; } } }
            else if (drv < 0 || !s.X1) { back(from, o.top, T, 1e300); o.plan += "+back"; }
            else { std::vector<std::pair<u64, u64>> R; for (size_t i = 0; i < D().size(); i++) { u64 lo, hi; if (occ[i] && rows(D()[i], lo, hi)) R.push_back({lo, hi}); }
                Rows S; for (double b = 1e6 * T;; b *= 4) { if (back(from, o.top, T, b)) { o.plan += "+back"; break; } if (from_rows(S, R, from, o.top, T, b * 5e-10 / T)) { o.plan += "+rows"; break; } } }
        }
        if (!all || (plain && o.docs >= 0 && !gc)) { if (!all && !plain) o.docs = -1; return; }
        // every match: from the rows (0.5 us each) or by reading the events that pass the filter (0.13 us each, more for long ones)
        const double a = drv < 0 ? 1e300 : total * 5e-7, b = std::max(1.0, q.f.est * (q.f.d1 - q.f.d0)) * (drv < 0 && !q.re && q.none.empty() ? 2e-9 : 1.5e-7); std::vector<u64> bits; const bool lists = [&] {
            if (force && gate.on && drv >= 0) { if (force == 2) gate.prove(s, T); return true; } if (!gate.on || drv < 0 || a < 5e-3) return false; if (!q.re && !q.fz && a > 3e-2 * gate.strings) gate.prove(s, T); if (!q.re && !q.fz && gate.sure()) return true;
            double best = 1e300; for (auto& c : gate.all) { double t = 0; for (auto& x : c.v) t += x.got ? x.got * 5e-7 : 1e300; best = std::min(best, t); } TR("prove"); return q.f.est * best + 1e-2 * gate.strings < a; }(), loc = !lists && a < b, sure = gate.on && !q.re && !q.fz && gate.sure(lists ? -1 : drv); if (lists) o.plan += sure ? "|lists exact" : "|lists";
        if (loc) { bits.assign(n / 64 + 2, 0); o.plan += "|locate"; for (size_t i = 0; i < D().size(); i++) { u64 lo, hi; if (!occ[i] || !rows(D()[i], lo, hi)) continue;
#pragma omp parallel for schedule(dynamic, 1) num_threads(T) if (T > 1)
                for (u64 g = lo; g < hi; g += 512) { std::vector<u64> r, p; for (u64 x = g; x < std::min(hi, g + 512); x++) r.push_back(x); s.locate_rows(r, p); u64 last = ~0ULL; for (u64 x : p) { const u64 d = s.doc_of(x); if (d != last) { last = d; const u64 m = 1ULL << (d & 63); if (!(__atomic_load_n(&bits[d >> 6], __ATOMIC_RELAXED) & m)) __atomic_fetch_or(&bits[d >> 6], m, __ATOMIC_RELAXED); } } } } } else if (!lists) o.plan += "|scan";
        TR("find"); long long c = 0; const u64 gn = gc ? (gc->values.empty() ? 0 : gc->values.size()) : 0; u64 gmax = gn; if (gc && gc->values.empty()) { for (auto& z : C.zone.at(q.group)) gmax = std::max(gmax, z.second / q.per + 1); if (gmax > 50000000) throw std::runtime_error("too many groups: use a coarser step"); } std::vector<u64> tot(gmax, 0);
const bool parts = lists || (loc && sure && gate.on); const u64 za = parts ? G->zone_of(q.f.d0) : q.f.d0 / 4096, zb = parts ? G->zone_of(q.f.d1 - 1) : (q.f.d1 - 1) / 4096;  // through the lists, or by zones of 4096 events
#pragma omp parallel num_threads(T) reduction(+ : c) if (T > 1)
        { Th t; std::vector<u64> g(gmax, 0); Gate mine; if (parts) mine = gate; std::vector<Cand> v;
#pragma omp for schedule(dynamic, 1)
          for (u64 z = za; z <= zb; z++) {
              if (parts) { if (cands(mine, z, 0, n, v, loc ? bits.data() : nullptr, loc ? drv : -1)) check(mine, v, loc ? drv : -1, sure, t, 1e300, [&](u64 d) { c++; if (gc) add_group(g, d, *gc); return true; }); continue; }
              if (C.n && !q.f.zone_may(z)) continue; for (u64 d = std::max(q.f.d0, z * 4096); d < std::min(q.f.d1, (z + 1) * 4096); d++) { if (loc) { if (!(bits[d >> 6] >> (d & 63) & 1)) { if (!bits[d >> 6]) d |= 63; continue; } } if (!ok(d, loc ? drv : -1, t)) continue; c++; if (gc) add_group(g, d, *gc); } }
#pragma omp critical
          for (u64 i = 0; i < gmax; i++) tot[i] += g[i]; }
        TR("check"); o.docs = c; for (u64 i = 0; i < gmax; i++) if (tot[i]) o.groups[i] = tot[i];
    }
};
}  // namespace fsx
#include "wrank.hpp"
namespace fsx {
// strings that occur and equal x when case is ignored (ASCII); false: more than most steps
static inline bool case_variants(const Shard& s, const std::string& x, u64 most, Strs& out) {
    struct St { int k; u64 lo, hi; std::string t; }; std::vector<St> st{{(int)x.size(), 0, s.h.n, ""}}; u64 steps = 0;
    while (!st.empty()) { St a = std::move(st.back()); st.pop_back(); if (!a.k) { std::reverse(a.t.begin(), a.t.end()); out.push_back(a.t); continue; } const u8 c = (u8)x[a.k - 1], alt = isalpha(c) ? c ^ 32 : c;
        for (int v = 0; v < (alt != c ? 2 : 1); v++) { if (++steps > most) return false; u64 lo = a.lo, hi = a.hi; const u8 b = v ? alt : c; s.bstep(b, lo, hi); if (lo < hi) st.push_back({a.k - 1, lo, hi, a.t + (char)b}); } }
    return true;
}
// the strings with one byte of each set that occur, found from the last set to the first. false: more than most steps or strings
static inline bool expand_sets(const Shard& s, const Strs& sets, u64 most, size_t keep, Strs& out) {
    struct St { int k; u64 lo, hi; std::string t; }; std::vector<St> st{{(int)sets.size(), 0, s.h.n, ""}}; u64 steps = 0;
    while (!st.empty()) { St a = std::move(st.back()); st.pop_back(); if (!a.k) { if (out.size() >= keep) return false; std::reverse(a.t.begin(), a.t.end()); out.push_back(a.t); continue; }
        for (char c : sets[a.k - 1]) { if (++steps > most) return false; u64 lo = a.lo, hi = a.hi; s.bstep((u8)c, lo, hi); if (lo < hi) st.push_back({a.k - 1, lo, hi, a.t + c}); } }
    return true;
}
inline bool Ranker::case_forms(const std::string& x, Strs& out) const { return case_variants(s, x, 100000, out); }
}  // namespace fsx
