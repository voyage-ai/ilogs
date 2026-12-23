// Queries over events: conditions on their text (every clause must hold; a clause is one of several strings), strings that must not occur, a regular expression,
// and a filter on their fields (cols.bin, fields.py). Results: the newest k events, on request the exact number of events and their numbers per value of a field.
// One plan for all: the clause with the fewest matches (known exactly in microseconds) leads to candidate events, everything else is checked on those. Where the
// better way depends on where the matches lie, two ways take turns with growing budgets, so the time stays within a small factor of the better one.
#pragma once
#include "fsx.hpp"
#include "words.hpp"
#include <dlfcn.h>
#include <parallel/algorithm>
#include <fstream>
#include <map>
#include <memory>
#include <unordered_map>
namespace fsx {
// ---- fields of the events
struct Col { std::string type; const u8* p = nullptr; std::vector<std::string> values; std::unordered_map<std::string, u32> code; std::vector<u64> count; int w = 0;
    u32 at(u64 d) const { return w == 1 ? p[d] : w == 2 ? ((const uint16_t*)p)[d] : ((const uint32_t*)p)[d]; } };
struct Cols {
    Region r, r2; std::map<std::string, Col> c; u64 n = 0; std::vector<std::pair<u32, u32>> ses;  // first and last + 1 document of every session number
    std::map<u32, std::vector<u32>> extra;  // tool code -> events that call it after another one
    static constexpr u64 Z = 4096; std::map<std::string, std::vector<std::pair<u64, u64>>> zone;  // per 4096 documents: which codes occur (code mod 64), or least and greatest number
    void open(const std::string& dir, bool ram, u64 ndocs) {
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
// ---- PCRE2 (the system's libpcre2-8, loaded when first used)
struct Pcre {
    void* (*compile)(const u8*, size_t, uint32_t, int*, size_t*, void*) = nullptr; int (*jit)(void*, uint32_t) = nullptr; void* (*mdata)(const void*, void*) = nullptr; void* (*mctx)(void*) = nullptr; int (*limit)(void*, uint32_t) = nullptr;
    int (*match)(const void*, const u8*, size_t, size_t, uint32_t, void*, void*) = nullptr; int (*msg)(int, u8*, size_t) = nullptr; void (*code_free)(void*) = nullptr; void (*md_free)(void*) = nullptr; void (*mc_free)(void*) = nullptr;
    static const Pcre& get() {
        static const Pcre p = [] { Pcre x; const char* e = getenv("ILOGS_PCRE2"); void* h = e ? dlopen(e, RTLD_NOW) : nullptr; if (!h) h = dlopen("libpcre2-8.so.0", RTLD_NOW); if (!h) throw std::runtime_error("regular expressions need libpcre2-8.so.0");
            auto f = [&](auto& t, const char* n) { *(void**)&t = dlsym(h, n); if (!t) throw std::runtime_error(std::string("libpcre2-8 lacks ") + n); };
            f(x.compile, "pcre2_compile_8"); f(x.jit, "pcre2_jit_compile_8"); f(x.mdata, "pcre2_match_data_create_from_pattern_8"); f(x.mctx, "pcre2_match_context_create_8"); f(x.limit, "pcre2_set_match_limit_8"); f(x.match, "pcre2_match_8");
            f(x.msg, "pcre2_get_error_message_8"); f(x.code_free, "pcre2_code_free_8"); f(x.md_free, "pcre2_match_data_free_8"); f(x.mc_free, "pcre2_match_context_free_8"); return x; }();
        return p;
    }
};
struct Regex {
    void* code = nullptr; mutable std::atomic<u64> gave_up{0};  // events on which the step limit was reached (treated as no match)
    Regex(const std::string& s, bool icase) { const Pcre& P = Pcre::get(); int err; size_t at; code = P.compile((const u8*)s.data(), s.size(), (icase ? 8u : 0u) | 0x400u /* multiline */, &err, &at, nullptr);
        if (!code) { u8 b[256] = {}; P.msg(err, b, 256); throw std::runtime_error("regular expression: " + std::string((char*)b) + " at " + std::to_string(at)); } P.jit(code, 1); }
    ~Regex() { if (code) Pcre::get().code_free(code); }
    struct Th { void *md, *mc; Th(const Regex& r) { md = Pcre::get().mdata(r.code, nullptr); mc = Pcre::get().mctx(nullptr); Pcre::get().limit(mc, 2000000); } ~Th() { Pcre::get().md_free(md); Pcre::get().mc_free(mc); } };
    bool test(const u8* p, size_t n, Th& t) const { const int r = Pcre::get().match(code, p, n, 0, 0, t.md, t.mc); if (r >= 0) return true; if (r != -1) gave_up++; return false; }
};
// ---- the query on one shard
typedef std::vector<std::string> Strs;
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
struct Query { std::shared_ptr<Fuzzy> fz; std::string rank; std::vector<Strs> all; Strs none; std::shared_ptr<Regex> re; bool re_implies = false; Filt f; size_t k = 10; bool count = false; std::string group; u64 per = 1; int T = 1; };
struct Out { std::vector<u64> score; std::vector<u64> top; long long docs = -1; std::map<u64, u64> groups; std::string plan; };
struct Runner {
    const Shard& s; const Cols& C; const Query& q; int drv = -1; u64 n;
    std::vector<u64> occ; std::vector<const EvRec*> rec; u64 total = 0;  // of the driving clause: matches and stored events per string
    Runner(const Shard& s, const Cols& C, const Query& q) : s(s), C(C), q(q), n(s.h.ndocs) {}
    struct Th { std::string own; std::unique_ptr<Regex::Th> re; };
    const u8* text(u64 d, u64& len, Th& t) const { const u64 a = s.D[d] + 1, e = d + 1 < n ? s.D[d + 1] : s.text.end() - (s.text.end() == s.h.n ? 1 : 0); len = e - a; const auto& B = s.text.base;
        if (!s.text.z && !s.text.tc) { const size_t j = std::upper_bound(B.begin(), B.end(), a) - B.begin() - 1; if (e <= B[j + 1]) return s.text.addr(a); } t.own.clear(); s.text.copy(a, len, t.own); return (const u8*)t.own.data(); }
    // x occurs in the event; a first byte 0xFF or last byte 0xFF / 0xFA stands for the start or end of the event
    static bool has(const u8* p, u64 n, const std::string& x) {
        const size_t a = !x.empty() && (u8)x[0] == 0xFF, z = x.size() > a && ((u8)x.back() == 0xFF || (u8)x.back() == 0xFA), m = x.size() - a - z; const char* y = x.data() + a;
        if (!a && !z) return memmem(p, n, y, m); if (m > n) return false; if (a && z) return m == n && !memcmp(p, y, m); return !memcmp(a ? p : p + n - m, y, m);
    }
    // the conditions on the text; skip: clause known to hold
    bool text_ok(u64 d, int skip, Th& t) const {
        const bool more = q.re || q.fz || !q.none.empty() || (int)q.all.size() > (skip >= 0 ? 1 : 0); if (!more) return true;
        u64 len; const u8* p = text(d, len, t);
        for (int c = 0; c < (int)q.all.size(); c++) { if (c == skip || (q.re && q.re_implies && skip >= 0)) continue; bool any = false; for (auto& x : q.all[c]) if (has(p, len, x)) { any = true; break; } if (!any) return false; }
        for (auto& x : q.none) if (memmem(p, len, x.data(), x.size())) return false;
        if (q.fz && !q.fz->in(p, len)) return false;
        if (q.re) { if (!t.re) t.re.reset(new Regex::Th(*q.re)); if (!q.re->test(p, len, *t.re)) return false; }
        return true;
    }
    bool ok(u64 d, int skip, Th& t) const { return d >= q.f.d0 && d < q.f.d1 && q.f.test(d) && text_ok(d, skip, t); }
    const Strs& D() const { return q.all[drv]; }
    u64 dead_with(const std::string& x) const { if (!q.f.dead) return 0; u64 c = 0; Th t; for (u32 d : q.f.dead->list) { u64 len; const u8* p = text(d, len, t); c += has(p, len, x); } return c; }  // deleted events that hold x: stored counts include them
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
    // the same from the rows of the driving clause: opens the 64 rows with the newest event first. false: budget (rows) used up, nothing added
    bool from_rows(const std::vector<std::pair<u64, u64>>& R, u64 from, std::vector<u64>& out, int T, double budget) const {
        struct It { u32 m; u32 lev; u64 b; u32 r; bool operator<(const It& o) const { return m < o.m; } }; std::vector<It> h; u64 blocks = 0; for (auto& x : R) blocks += (x.second - x.first) / 4096; if (blocks > budget) return false;
        for (u32 i = 0; i < R.size(); i++) for (u64 b = R[i].first / 64; b * 64 < R[i].second;) { if (b % 64 == 0 && b * 64 >= R[i].first && (b + 64) * 64 <= R[i].second) { h.push_back({s.X2[b / 64], 2, b / 64, i}); b += 64; } else { h.push_back({s.X1[b], 1, b, i}); b++; } }
        std::make_heap(h.begin(), h.end()); std::vector<u64> found, seen, r; size_t batch = 4 * T; double used = 0; const size_t want = q.k - out.size();
        while (!h.empty()) {
            const u64 bar = std::max<u64>(found.size() >= want ? found[want - 1] + 1 : 0, q.f.d0); r.clear(); size_t nb = 0;
            while (!h.empty() && nb < batch && h.front().m >= bar) { const It x = h.front(); std::pop_heap(h.begin(), h.end()); h.pop_back(); if (x.lev == 2) { for (u64 b = x.b * 64; b < x.b * 64 + 64; b++) { h.push_back({s.X1[b], 1, b, x.r}); std::push_heap(h.begin(), h.end()); } continue; }
                for (u64 y = std::max(R[x.r].first, x.b * 64); y < std::min(R[x.r].second, x.b * 64 + 64); y++) r.push_back(y); nb++; }
            if (r.empty()) break; if ((used += r.size() + nb) > budget) return false;
            std::sort(r.begin(), r.end()); const int U = (int)std::min<size_t>(T, (r.size() + 127) / 128); std::vector<std::vector<u64>> part(U);
#pragma omp parallel for schedule(static, 1) num_threads(U) if (U > 1)
            for (int u = 0; u < U; u++) { std::vector<u64> a(r.begin() + r.size() * u / U, r.begin() + r.size() * (u + 1) / U), p; s.locate_rows(a, p); for (u64 x : p) { const u64 d = s.doc_of(x); if (d < from && d >= bar) part[u].push_back(d); } }
            std::vector<u64> c; for (auto& p : part) c.insert(c.end(), p.begin(), p.end()); std::sort(c.begin(), c.end(), std::greater<u64>()); c.erase(std::unique(c.begin(), c.end()), c.end());
            std::vector<u64> fresh; std::set_difference(c.begin(), c.end(), seen.begin(), seen.end(), std::back_inserter(fresh), std::greater<u64>()); std::vector<u8> good(fresh.size(), 0);
#pragma omp parallel num_threads(T) if (T > 1 && fresh.size() > 256)
            { Th t;
#pragma omp for schedule(dynamic, 64)
              for (size_t i = 0; i < fresh.size(); i++) good[i] = ok(fresh[i], drv, t); }
            const size_t k0 = seen.size(); seen.insert(seen.end(), fresh.begin(), fresh.end()); std::inplace_merge(seen.begin(), seen.begin() + k0, seen.end(), std::greater<u64>()); used += fresh.size();
            for (size_t i = 0; i < fresh.size(); i++) if (good[i]) found.push_back(fresh[i]); std::sort(found.begin(), found.end(), std::greater<u64>()); if (found.size() > want) found.resize(want);
            batch = std::min<size_t>(batch * 2, 4096);
        }
        out.insert(out.end(), found.begin(), found.end()); return true;
    }
    void add_group(std::vector<u64>& g, u64 d, const Col& c) const { const u64 x = c.at(d) / q.per; if (x < g.size()) g[x]++; }
    // the k events with the highest value of a number field (newest first among equals) that meet all conditions: 4096 events at a time, highest maximum first
    void ranked(Out& o) const {
        const Col& c = C.c.at(q.rank); const auto& z = C.zone.at(q.rank); std::vector<std::pair<u64, u64>> ord; if (q.f.d1 <= q.f.d0) { o.docs = 0; return; }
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
    void run(Out& o) {
        if (!q.rank.empty()) { pick(); if (drv >= 0 && !total) { o.docs = 0; return; } ranked(o); return; }
        const Col* gc = q.group.empty() ? nullptr : &C.c.at(q.group); const bool all = q.count || gc; const int T = q.T; if (q.f.d1 <= q.f.d0) { o.docs = 0; o.plan = "empty"; return; }
        pick(); if (drv >= 0 && !total) { o.docs = 0; o.plan = "no match"; return; }
        const bool plain = q.f.k == Filt::ALL && (!q.f.dead || q.f.dead->list.size() <= 20000) && !q.re && !q.fz && q.none.empty() && q.all.size() == 1 && q.all[0].size() == 1; Th t0;
        if (drv >= 0 && total <= (all ? 4096 : 256)) {  // few matches: all of them
            const std::vector<u64> d = locate_docs(); long long c = 0; o.plan = "rare"; for (u64 x : d) if (ok(x, drv, t0)) { c++; if (o.top.size() < q.k) o.top.push_back(x); if (gc) o.groups[gc->at(x) / q.per]++; if (!all && o.top.size() >= q.k) return; } o.docs = c; return;
        }
        u64 from = q.f.d1;
        if (plain && !gc) { u64 c; if (const EvRec* r = s.ht_events((const u8*)D()[0].data(), D()[0].size(), c)) { o.docs = r->docs - (all ? dead_with(D()[0]) : 0); if (!all && q.f.dead) o.docs = -1; if (!q.k) { o.plan = "stored"; return; } } }  // the number of events is stored too
        if (drv >= 0 && q.k) {  // the newest 10 events stored with every common string
            u64 hor = 0; std::vector<u64> d; for (size_t i = 0; i < D().size(); i++) if (occ[i]) { u64 c; const EvRec* r = s.ht_events((const u8*)D()[i].data(), D()[i].size(), c); if (plain && r && !q.f.dead) o.docs = r->docs; if (!r) { hor = n; break; } int m = 0; while (m < 10 && r->top[m] != ~0u) d.push_back(r->top[m++]); if (r->docs > 10) hor = std::max<u64>(hor, r->top[9]); }
            if (hor < n) { std::sort(d.begin(), d.end(), std::greater<u64>()); d.erase(std::unique(d.begin(), d.end()), d.end()); for (u64 x : d) if (x >= hor && o.top.size() < q.k && ok(x, drv, t0)) o.top.push_back(x); from = std::min(from, hor); o.plan = "stored"; }
        }
        if (o.top.size() < q.k && from > q.f.d0) {
            if (drv < 0 || !s.X1) { back(from, o.top, T, 1e300); o.plan += "+back"; }
            else { std::vector<std::pair<u64, u64>> R; for (size_t i = 0; i < D().size(); i++) { u64 lo, hi; if (occ[i] && rows(D()[i], lo, hi)) R.push_back({lo, hi}); }
                for (double b = 1e6 * T;; b *= 4) { if (back(from, o.top, T, b)) { o.plan += "+back"; break; } if (from_rows(R, from, o.top, T, b / 1000)) { o.plan += "+rows"; break; } } }
        }
        if (!all || (plain && o.docs >= 0 && !gc)) { if (!all && !plain) o.docs = -1; return; }
        // every match: from the rows (0.5 us each) or by reading the events that pass the filter (0.13 us each, more for long ones)
        const double a = drv < 0 ? 1e300 : total * 5e-7, b = std::max(1.0, q.f.est * (q.f.d1 - q.f.d0)) * (drv < 0 && !q.re && q.none.empty() ? 2e-9 : 1.5e-7); std::vector<u64> bits; const bool loc = a < b;
        if (loc) { bits.assign(n / 64 + 1, 0); o.plan += "|locate"; for (size_t i = 0; i < D().size(); i++) { u64 lo, hi; if (!occ[i] || !rows(D()[i], lo, hi)) continue;
#pragma omp parallel for schedule(dynamic, 1) num_threads(T) if (T > 1)
                for (u64 g = lo; g < hi; g += 512) { std::vector<u64> r, p; for (u64 x = g; x < std::min(hi, g + 512); x++) r.push_back(x); s.locate_rows(r, p); u64 last = ~0ULL; for (u64 x : p) { const u64 d = s.doc_of(x); if (d != last) { last = d; const u64 m = 1ULL << (d & 63); if (!(__atomic_load_n(&bits[d >> 6], __ATOMIC_RELAXED) & m)) __atomic_fetch_or(&bits[d >> 6], m, __ATOMIC_RELAXED); } } } } } else o.plan += "|scan";
        long long c = 0; const u64 gn = gc ? (gc->values.empty() ? 0 : gc->values.size()) : 0; u64 gmax = gn; if (gc && gc->values.empty()) { for (auto& z : C.zone.at(q.group)) gmax = std::max(gmax, z.second / q.per + 1); if (gmax > 50000000) throw std::runtime_error("too many groups: use a coarser step"); } std::vector<u64> tot(gmax, 0);
#pragma omp parallel num_threads(T) reduction(+ : c) if (T > 1)
        { Th t; std::vector<u64> g(gmax, 0);
#pragma omp for schedule(dynamic, 1)
          for (u64 z = q.f.d0 / 4096; z <= (q.f.d1 - 1) / 4096; z++) { if (C.n && !q.f.zone_may(z)) continue; for (u64 d = std::max(q.f.d0, z * 4096); d < std::min(q.f.d1, (z + 1) * 4096); d++) { if (loc) { if (!(bits[d >> 6] >> (d & 63) & 1)) { if (!bits[d >> 6]) d |= 63; continue; } } if (!ok(d, loc ? drv : -1, t)) continue; c++; if (gc) add_group(g, d, *gc); } }
#pragma omp critical
          for (u64 i = 0; i < gmax; i++) tot[i] += g[i]; }
        o.docs = c; for (u64 i = 0; i < gmax; i++) if (tot[i]) o.groups[i] = tot[i];
    }
};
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
        std::vector<u8> m(nz); for (size_t i = 0; i < w.size(); i++) { const Word& x = w[i]; const float g = (float)(x.weight * x.idf / 255); std::fill(m.begin(), m.end(), 0); at[i].assign(nz + 1, 0);
            if (x.w) { const WdBlock* b = W.b + x.w->block; const u32 nb = (x.df + WBLK - 1) / WBLK; u64 z = 0; for (u32 y = 0; y < nb; y++) { const u64 a = b[y].first / Z, e = b[y].last / Z; while (z <= a) at[i][z++] = y; for (u64 c = a; c <= e; c++) m[c] = std::max<u8>(m[c], b[y].most); while (z <= e) at[i][z++] = y; } while (z <= nz) at[i][z++] = nb; }
            else { u64 z = 0; for (u32 y = 0; y < x.own.size(); y++) { const u64 a = x.own[y].first / Z; while (z <= a) at[i][z++] = y; m[a] = std::max(m[a], x.own[y].second); } while (z <= nz) at[i][z++] = (u32)x.own.size(); }
            for (u64 z = 0; z < nz; z++) bound[z] += g * m[z]; }
        std::vector<std::pair<float, u32>> ord; for (u64 z = q.f.d0 / Z; z <= (q.f.d1 - 1) / Z; z++) if (bound[z] > 0 && q.f.zone_may(z)) ord.push_back({bound[z] * 1.00001f, (u32)z}); std::sort(ord.rbegin(), ord.rend()); std::atomic<size_t> nx{0}; std::atomic<double> bar{-1}; std::atomic<u64> did{0};
#pragma omp parallel num_threads(T) if (T > 1)
        { std::vector<P> h, c; std::vector<double> sc(Z, 0); Runner::Th t; u32 doc[WBLK];
          for (size_t o; (o = nx++) < ord.size();) { if (ord[o].first < bar.load()) break; did++; const u64 z = ord[o].second, base = z * Z, end = base + Z;
              for (size_t i = 0; i < w.size(); i++) { const Word& x = w[i]; const double g = x.weight * x.idf / 255; if (!x.w) { for (u32 y = at[i][z]; y < x.own.size() && x.own[y].first < end; y++) sc[x.own[y].first - base] += g * x.own[y].second; continue; }
                  const WdBlock* b = W.b + x.w->block; const u32 nb = (x.df + WBLK - 1) / WBLK; for (u32 y = at[i][z]; y < nb && b[y].first < end; y++) { const u32 n = y + 1 < nb ? WBLK : x.df - y * WBLK; const u8* f; Words::decode(b[y], W.d, n, doc, f); for (u32 a = 0; a < n; a++) if (doc[a] >= base && doc[a] < end) sc[doc[a] - base] += g * f[a]; } }
              const double lim = bar.load(); c.clear(); for (u32 a = 0; a < Z; a++) { if (sc[a] > 0 && sc[a] >= lim) c.push_back({sc[a], base + a}); sc[a] = 0; } std::sort(c.begin(), c.end(), better);
              for (auto& x : c) { if (h.size() >= k && !(x > h.front())) break; if (!R.ok(x.second, -1, t)) continue; if (h.size() == k) { std::pop_heap(h.begin(), h.end(), better); h.pop_back(); } h.push_back(x); std::push_heap(h.begin(), h.end(), better); }
              if (h.size() >= k) { double v = bar.load(); while (h.front().first > v && !bar.compare_exchange_weak(v, h.front().first)) {} } }
#pragma omp critical
          best.insert(best.end(), h.begin(), h.end()); }
        std::sort(best.begin(), best.end(), better); if (best.size() > k) best.resize(k); plan = std::to_string(did.load()) + " of " + std::to_string(nz) + " groups"; return best;
    }
};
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
