// Queries over events: conditions on their text (every clause must hold; a clause is one of several strings), strings that must not occur, a regular expression,
// and a filter on their fields (cols.bin, fields.py). Results: the newest k events, on request the exact number of events and their numbers per value of a field.
// One plan for all: the clause with the fewest matches (known exactly in microseconds) leads to candidate events, everything else is checked on those. Where the
// better way depends on where the matches lie, two ways take turns with growing budgets, so the time stays within a small factor of the better one.
#pragma once
#include "fsx.hpp"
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
struct Filt {
    enum K { ALL, AND, OR, NOT, SET, RANGE } k = ALL; std::vector<Filt> sub; const Col* col = nullptr; const std::vector<std::pair<u64, u64>>* zone = nullptr;
    std::vector<u8> lut; u64 zmask = 0, lo = 0, hi = ~0ULL; std::vector<u32> also; bool len = false; const u64* D = nullptr; u64 nd = 0, end = 0; u64 d0 = 0, d1 = ~0ULL; double est = 1;
    bool test(u64 d) const {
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
struct Query { std::string rank; std::vector<Strs> all; Strs none; std::shared_ptr<Regex> re; bool re_implies = false; Filt f; size_t k = 10; bool count = false; std::string group; u64 per = 1; int T = 1; };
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
        const bool more = q.re || !q.none.empty() || (int)q.all.size() > (skip >= 0 ? 1 : 0); if (!more) return true;
        u64 len; const u8* p = text(d, len, t);
        for (int c = 0; c < (int)q.all.size(); c++) { if (c == skip || (q.re && q.re_implies && skip >= 0)) continue; bool any = false; for (auto& x : q.all[c]) if (has(p, len, x)) { any = true; break; } if (!any) return false; }
        for (auto& x : q.none) if (memmem(p, len, x.data(), x.size())) return false;
        if (q.re) { if (!t.re) t.re.reset(new Regex::Th(*q.re)); if (!q.re->test(p, len, *t.re)) return false; }
        return true;
    }
    bool ok(u64 d, int skip, Th& t) const { return d >= q.f.d0 && d < q.f.d1 && q.f.test(d) && text_ok(d, skip, t); }
    const Strs& D() const { return q.all[drv]; }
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
        const bool plain = q.f.k == Filt::ALL && !q.re && q.none.empty() && q.all.size() == 1 && q.all[0].size() == 1; Th t0;
        if (drv >= 0 && total <= (all ? 4096 : 256)) {  // few matches: all of them
            const std::vector<u64> d = locate_docs(); long long c = 0; o.plan = "rare"; for (u64 x : d) if (ok(x, drv, t0)) { c++; if (o.top.size() < q.k) o.top.push_back(x); if (gc) o.groups[gc->at(x) / q.per]++; if (!all && o.top.size() >= q.k) return; } o.docs = c; return;
        }
        u64 from = q.f.d1;
        if (plain && !gc) { u64 c; if (const EvRec* r = s.ht_events((const u8*)D()[0].data(), D()[0].size(), c)) { o.docs = r->docs; if (!q.k) { o.plan = "stored"; return; } } }  // the number of events is stored too
        if (drv >= 0 && q.k) {  // the newest 10 events stored with every common string
            u64 hor = 0; std::vector<u64> d; for (size_t i = 0; i < D().size(); i++) if (occ[i]) { u64 c; const EvRec* r = s.ht_events((const u8*)D()[i].data(), D()[i].size(), c); if (plain && r) o.docs = r->docs; if (!r) { hor = n; break; } int m = 0; while (m < 10 && r->top[m] != ~0u) d.push_back(r->top[m++]); if (r->docs > 10) hor = std::max<u64>(hor, r->top[9]); }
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
// ---- ranking by words (BM25) without a word index: a word's rarity is the number of events with it (stored for common strings, else located), its events and how often it
// occurs in each come from the rows of the text index. Words are opened from the rarest; what is left can add at most `rest`, so the search stops once no unseen event can enter
// the best k. A word is one or more spellings, matched at word borders. score = sum of weight * idf * tf (k1 + 1) / (tf + k1 (1 - b + b bytes / mean bytes))
struct Word { Strs forms; double weight = 1; double idf = 0, most = 0; std::vector<u64> occ; u64 rows = 0; };
struct Ranker {
    const Runner& R; const Shard& s; std::vector<Word> w; double k1, b, mean; u64 N, dfN; int T; std::string plan;
    Ranker(const Runner& R, std::vector<Word> words, double k1, double b, int T, const std::vector<double>* idf) : R(R), s(R.s), w(std::move(words)), k1(k1), b(b), N(R.n), T(T) {
        mean = (double)s.h.n / std::max<u64>(1, N); for (size_t i = 0; i < w.size(); i++) { Word& x = w[i]; if (idf) x.idf = (*idf)[i]; for (auto& f : x.forms) { x.occ.push_back(count2(s, (const u8*)f.data(), f.size())); x.rows += x.occ.back(); } x.most = x.weight * x.idf * (k1 + 1); } }
    static bool wc(u8 c) { return isalnum(c) || c == '_' || c >= 128; }
    static u64 df(const Shard& s, const std::string& f) { u64 c; if (const EvRec* r = s.ht_events((const u8*)f.data(), f.size(), c)) return r->docs; const Shard::Hits H = search2(s, (const u8*)f.data(), f.size()); std::vector<u64> p; if (H.direct) p = H.pos; else { std::vector<u64> r; for (u64 x = H.lo; x < H.hi; x++) r.push_back(x); s.locate_rows(r, p); } for (u64& x : p) x = s.doc_of(x); std::sort(p.begin(), p.end()); return std::unique(p.begin(), p.end()) - p.begin(); }
    double part(const Word& x, double tf, u64 d) const { const double len = (d + 1 < N ? s.D[d + 1] : s.h.n - 1) - s.D[d] - 1; return x.weight * x.idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / mean)); }
    static u32 tf_in(const u8* p, u64 n, const Strs& forms) { u32 c = 0; for (auto& f : forms) { const u8 *q = p, *e = p + n; while (q < e) { const u8* m = (const u8*)memmem(q, e - q, f.data(), f.size()); if (!m) break; if (!(wc(f[0]) && m > p && wc(m[-1])) && !(wc(f.back()) && m + f.size() < e && wc(m[f.size()]))) c++; q = m + 1; } } return c; }
    // (event, times the word occurs in it), by event
    std::vector<std::pair<u32, u32>> open(const Word& x) const {
        std::vector<std::vector<u32>> part(T); for (size_t i = 0; i < x.forms.size(); i++) { const std::string& f = x.forms[i]; if (!x.occ[i]) continue; u64 lo, hi; if (!R.rows(f, lo, hi)) continue; const bool L = wc(f[0]), E = wc(f.back());
#pragma omp parallel for schedule(dynamic, 1) num_threads(T) if (T > 1 && hi - lo > 2048)
            for (u64 g = lo; g < hi; g += 512) { std::vector<u64> r, p; for (u64 y = g; y < std::min(hi, g + 512); y++) r.push_back(y); s.locate_rows(r, p); auto& o = part[omp_get_thread_num() % T]; for (u64 y : p) s.text.pf1(y);
                for (u64 y : p) { if (L || E) { std::string t; const u64 a = y ? y - 1 : 0; s.text.copy(a, f.size() + 2, t); if (L && y && wc(t[0]) && (u8)t[0] != 0xFF) continue; const size_t e = y - a + f.size(); if (E && e < t.size() && (u8)t[e] != 0xFF && (u8)t[e] != 0xFA && wc(t[e])) continue; } o.push_back((u32)s.doc_of(y)); } } }
        std::vector<u32> d; for (auto& p : part) d.insert(d.end(), p.begin(), p.end()); if (T > 1 && d.size() > 100000) __gnu_parallel::sort(d.begin(), d.end()); else std::sort(d.begin(), d.end()); std::vector<std::pair<u32, u32>> o; for (size_t i = 0; i < d.size();) { size_t j = i; while (j < d.size() && d[j] == d[i]) j++; o.push_back({d[i], (u32)(j - i)}); i = j; } return o; }
    std::vector<std::pair<double, u64>> top(size_t k) {
        typedef std::pair<double, u64> P; std::vector<P> best; const Query& q = R.q; w.erase(std::remove_if(w.begin(), w.end(), [](const Word& x) { return !x.rows || x.most <= 0; }), w.end()); if (w.empty() || !k) return best;
        std::sort(w.begin(), w.end(), [](const Word& a, const Word& b) { return a.rows < b.rows; }); std::vector<double> rest(w.size() + 1, 0); for (size_t i = w.size(); i-- > 0;) rest[i] = rest[i + 1] + w[i].most;
        const auto better = [](const P& a, const P& b) { return a > b; }; auto keep = [&](std::vector<P>& v) { std::sort(v.begin(), v.end(), better); if (v.size() > k) v.resize(k); };
        std::vector<P> cand;  // (score of the opened words, event), by event
        size_t opened = 0; u64 cost = 0;
        while (opened < w.size()) {
            if (best.size() >= k && best.back().first > rest[opened]) break;
            if (cost + w[opened].rows > N / 2) {  // reading everything is cheaper from here
                plan += "scan"; best.clear();
#pragma omp parallel num_threads(T) if (T > 1)
                { Runner::Th t; std::vector<P> v;
#pragma omp for schedule(dynamic, 1)
                  for (u64 z = q.f.d0 / 1024; z <= (q.f.d1 - 1) / 1024; z++) { if (R.C.n && !q.f.zone_may(z / 4)) continue; for (u64 d = std::max(q.f.d0, z * 1024); d < std::min(q.f.d1, z * 1024 + 1024); d++) { if (!q.f.test(d)) continue; u64 len; const u8* p = R.text(d, len, t); double sc = 0; for (auto& x : w) if (const u32 c = tf_in(p, len, x.forms)) sc += part(x, c, d); if (sc > 0 && (v.size() < k || P(sc, d) > v.front()) && R.text_ok(d, -1, t)) { if (v.size() == k) { std::pop_heap(v.begin(), v.end(), better); v.pop_back(); } v.push_back({sc, d}); std::push_heap(v.begin(), v.end(), better); } } }
                  keep(v);
#pragma omp critical
                  { best.insert(best.end(), v.begin(), v.end()); } }
                keep(best); return best;
            }
            const auto l = open(w[opened]); cost += w[opened].rows; std::vector<P> m; m.reserve(cand.size() + l.size()); size_t i = 0, j = 0;
            while (i < cand.size() || j < l.size()) { if (j == l.size() || (i < cand.size() && cand[i].second < l[j].first)) m.push_back(cand[i++]); else { double sc = part(w[opened], l[j].second, l[j].first); if (i < cand.size() && cand[i].second == l[j].first) sc += cand[i++].first; m.push_back({sc, l[j++].first}); } }
            cand.swap(m); opened++;
            if (opened < w.size() && cost < 20000 && w[opened].rows < 20000 && best.empty() && cand.size() < k) continue;
            std::vector<P> v(cand); std::sort(v.begin(), v.end(), better); best.clear();  // finish the most promising ones from their text
            for (size_t a = 0; a < v.size(); a += 512) { if (best.size() >= k && v[a].first + rest[opened] < best.back().first) break; const size_t e = std::min(v.size(), a + 512); std::vector<P> r(e - a, {-1, 0});
#pragma omp parallel num_threads(T) if (T > 1 && opened < w.size())
                { Runner::Th t;
#pragma omp for schedule(dynamic, 8)
                  for (size_t y = a; y < e; y++) { const u64 d = v[y].second; if (d < q.f.d0 || d >= q.f.d1 || !q.f.test(d)) continue; double sc = v[y].first; if (opened < w.size()) { u64 len; const u8* p = R.text(d, len, t); for (size_t x = opened; x < w.size(); x++) if (const u32 c = tf_in(p, len, w[x].forms)) sc += part(w[x], c, d); } if (sc > 0 && R.text_ok(d, -1, t)) r[y - a] = {sc, d}; } }
                for (auto& x : r) if (x.first > 0) best.push_back(x); keep(best); }
        }
        plan += "words " + std::to_string(opened) + " of " + std::to_string(w.size()); return best;
    }
};
// strings that occur and equal x when case is ignored (ASCII); false: more than most steps
static inline bool case_variants(const Shard& s, const std::string& x, u64 most, Strs& out) {
    struct St { int k; u64 lo, hi; std::string t; }; std::vector<St> st{{(int)x.size(), 0, s.h.n, ""}}; u64 steps = 0;
    while (!st.empty()) { St a = std::move(st.back()); st.pop_back(); if (!a.k) { std::reverse(a.t.begin(), a.t.end()); out.push_back(a.t); continue; } const u8 c = (u8)x[a.k - 1], alt = isalpha(c) ? c ^ 32 : c;
        for (int v = 0; v < (alt != c ? 2 : 1); v++) { if (++steps > most) return false; u64 lo = a.lo, hi = a.hi; const u8 b = v ? alt : c; s.bstep(b, lo, hi); if (lo < hi) st.push_back({a.k - 1, lo, hi, a.t + (char)b}); } }
    return true;
}
}  // namespace fsx
