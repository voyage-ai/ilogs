// Queries over events: conditions on their text (every clause must hold; a clause is one of several strings), strings that must not occur, a regular expression,
// and a filter on their fields (cols.bin, fields.py). Results: the newest k events, on request the exact number of events and their numbers per value of a field.
// One plan for all: the clause with the fewest matches (known exactly in microseconds) leads to candidate events, everything else is checked on those. Where the
// better way depends on where the matches lie, two ways take turns with growing budgets, so the time stays within a small factor of the better one.
#pragma once
#include "fsx.hpp"
#include "words.hpp"
#include "grams.hpp"
#include "sets.hpp"
#include "near.hpp"
#include "typos.hpp"
#include "crew.hpp"
#include "scratch.hpp"
#include <mutex>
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
    size_t next(const u8* p, size_t n, size_t at) const { const size_t m = x.size(); if (!m || m > n) return n; const size_t e = n - m + 1; const __m512i A = _mm512_set1_epi8(x[a]), B = _mm512_set1_epi8(x[b]);  // the first place from `at` on, or n
        for (size_t i = at; i < e; i += 64) { const size_t l = e - i; const __mmask64 in = l >= 64 ? ~0ULL : (1ULL << l) - 1; __mmask64 k = _mm512_mask_cmpeq_epi8_mask(in, _mm512_maskz_loadu_epi8(in, p + i + a), A); if (!k) continue; k = _mm512_mask_cmpeq_epi8_mask(k, _mm512_maskz_loadu_epi8(in, p + i + b), B);
            for (; k; k &= k - 1) if (!memcmp(p + i + __builtin_ctzll(k), x.data(), m)) return i + __builtin_ctzll(k); }
        return n; }
};
// ---- fields of the events
struct Col { std::string type; const u8* p = nullptr; std::vector<std::string> values; std::unordered_map<std::string, u32> code; std::vector<u64> count; int w = 0;
    std::vector<std::vector<u64>> bm; std::vector<std::vector<u32>> ls;  // the events of every value (fields with names, without sessions): a bitmap, or a list for values of less than 1/256 of the events in fields with many
    mutable std::shared_ptr<void> names;  // of the values, as objects of Python (py.cpp), made for the first query that counts per value
    std::vector<const u32*> near;  // of a value: the newest event in every 1024 rows of the text index (near.hpp), or null
    u32 at(u64 d) const { return w == 1 ? p[d] : w == 2 ? ((const uint16_t*)p)[d] : ((const uint32_t*)p)[d]; } };
struct Best; struct Counts; struct Runs;
struct Cols { std::vector<std::string> scored; /* fields of scores.bin */
    Region r, r2, r3; const NearHeader* nh = nullptr; std::map<std::string, Col> c; u64 n = 0; std::vector<std::pair<u32, u32>> ses;  // first and last + 1 document of every session number
    std::map<u32, std::vector<u32>> extra;  // tool code -> events that call it after another one
    static constexpr u64 Z = 4096; std::map<std::string, std::vector<std::pair<u64, u64>>> zone; std::map<std::string, std::vector<u32>> some, by;  // some: values of a number field at 65536 places, sorted; by: the events in the order of their values (then of their numbers)
    double share(const std::string& f, u64 lo, u64 hi) const { const auto i = some.find(f); if (i == some.end() || i->second.empty()) return 1; const auto& v = i->second; if (lo > hi) return 0.5 / v.size(); const auto a = std::lower_bound(v.begin(), v.end(), lo), b = std::upper_bound(a, v.end(), hi); return std::max(0.5, (double)(b - a)) / v.size(); }
     // per 4096 documents: which codes occur (code mod 64), or least and greatest number
    std::shared_ptr<Best> tops; std::shared_ptr<Counts> counts; std::shared_ptr<Runs> runs; std::shared_ptr<Typos> typos; std::map<std::string, std::vector<u32>> best;  // the most() events with the highest score of each classifier, newest first among equals
    u64 most() const { return std::max<u64>(65536, n / 512); }
    void find_best() {
        const u64 BEST = most(); std::vector<std::pair<const Col*, std::vector<u32>*>> v; for (auto& [nm, k] : c) if (k.w == 1 && k.values.empty()) v.push_back({&k, &best[nm]});
#pragma omp parallel for schedule(dynamic, 1) num_threads(16)
        for (size_t i = 0; i < v.size(); i++) { const u8* p = v[i].first->p; u64 h[256] = {}; for (u64 d = 0; d < n; d++) h[p[d]]++; u64 at[256], t = 0; int lo = 256; while (lo > 0 && t < BEST) { lo--; at[lo] = t; t += h[lo]; } std::vector<u32>& o = *v[i].second; o.resize(std::min(t, BEST)); for (u64 d = n; d-- > 0;) if (p[d] >= lo && at[p[d]] < o.size()) o[at[p[d]]++] = (u32)d; }
    }
    void open(const std::string& dir, bool ram, u64 ndocs) { read(dir, ram, ndocs); find_best(); }
    void read(const std::string& dir, bool ram, u64 ndocs) {
        {   std::ifstream f(dir + "/scores.txt"); std::string nm, ty; u64 off, cnt, nv; if (f) r2.open_file(dir + "/scores.bin", ram);  // classifier scores (scores.py)
            while (f >> nm >> ty >> off >> cnt >> nv) { if (cnt != ndocs) throw std::runtime_error("scores.bin does not belong to the index " + dir); Col k; k.type = ty; k.p = r2.p + off; k.w = 1; c.emplace(nm, std::move(k)); scored.push_back(nm); n = ndocs; } }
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
#pragma omp parallel num_threads(16)
            {   std::vector<u64> cnt(k.count.size());
#pragma omp for schedule(static)
                for (u64 b = 0; b < z.size(); b++) { u64 m = 0, lo = ~0ULL, hi = 0; for (u64 d = b * Z; d < std::min(n, (b + 1) * Z); d++) { const u32 x = k.at(d); if (num) { lo = std::min<u64>(lo, x); hi = std::max<u64>(hi, x); } else { m |= 1ULL << (x & 63); cnt[x]++; } } z[b] = num ? std::make_pair(lo, hi) : std::make_pair(m, (u64)0); }
#pragma omp critical
                for (size_t i = 0; i < cnt.size(); i++) k.count[i] += cnt[i]; }
            if (num && k.w == 4) { auto& v = some[nm]; for (u64 d = 0; d < n; d += n / 65536 + 1) v.push_back(k.at(d)); std::sort(v.begin(), v.end()); std::vector<u64> o(n); u32* w = nullptr; by[nm].resize(n); w = by[nm].data();
#pragma omp parallel for schedule(static) num_threads(16)
                for (u64 d = 0; d < n; d++) o[d] = (u64)k.at(d) << 32 | d;
                if (!std::is_sorted(o.begin(), o.end())) __gnu_parallel::sort(o.begin(), o.end(), __gnu_parallel::default_parallel_tag(16));
#pragma omp parallel for schedule(static) num_threads(16)
                for (u64 d = 0; d < n; d++) w[d] = (u32)o[d]; }
        }
        std::vector<std::pair<Col*, u32>> todo; for (auto& [nm, k] : c) if (!k.values.empty() && k.values.size() <= 65536) { k.bm.resize(k.values.size()); k.ls.resize(k.values.size()); for (u32 i = 0; i < k.values.size(); i++) if (k.count[i] >= n / 256 + 1 || k.values.size() <= 32) k.bm[i].assign(n / 64 + 2, 0); else k.ls[i].reserve(k.count[i]); todo.push_back({&k, 0}); }
        for (auto& [k, _] : todo) { Col& x = *k;
#pragma omp parallel for schedule(static) num_threads(16)
            for (u64 b = 0; b < n; b += 65536) for (u64 d = b; d < std::min(n, b + 65536); d++) { const u32 y = x.at(d); if (!x.bm[y].empty()) x.bm[y][d >> 6] |= 1ULL << (d & 63); }
            for (u64 d = 0; d < n; d++) { const u32 y = x.at(d); if (x.bm[y].empty()) x.ls[y].push_back((u32)d); } }
        if (c.count("session")) { const Col& s = c.at("session"); ses.assign(s.values.size(), {~0u, 0}); for (u64 d = 0; d < n; d++) { auto& x = ses[s.at(d)]; x.first = std::min(x.first, (u32)d); x.second = (u32)d + 1; } }
        for (auto& [t, l] : extra) { Col& x = c.at("tool"); if (x.bm.empty()) break; if (!x.bm[t].empty()) for (u32 d : l) x.bm[t][d >> 6] |= 1ULL << (d & 63); else { auto& y = x.ls[t]; y.insert(y.end(), l.begin(), l.end()); std::sort(y.begin(), y.end()); y.erase(std::unique(y.begin(), y.end()), y.end()); } }
        for (auto& [t, l] : extra) for (u32 d : l) zone["tool"][d / Z].first |= 1ULL << (t & 63);
        if (std::ifstream(dir + "/near.bin").good() && !getenv("ILOGS_NONEAR")) { r3.open_file(dir + "/near.bin", ram); nh = (const NearHeader*)r3.p; if (r3.n < sizeof(NearHeader) || nh->magic != NearHeader::MAGIC || nh->ndocs != n || r3.n != Near::at(*nh, nh->m)) { nh = nullptr; return; } const NearValue* v = (const NearValue*)(nh + 1);
            for (u64 i = 0; i < nh->m; i++) { const auto x = c.find(v[i].field); if (x == c.end()) continue; Col& k = x->second; if (v[i].code >= k.bm.size() || k.bm[v[i].code].empty() || Near::hash(k.bm[v[i].code], n) != v[i].hash) continue; k.near.resize(k.bm.size(), nullptr); k.near[v[i].code] = (const u32*)(r3.p + Near::at(*nh, i)); } }
    }
};
}  // namespace fsx
#include "runs.hpp"
namespace fsx {
// ---- filter: And / Or / Not over tests of one field
struct Dead { std::vector<u64> bits; std::vector<u32> list; bool has(u64 d) const { return bits[d >> 6] >> (d & 63) & 1; } };  // deleted events of a segment
struct Filt {
    const Dead* dead = nullptr;  // only on the outermost filter
    enum K { ALL, AND, OR, NOT, SET, RANGE } k = ALL; std::vector<Filt> sub; const Col* col = nullptr; const std::vector<std::pair<u64, u64>>* zone = nullptr;
    std::vector<u8> lut; u64 zmask = 0, lo = 0, hi = ~0ULL; std::vector<u32> also; bool len = false; const Runs* runs = nullptr; const Runs::List* list = nullptr; const u64* D = nullptr; u64 nd = 0, end = 0; u64 d0 = 0, d1 = ~0ULL; double est = 1; std::vector<u32> codes /* those of lut */; const u64* one = nullptr;
    bool test(u64 d) const {
        if (dead && dead->has(d)) return false;
        switch (k) {
            case ALL: return true;
            case AND: for (auto& s : sub) if (!s.test(d)) return false; return true;
            case OR: for (auto& s : sub) if (s.test(d)) return true; return false;
            case NOT: return !sub[0].test(d);
            case SET: return (one ? one[d >> 6] >> (d & 63) & 1 : lut[col->at(d)]) || (!also.empty() && std::binary_search(also.begin(), also.end(), (u32)d));
            default: { const u64 x = len ? (d + 1 < nd ? D[d + 1] : end) - D[d] - 1 : col->at(d); return x >= lo && x <= hi; }
        }
    }
    bool zone_may(u64 b) const {  // can the 4096 documents of zone b hold a match?
        switch (k) {
            case AND: for (auto& s : sub) if (!s.zone_may(b)) return false; return true;
            case OR: for (auto& s : sub) if (s.zone_may(b)) return true; return false;
            case SET: return (*zone)[b].first & zmask;
            case RANGE: return len ? !runs || runs->may(b, lo, hi) : ((*zone)[b].second >= lo && (lo && list ? list->low[b] : (*zone)[b].first) <= hi);
            default: return true;
        }
    }
    bool zone_all(u64 b) const {  // do all of them match? false: not known
        if (dead) return false; switch (k) { case ALL: return true; case AND: for (auto& s : sub) if (!s.zone_all(b)) return false; return true; case OR: for (auto& s : sub) if (s.zone_all(b)) return true; return false; case NOT: return !sub[0].zone_may(b);
            case RANGE: return len ? runs && runs->all(b, lo, hi) : (*zone)[b].first >= lo && (*zone)[b].second <= hi; default: return false; } }
    // the 4096 documents of zone b at once: keeps in m those that match. false: none left
    bool mask(u64 b, u64* m) const {
        constexpr int W = Cols::Z / 64; const u64 a = b * Cols::Z; const auto any = [&] { u64 x = 0; for (int i = 0; i < W; i++) x |= m[i]; return x != 0; }; const auto each = [&](auto f) { for (int i = 0; i < W; i++) for (u64 x = m[i]; x; x &= x - 1) { const int j = __builtin_ctzll(x); if (!f(a + 64 * i + j)) m[i] &= ~(1ULL << j); } };
        if (dead) for (int i = 0; i < W && a / 64 + i < dead->bits.size(); i++) m[i] &= ~dead->bits[a / 64 + i];
        switch (k) {
            case ALL: break;
            case AND: for (auto& s : sub) if (!s.mask(b, m)) return false; return true;
            case OR: { u64 o[W] = {}, t[W]; for (auto& s : sub) if (s.zone_may(b)) { memcpy(t, m, sizeof t); if (s.mask(b, t)) for (int i = 0; i < W; i++) o[i] |= t[i]; } memcpy(m, o, sizeof o); break; }
            case NOT: { u64 t[W]; memcpy(t, m, sizeof t); if (sub[0].zone_may(b) && sub[0].mask(b, t)) for (int i = 0; i < W; i++) m[i] &= ~t[i]; break; }
            case SET: { if (!zone_may(b)) { memset(m, 0, W * 8); return false; } u64 o[W] = {}; const size_t nc = codes.size(); const int w = col->w; const u8* p = col->p + a * w; const u64 lim = nd > a ? std::min<u64>(nd - a, Cols::Z) : 0;  // nd: documents
                if (nc * w <= 32) for (u64 i = 0; i < lim; i += 64) { const u64 have = std::min<u64>(64, lim - i); const __mmask64 in = have == 64 ? ~0ULL : (1ULL << have) - 1; u64 x = 0; if (!m[i / 64]) continue;
                    if (w == 1) { const __m512i v = _mm512_maskz_loadu_epi8(in, p + i); for (u32 c : codes) x |= _mm512_mask_cmpeq_epi8_mask(in, v, _mm512_set1_epi8((char)c)); }
                    else if (w == 2) for (int h = 0; h < 2; h++) { const __mmask32 y = (u32)(in >> 32 * h); const __m512i v = _mm512_maskz_loadu_epi16(y, p + 2 * (i + 32 * h)); for (u32 c : codes) x |= (u64)_mm512_mask_cmpeq_epi16_mask(y, v, _mm512_set1_epi16((short)c)) << 32 * h; }
                    else for (int h = 0; h < 4; h++) { const __mmask16 y = (u16)(in >> 16 * h); const __m512i v = _mm512_maskz_loadu_epi32(y, p + 4 * (i + 16 * h)); for (u32 c : codes) x |= (u64)_mm512_mask_cmpeq_epi32_mask(y, v, _mm512_set1_epi32((int)c)) << 16 * h; }
                    o[i / 64] = x; }
                else for (int i = 0; i < W; i++) for (u64 x = m[i]; x; x &= x - 1) { const int j = __builtin_ctzll(x); o[i] |= (u64)(lut[col->at(a + 64 * i + j)] != 0) << j; }
                for (auto e = std::lower_bound(also.begin(), also.end(), (u32)a); e != also.end() && *e < a + Cols::Z; e++) o[(*e - a) >> 6] |= 1ULL << (*e & 63); for (int i = 0; i < W; i++) m[i] &= o[i]; break; }
            default:
                if (!zone_may(b)) { memset(m, 0, W * 8); return false; } if (len) { if (runs && runs->all(b, lo, hi)) break; if (runs && a + Cols::Z < nd) { const Runs::Range r(*runs, lo, hi); u16 e[Cols::Z]; u32 k = 0; for (int i = 0; i < W; i++) if (m[i]) { const __m512i v = _mm512_loadu_si512(&runs->len[a + 64 * i]); const u64 y = r.yes(v); u64 z = m[i] & r.may(v) & ~y; m[i] &= y; for (; z; z &= z - 1) __builtin_prefetch(D + a + (e[k++] = (u16)(64 * i + __builtin_ctzll(z)))); } for (u32 j = 0; j < k; j++) m[e[j] >> 6] |= (u64)test_len(a + e[j]) << (e[j] & 63); break; } if (a + Cols::Z < nd) { const __m512i one = _mm512_set1_epi64(1), l = _mm512_set1_epi64((long long)lo), h = _mm512_set1_epi64((long long)hi); for (int i = 0; i < W; i++) if (m[i]) { const u64* p = D + a + 64 * i; u64 y = 0; for (int j = 0; j < 64; j += 8) { const __m512i v = _mm512_sub_epi64(_mm512_sub_epi64(_mm512_loadu_si512(p + j + 1), _mm512_loadu_si512(p + j)), one); y |= (u64)_mm512_mask_cmple_epu64_mask(_mm512_cmpge_epu64_mask(v, l), v, h) << j; } m[i] &= y; } break; }
                    each([&](u64 d) { const u64 x = (d + 1 < nd ? D[d + 1] : end) - D[d] - 1; return x >= lo && x <= hi; }); break; } if ((*zone)[b].first >= lo && (*zone)[b].second <= hi) break;
                if (list && Runs::stretches(*list, b) < 256) { Runs::range(*list, b, m, lo, hi, (const u32*)col->p); break; }
                if (col->w == 4) { const u64 lim = nd > a ? std::min<u64>(nd - a, Cols::Z) : 0; const __m512i l = _mm512_set1_epi32((int)(u32)std::min<u64>(lo, ~0u)), h = _mm512_set1_epi32((int)(u32)std::min<u64>(hi, ~0u)); if (lo > ~0u) { memset(m, 0, W * 8); return false; }
                    for (u64 i = 0; i < lim; i += 16) { u64& x = m[i / 64]; const u32 y = x >> (i & 63) & 0xFFFF; if (!y) continue; const __m512i v = _mm512_maskz_loadu_epi32((__mmask16)y, col->p + 4 * (a + i)); x &= ~((u64)(y & (u32) ~(_mm512_mask_cmpge_epu32_mask((__mmask16)y, v, l) & _mm512_mask_cmple_epu32_mask((__mmask16)y, v, h))) << (i & 63)); } }
                else { const int w = col->w; const u64 lim = nd > a ? std::min<u64>(nd - a, Cols::Z) : 0, top = w == 1 ? 255 : 65535; if (lo > top) { memset(m, 0, W * 8); return false; } const u8* p = col->p + a * w; const u32 l = (u32)lo, h = (u32)std::min(hi, top);
                    for (u64 i = 0; i < lim; i += 64) { u64& x = m[i / 64]; if (!x) continue; if (w == 1) { const __m512i v = _mm512_maskz_loadu_epi8(x, p + i); x &= _mm512_cmpge_epu8_mask(v, _mm512_set1_epi8((char)l)) & _mm512_cmple_epu8_mask(v, _mm512_set1_epi8((char)h)); }
                        else for (int y = 0; y < 2; y++) { const __mmask32 in = (u32)(x >> 32 * y); const __m512i v = _mm512_maskz_loadu_epi16(in, p + 2 * (i + 32 * y)); x &= ~((u64)(in & ~(_mm512_cmpge_epu16_mask(v, _mm512_set1_epi16((short)l)) & _mm512_cmple_epu16_mask(v, _mm512_set1_epi16((short)h)))) << 32 * y); } } }
        }
        return any();
    }
    // the events a .. a + n - 1 (at most 4096) that pass, as bits of o ((n + 63) / 64 words, and one more may be written); false: none
    bool bits(u64 a, u32 n, u64* o) const {
        const u32 W = (n + 63) / 64; const auto last = [&] { if (n & 63) o[W - 1] &= ~0ULL >> (64 - n % 64); }; const auto from = [&](const u64* b, u32 i) { const u64 q = (a >> 6) + i; const u32 r = a & 63; return r ? b[q] >> r | b[q + 1] << (64 - r) : b[q]; };
        switch (k) {
            case ALL: for (u32 i = 0; i < W; i++) o[i] = ~0ULL; break;
            case AND: { bool first = true; for (auto& s : sub) { if (first) { if (!s.bits(a, n, o)) return false; first = false; continue; } u32 c = 0; for (u32 i = 0; i < W; i++) c += __builtin_popcountll(o[i]); if (!c) return false;
                if (c <= 8) { for (u32 i = 0; i < W; i++) for (u64 x = o[i]; x; x &= x - 1) if (!s.test(a + 64 * i + __builtin_ctzll(x))) o[i] &= ~(x & -x); continue; } u64 t[66]; if (!s.bits(a, n, t)) return false; for (u32 i = 0; i < W; i++) o[i] &= t[i]; }
                if (first) for (u32 i = 0; i < W; i++) o[i] = ~0ULL; break; }
            case OR: for (u32 i = 0; i < W; i++) o[i] = 0; for (auto& s : sub) { u64 t[66]; if (s.bits(a, n, t)) for (u32 i = 0; i < W; i++) o[i] |= t[i]; } break;
            case NOT: { u64 t[66]; if (!sub[0].bits(a, n, t)) memset(t, 0, sizeof t); for (u32 i = 0; i < W; i++) o[i] = ~t[i]; break; }
            case SET: for (u32 i = 0; i < W; i++) o[i] = 0;
                if (!col->bm.empty() && codes.size() <= 16) for (u32 c : codes) { if (!col->bm[c].empty()) { const u64* b = col->bm[c].data(); for (u32 i = 0; i < W; i++) o[i] |= from(b, i); } else { const auto& l = col->ls[c]; for (auto x = std::lower_bound(l.begin(), l.end(), (u32)a); x != l.end() && *x < a + n; ++x) o[(*x - a) >> 6] |= 1ULL << ((*x - a) & 63); } }
                else if (codes.size() == 1 && col->w == 4) each<u32>((const u32*)col->p + a, n, o, [&](u32 x) { return x == codes[0]; }); else for (u32 i = 0; i < n; i++) o[i >> 6] |= (u64)lut[col->at(a + i)] << (i & 63);
                if (!also.empty()) for (auto x = std::lower_bound(also.begin(), also.end(), (u32)a); x != also.end() && *x < a + n; ++x) o[(*x - a) >> 6] |= 1ULL << ((*x - a) & 63);
                break;
            default: if (zone) { bool some = false, full = true; for (u64 b = a / 4096; b <= (a + n - 1) / 4096; b++) { const auto& z = (*zone)[b]; some |= z.second >= lo && z.first <= hi; full &= z.first >= lo && z.second <= hi; } if (!some) return false; if (full) { for (u32 i = 0; i < W; i++) o[i] = ~0ULL; break; } }
                if (len && runs) { const Runs::Range r(*runs, lo, hi); for (u32 i = 0; i < W; i++) { const u32 k = std::min(64u, n - 64 * i); const u64 in = k == 64 ? ~0ULL : (1ULL << k) - 1; const __m512i v = _mm512_loadu_si512(&runs->len[a + 64 * i]); u64 y = r.yes(v) & in; for (u64 z = r.may(v) & in & ~y; z; z &= z - 1) y |= (u64)test_len(a + 64 * i + __builtin_ctzll(z)) << __builtin_ctzll(z); o[i] = y; } } else if (len) for (u32 i = 0; i < W; i++) o[i] = lens(a + 64 * i); else { const u64 L = lo, H = hi; const auto in = [L, H](u64 x) { return x >= L && x <= H; };
                if (col->w == 4) { const u32 l = (u32)std::min<u64>(L, ~0u), h = (u32)std::min<u64>(H, ~0u); if (L > ~0u) { for (u32 i = 0; i < W; i++) o[i] = 0; } else each<u32>((const u32*)col->p + a, n, o, [l, h](u32 x) { return (x >= l) & (x <= h); }); } else if (col->w == 1) each<u8>(col->p + a, n, o, in); else each<uint16_t>((const uint16_t*)col->p + a, n, o, in); }
        }
        last(); if (dead) for (u32 i = 0; i < W; i++) o[i] &= ~from(dead->bits.data(), i);
        u64 any = 0; for (u32 i = 0; i < W; i++) any |= o[i]; return any; }
    void fetch(u64 a) const { if (k == SET) { if (!col->bm.empty() && codes.size() <= 16) for (u32 c : codes) if (!col->bm[c].empty()) for (u32 o = 0; o <= 64; o += 8) __builtin_prefetch(&col->bm[c][(a >> 6) + o]); } else for (auto& s : sub) s.fetch(a); }  // prefetch only: may point behind the end
    template <class V, class F> static void each(const V* p, u32 n, u64* o, F f) { for (u32 i = 0; i < n; i += 64) { u8 b[64]; const u32 m = std::min(64u, n - i); if (m == 64) for (u32 j = 0; j < 64; j++) b[j] = f(p[i + j]); else { memset(b, 0, 64); for (u32 j = 0; j < m; j++) b[j] = f(p[i + j]); } o[i >> 6] = _mm512_test_epi8_mask(_mm512_loadu_si512(b), _mm512_loadu_si512(b)); } }
    u64 lens(u64 d) const {  // of 64 events from d on (none behind the last one), those whose length is right
        if (d + 65 > nd) { u64 x = 0; for (u64 j = d; j < std::min(nd, d + 64); j++) x |= (u64)test_len(j) << (j - d); return x; }
        u64 x = 0; const __m512i L = _mm512_set1_epi64((long long)lo), H = _mm512_set1_epi64((long long)hi), one = _mm512_set1_epi64(1); for (int j = 0; j < 64; j += 8) { const __m512i v = _mm512_sub_epi64(_mm512_sub_epi64(_mm512_loadu_si512(D + d + j + 1), _mm512_loadu_si512(D + d + j)), one); x |= (u64)_mm512_mask_cmple_epu64_mask(_mm512_cmpge_epu64_mask(v, L), v, H) << j; } return x; }
    bool test_len(u64 d) const { const u64 x = (d + 1 < nd ? D[d + 1] : end) - D[d] - 1; return x >= lo && x <= hi; }
    void finish(u64 n) {  // documents that can match lie in [d0, d1); est: guess of the share that does
        d1 = std::min(d1, n); for (auto& s : sub) s.finish(n);  if (k == SET) { nd = n; one = codes.size() == 1 && !col->bm.empty() && !col->bm[codes[0]].empty() ? col->bm[codes[0]].data() : nullptr; }
        if (k == AND) { for (auto& s : sub) { d0 = std::max(d0, s.d0); d1 = std::min(d1, s.d1); est = std::min(est, s.est); } if (d1 < d0) d1 = d0; }
        if (k == OR && !sub.empty()) { d0 = n; d1 = 0; est = 0; for (auto& s : sub) { d0 = std::min(d0, s.d0); d1 = std::max(d1, s.d1); est += s.est; } est = std::min(est, 1.0); if (d1 < d0) d1 = d0; }
        if (k == NOT) est = 1 - sub[0].est;
    }
};
}  // namespace fsx
#include "counts.hpp"
#include "regex.hpp"
#include "rx.hpp"
#include "rxk.hpp"
namespace fsx {
// ---- the query on one shard
typedef std::vector<std::string> Strs;
}  // namespace fsx
#include "fuzzy.hpp"
namespace fsx {
}  // namespace fsx
#include "gate.hpp"
#include "newest.hpp"
#include "rxset.hpp"
#include "rxpos.hpp"
namespace fsx {
// own: the clause of `all` that is made of pieces of the expression
struct Query { std::shared_ptr<Fuzzy> fz; std::string rank; std::vector<Strs> all; Strs none; std::shared_ptr<Regex> re; std::shared_ptr<Rx> rx; bool re_implies = false; int own = -1; Filt f; size_t k = 10; bool count = false; std::string group; u64 per = 1; int T = 1; };
// numbers per value of a field: an array, or for more than 2^20 different values (times by a small step) a table of those that occur
struct Tally { static constexpr u64 most = 1ULL << 20; std::vector<u64> v; std::unordered_map<u64, u64> m; u64 last = 0, c = 0; Tally(u64 n = 0) { if (n <= most) v.assign(n, 0); }
    void add(u64 x) { if (!v.empty()) { v[x]++; return; } if (x != last) { if (c) m[last] += c; last = x; c = 0; } c++; }
    static void merge(const std::vector<std::unique_ptr<Tally>>& v, Groups& o) {  // of several threads: sorted first, as every step in a large map takes long
        std::vector<std::pair<u64, u64>> a; for (auto& t : v) if (t) { if (!t->v.empty()) { t->into(o); continue; } if (t->c) t->m[t->last] += t->c, t->c = 0; a.insert(a.end(), t->m.begin(), t->m.end()); } std::sort(a.begin(), a.end()); for (auto& x : a) { o[x.first] += x.second; } }
    void into(Groups& o) { if (c) { m[last] += c; c = 0; } for (u64 i = 0; i < v.size(); i++) if (v[i]) o[i] += v[i]; for (auto& x : m) o[x.first] += x.second; } };
struct Out { std::vector<u64> score; std::vector<u64> top; long long docs = -1; Groups groups; std::string plan; };
inline const Grams NOGRAMS; inline const Sets NOSETS;
struct Runner {
    const Shard& s; const Cols& C; const Query& q; int drv = -1; u64 n; const Grams* G = nullptr; const Sets* E = &NOSETS; std::vector<std::vector<Needle>> all_n; std::vector<Needle> none_n;
    std::vector<u64> occ; std::vector<One> got; u64 total = 0;  // of the driving clause: matches and stored events per string
    Runner(const Shard& s, const Cols& C, const Query& q, const Grams* G = nullptr, const Sets* E = nullptr) : s(s), C(C), q(q), n(s.h.ndocs), G(G), E(E ? E : &NOSETS) { for (auto& c : q.all) { all_n.emplace_back(); for (auto& x : c) all_n.back().push_back(needle(x)); } for (auto& x : q.none) none_n.push_back(Needle(x, s.h.C)); }
    Needle needle(const std::string& x) const { return !x.empty() && ((u8)x[0] == 0xFF || (u8)x.back() == 0xFF || (u8)x.back() == 0xFA) ? Needle(x, nullptr) : Needle(x, s.h.C); }
    struct Th { std::string own; std::unique_ptr<Regex::Th> re; Shared<RxDfa>::P dfa; RxGate::Spans at; }; const std::shared_ptr<Shared<RxDfa>> dfas = std::make_shared<Shared<RxDfa>>();
    static constexpr int ROWS = 1 << 20; std::vector<std::pair<u64, u64>> found;  // the driving clause can be the rows of all matches of the regular expression (rx_rows)
    bool matches(const u8* p, u64 len, Th& t, const Gate* g = nullptr, u32 u = 0, u64 d = 0) const {  // the regular expression; g, u: only where the lists allow a match
        if (!q.rx) { if (!t.re) t.re.reset(new Regex::Th(*q.re)); return q.re->test(p, len, *t.re); } if (q.rx->one || q.rx->any || q.rx->never) return q.rx->any || (q.rx->one && len > 0); if (!t.dfa) t.dfa = Shared<RxDfa>::take(dfas, q.T, *q.rx->fw); if (!g || !g->rx.on) return t.dfa->run(p, 0, len, len);
        u64 to; g->rx.spans(d, u, g->end(u), len, g->G->h->part, t.at, &to); for (auto& x : t.at) if (t.dfa->run(p, x.first, x.second, len, to)) return true; return false; }
    const u8* text(u64 d, u64& len, Th& t) const { const u64 a = s.D[d] + 1, e = d + 1 < n ? s.D[d + 1] : s.text.end() - (s.text.end() == s.h.n ? 1 : 0); len = e - a; const auto& B = s.text.base;
        if (!s.text.z && !s.text.tc) { const size_t j = std::upper_bound(B.begin(), B.end(), a) - B.begin() - 1; if (e <= B[j + 1]) return s.text.addr(a); } t.own.clear(); s.text.copy(a, len, t.own); return (const u8*)t.own.data(); }
    // x occurs in the event; a first byte 0xFF or last byte 0xFF / 0xFA stands for the start or end of the event
    static bool has(const u8* p, u64 n, const Needle& N) { const std::string& x = N.x;
        const size_t a = !x.empty() && (u8)x[0] == 0xFF, z = x.size() > a && ((u8)x.back() == 0xFF || (u8)x.back() == 0xFA), m = x.size() - a - z; const char* y = x.data() + a;
        if (!a && !z) return N.in(p, n); if (m > n) return false; if (a && z) return m == n && !memcmp(p, y, m); return !memcmp(a ? p : p + n - m, y, m);
    }
    // the conditions on the text; skip: clause known to hold
    bool text_ok(u64 d, int skip, Th& t) const {
        const bool re = q.re && skip != ROWS, more = re || q.fz || !q.none.empty() || (q.re && q.rx && q.re_implies ? 0 : (int)q.all.size()) > (skip >= 0 && skip != ROWS ? 1 : 0); if (!more) return true;
        if (re && q.rx && q.rx->one && !q.fz && q.none.empty() && q.all.empty()) return (d + 1 < n ? s.D[d + 1] : s.text.end() - (s.text.end() == s.h.n ? 1 : 0)) - s.D[d] > 1;
        u64 len; const u8* p = text(d, len, t);
        for (int c = 0; c < (int)q.all.size(); c++) { if (c == skip || (q.re && q.re_implies && (skip >= 0 || q.rx))) continue; bool any = false; for (auto& x : all_n[c]) if (has(p, len, x)) { any = true; break; } if (!any) return false; }
        for (auto& x : none_n) if (x.in(p, len)) return false;
        if (q.fz && !q.fz->in(p, len)) return false;
        return !re || matches(p, len, t);
    }
    bool ok(u64 d, int skip, Th& t) const { return d >= q.f.d0 && d < q.f.d1 && q.f.test(d) && text_ok(d, skip, t); }
    const Strs& D() const { return q.all[drv]; }
    u64 dead_with(const std::string& x) const { if (!q.f.dead) return 0; u64 c = 0; Th t; const Needle N = needle(x); for (u32 d : q.f.dead->list) { u64 len; const u8* p = text(d, len, t); c += has(p, len, N); } return c; }  // deleted events that hold x: stored counts include them
    void pick() {  // the clause with the fewest matches drives
        std::vector<u64> o; for (int c = 0; c < (int)q.all.size(); c++) { u64 t = 0; o.clear(); std::vector<One> g(q.all[c].size()); size_t i = 0; for (auto& x : q.all[c]) { One& y = g[i++]; if (x.empty()) y.occ = y.H.hi = s.h.n; else find_one(s, (const u8*)x.data(), x.size(), true, y); o.push_back(y.occ); t += y.occ; } if (drv < 0 || t < total) { drv = c; total = t; occ.swap(o); got.swap(g); } }
    }
    bool rows(const std::string& x, u64& lo, u64& hi) const { int k = (int)x.size(); lo = 0; hi = s.h.n; while (k > 0 && lo < hi) s.bstep((u8)x[--k], lo, hi); return lo < hi; }
    bool rows(int i, u64& lo, u64& hi) const { const One& g = got[i]; if (!g.z && !g.H.direct) { lo = g.H.lo; hi = g.H.hi; return lo < hi; } return rows(D()[i], lo, hi); }  // of string i of the driving clause
    // documents of the driving clause, all of them, sorted from the newest
    std::vector<u64> locate_docs() const {
        std::vector<u64> d; std::vector<u32> p;
        if (drv == ROWS) { s.docs_of(found.data(), found.size(), p); d.assign(p.begin(), p.end()); }
        else
        for (size_t i = 0; i < D().size(); i++) if (occ[i]) { Shard::Hits tmp; if (got[i].z) rows((int)i, tmp.lo, tmp.hi); const Shard::Hits& H = got[i].z ? tmp : got[i].H; if (H.direct) { for (u64 x : H.pos) d.push_back(s.doc_of(x)); continue; } const Shard::Span x{H.lo, H.hi}; s.docs_of(&x, 1, p); d.insert(d.end(), p.begin(), p.end()); }
        newest_first(d); return d;
    }
    // newest matches before document `from`: reading events back, checking the fields first. false: budget (bytes of text, or fields at 16 bytes each) used up
    bool back(u64& from, std::vector<u64>& out, int most, double budget) const {
        double used = 0; const u64 stop = q.f.d0;
        if (C.n && q.all.empty() && q.none.empty() && !q.re && !q.fz) {  // only fields: 4096 events at once
            for (u64 z = from > stop ? (from - 1) / Cols::Z + 1 : 0; z-- > stop / Cols::Z && out.size() < q.k;) { if (!q.f.zone_may(z)) continue; u64 m[64]; every(z, m); if (!q.f.mask(z, m)) continue;
                for (int i = 63; i >= 0; i--) for (u64 x = m[i]; x && out.size() < q.k;) { const int j = 63 - __builtin_clzll(x); x ^= 1ULL << j; const u64 d = z * Cols::Z + 64 * i + j; if (d < from && d >= stop && d < q.f.d1) out.push_back(d); } }
            from = stop; return true; }
        while (from > stop && out.size() < q.k) {
            if (used > budget) return false; const int T = used > 1e5 ? most : 1;  // threads only after about 50 us
            const int pieces = T == 1 ? 1 : used > 1e6 ? 8 * T : T;  // small pieces, so that no thread waits long for the last one
            std::vector<u64> cut{from}; for (int i = 0; i < pieces && cut.back() > stop; i++) { u64 e = cut.back(), z = (e - 1) / Cols::Z; if (C.n) while (z * Cols::Z > stop && !q.f.zone_may(z)) z--; e = std::min(e, (z + 1) * Cols::Z); if (e != cut.back()) { if (cut.size() > 1) break; from = e; cut[0] = e; } cut.push_back(std::max(stop, e > 1024 ? std::max(z * Cols::Z, e - 1024) : 0)); }
            const int m = (int)cut.size() - 1; std::vector<std::vector<u64>> hit(m); std::vector<double> u(m, 0);
            parallel_for(T, m, 1, [&](int i, int, int) { Th t; for (u64 d = cut[i]; d-- > cut[i + 1];) { u[i] += 16; if (d >= q.f.d1 || !q.f.test(d)) continue; u[i] += 200 + (d + 1 < n ? s.D[d + 1] : s.text.end()) - s.D[d]; if (text_ok(d, -1, t)) { hit[i].push_back(d); if (T == 1 && out.size() + hit[i].size() >= q.k) break; } } });
            for (int i = 0; i < m; i++) { used += u[i] / std::min(m, T); for (u64 d : hit[i]) if (out.size() < q.k) out.push_back(d); }
            from = cut.back();
        }
        return true;
    }
    // the same from the rows of the driving clause: opens the 64 rows with the newest event first. false: budget (seconds) used up; can go on later, also from an older event
    struct Rows { struct It { u32 m; u32 lev; u64 b; u32 r; bool operator<(const It& o) const { return m < o.m; } }; std::vector<It> h; std::vector<u64> found, seen; bool begun = false; size_t batch = 0; };
    bool from_rows(Rows& S, const std::vector<std::pair<u64, u64>>& R, u64 from, std::vector<u64>& out, int T, double budget) const {
        if (!s.X1) return false;  // no mx.bin
        typedef Rows::It It; auto& h = S.h; auto &found = S.found, &seen = S.seen; size_t& batch = S.batch; const double t0 = now(); const size_t want = q.k - out.size();
        if (!S.begun) { u64 blocks = 0; for (auto& x : R) blocks += (x.second - x.first) / 4096; if (blocks * 1e-8 + R.size() * 2e-7 > budget) return false; S.begun = true; batch = 4 * T;
            for (u32 i = 0; i < R.size(); i++) for (u64 b = R[i].first / 64; b * 64 < R[i].second;) { if (b % 64 == 0 && b * 64 >= R[i].first && (b + 64) * 64 <= R[i].second) { h.push_back({s.X2[b / 64], 2, b / 64, i}); b += 64; } else { h.push_back({s.X1[b], 1, b, i}); b++; } }
            std::make_heap(h.begin(), h.end()); }
        else { found.erase(found.begin(), std::partition_point(found.begin(), found.end(), [&](u64 d) { return d >= from; })); if (found.size() > want) found.resize(want); }
        std::vector<Shard::Span> r; const double rate = s.RT ? 3e6 : 3e4; const size_t few = s.RT ? 16384 : 128;  // 64 rows: 30 us, or less than 0.3 with rows.bin
        while (!h.empty()) {
            const u64 bar = std::max<u64>(found.size() >= want ? found[want - 1] + 1 : 0, q.f.d0); if (h.front().m < bar) break; const double left = budget - (now() - t0); if (left < 0) return false; r.clear(); size_t nb = 0; const size_t most = std::min<size_t>(batch, (size_t)std::max(4.0, std::min(1e6, left * rate * T)));
            while (!h.empty() && nb < most && h.front().m >= bar) { const It x = h.front(); std::pop_heap(h.begin(), h.end()); h.pop_back(); if (x.lev == 2) { for (u64 b = x.b * 64; b < x.b * 64 + 64; b++) { h.push_back({s.X1[b], 1, b, x.r}); std::push_heap(h.begin(), h.end()); } continue; }
                r.push_back({std::max(R[x.r].first, x.b * 64), std::min(R[x.r].second, x.b * 64 + 64)}); nb++; }
            if (r.empty()) break;
            std::sort(r.begin(), r.end()); const int U = (int)std::min<size_t>(T, (r.size() * 64 + few - 1) / few); std::vector<std::vector<u64>> part(U);
            par(U, U, [&](size_t u, int) { std::vector<u32> p; const size_t a = r.size() * u / U; s.docs_of(&r[a], r.size() * (u + 1) / U - a, p); for (u64 d : p) if (d < from && d >= bar) part[u].push_back(d); });
            std::vector<u64> c; for (auto& p : part) c.insert(c.end(), p.begin(), p.end()); std::sort(c.begin(), c.end(), std::greater<u64>()); c.erase(std::unique(c.begin(), c.end()), c.end());
            std::vector<u64> fresh; std::set_difference(c.begin(), c.end(), seen.begin(), seen.end(), std::back_inserter(fresh), std::greater<u64>()); std::vector<u8> good(fresh.size(), 0);
            parallel_for(fresh.size() > 256 ? T : 1, fresh.size(), 64, [&](size_t a, size_t e, int) { Th t; for (size_t i = a; i < e; i++) good[i] = ok(fresh[i], drv, t); });
            const size_t k0 = seen.size(); seen.insert(seen.end(), fresh.begin(), fresh.end()); std::inplace_merge(seen.begin(), seen.begin() + k0, seen.end(), std::greater<u64>());
            for (size_t i = 0; i < fresh.size(); i++) if (good[i]) found.push_back(fresh[i]); std::sort(found.begin(), found.end(), std::greater<u64>()); if (found.size() > want) found.resize(want);
            batch = std::min<size_t>(batch * 2, 4096);
        }
        out.insert(out.end(), found.begin(), found.end()); return true;
    }
    // the conditions on the text of a candidate. sure: those on strings hold
    bool gate_ok(const Gate& g, const Cand& c, int skip, bool sure, Th& t) const {
        const bool re = q.re && skip != ROWS; if (sure && !re && !q.fz) return true; u64 len; const u8* p = text(c.d, len, t);
        if (!sure) { const u32 z = g.end(c.u); u64 done = 0;
            for (auto& C : g.all) { if (C.id < 64) done |= 1ULL << C.id; if (C.id == skip || C.exact()) continue; bool any = false; for (auto& x : C.v) if (g.in(x, p, len, c.u, z) && (x.plain || has(p, len, needle(x.x)))) { any = true; break; } if (!any) return false; }
            for (auto& x : g.none) if (x.rare != ~0ULL ? !x.exact && x.seen && g.in(x, p, len, c.u, z) : x.nd.in(p, len)) return false;
            if (g.rest) for (int i = 0; i < (int)q.all.size(); i++) { if (i == skip || (i < 64 && done >> i & 1)) continue; bool any = false; for (auto& x : all_n[i]) if (has(p, len, x)) { any = true; break; } if (!any) return false; } }
        if (q.fz && !(g.fz ? g.fuzzy_in(p, len, c.u, g.end(c.u)) : q.fz->in(p, len))) return false;
        return !re || matches(p, len, t, &g, c.u, c.d);
    }
    // the candidates in v, in this order, that pass; f returns false to stop. Memory of the next ones is fetched ahead. Returns how many were checked (all, or fewer when the deadline passed or f stopped)
    template <class F> size_t check(const Gate& g, const std::vector<Cand>& v, int skip, bool sure, Th& t, double end, F f, const std::function<bool()>& stop = nullptr) const {
        const bool raw = !(sure && !(q.re && skip != ROWS) && !q.fz) && !s.text.z && !s.text.tc; if (raw) for (size_t i = 0; i < std::min<size_t>(v.size(), 24); i++) __builtin_prefetch(&s.D[v[i].d]);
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
        if (g.rx.plus) {  // events that match in another way
            Gate::Map x; u64 more = 0; for (u32 w = 0; w < GW; w++) { const u64 d = a + pre[w]; const u32 k = d & 63; u64 y = (*g.rx.plus)[d >> 6] >> k; if (k) y |= (*g.rx.plus)[(d >> 6) + 1] << (64 - k); more |= x[w] = _pdep_u64(y, st[w]) & m[w]; }
            if (more && g.all.empty() && g.none.empty()) { if (!g.zone(z, m.data(), skip)) m.fill(0); for (u32 w = 0; w < GW; w++) m[w] |= x[w]; } else if (more) { if (!g.zone(z, m.data(), skip, nullptr, x.data())) return false; } else if (!g.zone(z, m.data(), skip)) return false; }
        else if (!g.zone(z, m.data(), skip)) return false; const bool any = q.f.k == Filt::ALL && !q.f.dead;
        for (int w = GW - 1; w >= 0; w--) for (u64 x = m[w]; x;) { const int i = 63 - __builtin_clzll(x); x ^= 1ULL << i; const u64 d = a + pre[w] + __builtin_popcountll(st[w] & ((1ULL << i) - 1)); if (any || q.f.test(d)) v.push_back({d, (u32)(64 * w + i)}); }
        return !v.empty();
    }
    // events of [lo, from) that meet all conditions, newest first, of k zones in descending order. false: time is up; to: where to go on
    bool batch(Scan& S, Gate& g, const u64* zs, int k, u64 from, u64 lo, size_t want, double end, std::vector<Cand>& v, Th& t, std::vector<u64>& out, u64& to, const std::atomic<size_t>* stop = nullptr, size_t me = 0, const std::function<bool(u64)>* ahead = nullptr) const {
        { S.run(g, zs, k, lo, from); } const size_t n0 = out.size(); to = from;
        for (int i = 0; i < k; i++) { if (S.w->s[i].live) { S.out(g, i, v); size_t c = 0; pf(g, v, 0, 6); for (; c < v.size() && out.size() - n0 < want; c++) { pf(g, v, c + 6, 1); if (c % 8 == 7 && (now() > end || (stop && stop->load(std::memory_order_relaxed) <= me))) break; if (ahead && !(*ahead)((v[c].d + 1 < n ? s.D[v[c].d + 1] : s.h.n) - s.D[v[c].d])) break; if (left_ok(S, g, v[c], t)) out.push_back(v[c].d); } if (c < v.size()) { to = v[c].d + 1; return false; } } to = std::max<u64>(lo, G->first[zs[i]]); }
        return true; }
    // the newest matches of [lo, from), zone by zone; false: `budget` seconds used up, from: where to go on. With several threads one after the other takes the next zones, until those before hold enough
    bool newest(Scan& S, Gate& g, u64& from, u64 lo, std::vector<u64>& out, int T, double budget, double spent) const {
        const double alone = q.fz || q.re ? 3e-3 : 2e-4; if (T > 1 && spent < alone) { const double b = alone - spent; if (budget <= b) T = 1; else { if (newest(S, g, from, lo, out, 1, b, 0)) return true; budget -= b; } }  // spent: seconds of the query so far; threads only after 200 us, or 3 ms where each needs much memory of its own
        /* more threads for little work only wake up late */ const double end = now() + budget; T = (int)std::min<double>(T, (q.fz || q.re ? 16 : 4) + budget / 5e-4); if (from <= lo) return true; const u64 z0 = G->zone_of(lo); u64 z = G->zone_of(from - 1) + 1;  // z: zones left to look at
        static const bool small = getenv("ILOGS_SMALL"); const u64 step = small || q.fz || q.re ? 1 : 16;  /* zones of one piece of work: an expression or typos take long per event */ if (T == 1 || (z - z0 < 4 * step && !small)) { std::vector<Cand> v; Th t; u64 zs[Scan::B]; for (int b = 1; out.size() < q.k; b = std::min(2 * b, S.most)) { if (now() >= end) return false; int k = 0; while (z > z0 && k < b) { z--; if (S.may(g, z, lo)) zs[k++] = z; } if (!k) { from = lo; return true; } if (!batch(S, g, zs, k, from, lo, q.k - out.size(), end, v, t, out, from)) return out.size() >= q.k; } return true; }
        struct Part { std::vector<u64> hit; u64 to = ~0ULL; std::atomic<int> state{0}; }; const u64 z1 = z; const size_t nb = (z1 - z0 + step - 1) / step, want = q.k - out.size(); std::vector<Part> P(nb); std::atomic<size_t> nx{0}, stop{nb};  // state: 1: all of it is done, 2: it holds enough alone
        const double t0 = now(); const bool slow = q.re || q.fz;  // a long text can take an expression very long and may not be needed: only when all before it is done, or that much time has gone by anyway; and no more zones ahead than are done, or are likely to be needed
        parallel(T, [&](int) { Scan mine = S; Gate h = g; std::vector<Cand> v; Th t; u64 zs[Scan::B];
          for (size_t i; (i = nx++) < stop.load();) { if (now() >= end) break; const std::function<bool(u64)> ahead = [&, i](u64 len) { for (int w = 0;; w++) { const double x = now(); if (x > end || stop.load() <= i) return false; size_t j = 0, c = 0; while (j < i && P[j].state.load() == 1) c += P[j++].hit.size(); if (j == i || (i <= j + 1 + (c ? std::min(j, j * (want - std::min(want, c)) / c) : j) && x - t0 >= len * 2e-8)) return true; if (w < 100) _mm_pause(); else std::this_thread::yield(); } };
              if (slow && !ahead(0)) break; Part& p = P[i]; u64 a = z1 - i * step; const u64 e = a - std::min(a - z0, step); bool good = true; p.to = i ? std::max<u64>(lo, G->first[a]) : from; for (int b = 4; a > e && good && p.hit.size() < want && i < stop.load(); b *= 2) { int k = 0; while (a > e && k < std::min(b, mine.most)) { a--; if (mine.may(h, a, lo)) zs[k++] = a; } if (k) good = batch(mine, h, zs, k, std::min<u64>(from, p.to), lo, want - p.hit.size(), end, v, t, p.hit, p.to, &stop, i, slow ? &ahead : nullptr); }
              if (good && a == e) p.to = std::max<u64>(lo, G->first[e]), p.state = 1; else if (p.hit.size() >= want) p.state = 2; size_t c = 0; for (size_t j = 0; j < nb; j++) { const int s = P[j].state.load(); if (!s && j != i) break; c += P[j].hit.size(); if (c >= want) { size_t x = stop.load(); while (j + 1 < x && !stop.compare_exchange_weak(x, j + 1)) {} break; } if (s != 1) break; } } });
        for (size_t i = 0; i < nb; i++) { for (u64 d : P[i].hit) if (out.size() < q.k) out.push_back(d); if (P[i].to != ~0ULL) from = P[i].to; if (out.size() >= q.k) return true; if (P[i].state != 1) return false; }
        return true;
    }
    // fetches the text of candidates i .. i + n - 1: where the first string may be
    void pf(const Gate& g, const std::vector<Cand>& v, size_t i, size_t n) const { if (s.text.z || s.text.tc) return; for (size_t j = i + 12; j < std::min(v.size(), i + n + 12); j++) __builtin_prefetch(&s.D[v[j].d]);
        for (; n-- && i < v.size(); i++) { u64 a = s.D[v[i].d] + 1; if (!g.all.empty() && !g.all[0].v.empty() && g.all[0].v[0].seen) { const auto& m = g.all[0].v[0].m; u32 w = v[i].u >> 6; u64 y = m[w] & (~0ULL << (v[i].u & 63)); while (!y && ++w < GW) y = m[w]; if (y) a = std::min(a + (64 * w + __builtin_ctzll(y) - v[i].u) * G->h->part, s.text.end()); } if (a + 640 >= s.text.end()) continue; const auto& B = s.text.base; const size_t b = std::upper_bound(B.begin(), B.end(), a) - B.begin() - 1; if (a + 640 <= B[b + 1]) { const u8* p = s.text.addr(a); for (int l = 0; l < 10; l++) __builtin_prefetch(p + 64 * l); } } }
    // the conditions on the text that the sets of S do not cover
    bool left_ok(const Scan& S, const Gate& g, const Cand& c, Th& t) const {
        const auto have = [&](int i) { return i < (int)S.have.size() && S.have[i]; }; const auto haven = [&](size_t i) { return i < S.haven.size() && S.haven[i]; }; u64 len = 0; const u8* p = nullptr; const u32 z = g.end(c.u); const auto need = [&] { if (!p) p = text(c.d, len, t); }; std::array<u64, 4> done{};
        for (auto& C : g.all) { if (C.id < 256) done[C.id >> 6] |= 1ULL << (C.id & 63); if (have(C.id) || C.exact()) continue; need(); bool any = false; for (auto& x : C.v) if (g.in(x, p, len, c.u, z) && (x.plain || has(p, len, needle(x.x)))) { any = true; break; } if (!any) return false; }
        for (size_t i = 0; i < g.none.size(); i++) { auto& x = g.none[i]; if (haven(i)) continue; if (x.rare != ~0ULL) { if (x.exact || !x.seen) continue; need(); if (g.in(x, p, len, c.u, z)) return false; } else { need(); if (x.nd.in(p, len)) return false; } }
        if (g.rest) for (int i = 0; i < (int)q.all.size(); i++) { if (have(i) || (i < 256 && done[i >> 6] >> (i & 63) & 1)) continue; need(); bool any = false; for (auto& x : all_n[i]) if (has(p, len, x)) { any = true; break; } if (!any) return false; }
        if (q.fz) { need(); if (!q.fz->in(p, len)) return false; } if (q.re) { need(); if (!matches(p, len, t)) return false; }
        return true;
    }
    Ranges ranges(const Strs& x) const { Ranges R; for (auto& y : x) { u64 lo, hi; if (y.empty()) R.push_back({0, s.h.n}); else if (rows(y, lo, hi)) R.push_back({lo, hi}); } return R; }
    // the newest events from the events of the rows and the lists, in turns with growing budgets, so that the time stays within a small factor of the better one
    // The rest of the newest events from the exact sets of events of all conditions (by_sets). Its time hardly depends on where the matches are, so it ends the turns when they have taken as long
    // as it would: exact_cost: seconds, about. For strings that nearly always or hardly ever occur together, filters that few events of a string pass, old dates
    static bool exact_only() { static const int v = getenv("ILOGS_EXACT") ? atoi(getenv("ILOGS_EXACT")) : -1; return v == 1; } static bool exact_never() { static const int v = getenv("ILOGS_EXACT") ? atoi(getenv("ILOGS_EXACT")) : -1; return v == 0; }  // tests: 1: at once, 0: never
    double exact_cost(int T) const { if (!E->h || q.re || q.fz || exact_never()) return 1e300; if (exact_only()) return 0; double c = 0; const auto add = [&](const Strs& x) { for (auto& r : ranges(x)) c += E->cost(r.first, r.second, (bool)s.RT); }; for (auto& x : q.all) add(x); for (auto& x : q.none) add({x});
        return (T > 1 ? 1.5e-3 : 2e-4) + .6 * (c + n * 2e-10 * (1 + q.all.size() + q.none.size())) / (1 + .15 * (std::min(T, 16) - 1)); }  // (fitted to 274 queries on 36 million events: 16 threads take a third of the time of one)
    void exact(Out& o, u64 from) const { Query r = q; r.f.d1 = std::min(r.f.d1, from); r.k = q.k - o.top.size(); r.count = false; r.group.clear(); Out x; if (r.f.d1 > r.f.d0) Runner(s, C, r, G, E).by_sets(x, nullptr, 0); o.top.insert(o.top.end(), x.top.begin(), x.top.end()); o.plan += "+exact" + x.plan; }
    void turns(Out& o, u64 from, int T) {
        static const int force = getenv("ILOGS_PLAN") ? atoi(getenv("ILOGS_PLAN")) : 0; const bool one = q.all.size() == 1 && q.none.empty() && !q.re && !q.fz; Gate g(s, *G, q.all, q.none);
        if (one && C.nh && C.nh->n == s.h.n && (force < 3 || force > 5)) {  // a common value of a field: the newest event with it in every 1024 rows tells which few to read
            const Ranges R = ranges(q.all[0]); std::vector<const u32*> N; u64 c = 0; Direct D(s.RT, q.f, s.X1, s.X2, {}, 1); if (Direct::values(q.f, N, c) && (force > 5 || Direct::worth(R))) { std::vector<u64> v; u64 f = q.f.d1; const bool all = D.near(R, N, C.nh->n1, f, q.k, force == 7 ? 0 : force ? 1e9 : 3e-4, v); if (all || f < from) { o.top = v; from = f; o.plan += "+near"; if (all) return; } } }
        if (one) {  // stretches of events, from the newest, each by the way that was faster so far
            Direct D(s.RT, q.f, s.X1, s.X2, ranges(q.all[0]), T); Scan S(g, q.f, C.n); double tl = 0, td = 0, rl = 0, rd = 0; const u64 d0 = q.f.d0; size_t w = 4; bool l = false, d = false; double ex = force ? exact_only() ? 0 : 1e300 : -1;  // tl, td: seconds so far; rl, rd: seconds per event in the last turn; w: place in the sample
            while (from > d0 && o.top.size() < q.k) { const u64 was = from; const double t0 = now(), all = 5e-5 + tl + td; u64 cut = d0; size_t a = 0; /* of the sample, newer than from: these rows are read too */ if (ex < 0 && all > 3e-4) ex = exact_cost(T); if (ex >= 0 && all > ex) { if (l) o.plan += "+lists"; if (d) o.plan += "+direct"; exact(o, from); return; }
                if (force != 4 && force != 3 && D.cost() > all) { if (D.some.empty()) D.sample(); a = std::partition_point(D.some.begin(), D.some.end(), [&](u32 x) { return x >= from; }) - D.some.begin(); if (a + w < D.some.size()) cut = std::max<u64>(D.some[a + w], d0); if (cut >= from) cut = from - 1; if (cut == d0) w = D.some.size(); }
                const double open = (cut == d0 ? D.blocks : std::min<double>(D.blocks, (a + w) * D.each)) * D.open();  /* all blocks with an event after the cut, also the newer ones */ const bool turn = force == 4 || (force != 3 && (open > 2 * all || (tl < td / 3 ? true : td < tl / 4 ? false : rl < std::min(rd, D.cost() / (from - d0 + 1)))));
                if (turn) { newest(S, g, from, d0, o.top, T, force == 4 ? 1e9 : std::max(5e-5, (tl + td) / 2), force ? 1 : tl + td); l = true; const double t = now() - t0; tl += t; rl = t / (was - from + 1); }
                else { D.window(cut, from, q.k - o.top.size(), o.top); from = cut; w *= 4; d = true; const double t = now() - t0; td += t; rd = t / (was - from + 1); } }
            if (l) o.plan += "+lists"; if (d) o.plan += "+direct"; return; }
        // several conditions: stretches of events, from the newest; in turns through the lists alone, and with the exact events of those strings for which they cost little there
        struct Str { std::unique_ptr<Direct> D; int i; bool a; }; std::vector<Str> v; for (int i = 0; i < (int)(q.all.size() + q.none.size()); i++) { const bool a = i < (int)q.all.size(); v.push_back({std::unique_ptr<Direct>(new Direct(s.RT, q.f, s.X1, s.X2, ranges(a ? q.all[i] : Strs{q.none[i - q.all.size()]}), T)), a ? i : i - (int)q.all.size(), a}); }
        size_t A = 0; for (size_t i = 0; i < v.size(); i++) if (v[i].a && (!v[A].a || v[i].D->rows < v[A].D->rows)) A = i;  // the rarest one that must occur
        double tl = 0, td = 0, rl = 0, rd = 0; const u64 d0 = q.f.d0; bool l = false, d = false; const double ex = force && !exact_only() ? 1e300 : exact_cost(T);
        while (from > d0 && o.top.size() < q.k) { const u64 was = from; const double t0 = now(), all = 1e-4 + tl + td; if (all > ex) { if (l) o.plan += "+lists"; if (d) o.plan += "+sets"; exact(o, from); return; } const u64 cut = force == 4 ? from : force == 3 ? d0 : v[A].D->reach(from, d0, all / 2); std::vector<char> have(q.all.size(), 0), haven(q.none.size(), 0); std::vector<Marks::P> keep; std::vector<Scan::Set> sets;
            if (cut >= from || (force != 3 && !(cut == d0 && td == 0) && (tl < td / 3 ? true : td < tl / 4 ? false : rl < rd))) { Scan S(g, q.f, C.n); newest(S, g, from, d0, o.top, T, force == 4 ? 1e9 : std::max(1e-4, (tl + td) / 2), force ? 1 : tl + td); l = true; const double t = now() - t0; tl += t; rl = t / (was - from + 1); continue; }
            { for (auto& x : v) if (&x == &v[A] || force == 3 || x.D->cost(cut) < all / 2) { keep.push_back(Marks::get(n)); x.D->marks(cut, from, *keep.back()); sets.push_back({keep.back().get(), !x.a}); (x.a ? have : haven)[x.i] = 1; } }
            Scan S(g, q.f, C.n, sets, have, haven); newest(S, g, from, cut, o.top, T, keep.size() == v.size() || force == 3 ? 1e9 : 4 * all, force ? 1 : tl + td); d = true; const double t = now() - t0; td += t; rd = t / (was - from + 1); }
        if (l) o.plan += "+lists"; if (d) o.plan += "+sets";
    }
    // newest matches before `from` through the gate; false: `budget` seconds used up, from: where to go on
    bool gated(Gate& g, u64& from, std::vector<u64>& out, int T, double budget) const {
        const double end = now() + budget; int batch = 1; std::vector<Gate> gs; if (T > 1) gs.assign(T, g); const bool sure = g.sure();
        while (from > q.f.d0 && out.size() < q.k) { if (now() >= end) return false; const u64 z1 = G->zone_of(from - 1), z0 = G->zone_of(q.f.d0);
            if (T == 1) { std::vector<Cand> v; Th t; for (u64 z = z1 + 1; z-- > z0 && out.size() < q.k && now() < end;) { if (cands(g, z, 0, from, v)) { const size_t c = check(g, v, -1, sure, t, end, [&](u64 d) { out.push_back(d); return out.size() < q.k; }); if (c < v.size()) { from = v[c].d + 1; break; } } from = std::max<u64>(q.f.d0, G->first[z]); } continue; }
            const int m = (int)std::min<u64>(batch, z1 - z0 + 1); std::vector<std::vector<u64>> hit(m); std::vector<u64> to(m); std::atomic<int> nx{0}; std::unique_ptr<std::atomic<u32>[]> cnt(new std::atomic<u32>[m]()); const size_t want = q.k - out.size();
            parallel(std::min(T, m), [&](int id) { std::vector<Cand> v; Th t; Gate& h = gs[id]; for (int i; (i = nx++) < m;) { const auto stop = [&] { size_t c = 0; for (int j = 0; j < i; j++) c += cnt[j].load(std::memory_order_relaxed); return c >= want; }; if (stop()) break; to[i] = std::max<u64>(q.f.d0, G->first[z1 - i]); if (cands(h, z1 - i, 0, from, v)) { const size_t c = check(h, v, -1, sure, t, end, [&](u64 d) { hit[i].push_back(d); cnt[i].fetch_add(1, std::memory_order_relaxed); return hit[i].size() < want; }, stop); if (c < v.size()) to[i] = v[c].d + 1; } } });
            for (int i = 0; i < m; i++) { for (u64 d : hit[i]) if (out.size() < q.k) out.push_back(d); from = to[i]; if (out.size() >= q.k || from > std::max<u64>(q.f.d0, G->first[z1 - i])) break; }
            batch = std::min(batch * 4, 32 * T); }
        return true;
    }
    // the lists for the conditions on the text; the pieces of a regular expression are left out where its own lists say more
    mutable std::vector<std::pair<u64, u64>> found_rest; Gate lists() const { return lists(G); }
    Gate lists(const Grams* G) const { if (!q.re || !q.rx) return Gate(s, G ? *G : NOGRAMS, q.all, q.none); RxGate x; if (G && q.rx->fw && !(rx_off() & 2)) x.open(*G, q.rx->T, q.rx->behind, q.rx->pairs);
        if (x.on && !x.rest.empty() && P.ok) x.on = false; if (x.on && !x.rest.empty()) { found_rest.clear(); const auto b = q.rx->some(x.rest, s.h.C); if (!b || !s.X1 || !q.rank.empty() || !rx_rows(s, *b, q.count || !q.group.empty() ? 20000 : 4000, found_rest)) { x.on = false; found_rest.clear(); } }  // the other alternatives: all their rows, or no lists
        Gate g(s, G ? *G : NOGRAMS, x.on && q.re_implies ? std::vector<Strs>() : q.all, q.none); if (x.on || x.never) { g.on |= x.on; g.rx = std::move(x); } return g; }
    static int rx_off() { static const int v = getenv("ILOGS_RX") ? atoi(getenv("ILOGS_RX")) : 0; return v; }  // tests: 1: not the rows of all matches, 2: not the lists of the expression
    std::vector<std::pair<u64, u64>> ranges() const { if (drv == ROWS) return found; std::vector<std::pair<u64, u64>> R; for (size_t i = 0; i < D().size(); i++) { u64 lo, hi; if (occ[i] && rows((int)i, lo, hi)) R.push_back({lo, hi}); } return R; }
    // all matches of the regular expression as rows, if there are few different ones; they drive the query unless a clause next to the expression is rarer
    void rx_drive(u64 steps) { if (!q.re || !q.rx || !q.rx->bw || rx_off() & 1) return; found.clear(); if (!rx_rows(s, *q.rx->bw, steps, found)) return; u64 t = 0; for (auto& x : found) t += x.second - x.first; if (drv < 0 || q.re_implies || t < total) { drv = ROWS; total = t; } }
    // seconds on one thread to look at all events through the lists, from every 300th zone
    double sample(const Gate& gate) const { Gate g = gate; g.rx.plus = nullptr; std::vector<Cand> v; const u64 z0 = G->zone_of(q.f.d0), z1 = G->zone_of(q.f.d1 - 1) + 1, st = std::max<u64>(1, (z1 - z0) / 37); double t = 0, n = 0; Th th; for (u64 z = z0 + st / 2; z < z1; z += st) { const double a = now(); if (cands(g, z, 0, ~0ULL, v)) { std::vector<Cand> w(v.begin(), v.begin() + std::min<size_t>(v.size(), 32)); const double b = now(); check(g, w, -1, false, th, 1e300, [](u64) { return true; }); t += b - a + (now() - b) * v.size() / w.size(); } else t += now() - a; n++; } return n ? t / n * (z1 - z0) : 0; }
    template <class V> void add_group(V& g, u64 d, const Col& c) const { const u64 x = c.at(d) / q.per; if (x < g.size()) g[x]++; }
    void add_group(Tally& g, u64 d, const Col& c) const { g.add(c.at(d) / q.per); }
    // the k best events for a classifier from the lists over its best events (best.bin), in the order of the scores. most: seconds to spend. false: fewer than k found
    bool scored(Out& o, const Col& c, double most) const {
        const BestOf* x = C.tops ? C.tops->find(q.rank) : nullptr; if (!x) return false; const Grams& B = C.tops->g; const u32* ev = C.best.at(q.rank).data(); const bool any = q.f.k == Filt::ALL && !q.f.dead && !q.f.d0 && q.f.d1 >= n; o.plan = "best lists";
        if (q.all.empty() && q.none.empty() && !q.re && !q.fz) { std::vector<const Col*> use; if (!any) fields(q.f, use); for (u64 i = 0; i < x->o1 - x->o0 && o.top.size() < q.k; i++) { const u64 d = ev[i]; if (i + 32 < x->o1 - x->o0) for (const Col* y : use) __builtin_prefetch(y->p + (u64)ev[i + 32] * y->w); if (any || (d >= q.f.d0 && d < q.f.d1 && q.f.test(d))) { o.top.push_back(d); o.score.push_back(c.at(d)); } } return o.top.size() >= q.k || x->o1 - x->o0 == n; }
        Gate g = lists(&B); if (q.fz) g.fuzzy(*q.fz); if (!g.on || g.rx.never || (q.fz && !g.fz)) return false;
        for (auto& y : g.all) if (y.v.empty()) return false; const bool sure = false; const double end = now() + most; std::vector<Cand> v; Th t; Gate::Map m; o.top.clear(); o.score.clear();
        for (u64 z = x->z0; z < x->z1; z++) { if (now() > end) return false; const u64* S = B.starts + z * GW; memcpy(m.data(), S, sizeof m); if (!g.zone(z, m.data())) continue;
            v.clear(); u64 a = B.first[z] - x->o0; for (u32 w = 0; w < GW; w++) { for (u64 y = m[w]; y; y &= y - 1) { const int i = __builtin_ctzll(y); const u64 d = ev[a + __builtin_popcountll(S[w] & ((1ULL << i) - 1))]; if (any || (d >= q.f.d0 && d < q.f.d1 && q.f.test(d))) v.push_back({d, (u32)(64 * w + i)}); } a += __builtin_popcountll(S[w]); }
            check(g, v, -1, sure, t, 1e300, [&](u64 d) { o.top.push_back(d); o.score.push_back(c.at(d)); return o.top.size() < q.k; }); if (o.top.size() >= q.k) break; }
        return o.top.size() >= q.k || x->o1 - x->o0 == n; }
    // the events that meet the filter: from those in the order of a field, or by zones of 4096. false: more than `most` zones may have some
    bool filtered(std::vector<u32>& v, u64 most) const {
        v.clear(); const Filt* r = nullptr; if (q.f.k == Filt::RANGE) r = &q.f; if (q.f.k == Filt::AND) for (auto& x : q.f.sub) if (x.k == Filt::RANGE && !x.len && (!r || x.est < r->est)) r = &x;
        if (r && !r->len && r->est < 0.02) for (auto& [nm, y] : C.by) if (r->col == &C.c.at(nm)) { const Col& c = *r->col; const auto a = std::partition_point(y.begin(), y.end(), [&](u32 d) { return c.at(d) < r->lo; }), b = r->lo > r->hi ? a : std::partition_point(a, y.end(), [&](u32 d) { return c.at(d) <= r->hi; }); const bool only = r == &q.f && !q.f.dead; std::vector<const Col*> use; if (!only) fields(q.f, use); for (auto i = a; i < b; i++) { if (i + 32 < b) for (const Col* x : use) __builtin_prefetch(x->p + (u64)i[32] * x->w); if (*i >= q.f.d0 && *i < q.f.d1 && (only || q.f.test(*i))) v.push_back(*i); } return true; }
        std::vector<u32> z; for (u64 b = q.f.d0 / Cols::Z; b <= (q.f.d1 - 1) / Cols::Z; b++) if (q.f.zone_may(b)) { if (z.size() >= most) return false; z.push_back((u32)b); }
        const int U = z.size() < 500 ? 1 : q.T; std::vector<std::vector<u32>> part(U); const auto go = [&](size_t i, std::vector<u32>& o) { const u64 a = z[i] * Cols::Z; u64 m[64]; memset(m, 255, sizeof m); if (a + Cols::Z > n) for (u64 d = n; d < a + Cols::Z; d++) m[(d - a) >> 6] &= ~(1ULL << (d & 63)); if (!q.f.mask(z[i], m)) return; for (int w = 0; w < 64; w++) for (u64 x = m[w]; x; x &= x - 1) { const u64 d = a + 64 * w + __builtin_ctzll(x); if (d >= q.f.d0 && d < q.f.d1) o.push_back((u32)d); } };
        part.resize(4 * U); par(U, part.size(), [&](size_t p, int) { for (size_t i = z.size() * p / part.size(); i < z.size() * (p + 1) / part.size(); i++) go(i, part[p]); });  // in the order of the events
        for (auto& p : part) v.insert(v.end(), p.begin(), p.end()); return true; }
    // some events by their value of a number field, a part at a time from the highest: value << 32 | event
    struct Falling { std::vector<u32> p; std::vector<u8> v; std::vector<u64> w, o; u32 h[256] = {}; int top = 256; size_t at = 0; const bool bytes;
        Falling(const Col& c, std::vector<u32>&& e) : p(std::move(e)), bytes(c.w == 1) { const size_t m = p.size(); if (!bytes) { w.resize(m); for (size_t i = 0; i < m; i++) { if (i + 32 < m) __builtin_prefetch(c.p + (u64)p[i + 32] * c.w); w[i] = (u64)c.at(p[i]) << 32 | p[i]; } return; }
            v.resize(m); p.resize(m + 64); u8* const x = v.data(); const u32* const d = p.data(); const u8* const q = c.p; for (size_t i = 0; i < m; i++) { __builtin_prefetch(q + d[i + 48]); x[i] = q[d[i]]; } for (size_t i = 0; i < m; i++) h[x[i]]++; p.resize(m); }
        size_t size() const { return p.size(); }
        // about `want` more, those that `cut` leaves, sorted; false: none left
        template <class F> bool next(size_t want, F cut) { o.clear(); if (!bytes) { const size_t e = std::min(w.size(), at + want); if (at >= e) return false; if (e < w.size()) std::nth_element(w.begin() + at, w.begin() + e - 1, w.end(), std::greater<u64>()); o.assign(w.begin() + at, w.begin() + e); at = e; cut(o); std::sort(o.begin(), o.end(), std::greater<u64>()); return true; }
            int lo = top; size_t c = 0; while (lo > 0 && c < want) c += h[--lo]; if (!c) return false; const __m512i L = _mm512_set1_epi8((char)lo), H = _mm512_set1_epi8((char)(top - 1)); o.reserve(c); const size_t m = v.size();
            for (size_t i = 0; i < m; i += 64) { const __mmask64 in = m - i >= 64 ? ~0ULL : (1ULL << (m - i)) - 1; const __m512i x = _mm512_maskz_loadu_epi8(in, &v[i]); for (u64 y = _mm512_mask_cmple_epu8_mask(_mm512_mask_cmpge_epu8_mask(in, x, L), x, H); y; y &= y - 1) { const size_t j = i + __builtin_ctzll(y); o.push_back((u64)v[j] << 32 | p[j]); } }
            top = lo; cut(o); std::sort(o.begin(), o.end(), std::greater<u64>()); return true; } };
    // the k highest of these events that meet the conditions; skip: a clause known to hold, tested: the filter does. The text is read, for as long
    // as finding all events of another string would take; those are found then. false: that would take more than `most` seconds
    bool best_of(Out& o, Falling& f, int skip, bool tested, double most) const {
        struct Rest { const Strs* c; bool no; double cost = 0; std::vector<std::pair<u64, u64>> R; std::vector<Sets::Lazy> m; EvSet::P own; bool known = true; }; std::vector<Rest> w; const bool any = tested || (q.f.k == Filt::ALL && !q.f.dead); std::vector<Strs> no; for (auto& x : q.none) no.push_back({x});
        const auto add = [&](const Strs& c, bool no) { Rest x; x.c = &c; x.no = no; for (auto& y : c) { u64 lo, hi; if (y.empty()) { x.known = false; break; } if (no && y.find_first_of("\xff\xfa") != std::string::npos) continue; if (!rows(y, lo, hi)) continue; if (E->h) if (const StTop* m = E->stored(lo, hi)) { x.m.emplace_back(E->view(m->set), n); continue; } x.R.push_back({lo, hi}); x.cost += (hi - lo) * 6e-9 / std::min(q.T, 8); } if (!s.RT) x.cost *= 30; x.known &= s.RT || E->h; w.push_back(std::move(x)); };
        for (int i = 0; i < (int)q.all.size(); i++) if (i != skip && !(q.re && q.re_implies)) add(q.all[i], false); for (auto& x : no) add(x, true); std::sort(w.begin(), w.end(), [](const Rest& a, const Rest& b) { return a.cost < b.cost; }); size_t have = 0; while (have < w.size() && w[have].known && w[have].R.empty()) have++;
        const bool text = (q.re && skip != ROWS) || q.fz; Th t; Gate g; static const u64 far = getenv("ILOGS_PLAN") ? 0 : 16384; /* longer events are looked up in the lists before they are read */ if (have < w.size() || text) g = lists(); u64 last = ~0ULL; double t0 = now(); u32 tries = 0; const auto more = [&] { return have < w.size() || text; };
        const auto sets = [&](u64 d, size_t i0) { for (size_t i = i0; i < have; i++) { bool in = w[i].own && w[i].own->has(d); for (auto& m : w[i].m) in = in || m.has(d); if (in == w[i].no) return false; } return true; };
        size_t was = 0; const auto good = [&](u64 d) { if (!sets(d, was)) return false; if (!more()) return true; tries++;
            if (g.on && s.D[std::min(d + 1, n - 1)] - s.D[d] > far) { const u64 z = G->zone_of(d); const u32 u = Gate::start(G->starts + z * GW, d - G->first[z]); return g.event(z, u) && gate_ok(g, {d, u}, skip == ROWS ? ROWS : -1, false, t); } return text_ok(d, skip, t); };
        std::vector<const Col*> use; if (!any) fields(q.f, use); const std::vector<u64>& v = f.o; const auto cut = [&](std::vector<u64>& x) { was = have; if (any && !have) return; size_t m = 0; for (size_t i = 0; i < x.size(); i++) { if (i + 24 < x.size()) for (const Col* y : use) __builtin_prefetch(y->p + (x[i + 24] & 0xFFFFFFFF) * y->w); const u64 d = (u32)x[i]; x[m] = x[i]; m += (any || q.f.test(d)) && sets(d, 0); } x.resize(m); };  // before the sort
        for (size_t m = 2 * q.k + 32; o.top.size() < q.k && f.next(m, cut); m *= 4) { const size_t e = v.size();
            for (size_t i = 0; i < e && o.top.size() < q.k; i++) { if (v[i] == last) continue; last = v[i]; const u64 d = (u32)last; if (more()) { if (i + 12 < e) __builtin_prefetch(&s.D[(u32)v[i + 12]]); if (i + 4 < e && !s.text.z && !s.text.tc) { const u8* p = s.text.addr(s.D[(u32)v[i + 4]]); for (int l = 0; l < 6; l++) __builtin_prefetch(p + 64 * l); } }
                if (good(d)) { o.top.push_back(d); o.score.push_back(last >> 32); }
                if (tries >= 16 && have < w.size() && w[have].known) { tries = 0; if (now() - t0 > w[have].cost) { if (w[have].cost > most) { o.top.clear(); o.score.clear(); return false; } w[have].own = EvSet::get(n); Sets::fill(s, w[have].R, *w[have].own, q.T); have++; t0 = now(); } } } }
        return true; }
    // the same from the rows of the driving clause, all of them
    bool scored_rows(Out& o, const Col& c, double most) const {
        const std::vector<std::pair<u64, u64>> R = ranges(); std::vector<u32> p, x; u64 rows = 0; for (auto& y : R) rows += y.second - y.first; o.plan = "rank rare"; const int U = rows > 100000 ? q.T : 1; if (R.size() == 1) s.docs_of(R[0].first, R[0].second, p, U); else for (auto& y : R) { s.docs_of(y.first, y.second, x, U); p.insert(p.end(), x.begin(), x.end()); }
        size_t m = 0; u32 last = ~0u; const u32 a = (u32)q.f.d0, b = (u32)std::min<u64>(q.f.d1, ~0u); for (size_t i = 0; i < p.size(); i++) { const u32 d = p[i]; p[m] = d; m += (d != last) & (d >= a) & (d < b); last = d; } p.resize(m); Falling f(c, std::move(p)); return best_of(o, f, drv, false, most); }
    // or from the events that meet the filter
    bool scored_filter(Out& o, const Col& c, u64 zones, double most) const {
        std::vector<u32> p; if (!filtered(p, zones)) return false; o.plan = "rank fields"; Falling f(c, std::move(p)); return best_of(o, f, -1, true, most); }
    // the k events with the highest value of a number field (newest first among equals) that meet all conditions: 4096 events at a time, highest maximum first
    void ranked(Out& o) {
        const Col& c = C.c.at(q.rank); const auto& z = C.zone.at(q.rank); std::vector<std::pair<u64, u64>> ord; if (q.f.d1 <= q.f.d0) { o.docs = 0; return; }
        // by cost: the best events in the order of their scores, through their own lists; all rows of the driving clause; all events that meet the filter; below: the lists of all events
        static const int force = getenv("ILOGS_PLAN") ? atoi(getenv("ILOGS_PLAN")) : 0; const double share = std::max(1e-12, std::min(q.f.est, (double)(q.f.d1 - q.f.d0) / n)), need = q.k / std::max(1e-12, std::min<double>(drv >= 0 ? total : n, n) * share) * n;  // need: how many of the best events to look at until k are found, when scores and conditions have nothing to do with each other
        const int U = std::min(q.T, 8); const double tests = q.f.k == Filt::ALL ? 0 : 1.5e-8 * std::min<double>(total, q.k / std::max(1e-12, q.f.est)); double tr = drv < 0 ? 1e300 : total * (s.RT ? 8e-9 : 7e-7) / (total > 100000 ? U : 1) + tests, tl = (q.f.d1 - q.f.d0) * 3e-10 / U, tf = q.f.k == Filt::ALL ? 1e300 : share * n * 1e-8 + (q.f.k == Filt::RANGE && !q.f.len ? 0 : 4e-7 * std::min<double>(C.n / Cols::Z, share * n) / U) + (drv < 0 ? 0 : std::min(1e-6 * q.k * n / std::max<u64>(1, total), 6e-9 * total)); const auto bl = C.best.find(q.rank); const bool own = bl != C.best.end() && C.tops && !C.tops->of.empty();
        const auto wipe = [&] { o.top.clear(); o.score.clear(); }; if (own && (force ? force == 1 : need < 2 * bl->second.size() && need * (drv < 0 ? 1e-8 : 2e-9) < std::min(tr, tf))) { if (scored(o, c, force ? 1e300 : std::max(std::min(tr, tf), 5e-5))) return; wipe(); }
        if (q.rx && tr > 1e-3) { rx_drive(20000); if (drv == ROWS) { if (!total) { o.docs = 0; return; } tr = total * (s.RT ? 8e-9 : 7e-7) / (total > 100000 ? U : 1); } }  // all matches of the expression
        if (force ? force == 2 && q.f.k != Filt::ALL : tf < std::min(tr, tl)) { if (scored_filter(o, c, force ? ~0ULL : (u64)(std::min(tr, tl) / 4e-7) + 64, force ? 1e300 : tl)) return; wipe(); }
        if (drv >= 0 && (force ? force < 3 : tr < tl)) { if (scored_rows(o, c, force ? 1e300 : tl)) return; wipe(); }
        Gate gate = this->lists(); if (gate.rx.never) { o.docs = 0; return; }
        const bool lists = gate.on && (total > 4000 || drv < 0 || force);
        if (!lists && C.best.count(q.rank)) {  // the highest scores of all events, while matches are frequent enough among them
            const std::vector<u32>& B = C.best.at(q.rank); const bool words = !q.all.empty() || !q.none.empty() || q.re || q.fz; const double t1 = now() + (words ? 1e-2 : 1); if (drv < 0 || total > 20 * q.k * (n / C.most() + 1) / 10) {
                Th t; size_t i = 0; for (; i < B.size() && o.top.size() < q.k; i++) { if (words && i % 16 == 15 && now() > t1) break; if (i + 8 < B.size()) __builtin_prefetch(&s.D[B[i + 8]]); if (ok(B[i], -1, t)) { o.top.push_back(B[i]); o.score.push_back(c.at(B[i])); } }
                o.plan = "best"; if (o.top.size() >= q.k || (i == B.size() && i == n)) return; o.top.clear(); o.score.clear(); } }
        const double ex = (!force || exact_only()) && !(drv < 0 && q.none.empty()) && !(drv >= 0 && total <= 200000 && !lists) ? exact_cost(q.T) : 1e300; const auto exact = [&] {  // the highest scores of the exact set of matches
            typedef std::pair<u64, u64> P; std::vector<std::vector<P>> own(std::max(1, q.T)); std::atomic<u64> bar{0}; const auto worse = std::greater<P>(); const auto take = [&](u64 b, const u64* m, int who) { auto& h = own[who]; const u64 lim = bar.load(std::memory_order_relaxed); if (z[b].second < lim) return;
                for (int i = 0; i < 64; i++) for (u64 x = m[i]; x; x &= x - 1) { const u64 d = b * Cols::Z + 64 * i + __builtin_ctzll(x), v = c.at(d); if (v < lim) continue; const P y{v, d}; if (h.size() < q.k) { h.push_back(y); std::push_heap(h.begin(), h.end(), worse); } else if (y > h.front()) { std::pop_heap(h.begin(), h.end(), worse); h.back() = y; std::push_heap(h.begin(), h.end(), worse); } }
                if (h.size() >= q.k) { u64 b = bar.load(); while (h.front().first > b && !bar.compare_exchange_weak(b, h.front().first)) {} } };
            Query r = q; r.k = 0; r.rank.clear(); r.count = true; Out x; Runner(s, C, r, G, E).by_sets(x, nullptr, 0, nullptr, [&](EvSet& a, std::string&) { zones(&a, false, q.T, take); }); std::vector<P> best; for (auto& h : own) best.insert(best.end(), h.begin(), h.end()); std::sort(best.rbegin(), best.rend()); if (best.size() > q.k) best.resize(q.k); for (auto& x : best) { o.top.push_back(x.second); o.score.push_back(x.first); } o.plan = "rank exact" + x.plan; }; if (ex < 1e299 && (!lists || ex == 0)) { exact(); return; }
        if (lists) {  // the lists: the highest score of a candidate in every zone, then the zones from the highest
            typedef std::pair<u64, u64> P; const u64 z0 = G->zone_of(q.f.d0), z1 = G->zone_of(q.f.d1 - 1); std::vector<std::pair<u32, u32>> ord(z1 - z0 + 1); std::vector<P> best; std::atomic<size_t> nx{0}; std::atomic<u64> bar{0}; const int T = q.T; const bool sure = gate.sure(); o.plan = "rank lists"; const double late = now() + 1e-3 + 2 * ex; std::atomic<bool> cut{false};  // late: few of the candidates match, so the exact set takes less
            std::atomic<u64> zx{z0}; parallel(threads_for((z1 - z0 + 1) * 1e-6, T), [&](int) { Gate g = gate; std::vector<Cand> v; for (u64 a; (a = zx.fetch_add(16)) <= z1;) for (u64 z = a; z <= std::min(z1, a + 15); z++) { u32 m = 0; if (cands(g, z, 0, n, v)) for (auto& x : v) m = std::max(m, c.at(x.d) + 1); ord[z - z0] = {m, (u32)z}; } });
            std::sort(ord.rbegin(), ord.rend()); while (!ord.empty() && !ord.back().first) ord.pop_back(); std::mutex mu; parallel((int)std::min<size_t>(T, ord.size()), [&](int) { Gate g = gate; std::vector<Cand> v; Th t; std::vector<P> h; std::vector<std::pair<u64, size_t>> w;
              for (size_t i; (i = nx++) < ord.size();) { if (!ord[i].first || ord[i].first - 1 < bar.load() || cut) break; if (now() > late) { cut = true; break; } cands(g, ord[i].second, 0, n, v); w.clear(); const u64 b0 = bar.load(); for (size_t j = 0; j < v.size(); j++) if (c.at(v[j].d) >= b0) w.push_back({(u64)c.at(v[j].d) << 32 | v[j].d, j}); std::sort(w.rbegin(), w.rend());
                  for (auto& x : w) { const P y{x.first >> 32, v[x.second].d}; if (y.first < bar.load() || (h.size() >= q.k && y < h.back())) break; if (now() > late) { cut = true; break; } if (!gate_ok(g, v[x.second], -1, sure, t)) continue; h.insert(std::upper_bound(h.begin(), h.end(), y, std::greater<P>()), y); if (h.size() > q.k) h.pop_back(); if (h.size() == q.k) { u64 b = bar.load(); while (h.back().first > b && !bar.compare_exchange_weak(b, h.back().first)) {} } } }
              std::lock_guard<std::mutex> l(mu); best.insert(best.end(), h.begin(), h.end()); });
            if (cut) { exact(); return; } std::sort(best.rbegin(), best.rend()); if (best.size() > q.k) best.resize(q.k); for (auto& x : best) { o.top.push_back(x.second); o.score.push_back(x.first); } return;
        }
        std::vector<u64> cand; bool have = false; if (drv >= 0 && total <= 200000) { cand = locate_docs(); have = true; }  // few matches: only those
        typedef std::pair<u64, u64> P; std::vector<P> best; auto worse = std::greater<P>(); const auto put = [&](std::vector<P>& h, P x) { if (h.size() < q.k) { h.push_back(x); std::push_heap(h.begin(), h.end(), worse); } else if (x > h.front()) { std::pop_heap(h.begin(), h.end(), worse); h.back() = x; std::push_heap(h.begin(), h.end(), worse); } };
        if (have) { Th t; std::vector<P> v; for (u64 d : cand) if (d >= q.f.d0 && d < q.f.d1) v.push_back({c.at(d), d}); std::sort(v.rbegin(), v.rend()); for (auto& x : v) { if (best.size() >= q.k) break; if (ok(x.second, drv, t)) best.push_back(x); } o.plan = "rank rare"; }
        else {
            for (u64 b = q.f.d0 / 4096; b <= (q.f.d1 - 1) / 4096; b++) if (q.f.zone_may(b)) ord.push_back({z[b].second, b}); std::sort(ord.rbegin(), ord.rend()); o.plan = "rank zones"; std::atomic<size_t> nx{0}; std::atomic<u64> bar{0}; const int T = q.T; std::mutex mu;
            parallel((int)std::min<size_t>(T, ord.size()), [&](int) { Th t; std::vector<P> h, v; for (size_t i; (i = nx++) < ord.size();) { const u64 lim = bar.load(); if (ord[i].first < lim) break; v.clear(); for (u64 d = std::max(q.f.d0, ord[i].second * 4096); d < std::min(q.f.d1, ord[i].second * 4096 + 4096); d++) { const u64 x = c.at(d); if (x >= lim && q.f.test(d)) v.push_back({x, d}); }
                  std::sort(v.rbegin(), v.rend()); for (auto& x : v) { if (h.size() >= q.k && x < h.front()) break; if (text_ok(x.second, -1, t)) put(h, x); }
                  if (h.size() >= q.k) { u64 b = bar.load(); while (h.front().first > b && !bar.compare_exchange_weak(b, h.front().first)) {} } }
              std::lock_guard<std::mutex> l(mu); for (auto& x : h) put(best, x); });
        }
        std::sort(best.rbegin(), best.rend()); for (auto& x : best) { o.top.push_back(x.second); o.score.push_back(x.first); }
    }
    // newest events with a string within some typos of q.fz (q.all: without its pieces), through the lists only. false: not enough of them in the time given; from: where to go on
    bool typos_first(Out& o, u64& from, double budget) const { if (!G || !G->h || q.f.d1 <= q.f.d0) return false; Gate g(s, *G, q.all, q.none); g.fuzzy(*q.fz); if (!g.fz) return false; const double e = now() + budget; return gated(g, from, o.top, 1, budget / 8) || gated(g, from, o.top, q.T, e - now()); }
    // ---- exact counts from the sets of events (sets.hpp) and the numbers per class (counts.hpp)
    static void fields(const Filt& f, std::vector<const Col*>& o) { if (f.col) o.push_back(f.col); for (auto& s : f.sub) fields(s, o); }
    // a condition on the text: one of the strings x, or none of them (no). v: the stored sets of some, R: the rows of the others, s: their events once they are read
    struct Op { bool no = false; Strs x; std::vector<Sets::View> v; std::vector<std::pair<u64, u64>> R; EvSet::P s; double cost = 0; const u8* list = nullptr; bool ready() const { return R.empty() || s; } bool may(u64 z) const { if (s && s->z[z]) return true; for (auto& y : v) if (y.count(z)) return true; return false; } };
    typedef std::vector<long long> Nums;  // number of events, then per value of the field that is counted
    // f(zone, bits, thread) for the zones of a, or without it for all, where the filter leaves events (filter: it is applied to a)
    template <class F> void zones(EvSet* a, bool filter, int T, F f, const Col* gc = nullptr) const {
        std::vector<const Col*> use; if (a) { if (filter) fields(q.f, use); if (gc) use.push_back(gc); }  // fetched ahead for the events of a
        std::vector<u32> v; if (q.f.d1 <= q.f.d0 && filter) { if (a) a->clear(); return; } const u64 z0 = filter ? q.f.d0 / Cols::Z : 0, z1 = filter ? (q.f.d1 - 1) / Cols::Z : (n - 1) / Cols::Z; const bool test = filter && (q.f.k != Filt::ALL || q.f.dead);
        if (a) { for (u64 b = 0; b < a->zones(); b++) if (a->z[b]) v.push_back((u32)b); } else for (u64 b = z0; b <= z1; b++) if (!test || q.f.zone_may(b)) v.push_back((u32)b);
        par(v.size() < 512 ? 1 : T, (v.size() + 63) / 64, [&](size_t job, int who) { for (size_t i = job * 64; i < std::min(v.size(), job * 64 + 64); i++) { if (a && i + 6 < v.size()) { const u64 p = v[i + 6], *m = &a->w[p * 64]; if (!use.empty()) for (u64 y = nonzero(m); y; y &= y - 1) { const u64 d = p * Cols::Z + 64 * __builtin_ctzll(y); const int j = __builtin_ctzll(m[__builtin_ctzll(y)]); for (const Col* c : use) __builtin_prefetch(c->p + (d + j) * c->w); } else __builtin_prefetch(m); }
            const u64 b = v[i]; u64 own[64]; u64* m = own; if (a) m = &a->w[b * 64]; else memset(own, 255, sizeof own); bool any = b >= z0 && b <= z1;
            if (any && filter && (b == z0 || b == z1)) for (u64 j = 0; j < 64; j++) { const u64 d = b * Cols::Z + 64 * j; if (d + 64 <= q.f.d0 || d >= q.f.d1) m[j] = 0; else { if (d < q.f.d0) m[j] &= ~0ULL << (q.f.d0 - d); if (d + 64 > q.f.d1) m[j] &= ~0ULL >> (d + 64 - q.f.d1); } }
            if (any && test) any = nonzero(m) && q.f.mask(b, m); if (!any) { if (a) { memset(m, 0, 512); a->z[b] = 0; } continue; } f(b, m, who); } }); }
    // The events that meet all conditions of those that are ready and the filter, zone by zone: they go into a (if it has zones, only those of them), are counted, and with g counted per value of gc. last: a is not needed later
    u64 zones(const std::vector<Op*>& ops, EvSet::P& a, bool filter, bool last, const Col* gc, std::vector<Nums>* g) const {
        const Filt& f = q.f; const u64 z0 = filter ? f.d0 / Cols::Z : 0, z1 = filter ? (f.d1 - 1) / Cols::Z : (n - 1) / Cols::Z; const bool test = filter && (f.k != Filt::ALL || f.dead), old = (bool)a; std::vector<u32> v; if (f.d1 <= f.d0) return 0; std::vector<const Op*> yes, no; size_t views = 0; for (auto* o : ops) { (o->no ? no : yes).push_back(o); views += o->v.size(); }
        const EvSet* in = old ? a.get() : nullptr; for (auto* o : yes) if (!in && o->v.empty()) in = o->s.get(); const auto put = [&](u64 b) { if (test && !f.zone_may(b)) return; for (auto* o : yes) if (!o->may(b)) return; v.push_back((u32)b); };
        if (in) { for (u64 b = z0; b <= z1; b++) if (in->z[b]) put(b); } else for (u64 b = z0; b <= z1; b++) put(b); if (old) { u64 k = 0; std::vector<u32> out; for (u64 b = 0; b < a->zones(); b++) if (a->z[b]) { while (k < v.size() && v[k] < b) k++; if (k >= v.size() || v[k] != b) { memset(&a->w[b * 64], 0, 512); a->z[b] = 0; } } }
        const Slots S = g ? slots(*gc) : Slots(); if (S.shared) (*g)[0].assign(g->back().size(), 0); if (!old && !last) a = EvSet::get(n); const bool plain = !old && last && !g && no.empty() && yes.size() == 1 && yes[0]->v.size() == 1 && !yes[0]->s; std::vector<const Col*> use; if (in) { if (test) fields(f, use); if (g && (!S.l || (S.time && S.per % Runs::HOUR))) use.push_back(gc); } std::atomic<u64> left{0}; constexpr size_t AHEAD = 4, JOB = 64;
        par(v.size() * (views + 1) < 512 ? 1 : q.T, (v.size() + JOB - 1) / JOB, [&](size_t job, int who) { static thread_local std::vector<Sets::View::At> ring; if (ring.size() < views * 8) ring.resize(views * 8); u64 sum = 0; const size_t e = std::min(v.size(), job * JOB + JOB); 
            const auto look = [&](size_t i) { if (i >= e) return; const u64 b = v[i]; if (plain && (!filter || (f.zone_all(b) && b * Cols::Z >= f.d0 && b * Cols::Z + Cols::Z <= f.d1))) return; Sets::View::At* at = &ring[(i & 7) * views]; for (auto* o : ops) { for (auto& y : o->v) y.find(b, *at++); if (o->s && o->s.get() != in) __builtin_prefetch(&o->s->w[b * 64]); }
                if (in) { const u64* m = &in->w[b * 64]; if (use.empty()) __builtin_prefetch(m); else for (u64 y = nonzero(m); y; y &= y - 1) { const u64 d = b * Cols::Z + 64 * __builtin_ctzll(y); const int j = __builtin_ctzll(m[__builtin_ctzll(y)]); for (const Col* c : use) __builtin_prefetch(c->p + (d + j) * c->w); } } };
            for (size_t i = job * JOB; i < std::min(e, job * JOB + AHEAD); i++) look(i);
            for (size_t i = job * JOB; i < e; i++) { look(i + AHEAD); const u64 b = v[i], lo = b * Cols::Z; if (plain && (!filter || (f.zone_all(b) && lo >= f.d0 && lo + Cols::Z <= f.d1))) { sum += yes[0]->v[0].count(b); continue; }
                alignas(64) u64 own[64], t[64], u[64]; u64* m = own; bool any = true, full = !old; if (old) { m = &a->w[b * 64]; } const Sets::View::At* at = &ring[(i & 7) * views];
                for (auto* o : ops) { if (!any) break; u64* w = full && !o->no ? m : t; bool have = false; for (auto& y : o->v) { const auto& p = *at++; if (!p.n) continue; if (!have) { y.get(p, b, w); have = true; } else { y.get(p, b, u); for (int j = 0; j < 64; j++) w[j] |= u[j]; } } if (o->s && o->s->z[b]) { const u64* x = &o->s->w[b * 64]; if (!have) { memcpy(w, x, 512); have = true; } else for (int j = 0; j < 64; j++) w[j] |= x[j]; }
                    if (o->no) { if (!have) continue; if (full) { every(b, m); full = false; } for (int j = 0; j < 64; j++) m[j] &= ~t[j]; } else if (!have) { any = false; break; } else if (full) { full = false; continue; } else for (int j = 0; j < 64; j++) m[j] &= t[j]; any = nonzero(m); }
                if (any && full) every(b, m); if (any && filter && (b == z0 || b == z1)) for (u64 j = 0; j < 64; j++) { const u64 d = lo + 64 * j; if (d + 64 <= f.d0 || d >= f.d1) m[j] = 0; else { if (d < f.d0) m[j] &= ~0ULL << (f.d0 - d); if (d + 64 > f.d1) m[j] &= ~0ULL >> (d + 64 - f.d1); } }
                if (any && test && !f.zone_all(b)) any = f.mask(b, m); const u32 k = any ? ones(m) : 0; if (old) { if (!k) { memset(m, 0, 512); a->z[b] = 0; } } else if (!last && k) { memcpy(&a->w[b * 64], m, 512); a->z[b] = 1; } if (!k) continue; sum += k; if (g) { Nums& h = (*g)[S.shared ? 0 : who]; if (h.empty()) h.assign(g->back().size(), 0); add_groups(h, b, m, *gc, S); } }
            left.fetch_add(sum, std::memory_order_relaxed); }); return left; }
    void every(u64 b, u64* m) const { memset(m, 255, 512); if (b * 4096 + 4096 > n) for (u64 i = 0; i < 64; i++) { const u64 d = b * 4096 + 64 * i; m[i] = d + 64 <= n ? ~0ULL : d >= n ? 0 : ~0ULL >> (64 - (n & 63)); } }  // all events of a zone
    // Places of the values in the numbers per group. Times (a list of hours): 0 comes first, then from the least on
    struct Slots { const Runs::List* l = nullptr; bool time = false, shared = false; u64 per = 1, lo = 0; u64 at(u64 x) const { return !time ? x / per : x ? x / per - lo + 1 : 0; } u64 value(u64 i) const { return !time ? i : i ? i - 1 + lo : 0; } };
    Slots slots(const Col& c) const { Slots s; s.per = q.per; s.l = C.runs ? C.runs->list(c) : nullptr; if (s.l && c.values.empty()) { s.time = true; s.lo = s.l->lo / q.per; } s.shared = s.l && !s.time && q.T > 1; return s; }
    // events of a zone per value of a field
    void add_groups(Nums& g, u64 b, const u64* m, const Col& c, const Slots& S) const {
        const u64 a = b * Cols::Z; if (S.l) { const Runs::List& l = *S.l; const u32 k = Runs::stretches(l, b); const auto all = [&](auto f) { for (u64 y = nonzero(m); y; y &= y - 1) { const int i = __builtin_ctzll(y); for (u64 x = m[i]; x; x &= x - 1) f(c.at(a + 64 * i + __builtin_ctzll(x))); } }; const bool few = k >= 32 && k >= 4 * ones(m);  // few events in many stretches
            if (!S.time) { const auto put = [&](u64 v, u64 e) { if (S.shared) __atomic_fetch_add(&g[v], (long long)e, __ATOMIC_RELAXED); else g[v] += e; }; if (few || S.per != 1) all([&](u64 v) { put(v / S.per, 1); }); else Runs::each(l, b, m, put); return; }
            u64 t[64], none = 0; for (int i = 0; i < 64; i++) { t[i] = m[i] & (b * 64 + i < l.some.size() ? l.some[b * 64 + i] : 0); none += __builtin_popcountll(m[i] ^ t[i]); } g[0] += none; if (few || S.per % Runs::HOUR) { u64 at = 0, from = 1, k = 0; const u32* p = (const u32*)c.p + a;  // neighbors mostly are of the same group
                for (int i = 0; i < 64; i++) for (u64 x = t[i]; x; x &= x - 1) { const u64 v = p[64 * i + __builtin_ctzll(x)]; if (v - from >= S.per || !k) { g[at] += k; k = 0; at = S.at(v); from = v / S.per * S.per; } k++; } g[at] += k; return; }
            const u64 per = S.per / Runs::HOUR; Runs::each(l, b, t, [&](u32 v, u64 e) { g[v / per - S.lo + 1] += e; }); return; }
        if (c.values.empty() && q.per >> 32 == 0) { const auto& z = C.zone.at(q.group)[b]; const u32 per = (u32)q.per; if (z.first / per == z.second / per) { g[z.first / per] += ones(m); return; } for (int i = 0; i < 64; i++) for (u64 x = m[i]; x; x &= x - 1) g[c.at(a + 64 * i + __builtin_ctzll(x)) / per]++; return; }
        if (q.per != 1 || c.w > 2) { for (u64 y = nonzero(m); y; y &= y - 1) { const int i = __builtin_ctzll(y); for (u64 x = m[i]; x; x &= x - 1) add_group(g, a + 64 * i + __builtin_ctzll(x), c); } return; }
        const u64 some = nonzero(m); u32 left = ones(m); if (left <= 200) { for (u64 y = some; y; y &= y - 1) { const int i = __builtin_ctzll(y); for (u64 x = m[i]; x; x &= x - 1) g[c.at(a + 64 * i + __builtin_ctzll(x))]++; } return; }
        u64 r[64]; memcpy(r, m, sizeof r); int at = 0; const u64 lim = std::min<u64>(Cols::Z, n - a);
        while (left > 200 && lim == Cols::Z) { while (!r[at]) at++; const u32 v = c.at(a + 64 * at + __builtin_ctzll(r[at])); u32 k = 0;  // one value at a time while many events are left
            for (int i = at; i < 64; i++) { if (!r[i]) continue; const u8* p = c.p + (a + 64 * i) * c.w; const u64 y = r[i] & (c.w == 1 ? _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p), _mm512_set1_epi8((char)v)) : (u64)_mm512_cmpeq_epi16_mask(_mm512_loadu_si512(p), _mm512_set1_epi16((short)v)) | (u64)_mm512_cmpeq_epi16_mask(_mm512_loadu_si512(p + 64), _mm512_set1_epi16((short)v)) << 32); k += __builtin_popcountll(y); r[i] ^= y; } g[v] += k; left -= k; if (k < 40) break; }
        for (int i = at; i < 64; i++) for (u64 x = r[i]; x; x &= x - 1) g[c.at(a + 64 * i + __builtin_ctzll(x))]++; }
    // number of events that pass a test of one field, or its opposite, from the numbers per value; deleted ones included
    bool known(const Filt& f, u64& c) const { if (f.k == Filt::NOT) { if (!known(f.sub[0], c)) return false; c = n - c; return true; } if (f.k == Filt::ALL) { c = n; return true; } if (f.k != Filt::SET || f.col->count.empty()) return false;
        c = 0; for (u32 x : f.codes) c += f.col->count[x]; u32 last = ~0u; for (u32 d : f.also) { if (d != last && !f.lut[f.col->at(d)]) c++; last = d; } return true; }
    Op op(bool no, const Strs& x) const {  // strings that hold another one of them are left out
        Op o; o.no = no; for (size_t i = 0; i < x.size(); i++) { bool in = false; if (x.size() <= 64) for (size_t j = 0; j < x.size() && !in; j++) in = j != i && (x[j].size() < x[i].size() || (j < i && x[j] == x[i])) && x[i].find(x[j]) != std::string::npos; if (in) continue; u64 lo, hi; if (!rows(x[i], lo, hi)) continue; o.x.push_back(x[i]); o.cost += E->cost(lo, hi, (bool)s.RT); if (const StTop* t = E->stored(lo, hi)) o.v.push_back(E->view(t->set)); else o.R.push_back({lo, hi}); }
        if (o.x.size() == 1 && C.counts && C.counts->h) { u64 c, p; o.list = C.counts->list(s.ht_find((const u8*)o.x[0].data(), o.x[0].size(), c, p), s.HS); } return o; }
    // given: only of these events, which pass the filter
    // events that meet all conditions and the filter: their number and those per value of gc. keep: also the events. force: tests (ILOGS_PLAN)
    Nums meet(std::vector<Op>& ops, const Col* gc, u64 gn, int force, std::string& plan, EvSet::P* keep = nullptr, EvSet::P given = nullptr) const {
        Nums o(gn + 1, 0); std::vector<Op*> now_, wait; const Filt& f = q.f; for (auto& x : ops) { if (x.x.empty()) { if (x.no) continue; return o; } (x.ready() ? now_ : wait).push_back(&x); } static const bool trace = getenv("ILOGS_TRACE"); double tr = trace ? now() : 0; const auto TR = [&](const char* w, u64 x) { if (trace) { const double y = now(); fprintf(stderr, "%s %.3f ms (%lu), ", w, (y - tr) * 1e3, x); tr = now(); } };
        const auto better = [](const Op* a, const Op* b) { return a->no != b->no ? a->no < b->no : a->cost < b->cost; }; std::sort(wait.begin(), wait.end(), better); std::sort(now_.begin(), now_.end(), better); if (f.d1 <= f.d0) return o; plan += "|sets"; std::vector<Nums> g; if (gc) { g.resize(q.T + 1); g.back().assign(gn, 0); }
        const auto fill = [&](Op* x, const EvSet* only) { x->s = EvSet::get(n); E->fill(s, x->R, *x->s, q.T, f.d0, f.d1, only); if (trace) { u64 r = 0, top = 0; for (auto& y : x->R) { r += y.second - y.first; top = std::max(top, y.second - y.first); } fprintf(stderr, "[rows %lu largest %lu len %zu list %d] ", r, top, x->x[0].size(), x->list != nullptr); } TR("rows", x->R.size()); now_.push_back(x); wait.erase(std::find(wait.begin(), wait.end(), x)); std::sort(now_.begin(), now_.end(), better); }; const auto reading = [&](double k, double bytes) { return k * (bytes > 8000 && G && G->h ? 2e-6 : 5e-7 + 1e-10 * bytes); };
        if (!given && !wait.empty() && !wait[0]->no && force != 6) { const double few = std::min<double>(f.est * n, (double)(f.d1 - f.d0)), bytes = (double)((f.d1 < n ? s.D[f.d1] : s.h.n) - s.D[f.d0]) / (f.d1 - f.d0); if (now_.empty() || now_[0]->no ? force || reading(few, bytes) + 1e-6 > wait[0]->cost : wait[0]->cost < now_[0]->cost) fill(wait[0], nullptr); }  // else the filter leaves few events: from those
        if (!given && !force && wait.size() == 1 && now_.size() == 1 && !now_[0]->no) { double k = 0; for (auto& y : now_[0]->v) k = std::max<double>(k, y.docs); for (auto& y : now_[0]->R) k = std::max(k, (y.second - y.first) / 4.0); if (reading(k * std::min(1.0, 2 * f.est), 1000) > 2 * wait[0]->cost) fill(wait[0], now_[0]->v.empty() ? now_[0]->s.get() : nullptr); }  // too many events to read them: both at once
        EvSet::P a = std::move(given); bool filter = !a; u64 left; for (;;) { const bool last = wait.empty() && !keep; left = zones(now_, a, filter, last, gc, wait.empty() && gc ? &g : nullptr); TR("zones", left); filter = false; now_.clear(); if (wait.empty() || !left) break;
            // what is left of the events is read when that takes less time than the events of the next string
            double len = 0; u64 seen = 0; const u64 Z = a->zones(), step = std::max<u64>(1, Z / 64); for (u64 b0 = 0; b0 < Z; b0 += step) for (u64 b = b0; b < std::min(Z, b0 + step); b++) if (a->z[b]) { int j = 0; while (!a->w[b * 64 + j]) j++; const u64 d = b * 4096 + 64 * j + __builtin_ctzll(a->w[b * 64 + j]); len += (double)((d + 1 < n ? s.D[d + 1] : s.h.n) - s.D[d]); seen++; break; }
            len /= std::max<u64>(1, seen); if (force == 3 || force == 6 || (!force && reading((double)left, len) > wait[0]->cost)) { fill(wait[0], a.get()); continue; } read(*a, wait, force == 5 || (!force && len > 8000), plan); TR("text", left); wait.clear(); }
        o[0] = left; if (gc) for (size_t i = 0; i < g.size() - 1; i++) for (size_t j = 0; j < g[i].size(); j++) o[j + 1] += g[i][j]; if (keep) *keep = std::move(a); return o; }
    // keeps the events of a that meet the conditions, from their text. parts: only the parts of them that may hold the strings
    void read(EvSet& a, const std::vector<Op*>& ops, bool parts, std::string& plan) const {
        std::vector<u32> d; for (u64 b = 0; b < a.zones(); b++) if (a.z[b]) for (u64 y = nonzero(&a.w[b * 64]); y; y &= y - 1) { const u64 j = b * 64 + __builtin_ctzll(y); for (u64 x = a.w[j]; x; x &= x - 1) d.push_back((u32)(j * 64 + __builtin_ctzll(x))); } const int U = d.size() < 32 ? 1 : q.T; Query rest; for (auto* x : ops) { if (!x->no) rest.all.push_back(x->x); else for (auto& y : x->x) { rest.none.push_back(y); parts &= y.find_first_of("\xff\xfa") == std::string::npos; } } rest.f.finish(n);
        if (parts && G && G->h) { const Runner r(s, C, rest, G); const Gate gate(s, *G, rest.all, rest.none); if (gate.on || rest.all.empty()) { std::vector<u32> zs; for (u32 x : d) if (zs.empty() || x >= G->first[zs.back() + 1]) zs.push_back((u32)G->zone_of(x)); std::vector<std::vector<u32>> good(zs.size()); const u64* bits = a.w.data(); const bool sure = gate.sure();
                struct Own { std::unique_ptr<Gate> g; Th t; std::vector<Cand> c; }; std::vector<Own> own(U); par(U, zs.size(), [&](size_t j, int who) { Own& w = own[who]; if (!w.g) w.g.reset(new Gate(gate)); if (r.cands(*w.g, zs[j], 0, n, w.c, bits)) r.check(*w.g, w.c, -1, sure, w.t, 1e300, [&](u64 x) { good[j].push_back((u32)x); return true; }); }); a.clear(); for (auto& y : good) for (u32 x : y) a.add(x); plan += "+parts"; return; } }
        struct Test { bool no; std::vector<Needle> x; }; std::vector<Test> ts; for (auto* x : ops) { ts.push_back({x->no, {}}); for (auto& y : x->x) ts.back().x.push_back(needle(y)); } std::vector<u8> bad(d.size()); std::vector<Th> ths(U);
        par(U, (d.size() + 15) / 16, [&](size_t i, int who) { for (size_t j = i * 16; j < std::min(d.size(), i * 16 + 16); j++) { if (j + 16 < d.size()) __builtin_prefetch(&s.D[d[j + 16]]); if (j + 6 < d.size() && !s.text.z && !s.text.tc) { const u64 p = s.D[d[j + 6]] + 1; const auto& B = s.text.base; const size_t y = std::upper_bound(B.begin(), B.end(), p) - B.begin() - 1; if (p + 640 <= B[y + 1]) for (int l = 0; l < 10; l++) __builtin_prefetch(s.text.addr(p) + 64 * l); }
            u64 len; const u8* p = text(d[j], len, ths[who]); for (auto& t : ts) { bool any = false; for (auto& x : t.x) if (has(p, len, x)) { any = true; break; } if (any == t.no) { bad[j] = 1; break; } } } });
        for (size_t j = 0; j < d.size(); j++) if (bad[j]) a.w[d[j] >> 6] &= ~(1ULL << (d[j] & 63)); plan += "+read"; }
    // the same from the numbers per class, for a filter on their fields: of all events (x: null) or those with a string; deleted ones do not count
    struct ByClass { std::vector<u8> ok; std::vector<u32> of; }; bool by_class(const Col* gc, ByClass& k) const { const Counts* N = C.counts.get(); if (!N || !N->h || !Counts::about(q.f, C) || (gc && (q.per != 1 || Counts::field(q.group) < 0)) || (q.f.dead && q.f.dead->list.size() > 2000)) return false;
        Filt f = q.f; f.dead = nullptr; N->test(f, C, k.ok); if (gc) { const int i = Counts::field(q.group); for (u32 c = 0; c < k.ok.size(); c++) k.of.push_back(N->cl[c].code[i]); } return true; }
    void add_class(const ByClass& k, const Op* x, long long sign, const Col* gc, Nums& o) const {
        const Counts& N = *C.counts; u64 sum = 0; const auto f = [&](u32 c, u64 e) { if (!k.ok[c]) return; sum += e; if (gc) o[1 + k.of[c]] += sign * (long long)e; }; if (x) Counts::each(x->list, f); else N.each_total(f);
        if (q.f.dead) { Th t; std::vector<Needle> w; if (x) w.push_back(needle(x->x[0])); Filt g = q.f; g.dead = nullptr; for (u32 d : q.f.dead->list) { if (!g.test(d)) continue; if (x) { u64 len; const u8* p = text(d, len, t); if (!has(p, len, w[0])) continue; } sum--; if (gc) o[1 + gc->at(d)] -= sign; } } o[0] += sign * (long long)sum; }
    // Numbers of events that need the whole text index or the events of a frequent string are taken from the numbers per class: a without b: those of a less those with both; one of several: those of the most frequent and the others without it
    Nums tally(std::vector<Op>& ops, const Col* gc, u64 gn, const ByClass& k, int force, std::string& plan) const {
        Nums o(gn + 1, 0); std::vector<Op> v; Op no; no.no = true; int yes = 0; for (auto& x : ops) if (!x.no) { if (x.x.empty()) return o; yes++; v.push_back(std::move(x)); } else { no.x.insert(no.x.end(), x.x.begin(), x.x.end()); no.v.insert(no.v.end(), x.v.begin(), x.v.end()); no.R.insert(no.R.end(), x.R.begin(), x.R.end()); no.cost += x.cost; no.list = x.list; } if (no.x.size() != 1) no.list = nullptr; const bool some = !no.x.empty();
        const auto less = [&](const Nums& y) { for (size_t i = 0; i < o.size(); i++) o[i] -= y[i]; }; if (yes > 1 || (yes && some && !v[0].list)) { if (some) v.push_back(std::move(no)); return meet(v, gc, gn, force, plan); }
        if (!yes) { add_class(k, nullptr, 1, gc, o); plan += "|all"; if (some) { no.no = false; v.push_back(std::move(no)); less(tally(v, gc, gn, k, force, plan)); } return o; }
        if (v[0].list) { add_class(k, &v[0], 1, gc, o); plan += "|classes"; if (some) { no.no = false; v.push_back(std::move(no)); less(meet(v, gc, gn, force, plan)); } return o; }
        if (v[0].x.size() > 1) { Op big; for (size_t i = 0; i < v[0].x.size(); i++) { Op y = op(true, {v[0].x[i]}); if (y.list && y.cost > big.cost) big = std::move(y); } if (big.list) { Strs x; for (auto& y : v[0].x) if (y != big.x[0]) x.push_back(y); add_class(k, &big, 1, gc, o); plan += "|classes"; std::vector<Op> w; w.push_back(op(false, x)); w.push_back(std::move(big)); const Nums y = meet(w, gc, gn, force, plan); for (size_t i = 0; i < o.size(); i++) o[i] += y[i]; return o; } }
        return meet(v, gc, gn, force, plan); }
    // given: starts from these events (all those that can meet the regular expression), which pass the filter; last(set, plan) takes out those that do not meet it
    void by_sets(Out& o, const Col* gc, int force, EvSet::P given = nullptr, const std::function<void(EvSet&, std::string&)>& last = nullptr) const {
        if (!given && q.all.empty() && q.none.empty() && !gc && !q.k && !force && (!q.f.dead || q.f.dead->list.size() < 100000)) { Filt f = q.f; f.dead = nullptr; u64 c; if (known(f, c)) { if (q.f.dead) for (u32 d : q.f.dead->list) c -= f.test(d); o.docs = c; o.plan += "|numbers"; return; } }
        o.docs = 0; std::vector<Op> v; for (int i = 0; i < (int)q.all.size(); i++) { const Strs& c = q.all[i]; if (given && (q.re_implies || i == q.own)) continue; bool any = false; for (auto& x : c) any |= x.empty(); if (any) continue; v.push_back(op(false, c)); if (v.back().x.empty()) return; } Strs no; for (auto& x : q.none) { if (x.empty()) return; if (x.find_first_of("\xff\xfa") == std::string::npos) no.push_back(x); } if (!no.empty()) { v.push_back(op(true, no)); if (v.back().x.empty()) v.pop_back(); }
        const Col* const wide = gc && groups_of(*gc) > Tally::most ? gc : nullptr; if (wide) gc = nullptr;  // many groups: counted at the end, from the events
        const u64 gn = gc ? groups_of(*gc) : 0; ByClass k; const int in = force > 6 ? force - 4 : force; Nums t; EvSet::P a; if (!given && !last && !q.k && !wide && (!force || force > 6) && by_class(gc, k)) t = tally(v, gc, gn, k, in, o.plan); else t = meet(v, last ? nullptr : gc, last ? 0 : gn, in, o.plan, q.k || last || wide ? &a : nullptr, std::move(given));  // tests: 3 to 6: without the numbers per class, 7, 8: with them
        if (last) { t.assign(gn + 1, 0); if (a) { last(*a, o.plan); std::vector<Op> none; EvSet::P e = std::move(a); t = meet(none, gc, gn, in, o.plan, q.k || wide ? &a : nullptr, std::move(e)); } }
        if (wide && a) { std::vector<std::unique_ptr<Tally>> per(std::max(1, q.T)); zones(a.get(), false, q.T, [&](u64 b, const u64* m, int who) { auto& g = per[who]; if (!g) g.reset(new Tally(~0ULL)); for (int i = 0; i < 64; i++) for (u64 x = m[i]; x; x &= x - 1) add_group(*g, b * Cols::Z + 64 * i + __builtin_ctzll(x), *wide); }, wide); Tally::merge(per, o.groups); }
        o.docs = t[0]; if (gc) { const Slots S = slots(*gc); for (u64 i = 0; i < gn; i++) if (t[i + 1]) o.groups[S.value(i)] += t[i + 1]; } if (!q.k) return; o.top.clear(); if (a) for (u64 b = a->zones(); b-- > 0 && o.top.size() < q.k;) if (a->z[b]) for (int i = 63; i >= 0; i--) for (u64 x = a->w[b * 64 + i]; x && o.top.size() < q.k;) { const int j = 63 - __builtin_clzll(x); x ^= 1ULL << j; o.top.push_back(b * 4096 + 64 * i + j); }
    }
    // pieces of an expression with any bytes between them: found one after the other, each only in the parts of an event that can hold it
    struct Seg { std::shared_ptr<Rx> rx; u64 gap = 0; Gate g; std::string name; std::shared_ptr<RxLit> lit; };
    bool segments(const RxAlts& A, const RxAlts::Alt& a, std::vector<Seg>& o) const {
        for (auto& [x, gap] : a.segs) { Seg y; y.gap = gap; A.name(x, y.name); y.rx = std::make_shared<Rx>(*q.rx, A.T, x, s.h.C); if (!y.rx->fw || y.rx->behind) return false; y.lit = std::make_shared<RxLit>(); if (!y.lit->open(y.rx->T, y.rx->T.root, s.h.C)) y.lit = nullptr; RxGate r; r.open(*G, y.rx->T, 0, y.rx->pairs); y.g = Gate(s, *G, {}, {}); if (r.never || (r.on && r.rest.empty())) { y.g.on = true; y.g.rx = std::move(r); } o.push_back(std::move(y)); } return !o.empty(); }
    static std::vector<u32> list(const EvSet& a) { std::vector<u32> d; for (u64 b = 0; b < a.zones(); b++) if (a.z[b]) for (u64 j = b * 64; j < b * 64 + 64; j++) for (u64 y = a.w[j]; y; y &= y - 1) d.push_back((u32)(j * 64 + __builtin_ctzll(y))); return d; }
    // those of the events d (ascending) whose text holds the pieces in this order
    struct Work { struct Own { std::vector<Gate> g; std::unique_ptr<RxWalk> f; std::vector<RxWalk::Next> next; Th t; std::vector<Cand> c; std::vector<u32> good; }; std::vector<Own> own; std::shared_ptr<RxWalk::Tally> tally = std::make_shared<RxWalk::Tally>(); Query r; std::unique_ptr<Runner> R; Gate gate; bool made = false; };  // kept from call to call
    static std::vector<u32> gather(Work& w) { std::vector<u32> o; for (auto& x : w.own) { o.insert(o.end(), x.good.begin(), x.good.end()); x.good.clear(); } std::sort(o.begin(), o.end()); return o; }
    std::vector<std::pair<u32, u32>> zones_of(const std::vector<u32>& d) const { std::vector<std::pair<u32, u32>> zs; for (size_t i = 0; i < d.size(); i++) if (!i || d[i] >= G->first[zs.back().first + 1]) zs.push_back({(u32)G->zone_of(d[i]), (u32)i}); return zs; }  // zones of the lists and the first event in each
    // A.*A is known from the number of rows of A in an event, without its text: takes those that match out of a, which it returns, and those that do not. Not when there are many more rows than events
    EvSet::P repeats(const std::vector<Seg>& segs, EvSet& a) const {
        std::vector<BSet> v, w; if (!s.RT || segs.size() < 2) return nullptr; for (size_t i = 0; i < segs.size(); i++) { if (segs[i].gap) return nullptr; auto& x = i ? w : v; x.clear(); if (!RxFixed::flat(segs[i].rx->T, segs[i].rx->T.root, x) || (i && !(v == w))) return nullptr; }
        RxCover c; try { c.run(s, segs[0].rx->T, segs[0].rx->T.root, 4000, 1, q.T); } catch (const std::length_error&) { return nullptr; } if (!rx_few() && c.ny + c.nr > 40 * size(a)) return nullptr; if (!c.rest.empty()) c.follow(s, [&](u32 d) { return a.has(d); }, q.T);
        const u32 need = (u32)segs.size(), sure = (need - 1) * (RxFixed::overlaps(v) + 1) + 1; if (sure > 255) return nullptr; EvSet::P y = EvSet::get(n);  // fewer rows than sure: they may overlap
        static const bool trace = getenv("ILOGS_TRACE"); if (trace) fprintf(stderr, "repeats (%lu rows), ", c.ny);
        rows_per_event(s, merged(c.yes), a, q.T, [&](u64 z, const u8* k) { u64 any = 0; for (u64 i = 0; i < 64; i++) { const __m512i r = _mm512_loadu_si512(k + 64 * i); u64& b = a.w[z * 64 + i]; const u64 g = b & _mm512_cmpge_epu8_mask(r, _mm512_set1_epi8((char)sure)); y->w[z * 64 + i] = g; any |= g; b &= ~g & _mm512_cmpge_epu8_mask(r, _mm512_set1_epi8((char)need)); } y->z[z] = any != 0; }); return y; }
    // out(d) for the events of zone z whose parts are in m that hold the pieces in this order; sure: pieces (bits) that all of these events hold
    template <class F> void walk(const std::vector<Seg>& segs, Work& W, int who, u64 z, u64* m, u32 sure, F out) const {
        const u64* st = G->starts + z * GW; const bool raw = !s.text.z && !s.text.tc; auto& o = W.own[who]; if (!o.f) { o.f.reset(new RxWalk); o.f->tally = W.tally; for (auto& x : segs) { o.g.push_back(x.g); o.f->add(x.rx->T, *x.rx->fw, x.gap, x.lit); } }
        for (auto& g : o.g) { g.st = st; if (g.on && !g.zone(z, m)) return; } auto& c = o.c; c.clear(); { u64 d = G->first[z]; for (u32 w = 0; w < GW; d += __builtin_popcountll(st[w++])) for (u64 x = m[w]; x; x &= x - 1) c.push_back({d + __builtin_popcountll(st[w] & ((x & -x) - 1)), (u32)(64 * w + __builtin_ctzll(x))}); }
        RxWalk& f = *o.f; f.sure = sure; const size_t k = c.size(); if (raw) for (size_t i = 0; i < std::min<size_t>(k, 24); i++) __builtin_prefetch(&s.D[c[i].d]);
        const auto spans = [&](size_t i, u32 y, u64 len) -> const RxGate::Spans& { auto& x = f.at[y]; if (!o.g[y].on) x.assign(1, {0, len}); else o.g[y].rx.spans(c[i].d, c[i].u, o.g[y].end(c[i].u), len, G->h->part, x); return x; };
        // the text of the events ahead: where it is, the parts to read first, and their first bytes into the cache
        const auto& B = s.text.base; size_t b = 0; const u32 K = (u32)segs.size(); const bool pair = f.pair(); const auto ahead = [&](size_t i) { auto& x = f.next[i % RxWalk::AHEAD]; const u64 d = c[i].d, a = s.D[d] + 1; x.p = nullptr; if (d + 1 >= n) return; x.len = s.D[d + 1] - a; if (a < B[b] || a >= B[b + 1]) b = std::upper_bound(B.begin(), B.end(), a) - B.begin() - 1; if (a + x.len > B[b + 1]) return;
            x.p = s.text.addr(a); const bool back = f.back(); x.one = pair && o.g[0].end(c[i].u) == c[i].u + 1; u64 p = 0, z = x.len; if (!x.one) { x.y = back ? K - 1 : 0; spans(i, x.y, x.len); x.at.swap(f.at[x.y]); const auto& S = x.at; if (S.empty()) return; p = back ? S.back().first : S[0].first; z = back ? S.back().second : S[0].second; } u64 e = z; if (back) p = std::max(p, z > f.pre ? z - f.pre : 0); else e = std::min(z, p + f.pre); if (p < e) for (const u8* y = (const u8*)((u64)(x.p + p) & ~63ULL); y < x.p + e; y += 64) __builtin_prefetch(y); };
        if (raw) for (size_t i = 0; i < std::min<size_t>(k, 6); i++) ahead(i);
        for (size_t i = 0; i < k; i++) { if (raw) { if (i + 24 < k) __builtin_prefetch(&s.D[c[i + 24].d]); if (i + 6 < k) ahead(i + 6); } auto& x = f.next[i % RxWalk::AHEAD]; const bool have = raw && x.p; u64 len = x.len; const u8* p = have ? x.p : text(c[i].d, len, o.t);
            const auto where = [&](u32 y) -> const RxGate::Spans& { return have && y == x.y ? x.at : spans(i, y, len); }; f.choose(); if (have && x.one ? f.one(p, len) : f.back() ? f.backward(p, len, where) : f.forward(p, len, where)) out(c[i].d); } }
    std::vector<u32> in_order(const std::vector<Seg>& segs, const std::vector<u32>& d, Work& W, u32 sure) const {
        for (auto& x : segs) if (x.g.rx.never) return {}; const auto zs = zones_of(d); const int U = d.size() < 16 ? 1 : q.T; if (W.own.size() < (size_t)U) W.own.resize(U);
        par(U, zs.size(), [&](size_t j, int who) { auto& o = W.own[who]; const u64 z = zs[j].first, *st = G->starts + z * GW; const size_t i0 = zs[j].second, i1 = j + 1 < zs.size() ? zs[j + 1].second : d.size();
            Gate::Map m{}; u64 at = G->first[z]; u32 w = 0; for (size_t i = i0; i < i1; i++) { for (u32 k; d[i] >= at + (k = __builtin_popcountll(st[w])); w++) at += k; m[w] |= _pdep_u64(1ULL << (d[i] - at), st[w]); }
            walk(segs, W, who, z, m.data(), sure, [&](u64 x) { o.good.push_back((u32)x); }); });
        return gather(W); }
    // f(zone, thread, put) for the zones of the lists with events of a; put(event), in ascending order, adds one to o
    template <class F> void put_zones(const EvSet& a, EvSet& o, int T, F f) const {
        std::vector<u32> v; for (u64 z = 0; z < G->h->nz; z++) { const u64 x = G->first[z], e = G->first[z + 1]; bool any = false; for (u64 b = x / EvSet::Z; x < e && b <= (e - 1) / EvSet::Z && !any; b++) any = a.z[b]; if (any) v.push_back((u32)z); }
        if (v.size() > 256) for (size_t i = 0; i < 32; i++) std::swap(v[i], v[i * (v.size() / 32)]);  // events of all ages first: what is learned on them holds for the others
        par(T, v.size(), [&](size_t j, int who) { u64 at = ~0ULL, w = 0; const auto end = [&] { if (w) { __atomic_fetch_or(&o.w[at], w, __ATOMIC_RELAXED); __atomic_store_n(&o.z[at / 64], (u8)1, __ATOMIC_RELAXED); } }; f((u64)v[j], who, [&](u64 d) { if (d >> 6 != at) { end(); at = d >> 6; w = 0; } w |= 1ULL << (d & 63); return true; }); end(); }); }
    void in_order(const std::vector<Seg>& segs, const EvSet& a, Work& W, u32 sure, EvSet& out) const {
        for (auto& x : segs) if (x.g.rx.never) return; const int T = q.T; if (W.own.size() < (size_t)T) W.own.resize(T);
        put_zones(a, out, T, [&](u64 z, int who, auto put) { const u64 *st = G->starts + z * GW, d0 = G->first[z]; Gate::Map m; u64 any = 0, c = 0; for (u32 w = 0; w < GW; w++) { const u64 d = d0 + c; const u32 k = d & 63; u64 x = a.w[d >> 6] >> k; if (k) x |= a.w[(d >> 6) + 1] << (64 - k); any |= m[w] = _pdep_u64(x, st[w]); c += __builtin_popcountll(st[w]); } if (any) walk(segs, W, who, z, m.data(), sure, put); }); }
    // those that meet the alternatives in P.open (none: the whole expression)
    void make(Work& W) const {
        if (!W.made) { W.made = true; Query& r = W.r; r.re = q.re; r.rx = q.rx; if (!P.open.empty()) { r.rx = std::make_shared<Rx>(*q.rx, P.A.T, P.A.T.alt(P.open), s.h.C); if (!r.rx->ok) r.rx = q.rx; } r.re_implies = true; r.count = true; r.f.finish(n); W.R.reset(new Runner(s, C, r, G));
            RxGate x; if (G && G->h && r.rx->fw) x.open(*G, r.rx->T, r.rx->behind, r.rx->pairs); W.gate = Gate(s, G ? *G : NOGRAMS, {}, {}); if (x.never || (x.on && x.rest.empty())) { W.gate.on = true; W.gate.rx = std::move(x); } } }
    std::vector<u32> holds(const std::vector<u32>& d, Work& W) const {
        make(W); if (W.gate.rx.never) return {}; const int U = d.size() < 16 ? 1 : q.T; if (W.own.size() < (size_t)U) W.own.resize(U); const Runner& R = *W.R;
        if (W.gate.on) { const auto zs = zones_of(d); EvSet::P b = EvSet::get(n); for (u32 x : d) b->add(x); const u64* bits = b->w.data();
            par(U, zs.size(), [&](size_t j, int who) { auto& w = W.own[who]; if (w.g.empty()) w.g.push_back(W.gate); if (R.cands(w.g[0], zs[j].first, 0, n, w.c, bits)) R.check(w.g[0], w.c, -1, true, w.t, 1e300, [&](u64 x) { w.good.push_back((u32)x); return true; }); });
            for (u32 x : d) { b->w[x >> 6] = 0; b->z[x >> 12] = 0; } }
        else par(U, (d.size() + 7) / 8, [&](size_t i, int who) { for (size_t j = i * 8; j < std::min(d.size(), i * 8 + 8); j++) { if (j + 8 < d.size()) __builtin_prefetch(&s.D[d[j + 8]]); if (R.text_ok(d[j], -1, W.own[who].t)) W.own[who].good.push_back(d[j]); } });
        return gather(W); }
    void holds(const EvSet& a, Work& W, EvSet& out) const {
        make(W); if (W.gate.rx.never) return; const int T = q.T; if (W.own.size() < (size_t)T) W.own.resize(T); const Runner& R = *W.R;
        if (!W.gate.on || s.text.z || s.text.tc) { for (u32 x : holds(list(a), W)) out.add(x); return; } const RxNfa& N = *R.q.rx->fw; const auto& B = s.text.base;
        put_zones(a, out, T, [&](u64 z, int who, auto put) { auto& w = W.own[who]; if (w.g.empty()) { w.g.push_back(W.gate); w.next.resize(8); } auto& g = w.g[0]; if (!w.t.dfa) w.t.dfa = Shared<RxDfa>::take(R.dfas, T, N); auto& c = w.c; if (!R.cands(g, z, 0, n, c, a.w.data())) return; std::reverse(c.begin(), c.end()); const size_t k = c.size(); size_t b = 0;
            const auto ahead = [&](size_t i) { auto& x = w.next[i % 8]; const u64 d = c[i].d, e = s.D[d] + 1; x.p = nullptr; if (d + 1 >= n) return; x.len = s.D[d + 1] - e; if (e < B[b] || e >= B[b + 1]) b = std::upper_bound(B.begin(), B.end(), e) - B.begin() - 1; if (e + x.len > B[b + 1]) return; x.p = s.text.addr(e); g.rx.spans(d, c[i].u, g.end(c[i].u), x.len, G->h->part, x.at, &x.to); if (x.at.empty()) return; const u8 *y = (const u8*)((u64)(x.p + x.at[0].first) & ~63ULL), *q = x.p + std::min(x.at[0].second, x.at[0].first + 768); for (; y < q; y += 64) __builtin_prefetch(y); };
            for (size_t i = 0; i < std::min<size_t>(k, 24); i++) __builtin_prefetch(&s.D[c[i].d]); for (size_t i = 0; i < std::min<size_t>(k, 6); i++) ahead(i);
            for (size_t i = 0; i < k; i++) { if (i + 24 < k) __builtin_prefetch(&s.D[c[i + 24].d]); if (i + 6 < k) ahead(i + 6); auto& x = w.next[i % 8]; bool ok = false; if (!x.p) ok = R.text_ok(c[i].d, -1, w.t); else for (auto& y : x.at) if (w.t.dfa->run(x.p, y.first, y.second, x.len, x.to)) { ok = true; break; } if (ok) put(c[i].d); } }); }
    // ---- A regular expression through the rows of its matches (rxset.hpp): of what is found completely, all events; of the rest, those that hold every atom are candidates and are read
    typedef std::vector<std::pair<u64, u64>> Rs;
    struct RxPlan { bool tried = false, ok = false; RxAlts A; std::vector<std::unique_ptr<RxCover>> cov; struct Need { std::vector<std::pair<double, int>> c; int seg = -1; u32 sure = 0; }; std::vector<std::string> names; std::vector<u32> held; std::vector<Need> need; std::vector<int> open; std::vector<std::vector<Seg>> segs; Rs yes, own; double cost = 0, full = 0; u64 ny = 0; bool gaps = false;  // need: what is not complete: sets of rows (-1: own) that all have to be in an event
        EvSet::P Y, M; std::vector<Work> work; std::vector<std::pair<u32, int>> list; std::vector<std::pair<u32, int>> sure; size_t at = 0; u64 batch = 0, cap = 1 << 10, low = 0; std::vector<std::pair<EvSet::P, size_t>> first; bool listed = false; struct Chain { int seg; EvSet::P m; u32 sure; }; std::vector<Chain> chains; };  // first: per alternative with other bytes between its pieces, the events in the first so many of its sets; Y: events that match, M and chains: that may; list: the same for the newest, latest first, and with which alternative
    mutable RxPlan P;
    // steps: ranges of rows to look at per alternative, for all threads together
    static u64 rx_few() { static const u64 f = getenv("ILOGS_RX_STEPS") ? strtoull(getenv("ILOGS_RX_STEPS"), nullptr, 10) : 0; return f; }  // tests: few steps, short lists, and the routes to the newest events in turns after every batch
    bool rx_plan(u64 steps, u64 follow, double limit = 1e9) const {
        P.tried = true; const int T = q.T; const bool rt = (bool)s.RT, own = drv == q.own && drv >= 0; if (own) steps = std::min(steps, 200 + 4 * total); try { if (!P.A.open(q.rx->T)) return false; } catch (const std::length_error&) { return false; }
        const u64 force = rx_few(); if (force) { steps = force; follow = 0; P.cap = 2; }
        std::unordered_map<std::string, int> memo; auto& cov = P.cov; const auto keep = [&](u32 d) { return d >= q.f.d0 && d < q.f.d1 && q.f.test(d); };
        const auto cover = [&](int root, u64 most, bool again = false) { std::string k; P.A.name(root, k); auto it = memo.emplace(k, (int)cov.size()); if (it.second) { cov.emplace_back(); P.names.push_back(k); } if (it.second || again) { auto& c = cov[it.first->second]; c.reset(new RxCover()); try { c->run(s, P.A.T, root, most, 1, T, T > 1 ? 1e9 : limit); } catch (const std::length_error&) { c.reset(); } } return it.first->second; };
        for (auto& a : P.A.v) { RxPlan::Need m; int w = -1; P.gaps |= !a.fine; if (a.fine) { w = cover(a.root, std::min<u64>(steps, 1000)); if (steps > 1000 && !force && cov[w] && !cov[w]->rest.empty()) {  // many steps only when they can save more: not when a piece has few rows
                    u64 few = own ? total : ~0ULL; for (int x : a.atoms) { const int i = cover(x, steps / 4 + 50); if (cov[i] && i != w) few = std::min(few, cov[i]->ny + cov[i]->nr); } const u64 most = std::min(steps, few < 1ULL << 40 ? 4 * few / T : few); if (most > 1000) cover(a.root, most, true); }
                if (RxCover* c = cov[w].get()) { if (c->nr <= follow) c->follow(s, keep, T); P.yes.insert(P.yes.end(), c->yes.begin(), c->yes.end()); if (c->rest.empty()) continue; c->yes.clear(); m.c.push_back({c->cost(*E, rt), w}); } }
            for (int x : a.atoms) { const int i = cover(x, steps / 4 + 50); if (cov[i] && i != w) m.c.push_back({cov[i]->cost(*E, rt), i}); } if (own) m.c.push_back({total * (rt ? 5e-9 : 8e-7) + D().size() * 1e-7, -1}); if (m.c.empty()) return false; std::sort(m.c.begin(), m.c.end()); P.cost += m.c[0].first; { double left = m.c[0].first * (rt ? 80 : .5); P.full += m.c[0].first + 5e-5; for (size_t i = 1; i < m.c.size() && left >= m.c[i].first && m.c[i].first <= 2e-2; i++, left /= 10) P.full += m.c[i].first; }
            std::vector<Seg> g; if (G && G->h && segments(P.A, a, g)) { m.seg = (int)P.segs.size(); P.segs.push_back(std::move(g)); } else P.open.push_back(a.root); P.need.push_back(std::move(m)); }
        auto& v = P.yes; std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); for (auto& x : v) { P.cost += E->cost(x.first, x.second, rt); P.ny += x.second - x.first; } return true; }
    // sets of events: f(zone, words) for the zones of a; the last ones: a |= b, a &= b, a &= ~b
    u64 size(EvSet& a) const { std::atomic<u64> c{0}; zones(&a, false, q.T, [&](u64, const u64* m, int) { u64 k = 0; for (int i = 0; i < 64; i++) k += __builtin_popcountll(m[i]); c.fetch_add(k, std::memory_order_relaxed); }); return c; }
    void join(EvSet& a, EvSet& b) const { zones(&b, false, q.T, [&](u64 z, const u64* w, int) { a.z[z] = 1; for (int j = 0; j < 64; j++) a.w[z * 64 + j] |= w[j]; }); }
    void both(EvSet& a, const EvSet& b) const { zones(&a, false, q.T, [&](u64 z, u64* w, int) { u64 any = 0; if (!b.z[z]) memset(w, 0, 512); else for (int j = 0; j < 64; j++) any |= w[j] &= b.w[z * 64 + j]; if (!any) a.z[z] = 0; }); }
    void less(EvSet& a, const EvSet& b) const { zones(&a, false, q.T, [&](u64 z, u64* w, int) { if (!b.z[z]) return; u64 any = 0; for (int j = 0; j < 64; j++) any |= w[j] &= ~b.w[z * 64 + j]; if (!any) a.z[z] = 0; }); }
    // the pieces of m (bits) that every event in the rows of cover i holds
    u32 holds_piece(const RxPlan::Need& m, int i) const { u32 o = 0; if (i >= 0 && m.seg >= 0 && P.cov[i]->rest.empty()) for (size_t y = 0; y < P.segs[m.seg].size() && y < 32; y++) if (P.segs[m.seg][y].name == P.names[i]) o |= 1u << y; return o; }
    void rx_sets() const {
        static const bool trace = getenv("ILOGS_TRACE"); double tr = trace ? now() : 0; const auto TR = [&](const char* w, u64 x) { if (trace) { const double y = now(); fprintf(stderr, "%s %.2f ms (%lu), ", w, (y - tr) * 1e3, x); tr = now(); } }; const int T = q.T; const auto pass = [](u64, const u64*, int) {};
        P.Y = EvSet::get(n); if (!P.yes.empty()) { E->events(s, P.yes, *P.Y, T); zones(P.Y.get(), true, T, pass); } TR("sure", P.ny);
        for (auto& m : P.need) { m.sure = 0; EvSet::P a; u64 left = 0; for (auto& [t, i] : m.c) { if (a && (!left || left * 4e-7 < t)) break; EvSet::P b = EvSet::get(n); if (i < 0 && P.own.empty()) P.own = ranges(); E->events(s, i < 0 ? P.own : P.cov[i]->rows(), *b, T); m.sure |= holds_piece(m, i); if (a) both(*b, *a); else { less(*b, *P.Y); zones(b.get(), true, T, pass); } a = std::move(b); left = size(*a); }
            TR("atoms", left); if (!left) continue; if (m.seg >= 0) P.chains.push_back({m.seg, std::move(a), m.sure}); else if (!P.M) P.M = std::move(a); else join(*P.M, *a); } }
    // leaves in a the events that match
    Work& work(int i) const { if (P.work.empty()) P.work.resize(P.segs.size() + 1); return P.work[i + 1]; }
    void rx_check(EvSet& a) const {
        EvSet::P o = EvSet::get(n); const auto part = [&](EvSet& x) { EvSet::P y = EvSet::get(n); zones(&a, false, q.T, [&](u64 z, const u64* w, int) { if (!x.z[z]) return; u64 any = 0; for (int j = 0; j < 64; j++) any |= y->w[z * 64 + j] = w[j] & x.w[z * 64 + j] & ~o->w[z * 64 + j]; y->z[z] = any != 0; }); return y; };
        { EvSet::P y = part(*P.Y); join(*o, *y); } for (auto& x : P.chains) { const EvSet::P y = part(*x.m), yes = repeats(P.segs[x.seg], *y); in_order(P.segs[x.seg], *y, work(x.seg), x.sure, *o); if (yes) join(*o, *yes); } if (P.M) holds(*part(*P.M), work(-1), *o);
        zones(&a, false, q.T, [&](u64 z, u64* w, int) { u64 any = 0; for (int j = 0; j < 64; j++) any |= w[j] = o->w[z * 64 + j]; if (!any) a.z[z] = 0; }); }
    EvSet::P rx_all() const { EvSet::P a = EvSet::get(n); join(*a, *P.Y); for (auto& x : P.chains) join(*a, *x.m); if (P.M) join(*a, *P.M); return a; }
    // exact counts
    bool by_rx(Out& o, const Col* gc, int force) const {
        if (!force && rx_count(o, gc)) return true;
        const double few = std::min<double>(q.f.est * n, (double)(q.f.d1 - q.f.d0)); if (force == 8 || (P.cost > 1e-3 && few * 2e-6 < P.cost)) { P.need.clear(); P.open.clear(); P.Y = EvSet::get(n); P.M = EvSet::get(n); zones(nullptr, true, q.T, [&](u64 b, const u64* m, int) { memcpy(&P.M->w[b * 64], m, 512); P.M->z[b] = 1; }); o.plan += "|fields"; } else { rx_sets(); o.plan += "|rows"; }  // the filter leaves few events: those
        if (!P.M && P.chains.empty()) { by_sets(o, gc, 0, std::move(P.Y)); return true; } o.plan += "+atoms"; by_sets(o, gc, 0, rx_all(), [&](EvSet& a, std::string&) { rx_check(a); }); return true; }
    static Rs merged(Rs v) { std::sort(v.begin(), v.end()); size_t k = 0; for (auto& x : v) if (k && v[k - 1].second >= x.first) v[k - 1].second = std::max(v[k - 1].second, x.second); else v[k++] = x; v.resize(k); return v; }
    // the candidates before `from` as a list: each set of rows after the first only keeps those that it holds too. Not all: of large sets only the newest P.cap, then the list ends at P.low. A longer list may also spend more on the sets
    void rx_list(u64 from, bool all) const {
        P.listed = true; P.list.clear(); P.at = 0; P.low = 0; std::vector<u32> d; const u64 e = std::min(from, q.f.d1); const auto docs = [&](const Rs& v) { d.clear(); s.docs_of(v.data(), v.size(), d); size_t k = 0; for (u32 x : d) if (x < e && x >= q.f.d0 && q.f.test(x)) d[k++] = x; d.resize(k); }; const auto put = [&](int id) { for (u32 x : d) P.list.push_back({x, id}); };
        if (all && !P.yes.empty()) { docs(merged(P.yes)); put(1 << 30); }
        P.held.assign(P.segs.size(), 0); for (auto& m : P.need) { u32 held = 0; bool first = true; for (auto& [t, i] : m.c) { if (!first && (d.size() < 16 || d.size() * 1e-6 < t || t > 2e-2)) break; if (i < 0 && P.own.empty()) P.own = ranges(); const Rs r = i < 0 ? P.own : P.cov[i]->rows(); if (first) { first = false; u64 c = 0; for (auto& x : r) c += x.second - x.first; P.first.resize(P.need.size()); auto& [b, u] = P.first[&m - &P.need[0]]; if (all || (!b && c <= 2 * P.cap)) { docs(r); held |= holds_piece(m, i); continue; }
                    for (; u < m.c.size() && (!u || m.c[u].first < std::min(P.cap * 1e-6, 2e-2)); u++) { const int j = m.c[u].second; if (j < 0 && P.own.empty()) P.own = ranges(); EvSet::P x = EvSet::get(n); E->events(s, j < 0 ? P.own : P.cov[j]->rows(), *x, q.T); if (b) both(*b, *x); else b = std::move(x); } for (size_t j = 0; j < u; j++) held |= holds_piece(m, m.c[j].second); d.clear(); for (u64 z = (e + EvSet::Z - 1) / EvSet::Z; z-- > q.f.d0 / EvSet::Z && d.size() < P.cap;) if (b->z[z]) for (int j = 63; j >= 0; j--) for (u64 w = b->w[z * 64 + j]; w;) { const int y = 63 - __builtin_clzll(w); w ^= 1ULL << y; const u64 x = z * EvSet::Z + 64 * j + y; if (x < e && x >= q.f.d0 && q.f.test(x)) d.push_back((u32)x); }
                    if (d.size() >= P.cap) P.low = std::max<u64>(P.low, d.back()); std::reverse(d.begin(), d.end()); break; }
                std::vector<Sets::Lazy> top; for (auto& x : r) { const StTop* b = E->stored(x.first, x.second); if (!b || top.size() > 4) { top.clear(); break; } top.emplace_back(E->view(b->set), n); } size_t k = 0;
                if (!top.empty()) { for (u32 x : d) { bool in = false; for (auto& b : top) in = in || b.has(x); if (in) d[k++] = x; } } else { EvSet::P b = EvSet::get(n); E->events(s, r, *b, q.T); for (u32 x : d) if (b->has(x)) d[k++] = x; } d.resize(k); held |= holds_piece(m, i); }
            put(m.seg); if (m.seg >= 0) P.held[m.seg] = held; }
        for (auto& x : P.sure) if (x.first < from) P.list.push_back(x); if (P.low) P.list.erase(std::remove_if(P.list.begin(), P.list.end(), [&](const std::pair<u32, int>& x) { return x.first < P.low; }), P.list.end());
        std::sort(P.list.begin(), P.list.end(), std::greater<std::pair<u32, int>>()); P.list.erase(std::unique(P.list.begin(), P.list.end()), P.list.end()); }
    // the next events of the list that match, latest first
    std::vector<u32> rx_next(u64 batch, u64& from) const {
        std::map<int, std::vector<u32>> by; u32 last = ~0u; bool ok = false; u64 c = 0; for (; P.at < P.list.size(); P.at++) { const auto [d, id] = P.list[P.at]; if (d >= from) continue; if (d != last) { if (c >= batch) break; last = d; ok = q.f.test(d); c += ok; } if (ok) by[id].push_back(d); } from = P.at < P.list.size() ? last : std::min(from, P.low);
        std::vector<u32> o; for (auto it = by.rbegin(); it != by.rend(); ++it) { auto& d = it->second; std::reverse(d.begin(), d.end()); if (it->first == 1 << 30) { o = d; continue; } std::vector<u32> z; std::set_difference(d.begin(), d.end(), o.begin(), o.end(), std::back_inserter(z)); if (z.empty()) continue; const std::vector<u32> g = it->first >= 0 ? in_order(P.segs[it->first], z, work(it->first), P.held[it->first]) : holds(z, work(-1)); z.clear(); std::set_union(o.begin(), o.end(), g.begin(), g.end(), std::back_inserter(z)); o.swap(z); }
        std::reverse(o.begin(), o.end()); return o; }
    // the newest events before `from`, from the sets. false: budget (seconds) used up, from: where to go on
    bool rx_newest(Out& o, u64& from, double budget) {
        const double end = now() + budget; if (!P.listed) { rx_list(from, false); P.batch = rx_few() ? 2 : 2 * q.k + 6; if (!P.yes.empty()) { Rows S; const int was = drv; drv = ROWS; std::vector<u64> v; const bool done = from_rows(S, merged(P.yes), from, v, q.T, rx_few() ? 1e9 : end - now()); drv = was; if (!done) { P.listed = false; return false; } for (u64 x : v) P.sure.push_back({(u32)x, 1 << 30}); P.list.insert(P.list.end(), P.sure.begin(), P.sure.end()); if (P.low) P.list.erase(std::remove_if(P.list.begin(), P.list.end(), [&](const std::pair<u32, int>& x) { return x.first < P.low; }), P.list.end()); if (v.size() + o.top.size() >= q.k) { const u32 b = (u32)v.back(); P.list.erase(std::remove_if(P.list.begin(), P.list.end(), [&](const std::pair<u32, int>& x) { return x.first < b; }), P.list.end()); } std::sort(P.list.begin(), P.list.end(), std::greater<std::pair<u32, int>>()); } }
        Query r; r.none = q.none; for (int i = 0; i < (int)q.all.size() && !q.re_implies; i++) if (i != q.own) r.all.push_back(q.all[i]); r.f.finish(n); const Runner R(s, C, r, G); const bool more = !r.none.empty() || !r.all.empty(); Th t; int turns = 0;
        while ((P.at < P.list.size() || P.low) && o.top.size() < q.k) { const double t0 = now(); if (rx_few() ? turns++ > 0 : t0 > end) return false; if (P.at >= P.list.size()) { P.cap *= 8; from = std::min(from, P.low); rx_list(from, false); continue; } for (u32 x : rx_next(P.batch, from)) if (o.top.size() < q.k && (!more || R.text_ok(x, -1, t))) o.top.push_back(x); { const double t1 = now(), f = (end - t1) / (2 * (t1 - t0) + 1e-9); P.batch = std::max<u64>(16, (u64)(std::min<double>(P.batch, 1 << 18) * std::max(0.1, std::min(4.0, f)))); } }  // so many that the time left suffices
        o.plan += "+atoms"; return true; }
    // an exact count from few candidates
    bool rx_count(Out& o, const Col* gc) const {
        if (!q.none.empty() || !q.re_implies) return false; double rows = P.ny; for (auto& m : P.need) rows += m.c[0].first * (s.RT ? 2e8 : 1.2e6); if (rows > 5e4) return false; rx_list(q.f.d1, true); u64 from = q.f.d1; const std::vector<u32> v = rx_next(~0ULL, from); o.docs = v.size(); o.top.assign(v.begin(), v.begin() + std::min(v.size(), q.k)); if (gc) for (u32 x : v) o.groups[gc->at(x) / q.per]++; o.plan += P.need.empty() ? "|few rows" : "|few rows+atoms"; return true; }
    u64 groups_raw(const Col& c) const {  /* largest value + 1 */ u64 m = c.values.size(); if (c.values.empty()) for (auto& z : C.zone.at(q.group)) m = std::max(m, z.second / q.per + 1); return m; }
    u64 groups_of(const Col& c) const { const Slots S = slots(c); u64 m = c.values.size(); if (S.time) m = S.at(S.l->hi) + 1; else if (c.values.empty()) for (auto& z : C.zone.at(q.group)) m = std::max(m, z.second / q.per + 1); return m; }
    // The newest events of a regular expression: in turns, with growing budgets, first on one thread: the lists (or reading all events back), the rows of all matches or of the driving clause
    void newest(Out& o, Gate& gate, u64& from, bool all, bool force) {  // force: only the lists
        std::vector<u64> also; if (!found_rest.empty()) { Rows S; const int d = drv; drv = ROWS; std::swap(found, found_rest); from_rows(S, found, from, also, q.T, 1e9); std::swap(found, found_rest); drv = d; if (also.size() + o.top.size() >= q.k) { std::vector<u64> x(o.top); x.insert(x.end(), also.begin(), also.end()); std::sort(x.begin(), x.end(), std::greater<u64>()); x.erase(std::unique(x.begin(), x.end()), x.end()); } }
        const char* w = nullptr; Rows S; const bool few = drv >= 0 && s.X1 && total <= 2000; std::vector<std::pair<u64, u64>> R; if (drv >= 0 && s.X1) R = ranges(); int T = force ? q.T : 1; bool turn = !few || force;
        static const bool trace = getenv("ILOGS_TRACE"); const double t0 = now(); const auto say = [&](const char* x) { if (trace) fprintf(stderr, "(%s %.1f: %zu) ", x, (now() - t0) * 1e3, o.top.size()); };
        static std::atomic<u32> nth{0};  // tests: other budgets every time
        for (double b = force ? 1e9 : rx_few() ? 1e-6 * (1 << nth++ % 10) : few ? 2e-3 : 5e-4; !w; b *= rx_few() ? 1.2 : 4) {
            if (turn && (gate.on ? gated(gate, from, o.top, T, b) : back(from, o.top, T, b * 5e9 * T))) { w = gate.on ? "+lists" : "+back"; break; } say("lists"); turn = true;
            if (P.ok && !P.need.empty()) {  // the sets, and between them more steps for the rows, after which nothing may be left to read
                if (b > 1e-3 && b < .1 && !P.gaps) { RxPlan was = std::move(P); P = RxPlan(); if (rx_plan((u64)(b * 2e6) * T, 1000 * (u64)T, b) && P.need.empty()) { complete(); S = Rows(); R = found; if (!total) { w = "+no rows"; break; } } else P = std::move(was); say("steps"); }
                if (drv != ROWS && (P.full < 3 * b * T || rx_few()) && rx_newest(o, from, 3 * b)) { w = ""; break; } say("sets");
            } else if (drv != ROWS && b > 1e-3 && b < 1) { const int was = drv; rx_drive((u64)(b * 2e6)); if (drv != was) { S = Rows(); R = found; if (!total) { w = "+no rows"; break; } } say("drive"); }
            if (!R.empty() && (drv == ROWS || !gate.on || total <= 50000) && from_rows(S, R, from, o.top, T, b)) { w = drv == ROWS ? "+all rows" : "+rows"; break; }
            T = q.T; }
        o.plan += w; if (!also.empty()) { o.top.insert(o.top.end(), also.begin(), also.end()); std::sort(o.top.begin(), o.top.end(), std::greater<u64>()); o.top.erase(std::unique(o.top.begin(), o.top.end()), o.top.end()); if (o.top.size() > q.k) o.top.resize(q.k); }
    }
    void complete() { found = merged(P.yes); total = 0; for (auto& x : found) total += x.second - x.first; drv = ROWS; }  // the rows of all matches are known: they drive the query
    bool alone_rx() const { return q.f.k == Filt::ALL && q.none.empty() && q.re_implies; }  // no other condition than the expression
    void run(Out& o) {
        if (q.re && q.rx && q.rx->never) { o.docs = 0; o.plan = "no match"; return; }
        if (!q.rank.empty()) { if (!q.k) return; pick(); if (drv >= 0 && !total) { o.docs = 0; return; } ranked(o); return; }
        const Col* gc = q.group.empty() ? nullptr : &C.c.at(q.group); const bool all = q.count || gc; const int T = q.T; static const bool trace = getenv("ILOGS_TRACE"); double tr = trace ? now() : 0; const auto TR = [&](const char* w) { if (trace) { const double x = now(); fprintf(stderr, "%s %.1f ms, ", w, (x - tr) * 1e3); tr = x; } }; if (q.f.d1 <= q.f.d0) { o.docs = 0; o.plan = "empty"; return; }
        pick(); if (drv >= 0 && !total) { o.docs = 0; o.plan = "no match"; return; }
        for (auto& c : q.all) if (!q.none.empty() && !c.empty() && std::all_of(c.begin(), c.end(), [&](const std::string& x) { return std::any_of(q.none.begin(), q.none.end(), [&](const std::string& y) { return x.find(y) != std::string::npos; }); })) { o.docs = 0; o.plan = "no match"; return; }  // what must occur holds what must not
        const bool sets0 = all && E->h && !q.re && !q.fz; TR("pick"); const bool plain = q.f.k == Filt::ALL && (!q.f.dead || q.f.dead->list.size() <= (sets0 ? 256 : 20000)) && !q.re && !q.fz && q.none.empty() && q.all.size() == 1 && q.all[0].size() == 1; Th t0;
        static const int forced = getenv("ILOGS_PLAN") ? atoi(getenv("ILOGS_PLAN")) : 0;
        const bool brief = !forced && G && G->h && drv >= 0 && !q.re && !q.fz && q.f.k != Filt::ALL && total > 64 && G->zone_of(q.f.d1 - 1) - G->zone_of(q.f.d0) < 4 && std::all_of(q.all.begin(), q.all.end(), [](const Strs& c) { return std::all_of(c.begin(), c.end(), [](const std::string& x) { return x.size() > 2; }); });  // the filter leaves a few zones: only the lists
        const int force = brief ? 1 : forced;  // tests: 1: always the lists, 2: also prove first; 3 to 6: ways to count (by_sets); 3: the newest from the events of the rows only, 4: from the lists only, 5: both in turns, 6, 7: 5 after the newest per value (near.hpp), 7: with no time for it. ILOGS_SMALL=1: threads for the smallest work
        const bool sets = sets0 && (!force || force > 2);
        const bool alone = q.all.size() == 1 && q.none.empty() && !q.re && !q.fz;  // the driving clause is the only condition on the text
        const auto rare = [&] {  // few matches: all of them
            if (drv < 0 || total > (all && (!sets || (plain && !gc)) ? 4096 : sets ? (alone ? 512 : 128) : s.RT ? (alone || q.re ? 1024 : std::min(1024., 128 / std::max(.01, q.f.est))) : 256) || force) return false;
            const std::vector<u64> d = locate_docs(); long long c = 0; o.top.clear(); o.plan = drv == ROWS ? "rare rows" : "rare"; for (u64 x : d) if (ok(x, drv, t0)) { c++; if (o.top.size() < q.k) o.top.push_back(x); if (gc) o.groups[gc->at(x) / q.per]++; if (!all && o.top.size() >= q.k) return true; } o.docs = c; return true;
        };
        const bool table = s.RT && G && G->h && s.X1; u64 from = q.f.d1; bool stored = false;
        const auto newest10 = [&](u32 few) { if (drv < 0 || drv == ROWS || !q.k) return;  // the newest 10 events stored with every common string; few: no more after so many that do not match
            u64 hor = 0, all_of = 0; std::vector<u64> d; std::vector<u32> p; for (size_t i = 0; i < D().size(); i++) if (occ[i]) { const EvRec* r = s.record(got[i].z); if (plain && r && !q.f.dead) o.docs = r->docs; if (!r) { if (q.re || got[i].z || (all_of += occ[i]) > 4096) { hor = n; break; }  // all events of the rare ones; an expression reads whole events: the lists choose them better
                if (got[i].H.direct) { for (u64 x : got[i].H.pos) d.push_back(s.doc_of(x)); continue; } const Shard::Span x{got[i].H.lo, got[i].H.hi}; s.docs_of(&x, 1, p); d.insert(d.end(), p.begin(), p.end()); continue; } int m = 0; while (m < 10 && r->top[m] != ~0u) d.push_back(r->top[m++]); if (r->docs > 10) hor = std::max<u64>(hor, r->top[9]); }
            if (hor < n) { newest_first(d); u32 tries = 0; for (u64 x : d) { if (x < hor || o.top.size() >= q.k) break; if (few && tries++ >= few + 2 * o.top.size()) { hor = x + 1; break; } if (table && (q.all.size() > 1 || !q.none.empty()) && (x + 1 < n ? s.D[x + 1] : s.h.n) - s.D[x] > (q.all.size() < 2 ? 327680 : 32768)) { hor = x + 1; break; } if (ok(x, drv, t0)) o.top.push_back(x); } from = std::min(from, hor);  // long texts: the lists and sets may do without them
                o.plan = "stored"; }
        };
        const bool narrow = q.f.k != Filt::ALL && q.f.est < .1;  // the lists read only the events of a narrow filter: hard to beat for the newest events
        if (q.re && q.rx && q.rx->fw && !q.fz && (all || !narrow || force || rx_few()) && (!force || force > 6) && !(rx_off() & 1)) { if (drv >= 0 && (drv != q.own || total * q.f.est <= 32) && rare()) return;
            if (!all && !force && !rx_few() && s.RT) { stored = true; newest10(2); if (o.top.size() >= q.k || (drv != ROWS && from <= q.f.d0)) { o.docs = -1; return; } }  // before the ranges of rows, which take .1 to .3 ms
            P.ok = rx_plan(all ? 3000 * (u64)std::min(T, 16) : 1000, all ? 1500 * (u64)T : 600, all ? 1e9 : 5e-4); TR("covers"); if (trace) fprintf(stderr, "[%zu of %zu open, %zu ranges, %.2f ms of sets] ", P.need.size(), P.A.v.size(), P.yes.size(), P.cost * 1e3); if (P.ok && !force && !rx_few() && !P.need.empty() && narrow) P = RxPlan();  // the same
            if (P.ok && all) { by_rx(o, gc, force); return; }
            if (P.ok && P.need.empty() && (drv < 0 || q.re_implies || drv == q.own || P.ny < total)) { complete(); if (!total) { o.docs = 0; o.plan = "no match"; return; } } }
        if (rare()) return;
        if (sets && !force && q.k && alone && !plain && D().size() == 1 && C.counts && C.counts->list(got[0].z, s.HS)) if (ByClass k; by_class(gc, k)) {  // the numbers are known without the events: only the newest are looked for
            Query w = q, z = q; w.count = false; w.group.clear(); z.k = 0; Out x; Runner(s, C, w, G, E).run(x); Runner(s, C, z, G, E).by_sets(o, gc, 0); o.top = x.top; o.plan = x.plan + o.plan; return; }
        if (sets && !(plain && !gc && s.HT)) { by_sets(o, gc, force); return; } if (!P.tried) rx_drive(all ? 20000 : 1200); TR("strings"); if (trace && q.rx) fprintf(stderr, "[%s%s, total %lu] ", drv == ROWS ? "rows" : "no rows", q.rx->bw ? "" : " possible", total); if (drv == ROWS) { if (!total) { o.docs = 0; o.plan = "no match"; return; } if (rare()) return; }
        if (plain && !gc) { if (const EvRec* r = s.record(got[0].z)) { o.docs = r->docs - (all ? dead_with(D()[0]) : 0); if (!all && q.f.dead) o.docs = -1; if (!q.k) { o.plan = "stored"; return; } } }  // the number of events is stored too
        if (!stored) newest10(0);
        if (o.top.size() >= q.k && (!all || (plain && o.docs >= 0 && !gc))) { if (!all && !plain) o.docs = -1; return; }
        if (!all && (o.top.size() >= q.k || from <= q.f.d0)) { if (!plain) o.docs = -1; return; }
        if (!all && P.ok && !force) { o.docs = -1; Rows S; const double c = found.size() * 2e-7 + total * 3e-12; if (drv == ROWS && c < 5e-4 && s.X1 && from_rows(S, found, from, o.top, 1, alone_rx() ? 1e9 : 5e-4)) { o.plan += "+all rows"; return; } if (!P.need.empty() && P.full < 4e-4 && (P.yes.empty() || q.f.k == Filt::ALL) && rx_newest(o, from, 1e-3)) return; }
        Gate gate = lists(); if (trace && q.rx) { fprintf(stderr, "[%s, %zu ways, %.0f keys] ", gate.rx.on ? "lists" : "no lists", gate.rx.w.size(), gate.rx.keys); TR("ways"); } if (gate.rx.never) { o.docs = 0; o.plan = "no match"; return; }
        if (o.top.size() < q.k && from > q.f.d0) {
            if (q.re && q.rx && (!force || gate.rx.on)) { newest(o, gate, from, all, force); TR("newest"); }
            else if (table && drv >= 0 && drv != ROWS && (!force || force > 2)) turns(o, from, T);
            else if (gate.on) {  // in turns, with growing budgets: the lists, zone by zone, and the rows of the driving clause (0.5 us each)
                std::vector<std::pair<u64, u64>> R; if (drv >= 0 && s.X1 && (!gate.rx.on || total <= 20000)) R = ranges(); double b = force && force < 3 ? 1e9 : s.RT && alone ? 6e-5 : 5e-4, spent = 0; Rows S; if (force == 2 && !q.re && !q.fz) gate.prove(s, T);
                if (!R.empty() && total <= (gate.rx.on ? 20000 : 4000) && !force && from_rows(S, R, from, o.top, T, 1e9)) o.plan += "+rows"; else for (;; b = b < 3e-4 ? 5e-4 : b * 4) { const bool fin = gated(gate, from, o.top, spent > 3e-4 ? T : 1, b); TR("lists"); if (fin) { o.plan += "+lists"; break; } if (!R.empty() && from_rows(S, R, from, o.top, spent > 3e-4 || b > 3e-4 ? T : 1, b)) { TR("rows"); o.plan += "+rows"; break; } TR("rows"); if ((spent += 2 * b) > 1.5e-2 * gate.strings / T && !q.re && !q.fz && !gate.proved) { gate.prove(s, T); TR("prove"); if (gate.sure()) o.plan += " exact"; } } }
            else if (drv < 0 || !s.X1) { if (back(from, o.top, T, exact_cost(T) < 1e299 ? 1e9 * exact_cost(T) : 1e300)) o.plan += "+back"; else exact(o, from); }
            else { const std::vector<std::pair<u64, u64>> R = ranges();
                Rows S; for (double b = 1e6 * T;; b *= 4) { if (back(from, o.top, T, b)) { o.plan += "+back"; break; } if (from_rows(S, R, from, o.top, T, b * 5e-10 / T)) { o.plan += "+rows"; break; } } }
        }
        if (!all || (plain && o.docs >= 0 && !gc)) { if (!all && !plain) o.docs = -1; return; }
        if (sets) { by_sets(o, gc, force); return; }
        double many = 0; for (auto& x : q.all) many += x.size(); many = std::max(1.0, many);
        // every match: from the rows (0.5 us each, with rows.bin 5 to 20 ns) or by reading the events that pass the filter (0.13 us each, more for long ones)
        const double a = drv < 0 ? 1e300 : total * (q.re && q.rx ? 8e-7 : 5e-7), a1 = s.RT ? a / (alone && total < 30000000 ? 100 : 25) : a, b = std::max(1.0, q.f.est * (q.f.d1 - q.f.d0)) * (drv < 0 && !q.re && q.none.empty() ? 2e-9 : 1.5e-7 * many) + (q.re && q.rx && !q.rx->one ? q.f.est * (s.D[std::min(q.f.d1, n - 1)] - s.D[q.f.d0]) / (q.rx && q.rx->fw && q.rx->fw->behind ? 1.5e9 : 6e9) : 0); EvSet::P set, rest_set; double work = 1e300; const bool lists = [&] {
            if (gate.rx.on && !force) { if (a < 2e-3 && found_rest.empty()) return false; const double e = work = sample(gate), r = a1 + (drv == ROWS ? 0 : std::min<double>(total, n) * 3e-6); if (trace) fprintf(stderr, "estimates: rows %.4f, reading %.4f, lists %.4f s, ", r, b, e); return e < std::min(r, b); }
            if (force && gate.on && (drv >= 0 || gate.rx.on) && !(force == 1 && drv == ROWS)) { if (force == 2) gate.prove(s, T); return true; } if (!gate.on || drv < 0 || a < 5e-3 || (s.RT && a1 < b)) return false; if (!q.re && !q.fz && a > 3e-2 * gate.strings) gate.prove(s, T); if (!q.re && !q.fz && gate.sure()) return true;
            double best = 1e300; for (auto& c : gate.all) { double t = 0; for (auto& x : c.v) t += x.got ? x.got * 5e-7 : 1e300; best = std::min(best, t); } TR("prove"); return q.f.est * best + 1e-2 * gate.strings < a; }(), loc = !lists && a1 < b, near = loc && s.RT && gate.on && !alone && drv != ROWS && !gate.rx.on; if (near && !q.re && !q.fz && a > 3e-2 * gate.strings) gate.prove(s, T); const bool sure = gate.on && !q.re && !q.fz && gate.sure(lists ? -1 : drv); if (lists) o.plan += sure ? "|lists exact" : "|lists";
        if (loc) { o.plan += drv == ROWS ? "|all rows" : "|locate"; set = EvSet::get(n); Sets::fill(s, ranges(), *set, T, q.f.d0, q.f.d1); } else if (!lists) o.plan += "|scan";
        if (lists && !found_rest.empty()) { std::vector<u32> p; s.docs_of(found_rest.data(), found_rest.size(), p); rest_set = EvSet::get(n); for (u32 d : p) rest_set->add(d); gate.rx.plus = &rest_set->w; }
        TR("find"); std::atomic<long long> all_c{0}; std::atomic<u64> nz{0}; const u64 gn = gc ? groups_raw(*gc) : 0; std::vector<std::unique_ptr<Tally>> per(gc ? std::max(1, T) : 0);
const bool parts = lists || near || (loc && sure && gate.on); const u64 U = q.re && !loc ? 256 : 4096, za = parts ? G->zone_of(q.f.d0) : q.f.d0 / U, zb = parts ? G->zone_of(q.f.d1 - 1) : (q.f.d1 - 1) / U;  // through the lists, or by zones of 4096 events
        if (!lists) work = loc ? std::min<double>(total, n) * (alone ? 2e-8 : 3e-6) : b; const u64* const bits = set ? set->w.data() : nullptr; const auto group = [&](std::unique_ptr<Tally>& g, u64 d) { if (!g) g.reset(new Tally(gn)); add_group(*g, d, *gc); };
        nz = za; parallel(threads_for(work, T), [&](int id) { long long c = 0; Th t; std::unique_ptr<Tally> g; Gate mine; if (parts) mine = gate; std::vector<Cand> v;
          for (u64 z; (z = nz.fetch_add(1)) <= zb;) {
              if (parts) { if (cands(mine, z, 0, n, v, bits, loc ? drv : -1)) check(mine, v, loc ? drv : -1, sure, t, 1e300, [&](u64 d) { c++; if (gc) group(g, d); return true; }); continue; }
              if ((C.n && !q.f.zone_may(z * U / 4096)) || (loc && !set->z[z * U / 4096])) continue; for (u64 d = std::max(q.f.d0, z * U); d < std::min(q.f.d1, (z + 1) * U); d++) { if (loc) { if (!(bits[d >> 6] >> (d & 63) & 1)) { if (!bits[d >> 6]) d |= 63; continue; } } if (!ok(d, loc ? drv : -1, t)) continue; c++; if (gc) group(g, d); } }
          all_c += c; if (g) per[id] = std::move(g); });
        TR("check"); o.docs = all_c; Tally::merge(per, o.groups);
    }
};
// Strings with typos: the strings within k edits that occur are listed (fuzzy.hpp), which leaves a search for one of several strings; when that takes long (short strings), the newest events that
// share enough 3-byte pieces are compared in turns with it, and when few rows hold a piece of the string, those
inline void run_typos(const Shard& s, const Cols& C, Query q, const Grams* G, const Sets* E, Out& o) {
    q.re_implies = false;  // the strings found here are one more clause, of which an expression next to them knows nothing
    static const u64 few = getenv("ILOGS_TYPO_ROWS") ? strtoull(getenv("ILOGS_TYPO_ROWS"), nullptr, 10) : 4000, most = getenv("ILOGS_TYPO_STEPS") ? strtoull(getenv("ILOGS_TYPO_STEPS"), nullptr, 10) : 4000000;  // tests: 0 steps: never list
    const Col* gc = q.group.empty() ? nullptr : &C.c.at(q.group); const bool all = q.count || gc, newest = !all && q.rank.empty() && q.k; const std::shared_ptr<Fuzzy> fz = std::make_shared<Fuzzy>(*q.fz); q.fz = fz; fz->pc.clear(); Variants V(s, *fz, C.typos.get()); for (auto& x : V.pieces) fz->pc.push_back(Needle(x, s.h.C));
    if (V.none || q.f.d1 <= q.f.d0) { o.docs = 0; o.plan = "no match"; return; } Runner::Th t;
    // every event that a row of R leads to (of: the strings with these rows, and the string has to be compared at each place)
    const u64 many = s.RT && !getenv("ILOGS_TYPO_ROWS") && q.all.empty() && q.none.empty() && !q.re ? (q.rank.empty() ? 200000 : 20000) : few;  // rows whose events are read, when those need no look at the text
    typedef std::vector<std::pair<u64, u64>> Rs; const auto docs = [&](const Rs& R, const Strs* of) { std::vector<u64> r, d;
        if (s.RT && !of) { u64 n = 0; for (auto& x : R) n += x.second - x.first; if (n <= 2000) { std::vector<u32> v; s.docs_of(R.data(), R.size(), v); std::sort(v.begin(), v.end(), std::greater<u32>()); d.assign(v.begin(), std::unique(v.begin(), v.end())); return d; }
            const EvSet::P e = EvSet::get(s.h.ndocs); Sets::fill(s, R, *e, q.T); for (u64 z = e->zones(); z-- > 0;) if (e->z[z]) for (u64 i = z * 64 + 64; i-- > z * 64;) for (u64 y = e->w[i]; y; y &= ~(1ULL << (63 - __builtin_clzll(y)))) d.push_back(64 * i + 63 - __builtin_clzll(y)); return d; } for (size_t i = 0; i < R.size(); i++) { if (of) { std::vector<u64> p; s.places((const u8*)(*of)[i].data(), (*of)[i].size(), R[i].first, R[i].second, p, q.T); r.insert(r.end(), p.begin(), p.end()); } else for (u64 x = R[i].first; x < R[i].second; x++) r.push_back(x); } const int U = (int)std::min<size_t>(q.T, (r.size() + 511) / 512); std::vector<std::vector<u64>> part(std::max(U, 1));
        par(U, U, [&](size_t u, int) { const std::vector<u64> a(r.begin() + r.size() * u / U, r.begin() + r.size() * (u + 1) / U); std::string y; if (!of) { std::vector<u32> p; s.docs_of(a, p); part[u].assign(p.begin(), p.end()); return; } for (u64 x : a) { const u64 d = s.doc_of(x); { const u64 w = fz->p.size() + fz->k, b = std::max(s.D[d] + 1, x > w ? x - w : 0), e = std::min(d + 1 < s.h.ndocs ? s.D[d + 1] : s.h.n - 1, x + w); y.clear(); s.text.copy(b, e - b, y); if (!fz->near((const u8*)y.data(), y.size())) continue; } part[u].push_back(d); } });
        for (auto& x : part) d.insert(d.end(), x.begin(), x.end()); std::sort(d.begin(), d.end(), std::greater<u64>()); d.erase(std::unique(d.begin(), d.end()), d.end()); return d; };
    const auto finish = [&](const std::vector<u64>& d, const char* plan) { const Runner W(s, C, q, G); long long c = 0; o.plan = plan; std::vector<std::pair<u64, u64>> best; for (u64 x : d) if (W.ok(x, -1, t)) { c++; if (!q.rank.empty()) { best.push_back({C.c.at(q.rank).at(x), x}); continue; } if (o.top.size() < q.k) o.top.push_back(x); if (gc) o.groups[gc->at(x) / q.per]++; if (newest && o.top.size() >= q.k) return; }
        o.docs = c; std::sort(best.rbegin(), best.rend()); if (best.size() > q.k) best.resize(q.k); for (auto& x : best) { o.top.push_back(x.second); o.score.push_back(x.first); } };
    bool listed = V.run(std::min<u64>(most, V.rows <= few ? 500 + 8 * V.rows : 1000), q.T); u64 from = q.f.d1;
    if (!listed && V.rows <= few) { Rs R; for (auto& x : V.pieces) { u64 lo = 0, hi = s.h.n; for (size_t i = x.size(); i-- > 0 && lo < hi;) s.bstep((u8)x[i], lo, hi); R.push_back({lo, hi}); } q.fz = nullptr; const Strs of(V.pieces.begin(), V.pieces.end()); finish(docs(R, &of), "rare pieces"); return; }
    if (!listed) { const Runner W(s, C, q, G); const bool lists = newest && G && G->h; double b = 1e-4;  // seconds for the lists, a tenth of the time of the states so far; an event takes 50 ns or more there, so they are left out while the pieces are too rare for 10 matches
        for (u64 n = 2000;; n *= 2, b *= 2) { if (lists && (!most || V.rows * b * 2e7 > 10. * s.h.ndocs) && W.typos_first(o, from, most ? b : 1e9)) { o.plan = "pieces"; return; } if ((listed = V.run(std::min(n, most), q.T)) || n >= most) break; } }
    q.f.d1 = from; const std::vector<u64> first = o.top; q.k -= std::min(q.k, first.size()); Strs c; Rs R, R2; o.top.clear(); std::string plan = first.empty() ? "" : "pieces+";
    if (listed) { q.fz = nullptr; if (V.hits.empty()) { o.top = first; o.docs = first.empty() ? 0 : -1; o.plan = plan + "no match"; return; } for (auto& x : V.hits) { c.push_back(x.x); R.push_back({x.lo, x.hi}); }
        const auto put = [&] { o.top.insert(o.top.begin(), first.begin(), first.end()); if (!first.empty()) o.docs = -1; };
        if (V.total <= few) { finish(docs(R, nullptr), "rare"); put(); return; }
        // the newest 10 events are stored with every common string; those of the others are all found
        u64 hor = 0, rare = 0; std::vector<u64> d; std::vector<const EvRec*> rec; for (size_t i = 0; i < c.size(); i++) { u64 n; const EvRec* r = s.ht_events((const u8*)c[i].data(), c[i].size(), n); rec.push_back(r); if (!r) { R2.push_back(R[i]); rare += R[i].second - R[i].first; } }
        if (newest && rare <= std::max(2 * few, many)) { d = docs(R2, nullptr); for (auto r : rec) if (r) { for (int m = 0; m < 10 && r->top[m] != ~0u; m++) d.push_back(r->top[m]); if (r->docs > 10) hor = std::max<u64>(hor, r->top[9]); } std::sort(d.begin(), d.end(), std::greater<u64>()); d.erase(std::unique(d.begin(), d.end()), d.end());
            const Runner W(s, C, q, G); std::vector<u64> got; for (u64 x : d) if (x >= hor && got.size() < q.k && W.ok(x, -1, t)) got.push_back(x); q.k -= got.size(); q.f.d1 = std::min(q.f.d1, hor); o.top = first; o.top.insert(o.top.end(), got.begin(), got.end()); o.plan = plan + "stored"; if (!q.k || q.f.d1 <= q.f.d0) return; Out o2; q.all.push_back(c); Runner(s, C, q, G, E).run(o2); o.top.insert(o.top.end(), o2.top.begin(), o2.top.end()); o.plan += "+" + o2.plan; return; }
        if (V.total <= many) { finish(docs(R, nullptr), "rare"); put(); return; }
        q.all.push_back(c); }
    else q.all.push_back(V.pieces);
    Runner(s, C, q, G, E).run(o); o.plan = plan + o.plan; if (!first.empty()) { o.docs = -1; o.top.insert(o.top.begin(), first.begin(), first.end()); }
}
}  // namespace fsx
#include "wrank.hpp"
#include "terms.hpp"
namespace fsx {
// strings that occur and equal x when case is ignored (ASCII); false: more than most steps
static inline bool case_variants(const Shard& s, const std::string& x, u64 most, Strs& out) {
    struct St { int k; u64 lo, hi; std::string t; }; std::vector<St> st{{(int)x.size(), 0, s.h.n, ""}}; u64 steps = 0;
    while (!st.empty()) { St a = std::move(st.back()); st.pop_back(); if (!a.k) { std::reverse(a.t.begin(), a.t.end()); out.push_back(a.t); continue; } const u8 c = (u8)x[a.k - 1], alt = isalpha(c) ? c ^ 32 : c;
        for (int v = 0; v < (alt != c ? 2 : 1); v++) { if (++steps > most) return false; u64 lo = a.lo, hi = a.hi; const u8 b = v ? alt : c; s.bstep(b, lo, hi); if (lo < hi) st.push_back({a.k - 1, lo, hi, a.t + (char)b}); } }
    return true;
}
// the strings with one byte of each set that occur, found from the last set to the first. false: more than most steps or strings
static inline bool expand_sets(const Shard& s, const std::vector<std::string>& sets, u64 most, size_t keep, std::vector<std::string>& out) {
    struct St { int k; u64 lo, hi; std::string t; }; std::vector<St> st{{(int)sets.size(), 0, s.h.n, ""}}; u64 steps = 0;
    while (!st.empty()) { St a = std::move(st.back()); st.pop_back(); if (!a.k) { if (out.size() >= keep) return false; std::reverse(a.t.begin(), a.t.end()); out.push_back(a.t); continue; }
        for (char c : sets[a.k - 1]) { if (++steps > most) return false; u64 lo = a.lo, hi = a.hi; s.bstep((u8)c, lo, hi); if (lo < hi) st.push_back({a.k - 1, lo, hi, a.t + c}); } }
    return true;
}
inline bool Ranker::case_forms(const std::string& x, Strs& out) const { return case_variants(s, x, 100000, out); }
}  // namespace fsx
