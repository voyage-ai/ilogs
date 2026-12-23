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
#include "crew.hpp"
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
    std::vector<const u32*> near;  // of a value: the newest event in every 1024 rows of the text index (near.hpp), or null
    u32 at(u64 d) const { return w == 1 ? p[d] : w == 2 ? ((const uint16_t*)p)[d] : ((const uint32_t*)p)[d]; } };
struct Levels;
struct Cols {
    Region r, r2, r3; const NearHeader* nh = nullptr; std::map<std::string, Col> c; u64 n = 0; std::vector<std::pair<u32, u32>> ses;  // first and last + 1 document of every session number
    std::map<u32, std::vector<u32>> extra;  // tool code -> events that call it after another one
    static constexpr u64 Z = 4096; std::map<std::string, std::vector<std::pair<u64, u64>>> zone;  // per 4096 documents: which codes occur (code mod 64), or least and greatest number
    std::shared_ptr<Levels> levels; std::map<std::string, std::vector<u32>> best;  // the BEST events with the highest score of each classifier, newest first among equals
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
// ---- filter: And / Or / Not over tests of one field
struct Dead { std::vector<u64> bits; std::vector<u32> list; bool has(u64 d) const { return bits[d >> 6] >> (d & 63) & 1; } };  // deleted events of a segment
struct Filt {
    const Dead* dead = nullptr;  // only on the outermost filter
    enum K { ALL, AND, OR, NOT, SET, RANGE } k = ALL; std::vector<Filt> sub; const Col* col = nullptr; const std::vector<std::pair<u64, u64>>* zone = nullptr;
    std::vector<u8> lut; u64 zmask = 0, lo = 0, hi = ~0ULL; std::vector<u32> also; bool len = false; const u64* D = nullptr; u64 nd = 0, end = 0; u64 d0 = 0, d1 = ~0ULL; double est = 1; std::vector<u32> codes /* those of lut */; const u64* one = nullptr;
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
            case RANGE: return len || ((*zone)[b].second >= lo && (*zone)[b].first <= hi);
            default: return true;
        }
    }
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
                if (!zone_may(b)) { memset(m, 0, W * 8); return false; } if (len) { each([&](u64 d) { const u64 x = (d + 1 < nd ? D[d + 1] : end) - D[d] - 1; return x >= lo && x <= hi; }); break; } if ((*zone)[b].first >= lo && (*zone)[b].second <= hi) break;
                if (col->w == 4) { const u64 lim = nd > a ? std::min<u64>(nd - a, Cols::Z) : 0; const __m512i l = _mm512_set1_epi32((int)(u32)std::min<u64>(lo, ~0u)), h = _mm512_set1_epi32((int)(u32)std::min<u64>(hi, ~0u)); if (lo > ~0u) { memset(m, 0, W * 8); return false; }
                    for (u64 i = 0; i < lim; i += 16) { u64& x = m[i / 64]; const u32 y = x >> (i & 63) & 0xFFFF; if (!y) continue; const __m512i v = _mm512_maskz_loadu_epi32((__mmask16)y, col->p + 4 * (a + i)); x &= ~((u64)(y & (u32) ~(_mm512_mask_cmpge_epu32_mask((__mmask16)y, v, l) & _mm512_mask_cmple_epu32_mask((__mmask16)y, v, h))) << (i & 63)); } }
                else each([&](u64 d) { const u64 x = col->at(d); return x >= lo && x <= hi; });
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
                if (len) for (u32 i = 0; i < W; i++) { u64 x = 0; for (u32 j = 64 * i; j < std::min(n, 64 * i + 64); j++) x |= (u64)test_len(a + j) << (j & 63); o[i] = x; } else { const u64 L = lo, H = hi; const auto in = [L, H](u64 x) { return x >= L && x <= H; };
                if (col->w == 4) { const u32 l = (u32)std::min<u64>(L, ~0u), h = (u32)std::min<u64>(H, ~0u); if (L > ~0u) { for (u32 i = 0; i < W; i++) o[i] = 0; } else each<u32>((const u32*)col->p + a, n, o, [l, h](u32 x) { return (x >= l) & (x <= h); }); } else if (col->w == 1) each<u8>(col->p + a, n, o, in); else each<uint16_t>((const uint16_t*)col->p + a, n, o, in); }
        }
        last(); if (dead) for (u32 i = 0; i < W; i++) o[i] &= ~from(dead->bits.data(), i);
        u64 any = 0; for (u32 i = 0; i < W; i++) any |= o[i]; return any; }
    void fetch(u64 a) const { if (k == SET) { if (!col->bm.empty() && codes.size() <= 16) for (u32 c : codes) if (!col->bm[c].empty()) for (u32 o = 0; o <= 64; o += 8) __builtin_prefetch(&col->bm[c][(a >> 6) + o]); } else for (auto& s : sub) s.fetch(a); }  // prefetch only: may point behind the end
    template <class V, class F> static void each(const V* p, u32 n, u64* o, F f) { for (u32 i = 0; i < n; i += 64) { u8 b[64]; const u32 m = std::min(64u, n - i); if (m == 64) for (u32 j = 0; j < 64; j++) b[j] = f(p[i + j]); else { memset(b, 0, 64); for (u32 j = 0; j < m; j++) b[j] = f(p[i + j]); } o[i >> 6] = _mm512_test_epi8_mask(_mm512_loadu_si512(b), _mm512_loadu_si512(b)); } }
    bool test_len(u64 d) const { const u64 x = (d + 1 < nd ? D[d + 1] : end) - D[d] - 1; return x >= lo && x <= hi; }
    void finish(u64 n) {  // documents that can match lie in [d0, d1); est: guess of the share that does
        d1 = std::min(d1, n); for (auto& s : sub) s.finish(n);  if (k == SET) { nd = n; one = codes.size() == 1 && !col->bm.empty() && !col->bm[codes[0]].empty() ? col->bm[codes[0]].data() : nullptr; }
        if (k == AND) { for (auto& s : sub) { d0 = std::max(d0, s.d0); d1 = std::min(d1, s.d1); est = std::min(est, s.est); } if (d1 < d0) d1 = d0; }
        if (k == OR && !sub.empty()) { d0 = n; d1 = 0; est = 0; for (auto& s : sub) { d0 = std::min(d0, s.d0); d1 = std::max(d1, s.d1); est += s.est; } est = std::min(est, 1.0); if (d1 < d0) d1 = d0; }
        if (k == NOT) est = 1 - sub[0].est;
    }
};
}  // namespace fsx
#include "regex.hpp"
#include "rx.hpp"
namespace fsx {
// ---- the query on one shard
typedef std::vector<std::string> Strs;
}  // namespace fsx
#include "fuzzy.hpp"
namespace fsx {
}  // namespace fsx
#include "gate.hpp"
#include "newest.hpp"
namespace fsx {
struct Query { std::shared_ptr<Fuzzy> fz; std::string rank; std::vector<Strs> all; Strs none; std::shared_ptr<Regex> re; std::shared_ptr<Rx> rx; bool re_implies = false; Filt f; size_t k = 10; bool count = false; std::string group; u64 per = 1; int T = 1; };
struct Out { std::vector<u64> score; std::vector<u64> top; long long docs = -1; std::map<u64, u64> groups; std::string plan; };
inline const Grams NOGRAMS; inline const Sets NOSETS;
struct Runner {
    const Shard& s; const Cols& C; const Query& q; int drv = -1; u64 n; const Grams* G = nullptr; const Sets* E = &NOSETS; std::vector<std::vector<Needle>> all_n; std::vector<Needle> none_n;
    std::vector<u64> occ; std::vector<One> got; u64 total = 0;  // of the driving clause: matches and stored events per string
    Runner(const Shard& s, const Cols& C, const Query& q, const Grams* G = nullptr, const Sets* E = nullptr) : s(s), C(C), q(q), n(s.h.ndocs), G(G), E(E ? E : &NOSETS) { for (auto& c : q.all) { all_n.emplace_back(); for (auto& x : c) all_n.back().push_back(needle(x)); } for (auto& x : q.none) none_n.push_back(Needle(x, s.h.C)); }
    Needle needle(const std::string& x) const { return !x.empty() && ((u8)x[0] == 0xFF || (u8)x.back() == 0xFF || (u8)x.back() == 0xFA) ? Needle(x, nullptr) : Needle(x, s.h.C); }
    struct Th { std::string own; std::unique_ptr<Regex::Th> re; std::unique_ptr<RxDfa> dfa; RxGate::Spans at; };
    static constexpr int ROWS = 1 << 20; std::vector<std::pair<u64, u64>> found;  // the driving clause can be the rows of all matches of the regular expression (rx_rows)
    bool matches(const u8* p, u64 len, Th& t, const Gate* g = nullptr, u32 u = 0, u64 d = 0) const {  // the regular expression; g, u: only where the lists allow a match
        if (!q.rx) { if (!t.re) t.re.reset(new Regex::Th(*q.re)); return q.re->test(p, len, *t.re); } if (q.rx->one || q.rx->any || q.rx->never) return q.rx->any || (q.rx->one && len > 0); if (!t.dfa) t.dfa.reset(new RxDfa(*q.rx->fw)); if (!g || !g->rx.on) return t.dfa->run(p, 0, len, len);
        g->rx.spans(d, u, g->end(u), len, g->G->h->part, t.at); for (auto& x : t.at) if (t.dfa->run(p, x.first, x.second, len)) return true; return false; }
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
        std::sort(d.begin(), d.end(), std::greater<u64>()); d.erase(std::unique(d.begin(), d.end()), d.end()); return d;
    }
    // newest matches before document `from`: reading events back, checking the fields first. false: budget (bytes of text, or fields at 16 bytes each) used up
    bool back(u64& from, std::vector<u64>& out, int most, double budget) const {
        double used = 0; const u64 stop = q.f.d0;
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
        typedef Rows::It It; auto& h = S.h; auto &found = S.found, &seen = S.seen; size_t& batch = S.batch; const double t0 = now(); const size_t want = q.k - out.size();
        if (!S.begun) { u64 blocks = 0; for (auto& x : R) blocks += (x.second - x.first) / 4096; if (blocks * 1e-8 > budget) return false; S.begun = true; batch = 4 * T;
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
#pragma omp parallel for schedule(static, 1) num_threads(U) if (U > 1)
            for (int u = 0; u < U; u++) { std::vector<u32> p; const size_t a = r.size() * u / U; s.docs_of(&r[a], r.size() * (u + 1) / U - a, p); for (u64 d : p) if (d < from && d >= bar) part[u].push_back(d); }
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
    void turns(Out& o, u64 from, int T) {
        static const int force = getenv("ILOGS_PLAN") ? atoi(getenv("ILOGS_PLAN")) : 0; const bool one = q.all.size() == 1 && q.none.empty() && !q.re && !q.fz; Gate g(s, *G, q.all, q.none);
        if (one && C.nh && C.nh->n == s.h.n && (force < 3 || force > 5)) {  // a common value of a field: the newest event with it in every 1024 rows tells which few to read
            const Ranges R = ranges(q.all[0]); std::vector<const u32*> N; u64 c = 0; Direct D(s.RT, q.f, s.X1, s.X2, {}, 1); if (Direct::values(q.f, N, c) && (force > 5 || Direct::worth(R))) { std::vector<u64> v; u64 f = q.f.d1; const bool all = D.near(R, N, C.nh->n1, f, q.k, force == 7 ? 0 : force ? 1e9 : 3e-4, v); if (all || f < from) { o.top = v; from = f; o.plan += "+near"; if (all) return; } } }
        if (one) {  // stretches of events, from the newest, each by the way that was faster so far
            Direct D(s.RT, q.f, s.X1, s.X2, ranges(q.all[0]), T); Scan S(g, q.f, C.n); double tl = 0, td = 0, rl = 0, rd = 0; const u64 d0 = q.f.d0; size_t w = 4; bool l = false, d = false;  // tl, td: seconds so far; rl, rd: seconds per event in the last turn; w: place in the sample
            while (from > d0 && o.top.size() < q.k) { const u64 was = from; const double t0 = now(), all = 5e-5 + tl + td; u64 cut = d0;
                if (force != 4 && force != 3 && D.cost() > all) { if (D.some.empty()) D.sample(); const size_t a = std::partition_point(D.some.begin(), D.some.end(), [&](u32 x) { return x >= from; }) - D.some.begin(); if (a + w < D.some.size()) cut = std::max<u64>(D.some[a + w], d0); if (cut >= from) cut = from - 1; if (cut == d0) w = D.some.size(); }
                const double open = (cut == d0 ? D.blocks : w * D.each) * Direct::OPEN; const bool turn = force == 4 || (force != 3 && (open > 2 * all || (tl < td / 3 ? true : td < tl / 4 ? false : rl < std::min(rd, D.cost() / (from - d0 + 1)))));
                if (turn) { newest(S, g, from, d0, o.top, T, force == 4 ? 1e9 : std::max(5e-5, (tl + td) / 2), force ? 1 : tl + td); l = true; const double t = now() - t0; tl += t; rl = t / (was - from + 1); }
                else { D.window(cut, from, q.k - o.top.size(), o.top); from = cut; w *= 4; d = true; const double t = now() - t0; td += t; rd = t / (was - from + 1); } }
            if (l) o.plan += "+lists"; if (d) o.plan += "+direct"; return; }
        // several conditions: stretches of events, from the newest; in turns through the lists alone, and with the exact events of those strings for which they cost little there
        struct Str { std::unique_ptr<Direct> D; int i; bool a; }; std::vector<Str> v; for (int i = 0; i < (int)(q.all.size() + q.none.size()); i++) { const bool a = i < (int)q.all.size(); v.push_back({std::unique_ptr<Direct>(new Direct(s.RT, q.f, s.X1, s.X2, ranges(a ? q.all[i] : Strs{q.none[i - q.all.size()]}), T)), a ? i : i - (int)q.all.size(), a}); }
        size_t A = 0; for (size_t i = 0; i < v.size(); i++) if (v[i].a && (!v[A].a || v[i].D->rows < v[A].D->rows)) A = i;  // the rarest one that must occur
        double tl = 0, td = 0, rl = 0, rd = 0; const u64 d0 = q.f.d0; bool l = false, d = false;
        while (from > d0 && o.top.size() < q.k) { const u64 was = from; const double t0 = now(), all = 1e-4 + tl + td; const u64 cut = force == 4 ? from : force == 3 ? d0 : v[A].D->reach(from, d0, all / 2); std::vector<char> have(q.all.size(), 0), haven(q.none.size(), 0); std::vector<Marks::P> keep; std::vector<Scan::Set> sets;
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
    mutable std::vector<std::pair<u64, u64>> found_rest; Gate lists() const { if (!q.re || !q.rx) return Gate(s, G ? *G : NOGRAMS, q.all, q.none); RxGate x; if (G && q.rx->fw && !(rx_off() & 2)) x.open(*G, q.rx->T, q.rx->behind, q.rx->pairs);
        if (x.on && !x.rest.empty()) { found_rest.clear(); const auto b = q.rx->some(x.rest, s.h.C); if (!b || !s.X1 || !q.rank.empty() || !rx_rows(s, *b, q.count || !q.group.empty() ? 20000 : 4000, found_rest)) { x.on = false; found_rest.clear(); } }  // the other alternatives: all their rows, or no lists
        Gate g(s, G ? *G : NOGRAMS, x.on && q.re_implies ? std::vector<Strs>() : q.all, q.none); if (x.on || x.never) { g.on |= x.on; g.rx = std::move(x); } return g; }
    static int rx_off() { static const int v = getenv("ILOGS_RX") ? atoi(getenv("ILOGS_RX")) : 0; return v; }  // tests: 1: not the rows of all matches, 2: not the lists of the expression
    std::vector<std::pair<u64, u64>> ranges() const { if (drv == ROWS) return found; std::vector<std::pair<u64, u64>> R; for (size_t i = 0; i < D().size(); i++) { u64 lo, hi; if (occ[i] && rows((int)i, lo, hi)) R.push_back({lo, hi}); } return R; }
    // all matches of the regular expression as rows, if there are few different ones; they drive the query unless a clause next to the expression is rarer
    void rx_drive(u64 steps) { if (!q.re || !q.rx || !q.rx->bw || rx_off() & 1) return; found.clear(); if (!rx_rows(s, *q.rx->bw, steps, found)) return; u64 t = 0; for (auto& x : found) t += x.second - x.first; if (drv < 0 || q.re_implies || t < total) { drv = ROWS; total = t; } }
    // seconds on one thread to look at all events through the lists, from every 300th zone
    double sample(const Gate& gate) const { Gate g = gate; g.rx.plus = nullptr; std::vector<Cand> v; const u64 z0 = G->zone_of(q.f.d0), z1 = G->zone_of(q.f.d1 - 1) + 1, st = std::max<u64>(1, (z1 - z0) / 37); double t = 0, n = 0; Th th; for (u64 z = z0 + st / 2; z < z1; z += st) { const double a = now(); if (cands(g, z, 0, ~0ULL, v)) { std::vector<Cand> w(v.begin(), v.begin() + std::min<size_t>(v.size(), 32)); const double b = now(); check(g, w, -1, false, th, 1e300, [](u64) { return true; }); t += b - a + (now() - b) * v.size() / w.size(); } else t += now() - a; n++; } return n ? t / n * (z1 - z0) : 0; }
    void add_group(std::vector<u64>& g, u64 d, const Col& c) const { const u64 x = c.at(d) / q.per; if (x < g.size()) g[x]++; }
    // the k best events for a classifier through the lists: one by one from the best, or first the candidates among the best 2^20. false: fewer than k found
    bool leveled(Out& o, const Gate& gate, const Col& c, const std::vector<u32>& best, const Levels::Of& L) const {
        const u64 z0 = G->zone_of(q.f.d0), z1 = G->zone_of(q.f.d1 - 1); static const int force = getenv("ILOGS_PLAN") ? atoi(getenv("ILOGS_PLAN")) : 0; for (auto& x : gate.all) if (x.v.empty()) return false;
        double docs = 0; for (size_t i = 0; i < D().size(); i++) { u64 c; const EvRec* r = occ[i] ? s.ht_events((const u8*)D()[i].data(), D()[i].size(), c) : nullptr; docs += r ? r->docs : occ[i]; } const double need = q.k * (double)n / std::max(1.0, docs * q.f.est);  // events to look at until k are found, when scores and strings have nothing to do with each other
        Gate g = gate; Th t; const auto put = [&](u64 d) { o.top.push_back(d); o.score.push_back(c.at(d)); };
        if (force ? force == 1 : need < 32768) { const size_t N = best.size(), m = force ? N : std::min<size_t>(N, (size_t)(4 * need) + 256); const auto& k = g.all[0].v[0].c; const size_t nk = std::min<size_t>(k.size(), 2);
            for (size_t i = 0; i < m && o.top.size() < q.k; i++) { if (i + 16 < m) for (size_t j = 0; j < nk; j++) if (!k[j].z) __builtin_prefetch(k[j].o + (L.at[i + 16] >> 12)); if (i + 8 < m) for (size_t j = 0; j < nk; j++) Grams::ahead(k[j], L.at[i + 8] >> 12);
                const u64 d = best[i]; if (d < q.f.d0 || d >= q.f.d1 || !q.f.test(d) || !g.event(L.at[i] >> 12, L.at[i] & (GZ - 1)) || !gate_ok(g, {d, L.at[i] & (GZ - 1)}, -1, false, t)) continue; put(d); }
            if (o.top.size() >= q.k) { o.plan = "best lists"; return true; } o.top.clear(); o.score.clear(); }
        if (need > Levels::most && !force) return false; std::vector<u64> v; const int T = (int)std::min<u64>(q.T, (z1 - z0) / 64 + 1);
#pragma omp parallel num_threads(T) if (T > 1)
        { Gate h = g; std::vector<u64> w; Gate::Map m; const auto& k = h.all[0].v[0].c; const size_t nk = std::min<size_t>(k.size(), 3);
#pragma omp for schedule(dynamic, 32)
          for (u64 y = 0; y <= z1 - z0; y++) { const u64 z = z1 - y; const u64* P = &L.parts[z * GW]; if (z >= 6) { for (size_t i = 0; i < nk; i++) Grams::ahead(k[i], z - 6); __builtin_prefetch(P - 6 * GW); } if (!h.zone(z, m.data(), -1, P)) continue;
              u64 d = G->first[z]; for (u32 i = 0; i < GW; i++) { for (u64 x = m[i]; x; x &= x - 1) { const u64 e = d + __builtin_popcountll(h.st[i] & ((x & -x) - 1)); if (e >= q.f.d0 && e < q.f.d1 && q.f.test(e)) w.push_back((u64)c.at(e) << 32 | e); } d += __builtin_popcountll(h.st[i]); } }
#pragma omp critical
          v.insert(v.end(), w.begin(), w.end()); }
        std::make_heap(v.begin(), v.end()); while (o.top.size() < q.k && o.top.size() + v.size() >= q.k) { if (v.empty()) break; std::pop_heap(v.begin(), v.end()); const u64 d = v.back() & 0xFFFFFFFF; v.pop_back(); const u64 z = G->zone_of(d); const u32 u = Gate::start(G->starts + z * GW, d - G->first[z]); if (g.event(z, u) && gate_ok(g, {d, u}, -1, false, t)) put(d); }
        if (o.top.size() >= q.k) { o.plan = "best 2^20"; return true; } o.top.clear(); o.score.clear(); return false; }
    // the k events with the highest value of a number field (newest first among equals) that meet all conditions: 4096 events at a time, highest maximum first
    void ranked(Out& o) const {
        const Col& c = C.c.at(q.rank); const auto& z = C.zone.at(q.rank); std::vector<std::pair<u64, u64>> ord; if (q.f.d1 <= q.f.d0) { o.docs = 0; return; }
        Gate gate = this->lists(); if (gate.rx.never) { o.docs = 0; return; }
        static const bool force = getenv("ILOGS_PLAN"); const bool lists = gate.on && (total > 4000 || drv < 0 || force);
        if (lists && !gate.rx.on && C.best.count(q.rank) && C.levels && C.levels->of.count(q.rank) && leveled(o, gate, c, C.best.at(q.rank), C.levels->of.at(q.rank))) return;
        if (!lists && C.best.count(q.rank)) {  // the highest scores of all events, while matches are frequent enough among them
            const std::vector<u32>& B = C.best.at(q.rank); const bool words = !q.all.empty() || !q.none.empty() || q.re || q.fz; const double t1 = now() + (words ? 1e-2 : 1); if (drv < 0 || total > 20 * q.k * (n / Cols::BEST + 1) / 10) {
                Th t; size_t i = 0; for (; i < B.size() && o.top.size() < q.k; i++) { if (words && i % 16 == 15 && now() > t1) break; if (i + 8 < B.size()) __builtin_prefetch(&s.D[B[i + 8]]); if (ok(B[i], -1, t)) { o.top.push_back(B[i]); o.score.push_back(c.at(B[i])); } }
                o.plan = "best"; if (o.top.size() >= q.k || (i == B.size() && i == n)) return; o.top.clear(); o.score.clear(); } }
        if (lists) {  // the lists: the highest score of a candidate in every zone, then the zones from the highest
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
    bool typos_first(Out& o, u64& from, double budget) const { if (!G || !G->h || q.f.d1 <= q.f.d0) return false; Gate g(s, *G, q.all, q.none); g.fuzzy(*q.fz); if (!g.fz) return false; const double e = now() + budget; return gated(g, from, o.top, 1, budget / 8) || gated(g, from, o.top, q.T, e - now()); }
    // ---- exact counts from the sets of events (sets.hpp)
    // f(zone, bitmap of its events in a that pass the filter), in parallel; a null: all events; keep: also takes the others out of a
    static void fields(const Filt& f, std::vector<const Col*>& o) { if (f.col) o.push_back(f.col); for (auto& s : f.sub) fields(s, o); }
    template <class F> void zones(EvSet* a, bool filter, int T, F f, const Col* gc = nullptr) const {
        std::vector<const Col*> use; if (a) { if (filter) fields(q.f, use); if (gc) use.push_back(gc); }  // fetched ahead for the events of a
        std::vector<u32> v; if (q.f.d1 <= q.f.d0 && filter) { if (a) a->clear(); return; } const u64 z0 = filter ? q.f.d0 / Cols::Z : 0, z1 = filter ? (q.f.d1 - 1) / Cols::Z : (n - 1) / Cols::Z; const bool test = filter && (q.f.k != Filt::ALL || q.f.dead);
        if (a) { for (u64 b = 0; b < a->zones(); b++) if (a->z[b]) v.push_back((u32)b); } else for (u64 b = z0; b <= z1; b++) if (!test || q.f.zone_may(b)) v.push_back((u32)b);
        par(v.size() < 512 ? 1 : T, (v.size() + 63) / 64, [&](size_t job, int who) { for (size_t i = job * 64; i < std::min(v.size(), job * 64 + 64); i++) { if (a && i + 6 < v.size()) { const u64 p = v[i + 6], *m = &a->w[p * 64]; if (!use.empty()) for (u64 y = nonzero(m); y; y &= y - 1) { const u64 d = p * Cols::Z + 64 * __builtin_ctzll(y); const int j = __builtin_ctzll(m[__builtin_ctzll(y)]); for (const Col* c : use) __builtin_prefetch(c->p + (d + j) * c->w); } else __builtin_prefetch(m); }
            const u64 b = v[i]; u64 own[64]; u64* m = own; if (a) m = &a->w[b * 64]; else memset(own, 255, sizeof own); bool any = b >= z0 && b <= z1;
            if (any && filter && (b == z0 || b == z1)) for (u64 j = 0; j < 64; j++) { const u64 d = b * Cols::Z + 64 * j; if (d + 64 <= q.f.d0 || d >= q.f.d1) m[j] = 0; else { if (d < q.f.d0) m[j] &= ~0ULL << (q.f.d0 - d); if (d + 64 > q.f.d1) m[j] &= ~0ULL >> (d + 64 - q.f.d1); } }
            if (any && test) any = nonzero(m) && q.f.mask(b, m); if (!any) { if (a) { memset(m, 0, 512); a->z[b] = 0; } continue; } f(b, m, who); } }); }
    // events of a zone per value of a field
    void add_groups(std::vector<u64>& g, u64 b, const u64* m, const Col& c) const {
        const u64 a = b * Cols::Z; if (q.per != 1 || c.w > 2) { for (u64 y = nonzero(m); y; y &= y - 1) { const int i = __builtin_ctzll(y); for (u64 x = m[i]; x; x &= x - 1) add_group(g, a + 64 * i + __builtin_ctzll(x), c); } return; }
        const u64 ones = nonzero(m); u32 left = 0; for (int i = 0; i < 64; i++) left += __builtin_popcountll(m[i]); if (left <= 200) { for (u64 y = ones; y; y &= y - 1) { const int i = __builtin_ctzll(y); for (u64 x = m[i]; x; x &= x - 1) g[c.at(a + 64 * i + __builtin_ctzll(x))]++; } return; }
        u64 r[64]; memcpy(r, m, sizeof r); int at = 0; const u64 lim = std::min<u64>(Cols::Z, n - a);
        while (left > 200 && lim == Cols::Z) { while (!r[at]) at++; const u32 v = c.at(a + 64 * at + __builtin_ctzll(r[at])); u32 k = 0;  // one value at a time while many events are left
            for (int i = at; i < 64; i++) { if (!r[i]) continue; const u8* p = c.p + (a + 64 * i) * c.w; const u64 y = r[i] & (c.w == 1 ? _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p), _mm512_set1_epi8((char)v)) : (u64)_mm512_cmpeq_epi16_mask(_mm512_loadu_si512(p), _mm512_set1_epi16((short)v)) | (u64)_mm512_cmpeq_epi16_mask(_mm512_loadu_si512(p + 64), _mm512_set1_epi16((short)v)) << 32); k += __builtin_popcountll(y); r[i] ^= y; } g[v] += k; left -= k; if (k < 40) break; }
        for (int i = at; i < 64; i++) for (u64 x = r[i]; x; x &= x - 1) g[c.at(a + 64 * i + __builtin_ctzll(x))]++; }
    // number of events that pass a test of one field, or its opposite, from the numbers per value; deleted ones included
    bool known(const Filt& f, u64& c) const { if (f.k == Filt::NOT) { if (!known(f.sub[0], c)) return false; c = n - c; return true; } if (f.k == Filt::ALL) { c = n; return true; } if (f.k != Filt::SET || f.col->count.empty()) return false;
        c = 0; for (u32 x : f.codes) c += f.col->count[x]; u32 last = ~0u; for (u32 d : f.also) { if (d != last && !f.lut[f.col->at(d)]) c++; last = d; } return true; }
    void by_sets(Out& o, const Col* gc, int force) const {
        if (drv < 0 && q.none.empty() && !gc && !q.k && !force && (!q.f.dead || q.f.dead->list.size() < 100000)) { Filt f = q.f; f.dead = nullptr; u64 c; if (known(f, c)) { if (q.f.dead) for (u32 d : q.f.dead->list) c -= f.test(d); o.docs = c; o.plan += "|numbers"; return; } }
        struct Part { int id; bool no; std::vector<std::pair<u64, u64>> R; double cost = 0; }; std::vector<Part> v; const int T = q.T; static const bool trace = getenv("ILOGS_TRACE"); double tr = trace ? now() : 0; const auto TR = [&](const char* w, u64 x) { if (trace) { const double y = now(); fprintf(stderr, "%s %.2f ms (%lu), ", w, (y - tr) * 1e3, x); tr = now(); } };
        o.docs = 0; const auto part = [&](int id, bool no, const Strs& c) { Part p; p.id = id; p.no = no; for (auto& x : c) { u64 lo, hi; if (x.empty()) { p.R.assign(1, {0, s.h.n}); p.cost = 0; break; } if (no && x.find_first_of("\xff\xfa") != std::string::npos) continue; if (rows(x, lo, hi)) { p.R.push_back({lo, hi}); p.cost += E->cost(lo, hi, (bool)s.RT); } } return p; };
        const auto whole = [&](const Part& p) { return p.R.size() == 1 && p.R[0].second - p.R[0].first == s.h.n; };
        for (int i = 0; i < (int)q.all.size(); i++) { Part p = part(i, false, q.all[i]); if (p.R.empty()) return; if (!whole(p)) v.push_back(std::move(p)); } for (int i = 0; i < (int)q.none.size(); i++) { Part p = part(i, true, {q.none[i]}); if (whole(p)) return; if (!p.R.empty()) v.push_back(std::move(p)); }
        std::sort(v.begin(), v.end(), [](const Part& a, const Part& b) { return a.no != b.no ? a.no < b.no : a.cost < b.cost; }); TR("rows", v.size()); EvSet::P a; std::atomic<u64> left{0}; const auto tell = [&](u64, const u64* m, int) { u64 c = 0; for (int i = 0; i < 64; i++) c += __builtin_popcountll(m[i]); left += c; };
        if (!v.empty()) { a = EvSet::get(n); size_t i = 0; const double few = std::min<double>(q.f.est * n, (double)(q.f.d1 - q.f.d0)); const bool fields = force == 6 || (!force && !v[0].no && few * 3e-6 < v[0].cost);  // the filter leaves few events: from those
            if (fields) { zones(nullptr, true, T, [&](u64 b, const u64* m, int) { memcpy(&a->w[b * 64], m, 512); a->z[b] = 1; }); TR("fields", 0); } else if (!v[0].no) { E->fill(s, v[0].R, *a, T); i = 1; TR("first", v[0].R.size()); } else for (u64 b = 0; b < a->zones(); b++) { a->z[b] = 1; for (u64 d = b * 64; d < b * 64 + 64; d++) a->w[d] = d * 64 + 64 <= n ? ~0ULL : d * 64 >= n ? 0 : ~0ULL >> (64 - (n & 63)); }
            Query rest; bool parts = false; o.plan += "|sets"; if (v.size() > 1 || v[0].no || fields) { zones(a.get(), true, T, tell); TR("filter", left); std::sort(v.begin() + i, v.end(), [](const Part& a, const Part& b) { return a.cost < b.cost; }); }
            for (; i < v.size() && left; i++) {  // what is left of the events is read when that takes less time than the set of the next string
                u64 seen = 0, len = 0; for (u64 b = a->zones(); b-- > 0 && seen < 64;) if (a->z[b]) for (int j = 63; j >= 0; j--) if (const u64 x = a->w[b * 64 + j]) { const u64 d = b * 4096 + 64 * j + 63 - __builtin_clzll(x); len += (d + 1 < n ? s.D[d + 1] : s.h.n) - s.D[d]; seen++; break; }
                const bool wide = len > 8000 * seen && G && G->h; const double read = left * (wide ? 2e-6 : 5e-7 + 1e-10 * len / std::max<u64>(1, seen)); if (force == 4 || force == 5 || (!force && read < v[i].cost)) { for (; i < v.size(); i++) if (v[i].no) rest.none.push_back(q.none[v[i].id]); else rest.all.push_back(q.all[v[i].id]); parts = wide || (force == 5 && G && G->h); break; }
                EvSet::P b = EvSet::get(n); E->fill(s, v[i].R, *b, T); TR("next", v[i].R.size()); const bool no = v[i].no; left = 0; zones(a.get(), false, T, [&](u64 z, u64* m, int w) { if (!b->z[z]) { if (no) tell(z, m, w); else { memset(m, 0, 512); a->z[z] = 0; } return; } u64 any = 0; const u64* y = &b->w[z * 64]; for (int j = 0; j < 64; j++) any |= m[j] &= no ? ~y[j] : y[j]; if (any) tell(z, m, w); else a->z[z] = 0; }); TR("and", left); }
            if (left && (!rest.all.empty() || !rest.none.empty())) { const Runner r(s, C, rest, G); rest.f.finish(n); std::vector<u32> d; for (u64 b = 0; b < a->zones(); b++) if (a->z[b]) for (u64 j = b * 64; j < b * 64 + 64; j++) for (u64 x = a->w[j]; x; x &= x - 1) d.push_back((u32)(j * 64 + __builtin_ctzll(x))); const Gate gate(s, G ? *G : NOGRAMS, rest.all, rest.none); const int U = d.size() < 32 ? 1 : T;
                if (parts && (gate.on || rest.all.empty())) {  // long events: only the parts of them that may hold the strings
                    std::vector<u32> zs; for (u32 x : d) { if (zs.empty() || x >= G->first[zs.back() + 1]) zs.push_back((u32)G->zone_of(x)); } std::vector<std::vector<u32>> good(zs.size()); const u64* bits = a->w.data(); const bool sure = gate.sure();
                    struct Own { std::unique_ptr<Gate> g; Th t; std::vector<Cand> c; }; std::vector<Own> own(U);
                    par(U, zs.size(), [&](size_t j, int who) { Own& w = own[who]; if (!w.g) w.g.reset(new Gate(gate)); if (r.cands(*w.g, zs[j], 0, n, w.c, bits)) r.check(*w.g, w.c, -1, sure, w.t, 1e300, [&](u64 x) { good[j].push_back((u32)x); return true; }); });
                    a->clear(); for (auto& y : good) for (u32 x : y) a->add(x); o.plan += "+parts"; TR("parts", d.size()); d.clear(); }
                std::vector<u8> bad(d.size());
                std::vector<Th> ths(U); par(U, (d.size() + 7) / 8, [&](size_t i, int who) { for (size_t j = i * 8; j < std::min(d.size(), i * 8 + 8); j++) { if (j + 8 < d.size()) __builtin_prefetch(&s.D[d[j + 8]]); bad[j] = !r.text_ok(d[j], -1, ths[who]); } });
                if (!d.empty()) { for (size_t j = 0; j < d.size(); j++) if (bad[j]) a->w[d[j] >> 6] &= ~(1ULL << (d[j] & 63)); o.plan += "+read"; TR("read", d.size()); } } }
        else o.plan += "|fields";
        const u64 gn = gc ? groups_of(*gc) : 0; std::vector<u64> tot(gn, 0); std::vector<std::vector<u64>> per(gc ? std::max(T, 1) : 0); std::atomic<u64> c{0}; if (q.k) o.top.clear(); std::mutex mu; std::vector<std::pair<u64, u32>> has;
        zones(a.get(), true, T, [&](u64 b, const u64* m, int who) { u32 k = 0; for (int i = 0; i < 64; i++) k += __builtin_popcountll(m[i]); if (!k) return; c.fetch_add(k, std::memory_order_relaxed); if (gc) { auto& g = per[who]; if (g.empty()) g.assign(gn, 0); add_groups(g, b, m, *gc); } if (q.k) { std::lock_guard<std::mutex> l(mu); has.push_back({b, k}); } }, gc);
        if (q.k) { std::sort(has.rbegin(), has.rend()); for (auto& h : has) { if (o.top.size() >= q.k) break; u64 own[64]; const u64* m = own; if (a) m = &a->w[h.first * 64]; else { for (u64 i = 0; i < 64; i++) { own[i] = 0; for (u64 j = 0; j < 64; j++) { const u64 d = h.first * 4096 + 64 * i + j; if (d >= q.f.d0 && d < q.f.d1 && q.f.test(d)) own[i] |= 1ULL << j; } } }
            for (int i = 63; i >= 0; i--) for (u64 x = m[i]; x && o.top.size() < q.k;) { const int j = 63 - __builtin_clzll(x); x ^= 1ULL << j; o.top.push_back(h.first * 4096 + 64 * i + j); } } }
        o.docs = c; for (auto& g : per) for (size_t i = 0; i < g.size(); i++) tot[i] += g[i]; for (u64 i = 0; i < gn; i++) if (tot[i]) o.groups[i] = tot[i]; if (a && T > 1 && c > 200000) a->clear(T); TR("tally", c);
    }
    u64 groups_of(const Col& c) const { u64 m = c.values.size(); if (c.values.empty()) for (auto& z : C.zone.at(q.group)) m = std::max(m, z.second / q.per + 1); if (m > 50000000) throw std::runtime_error("too many groups: use a coarser step"); return m; }
    // The newest events of a regular expression: in turns, with growing budgets, first on one thread: the lists (or reading all events back), the rows of all matches or of the driving clause
    void newest(Out& o, Gate& gate, u64& from, bool all, bool force) {  // force: only the lists
        std::vector<u64> also; if (!found_rest.empty()) { Rows S; const int d = drv; drv = ROWS; std::swap(found, found_rest); from_rows(S, found, from, also, q.T, 1e9); std::swap(found, found_rest); drv = d; if (also.size() + o.top.size() >= q.k) { std::vector<u64> x(o.top); x.insert(x.end(), also.begin(), also.end()); std::sort(x.begin(), x.end(), std::greater<u64>()); x.erase(std::unique(x.begin(), x.end()), x.end()); } }
        const char* w = nullptr; Rows S; const bool few = drv >= 0 && s.X1 && total <= 2000; std::vector<std::pair<u64, u64>> R; if (drv >= 0 && s.X1) R = ranges(); int T = force ? q.T : 1; bool turn = !few || force;
        static const bool trace = getenv("ILOGS_TRACE"); const double t0 = now(); const auto say = [&](const char* x) { if (trace) fprintf(stderr, "(%s %.1f: %zu) ", x, (now() - t0) * 1e3, o.top.size()); };
        for (double b = force ? 1e9 : few ? 2e-3 : 5e-4; !w; b *= 4) {
            if (turn && (gate.on ? gated(gate, from, o.top, T, b) : back(from, o.top, T, b * 5e9 * T))) { w = gate.on ? "+lists" : "+back"; break; } say("lists"); turn = true;
            if (drv != ROWS && b > 1e-3 && b < 1) { const int was = drv; rx_drive((u64)(b * 2e6)); if (drv != was) { S = Rows(); R = found; if (!total) { w = "+no rows"; break; } } say("drive"); }
            if (!R.empty() && (drv == ROWS || !gate.on || total <= 50000) && from_rows(S, R, from, o.top, T, b)) { w = drv == ROWS ? "+all rows" : "+rows"; break; }
            T = q.T; }
        o.plan += w; if (!also.empty()) { o.top.insert(o.top.end(), also.begin(), also.end()); std::sort(o.top.begin(), o.top.end(), std::greater<u64>()); o.top.erase(std::unique(o.top.begin(), o.top.end()), o.top.end()); if (o.top.size() > q.k) o.top.resize(q.k); }
    }
    void run(Out& o) {
        if (q.re && q.rx && q.rx->never) { o.docs = 0; o.plan = "no match"; return; }
        if (!q.rank.empty()) { if (!q.k) return; pick(); if (drv >= 0 && !total) { o.docs = 0; return; } ranked(o); return; }
        const Col* gc = q.group.empty() ? nullptr : &C.c.at(q.group); const bool all = q.count || gc; const int T = q.T; static const bool trace = getenv("ILOGS_TRACE"); double tr = trace ? now() : 0; const auto TR = [&](const char* w) { if (trace) { const double x = now(); fprintf(stderr, "%s %.1f ms, ", w, (x - tr) * 1e3); tr = x; } }; if (q.f.d1 <= q.f.d0) { o.docs = 0; o.plan = "empty"; return; }
        pick(); if (drv >= 0 && !total) { o.docs = 0; o.plan = "no match"; return; }
        for (auto& c : q.all) if (!q.none.empty() && !c.empty() && std::all_of(c.begin(), c.end(), [&](const std::string& x) { return std::any_of(q.none.begin(), q.none.end(), [&](const std::string& y) { return x.find(y) != std::string::npos; }); })) { o.docs = 0; o.plan = "no match"; return; }  // what must occur holds what must not
        const bool sets0 = all && E->h && !q.re && !q.fz; TR("pick"); const bool plain = q.f.k == Filt::ALL && (!q.f.dead || q.f.dead->list.size() <= (sets0 ? 256 : 20000)) && !q.re && !q.fz && q.none.empty() && q.all.size() == 1 && q.all[0].size() == 1; Th t0;
        static const int force = getenv("ILOGS_PLAN") ? atoi(getenv("ILOGS_PLAN")) : 0;  // tests: 1: always the lists, 2: also prove first; 3 to 6: ways to count (by_sets); 3: the newest from the events of the rows only, 4: from the lists only, 5: both in turns, 6, 7: 5 after the newest per value (near.hpp), 7: with no time for it. ILOGS_SMALL=1: threads for the smallest work
        const bool sets = sets0 && (!force || force > 2);
        const bool alone = q.all.size() == 1 && q.none.empty() && !q.re && !q.fz;  // the driving clause is the only condition on the text
        const auto rare = [&] {  // few matches: all of them
            if (drv < 0 || total > (all && (!sets || plain) ? 4096 : s.RT ? 1024 : 256) || force) return false;
            const std::vector<u64> d = locate_docs(); long long c = 0; o.plan = drv == ROWS ? "rare rows" : "rare"; for (u64 x : d) if (ok(x, drv, t0)) { c++; if (o.top.size() < q.k) o.top.push_back(x); if (gc) o.groups[gc->at(x) / q.per]++; if (!all && o.top.size() >= q.k) return true; } o.docs = c; return true;
        };
        if (rare()) return; if (sets && !(plain && !gc && s.HT)) { by_sets(o, gc, force); return; } rx_drive(all ? 20000 : 1200); TR("strings"); if (trace && q.rx) fprintf(stderr, "[%s%s, total %lu] ", drv == ROWS ? "rows" : "no rows", q.rx->bw ? "" : " possible", total); if (drv == ROWS) { if (!total) { o.docs = 0; o.plan = "no match"; return; } if (rare()) return; }
        const bool table = s.RT && G && G->h && s.X1; u64 from = q.f.d1;
        if (plain && !gc) { if (const EvRec* r = s.record(got[0].z)) { o.docs = r->docs - (all ? dead_with(D()[0]) : 0); if (!all && q.f.dead) o.docs = -1; if (!q.k) { o.plan = "stored"; return; } } }  // the number of events is stored too
        if (drv >= 0 && drv != ROWS && q.k) {  // the newest 10 events stored with every common string
            u64 hor = 0; std::vector<u64> d; for (size_t i = 0; i < D().size(); i++) if (occ[i]) { const EvRec* r = s.record(got[i].z); if (plain && r && !q.f.dead) o.docs = r->docs; if (!r) { hor = n; break; } int m = 0; while (m < 10 && r->top[m] != ~0u) d.push_back(r->top[m++]); if (r->docs > 10) hor = std::max<u64>(hor, r->top[9]); }
            if (hor < n) { std::sort(d.begin(), d.end(), std::greater<u64>()); d.erase(std::unique(d.begin(), d.end()), d.end()); for (u64 x : d) { if (x < hor || o.top.size() >= q.k) break; if (table && (q.all.size() > 1 || !q.none.empty()) && (x + 1 < n ? s.D[x + 1] : s.h.n) - s.D[x] > 32768) { hor = x + 1; break; } if (ok(x, drv, t0)) o.top.push_back(x); } from = std::min(from, hor);  // long texts: the lists and sets may do without them
                o.plan = "stored"; }
        }
        if (o.top.size() >= q.k && (!all || (plain && o.docs >= 0 && !gc))) { if (!all && !plain) o.docs = -1; return; }
        if (!all && (o.top.size() >= q.k || from <= q.f.d0)) { if (!plain) o.docs = -1; return; }
        Gate gate = lists(); if (trace && q.rx) { fprintf(stderr, "[%s, %zu ways, %.0f keys] ", gate.rx.on ? "lists" : "no lists", gate.rx.w.size(), gate.rx.keys); TR("ways"); } if (gate.rx.never) { o.docs = 0; o.plan = "no match"; return; }
        if (o.top.size() < q.k && from > q.f.d0) {
            if (q.re && q.rx && (!force || gate.rx.on)) { newest(o, gate, from, all, force); TR("newest"); }
            else if (table && drv >= 0 && drv != ROWS && (!force || force > 2)) turns(o, from, T);
            else if (gate.on) {  // in turns, with growing budgets: the lists, zone by zone, and the rows of the driving clause (0.5 us each)
                std::vector<std::pair<u64, u64>> R; if (drv >= 0 && s.X1 && (!gate.rx.on || total <= 20000)) R = ranges(); double b = force && force < 3 ? 1e9 : s.RT && alone ? 6e-5 : 5e-4, spent = 0; Rows S; if (force == 2 && !q.re && !q.fz) gate.prove(s, T);
                if (!R.empty() && total <= (gate.rx.on ? 20000 : 4000) && !force && from_rows(S, R, from, o.top, T, 1e9)) o.plan += "+rows"; else for (;; b = b < 3e-4 ? 5e-4 : b * 4) { const bool fin = gated(gate, from, o.top, spent > 3e-4 ? T : 1, b); TR("lists"); if (fin) { o.plan += "+lists"; break; } if (!R.empty() && from_rows(S, R, from, o.top, spent > 3e-4 || b > 3e-4 ? T : 1, b)) { TR("rows"); o.plan += "+rows"; break; } TR("rows"); if ((spent += 2 * b) > 1.5e-2 * gate.strings / T && !q.re && !q.fz && !gate.proved) { gate.prove(s, T); TR("prove"); if (gate.sure()) o.plan += " exact"; } } }
            else if (drv < 0 || !s.X1) { back(from, o.top, T, 1e300); o.plan += "+back"; }
            else { const std::vector<std::pair<u64, u64>> R = ranges();
                Rows S; for (double b = 1e6 * T;; b *= 4) { if (back(from, o.top, T, b)) { o.plan += "+back"; break; } if (from_rows(S, R, from, o.top, T, b * 5e-10 / T)) { o.plan += "+rows"; break; } } }
        }
        if (!all || (plain && o.docs >= 0 && !gc)) { if (!all && !plain) o.docs = -1; return; }
        if (sets) { by_sets(o, gc, force); return; }
        double many = 0; for (auto& x : q.all) many += x.size(); many = std::max(1.0, many);
        // every match: from the rows (0.5 us each, with rows.bin 5 to 20 ns) or by reading the events that pass the filter (0.13 us each, more for long ones)
        const double a = drv < 0 ? 1e300 : total * (q.re && q.rx ? 8e-7 : 5e-7), a1 = s.RT ? a / (alone && total < 30000000 ? 100 : 25) : a, b = std::max(1.0, q.f.est * (q.f.d1 - q.f.d0)) * (drv < 0 && !q.re && q.none.empty() ? 2e-9 : 1.5e-7 * many) + (q.re && q.rx && !q.rx->one ? q.f.est * (s.D[std::min(q.f.d1, n - 1)] - s.D[q.f.d0]) / (q.rx && q.rx->fw && q.rx->fw->behind ? 1.5e9 : 6e9) : 0); std::vector<u64> bits, rest_bits; const bool lists = [&] {
            if (gate.rx.on && !force) { if (a < 2e-3 && found_rest.empty()) return false; const double e = sample(gate), r = a1 + (drv == ROWS ? 0 : std::min<double>(total, n) * 3e-6); if (trace) fprintf(stderr, "estimates: rows %.4f, reading %.4f, lists %.4f s, ", r, b, e); return e < std::min(r, b); }
            if (force && gate.on && (drv >= 0 || gate.rx.on) && !(force == 1 && drv == ROWS)) { if (force == 2) gate.prove(s, T); return true; } if (!gate.on || drv < 0 || a < 5e-3 || (s.RT && a1 < b)) return false; if (!q.re && !q.fz && a > 3e-2 * gate.strings) gate.prove(s, T); if (!q.re && !q.fz && gate.sure()) return true;
            double best = 1e300; for (auto& c : gate.all) { double t = 0; for (auto& x : c.v) t += x.got ? x.got * 5e-7 : 1e300; best = std::min(best, t); } TR("prove"); return q.f.est * best + 1e-2 * gate.strings < a; }(), loc = !lists && a1 < b, near = loc && s.RT && gate.on && !alone && drv != ROWS && !gate.rx.on; if (near && !q.re && !q.fz && a > 3e-2 * gate.strings) gate.prove(s, T); const bool sure = gate.on && !q.re && !q.fz && gate.sure(lists ? -1 : drv); if (lists) o.plan += sure ? "|lists exact" : "|lists";
        if (loc) { bits.assign(n / 64 + 2, 0); o.plan += drv == ROWS ? "|all rows" : "|locate"; const u64 step = s.RT ? 16384 : 512; const bool own = s.RT && T > 1 && total > 3000000; std::vector<std::vector<u64>> part(own ? T : 0);  // many rows: a set of events per thread, as shared ones wait for each other
            for (auto& [lo, hi] : ranges()) {
#pragma omp parallel for schedule(dynamic, 1) num_threads(T) if (T > 1)
                for (u64 g = lo; g < hi; g += step) { static thread_local std::vector<u32> p; const Shard::Span x{g, std::min(hi, g + step)}; s.docs_of(&x, 1, p); if (own) { auto& b = part[omp_get_thread_num()]; if (b.empty()) b.assign(bits.size(), 0); u64* const w = b.data(); for (u32 d : p) w[d >> 6] |= 1ULL << (d & 63); continue; } u64 last = ~0ULL; for (u64 d : p) { if (d != last) { last = d; const u64 m = 1ULL << (d & 63); if (!(__atomic_load_n(&bits[d >> 6], __ATOMIC_RELAXED) & m)) __atomic_fetch_or(&bits[d >> 6], m, __ATOMIC_RELAXED); } } } }
            if (own) {
#pragma omp parallel for schedule(static) num_threads(T)
                for (size_t a = 0; a < bits.size(); a += 4096) for (auto& b : part) if (!b.empty()) for (size_t x = a; x < std::min(bits.size(), a + 4096); x++) bits[x] |= b[x];
            } } else if (!lists) o.plan += "|scan";
        if (lists && !found_rest.empty()) { std::vector<u32> p; s.docs_of(found_rest.data(), found_rest.size(), p); rest_bits.assign(n / 64 + 2, 0); for (u32 d : p) rest_bits[d >> 6] |= 1ULL << (d & 63); gate.rx.plus = &rest_bits; }
        TR("find"); long long c = 0; const u64 gn = gc ? (gc->values.empty() ? 0 : gc->values.size()) : 0; u64 gmax = gn; if (gc && gc->values.empty()) { for (auto& z : C.zone.at(q.group)) gmax = std::max(gmax, z.second / q.per + 1); if (gmax > 50000000) throw std::runtime_error("too many groups: use a coarser step"); } std::vector<u64> tot(gmax, 0);
const bool parts = lists || near || (loc && sure && gate.on); const u64 U = q.re && !loc ? 256 : 4096, za = parts ? G->zone_of(q.f.d0) : q.f.d0 / U, zb = parts ? G->zone_of(q.f.d1 - 1) : (q.f.d1 - 1) / U;  // through the lists, or by zones of 4096 events
#pragma omp parallel num_threads(T) reduction(+ : c) if (T > 1)
        { Th t; std::vector<u64> g(gmax, 0); Gate mine; if (parts) mine = gate; std::vector<Cand> v;
#pragma omp for schedule(dynamic, 1)
          for (u64 z = za; z <= zb; z++) {
              if (parts) { if (cands(mine, z, 0, n, v, loc ? bits.data() : nullptr, loc ? drv : -1)) check(mine, v, loc ? drv : -1, sure, t, 1e300, [&](u64 d) { c++; if (gc) add_group(g, d, *gc); return true; }); continue; }
              if (C.n && !q.f.zone_may(z * U / 4096)) continue; for (u64 d = std::max(q.f.d0, z * U); d < std::min(q.f.d1, (z + 1) * U); d++) { if (loc) { if (!(bits[d >> 6] >> (d & 63) & 1)) { if (!bits[d >> 6]) d |= 63; continue; } } if (!ok(d, loc ? drv : -1, t)) continue; c++; if (gc) add_group(g, d, *gc); } }
#pragma omp critical
          for (u64 i = 0; i < gmax; i++) tot[i] += g[i]; }
        TR("check"); o.docs = c; for (u64 i = 0; i < gmax; i++) if (tot[i]) o.groups[i] = tot[i];
    }
};
// Strings with typos: the strings within k edits that occur are listed (fuzzy.hpp), which leaves a search for one of several strings; when that takes long (short strings), the newest events that
// share enough 3-byte pieces are compared in turns with it, and when few rows hold a piece of the string, those
inline void run_typos(const Shard& s, const Cols& C, Query q, const Grams* G, const Sets* E, Out& o) {
    static const u64 few = getenv("ILOGS_TYPO_ROWS") ? strtoull(getenv("ILOGS_TYPO_ROWS"), nullptr, 10) : 4000, most = getenv("ILOGS_TYPO_STEPS") ? strtoull(getenv("ILOGS_TYPO_STEPS"), nullptr, 10) : 4000000;  // tests: 0 steps: never list
    const Col* gc = q.group.empty() ? nullptr : &C.c.at(q.group); const bool all = q.count || gc, newest = !all && q.rank.empty() && q.k; const std::shared_ptr<Fuzzy> fz = std::make_shared<Fuzzy>(*q.fz); q.fz = fz; fz->pc.clear(); Variants V(s, *fz); for (auto& x : V.pieces) fz->pc.push_back(Needle(x, s.h.C));
    if (V.none || q.f.d1 <= q.f.d0) { o.docs = 0; o.plan = "no match"; return; } Runner::Th t;
    // every event that a row of R leads to (check: the string has to be compared there)
    typedef std::vector<std::pair<u64, u64>> Rs; const auto docs = [&](const Rs& R, bool check) { std::vector<u64> r, p, d; for (auto& x : R) for (u64 i = x.first; i < x.second; i++) r.push_back(i); const int U = (int)std::min<size_t>(q.T, (r.size() + 511) / 512); std::vector<std::vector<u64>> part(std::max(U, 1));
#pragma omp parallel for schedule(static, 1) num_threads(U) if (U > 1)
        for (int u = 0; u < U; u++) { const std::vector<u64> a(r.begin() + r.size() * u / U, r.begin() + r.size() * (u + 1) / U); std::vector<u64> p; std::string y; s.locate_rows(a, p); for (u64 x : p) { const u64 d = s.doc_of(x); if (check) { const u64 w = fz->p.size() + fz->k, b = std::max(s.D[d] + 1, x > w ? x - w : 0), e = std::min(d + 1 < s.h.ndocs ? s.D[d + 1] : s.h.n - 1, x + w); y.clear(); s.text.copy(b, e - b, y); if (!fz->near((const u8*)y.data(), y.size())) continue; } part[u].push_back(d); } }
        for (auto& x : part) d.insert(d.end(), x.begin(), x.end()); std::sort(d.begin(), d.end(), std::greater<u64>()); d.erase(std::unique(d.begin(), d.end()), d.end()); return d; };
    const auto finish = [&](const std::vector<u64>& d, const char* plan) { const Runner W(s, C, q, G); long long c = 0; o.plan = plan; std::vector<std::pair<u64, u64>> best; for (u64 x : d) if (W.ok(x, -1, t)) { c++; if (!q.rank.empty()) { best.push_back({C.c.at(q.rank).at(x), x}); continue; } if (o.top.size() < q.k) o.top.push_back(x); if (gc) o.groups[gc->at(x) / q.per]++; if (newest && o.top.size() >= q.k) return; }
        o.docs = c; std::sort(best.rbegin(), best.rend()); if (best.size() > q.k) best.resize(q.k); for (auto& x : best) { o.top.push_back(x.second); o.score.push_back(x.first); } };
    bool listed = V.run(std::min<u64>(most, V.rows <= few ? 500 + 8 * V.rows : 20000), q.T); u64 from = q.f.d1;
    if (!listed && V.rows <= few) { Rs R; for (auto& x : V.pieces) { u64 lo = 0, hi = s.h.n; for (size_t i = x.size(); i-- > 0 && lo < hi;) s.bstep((u8)x[i], lo, hi); R.push_back({lo, hi}); } q.fz = nullptr; finish(docs(R, true), "rare pieces"); return; }
    if (!listed) { const Runner W(s, C, q, G); const bool lists = newest && G && G->h; double b = 2e-3; for (u64 n = 40000;; n *= 4, b *= 4) { if (lists && W.typos_first(o, from, most ? b : 1e9)) { o.plan = "pieces"; return; } if ((listed = V.run(std::min(n, most), q.T)) || n >= most) break; } }
    q.f.d1 = from; const std::vector<u64> first = o.top; q.k -= std::min(q.k, first.size()); Strs c; Rs R, R2; o.top.clear(); std::string plan = first.empty() ? "" : "pieces+";
    if (listed) { q.fz = nullptr; if (V.hits.empty()) { o.top = first; o.docs = first.empty() ? 0 : -1; o.plan = plan + "no match"; return; } for (auto& x : V.hits) { c.push_back(x.x); R.push_back({x.lo, x.hi}); }
        const auto put = [&] { o.top.insert(o.top.begin(), first.begin(), first.end()); if (!first.empty()) o.docs = -1; };
        if (V.total <= few) { finish(docs(R, false), "rare"); put(); return; }
        // the newest 10 events are stored with every common string; those of the others are all found
        const bool simple = q.f.k == Filt::ALL && q.none.empty() && !q.re && q.all.empty(); u64 hor = 0, cnt = 0, big = 0, rare = 0; const EvRec* rb = nullptr; std::vector<u64> d; std::vector<const EvRec*> rec; for (size_t i = 0; i < c.size(); i++) { u64 n; const EvRec* r = s.ht_events((const u8*)c[i].data(), c[i].size(), n); rec.push_back(r); if (!r) { R2.push_back(R[i]); rare += R[i].second - R[i].first; } else if (R[i].second - R[i].first > cnt) { cnt = R[i].second - R[i].first; rb = r; big = i; } }
        if (newest && rare <= 2 * few) { d = docs(R2, false); for (auto r : rec) if (r) { for (int m = 0; m < 10 && r->top[m] != ~0u; m++) d.push_back(r->top[m]); if (r->docs > 10) hor = std::max<u64>(hor, r->top[9]); } std::sort(d.begin(), d.end(), std::greater<u64>()); d.erase(std::unique(d.begin(), d.end()), d.end());
            const Runner W(s, C, q, G); std::vector<u64> got; for (u64 x : d) if (x >= hor && got.size() < q.k && W.ok(x, -1, t)) got.push_back(x); q.k -= got.size(); q.f.d1 = std::min(q.f.d1, hor); o.top = first; o.top.insert(o.top.end(), got.begin(), got.end()); o.plan = plan + "stored"; if (!q.k || q.f.d1 <= q.f.d0) return; Out o2; q.all.push_back(c); Runner(s, C, q, G).run(o2); o.top.insert(o.top.end(), o2.top.begin(), o2.top.end()); o.plan += "+" + o2.plan; return; }
        if (q.count && simple && !gc && rb) {  // the events of the most common string are counted: those of the others without it. Rows where another string goes on so that it holds the common one are left out
            R2.clear(); rare = 0; const std::string& b = c[big]; for (size_t i = 0; i < R.size(); i++) if (i != big) { const std::string& a = c[i]; size_t ov = std::min(a.size(), b.size()); while (a.compare(a.size() - ov, ov, b, 0, ov)) ov--; const std::string y = a + b.substr(ov); u64 lo = 0, hi = s.h.n; for (size_t j = y.size(); j-- > 0 && lo < hi;) s.bstep((u8)y[j], lo, hi);
                if (lo >= hi) lo = hi = R[i].second; if (lo > R[i].first) R2.push_back({R[i].first, lo}); if (R[i].second > hi) R2.push_back({hi, R[i].second}); rare += R[i].second - R[i].first - (hi - lo); }
          if (rare <= std::max<u64>(V.total / 2, 20000ULL * q.T)) { q.none.push_back(c[big]); long long n = 0; if (rare <= 2 * few) { const std::vector<u64> d = docs(R2, false); const Runner W(s, C, q, G);
#pragma omp parallel num_threads(q.T) reduction(+ : n) if (q.T > 1 && d.size() > 64)
                { Runner::Th t;
#pragma omp for schedule(dynamic, 16)
                  for (size_t i = 0; i < d.size(); i++) n += W.ok(d[i], -1, t); } }
            else { const Gate gate(s, G ? *G : NOGRAMS, {}, q.none); const bool lists = G && G->h && !gate.rest; std::vector<u64> bits(s.h.ndocs / 64 + 2, 0), cut; const u64 nz = lists ? G->h->nz : s.h.ndocs / 4096 + 1; std::vector<u8> zs(nz, 0);  // zs: zones with an event in bits
            for (auto& x : R2) for (u64 g = x.first; g < x.second; g += 512) { cut.push_back(g); cut.push_back(std::min(x.second, g + 512)); }
#pragma omp parallel num_threads(q.T) reduction(+ : n) if (q.T > 1 && rare > 512)
            { Runner::Th t; const Runner W(s, C, q, G); std::vector<u64> r, p; Gate g; if (lists) g = gate; std::vector<Cand> v;
#pragma omp for schedule(dynamic, 1)
              for (size_t i = 0; i < cut.size() / 2; i++) { r.clear(); for (u64 x = cut[2 * i]; x < cut[2 * i + 1]; x++) r.push_back(x); s.locate_rows(r, p); u64 last = ~0ULL; for (u64 x : p) { const u64 d = s.doc_of(x), m = 1ULL << (d & 63); if (d == last) continue; last = d; if (__atomic_load_n(&bits[d >> 6], __ATOMIC_RELAXED) & m) continue; __atomic_fetch_or(&bits[d >> 6], m, __ATOMIC_RELAXED); __atomic_store_n(&zs[lists ? G->zone_of(d) : d / 4096], 1, __ATOMIC_RELAXED); } }
#pragma omp for schedule(dynamic, 1)
              for (u64 z = 0; z < nz; z++) { if (!zs[z]) continue; if (lists) { if (W.cands(g, z, 0, s.h.ndocs, v, bits.data())) W.check(g, v, -1, false, t, 1e300, [&](u64) { n++; return true; }); continue; } for (u64 d = z * 4096; d < std::min(s.h.ndocs, z * 4096 + 4096); d++) if (bits[d >> 6] >> (d & 63) & 1) n += W.ok(d, -1, t); } } }
            q.none.pop_back(); o.docs = rb->docs - Runner(s, C, q, G).dead_with(c[big]) + n; o.plan = "stored+rare"; if (q.k) { q.fz = fz; q.count = false; Out o2; run_typos(s, C, q, G, E, o2); o.top = o2.top; } return; } }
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
