// Which events the rows of the text index lie in (sets.bin, optional): the exact events of any string without locating its rows.
// Rows are cut into blocks of SB; per block the different events, sorted, difference coded: u32 first, u16 events, then per 64 further ones their differences - 1: u8 w, u8 v, if v a
// bitmap of the differences that do not fit w bits, the low w bits of all, the high v bits of those in the bitmap (16 numbers of w bits in 2 w bytes). The rows of a string are whole blocks and less than two blocks of single rows at the ends, which are located. For
// strings with at least 1 / 3000 of all rows (about 1,400) the events are stored as a bitmap.
#pragma once
#include "fsx.hpp"
#include "pool.hpp"
namespace fsx {
static inline u64 nonzero(const u64* m) { u64 r = 0; for (int i = 0; i < 64; i += 8) { const __m512i v = _mm512_loadu_si512(m + i); r |= (u64)_mm512_test_epi64_mask(v, v) << i; } return r; }  // which of 64 words are not 0
constexpr u64 ST_MAGIC = 0x31737465736c69ULL;  // "ilsets1"
struct StHeader { u64 magic, n, ndocs, block, nblocks, ntop, at_top, at_data; };  // then u64 offsets[nblocks + 1] of the blocks (bytes from at_data); at at_top: ntop x StTop, then their bitmaps of (ndocs + 63) / 64 words
struct StTop { u64 lo, hi, docs; };  // sorted by lo, then hi
// events as a bitmap, and which zones of 4096 events have any. Buffers are kept and given back empty, so a small set costs little
struct EvSet {
    static constexpr u64 Z = 4096; std::vector<u64> w; std::vector<u8> z; u64 n = 0;
    void size(u64 docs) { n = docs; const u64 k = (docs + Z - 1) / Z; if (z.size() < k) { w.resize(k * 64 + 1, 0); z.resize(k, 0); } }
    u64 zones() const { return (n + Z - 1) / Z; }
    void add(u64 d) { w[d >> 6] |= 1ULL << (d & 63); z[d >> 12] = 1; }
    bool has(u64 d) const { return w[d >> 6] >> (d & 63) & 1; }
    void clear(int T = 1) { par(T, (zones() + 255) / 256, [&](size_t i, int) { for (u64 b = i * 256; b < std::min(zones(), i * 256 + 256); b++) if (z[b]) { memset(&w[b * 64], 0, 512); z[b] = 0; } }); }
    static std::vector<std::unique_ptr<EvSet>>& pool() { static std::vector<std::unique_ptr<EvSet>> v; return v; }
    static std::mutex& lock() { static std::mutex m; return m; }
    struct Back { void operator()(EvSet* s) const { s->clear(); std::lock_guard<std::mutex> g(lock()); pool().emplace_back(s); } };
    typedef std::unique_ptr<EvSet, Back> P;
    static P get(u64 docs) { EvSet* s = nullptr; { std::lock_guard<std::mutex> g(lock()); auto& v = pool(); if (!v.empty()) { s = v.back().release(); v.pop_back(); } } if (!s) s = new EvSet; s->size(docs); return P(s); }
};
// 16 numbers of w bits each (w <= 25) from 2 w bytes
struct Unpack { __m512i ix[26], sh[26]; Unpack() { for (int w = 0; w < 26; w++) { alignas(64) u8 a[64]; alignas(64) uint32_t s[16]; for (int i = 0; i < 16; i++) { const int b = i * w; s[i] = b & 7; for (int j = 0; j < 4; j++) a[4 * i + j] = (u8)std::min(63, (b >> 3) + j); } ix[w] = _mm512_load_si512(a); sh[w] = _mm512_load_si512(s); } } };
inline const Unpack UNPACK;
static inline __m512i unpack16(const u8* p, int w) {
    if (w <= 25) return _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi8(UNPACK.ix[w], _mm512_loadu_si512(p)), UNPACK.sh[w]), _mm512_set1_epi32((int)((1u << w) - 1)));
    alignas(64) uint32_t o[16]; for (int i = 0; i < 16; i++) { u64 x; memcpy(&x, p + (i * w >> 3), 8); o[i] = (uint32_t)(x >> (i * w & 7) & ((1ULL << w) - 1)); } return _mm512_load_si512(o); }
// the events of a block in ascending order: f(16 numbers, how many of them count)
template <class F> static inline void block_docs(const u8* p, F f) {
    uint32_t x; uint16_t m; memcpy(&x, p, 4); memcpy(&m, p + 4, 2); alignas(64) uint32_t o[16], hi[64]; o[0] = x; f(o, 1); if (m < 2) return; const uint32_t k = m - 1; const u8* q = p + 6; const __m512i one = _mm512_set1_epi32(1), z = _mm512_setzero_si512(); __m512i last = _mm512_set1_epi32((int)x);
    for (uint32_t i = 0; i < k; i += 64) { const uint32_t c = std::min(64u, k - i); const int w = q[0], v = q[1]; q += 2; u64 big = 0; const u8* h = q; if (v) { memcpy(&big, q, 8); q += 8; h = q + (c + 15) / 16 * 2 * w; for (int j = 0, b = __builtin_popcountll(big); j < b; j += 16, h += 2 * v) _mm512_store_si512(hi + j, unpack16(h, v)); } const uint32_t* e = hi;
        for (uint32_t j = 0; j < c; j += 16, q += 2 * w) { __m512i d = _mm512_add_epi32(unpack16(q, w), one); if (v) { const __mmask16 b = (__mmask16)(big >> j); d = _mm512_add_epi32(d, _mm512_sll_epi32(_mm512_maskz_expandloadu_epi32(b, e), _mm_cvtsi32_si128(w))); e += __builtin_popcount(b); }
            d = _mm512_add_epi32(d, _mm512_alignr_epi32(d, z, 15)); d = _mm512_add_epi32(d, _mm512_alignr_epi32(d, z, 14)); d = _mm512_add_epi32(d, _mm512_alignr_epi32(d, z, 12)); d = _mm512_add_epi32(_mm512_add_epi32(d, _mm512_alignr_epi32(d, z, 8)), last);
            last = _mm512_permutexvar_epi32(_mm512_set1_epi32(15), d); _mm512_store_si512(o, d); f(o, std::min(16u, c - j)); }
        q = h > q ? h : q; }
}
static inline void bits_put(const uint32_t* v, uint32_t n, int w, std::vector<u8>& o) { const size_t b = o.size(); o.resize(b + (n + 15) / 16 * 2 * w + 8, 0); for (uint32_t j = 0; j < n; j++) { const u64 x = (u64)j * w; u64 y; memcpy(&y, &o[b + (x >> 3)], 8); y |= (u64)v[j] << (x & 7); memcpy(&o[b + (x >> 3)], &y, 8); } o.resize(o.size() - 8); }
static inline void block_put(const uint32_t* v, uint32_t m, std::vector<u8>& o) {  // v: sorted, different
    const auto raw = [&](const void* p, size_t n) { o.insert(o.end(), (const u8*)p, (const u8*)p + n); }; const uint16_t c = (uint16_t)m; raw(v, 4); raw(&c, 2); const uint32_t k = m - 1;
    for (uint32_t i = 0; i < k; i += 64) { const uint32_t n = std::min(64u, k - i); uint32_t g[64], lo[64], hi[64], most = 0, nh = 0; int cnt[33] = {}; for (uint32_t j = 0; j < n; j++) { g[j] = v[i + j + 1] - v[i + j] - 1; most = std::max(most, g[j]); cnt[g[j] ? 32 - __builtin_clz(g[j]) : 0]++; }
        const int W = most ? 32 - __builtin_clz(most) : 0, R = (n + 15) / 16 * 2; int w = W, best = R * W, more = 0; for (int x = W - 1; x >= 0; x--) { more += cnt[x + 1]; const int b = 8 + R * x + (more + 15) / 16 * 2 * (W - x); if (b < best) { best = b; w = x; } }
        u64 big = 0; for (uint32_t j = 0; j < n; j++) { lo[j] = (uint32_t)(g[j] & ((1ULL << w) - 1)); if (g[j] >> w) { big |= 1ULL << j; hi[nh++] = g[j] >> w; } } o.push_back((u8)w); o.push_back((u8)(W - w)); if (W > w) raw(&big, 8); bits_put(lo, n, w, o); if (W > w) bits_put(hi, nh, W - w, o); }
}
// decoded blocks; buffers are kept
struct Dec { std::vector<uint32_t> v, cut; static std::vector<std::unique_ptr<Dec>>& kept() { static std::vector<std::unique_ptr<Dec>> v; return v; }
    static std::vector<std::unique_ptr<Dec>> get(size_t n) { std::vector<std::unique_ptr<Dec>> o(n); std::lock_guard<std::mutex> g(EvSet::lock()); auto& k = kept(); for (auto& x : o) if (k.empty()) x.reset(new Dec); else { x = std::move(k.back()); k.pop_back(); } return o; }
    static void back(std::vector<std::unique_ptr<Dec>>& v) { std::lock_guard<std::mutex> g(EvSet::lock()); for (auto& x : v) if (kept().size() < 1024) kept().push_back(std::move(x)); } };
struct Sets {
    Region r; const StHeader* h = nullptr; const u64* at = nullptr; const StTop* top = nullptr; const u64* bm = nullptr; const u8* d = nullptr;
    void open(const std::string& dir, bool ram, const Shard& s) { if (access((dir + "/sets.bin").c_str(), F_OK)) return; r.open_file(dir + "/sets.bin", ram); h = (const StHeader*)r.p; if (h->magic != ST_MAGIC || h->n != s.h.n || h->ndocs != s.h.ndocs) throw std::runtime_error("bad sets.bin " + dir);
        at = (const u64*)(h + 1); d = r.p + h->at_data; top = (const StTop*)(r.p + h->at_top); bm = (const u64*)(top + h->ntop); }
    const u64* stored(u64 lo, u64 hi) const { const StTop* e = std::lower_bound(top, top + h->ntop, 0, [&](const StTop& a, int) { return a.lo != lo ? a.lo < lo : a.hi < hi; }); return e < top + h->ntop && e->lo == lo && e->hi == hi ? bm + (e - top) * ((h->ndocs + 63) / 64) : nullptr; }
    // seconds on one thread to find the events of rows [lo, hi)
    double cost(u64 lo, u64 hi, bool rt = false) const { if (rt && !stored(lo, hi)) return 1e-6 + (hi - lo) * 5e-9; if (!h->nblocks) return stored(lo, hi) ? 3e-4 : (hi - lo) * 8e-7; const u64 B = h->block, a = (lo + B - 1) / B, b = hi / B; if (stored(lo, hi)) return 3e-4; if (a >= b) return (hi - lo) * 8e-7; return (a * B - lo + hi - b * B) * 8e-7 + (b - a) * 2e-9 * B; }
    // the same with rows.bin: the event of every row is read; many rows: a set per thread, as shared ones wait for each other
    static void from_rows(const Shard& s, const std::vector<std::pair<u64, u64>>& R, EvSet& o, int T) {
        std::vector<Shard::Span> v; u64 n = 0; for (auto& x : R) for (u64 a = x.first; a < x.second; a += 16384) { v.push_back({a, std::min(x.second, a + 16384)}); n += v.back().second - a; }
        const auto add = [&](size_t i, EvSet& t) { static thread_local std::vector<uint32_t> d; s.docs_of(&v[i], 1, d); u64* w = t.w.data(); u8* z = t.z.data(); for (const uint32_t x : d) { w[x >> 6] |= 1ULL << (x & 63); z[x >> 12] = 1; } };
        if (T < 2 || n < 200000) { for (size_t i = 0; i < v.size(); i++) add(i, o); return; }
        std::vector<EvSet::P> own(T); par(T, v.size(), [&](size_t i, int who) { if (!own[who]) own[who] = EvSet::get(o.n); add(i, *own[who]); });
        par(T, (o.zones() + 63) / 64, [&](size_t c, int) { for (auto& t : own) if (t) for (u64 b = c * 64; b < std::min(o.zones(), c * 64 + 64); b++) if (t->z[b]) { u64 *x = &o.w[b * 64], *y = &t->w[b * 64]; for (int i = 0; i < 64; i += 8) { _mm512_storeu_si512(x + i, _mm512_or_si512(_mm512_loadu_si512(x + i), _mm512_loadu_si512(y + i))); _mm512_storeu_si512(y + i, _mm512_setzero_si512()); } o.z[b] = 1; t->z[b] = 0; } }); }
    // adds the events of the rows in R to o
    void fill(const Shard& s, const std::vector<std::pair<u64, u64>>& R, EvSet& o, int T) const {
        if (s.RT || !h->nblocks) { std::vector<std::pair<u64, u64>> rest; for (auto& x : R) if (!stored(x.first, x.second)) rest.push_back(x); if (!rest.empty()) { from_rows(s, rest, o, T); if (rest.size() == R.size()) return; std::vector<std::pair<u64, u64>> top; for (auto& x : R) if (stored(x.first, x.second)) top.push_back(x); fill(s, top, o, T); return; } }
        static const bool trace = getenv("ILOGS_TRACE"); double tr = trace ? now() : 0; const auto TR = [&](const char* w) { if (trace) { const double y = now(); fprintf(stderr, "[%s %.2f] ", w, (y - tr) * 1e3); tr = now(); } };
        const u64 B = h->block; std::vector<std::pair<u64, u64>> one, all; u64 no = 0, na = 0; const u64 nw = (h->ndocs + 63) / 64;
        for (auto& x : R) { if (const u64* m = stored(x.first, x.second)) { par(T, (o.zones() + 255) / 256, [&](size_t c, int) { for (u64 b = c * 256; b < std::min(o.zones(), c * 256 + 256); b++) { u64 any = 0; for (u64 i = b * 64; i < std::min(nw, b * 64 + 64); i++) { o.w[i] |= m[i]; any |= m[i]; } if (any) o.z[b] = 1; } }); continue; }
            const u64 a = (x.first + B - 1) / B, b = x.second / B; const auto put = [&](u64 l, u64 h) { for (; l < h; l += 64) { one.push_back({l, std::min(h, l + 64)}); no += one.back().second - l; } }; if (a >= b) put(x.first, x.second); else { put(x.first, a * B); put(b * B, x.second); all.push_back({a, b}); na += b - a; } }
        if (no) { const int U = no < 192 ? 1 : T; const size_t step = U == 1 ? 16 : std::max<size_t>(1, std::min<size_t>(4, one.size() / (3 * U))), n = (one.size() + step - 1) / step; std::vector<std::vector<uint32_t>> out(n);
            par(U, n, [&](size_t i, int) { static thread_local std::vector<u64> r, p; r.clear(); for (size_t j = i * step; j < std::min(one.size(), i * step + step); j++) for (u64 x = one[j].first; x < one[j].second; x++) r.push_back(x); s.locate_rows(r, p); auto& v = out[i]; v.reserve(p.size()); for (size_t j = 0; j < p.size(); j++) { if (j + 16 < p.size()) __builtin_prefetch(&s.DB[p[j + 16] >> 20]); v.push_back((uint32_t)s.doc_of(p[j])); } });
            for (auto& v : out) for (uint32_t x : v) o.add(x); TR("rows"); }
        const auto blocks = [&](u64 a, u64 b, EvSet& t) { u64* w = t.w.data(); u8* z = t.z.data(); const bool most = b - a > 32; for (u64 i = a; i < b; i++) { __builtin_prefetch(d + at[std::min(i + 2, h->nblocks - 1)]); if (most) block_docs(d + at[i], [&](const uint32_t* v, uint32_t m) { for (uint32_t j = 0; j < m; j++) w[v[j] >> 6] |= 1ULL << (v[j] & 63); });
                else block_docs(d + at[i], [&](const uint32_t* v, uint32_t m) { for (uint32_t j = 0; j < m; j++) { w[v[j] >> 6] |= 1ULL << (v[j] & 63); z[v[j] >> 12] = 1; } }); } if (most) for (u64 x = 0; x < t.zones(); x++) if (!z[x]) z[x] = nonzero(w + x * 64) != 0; };
        const u64 K = 65536 / B; if (T < 2 || na * B < 150000) { for (auto& x : all) blocks(x.first, x.second, o); return; }
        // 65536 rows at a time are decoded, then the bits of a range of events set: those of a block are sorted, so its part of a range is one run
        std::vector<u64> job; job.reserve(na); for (auto& x : all) for (u64 b = x.first; b < x.second; b++) job.push_back(b); const size_t n = (job.size() + K - 1) / K; const int U = 4 * std::min(T, 16); std::vector<uint32_t> lim(U + 1); for (int u = 0; u <= U; u++) lim[u] = (uint32_t)std::min<u64>(o.n, (o.zones() * u / U) * EvSet::Z);
        std::vector<std::unique_ptr<Dec>> dec = Dec::get(n);
        par(T, n, [&](size_t q, int) { Dec& x = *dec[q]; const size_t a = q * K, e = std::min(job.size(), a + K); x.v.resize(65536 + 16); x.cut.resize((e - a) * (U + 1)); uint32_t k = 0, *v = x.v.data();
            for (size_t i = a; i < e; i++) { __builtin_prefetch(d + at[job[std::min(i + 2, e - 1)]]); const uint32_t k0 = k; block_docs(d + at[job[i]], [&](const uint32_t* y, uint32_t m) { _mm512_storeu_si512(v + k, _mm512_load_si512(y)); k += m; }); uint32_t* c = &x.cut[(i - a) * (U + 1)]; c[0] = k0; uint32_t at = k0; for (int u = 1; u < U; u++) { while (at + 16 <= k && v[at + 15] < lim[u]) at += 16; while (at < k && v[at] < lim[u]) at++; c[u] = at; } c[U] = k; } }); TR("blocks");
        par(T, U, [&](size_t u, int) { u64* w = o.w.data(); for (auto& p : dec) { const Dec& x = *p; for (size_t b = 0; b < x.cut.size(); b += U + 1) for (uint32_t i = x.cut[b + u]; i < x.cut[b + u + 1]; i++) w[x.v[i] >> 6] |= 1ULL << (x.v[i] & 63); } for (u64 z = lim[u] / EvSet::Z; z < (lim[u + 1] + EvSet::Z - 1) / EvSet::Z; z++) if (!o.z[z]) o.z[z] = nonzero(w + z * 64) != 0; });
        TR("bits"); Dec::back(dec);
    }
};
}  // namespace fsx
