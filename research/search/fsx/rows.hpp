// The event of every row of the text index (rows.bin, optional): the events of a range of rows are read directly instead of walking from each row to a sampled position.
// Neighboring rows with the same byte before them stay neighbors after a step back in the text and belong to the same events, so most rows need no number of their own: rows in short runs
// of the BWT (and those that start with some chosen 4 bytes, so that no walk is long) have their events in one packed list E, in order; the others are pieces of up to 192 rows that point at
// consecutive entries of E. Per 192 rows one 64-byte line: which rows have own entries, where pieces start, and the first entry and piece of the line. Whatever the pieces are, the builder
// compares every row with its event, so the table is exact. (Included by fsx.hpp.)
#pragma once
namespace fsx {
constexpr u64 RT_MAGIC = 0x3173776f72676c69ULL;  // "ilgrows1"
struct RtHeader { u64 magic = RT_MAGIC, n = 0, ndocs = 0, ne = 0, np = 0, w = 0, lines = 0, pad = 0; };  // then the lines, 5 bytes per piece, w bits per entry
struct RtLine { u64 own[3], st[3], e, p; };
static_assert(sizeof(RtLine) == 64);
struct RowTab {
    static constexpr u32 LR = 192;
    Region r; const RtHeader* h = nullptr; const RtLine* L = nullptr; const u8 *P = nullptr, *E = nullptr; u32 w = 0;
    static u64 at_p(const RtHeader& h) { return sizeof(RtHeader) + h.lines * sizeof(RtLine); }
    static u64 at_e(const RtHeader& h) { return at_p(h) + (h.np * 5 + 8 + 63) / 64 * 64; }
    static u64 bytes(const RtHeader& h) { return at_e(h) + (h.ne * h.w + 7) / 8 + 64; }
    void set(const u8* p) { h = (const RtHeader*)p; L = (const RtLine*)(p + sizeof(RtHeader)); P = p + at_p(*h); E = p + at_e(*h); w = (u32)h->w; }
    void open(const std::string& f, bool ram, u64 n, u64 ndocs) { if (access(f.c_str(), F_OK)) return; r.open_file(f, ram); const RtHeader* x = (const RtHeader*)r.p; if (r.n < sizeof(RtHeader) || x->magic != RT_MAGIC || x->n != n || x->ndocs != ndocs || r.n < bytes(*x)) throw std::runtime_error("bad " + f); set(r.p); }
    explicit operator bool() const { return h; }
    u64 piece(u64 i) const { u64 v; memcpy(&v, P + 5 * i, 8); return v & ((1ULL << 40) - 1); }
    void pf(u64 e, u32 n) const { const u8 *a = E + (e * w >> 3), *z = E + ((e + n) * w >> 3); for (; a < z; a += 64) __builtin_prefetch(a); __builtin_prefetch(z); }
    // entries [e, e + n) to o (which has room for 7 more)
    void copy(u64 e, u32 n, u32* o) const {
        const __m512i M = _mm512_set1_epi64((1ULL << w) - 1), W = _mm512_mullo_epi64(_mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0), _mm512_set1_epi64(w));
        for (u64 b = e * w; (int)n > 0; n -= std::min(n, 8u), o += 8, b += 8 * w) {  // 8 values of up to 32 bits: each lies in 5 bytes
            const __m512i B = _mm512_add_epi64(W, _mm512_set1_epi64(b & 7)), V = _mm512_loadu_si512(E + (b >> 3)), Y = _mm512_srli_epi64(B, 3);
            const __m512i X = _mm512_add_epi8(_mm512_shuffle_epi8(Y, _mm512_set4_epi32(0x08080808, 0x08080808, 0, 0)), _mm512_set1_epi64(0x0706050403020100LL));
            _mm256_storeu_si256((__m256i*)o, _mm512_cvtepi64_epi32(_mm512_and_si512(_mm512_srlv_epi64(_mm512_permutexvar_epi8(X, V), _mm512_and_si512(B, _mm512_set1_epi64(7))), M)));
        }
    }
    struct Seg { u64 at; u32 n, own; };
    // stretches of rows [a, b) of a line: own entries, or parts of pieces (at: number of the piece, then + rows skipped << 40)
    size_t segs(const RtLine& x, u32 a, u32 b, Seg* s) const {
        size_t k = 0; u64 e = x.e, p = x.p; u32 from = 0;  // from: row where the last piece started
        for (u32 j = 0; j < 3 && 64 * j < b; j++) {
            const u64 o = x.own[j], prev = j ? x.own[j - 1] >> 63 : 0; u64 cut = x.st[j] | (o & ~(o << 1 | prev)); const u32 lo = std::max(a, 64 * j), hi = std::min(b, 64 * j + 64);
            if (lo < hi) {
                const u32 z = lo - 64 * j; const u64 below = (1ULL << z) - 1, upto = below | 1ULL << z; u64 e1 = e + __builtin_popcountll(o & below), p1 = p + __builtin_popcountll(x.st[j] & upto); const u64 sb = x.st[j] & upto; u32 f1 = sb ? 64 * j + 63 - __builtin_clzll(sb) : from;
                u32 i = lo; u64 c = cut & ~upto;
                while (i < hi) { const bool own = o >> (i & 63) & 1; const u32 nx = std::min<u32>(hi, c ? 64 * j + __builtin_ctzll(c) : 64 * j + 64); c &= c - 1;
                    if (own) { s[k++] = {e1, nx - i, 1}; e1 += nx - i; } else s[k++] = {(p1 - 1) | (u64)(i - f1) << 40, nx - i, 0};
                    i = nx; if (i < hi && (x.st[j] >> (i & 63) & 1)) { p1++; f1 = i; } }
            }
            e += __builtin_popcountll(o); p += __builtin_popcountll(x.st[j]); if (x.st[j]) from = 64 * j + 63 - __builtin_clzll(x.st[j]);
        }
        return k;
    }
    // events of the rows of n ranges, in this order; out has room for 7 more. Reads of several lines overlap
    template <class R> void docs(const R* v, size_t n, u32* out) const {
        constexpr u32 G = 16; Seg s[G * (LR + 1)]; size_t i = 0; u64 a = n ? v[0].first : 0, a2 = a; size_t i2 = 0;
        const auto ahead = [&](u32 k) { while (k-- && i2 < n) { __builtin_prefetch(L + a2 / LR); a2 = (a2 / LR + 1) * LR; if (a2 >= v[i2].second) { if (++i2 < n) a2 = v[i2].first; } } }; ahead(2 * G);
        while (i < n) {
            size_t k = 0; ahead(G);
            for (u32 g = 0; g < G && i < n; g++) { const u64 l = a / LR, z = std::min(v[i].second, (l + 1) * LR); if (a < z) { const size_t k0 = k; k += segs(L[l], (u32)(a - l * LR), (u32)(z - l * LR), s + k); for (size_t y = k0; y < k; y++) if (s[y].own) pf(s[y].at, s[y].n); else __builtin_prefetch(P + 5 * (s[y].at & ((1ULL << 40) - 1))); }
                a = z; if (a >= v[i].second) { if (++i < n) a = v[i].first; } }
            for (size_t y = 0; y < k; y++) if (!s[y].own) { s[y].at = piece(s[y].at & ((1ULL << 40) - 1)) + (s[y].at >> 40); pf(s[y].at, s[y].n); }
            for (size_t y = 0; y < k; y++) { copy(s[y].at, s[y].n, out); out += s[y].n; }
        }
    }
    void docs(u64 lo, u64 hi, u32* out) const { const std::pair<u64, u64> x{lo, hi}; docs(&x, 1, out); }
};
}  // namespace fsx
