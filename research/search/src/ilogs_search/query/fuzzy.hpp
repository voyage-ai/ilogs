// Strings with typos (included by query.hpp)
#pragma once
#include "index/typos.hpp"
#include "query/needle.hpp"
namespace ilogs_search {
// strings within k edits (a byte added, dropped or replaced) of p, at most 64 bytes. One of any k + 1 pieces of p
// occurs unchanged: the split with the fewest matches is looked up, and the events are checked with Myers' bit-parallel
// comparison
struct Fuzzy {
    std::string p;
    int k;
    u64 eq[256] = {};
    std::vector<Needle> pc;  // pc: pieces of p, one of which is unchanged in every match (Variants)
    Fuzzy(const std::string& p, int k) : p(p), k(k) {
        if (k < 1 || p.size() > 64 || p.size() < 3 * (size_t)(k + 1))
            throw std::runtime_error("strings with typos: 3 bytes per piece (typos + 1 pieces) to 64 bytes");
        // the marks between events are in no event: another byte that no text has takes their place in the string
        for (char& c : this->p)
            if ((u8)c >= 0xFA)
                c = (char)0xF9;
        for (size_t i = 0; i < p.size(); i++)
            eq[(u8)this->p[i]] |= 1ULL << i;
    }
    bool in(const u8* t, u64 n) const {
        if (pc.empty())
            return near(t, n);
        const u64 w = p.size() + k;
        for (auto& x : pc)
            for (u64 i = 0; (i = x.next(t, n, i)) < n; i++) {
                const u64 a = i > w ? i - w : 0;
                if (near(t + a, std::min(n, i + w) - a))
                    return true;
            }
        return false;
    }  // only around the pieces
    bool near(const u8* t, u64 n) const {
        u64 P = ~0ULL, M = 0;
        const u64 top = 1ULL << (p.size() - 1);
        int sc = (int)p.size();
        for (u64 i = 0; i < n; i++) {
            const u64 E = eq[t[i]], V = E | M, H = (((E & P) + P) ^ P) | E;
            u64 a = M | ~(H | P), b = P & H;
            if (a & top)
                sc++;
            if (b & top)
                sc--;
            if (sc <= k)
                return true;
            a <<= 1;
            b <<= 1;
            P = b | ~(V | a);
            M = a & V;
        }
        return false;
    }
};
// The shortest strings within k edits that occur, by backward search with edits, one step per string and not per way to
// get it: an event has a match exactly if it holds one of them. A match that starts or ends with an edit holds a
// shorter one that does not, so the first and last byte are always unchanged, and only bytes of p can be left out at
// the ends. A state holds the places of p it can stand at after 0 .. k edits, as bits (bit j: j + 1 bytes of p are
// used, from its end). What is left of p at a place needs as many edits as it has pieces side by side that occur
// nowhere: places that need too many are dropped, which leaves few states (typos make pieces that occur nowhere)
struct Variants {
    struct Hit {
        std::string x;
        u64 lo, hi;
    };
    struct Nd {
        u64 lo, hi, R[3], y;
        u32 par;
        u8 c, len;
    };
    struct Work {
        std::vector<Nd> nd;
        std::vector<u32> st, end;
        u64 steps = 0;
    };  // y: the first 8 bytes (len: at most 8 bytes in all); nd: strings by their first byte and the rest (par); st:
        // to go on with; end: matches
    const Shard& s;
    const Fuzzy& f;
    const Typos* t;
    const int m, k;
    const std::string pp;
    u8 sure[3][65] = {};
    u64 sm[3] = {};
    mutable u64 fol[65][4], inp[4] = {}, use[4] = {};
    mutable u32 seen[65] = {};
    u64 B[256] = {}, A[3] = {}, total = 0;
    bool none = false, done = false;
    Work W;
    std::vector<Hit> hits;
    std::vector<u8> by;
    int left = 0;
    Strs pieces;
    u64 rows = 0;  // hits: total rows; pieces: one of them is unchanged in every match, rows in all; sure: with e edits
                   // used and the first j bytes of p left, as many bytes before them are unchanged, sm: where 4 or
                   // more; inp, use: bytes of p, and all of the text; fol[j]: bytes that can follow the 7 before j,
                   // found once `seen` strings were looked up there
    // left: strings that start with the first `left` bytes of p, which few rows do, and have all their edits after them
    // are found from the text after those rows (rest), and no state is at such a place
    Variants(const Shard& s, const Fuzzy& f, const Typos* t = nullptr)
        : s(s), f(f), t(t && *t && s.h.arity == 1 ? t : nullptr), m((int)f.p.size()), k(f.k),
          pp(f.p + std::string(8, 0)) {
        const std::string& p = f.p;
        if (k > 2) {
            for (const auto& x : cut(nullptr))
                pieces.push_back(x);
            return;
        }
        for (int j = 0; j < m; j++)
            B[(u8)p[m - 1 - j]] |= 1ULL << j;
        // rows of p[i, j), all ends j at once, until none is left
        const int M = m + 1;
        std::vector<double> c(M * M, 0);
        std::vector<int> D(M, 0), at(M);
        struct E {
            int j;
            u64 lo, hi;
        };
        std::vector<E> a, b, one;
        for (int j = 1; j <= m; j++) {
            a.push_back({j, 0, s.h.n});
            at[j] = j;
        }
        int len = 1;
        const auto have = [&](E& x) {
            c[(x.j - len) * M + x.j] = x.hi - x.lo;
            at[x.j] = x.j - len;
            if (x.j > len)
                (x.hi - x.lo == 1 && t ? one : b).push_back(x);
        };
        if (this->t) {
            std::vector<u64> id(4 * M, ~0ULL);
            for (int j = 1; j <= m; j++)
                for (int l = 1; l <= 3 && l < j && t->num[(u8)p[j - l]] != 255; l++) {
                    u64 y = 0;
                    memcpy(&y, p.data() + j - l, l);
                    hint(t->at + (id[4 * j + l] = t->id(y, l)));
                }
            for (u64 i : id)
                if (i != ~0ULL) {
                    also_read(t->at + i + 1);
                    hint(t->e + (t->at[i] + t->at[i + 1]) / 2);
                }
            for (; len <= 4 && !a.empty(); len++) {
                b.clear();
                for (auto& x : a) {
                    const u8 q = (u8)p[x.j - len];
                    if (len == 1) {
                        if (t->num[q] == 255)
                            continue;
                        x.lo = s.h.C[q];
                        x.hi = s.h.C[q + 1];
                        have(x);
                        continue;
                    }
                    const u64 i = id[4 * x.j + len - 1];
                    const TyNext* e = i == ~0ULL ? nullptr : t->find(i, q);
                    if (e) {
                        x.lo = t->lo(*e);
                        x.hi = x.lo + t->rows(*e);
                        have(x);
                    }
                }
                a.swap(b);
                for (auto& x : one)
                    if (x.hi) {
                        x.hi = 0;
                        x.j |= len << 8;
                    }
            }
        }
        for (; !a.empty(); len++) {
            b.clear();
            for (int w = 0; w < 2 && s.h.arity == 1; w++)
                for (auto& x : a) {
                    if (!w) {
                        s.bwt.fetch_counts((u8)p[x.j - len], x.lo);
                        s.bwt.fetch_counts((u8)p[x.j - len], x.hi);
                    } else {
                        s.bwt.fetch_block(x.lo);
                        if (x.hi >> s.bwt.block_shift != x.lo >> s.bwt.block_shift)
                            s.bwt.fetch_block(x.hi);
                    }
                }
            for (auto& x : a) {
                s.bstep((u8)p[x.j - len], x.lo, x.hi);
                if (x.lo < x.hi)
                    have(x);
            }
            a.swap(b);
            for (auto& x : one)
                if (x.hi) {
                    x.hi = 0;
                    x.j |= len << 8;
                }
        }
        if (!one.empty()) {
            std::vector<u64> r, y;
            std::string z;
            for (auto& x : one) {
                const int l = x.j >> 8, j = x.j & 255;
                s.places((const u8*)p.data() + j - l, l, x.lo, x.lo + 1, r, 1);
                y.push_back(r.at(0));
            }  // pieces with one match: what stands before it
            for (size_t i = 0; i < one.size(); i++) {
                const int j = one[i].j & 255;
                int l = one[i].j >> 8;
                const u64 n = std::min<u64>(j - l, y[i]);
                z.clear();
                s.text.copy(y[i] - n, n, z);
                for (size_t v = n; v-- > 0 && z[v] == p[j - l - 1]; l++) {
                    c[(j - l - 1) * M + j] = 1;
                    at[j] = j - l - 1;
                }
            }
        }
        for (int j = 1; j <= m; j++)
            D[j] = std::max(D[j - 1], at[j] ? 1 + D[at[j] - 1] : 0);
        if (D[m] > k) {
            none = done = true;
            return;
        }
        pieces = cut(c.data());
        for (int e = 0; e <= k; e++)
            for (int j = 1; j <= m; j++)
                if (e + D[m - j] <= k)
                    A[e] |= 1ULL << (j - 1);
        for (int j = 3; k == 2 && j < m; j++)
            if (c[j] <= (this->t ? 50 : 500)) {
                if (c[j] > 0) {
                    left = j;
                    A[k] &= ~((1ULL << (m - j)) - 1);
                }
                break;
            }  // a row costs about as much as a state
        for (int e = 0; e <= k; e++)
            for (int j = 1; j <= m; j++) {
                int w = 0;
                const auto may = [&](int i) {
                    return e < k && i >= 0 && i < m && (i == 0 || A[e + 1] >> (m - 1 - i) & 1);
                };
                if (e == k)
                    w = j;
                else if (!may(j))
                    while (w < j && !may(j - w - 1))
                        w++;
                sure[e][j] = (u8)w;
                if (w >= 4 && j < m)  // all m left: the state before the first byte has no bit
                    sm[e] |= 1ULL << (m - 1 - j);
            }
        for (int x = 0; x < 0xFA; x++)
            if (s.h.C[x + 1] > s.h.C[x] && s.h.code_len[x])
                by.push_back((u8)x), use[x >> 6] |= 1ULL << (x & 63);
        for (u8 c : p)
            inp[c >> 6] |= 1ULL << (c & 63);
        for (u8 x : by) {
            u64 R[3] = {};
            for (int e = 0; e <= k; e++)
                R[e] = (B[x] & ((2ULL << e) - 1)) | (e ? R[e - 1] << 1 : 0);
            add(W, ~0u, x, s.h.C[x], s.h.C[x + 1], R, x, 1);
        }
    }
    void add(Work& w, u32 par, u8 c, u64 lo, u64 hi, const u64* R, u64 y, int len) const {
        Nd x{lo, hi, {}, y, par, c, (u8)std::min(len, 8)};
        u64 any = 0;
        for (int e = 0; e <= k; e++)
            any |= x.R[e] = R[e] & A[e];
        if (any)
            keep(w, x);
    }
    void keep(Work& w, const Nd& x) const {
        w.nd.push_back(x);
        ((x.R[0] | x.R[1] | x.R[2]) >> (m - 1) & 1 ? w.end : w.st).push_back((u32)w.nd.size() - 1);
    }
    // places of p whose byte can come next; any: other bytes can too
    u64 places(const Nd& a, bool& any) const {
        u64 w = 0;
        for (int e = 1; e <= k; e++)
            w |= (a.R[e - 1] | a.R[e - 1] << 1) & A[e];
        any = w;
        return (a.R[0] | a.R[1] | a.R[2]) << 1;
    }
    // the state after byte c before that of a; false: none
    bool next(const Nd& a, u8 c, u64* R) const {
        const u64 b = B[c];
        R[0] = a.R[0] << 1 & b;
        for (int e = 1; e <= k; e++)
            R[e] = (a.R[e] << 1 & b) | a.R[e - 1] | a.R[e - 1] << 1 | R[e - 1] << 1;
        u64 any = 0;
        for (int e = 0; e <= k; e++)
            any |= R[e] &= A[e];
        return any;
    }
    // f(byte, rows) for every byte of cs before the rows [lo, hi)
    template <class F> void all(u64 lo, u64 hi, const u8* cs, size_t n, F f) const {
        const RunLengthBwt& V = s.bwt;
        if (s.h.arity != 1 || n <= 8) {
            for (size_t i = 0; i < n; i++) {
                u64 a = lo, b = hi;
                s.bstep(cs[i], a, b);
                if (a < b)
                    f(cs[i], a, b);
            }
            return;
        }
        const auto runs = [&](const u8* b, u32 to, u32* n) {
            const u32 nr = RunLengthBwt::runs_of(b);
            const u8* h = b + 4 + 2 * ((const uint16_t*)b)[1];
            if (nr == 0xFFFF) {
                for (u32 i = 0; i < to; i++)
                    n[h[i]]++;
                return;
            }  // the first rows of a block, by byte
            RunLengthBwt::Lengths tmp;
            const u8* l = tmp.get(b, h, nr);
            for (u32 i = 0, at = 0; at < to; i++) {
                const u32 e = std::min(at + l[i] + 1, to);
                n[h[i]] += e - at;
                at = e;
            }
        };
        const u64 *H = V.supers + (lo / RSB) * 256, *H2 = V.supers + (hi / RSB) * 256;
        const u8 *b = V.block_runs(lo), *b2 = V.block_runs(hi);
        u32 x[256] = {}, y[256] = {};
        runs(b, (u32)(lo & (V.block_rows - 1)), x);
        runs(b2, (u32)(hi & (V.block_rows - 1)), y);
        for (size_t i = 0; i < n; i++) {
            const u8 c = cs[i];
            const u64 e = H[c], e2 = H2[c];
            const u64 a = (e >> 24) + ((e & 255) == 255 ? 0 : RunLengthBwt::local(b, e)) + x[c],
                      z = (e2 >> 24) + ((e2 & 255) == 255 ? 0 : RunLengthBwt::local(b2, e2)) + y[c];
            if (a < z)
                f(c, s.h.C[c] + a, s.h.C[c] + z);
        }
    }
    // Where the next bytes of p must be unchanged, 8 bytes with some of them that occur nowhere end a state at that
    // place (j bytes of p left, y: the first bytes of its string, len of them). The next 8 bytes to look up, w of them
    // of p, from the o-th choice on (false: no more)
    struct Look {
        u64 at;
        u32 x;
        u8 c;
    };
    u64 bytes(int j, int w, u64 y) const {
        u64 v;
        memcpy(&v, pp.data() + j - w, 8);
        return (v & ((1ULL << 8 * w) - 1)) | y << 8 * w;
    }
    static constexpr u8 O[] = {4, 5, 3, 6, 2, 7, 1};
    static bool width(int S, int len, u8& o) {
        for (; o < sizeof O; o++)
            if (O[o] <= S && O[o] + len >= 8)
                return true;
        return false;
    }
    bool look(int j, int S, u64 y, int len, u8& o, Look& l) const {
        if (!width(S, len, o))
            return false;
        const u64 v = bytes(j, O[o], y);
        l.at = t->place(v, l.x);
        l.c = (u8)(v >> 32);
        return true;
    }
    // a state that goes on: at: places of p whose byte can come next; any: other bytes can too, those in ok, and lead
    // to R, at the places g
    struct Pl {
        u64 b, y, set[4];
        int j;
        u8 S, o;
    };  // a place: b: its bit, S: bytes before it that are unchanged; set: bytes that can come next there; o, y: the
        // look after that
    struct Cur {
        RunLengthBwt::Lengths tmp;
        Nd a;
        u32 id, n, x[4], np;
        u64 at, U, pl[4], ok[4], R[3];
        bool any, one;
        const TyNext *e0, *e1;
        Pl g[8];
        u32 k0, k1, d, over;
        const u8 *h, *l;
    };  // pl, x: where the bytes before it are looked up, for the n places of U; one: its rows are in one block, in
        // runs [k0, k1) of it but for d, over
    int nth(const Cur& q, u64 b) const { return __builtin_popcountll(q.U & (b - 1)); }
    int still(const u64* R, u64 b, int j) const { return sure[R[0] & b ? 0 : R[1] & b ? 1 : 2][j]; }
    void allow(Cur& q) const {
        memcpy(q.ok, t ? inp : use, sizeof inp);
        q.np = 0;
        if (!t)
            return;
        __m256i S = _mm256_loadu_si256((const __m256i*)inp);
        for (u64 v = q.R[0] | q.R[1] | q.R[2]; v; v &= v - 1) {
            const u64 b = v & -v;
            const int j = m - 1 - __builtin_ctzll(v), w = still(q.R, b, j);
            __m256i x = _mm256_loadu_si256((const __m256i*)use);
            if (w >= 7 && seen[j] == ~0u)
                x = _mm256_loadu_si256((const __m256i*)fol[j]);
            u8 o = 0;
            if (w >= 4 && q.U & b) {
                const int n = nth(q, b);
                x = _mm256_and_si256(x, t->set(q.pl[n], q.x[n]));
                o = 1;
            }
            S = _mm256_or_si256(S, x);
            if (q.np == 8) {
                memcpy(q.ok, use, sizeof use);
                q.np = 9;
                return;
            }
            Pl& g = q.g[q.np++];
            g.b = b;
            g.j = j;
            g.S = (u8)w;
            g.o = o;
            if (width(w, q.a.len + 1, g.o))
                g.y = bytes(j, O[g.o], q.a.y << 8);
            _mm256_storeu_si256((__m256i*)g.set, x);
        }
        _mm256_storeu_si256((__m256i*)q.ok, S);
    }
    void follow(int j) const {
        u64 at[256];
        u32 x[256];
        for (u8 c : by) {
            at[c] = t->place(bytes(j, 7, c), x[c]);
            hint(t->F + at[c]);
        }
        memset(fol[j], 0, sizeof fol[j]);
        for (u8 c : by)
            if (t->has(at[c], x[c], (u8)f.p[j - 3]))
                fol[j][c >> 6] |= 1ULL << (c & 63);
        seen[j] = ~0u;
    }
    static bool in(const u64* s, u8 c) { return s[c >> 6] >> (c & 63) & 1; }
    // rows in one block: which runs hold them, and for a byte before n of them its rows in the block before them
    void runs(Cur& q) const {
        const u8* b = s.bwt.block_runs(q.a.lo);
        const u32 nr = RunLengthBwt::runs_of(b), o = (u32)(q.a.lo & (s.bwt.block_rows - 1)),
                  e = o + (u32)(q.a.hi - q.a.lo);
        q.h = b + 4 + 2 * ((const uint16_t*)b)[1];
        q.l = nullptr;
        q.k0 = o;
        q.k1 = e;
        q.d = q.over = 0;
        if (nr == 0xFFFF)
            return;
        const u8* l = q.l = q.tmp.get(b, q.h, nr);
        u32 at;
        u32 k = q.k0 = RunLengthBwt::find_run(l, nr, o, at);
        q.d = o - at;
        for (;;) {
            const u32 left = nr - k;
            if (left < 64)
                break;
            const u32 t =
                64 + (u32)_mm512_reduce_add_epi64(_mm512_sad_epu8(_mm512_loadu_si512(l + k), _mm512_setzero_si512()));
            if (at + t >= e)
                break;
            at += t;
            k += 64;
        }
        while (at + l[k] + 1u < e)
            at += l[k++] + 1u;
        q.k1 = k + 1;
        q.over = at + l[k] + 1 - e;
    }
    u32 count(const Cur& q, u8 c, u64& before) const {
        const __m512i C = _mm512_set1_epi8((char)c);
        u32 n = 0;
        const u8 *h = q.h, *l = q.l;
        for (u32 x = q.k0; x < q.k1; x += 64) {
            const u32 left = q.k1 - x;
            const __mmask64 in = left >= 64 ? ~0ULL : (1ULL << left) - 1,
                            y = _mm512_mask_cmpeq_epi8_mask(in, _mm512_maskz_loadu_epi8(in, h + x), C);
            if (y)
                n += (u32)__builtin_popcountll(y) + (l ? (u32)_mm512_reduce_add_epi64(_mm512_sad_epu8(
                                                             _mm512_maskz_loadu_epi8(y, l + x), _mm512_setzero_si512()))
                                                       : 0);
        }
        if (!n)
            return 0;
        if (l) {
            if (h[q.k0] == c)
                n -= q.d;
            if (h[q.k1 - 1] == c)
                n -= q.over;
        }
        before = l ? RunLengthBwt::count_runs(h, l, q.k0, c) + (h[q.k0] == c ? q.d : 0)
                   : RunLengthBwt::count_raw(h, q.k0, c);
        return n;
    }
    static u64 soon() {
        return switches().typo_split;
    }  // steps before other threads help; tests: 0: at once, and `follow` from the first look on
    // goes on until no state is left (true) or w.steps reaches most. Many states at a time: what each needs from memory
    // is fetched ahead
    struct Kid {
        u32 i;
        u8 c;
        bool own;
        u64 lo, n, ok, R[3];
    };  // byte c before state i; ok: the places where it can be; own: R, not that of the state
    struct Pair {
        u32 kid;
        int j;
        u64 b, y;
        Look l;
        u8 S, o, len;
    };
#define ILOGS_STEP __attribute__((always_inline)) inline  // a named step of a hot loop: no call
    // 16 states of one length and what they lead to. Every step of `walk` is done for all 16 before the next one, so
    // that what a step asks from memory has arrived when the next step reads it
    struct Batch {
        static constexpr size_t G = 16;
        std::vector<Cur> cur;
        size_t g = 0;                         // states in cur
        std::vector<u32> now;                 // all states of the length at hand
        std::vector<Kid> kid;                 // a byte before a state, while it may go on
        std::vector<Pair> pr;                 // lookups in the table of typos that are not decided yet
        std::vector<u8> cs;                   // the bytes to try before the states whose rows are in two blocks:
        std::vector<std::pair<u32, u32>> cr;  // state i has cs[cr[i].first, cr[i].second)
        Batch() : cur(G) {}
    };

    // step 1: the states now[z ..] with the places of the query where each can be; asks for the table of typos, the
    // stored short strings or the block pointers of the rows
    ILOGS_STEP void open_states(Batch& b, const Work& w, size_t z) const {
        const RunLengthBwt& V = s.bwt;
        const bool rl = s.h.arity == 1;
        for (size_t i = 0; i < b.g; i++) {
            Cur& q = b.cur[i];
            q.id = b.now[z + i];
            Nd& a = q.a = w.nd[q.id];
            for (int e = 0; e <= k; e++)
                a.R[e] &= A[e];
            q.at = places(a, q.any) & (m < 64 ? (1ULL << m) - 1 : ~0ULL);
            q.e0 = nullptr;
            q.one = false;
            q.U = 0;
            q.n = 0;
            q.R[0] = q.R[1] = q.R[2] = 0;
            next(a, 0xFF, q.R);
            if (t && a.len >= 3) {
                u64 u = 0;
                for (int e = 0; e <= k; e++)
                    u |= (q.R[e] | a.R[e] << 1 | (e ? a.R[e - 1] << 2 : 0) | (e > 1 ? a.R[0] << 3 : 0)) & A[e] & sm[e];
                if (__builtin_popcountll(u) <= 4) {
                    q.U = u;
                    for (; u; u &= u - 1, q.n++) {
                        q.pl[q.n] = t->place(bytes(m - 1 - __builtin_ctzll(u), 4, a.y << 8), q.x[q.n]);
                        hint(t->F + q.pl[q.n]);
                    }
                }
            }
            if (t && a.len <= 3) {
                q.e0 = (const TyNext*)(t->at + t->id(a.y, a.len));
                hint(q.e0);
            } else if (rl) {
                q.one = a.hi >> V.block_shift == a.lo >> V.block_shift;
                hint(V.pointer_of(a.lo));
                hint(V.pointer_of(a.hi));
            }
        }
    }

    // step 2: the bytes that may stand before each state; asks for the stored bytes of a short string, or the blocks
    // of the rows and, for rows in two blocks, the counts of every byte to try
    ILOGS_STEP void wanted_bytes(Batch& b) const {
        const RunLengthBwt& V = s.bwt;
        const bool rl = s.h.arity == 1;
        std::vector<u8>& cs = b.cs;
        std::vector<std::pair<u32, u32>>& cr = b.cr;
        cs.clear();
        cr.assign(b.g, {0, 0});
        for (size_t i = 0; i < b.g; i++) {
            Cur& q = b.cur[i];
            if (q.any)
                allow(q);
            if (q.e0) {
                const u32* z = (const u32*)q.e0;
                also_read(z);
                also_read(z + 1);
                q.e0 = t->e + z[0];
                q.e1 = t->e + z[1];
                for (const char* x = (const char*)q.e0; x < (const char*)q.e1; x += 64)
                    hint(x);
                also_read(q.e1 - 1);
                continue;
            }
            if (rl)
                V.fetch_block(q.a.lo);
            if (q.one)
                continue;
            if (rl)
                V.fetch_block(q.a.hi);
            cr[i].first = (u32)cs.size();
            if (q.any) {
                for (int y = 0; y < 4; y++)
                    for (u64 v = q.ok[y] & use[y]; v; v &= v - 1)
                        cs.push_back((u8)(64 * y + __builtin_ctzll(v)));
            } else
                for (u64 x = q.at; x;) {
                    const u8 c = (u8)f.p[m - 1 - __builtin_ctzll(x)];
                    x &= ~B[c];
                    cs.push_back(c);
                }
            cr[i].second = (u32)cs.size();
            if (!rl)
                continue;
            const u64 *H = V.supers + q.a.lo / RSB * 256, *H2 = V.supers + q.a.hi / RSB * 256;
            for (u32 x = cr[i].first; x < cr[i].second; x++) {
                hint(H + cs[x]);
                if (H2 != H)
                    hint(H2 + cs[x]);
            }
        }
    }

    // step 3: asks for the rest of the blocks, whose sizes are known now
    ILOGS_STEP void read_blocks_ahead(const Batch& b) const {
        const RunLengthBwt& V = s.bwt;
        for (size_t i = 0; i < b.g; i++) {
            const Cur& q = b.cur[i];
            if (!q.e0)
                for (u64 r : {q.a.lo, q.a.hi}) {
                    const u8 *blk = V.block_runs(r), *b0 = V.block_start(r);
                    const u32 nr = ((const uint16_t*)blk)[0];
                    const u8* e = blk + 4 + 2 * ((const uint16_t*)blk)[1] +
                                  RunLengthBwt::run_bytes(nr, V.block_rows, blk + 4 + 2 * ((const uint16_t*)blk)[1]);
                    for (const u8* x = b0 + 384; x < e; x += 64)
                        hint(x);
                    if (q.one)
                        break;
                }
        }
    }

    // Byte c before state q (number I of the batch), with rows [lo, lo + n) if they are known: a kid if the query
    // allows it, with a lookup per place of the query where the table of typos has to agree
    void put_kid(Batch& b, u32 I, Cur& q, int len, u8 c, u64 lo, u64 n) const {
        std::vector<Kid>& kid = b.kid;
        std::vector<Pair>& pr = b.pr;
        const u32 at = (u32)kid.size();
        if (!B[c] && t && q.np < 9) {  // a byte that the query does not have: the places were found by `allow`
            bool any = false;
            for (u32 x = 0; x < q.np; x++) {
                const Pl& g = q.g[x];
                if (!in(g.set, c))
                    continue;
                if (!any) {
                    kid.push_back({I, c, false, lo, n, 0, {}});
                    any = true;
                }
                if (g.o >= sizeof O) {
                    kid[at].ok |= g.b;
                    continue;
                }
                Pair r{at, g.j, g.b, q.a.y << 8 | c, {}, g.S, g.o, (u8)len};
                const u64 v = g.y | (u64)c << 8 * O[g.o];
                r.l.at = t->place(v, r.l.x);
                r.l.c = (u8)(v >> 32);
                hint(t->F + r.l.at);
                pr.push_back(r);
            }
            return;
        }
        Kid y{I, c, true, lo, n, 0, {}};
        if (!next(q.a, c, y.R))
            return;
        const u64 R = y.R[0] | y.R[1] | y.R[2];
        if (!t || R >> (m - 1) & 1) {
            y.ok = ~0ULL;
            kid.push_back(y);
            return;
        }
        const size_t p0 = pr.size();
        for (u64 v = R; v; v &= v - 1) {
            const u64 bit = v & -v;
            const int j = m - 1 - __builtin_ctzll(v), S = still(y.R, bit, j);
            u8 o = 0;
            if (S >= 4 && q.U & bit) {
                const int x = nth(q, bit);
                if (!t->has(q.pl[x], q.x[x], c))
                    continue;
                o = 1;
            }
            Pair r{at, j, bit, q.a.y << 8 | c, {}, (u8)S, o, (u8)len};
            if (!look(j, S, r.y, len, r.o, r.l)) {
                y.ok |= bit;
                continue;
            }
            hint(t->F + r.l.at);
            pr.push_back(r);
        }
        if (y.ok || pr.size() > p0)
            kid.push_back(y);
    }

    // step 4: the kids of every state: from the stored bytes of a short string, from the runs of the one block its
    // rows are in (their rows are counted later, for those that stay), or by a step back for every byte to try
    ILOGS_STEP void kids_of_states(Batch& b) const {
        b.kid.clear();
        b.pr.clear();
        for (size_t i = 0; i < b.g; i++) {
            const u32 I = (u32)i;
            Cur& q = b.cur[i];
            const int len = std::min(q.a.len + 1, 8);
            if (q.e0) {
                for (const TyNext* x = q.e0; x < q.e1; x++) {
                    const u8 c = (u8)(x->hi >> 24);
                    if (q.any ? in(q.ok, c) : (B[c] & q.at) != 0)
                        put_kid(b, I, q, len, c, (u64)(x->hi >> 12 & 4095) << 32 | x->lo,
                                (u64)(x->hi & 4095) << 32 | x->n);
                }
                continue;
            }
            if (q.one) {
                runs(q);
                if (!q.any) {
                    for (u64 x = q.at; x;) {
                        const u8 c = (u8)f.p[m - 1 - __builtin_ctzll(x)];
                        x &= ~B[c];
                        put_kid(b, I, q, len, c, 0, 0);
                    }
                    continue;
                }
                u64 no[4];
                for (int y = 0; y < 4; y++)
                    no[y] = ~(q.ok[y] & use[y]);
                for (u32 r = q.k0; r < q.k1; r++) {
                    const u8 c = q.h[r];
                    u64& y = no[c >> 6];
                    if (y >> (c & 63) & 1)
                        continue;
                    y |= 1ULL << (c & 63);
                    put_kid(b, I, q, len, c, 0, 0);
                }
                continue;
            }
            all(q.a.lo, q.a.hi, b.cs.data() + b.cr[i].first, b.cr[i].second - b.cr[i].first,
                [&](u8 c, u64 lo, u64 hi) { put_kid(b, I, q, len, c, lo, hi - lo); });
        }
    }

    // step 5: the lookups, one more byte each at a time, until the table of typos has said yes or no to each
    ILOGS_STEP void settle_lookups(Batch& b) const {
        std::vector<Kid>& kid = b.kid;
        std::vector<Pair>& pr = b.pr;
        while (!pr.empty()) {
            size_t n = 0;
            for (size_t i = 0; i < pr.size(); i++) {
                Pair r = pr[i];
                if (!t->has(r.l.at, r.l.x, r.l.c))
                    continue;
                r.o++;
                if (!look(r.j, r.S, r.y, r.len, r.o, r.l)) {
                    kid[r.kid].ok |= r.b;
                    continue;
                }
                hint(t->F + r.l.at);
                pr[n++] = r;
            }
            pr.resize(n);
        }
    }

    // step 6: the kids with a place left, and with rows; asks for the counts their first row needs
    ILOGS_STEP void drop_dead_kids(Batch& b) const {
        const RunLengthBwt& V = s.bwt;
        std::vector<Kid>& kid = b.kid;
        size_t n = 0;
        for (auto& y : kid) {
            if (!y.ok)
                continue;
            const Cur& q = b.cur[y.i];
            if (!y.own)
                memcpy(y.R, q.R, sizeof y.R);
            u64 any = 0;
            for (int e = 0; e <= k; e++)
                any |= y.R[e] &= y.ok;
            if (!any)
                continue;
            if (q.one) {
                y.n = count(q, y.c, y.lo);
                if (!y.n)
                    continue;
                hint(V.supers + (q.a.lo / RSB) * 256 + y.c);
            }
            kid[n++] = y;
        }
        kid.resize(n);
    }

    bool walk(Work& w, u64 most) const {
        constexpr size_t G = Batch::G;
        Batch b;
        const RunLengthBwt& V = s.bwt;
        const bool rl = s.h.arity == 1, main = &w == &W;
        while (!w.st.empty()) {
            b.now.clear();
            b.now.swap(w.st);  // all strings of one length
            for (size_t z = 0; z < b.now.size(); z += G) {
                if (w.steps >= most) {
                    w.st.insert(w.st.end(), b.now.begin() + z, b.now.end());
                    return false;
                }
                b.g = std::min(G, b.now.size() - z);
                w.steps += b.g;
                open_states(b, w, z);
                wanted_bytes(b);
                if (rl)
                    read_blocks_ahead(b);
                kids_of_states(b);
                // a place of the query that many lookups ask about gets its own table (`follow`)
                if (main && t)
                    for (auto& r : b.pr)
                        if (r.j >= 7 && r.S >= 7 && seen[r.j] != ~0u && ++seen[r.j] > (soon() ? 150 : 0))
                            follow(r.j);
                settle_lookups(b);
                drop_dead_kids(b);
                for (auto& y : b.kid) {
                    const Cur& q = b.cur[y.i];
                    if (q.one)
                        y.lo += s.h.C[y.c] + V.head(y.c, q.a.lo);
                    keep(w, Nd{y.lo,
                               y.lo + y.n,
                               {y.R[0], y.R[1], y.R[2]},
                               q.a.y << 8 | y.c,
                               q.id,
                               y.c,
                               (u8)std::min(q.a.len + 1, 8)});
                }
            }
        }
        return true;
    }
#undef ILOGS_STEP
    Hit hit(const Work& w, u32 e) const {
        Hit h;
        h.lo = w.nd[e].lo;
        h.hi = w.nd[e].hi;
        const Work* v = &w;
        for (u32 x = e;;) {
            h.x += (char)v->nd[x].c;
            const u32 y = v->nd[x].par;
            if (y == ~0u)
                return h;
            if (y & OUT) {
                v = &W;
                x = y & ~OUT;
            } else
                x = y;
        }
    }  // OUT: a string of W
    static constexpr u32 OUT = 1u << 31;
    // all strings found (true), or about `most` states looked at so far
    bool run(u64 most, int T) {
        if (done)
            return true;
        if (k > 2)
            return false;
        if (T > 1 && most && !walk(W, std::min(most, soon())) && W.steps < most &&
            W.st.size() >= 8) {  // the states that are left, some at a time, on any thread
            std::vector<u32> st;
            st.swap(W.st);
            const size_t some = std::max<size_t>(1, std::min<size_t>(32, st.size() / (2 * T)));
            std::atomic<size_t> nx{0};
            std::atomic<u64> sum{W.steps};
            std::mutex mu;
            parallel(T, [&](int) {
                std::vector<Hit> mine;
                std::vector<u32> back;
                Work w;
                for (size_t i; (i = nx.fetch_add(some)) < st.size();) {
                    const size_t e = std::min(st.size(), i + some);
                    const u64 was = sum;
                    if (was >= most) {
                        back.insert(back.end(), &st[i], &st[0] + e);
                        continue;
                    }
                    w.nd.clear();
                    w.st.clear();
                    w.end.clear();
                    w.steps = 0;
                    for (size_t x = i; x < e; x++) {
                        const Nd& a = W.nd[st[x]];
                        add(w, a.par == ~0u ? ~0u : a.par | OUT, a.c, a.lo, a.hi, a.R, a.y, a.len);
                    }
                    const bool all = walk(w, most - was);
                    sum += w.steps;
                    if (all)
                        for (u32 e : w.end)
                            mine.push_back(hit(w, e));
                    else
                        back.insert(back.end(), &st[i], &st[0] + e);
                }
                std::lock_guard<std::mutex> l(mu);
                hits.insert(hits.end(), mine.begin(), mine.end());
                W.st.insert(W.st.end(), back.begin(), back.end());
            });
            W.steps = sum;
            if (!W.st.empty())
                return false;
        } else if (!walk(W, most))
            return false;
        for (u32 e : W.end)
            hits.push_back(hit(W, e));
        if (left)
            rest();
        for (auto& h : hits)
            total += h.hi - h.lo;
        return done = true;
    }
    void rest() {  // the rows of a string stand side by side among those
        std::vector<u64> r, y;
        u64 lo = 0, hi = s.h.n;
        for (int i = left; i-- > 0;)
            s.bstep((u8)f.p[i], lo, hi);
        s.places((const u8*)f.p.data(), left, lo, hi, y, 1);
        u64 F[256] = {};
        for (int j = 0; j < m; j++)
            F[(u8)f.p[j]] |= 1ULL << j;
        const size_t old = hits.size();
        for (u64 x : y)
            s.text.fetch(std::min(s.h.n - 1, x + left));
        std::vector<std::pair<std::string, u64>> t;
        for (u64 x : y) {
            const u64 a = std::min(s.h.n - 1, x + left);
            t.emplace_back();
            const u64 z = m - left + k;
            s.text.copy(a, std::min(z, s.h.n - 1 - a), t.back().first);
            if (t.back().first.size() < z)  // the mark after the last event, which counts for the order
                t.back().first += (char)0xFF;
        }
        std::sort(t.begin(), t.end());
        for (size_t v = 0; v < t.size(); v++)
            r.push_back(lo + v);  // the order of the rows is that of the text after them
        for (size_t v = 0; v < y.size(); v++) {
            const std::string& z = t[v].first;
            const u64 n = z.size();
            u64 R[3] = {};
            for (int e = 0; e <= k; e++)
                R[e] = (left + e < 64 ? 1ULL << (left + e) : 0) - (1ULL << (left - 1));  // bit j: j + 1 bytes used
            for (u64 i = 0; i <= n; i++) {
                if (R[k] >> (m - 1) & 1) {
                    const std::string x = f.p.substr(0, left) + z.substr(0, i);
                    if (hits.size() > old && hits.back().x == x) {
                        hits.back().hi++;
                        break;
                    }
                    hits.push_back({x, r[v], r[v] + 1});
                    break;
                }
                if (i == n || (u8)z[i] >= 0xFA)
                    break;
                const u64 b = F[(u8)z[i]];
                u64 Q[3];
                Q[0] = R[0] << 1 & b;
                for (int e = 1; e <= k; e++)
                    Q[e] = (R[e] << 1 & b) | R[e - 1] | R[e - 1] << 1 | Q[e - 1] << 1;
                memcpy(R, Q, sizeof R);
            }
        }
        if (hits.size() == old || !old)
            return;
        std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) { return a.x < b.x; });
        hits.erase(std::unique(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) { return a.x == b.x; }),
                   hits.end());
    }
    // the split of p into k + 1 pieces with the fewest rows (c: rows of p[i, j))
    Strs cut(const double* c) {
        const std::string& p = f.p;
        const int q = k + 1, M = m + 1;
        std::vector<double> own, g((q + 1) * M, 1e300);
        std::vector<int> from((q + 1) * M, 0);
        g[0] = 0;
        if (!c) {
            own.assign(M * M, 0);
            for (int j = 1; j <= m; j++) {
                u64 lo = 0, hi = s.h.n;
                for (int i = j - 1; i >= 0 && lo < hi; i--) {
                    s.bstep((u8)p[i], lo, hi);
                    own[i * M + j] = lo < hi ? hi - lo : 0;
                }
            }
            c = own.data();
        }
        for (int x = 1; x <= q; x++)
            for (int j = 2 * x; j <= m; j++)
                for (int i = 2 * (x - 1); i + 2 <= j; i++)
                    if (g[(x - 1) * M + i] + c[i * M + j] < g[x * M + j]) {
                        g[x * M + j] = g[(x - 1) * M + i] + c[i * M + j];
                        from[x * M + j] = i;
                    }
        Strs o;
        rows = (u64)g[q * M + m];
        for (int x = q, j = m; x; x--) {
            const int i = from[x * M + j];
            const std::string y = p.substr(i, j - i);
            if (std::find(o.begin(), o.end(), y) == o.end())
                o.push_back(y);
            j = i;
        }
        return o;
    }
};
}  // namespace ilogs_search
