// The suffixes of a text in order (its suffix array and its BWT), made in parts: the text is cut into pieces below 2
// GB, every piece is sorted on its own (libsais with numbers of 32 bits, many pieces at a time), and neighbours are
// merged until one is left. The order is that of the whole text, so the result does not depend on the pieces.
//
// The text is that of a segment: each event as 0xFF + its bytes, then one 0xFA; 0xFE does not occur.
//
// A piece alone. A piece ends with the 0xFF of an event, so what follows it is the content Y of that event. Two
// suffixes of the piece that are equal up to its end differ by what follows the last 0xFF of the shorter one, Y, and
// what follows a 0xFF within the piece. So every 0xFF that is followed by less than Y is made a 0xFE while the piece is
// sorted; then the end of the piece, which sorts before everything, gives the order of the whole text.
//
// Two neighbours. A suffix of the right one, B, has a rank among those of the left one, A: how many of A are smaller.
// From the rank r of a suffix, that of the suffix one byte (c) longer to the left is C[c] + (c among the first r bytes
// of the BWT of A), the step of a backward search: one place in memory per byte of B. The places of B are walked in
// many stretches at a time. A stretch starts some bytes to the right of its end with "any rank" (from 0 to all) and is
// exact once both bounds meet.
#pragma once
#include "builders.hpp"
#include "libsais.h"
#include <array>
#include <atomic>
#include <thread>

namespace ilogs_search {

// Compares the content of event a with everything after it to that of event d: whether it is less. The events are the
// symbols of the comparison, and equal stretches of events are used again (Z algorithm), so that many equal events in
// a row (empty ones, copies) take no longer than others.
struct EventOrder {
    const u8* T;
    const u64* D;  // where the 0xFF of every event is
    u64 nd, n;
    u64 d;               // the event compared with
    std::vector<u64> Z;  // Z[k]: equal events from d + k and from d on
    u64 zl = 0, zr = 0;  // the stretch [zl, zr) of the last k that reached furthest: equal to the one from 0 on

    EventOrder(const u8* T, const u64* D, u64 nd, u64 n, u64 d) : T(T), D(D), nd(nd), n(n), d(d) {}
    u64 end(u64 e) const { return e + 1 < nd ? D[e + 1] : n - 1; }  // past its content
    bool same(u64 a, u64 b) const {
        const u64 l = end(a) - D[a];
        return a == b || (end(b) - D[b] == l && !memcmp(T + D[a], T + D[b], l));
    }
    u64 z(u64 k) {
        while (Z.size() <= k) {
            const u64 i = Z.size();
            if (!i) {
                Z.push_back(nd - d);
                continue;
            }
            u64 v = i < zr ? std::min(zr - i, Z[i - zl]) : 0;
            if (i + v >= zr || i >= zr) {
                while (d + i + v < nd && same(d + v, d + i + v))
                    v++;
                zl = i;
                zr = i + v;
            }
            Z.push_back(v);
        }
        return Z[k];
    }
    // the first difference: events a and d, both with v equal events before them
    bool differ(u64 a, u64 v) const {
        const u64 x = a + v, y = d + v;
        if (x == nd || y == nd)
            return x > y;  // the text ends (0xFA, less than 0xFF): what ends first is less
        const u64 lx = end(x) - D[x], ly = end(y) - D[y];
        const int c = memcmp(T + D[x], T + D[y], std::min(lx, ly));
        if (c)
            return c < 0;
        const u8 cx = T[D[x] + std::min(lx, ly)], cy = T[D[y] + std::min(lx, ly)];
        return cx < cy;
    }
    // f(a, less) for the events [a, e), in order; none of them is d
    template <class F> void each(u64 a, u64 e, F f) {
        u64 l = 0, r = 0;  // events [l, r) are equal to those from d on
        for (u64 i = a; i < e; i++) {
            u64 v = i < r ? std::min(r - i, z(i - l)) : 0;
            if (i + v >= r) {
                while (i + v < nd && d + v < nd && same(d + v, i + v))
                    v++;
                l = i;
                r = i + v;
            }
            f(i, differ(i, v));
        }
    }
};

struct Suffixes {
    // a stretch of the text with its suffixes in order
    struct Node {
        u64 a, e;         // text [a, e)
        u64 da, de;       // events whose 0xFF is in it; the last one is at e - 1, unless the text ends
        int first, last;  // its pieces
        u64 start;        // the row of the suffix at a
    };
    u8* T;
    u64 n;
    const u64* D;
    u64 nd;
    int threads;
    std::vector<Node> pieces;
    std::vector<int32_t*> sa;  // per piece: its suffixes in order, from the start of the piece
    // per row: the byte before it and the piece it is from. A node has the rows from its a on
    u8 *bwt = nullptr, *of = nullptr;
    std::vector<u64> at;  // per block of BLOCK rows and piece: its rows before
    static constexpr u64 BLOCK = LB * 512;

    // false: not a text for this (0xFE, one event too long)
    static bool fits(const u8* T, u64 n, const u64* D, u64 nd, int threads) {
        std::atomic<bool> ok{n > 2 && nd > 1 && T[n - 1] == 0xFA && D[0] == 0};
#pragma omp parallel for schedule(static) num_threads(threads)
        for (u64 a = 0; a < n; a += 1 << 20)
            if (memchr(T + a, 0xFE, std::min<u64>(n - a, 1 << 20)))
                ok = false;
        return ok;
    }

    Suffixes(u8* T, u64 n, const u64* D, u64 nd, int threads) : T(T), n(n), D(D), nd(nd), threads(threads) {}
    ~Suffixes() { release(); }
    void release() {
        for (size_t k = 0; k < sa.size(); k++)
            big_drop(sa[k], (pieces[k].e - pieces[k].a) * 4);
        sa.clear();
        big_drop(of, n);
        big_drop(bwt, n);
        of = bwt = nullptr;
    }

    // The pieces: about `want` of them, cut after the 0xFF of an event; false: one is too long
    bool cut(u64 want) {
        u64 a = 0, da = 0;
        for (u64 k = 1; a < n; k++) {
            const u64 to = n / want * k;
            u64 de = k >= want ? nd : (u64)(std::lower_bound(D, D + nd, to) - D) + 1;  // events before the cut
            de = std::min(std::max(de, da + 1), nd);
            Node p{a, de >= nd ? n : D[de - 1] + 1, da, de, (int)pieces.size(), (int)pieces.size(), 0};
            if (p.e - p.a >= (1ULL << 31) - 16)
                return false;
            pieces.push_back(p);
            a = p.e;
            da = de;
        }
        return pieces.size() <= 255;
    }

    // the events of [da, de) whose content is less than that of event d, one bit each from da on
    std::vector<u64> less(u64 da, u64 de, u64 d, int threads) const {
        std::vector<u64> m((de - da) / 64 + 1, 0);
        const u64 C = std::max<u64>(1 << 16, (de - da) / (threads * 4) + 1) / 64 * 64 + 64;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u64 x = da; x < de; x += C)
            EventOrder(T, D, nd, n, d).each(x, std::min(de, x + C), [&](u64 i, bool l) {
                m[(i - da) >> 6] |= (u64)l << ((i - da) & 63);
            });
        return m;
    }

    void sort_piece(int k, int t) {
        const Node& p = pieces[k];
        const u64 m = p.e - p.a;
        sa[k] = (int32_t*)big_alloc(m * 4);
        if (libsais_omp(T + p.a, sa[k], (int32_t)m, 0, nullptr, t) != 0)
            abort();
    }

    void sort_pieces() {
        const int K = (int)pieces.size();
        sa.assign(K, nullptr);
        std::vector<std::vector<u64>> low(K);  // the 0xFF that are a 0xFE meanwhile
        for (int k = 0; k + 1 < K; k++)        // the last piece ends with the text: nothing follows
            low[k] = less(pieces[k].da, pieces[k].de - 1, pieces[k].de - 1, threads);
        const auto mark = [&](u8 c) {
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
            for (int k = 0; k < K; k++)
                for (u64 w = 0; w < low[k].size(); w++)
                    for (u64 m = low[k][w]; m; m &= m - 1)
                        T[D[pieces[k].da + 64 * w + __builtin_ctzll(m)]] = c;
        };
        mark(0xFE);
        std::atomic<int> next{0};
        const int side = std::min(K, threads), each = std::max(1, threads / side);
        std::vector<std::thread> crew;
        for (int i = 0; i < side; i++)
            crew.emplace_back([&, each] {
                for (int k; (k = next++) < K;)
                    sort_piece(k, each);
            });
        for (auto& c : crew)
            c.join();
        mark(0xFF);
        bwt = big_alloc(n);
        of = big_alloc(n);
#pragma omp parallel num_threads(threads)
        for (int k = 0; k < K; k++) {
            Node& p = pieces[k];
            const int32_t* s = sa[k];
#pragma omp for schedule(static)
            for (u64 i = 0; i < p.e - p.a; i++) {
                const u64 x = p.a + (u64)s[i];
                bwt[p.a + i] = T[x ? x - 1 : n - 1];
                of[p.a + i] = (u8)k;
                if (!s[i])
                    p.start = i;
            }
        }
    }

    // The BWT of a node in blocks of R rows, each with all that a step needs
    struct alignas(64) Block {
        static constexpr u64 R = 256, MID = R / 2;
        u8 b[R];       // the BWT
        u32 cnt[256];  // how often every byte occurs before the middle of the block, since the last entry of `base`
    };
    static_assert(sizeof(Block) == 1280);
    // what a merge works with
    struct Room {
        Block* blocks;
        u8 *gap, *arena;
        u64 bytes;  // at arena
        int threads;
    };
    struct Rank {
        static constexpr u64 R = Block::R, WIDE = 1ULL << 23, CHUNK = 8192;  // blocks per entry of `base`, per task
        Block* const B;
        const u64 n, nb;
        std::vector<std::array<u64, 256>> base;
        u64 C[257];

        // the BWT of n rows at b into blocks at `to`
        Rank(const u8* b, u64 n, Block* to, int threads) : B(to), n(n), nb(n / R + 1) {
            const u64 chunks = (nb + CHUNK - 1) / CHUNK;
            std::vector<std::array<u64, 256>> f(chunks + 1);
#pragma omp parallel for schedule(static) num_threads(threads)
            for (u64 c = 0; c < chunks; c++) {
                f[c + 1].fill(0);
                for (u64 k = c * CHUNK; k < std::min(nb, (c + 1) * CHUNK); k++) {
                    const u64 m = std::min(R, n - k * R);
                    memcpy(B[k].b, b + k * R, m);
                    memset(B[k].b + m, 0, R - m);
                    for (u64 i = 0; i < m; i++)
                        f[c + 1][B[k].b[i]]++;
                }
            }
            f[0].fill(0);
            for (u64 c = 0; c < chunks; c++)
                for (int x = 0; x < 256; x++)
                    f[c + 1][x] += f[c][x];
            C[0] = 0;
            for (int x = 0; x < 256; x++)
                C[x + 1] = C[x] + f[chunks][x];
            for (u64 c = 0; c < chunks; c += WIDE / CHUNK)
                base.push_back(f[c]);
#pragma omp parallel for schedule(static) num_threads(threads)
            for (u64 c = 0; c < chunks; c++) {
                u32 v[256];
                for (int x = 0; x < 256; x++)
                    v[x] = (u32)(f[c][x] - base[c / (WIDE / CHUNK)][x]);
                for (u64 k = c * CHUNK; k < std::min(nb, (c + 1) * CHUNK); k++) {
                    for (u64 i = 0; i < Block::MID; i++)
                        v[B[k].b[i]]++;
                    memcpy(B[k].cnt, v, sizeof v);
                    for (u64 i = Block::MID; i < R; i++)
                        v[B[k].b[i]]++;
                }
            }
        }
        // c in rows [0, r): those between r and the middle of its block, which are in two lines of memory
        u64 occ(u8 c, u64 r) const {
            const Block& x = B[r / R];
            const u32 o = r % R;
            const bool low = o < Block::MID;
            const u32 k = low ? o : o - Block::MID;  // of the half: rows [k, MID), or [0, k)
            const u8* p = x.b + (low ? 0 : Block::MID);
            const __m512i v = _mm512_set1_epi8((char)c);
            const u64 below0 = _bzhi_u64(~0ULL, std::min(k, 64u)), below1 = _bzhi_u64(~0ULL, std::max(k, 64u) - 64),
                      flip = low ? ~0ULL : 0;
            const u64 z = __builtin_popcountll(_mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p), v) & (below0 ^ flip)) +
                          __builtin_popcountll(_mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p + 64), v) & (below1 ^ flip));
            return base[r / R / WIDE][c] + x.cnt[c] + ((z ^ flip) - flip);
        }
        void fetch(u8 c, u64 r) const {
            const Block& x = B[r / R];
            const u8* p = x.b + (r % R & Block::MID);
            __builtin_prefetch(x.cnt + c);
            __builtin_prefetch(p);
            __builtin_prefetch(p + 64);
        }
    };

    // Counts how often every number below n is added, by many threads. A counter would be another place in memory per
    // step (read, and written back), so the numbers are kept in lists, one per STRETCH of them, and every now and then
    // each list is counted by one thread. Lists are chains of chunks; a number takes 3 bytes.
    struct Tally {
        static constexpr u32 SHIFT = 22, LINE = 21, LINES = 64;  // numbers per line of 64 bytes, lines per chunk
        static constexpr u32 TURN = 2048;  // numbers added between two looks at full(): each may start a chunk
        const u64 n, lists;
        const int threads;
        u8* const gap;                       // the counts modulo 256
        std::vector<std::vector<u64>> more;  // a number once for every 256
        struct alignas(64) Mine {
            std::vector<u8> memory;
            u8* lines = nullptr;                   // the line being filled of every list
            std::vector<u8> have;                  // numbers in it
            std::vector<u32> at;                   // the line of the arena it goes to; ~0: none yet
            std::vector<std::vector<u32>> chunks;  // of every list
            u8* arena = nullptr;
            u64 used = 0, most = 0;  // chunks
        };
        std::vector<Mine> mine;

        Tally(u64 n, u8* gap, u8* arena, u64 bytes, int threads)
            : n(n), lists((n >> SHIFT) + 1), threads(threads), gap(gap), more(threads), mine(threads) {
            const u64 each = bytes / threads / (64 * LINES);
#pragma omp parallel for schedule(static, 1) num_threads(threads)
            for (int t = 0; t < threads; t++) {
                Mine& m = mine[t];
                m.memory.assign(lists * 64 + 64, 0);
                m.lines = (u8*)(((uintptr_t)m.memory.data() + 63) & ~63ULL);
                m.have.assign(lists, 0);
                m.at.assign(lists, ~0u);
                m.chunks.resize(lists);
                m.arena = arena + t * each * 64 * LINES;
                m.most = each;
            }
#pragma omp parallel for schedule(static) num_threads(threads)
            for (u64 a = 0; a < n; a += 1 << 20)
                memset(gap + a, 0, std::min<u64>(1 << 20, n - a));
        }
        static u64 need(u64 n, int threads) {  // bytes: a started chunk per list and thread, and room to work
            return ((n >> SHIFT) + 1 + 8192) * threads * 64 * LINES;
        }
        bool full(const Mine& m) const { return m.used + TURN > m.most; }
        void add(Mine& m, u64 r) {
            const u64 l = r >> SHIFT;
            u8& h = m.have[l];
            const u32 x = (u32)(r & ((1u << SHIFT) - 1));
            memcpy(m.lines + 64 * l + 3 * h, &x, 4);  // (the last number of a line writes its last byte too)
            if (++h == LINE) {
                h = 0;
                u32& a = m.at[l];
                if (a % LINES == LINES - 1) {  // ~0 too
                    m.chunks[l].push_back((u32)m.used);
                    a = (u32)m.used++ * LINES;
                } else
                    a++;
                _mm512_stream_si512((__m512i*)(m.arena + 64ULL * a), _mm512_load_si512(m.lines + 64 * l));
            }
        }
        // called by all threads of a team at the same time: counts all lists and empties them
        void count(int t) {
            _mm_sfence();
#pragma omp barrier
#pragma omp for schedule(dynamic, 1)
            for (u64 l = 0; l < lists; l++) {
                u8* const g = gap + (l << SHIFT);
                std::vector<u64>& over = more[t];
                const auto line = [&](const u8* p, u32 k) {
                    for (u32 i = 0; i < k; i++) {
                        u32 x;
                        memcpy(&x, p + 3 * i, 4);
                        x &= (1u << 24) - 1;
                        if (__builtin_expect(!++g[x], 0))
                            over.push_back((l << SHIFT) + x);
                    }
                };
                for (Mine& m : mine) {
                    for (size_t c = 0; c < m.chunks[l].size(); c++) {
                        const u64 a = (u64)m.chunks[l][c] * LINES,
                                  e = c + 1 == m.chunks[l].size() ? (u64)m.at[l] + 1 : a + LINES;
                        for (u64 i = a; i < e; i++)
                            line(m.arena + 64 * i, LINE);
                    }
                    line(m.lines + 64 * l, m.have[l]);
                    m.have[l] = 0;
                    m.at[l] = ~0u;
                    m.chunks[l].clear();
                }
            }
            mine[t].used = 0;
#pragma omp barrier
        }
    };

    // The ranks of the suffixes of B = T[A.e, e) among those of A, to a Tally
    struct Ranks {
        const Suffixes& s;
        const Node &A, &B;
        const Rank& R;
        std::vector<u64> low;  // the events of B whose content is less than that of the event that B starts with
        Tally& tally;
        u64 CF;  // C of 0xFF

        Ranks(const Suffixes& s, const Node& A, const Node& B, const Rank& R, Tally& tally)
            : s(s), A(A), B(B), R(R), low(s.less(B.da, B.de, A.de - 1, tally.threads)), tally(tally) {
            // the BWT of A has the byte before A (0xFF, or the 0xFA of the end), which is none of its text
            CF = R.C[0xFF] - (A.a == 0);
        }

        // from the rank of a suffix to that of c + the suffix; c = 0xFF: the start of event d
        u64 step(u8 c, u64 r, u64 d) const {
            if (__builtin_expect(c != 0xFF, 1))
                return R.C[c] + R.occ(c, r);
            const u64 o = R.occ(c, r);
            bool l;  // whether the content of event d is less than what follows A; else the last 0xFF of A is before it
            if (d >= B.da && d < B.de)
                l = low[(d - B.da) >> 6] >> ((d - B.da) & 63) & 1;
            else {
                l = false;
                EventOrder(s.T, s.D, s.nd, s.n, A.de - 1).each(d, d + 1, [&](u64, bool x) { l = x; });
            }
            return CF + o - (A.a && A.start < r ? 1 : 0) + (l ? 0 : 1);
        }

        // the rank of the suffix at x, if reading at most `most` bytes to its right settles it
        bool settle(u64 x, u64& r) const {
            const u64 na = A.e - A.a;
            for (u64 most = 256; most <= 1 << 20; most *= 16) {
                const u64 to = std::min(s.n, x + most);
                u64 lo = 0, hi = to == s.n ? 0 : na;
                u64 d = std::upper_bound(s.D, s.D + s.nd, to - 1) - s.D;  // events that start before `to`
                for (u64 p = to; p-- > x;) {
                    const u8 c = s.T[p];
                    if (c == 0xFF)
                        d--;
                    const bool one = lo == hi;
                    lo = step(c, lo, d);
                    hi = one ? lo : step(c, hi, d);
                }
                if (lo == hi) {
                    r = lo;
                    return true;
                }
                if (to == s.n)
                    break;
            }
            return false;
        }

        void run() {
            const int threads = tally.threads;
            const u64 m = B.e - B.a, L = std::max<u64>(1 << 14, m / (threads * 256ULL) + 1);
            // stretches [from, to) that start with a known rank at `to`; where none is found, the one to the right
            // goes on
            struct Stretch {
                u64 from, to, r;
            };
            std::vector<Stretch> v((m + L - 1) / L);
            std::vector<u8> ok(v.size());
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
            for (size_t i = 0; i < v.size(); i++) {
                v[i] = {B.a + i * L, std::min(B.e, B.a + (i + 1) * L), 0};
                ok[i] = settle(v[i].to, v[i].r);
            }
            if (!ok.back()) {  // from the end of the text, whose rank is known
                u64 r = 0, d = s.nd;
                for (u64 p = s.n; p-- > B.e;) {
                    d -= s.T[p] == 0xFF;
                    r = step(s.T[p], r, d);
                }
                v.back().r = r;
                ok.back() = 1;
            }
            size_t k = v.size();
            for (size_t i = v.size(); i-- > 0;)
                if (ok[i])
                    v[--k] = v[i];
                else
                    v[k].from = v[i].from;
            v.erase(v.begin(), v.begin() + k);
            std::sort(v.begin(), v.end(),
                      [](const Stretch& a, const Stretch& b) { return a.to - a.from > b.to - b.from; });
            std::atomic<size_t> next{0};
            std::atomic<int> busy{1};
#pragma omp parallel num_threads(threads)
            {
                constexpr u32 G = 32;
                struct Walk {
                    const u8 *p, *from;  // p: past the next byte
                    u64 r, d;
                    bool on;  // r is that of a suffix of this stretch, not yet counted
                } w[G];
                const int t = omp_get_thread_num();
                Tally::Mine& mine = tally.mine[t];
                u32 k = 0;
                const auto fill = [&](Walk& x) {
                    const size_t i = next++;
                    if (i >= v.size())
                        return false;
                    x = {s.T + v[i].to, s.T + v[i].from, v[i].r,
                         (u64)(std::upper_bound(s.D, s.D + s.nd, v[i].to - 1) - s.D), false};
                    return true;
                };
                while (k < G && fill(w[k]))
                    k++;
                while (busy) {
                    while (k && !tally.full(mine))
                        for (u32 turn = 0; turn < Tally::TURN / G; turn++)
                            for (u32 i = 0; i < k; i++) {
                                Walk& x = w[i];
                                if (x.p == x.from) {
                                    if (!fill(x))
                                        x = w[--k];
                                    if (i >= k || x.p == x.from)
                                        continue;
                                }
                                const u8 c = *--x.p;
                                x.d -= c == 0xFF;
                                x.r = step(c, x.r, x.d);
                                tally.add(mine, x.r);
                                R.fetch(x.p[-1], x.r);
                            }
                    tally.count(t);
#pragma omp single
                    busy = 0;
                    busy += k > 0;  // (all threads, after the one that sets it to 0)
#pragma omp barrier
                }
            }
        }
    };

    // A and its right neighbour B to one node; their rows are at A.a of (bwt, of) and go to the same place of (b2, o2)
    Node merge(const Node& A, const Node& B, u8* b2, u8* o2, const Room& w) const {
        const u64 na = A.e - A.a, nb = B.e - B.a;
        const int threads = w.threads;
        u8* const gap = w.gap;
        const Rank R(bwt + A.a, na, w.blocks, threads);
        Tally g(na + 1, gap, w.arena, w.bytes, threads);
        Ranks(*this, A, B, R, g).run();
        std::vector<u64> more;
        for (auto& x : g.more)
            more.insert(more.end(), x.begin(), x.end());
        std::sort(more.begin(), more.end());
        const u64 C = std::max<u64>(1 << 16, na / (threads * 16ULL)) / 512 * 512, nc = na / C + 1;
        std::vector<u64> first(nc + 1, 0);
#pragma omp parallel for schedule(static) num_threads(threads)
        for (u64 c = 0; c < nc; c++) {
            u64 z = 0;
            for (u64 i = c * C; i < std::min(na + 1, (c + 1) * C); i++)
                z += gap[i];
            z += 256 * (std::lower_bound(more.begin(), more.end(), (c + 1) * C) -
                        std::lower_bound(more.begin(), more.end(), c * C));
            first[c + 1] = z;
        }
        for (u64 c = 0; c < nc; c++)
            first[c + 1] += first[c];
        if (first[nc] != nb)
            throw std::runtime_error("suffixes: a merge lost rows");
        Node o{A.a, B.e, A.da, B.de, A.first, B.last, 0};
        const u8 *ab = bwt + A.a, *ao = of + A.a, *bb = bwt + B.a, *bo = of + B.a;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u64 c = 0; c < nc; c++) {
            u64 j = first[c], i = c * C;
            const u64 e = std::min(na + 1, (c + 1) * C);
            const u64* m = more.data() + (std::lower_bound(more.begin(), more.end(), i) - more.begin());
            const u64* me = more.data() + more.size();
            u8 *x = b2 + A.a + i + j, *y = o2 + A.a + i + j;
            while (i < e) {
                // rows of A without one of B before them, 64 at a time (i is a multiple of 64)
                const __m512i v = _mm512_loadu_si512(gap + i);
                if (i + 64 <= std::min(e, na) && !_mm512_test_epi8_mask(v, v) && (m == me || *m >= i + 64)) {
                    if (A.start - i < 64)
                        o.start = A.start + j;
                    _mm512_storeu_si512(x, _mm512_loadu_si512(ab + i));
                    _mm512_storeu_si512(y, _mm512_loadu_si512(ao + i));
                    i += 64;
                    x += 64;
                    y += 64;
                    continue;
                }
                const u64 e2 = std::min(e, i + 64);
                for (; i < e2; i++) {
                    u64 z = gap[i];
                    for (; m != me && *m == i; m++)
                        z += 256;
                    if (z) {
                        if (z < 16)
                            for (u64 q = 0; q < z; q++) {
                                x[q] = bb[j + q];
                                y[q] = bo[j + q];
                            }
                        else {
                            memcpy(x, bb + j, z);
                            memcpy(y, bo + j, z);
                        }
                        x += z;
                        y += z;
                        j += z;
                    }
                    if (i < na) {
                        if (i == A.start)
                            o.start = i + j;
                        *x++ = ab[i];
                        *y++ = ao[i];
                    }
                }
            }
        }
        return o;
    }

    void merge_all() {
        std::vector<Node> v = pieces;
        if (v.size() < 2)
            return;
        // used again by every level: new memory costs time (what is not touched costs nothing)
        u8 *b2 = big_alloc(n), *o2 = big_alloc(n);
        const u64 blocks = n / Block::R + v.size() + 1, room = Tally::need(n, threads);
        Block* const memory = (Block*)big_alloc(blocks * sizeof(Block));
        u8 *const gap = big_alloc(blocks * Block::R), *const arena = big_alloc(room);
        const int levels = omp_get_max_active_levels();
        omp_set_max_active_levels(2);
        while (v.size() > 1) {
            const double t0 = now();
            // the merges of a level run side by side, with a share of the threads each
            const int pairs = v.size() / 2, side = std::min(pairs, threads), each = threads / side;
            std::vector<Node> w((v.size() + 1) / 2);
            std::vector<u64> before(pairs + 1, 0);  // blocks of the pairs before
            for (int i = 0; i < pairs; i++)
                before[i + 1] = before[i] + (v[2 * i].e - v[2 * i].a) / Block::R + 1;
#pragma omp parallel for schedule(dynamic, 1) num_threads(side)
            for (int i = 0; i < pairs; i++) {
                const u64 bytes = room / side / 4096 * 4096;
                w[i] = merge(v[2 * i], v[2 * i + 1], b2, o2,
                             {memory + before[i], gap + before[i] * Block::R, arena + bytes * omp_get_thread_num(),
                              bytes, each});
            }
            if (v.size() % 2) {
                const Node& x = w.back() = v.back();
#pragma omp parallel for schedule(static) num_threads(threads)
                for (u64 a = x.a; a < x.e; a += 1 << 20) {
                    memcpy(b2 + a, bwt + a, std::min<u64>(1 << 20, x.e - a));
                    memcpy(o2 + a, of + a, std::min<u64>(1 << 20, x.e - a));
                }
            }
            std::swap(bwt, b2);
            std::swap(of, o2);
            v.swap(w);
            printf("[step] merged to %zu: %.1f s\n", v.size(), now() - t0);
            fflush(stdout);
        }
        omp_set_max_active_levels(levels);
        big_drop(b2, n);
        big_drop(o2, n);
        big_drop((u8*)memory, blocks * sizeof(Block));
        big_drop(gap, blocks * Block::R);
        big_drop(arena, room);
    }

    // where the rows of every piece are, for each()
    void number() {
        const u64 K = pieces.size(), nb = (n + BLOCK - 1) / BLOCK;
        at.assign((nb + 1) * K, 0);
#pragma omp parallel for schedule(static) num_threads(threads)
        for (u64 b = 0; b < nb; b++)
            for (u64 i = b * BLOCK; i < std::min(n, (b + 1) * BLOCK); i++)
                at[(b + 1) * K + of[i]]++;
        for (u64 b = 1; b <= nb; b++)
            for (u64 k = 0; k < K; k++)
                at[b * K + k] += at[(b - 1) * K + k];
    }

    // sorts; `want` pieces
    bool sort(u64 want) {
        if (!cut(want))
            return false;
        double t = now();
        sort_pieces();
        printf("[step] %zu pieces sorted: %.1f s\n", pieces.size(), now() - t);
        fflush(stdout);
        merge_all();
        number();
        return true;
    }

    // the places in the text of rows [a - left, a + m) to o - left ..; a is the first row of a block
    void places(u64 a, u64 left, u64 m, u64* o) const {
        const u64 K = pieces.size();
        const int32_t *p[256], *q[256];
        for (u64 k = 0; k < K; k++)
            p[k] = q[k] = sa[k] + at[a / BLOCK * K + k];
        for (u64 i = 1; i <= left; i++) {
            const u8 k = of[a - i];
            *(o - i) = pieces[k].a + (u64) * --q[k];
        }
        for (u64 i = 0; i < m; i++) {
            const u8 k = of[a + i];
            o[i] = pieces[k].a + (u64)*p[k]++;
        }
    }
};

}  // namespace ilogs_search
