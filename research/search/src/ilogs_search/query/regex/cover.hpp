// The rows of the matches of an expression, as far as they are found with a limited number of steps, and what is left
// (included by query.hpp after rx.hpp). Backward search with the automaton of the reversed expression, all bytes before
// a range of rows in one step, the largest ranges first. Every match goes through a range that is complete (`yes`: each
// of its rows is a match) or was not looked at further (`rest`), so the events of both together hold all matches, and
// when little is left its rows are followed in the text to the end.
#pragma once
#include "index/shard.hpp"
#include "query/regex/automata.hpp"
#include "index/sets.hpp"
namespace ilogs_search {
// f(c, lo, hi): the rows that start with byte c and go on as rows [lo, hi) do, for every byte of `want` that occurs
// before one of them
template <class F> static inline void bytes_before(const Shard& s, u64 lo, u64 hi, const BSet& want, F f) {
    const u64* C = s.h.C;
    if (lo >= hi)
        return;
    if (lo == 0 && hi == s.h.n) {
        for (int c = 0; c < 256; c++)
            if (want.has((u8)c) && C[c + 1] > C[c])
                f((u8)c, C[c], C[c + 1]);
        return;
    }
    if (s.h.arity != 1) {
        for (int c = 0; c < 256; c++)
            if (want.has((u8)c)) {
                u64 a = lo, b = hi;
                s.bstep((u8)c, a, b);
                if (a < b)
                    f((u8)c, a, b);
            }
        return;
    }
    const RunLengthBwt& R = s.bwt;
    const u64 m = R.block_rows - 1;
    static thread_local u32 A[256], B[256];  // all 0 between calls
    RunLengthBwt::Lengths tmp0, tmp1;
    const auto runs = [](const u8* b, const u8*& h, const u8*& l, RunLengthBwt::Lengths& tmp) {
        const u32 nr = RunLengthBwt::runs_of(b);
        h = b + 4 + 2 * ((const u16*)b)[1];
        l = tmp.get(b, h, nr);
        return nr;
    };
    const u8 *h, *l;
    const u8* b = R.block_runs(lo);
    const u32 nr = runs(b, h, l, tmp0), o = (u32)(lo & m);
    const u64* S = R.supers + (lo / RSB) * 256;
    if (lo >> R.block_shift == (hi - 1) >> R.block_shift) {  // in one block: only the bytes that are there
        const u32 e = o + (u32)(hi - lo);
        BSet seen;
        u32 k = 0, at = 0;
        if (nr == 0xFFFF) {
            for (u32 i = 0; i < o; i++)
                A[h[i]]++;
            for (u32 i = o; i < e; i++) {
                B[h[i]]++;
                seen.add(h[i]);
            }
        } else {
            k = RunLengthBwt::find_run(l, nr, o, at);
            const u32 k0 = k, a0 = at;
            for (; k < nr && at < e; at += l[k++] + 1u) {
                B[h[k]] += std::min(e, at + l[k] + 1u) - std::max(o, at);
                seen.add(h[k]);
            }
            if (seen.count() > 12) {
                for (u32 i = 0; i < k0; i++)
                    A[h[i]] += l[i] + 1u;
            } else
                for (int i = 0; i < 4; i++)
                    for (u64 x = seen.w[i]; x; x &= x - 1) {
                        const u8 c = (u8)(64 * i + __builtin_ctzll(x));
                        if (want.has(c))
                            A[c] = (u32)RunLengthBwt::count_runs(h, l, k0, c);
                    }
            A[h[k0]] += o - a0;
        }
        for (int i = 0; i < 4; i++)
            for (u64 x = seen.w[i]; x; x &= x - 1) {
                const u8 c = (u8)(64 * i + __builtin_ctzll(x));
                const u32 n = B[c], a = A[c];
                B[c] = A[c] = 0;
                if (!want.has(c))
                    continue;
                const u64 y = S[c], p = C[c] + (y >> 24) + RunLengthBwt::local(b, y) + a;
                f(c, p, p + n);
            }
        if (nr == 0xFFFF || seen.count() > 12)
            memset(A, 0, sizeof A);
        return;
    }
    const auto count = [&](const u8* h, const u8* l, u32 nr, u32 o, u32* A) {
        if (nr == 0xFFFF) {
            for (u32 i = 0; i < o; i++)
                A[h[i]]++;
            return;
        }
        u32 at = 0;
        for (u32 k = 0; k < nr && at < o; k++) {
            const u32 n = std::min(o - at, l[k] + 1u);
            A[h[k]] += n;
            at += n;
        }
    };
    const u8* b2 = R.block_runs(hi);
    const u8 *h2, *l2;
    const u32 nr2 = runs(b2, h2, l2, tmp1);
    const u64* S2 = R.supers + (hi / RSB) * 256;
    count(h, l, nr, o, A);
    count(h2, l2, nr2, (u32)(hi & m), B);
    for (int i = 0; i < 4; i++)
        for (u64 x = want.w[i]; x; x &= x - 1) {
            const u8 c = (u8)(64 * i + __builtin_ctzll(x));
            const u64 y = S[c], y2 = S2[c];
            if ((y & 255) == 255 && S == S2)
                continue;
            const u64 p = (y >> 24) + ((y & 255) == 255 ? 0 : RunLengthBwt::local(b, y) + A[c]),
                      q = (y2 >> 24) + ((y2 & 255) == 255 ? 0 : RunLengthBwt::local(b2, y2) + B[c]);
            if (q > p)
                f(c, C[c] + p, C[c] + q);
        }
    memset(A, 0, sizeof A);
    memset(B, 0, sizeof B);
}
struct RxCover {
    typedef std::pair<u64, u64> Range;
    struct Way {
        u64 lo, hi;
        u32 s;
    };
    std::unique_ptr<RxNfa> N;
    std::unique_ptr<RxDfa> d;
    std::vector<Range> yes;
    std::vector<Way> rest;
    u64 ny = 0, nr = 0, steps = 0;  // rows of yes and rest
    struct To {
        BSet want;
        bool all = false;
        u32 to[256];
    };
    std::vector<std::unique_ptr<To>> info;
    const To& of(u32 s) {
        if (info.size() <= s / d->S)
            info.resize(s / d->S + 64);
        auto& p = info[s / d->S];
        if (p)
            return *p;
        p.reset(new To);
        p->all = true;
        std::fill(p->to, p->to + 256, RxDfa::NO);
        for (u32 c = 1; c <= N->W; c++) {
            const u32 t = d->to(s, c);
            p->all &= t == RxDfa::MATCH;
            if (t == RxDfa::NO)
                continue;
            if (c == N->W) {
                p->want.add(0xFF);
                p->to[0xFF] = t;
            } else
                for (u32 i = N->byte_of[c]; i < N->byte_of[c + 1]; i++) {
                    p->want.add(N->bytes[i]);
                    p->to[N->bytes[i]] = t;
                }
        }
        return *p;
    }
    void put(u32 s, u64 lo, u64 hi, std::vector<Way>& w) {
        if (s == RxDfa::NO)
            return;
        if (s == RxDfa::MATCH || of(s & ~RxDfa::FAST).all) {
            yes.push_back({lo, hi});
            ny += hi - lo;
        } else
            w.push_back({lo, hi, s & ~RxDfa::FAST});
    }
    // most: ranges to look at, limit: seconds; ranges of at most `few` rows are left to be followed in the text
    void run(const Shard& s, const RxTree& T, int root, u64 most, u64 few, int threads, double limit = 1e9) {
        const double t0 = now();
        std::vector<Way> w;
        if (start(s, T, root, w))
            go(s, w, most, few, threads, limit - (now() - t0));
    }
    bool stuck = false;    // more steps left as many rows as before
    bool steady = false;   // goes on all the same
    bool taken = false;    // `yes` was copied and cleared: what more steps would add to it would not be seen
    bool patient = false;  // there are so many events to read otherwise that this may take longer to turn out
    // goes on with the ranges that are left; the new complete ones are added to `yes`
    void more(const Shard& s, u64 most, u64 few, int threads, double limit) {
        std::vector<Way> w;
        w.swap(rest);
        nr = 0;
        go(s, w, steps + most, few, threads, limit);
    }
    // the first ranges, one per run of bytes that act alike. false: every row is a match
    bool start(const Shard& s, const RxTree& T, int root, std::vector<Way>& w) {
        N.reset(new RxNfa());
        N->open(T, root, true, s.h.C);
        d.reset(new RxDfa(*N));
        const u64* C = s.h.C;
        // what follows a match can matter (\b, $): one range of rows per run of bytes that act alike
        u32 st[4];
        for (int k = 0; k < 4; k++) {
            st[k] = d->first((RxNfa::Kind)k) & ~RxDfa::FAST;
            for (int j = 0; j < k; j++) {
                bool eq = true;
                for (u32 c = 1; c <= N->W && eq; c++) {
                    const u32 a = d->to(st[j], c), b = d->to(st[k], c);
                    eq = a == b || (a < RxDfa::NO && b < RxDfa::NO && (a & ~RxDfa::FAST) == (b & ~RxDfa::FAST));
                }
                if (eq) {
                    st[k] = st[j];
                    break;
                }
            }
        }
        const auto merge = [&](auto of_byte, const BSet* want) {
            for (int c = 0; c < 256;) {
                if (C[c + 1] == C[c] || (want && !want->has((u8)c))) {
                    c++;
                    continue;
                }
                const u32 t = of_byte((u8)c);
                int e = c + 1;
                for (int j = e; j < 256; j++) {
                    if (C[j + 1] == C[j])
                        continue;
                    if ((want && !want->has((u8)j)) || of_byte((u8)j) != t)
                        break;
                    e = j + 1;
                }
                put(t, C[c], C[e], w);
                c = e;
            }
        };
        if (st[0] == st[1] && st[1] == st[2] && st[2] == st[3]) {
            const To& f = of(st[0]);
            if (f.all) {
                yes.push_back({0, s.h.n});
                ny = s.h.n;
                return false;
            }
            merge([&](u8 c) { return f.to[c]; }, &f.want);
        } else
            for (int c = 0; c < 256;) {
                const auto k = [&](int c) {
                    return c == 0xFF || c == 0xFA ? st[0] : st[N->kind((u8)c)];
                };
                int e = c + 1;
                while (e < 256 && (C[e + 1] == C[e] || k(e) == k(c)))
                    e++;
                if (C[e] > C[c])
                    w.push_back({C[c], C[e], k(c)});
                c = e;
            }
        return true;
    }
    void go(const Shard& s, std::vector<Way>& w, u64 most, u64 few, int threads, double limit) {
        const double t0 = now();
        const u64 steps1 = steps;
        const bool timed = limit < 1e6;
        std::vector<Way> z;
        std::vector<u8> late;  // parts of 64 ranges for which there was no time
        // ranges for which there is time, at the speed so far
        const auto affordable = [&] {
            if (!timed)
                return ~0ULL;
            const double t = now() - t0, each = steps > steps1 + 50 ? std::max(3e-7, t / (steps - steps1)) : 1e-6;
            return (unsigned long long)(std::max(0.0, limit - t) / each);
        };
        // was: the ranges when the rows had last become clearly fewer
        struct Kid {
            u32 t;
            u64 lo, hi;
        };
        std::vector<const To*> go;
        std::vector<Way> was;
        u64 pend0 = 0, step0 = 0, rest0 = 0, nr0 = 0;
        std::vector<std::vector<Kid>> out;
        while (!w.empty()) {
            // Of the first ranges only the byte after the match is known. If it is the end of an event, it is counted
            // to the next event: such rows would have the wrong event, so the first step is always taken
            const bool first = !steps;
            z.clear();
            for (auto& x : w)
                if (x.hi - x.lo <= few && !first) {
                    rest.push_back(x);
                    nr += x.hi - x.lo;
                } else
                    z.push_back(x);
            if (z.empty())
                break;
            if (!first) {
                u64 p = 0;
                for (auto& x : z)
                    p += x.hi - x.lo;
                if (!pend0 || p < pend0 * .7) {
                    pend0 = p;
                    step0 = steps;
                    was = z;
                    rest0 = rest.size();
                    nr0 = nr;
                } else if (!steady && steps > 1000 + 4 * step0 + (patient ? p / 100 : 0)) {
                    stuck = true;
                    rest.resize(rest0);
                    nr = nr0 + pend0;
                    rest.insert(rest.end(), was.begin(), was.end());
                    break;
                }
            }
            const u64 left = first ? z.size() : std::min<u64>(most > steps ? most - steps : 0, affordable());
            if (z.size() > left) {
                std::nth_element(z.begin(), z.begin() + left, z.end(),
                                 [](const Way& a, const Way& b) { return a.hi - a.lo > b.hi - b.lo; });
                for (size_t i = left; i < z.size(); i++) {
                    rest.push_back(z[i]);
                    nr += z[i].hi - z[i].lo;
                }
                z.resize(left);
                if (z.empty())
                    break;
            }
            steps += z.size();
            w.clear();
            go.clear();
            for (auto& x : z)
                go.push_back(&of(x.s));
            const size_t P = 64, n = (z.size() + P - 1) / P;
            if (out.size() < n)
                out.resize(n);
            const RunLengthBwt& R = s.bwt;
            const bool rl = s.h.arity == 1;
            late.assign(n, 0);
            par(z.size() < 256 ? 1 : threads, n, [&](size_t p, int) {
                auto& o = out[p];
                o.clear();
                late[p] = p && !first && timed && now() - t0 > limit;
                if (late[p])
                    return;
                const size_t a = p * P, e = std::min(z.size(), a + P);
                if (rl)
                    for (size_t i = a; i < e; i++) {
                        hint(R.pointer_of(z[i].lo));
                        hint(R.pointer_of(z[i].hi));
                        hint_pages(R.supers + (z[i].lo / RSB) * 256, 2048);
                        hint_pages(R.supers + (z[i].hi / RSB) * 256, 2048);
                        if (g_on_disk) {
                            R.fetch_block(z[i].lo);
                            R.fetch_block(z[i].hi);
                        }
                    }
                for (size_t i = a; i < e; i++) {
                    if (rl) {
                        if (i == a)
                            for (size_t j = a; j < std::min(e, a + 6); j++) {
                                R.fetch_block(z[j].lo);
                                if ((z[j].hi - 1) >> R.block_shift != z[j].lo >> R.block_shift)
                                    R.fetch_block(z[j].hi);
                            }
                        if (i + 6 < e) {
                            R.fetch_block(z[i + 6].lo);
                            if ((z[i + 6].hi - 1) >> R.block_shift != z[i + 6].lo >> R.block_shift)
                                R.fetch_block(z[i + 6].hi);
                        }
                    }
                    const To& f = *go[i];
                    bytes_before(s, z[i].lo, z[i].hi, f.want,
                                 [&](u8 c, u64 lo, u64 hi) { o.push_back({f.to[c], lo, hi}); });
                }
            });
            for (size_t p = 0; p < n; p++)
                if (late[p])
                    for (size_t i = p * P; i < std::min(z.size(), p * P + P); i++) {
                        rest.push_back(z[i]);
                        nr += z[i].hi - z[i].lo;
                        steps--;
                    }
            for (size_t p = 0; p < n; p++)
                steps += out[p].size() / 16;
            for (size_t p = 0; p < n; p++)
                for (auto& k : out[p])
                    put(k.t, k.lo, k.hi, w);
        }
    }
    // the bytes before rows r[a..e) from the index itself, until the automaton has decided; most need few. Up to 64
    // neighboring rows in the same state take a step with the reads of one, and part where their bytes differ; the
    // steps of up to 32 groups overlap. left: rows still open after `most` steps (loops over long texts), which are
    // cheaper to follow in the text
    static void walk(const Shard& s, RxDfa& D, const std::vector<u64>& r, const std::vector<u32>& st, size_t a,
                     size_t e, std::vector<u8>& good, std::vector<u32>& left, u32 most = 256) {
        struct Gr {
            u64 row, mask;
            u32 at, x, k;
        };
        struct Ch {
            u64 row, mask, in;
            u32 at, x, k;
            u8 c;
        };
        const RunLengthBwt& R = s.bwt;
        const size_t G = 32;
        static thread_local std::vector<Gr> wait, act;
        static thread_local std::vector<Ch> ch;
        wait.clear();
        act.clear();
        for (size_t z = e; z > a;) {
            size_t y = z - 1;
            while (y > a && r[y - 1] + 1 == r[y] && st[y - 1] == st[y] && z - y < 64)
                y--;
            wait.push_back({r[y], z - y == 64 ? ~0ULL : (1ULL << (z - y)) - 1, (u32)(y - a), st[y] & ~RxDfa::FAST, 0});
            z = y;
        }
        while (!act.empty() || !wait.empty()) {
            while (act.size() < G && !wait.empty()) {
                act.push_back(wait.back());
                wait.pop_back();
                hint(R.pointer_of(act.back().row));
            }
            for (size_t i = 0; i < act.size(); i++) {
                Gr& g = act[i];
                const u32 o = (u32)(g.row & (R.block_rows - 1)), top = 63 - __builtin_clzll(g.mask);
                if (o + top >= R.block_rows) {
                    const u32 w = (u32)R.block_rows - o;
                    wait.push_back({g.row + w, g.mask >> w, g.at + w, g.x, g.k});
                    g.mask &= (1ULL << w) - 1;
                }
                R.fetch_block(g.row);
            }
            ch.clear();
            for (Gr& g : act) {
                if (!g.mask)
                    continue;
                const u8* b = R.block_runs(g.row);
                const u32 nr = RunLengthBwt::runs_of(b), bo = (u32)(g.row & (R.block_rows - 1));
                const u8* H = b + 4 + 2 * ((const u16*)b)[1];
                RunLengthBwt::Lengths tmp;
                const u8* L = tmp.get(b, H, nr);
                const auto put = [&](u32 f, u64 part, u8 c, auto rank) {
                    u32 x = D.to(g.x, c == 0xFF ? D.N.W : D.N.cls[c]);
                    if (x == RxDfa::MATCH) {
                        for (u64 m = part; m; m &= m - 1)
                            good[a + g.at + f + __builtin_ctzll(m)] = 1;
                        return;
                    }
                    if (x >= RxDfa::NO || c == 0xFF)
                        return;
                    if (g.k + 1 >= most) {
                        for (u64 m = part; m; m &= m - 1)
                            left.push_back(g.at + f + __builtin_ctzll(m));
                        return;
                    }
                    ch.push_back({g.row + f, part, rank(), g.at + f, x & ~RxDfa::FAST, g.k + 1, c});
                    hint(R.supers + ((g.row + f) / RSB) * 256 + c);
                };
                if (nr == 0xFFFF)
                    while (g.mask) {
                        const u32 f = (u32)__builtin_ctzll(g.mask);
                        const u8 c = H[bo + f];
                        u32 t = f + 1;
                        while (t < 64 && (g.mask >> t & 1) && H[bo + t] == c)
                            t++;
                        const u64 part = (g.mask >> f) & (t - f == 64 ? ~0ULL : (1ULL << (t - f)) - 1);
                        put(f, part, c, [&] { return (u64)RunLengthBwt::count_raw(H, bo + f, c); });
                        g.mask &= ~(part << f);
                    }
                else {
                    u32 at, f = (u32)__builtin_ctzll(g.mask), k = RunLengthBwt::find_run(L, nr, bo + f, at);
                    while (true) {
                        const u32 end = at + L[k] + 1u - bo;
                        const u64 part = (g.mask >> f) & (end - f >= 64 ? ~0ULL : (1ULL << (end - f)) - 1);
                        put(f, part, H[k],
                            [&] { return (u64)RunLengthBwt::count_runs(H, L, k, H[k]) + (bo + f - at); });
                        g.mask &= ~(part << f);
                        if (!g.mask)
                            break;
                        f = (u32)__builtin_ctzll(g.mask);
                        while (at + L[k] + 1u <= bo + f)
                            at += L[k++] + 1u;
                    }
                }
            }
            act.clear();
            for (const Ch& c : ch) {
                const Gr g{s.h.C[c.c] + R.head(c.c, c.row) + c.in, c.mask, c.at, c.x, c.k};
                if (act.size() < 2 * G) {
                    act.push_back(g);
                    hint(R.pointer_of(g.row));
                } else
                    wait.push_back(g);
            }
        }
    }
    // good: which of the rows r, each in the state st, lead to a match; LATE: not known until the time `end`
    enum : u8 { LATE = 2 };
    void settle(const Shard& s, const std::vector<u64>& r, const std::vector<u32>& st, std::vector<u8>& good, int T,
                double end = 1e300) const {
        const size_t P = 128, n = (r.size() + P - 1) / P;
        good.assign(r.size(), 0);
        const int U = r.size() < 512 ? 1 : T;
        std::vector<std::unique_ptr<RxDfa>> own(U);
        par(U, n, [&](size_t p, int who) {
            if (!own[who])
                own[who].reset(new RxDfa(*d));
            RxDfa& D = *own[who];
            const size_t a = p * P, e = std::min(r.size(), a + P);
            std::vector<u64> in, at;
            std::vector<u32> left;
            if (end < 1e299 && now() > end) {
                std::fill(good.begin() + a, good.begin() + e, (u8)LATE);
                return;
            }
            if (s.h.arity == 1) {
                walk(s, D, r, st, a, e, good, left);
                if (left.empty())
                    return;
            } else
                for (size_t i = a; i < e; i++)
                    left.push_back((u32)(i - a));
            const auto late = [&](size_t j) {  // to locate a row takes long
                if (end > 1e299 || now() < end)
                    return false;
                for (; j < left.size(); j++)
                    good[a + left[j]] = LATE;
                return true;
            };
            if (late(0))
                return;
            for (u32 i : left)
                in.push_back(r[a + i]);
            s.locate_rows(in, at);
            std::string t;
            if (!s.text.z)
                for (u64 x : at)
                    if (x > 64) {
                        s.text.fetch(x - 1);
                        s.text.fetch(x - 64);
                    }
            u32 blocks = 0;
            for (size_t j = 0; j < left.size(); j++) {
                if (late(j))
                    return;
                const size_t i = a + left[j];
                u64 q = at[j];
                u32 x = st[i];
                while (x < RxDfa::NO) {
                    if (!q) {
                        x = D.to(x & ~RxDfa::FAST, N->W);
                        break;
                    }
                    if (++blocks % 64 == 0 && late(j))  // a loop can go through all of a long text
                        return;
                    const u64 b = q > 128 ? q - 128 : 0;
                    t.clear();
                    s.text.copy(b, q - b, t);
                    while (q > b && x < RxDfa::NO) {
                        const u8 c = (u8)t[--q - b];
                        x = D.to(x & ~RxDfa::FAST, c == 0xFF ? N->W : N->cls[c]);
                        if (c == 0xFF && x < RxDfa::NO)
                            x = RxDfa::NO;
                    }
                }
                good[i] = x == RxDfa::MATCH;
            }
        });
    }
    // follows the rows that are left to the end, those of events with keep(event): their numbers, their events, and
    // which are those of matches
    struct Followed {
        std::vector<u64> row;
        std::vector<u32> event, state;
        std::vector<u8> match;
    };
    template <class F> Followed decide(const Shard& s, F keep, int T, double end = 1e300) const {
        Followed o;
        std::vector<u64>& r = o.row;
        std::vector<u32>&st = o.state, ev;
        {
            std::vector<Range> v;
            for (auto& x : rest)
                v.push_back({x.lo, x.hi});
            s.docs_of(v.data(), v.size(), ev);
        }
        size_t k = 0;
        for (auto& x : rest)
            for (u64 i = x.lo; i < x.hi; i++, k++)
                if (keep(ev[k])) {
                    r.push_back(i);
                    st.push_back(x.s);
                    o.event.push_back(ev[k]);
                }
        settle(s, r, st, o.match, T, end);
        return o;
    }
    // the rows of matches among those that are left become rows of `yes`; nothing is left then, but for rows that
    // were not followed until the time `end`
    template <class F> void follow(const Shard& s, F keep, int T, double end = 1e300) {
        const Followed x = decide(s, keep, T, end);
        rest.clear();
        nr = 0;
        for (size_t i = 0; i < x.row.size(); i++) {
            if (x.match[i] == LATE) {
                rest.push_back({x.row[i], x.row[i] + 1, x.state[i]});
                nr++;
            }
            if (x.match[i] != 1)
                continue;
            if (!yes.empty() && yes.back().second == x.row[i])
                yes.back().second++;
            else
                yes.push_back({x.row[i], x.row[i] + 1});
            ny++;
        }
    }
    // Those of the events z (ascending) that hold a match among the rows that are left: only their rows are followed.
    // (The rows of `yes` are not looked at.) late: not all were followed until the time `end`
    std::vector<u32> among(const Shard& s, const std::vector<u32>& z, int T, double end, bool& late) const {
        std::vector<u64> bits(1024, 0);  // most other events are ruled out by the last 16 bits of their numbers
        for (u32 x : z)
            bits[x >> 6 & 1023] |= 1ULL << (x & 63);
        const auto wanted = [&](u32 x) {
            return (bits[x >> 6 & 1023] >> (x & 63) & 1) && std::binary_search(z.begin(), z.end(), x);
        };
        const Followed f = decide(s, wanted, T, end);
        late = late || std::find(f.match.begin(), f.match.end(), LATE) != f.match.end();
        std::vector<u32> o;
        for (size_t i = 0; i < f.row.size(); i++)
            if (f.match[i])
                o.push_back(f.event[i]);
        std::sort(o.begin(), o.end());
        o.erase(std::unique(o.begin(), o.end()), o.end());
        return o;
    }
    // Are rows left of which only the byte after the match is known, the end of an event (\b, $)? That byte is counted
    // to the next event, so the event of such a row is not the one of its match
    bool ends_left(const Shard& s) const {
        return std::any_of(rest.begin(), rest.end(), [&](const Way& x) { return x.hi > s.h.C[0xFF]; });
    }
    // Adds to out those of the events `of` that hold a match among the rows that are left, some rows at a time: an
    // event that matched is not looked at again. on(share): asked now and then, with the share of the rows done; false:
    // enough. most_s: seconds for the rows between two of these, as a loop can take each of them through all of a long
    // text. false: they took longer, so not all were followed
    template <class F> bool among(const Shard& s, const EvSet& of, EvSet& out, int T, double most_s, F on) const {
        struct Part {  // some rows, and after the look those of wanted events
            std::vector<Way> v;
            std::vector<u64> r;
            std::vector<u32> st, in;
            u64 n = 0;
        };
        constexpr u64 LOOK = 1 << 16;  // rows of a part
        std::vector<Part> parts;
        std::vector<u64> r;
        std::vector<u32> st, in;
        std::vector<u8> good;
        u64 done = 0, most = 1 << 11;  // rows looked at; followed at once
        bool late = false;
        const auto settled = [&](u64 rows) {
            const double t0 = now();
            settle(s, r, st, good, T, t0 + most_s);
            if (now() - t0 < most_s / 4)  // twice as many still end in time
                most = std::min<u64>(2 * most, 1 << 20);
            for (size_t i = 0; i < r.size(); i++)
                if (good[i] == LATE)
                    late = true;
                else if (good[i])
                    out.add(in[i]);
            r.clear();
            st.clear();
            in.clear();
            return !late && on((double)rows / nr);
        };
        size_t i = 0;
        u64 at = 0;  // so many rows of rest[i] are done
        for (size_t many = 1; i < rest.size(); many = std::min<size_t>(2 * many, 8 * T)) {
            if (!on((double)done / nr))
                return true;
            parts.clear();
            while (parts.size() < many && i < rest.size()) {
                parts.emplace_back();
                Part& p = parts.back();
                while (i < rest.size() && p.n < LOOK) {
                    const u64 lo = rest[i].lo + at, hi = std::min(rest[i].hi, lo + LOOK - p.n);
                    p.v.push_back({lo, hi, rest[i].s});
                    p.n += hi - lo;
                    at += hi - lo;
                    if (hi == rest[i].hi) {
                        i++;
                        at = 0;
                    }
                }
            }
            par(std::min<int>(T, (int)parts.size()), parts.size(), [&](size_t j, int) {
                Part& p = parts[j];
                std::vector<Range> rows;
                std::vector<u32> ev;
                for (auto& x : p.v)
                    rows.push_back({x.lo, x.hi});
                s.docs_of(rows.data(), rows.size(), ev);
                const u32* d = ev.data();
                for (auto& x : p.v)
                    for (u64 y = x.lo; y < x.hi; y++, d++)
                        if (of.has(*d) && !out.has(*d)) {
                            p.r.push_back(y);
                            p.st.push_back(x.s);
                            p.in.push_back(*d);
                        }
            });
            for (auto& p : parts) {
                for (size_t j = 0; j < p.r.size(); j++) {
                    if (out.has(p.in[j]))
                        continue;
                    r.push_back(p.r[j]);
                    st.push_back(p.st[j]);
                    in.push_back(p.in[j]);
                    if (r.size() == most && !settled(done + p.n * j / p.r.size()))
                        return !late;
                }
                done += p.n;
            }
        }
        settled(done);
        return !late;
    }
    double cost(const Sets& E, bool rt) const {
        double t = 0;
        for (auto& x : yes)
            t += E.cost(x.first, x.second, rt);
        return t + nr * (rt ? 5e-9 : 8e-7) + rest.size() * 1e-7;
    }
    std::vector<Range> rows() const {
        std::vector<Range> o = yes;
        for (auto& x : rest)
            o.push_back({x.lo, x.hi});
        return o;
    }
};
// The expression as alternatives. Those without large gaps are looked up as they are; of the others the atoms between
// the gaps, which every match holds
struct RxAlts {
    RxTree T;
    struct Alt {
        int root;
        bool fine;
        std::vector<int> atoms;
        std::vector<std::pair<int, u64>> segs;
        bool loop;  // the pieces leave out what a loop says (up_to)
    };
    std::vector<Alt> v;
    bool wide(int n) const {
        const auto& x = T.t[n];
        if (x.k == RxTree::BEHIND || x.k == RxTree::AHEAD)
            return true;
        if (x.k == RxTree::REP && x.hi > x.lo + 3 && T.t[x.v[0]].k == RxTree::SET && (T.t[x.v[0]].s & T.P).count() > 64)
            return true;
        for (int c : x.v)
            if (wide(c))
                return true;
        return false;
    }
    bool loops(int n) const {
        const auto& x = T.t[n];
        if (x.k == RxTree::REP && x.hi == 0xFFFF)
            return true;
        for (int c : x.v)
            if (loops(c))
                return true;
        return false;
    }
    // choices with a gap inside are multiplied out
    std::vector<std::vector<int>> ways(int n, size_t lim) {
        const RxTree::Node x = T.t[n];
        std::vector<std::vector<int>> r;
        if (x.k == RxTree::ALT) {
            for (int c : x.v) {
                auto y = ways(c, lim);
                r.insert(r.end(), y.begin(), y.end());
            }
            return r;
        }
        if (x.k != RxTree::CAT)
            return {{n}};
        r.resize(1);
        for (int c : x.v) {
            if (T.t[c].k != RxTree::ALT || !wide(c)) {
                for (auto& a : r)
                    a.push_back(c);
                continue;
            }
            auto y = ways(c, lim);
            if (y.size() * r.size() > lim) {
                for (auto& a : r)
                    a.push_back(c);
                continue;
            }
            std::vector<std::vector<int>> z;
            for (auto& a : r)
                for (auto& b : y) {
                    z.push_back(a);
                    z.back().insert(z.back().end(), b.begin(), b.end());
                }
            r = std::move(z);
        }
        return r;
    }
    int bare(int n) { return T.simple(T.trim(T.trim(n, true), false)); }
    // cuts at gaps (narrow: also at loops over small sets) and adds the pieces that are not empty
    void atoms(int n, bool narrow, std::vector<int>& o) {
        const RxTree::Node x = T.t[n];
        if (x.k == RxTree::REP && x.lo && (wide(n) || (narrow && x.hi == 0xFFFF))) {
            if (T.t[x.v[0]].k != RxTree::SET)
                atoms(x.v[0], narrow, o);
            return;
        }
        std::vector<int> c = x.k == RxTree::CAT ? x.v : std::vector<int>{n}, run;
        if (x.k == RxTree::ALT && wide(n))
            return;
        const auto end = [&] {
            if (!run.empty()) {
                const int a = bare(T.cat(run));
                if (!T.is_never(a) && !T.nullable(a) && !wide(a))
                    o.push_back(a);
            }
            run.clear();
        };
        for (int y : c) {
            const RxTree::Node z = T.t[y];
            const bool cut = wide(y) || (narrow && z.k == RxTree::REP && z.hi == 0xFFFF);
            if (!cut) {
                run.push_back(y);
                continue;
            }
            const bool one = z.k == RxTree::REP && z.lo && T.t[z.v[0]].k == RxTree::SET && T.t[z.v[0]].s.count() <= 64;
            if (one)
                run.push_back(z.v[0]);
            end();
            if (one)
                run.push_back(z.v[0]);
            else if (z.k == RxTree::REP && z.lo)
                atoms(z.v[0], narrow, o);
        }
        end();
    }
    // A[^x]*x at the end is A.*x: the bytes from A to the first x are none. So is each loop whose set leaves out no
    // byte but those of the set that ends the expression, and the same at its start. i: the loop, end: the last (first)
    // one. Not when another loop stays: then the pieces are no plain strings, and it is better read as it is
    bool up_to(const RxTree::Node& x, size_t i, size_t end) const {
        if (x.v.size() < 3 || end != (end > i ? x.v.size() - 1 : 0))
            return false;
        const auto &z = T.t[x.v[i]], &y = T.t[x.v[end]];
        if (z.k != RxTree::REP || z.hi != 0xFFFF || z.lo > 1 || T.t[z.v[0]].k != RxTree::SET || y.k != RxTree::SET)
            return false;
        const BSet& in = T.t[z.v[0]].s;
        for (int k = 0; k < 4; k++)
            if (T.P.w[k] & ~in.w[k] & ~y.s.w[k])
                return false;
        for (size_t k = 0; k < x.v.size(); k++) {
            const auto& o = T.t[x.v[k]];
            if (k != i && wide(x.v[k]) &&
                !(o.k == RxTree::REP && T.t[o.v[0]].k == RxTree::SET && T.P.in(T.t[o.v[0]].s)))
                return false;
        }
        return !T.P.in(in);
    }
    // the alternative as pieces with any bytes between them, each with the least number of bytes before it; empty: it
    // is something else. true: a loop was cut by up_to
    bool segments(int n, std::vector<std::pair<int, u64>>& o) {
        const RxTree::Node x = T.t[n];
        if (x.k != RxTree::CAT)
            return false;
        bool loop = false;
        std::vector<int> run;
        u64 gap = 0;
        bool cut = false, good = true;
        const auto end = [&](bool last) {
            if (run.empty())
                return;
            // (a line that has to start or end between two pieces: A[\s\S]*^.*B is not A[\s\S]*B)
            const int a = T.simple(T.trim(T.trim(T.cat(run), true, o.empty()), false, last));
            good &= !T.nullable(a) && !T.is_never(a);
            o.push_back({a, gap});
            run.clear();
            gap = 0;
        };
        for (size_t i = 0; i < x.v.size(); i++) {
            const int c = x.v[i];
            if (T.holds(c, RxTree::BEHIND) || T.holds(c, RxTree::AHEAD)) {
                good = false;
                break;
            }
            const auto& z = T.t[c];
            const bool to_last = up_to(x, i, i + 1), from_first = !to_last && up_to(x, i, i - 1);
            if (to_last || from_first) {
                const int one = z.v[0];
                const u32 l = z.lo;
                if (to_last)
                    run.insert(run.end(), l, one);
                end(false);
                if (from_first)
                    run.insert(run.end(), l, one);
                cut = loop = true;
                continue;
            }
            if (z.k == RxTree::REP && z.hi == 0xFFFF && T.t[z.v[0]].k == RxTree::SET && T.P.in(T.t[z.v[0]].s)) {
                const u64 l = z.lo;
                end(false);
                gap += l;
                cut = true;
            } else
                run.push_back(c);
        }
        end(true);
        if (!good || !cut)
            o.clear();
        return loop && !o.empty();
    }
    // false: too large, or something matches everywhere
    bool open(const RxTree& X) {
        T = X.part(X.root);
        std::vector<int> plain;
        auto w = ways(T.root, 64);
        if (w.size() > 512)
            return false;
        for (auto& a : w) {
            const int n = bare(T.cat(a));
            if (T.is_never(n))
                continue;
            if (T.nullable(n) && !T.holds(n, RxTree::AT))
                return false;
            const bool f = !wide(n);
            if (f && !loops(n)) {
                plain.push_back(n);
                continue;
            }
            Alt y{n, f, {}, {}, false};
            atoms(n, f, y.atoms);
            if (!f)
                y.loop = segments(n, y.segs);
            v.push_back(std::move(y));
        }
        if (!plain.empty()) {
            Alt y{T.alt(plain), true, {}, {}, false};
            if (plain.size() == 1)
                atoms(plain[0], true, y.atoms);
            v.insert(v.begin(), std::move(y));
        }
        return true;
    }
    void name(int n, std::string& o) const {
        const auto& x = T.t[n];
        o.push_back((char)x.k);
        o.append((const char*)x.s.w, 32);
        o.append((const char*)&x.lo, 4);
        o.append((const char*)&x.hi, 4);
        o.push_back(x.at);
        o += std::to_string(x.v.size());
        for (int c : x.v)
            name(c, o);
    }
};
}  // namespace ilogs_search
