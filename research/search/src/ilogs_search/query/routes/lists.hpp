// Runner, the route through the lists of 3-byte pieces (Gate): candidates zone by zone from the newest, checked on
// their texts; in turns with the rows where the better way depends on where the matches lie.
#pragma once
#include "core/switches.hpp"
#include "query/runner.hpp"

namespace ilogs_search {

// the conditions on the text of a candidate. sure: those on strings hold
inline bool Runner::gate_ok(const Gate& g, const Cand& c, int skip, bool sure, Th& t) const {
    const bool re = q.re && skip != ROWS;
    if (sure && !re && !q.fz)
        return true;
    u64 len;
    const u8* p = text(c.d, len, t);
    if (!sure) {
        const u32 z = g.end(c.u);
        u64 done = 0;
        for (auto& C : g.all) {
            if (C.id < 64)
                done |= 1ULL << C.id;
            if (C.id == skip || C.exact())
                continue;
            bool any = false;
            for (auto& x : C.v)
                if (g.in(x, p, len, c.u, z) && (x.plain || has(p, len, needle(x.x)))) {
                    any = true;
                    break;
                }
            if (!any)
                return false;
        }
        for (auto& x : g.none)
            if (x.rare != ~0ULL ? !x.exact && x.seen && g.in(x, p, len, c.u, z) : x.nd.in(p, len))
                return false;
        if (g.rest)
            for (int i = 0; i < (int)q.all.size(); i++) {
                if (i == skip || (i < 64 && done >> i & 1))
                    continue;
                bool any = false;
                for (auto& x : all_n[i])
                    if (has(p, len, x)) {
                        any = true;
                        break;
                    }
                if (!any)
                    return false;
            }
    }
    if (q.fz && !(g.fz ? g.fuzzy_in(p, len, c.u, g.end(c.u)) : q.fz->in(p, len)))
        return false;
    return !re || matches(c.d, p, len, t, &g, c.u);
}

// the candidates in v, in this order, that pass; f returns false to stop. Memory of the next ones is fetched ahead.
// Returns how many were checked (all, or fewer when the deadline passed or f stopped)
template <class F>
inline size_t Runner::check(const Gate& g, const std::vector<Cand>& v, int skip, bool sure, Th& t, double end, F f,
                            const std::function<bool()>& stop) const {
    const bool raw = !(sure && !(q.re && skip != ROWS) && !q.fz) && !s.text.z;
    if (raw)
        for (size_t i = 0; i < std::min<size_t>(v.size(), 24); i++)
            hint(&s.doc_start[v[i].d]);
    const auto pf = [&](size_t i) {
        const u64 a = s.doc_start[v[i].d] + 1;
        if (g_on_disk && s.text.parts.size() == 1 && v[i].d + 1 < n)
            hint_pages(s.text.addr(a), std::min<u64>(s.doc_start[v[i].d + 1] - a, 1 << 16));
        const auto& B = s.text.base;
        const size_t j = s.text.part_of(a);
        if (a + 640 <= B[j + 1]) {
            const u8* p = s.text.addr(a);
            for (int l = 0; l < 10; l++)
                hint(p + 64 * l);
        }
    };
    if (raw)
        for (size_t i = 0; i < std::min<size_t>(v.size(), 6); i++)
            pf(i);
    size_t starts = 24, texts = 6;  // on a disk: asked for up to there, the further ahead the more were looked at
    for (size_t i = 0; i < v.size(); i++) {
        if (raw && g_on_disk) {
            for (; starts < std::min(v.size(), i + 4 * std::min<size_t>(i + 6, 64)); starts++)
                hint(&s.doc_start[v[starts].d]);
            for (; texts < std::min(v.size(), i + std::min<size_t>(i + 6, 64)); texts++)
                pf(texts);
        }
        if (raw) {
            if (!g_on_disk && i + 24 < v.size())
                hint(&s.doc_start[v[i + 24].d]);
            if (!g_on_disk && i + 6 < v.size())
                pf(i + 6);
            if (i % 8 == 7 && (now() > end || (stop && stop())))
                return i;
        }
        if (gate_ok(g, v[i], skip, sure, t) && !f(v[i].d))
            return i + 1;
    }
    return v.size();
}

// candidates of a zone of the lists in [lo, hi) that pass the filter, newest first. bits: only these events (a
// bitmap over all)
inline bool Runner::cands(Gate& g, u64 z, u64 lo, u64 hi, std::vector<Cand>& v, const u64* bits, int skip) const {
    v.clear();
    const u64 a = G->first[z], e = G->first[z + 1];
    lo = std::max({lo, a, q.f.d0});
    hi = std::min({hi, e, q.f.d1});
    if (hi <= lo)
        return false;
    if (C.n) {
        bool may = false;
        for (u64 b = lo / Cols::Z; b <= (hi - 1) / Cols::Z; b++)
            may |= q.f.zone_may(b);
        if (!may)
            return false;
    }
    const u64* st = G->starts + z * GW;
    Gate::Map m;
    u32 pre[GW];
    {
        u32 c = 0;
        for (u32 w = 0; w < GW; w++) {
            pre[w] = c;
            c += __builtin_popcountll(st[w]);
        }
    }
    if (bits) {
        u64 any = 0;
        for (u32 w = 0; w < GW; w++) {
            const u64 d = a + pre[w];
            const u32 k = d & 63;
            u64 x = bits[d >> 6] >> k;
            if (k)
                x |= bits[(d >> 6) + 1] << (64 - k);
            any |= m[w] = _pdep_u64(x, st[w]);
        }
        if (!any)
            return false;
    } else
        memcpy(m.data(), st, sizeof m);
    if (lo > a || hi < e)
        for (u32 w = 0; w < GW; w++) {
            const u64 d = a + pre[w];
            const int c = __builtin_popcountll(st[w]);
            if (d >= hi || d + c <= lo) {
                m[w] = 0;
                continue;
            }
            u64 k = ~0ULL;
            if (d < lo)
                k &= ~0ULL << (lo - d);
            if (d + c > hi)
                k &= ~0ULL >> (64 - (hi - d));
            m[w] &= _pdep_u64(k, st[w]);
        }
    if (g_on_disk)
        g.ask(z);
    if (g.rx.plus) {  // events that match in another way
        Gate::Map x;
        u64 more = 0;
        for (u32 w = 0; w < GW; w++) {
            const u64 d = a + pre[w];
            const u32 k = d & 63;
            u64 y = (*g.rx.plus)[d >> 6] >> k;
            if (k)
                y |= (*g.rx.plus)[(d >> 6) + 1] << (64 - k);
            more |= x[w] = _pdep_u64(y, st[w]) & m[w];
        }
        if (more && g.all.empty() && g.none.empty()) {
            if (!g.zone(z, m.data(), skip))
                m.fill(0);
            for (u32 w = 0; w < GW; w++)
                m[w] |= x[w];
        } else if (more) {
            if (!g.zone(z, m.data(), skip, nullptr, x.data()))
                return false;
        } else if (!g.zone(z, m.data(), skip))
            return false;
    } else if (!g.zone(z, m.data(), skip))
        return false;
    const bool any = q.f.k == Filt::ALL && !q.f.dead;
    for (int w = GW - 1; w >= 0; w--)
        for (u64 x = m[w]; x;) {
            const int i = 63 - __builtin_clzll(x);
            x ^= 1ULL << i;
            const u64 d = a + pre[w] + __builtin_popcountll(st[w] & ((1ULL << i) - 1));
            if (any || q.f.test(d))
                v.push_back({d, (u32)(64 * w + i)});
        }
    return !v.empty();
}

// events of [lo, from) that meet all conditions, newest first, of k zones in descending order. false: time is up;
// to: where to go on
inline bool Runner::batch(Scan& S, Gate& g, const u64* zs, int k, u64 from, u64 lo, size_t want, double end,
                          std::vector<Cand>& v, Th& t, std::vector<u64>& out, u64& to, const std::atomic<size_t>* stop,
                          size_t me, const std::function<bool(u64)>* ahead) const {
    {
        S.run(g, zs, k, lo, from);
    }
    const size_t n0 = out.size();
    to = from;
    for (int i = 0; i < k; i++) {
        if (S.w->s[i].live) {
            S.out(g, i, v);
            size_t c = 0;
            pf(g, v, 0, 6);
            for (; c < v.size() && out.size() - n0 < want; c++) {
                pf(g, v, c + 6, 1);
                if (c % 8 == 7 && (now() > end || (stop && stop->load(std::memory_order_relaxed) <= me)))
                    break;
                if (ahead && !(*ahead)((v[c].d + 1 < n ? s.doc_start[v[c].d + 1] : s.h.n) - s.doc_start[v[c].d]))
                    break;
                if (left_ok(S, g, v[c], t))
                    out.push_back(v[c].d);
            }
            if (c < v.size()) {
                to = v[c].d + 1;
                return false;
            }
        }
        to = std::max<u64>(lo, G->first[zs[i]]);
    }
    return true;
}

// the newest matches of [lo, from), zone by zone; false: `budget` seconds used up, from: where to go on. With
// several threads one after the other takes the next zones, until those before hold enough
inline bool Runner::newest(Scan& S, Gate& g, u64& from, u64 lo, std::vector<u64>& out, int T, double budget,
                           double spent) const {
    const double alone = q.fz || q.re ? 3e-3 : 2e-4;
    if (T > 1 && spent < alone) {
        const double b = alone - spent;
        if (budget <= b)
            T = 1;
        else {
            if (newest(S, g, from, lo, out, 1, b, 0))
                return true;
            budget -= b;
        }
    }  // spent: seconds of the query so far; threads only after 200 us, or 3 ms where each needs much memory of its
       // own
    /* more threads for little work only wake up late */ const double end = now() + budget;
    T = (int)std::min<double>(T, (q.fz || q.re ? 16 : 4) + budget / 5e-4);
    if (from <= lo)
        return true;
    const u64 z0 = G->zone_of(lo);
    u64 z = G->zone_of(from - 1) + 1;  // z: zones left to look at
    const bool small = switches().small;
    const u64 step =
        small || q.fz || q.re ? 1 : 16; /* zones of one piece of work: an expression or typos take long per event */
    if (T == 1 || (z - z0 < 4 * step && !small)) {
        std::vector<Cand> v;
        Th t;
        u64 zs[Scan::B];
        for (int b = 1; out.size() < q.k; b = std::min(2 * b, S.most)) {
            if (now() >= end)
                return false;
            int k = 0;
            while (z > z0 && k < b) {
                if (S.fields) {  // over the zones where no event passes the filter
                    const u64 d = G->first[z], e = q.f.upto(lo / Cols::Z, (d + Cols::Z - 1) / Cols::Z) * Cols::Z;
                    if (e <= lo) {
                        z = z0;
                        break;
                    }
                    if (e < d)
                        z = G->zone_of(e - 1) + 1;
                }
                z--;
                if (S.may(g, z, lo))
                    zs[k++] = z;
            }
            if (!k) {
                from = lo;
                return true;
            }
            if (!batch(S, g, zs, k, from, lo, q.k - out.size(), end, v, t, out, from))
                return out.size() >= q.k;
        }
        return true;
    }
    struct Part {
        std::vector<u64> hit;
        u64 to = ~0ULL;
        std::atomic<int> state{0};
    };
    const u64 z1 = z;
    const size_t nb = (z1 - z0 + step - 1) / step, want = q.k - out.size();
    std::vector<Part> P(nb);
    std::atomic<size_t> nx{0}, stop{nb};  // state: 1: all of it is done, 2: it holds enough alone
    const double t0 = now();
    const bool slow = q.re || q.fz;  // a long text can take an expression very long and may not be needed: only
                                     // when all before it is done, or that much time has gone by anyway; and no
                                     // more zones ahead than are done, or are likely to be needed
    parallel(T, [&](int) {
        Scan mine = S;
        Gate h = g;
        std::vector<Cand> v;
        Th t;
        u64 zs[Scan::B];
        for (size_t i; (i = nx++) < stop.load();) {
            if (now() >= end)
                break;
            const std::function<bool(u64)> ahead = [&, i](u64 len) {
                for (int w = 0;; w++) {
                    const double x = now();
                    if (x > end || stop.load() <= i)
                        return false;
                    size_t j = 0, c = 0;
                    while (j < i && P[j].state.load() == 1)
                        c += P[j++].hit.size();
                    if (j == i || (i <= j + 1 + (c ? std::min(j, j * (want - std::min(want, c)) / c) : j) &&
                                   x - t0 >= len * 2e-8))
                        return true;
                    if (w < 100)
                        _mm_pause();
                    else
                        std::this_thread::yield();
                }
            };
            if (slow && !ahead(0))
                break;
            Part& p = P[i];
            u64 a = z1 - i * step;
            const u64 e = a - std::min(a - z0, step);
            bool good = true;
            p.to = i ? std::max<u64>(lo, G->first[a]) : from;
            for (int b = 4; a > e && good && p.hit.size() < want && i < stop.load(); b *= 2) {
                int k = 0;
                while (a > e && k < std::min(b, mine.most)) {
                    a--;
                    if (mine.may(h, a, lo))
                        zs[k++] = a;
                }
                if (k)
                    good = batch(mine, h, zs, k, std::min<u64>(from, p.to), lo, want - p.hit.size(), end, v, t, p.hit,
                                 p.to, &stop, i, slow ? &ahead : nullptr);
            }
            if (good && a == e)
                p.to = std::max<u64>(lo, G->first[e]), p.state = 1;
            else if (p.hit.size() >= want)
                p.state = 2;
            size_t c = 0;
            for (size_t j = 0; j < nb; j++) {
                const int s = P[j].state.load();
                if (!s && j != i)
                    break;
                c += P[j].hit.size();
                if (c >= want) {
                    size_t x = stop.load();
                    while (j + 1 < x && !stop.compare_exchange_weak(x, j + 1)) {
                    }
                    break;
                }
                if (s != 1)
                    break;
            }
        }
    });
    for (size_t i = 0; i < nb; i++) {
        for (u64 d : P[i].hit)
            if (out.size() < q.k)
                out.push_back(d);
        if (P[i].to != ~0ULL)
            from = P[i].to;
        if (out.size() >= q.k)
            return true;
        if (P[i].state != 1)
            return false;
    }
    return true;
}

// fetches the text of candidates i .. i + n - 1: where the first string may be
inline void Runner::pf(const Gate& g, const std::vector<Cand>& v, size_t i, size_t n) const {
    if (s.text.z)
        return;
    for (size_t j = g_on_disk ? i : i + 12; j < std::min(v.size(), i + n + 12); j++)
        hint(&s.doc_start[v[j].d]);
    for (; n-- && i < v.size(); i++) {
        u64 a = s.doc_start[v[i].d] + 1;
        if (!g.all.empty() && !g.all[0].v.empty() && g.all[0].v[0].seen) {
            const auto& m = g.all[0].v[0].m;
            u32 w = v[i].u >> 6;
            u64 y = m[w] & (~0ULL << (v[i].u & 63));
            while (!y && ++w < GW)
                y = m[w];
            if (y)
                a = std::min(a + (64 * w + __builtin_ctzll(y) - v[i].u) * G->h->part, s.text.end());
        }
        if (a + 640 >= s.text.end())
            continue;
        const auto& B = s.text.base;
        const size_t b = s.text.part_of(a);
        if (a + 640 <= B[b + 1]) {
            const u8* p = s.text.addr(a);
            for (int l = 0; l < 10; l++)
                hint(p + 64 * l);
        }
    }
}

// the conditions on the text that the sets of S do not cover
inline bool Runner::left_ok(const Scan& S, const Gate& g, const Cand& c, Th& t) const {
    const auto have = [&](int i) {
        return i < (int)S.have.size() && S.have[i];
    };
    const auto haven = [&](size_t i) {
        return i < S.haven.size() && S.haven[i];
    };
    u64 len = 0;
    const u8* p = nullptr;
    const u32 z = g.end(c.u);
    const auto need = [&] {
        if (!p)
            p = text(c.d, len, t);
    };
    std::array<u64, 4> done{};
    for (auto& C : g.all) {
        if (C.id < 256)
            done[C.id >> 6] |= 1ULL << (C.id & 63);
        if (have(C.id) || C.exact())
            continue;
        need();
        bool any = false;
        for (auto& x : C.v)
            if (g.in(x, p, len, c.u, z) && (x.plain || has(p, len, needle(x.x)))) {
                any = true;
                break;
            }
        if (!any)
            return false;
    }
    for (size_t i = 0; i < g.none.size(); i++) {
        auto& x = g.none[i];
        if (haven(i))
            continue;
        if (x.rare != ~0ULL) {
            if (x.exact || !x.seen)
                continue;
            need();
            if (g.in(x, p, len, c.u, z))
                return false;
        } else {
            need();
            if (x.nd.in(p, len))
                return false;
        }
    }
    if (g.rest)
        for (int i = 0; i < (int)q.all.size(); i++) {
            if (have(i) || (i < 256 && done[i >> 6] >> (i & 63) & 1))
                continue;
            need();
            bool any = false;
            for (auto& x : all_n[i])
                if (has(p, len, x)) {
                    any = true;
                    break;
                }
            if (!any)
                return false;
        }
    if (q.fz) {
        need();
        if (!q.fz->in(p, len))
            return false;
    }
    if (q.re) {
        need();
        if (!matches(c.d, p, len, t))
            return false;
    }
    return true;
}

inline Ranges Runner::ranges(const Strs& x) const {
    Ranges R;
    for (auto& y : x) {
        u64 lo, hi;
        if (y.empty())
            R.push_back({0, s.h.n});
        else if (rows(y, lo, hi))
            R.push_back({lo, hi});
    }
    return R;
}

// The newest events under a filter from the stored sets of the strings of the only clause: zone by zone from the
// newest, those alone where the filter can pass and a string occurs. So it costs a few reads per zone until enough are
// found, however many rows the strings have. false: `budget` seconds used up, or a string without a set; from: where to
// go on
inline bool Runner::walk_sets(u64& from, std::vector<u64>& out, double budget) const {
    constexpr u64 Z = Cols::Z;
    constexpr size_t MOST = 8, AHEAD = 4;
    const Filt& f = q.f;
    if (!E->h || q.all[0].size() > 4 * MOST)
        return false;
    Sets::View v[MOST];
    size_t nv = 0;
    for (auto& r : ranges(q.all[0])) {
        const StTop* const t = E->stored(r.first, r.second);
        if (!t || nv == MOST)
            return false;
        v[nv++] = E->view(t->set);
    }
    struct Ready {
        u64 z;
        Sets::View::At at[MOST];
    } ring[AHEAD];  // the next zones, whose data was asked for
    const double end = now() + budget;
    const u64 z0 = f.d0 / Z;
    u64 z = from > f.d0 ? (from - 1) / Z + 1 : z0;  // zones from here on are in the ring or done
    size_t a = 0, e = 0;
    const auto next = [&] {
        while ((z = f.upto(z0, z)) > z0) {
            z--;
            u32 c = 0;
            for (size_t i = 0; i < nv; i++)
                c |= v[i].count(z);
            if (!c)
                continue;
            Ready& r = ring[e++ % AHEAD];
            r.z = z;
            for (size_t i = 0; i < nv; i++)
                v[i].find(z, r.at[i]);
            return;
        }
    };
    for (size_t i = 0; i < AHEAD; i++)
        next();
    for (; a < e; next()) {
        if (a % 8 == 7 && now() > end) {
            from = std::min(from, (ring[a % AHEAD].z + 1) * Z);
            return false;
        }
        const Ready& r = ring[a++ % AHEAD];
        alignas(64) u64 m[64];
        memset(m, 0, sizeof m);
        for (size_t i = 0; i < nv; i++)
            v[i].add(r.at[i], r.z, m);
        if (!f.mask(r.z, m))
            continue;
        for (int i = 63; i >= 0; i--)
            for (u64 x = m[i]; x;) {
                const int j = 63 - __builtin_clzll(x);
                x ^= 1ULL << j;
                const u64 d = r.z * Z + 64 * i + j;
                if (d >= from || d < f.d0)
                    continue;
                out.push_back(d);
                if (out.size() >= q.k)
                    return true;
            }
    }
    from = f.d0;
    return true;
}

inline void Runner::turns(Out& o, u64 from, int T) {
    const int force = switches().plan;
    const bool one = q.all.size() == 1 && q.none.empty() && !q.re && !q.fz;
    Gate g(s, *G, q.all, q.none);
    if (one && C.nh && C.nh->n == s.h.n &&
        (force < 3 || force > 5)) {  // a common value of a field: the newest event with it in every 1024 rows tells
                                     // which few to read
        const Ranges R = ranges(q.all[0]);
        std::vector<NearCol> N;
        u64 c = 0;
        Direct D(s.row_events, q.f, s.newest.of64, s.newest.of4096, {}, 1);
        if (Direct::values(q.f, N, c) && (force > 5 || Direct::worth(R))) {
            std::vector<u64> v;
            u64 f = q.f.d1;
            const bool all = D.near(R, N, C.nh->n1, f, q.k, force == 7 ? 0 : force ? 1e9 : 3e-4, v);
            if (all || f < from) {
                o.top = v;
                from = f;
                o.plan += "+near";
                if (all)
                    return;
            }
        }
    }
    if (one && !force && q.f.k != Filt::ALL && !exact_never()) {
        const u64 was = from;
        const bool all = walk_sets(from, o.top, 2e-5);
        if (all || from < was)
            o.plan += "+walk";
        if (all)
            return;
    }
    if (one) {  // stretches of events, from the newest, each by the way that was faster so far
        Direct D(s.row_events, q.f, s.newest.of64, s.newest.of4096, ranges(q.all[0]), T);
        Scan S(g, q.f, C.n);
        double tl = 0, td = 0, rl = 0, rd = 0;
        const u64 d0 = q.f.d0;
        size_t w = 4;
        bool l = false, d = false;
        double ex =
            force ? exact_only() ? 0 : 1e300
                  : -1;  // tl, td: seconds so far; rl, rd: seconds per event in the last turn; w: place in the sample
        while (from > d0 && o.top.size() < q.k) {
            const u64 was = from;
            const double t0 = now(), all = 5e-5 + tl + td;
            u64 cut = d0;
            size_t a = 0; /* of the sample, newer than from: these rows are read too */
            if (ex < 0 && all > 3e-4)
                ex = exact_cost(T);
            if (ex >= 0 && all > ex) {
                if (l)
                    o.plan += "+lists";
                if (d)
                    o.plan += "+direct";
                exact(o, from);
                return;
            }
            if (force != 4 && force != 3 && D.cost() > all) {
                if (D.some.empty())
                    D.sample();
                a = D.newer(from);
                if (a + w < D.some.size())
                    cut = std::max<u64>(D.nth(a + w), d0);
                if (cut >= from)
                    cut = from - 1;
                if (cut == d0)
                    w = D.some.size();
            }
            const double open = (cut == d0 ? D.blocks : std::min<double>(D.blocks, (a + w) * D.each)) *
                                D.open(); /* all blocks with an event after the cut, also the newer ones */
            const bool turn =
                force == 4 ||
                (force != 3 && (open > 2 * all || (tl < td / 3   ? true
                                                   : td < tl / 4 ? false
                                                                 : rl < std::min(rd, D.cost() / (from - d0 + 1)))));
            if (turn) {
                newest(S, g, from, d0, o.top, T, force == 4 ? 1e9 : std::max(5e-5, (tl + td) / 2), force ? 1 : tl + td);
                l = true;
                const double t = now() - t0;
                tl += t;
                rl = t / (was - from + 1);
            } else {
                D.window(cut, from, q.k - o.top.size(), o.top);
                from = cut;
                w *= 4;
                d = true;
                const double t = now() - t0;
                td += t;
                rd = t / (was - from + 1);
            }
        }
        if (l)
            o.plan += "+lists";
        if (d)
            o.plan += "+direct";
        return;
    }
    // several conditions: stretches of events, from the newest; in turns through the lists alone, and with the
    // exact events of those strings for which they cost little there
    struct Str {
        std::unique_ptr<Direct> D;
        int i;
        bool a;
        Marks::P m;  // its events so far (Direct::more), kept from turn to turn
    };
    std::vector<Str> v;
    if (g_on_disk)  // what the first step reads for each string
        for (auto& c : q.all)
            for (auto& r : ranges(c)) {
                s.row_events.ask(r.first, std::min<u64>(64, r.second - r.first));
                s.row_events.ask(std::max(r.first, r.second - std::min<u64>(r.second, 64)), 64);
            }
    for (int i = 0; i < (int)(q.all.size() + q.none.size()); i++) {
        const bool a = i < (int)q.all.size();
        v.push_back({std::unique_ptr<Direct>(new Direct(s.row_events, q.f, s.newest.of64, s.newest.of4096,
                                                        ranges(a ? q.all[i] : Strs{q.none[i - q.all.size()]}), T)),
                     a ? i : i - (int)q.all.size(), a, Marks::P()});
    }
    size_t A = 0;
    for (size_t i = 0; i < v.size(); i++)
        if (v[i].a && (!v[A].a || v[i].D->rows < v[A].D->rows))
            A = i;  // the rarest one that must occur
    double tl = 0, td = 0, rl = 0, rd = 0;
    const u64 d0 = q.f.d0;
    bool l = false, d = false;
    const double ex = force && !exact_only() ? 1e300 : exact_cost(T);
    if (switches().trace) {
        fprintf(stderr, "[turns from %lu, exact %.3f ms, rows", from, ex * 1e3);
        for (auto& x : v)
            fprintf(stderr, " %s%.0f", x.a ? "" : "-", (double)x.D->rows);
        fprintf(stderr, "] ");
    }
    while (from > d0 && o.top.size() < q.k) {
        const u64 was = from;
        const double t0 = now(), all = 1e-4 + tl + td;
        if (all > ex) {
            if (l)
                o.plan += "+lists";
            if (d)
                o.plan += "+sets";
            exact(o, from);
            return;
        }
        const u64 cut = force == 4 ? from : force == 3 ? d0 : v[A].D->reach(from, d0, all / 2);
        std::vector<char> have(q.all.size(), 0), haven(q.none.size(), 0);
        std::vector<Scan::Set> sets;
        if (cut >= from || (force != 3 && !(cut == d0 && td == 0) &&
                            (tl < td / 3   ? true
                             : td < tl / 4 ? false
                                           : rl < rd))) {
            Scan S(g, q.f, C.n);
            newest(S, g, from, d0, o.top, T, force == 4 ? 1e9 : std::max(1e-4, (tl + td) / 2), force ? 1 : tl + td);
            l = true;
            const double t = now() - t0;
            tl += t;
            rl = t / (was - from + 1);
            if (switches().trace)
                fprintf(stderr, "[lists %.3f ms, %lu events, %zu found] ", t * 1e3, was - from, o.top.size());
            continue;
        }
        {
            for (auto& x : v)
                if (&x == &v[A] || force == 3 || x.D->cost(cut) < all / 2) {
                    if (!x.m)
                        x.m = Marks::get(n);
                    x.D->more(cut, from, *x.m);
                    sets.push_back({x.m.get(), !x.a});
                    (x.a ? have : haven)[x.i] = 1;
                }
        }
        const double t_marks = switches().trace ? now() : 0;
        Scan S(g, q.f, C.n, sets, have, haven);
        newest(S, g, from, cut, o.top, T, sets.size() == v.size() || force == 3 ? 1e9 : 4 * all, force ? 1 : tl + td);
        d = true;
        const double t = now() - t0;
        td += t;
        rd = t / (was - from + 1);
        if (switches().trace)
            fprintf(stderr, "[sets %zu of %zu, %.3f ms (marks %.3f, %zu blocks), %lu events, %zu found] ", sets.size(),
                    v.size(), t * 1e3, (t_marks - t0) * 1e3, v[A].D->opened, was - from, o.top.size());
    }
    if (l)
        o.plan += "+lists";
    if (d)
        o.plan += "+sets";
}

// newest matches before `from` through the gate; false: `budget` seconds used up, from: where to go on
inline bool Runner::gated(Gate& g, u64& from, std::vector<u64>& out, int T, double budget) const {
    const double end = now() + budget;
    int batch = 1;
    std::vector<Gate> gs;
    if (T > 1)
        gs.assign(T, g);
    const bool sure = g.sure();
    // On a disk: the lists of the zones [.., asked) are asked for together, twice as many each time
    u64 asked = ~0ULL, more = 1;
    Round round;
    const auto ask = [&](u64 z, u64 z0) {
        if (!g_on_disk || z >= asked)
            return;
        const u64 to = std::min(asked, z + 1);
        asked = to - std::min(more, to - z0);
        more = std::min<u64>(2 * more, 64);
        for (const bool data : {false, true}) {
            for (u64 i = asked; i < to && g.rx.on; i++)
                g.rx.ask(*G, i, data, round);
            round.send();
        }
    };
    while (from > q.f.d0 && out.size() < q.k) {
        if (now() >= end)
            return false;
        const u64 z1 = G->zone_of(from - 1), z0 = G->zone_of(q.f.d0);
        if (T == 1) {
            std::vector<Cand> v;
            Th t;
            for (u64 z = z1 + 1; z-- > z0 && out.size() < q.k && now() < end;) {
                ask(z, z0);
                if (cands(g, z, 0, from, v)) {
                    const size_t c = check(g, v, -1, sure, t, end, [&](u64 d) {
                        out.push_back(d);
                        return out.size() < q.k;
                    });
                    if (c < v.size()) {
                        from = v[c].d + 1;
                        break;
                    }
                }
                from = std::max<u64>(q.f.d0, G->first[z]);
            }
            continue;
        }
        const int m = (int)std::min<u64>(batch, z1 - z0 + 1);
        std::vector<std::vector<u64>> hit(m);
        std::vector<u64> to(m);
        std::atomic<int> nx{0};
        std::unique_ptr<std::atomic<u32>[]> cnt(new std::atomic<u32>[m]());
        const size_t want = q.k - out.size();
        parallel(std::min(T, m), [&](int id) {
            std::vector<Cand> v;
            Th t;
            Gate& h = gs[id];
            for (int i; (i = nx++) < m;) {
                const auto stop = [&] {
                    size_t c = 0;
                    for (int j = 0; j < i; j++)
                        c += cnt[j].load(std::memory_order_relaxed);
                    return c >= want;
                };
                if (stop())
                    break;
                to[i] = std::max<u64>(q.f.d0, G->first[z1 - i]);
                if (cands(h, z1 - i, 0, from, v)) {
                    const size_t c = check(
                        h, v, -1, sure, t, end,
                        [&](u64 d) {
                            hit[i].push_back(d);
                            cnt[i].fetch_add(1, std::memory_order_relaxed);
                            return hit[i].size() < want;
                        },
                        stop);
                    if (c < v.size())
                        to[i] = v[c].d + 1;
                }
            }
        });
        for (int i = 0; i < m; i++) {
            for (u64 d : hit[i])
                if (out.size() < q.k)
                    out.push_back(d);
            from = to[i];
            if (out.size() >= q.k || from > std::max<u64>(q.f.d0, G->first[z1 - i]))
                break;
        }
        batch = std::min(batch * 4, 32 * T);
    }
    return true;
}

inline Gate Runner::lists(const Grams* G) const {
    if (!q.re || !q.rx)
        return Gate(s, G ? *G : NOGRAMS, q.all, q.none);
    RxGate x;
    if (G && q.rx->fw && !(rx_off() & 2))
        x.open(*G, q.rx->T, s.h.C, q.rx->behind, q.rx->pairs);
    if (x.on && !x.rest.empty() && P.ok)
        x.on = false;
    if (x.on && !x.rest.empty()) {
        found_rest.clear();
        const auto b = q.rx->some(x.rest, s.h.C);
        if (!b || !s.newest.of64 || !q.rank.empty() ||
            !rx_rows(s, *b, q.count || !q.group.empty() ? 20000 : 4000, found_rest)) {
            x.on = false;
            found_rest.clear();
        }
    }  // the other alternatives: all their rows, or no lists
    Gate g(s, G ? *G : NOGRAMS, x.on && q.re_implies ? std::vector<Strs>() : q.all, q.none);
    if (x.on || x.never) {
        g.on |= x.on;
        g.rx = std::move(x);
    }
    return g;
}

// tests: 1: not the rows of all matches, 2: not the lists of the expression
inline int Runner::rx_off() {
    const int v = switches().rx;
    return v;
}

inline std::vector<std::pair<u64, u64>> Runner::ranges() const {
    if (drv == ROWS)
        return found;
    std::vector<std::pair<u64, u64>> R;
    for (size_t i = 0; i < D().size(); i++) {
        u64 lo, hi;
        if (occ[i] && rows((int)i, lo, hi))
            R.push_back({lo, hi});
    }
    return R;
}

// all matches of the regular expression as rows, if there are few different ones; they drive the query unless a
// clause next to the expression is rarer
inline void Runner::rx_drive(u64 steps) {
    if (!q.re || !q.rx || rx_off() & 1)
        return;
    const RxNfa* const back = q.rx->backward(s.h.C);
    if (!back)
        return;
    found.clear();
    if (!rx_rows(s, *back, steps, found))
        return;
    u64 t = 0;
    for (auto& x : found)
        t += x.second - x.first;
    if (drv < 0 || q.re_implies || t < total) {
        drv = ROWS;
        total = t;
    }
}

// seconds on one thread to look at all events through the lists, from every 300th zone
inline double Runner::sample(const Gate& gate) const {
    Gate g = gate;
    g.rx.plus = nullptr;
    std::vector<Cand> v;
    const u64 z0 = G->zone_of(q.f.d0), z1 = G->zone_of(q.f.d1 - 1) + 1, st = std::max<u64>(1, (z1 - z0) / 37);
    double t = 0, n = 0;
    Th th;
    for (u64 z = z0 + st / 2; z < z1; z += st) {
        const double a = now();
        if (cands(g, z, 0, ~0ULL, v)) {
            std::vector<Cand> w(v.begin(), v.begin() + std::min<size_t>(v.size(), 32));
            const double b = now();
            check(g, w, -1, false, th, 1e300, [](u64) { return true; });
            t += b - a + (now() - b) * v.size() / w.size();
        } else
            t += now() - a;
        n++;
    }
    return n ? t / n * (z1 - z0) : 0;
}

}  // namespace ilogs_search
