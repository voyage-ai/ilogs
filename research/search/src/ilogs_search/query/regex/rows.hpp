// Runner, a regular expression through the rows of its matches (cover.hpp): what is found completely gives the events
// without reading them, the rest gives candidates.
#pragma once
#include "core/switches.hpp"
#include "query/runner.hpp"
#include "query/answers/counts.hpp"

namespace ilogs_search {

// steps: ranges of rows to look at per alternative, for all threads together
inline bool Runner::TRACE() {
    const bool t = switches().trace;
    return t;
}

// tests: few steps, short lists, and the routes to the newest events in turns after every batch
inline u64 Runner::rx_few() {
    const u64 f = switches().rx_steps;
    return f;
}

inline bool Runner::rx_plan(u64 steps, u64 follow, double limit) const {
    P.tried = true;
    try {
        if (!P.A.open(q.rx->T))
            return false;
    } catch (const std::length_error&) {
        return false;
    }
    const bool rt = (bool)s.row_events, own = drv == q.own && drv >= 0, force = rx_few() > 0;
    if (own)
        steps = std::min(steps, 200 + 4 * total);
    if (force) {
        steps = rx_few();
        follow = 0;
    }
    const double end = now() + 1.5 * limit;
    const bool counts = limit > 1e8 && !force;  // all matches are asked for: more steps where they pay
    const auto wanted = [&](u32 d) {
        return d >= q.f.d0 && d < q.f.d1 && q.f.test(d);
    };
    for (auto& a : P.A.v) {
        RxPlan::Need m;
        // A[^x]*x as A and a later x: when most events hold both, to look at all of them takes longer than to follow
        // the expression in the index. So that comes first, and the pieces are taken if it leaves more to read
        decltype(a.segs) pieces;
        const double look = counts && a.loop ? rx_common(a) * cost::ORDER_EVENT_S * q.f.est / rx_threads() : 0;
        if (look >= cost::RX_LARGEST_LEAST_S || (look > 0 && switches().small))
            pieces.swap(a.segs);
        if (a.fine || (counts && rx_many(a))) {
            m.whole = rx_whole(a, steps, limit, end, m);
            if (RxCover* c = P.cov[m.whole].get()) {
                if (c->nr && c->nr <= follow)
                    c->follow(s, wanted, q.T, now() + cost::RX_FOLLOW_MOST_S);
                P.yes.insert(P.yes.end(), c->yes.begin(), c->yes.end());
                if (c->rest.empty())
                    continue;
                c->yes.clear();
                c->taken = true;
                if (!c->ends_left(s))
                    m.c.push_back({c->cost(*E, rt), m.whole});
            }
        }
        if (!pieces.empty()) {
            const RxCover* c = m.whole >= 0 ? P.cov[m.whole].get() : nullptr;
            const double left = c ? (double)std::min(c->nr, m.may ? size(*m.may) : n) : (double)n;
            if (left * cost::EVENT_LEFT_S * q.f.est / rx_threads() > look)
                pieces.swap(a.segs);
        }
        u64 few = n;
        for (int x : a.atoms) {
            const int i = rx_cover(x, counts ? 800 : steps / 4 + 50, std::min(limit, end - now()));
            if (counts)
                rx_grow(i, 800, ~0ULL);
            if (P.cov[i] && i != m.whole)
                m.c.push_back({P.cov[i]->cost(*E, rt), i});
            if (P.cov[i])
                few = std::min(few, P.cov[i]->ny + P.cov[i]->nr);
        }
        // the newest: pieces that most events hold leave out nothing, and one automaton is faster than one for each
        if (!counts && !force && a.loop && few > n / 2)
            a.segs.clear();
        if (own)
            m.c.push_back({total * (rt ? 5e-9 : 8e-7) + D().size() * 1e-7, -1});
        if (m.c.empty())
            return false;
        std::sort(m.c.begin(), m.c.end());
        P.cost += m.c[0].first;
        std::vector<Seg> g;
        if (G && G->h && segments(P.A, a, g)) {
            m.seg = (int)P.segs.size();
            P.segs.push_back(std::move(g));
        } else
            P.open.push_back(a.root);
        P.need.push_back(std::move(m));
    }
    P.held.assign(P.segs.size(), 0);
    auto& v = P.yes;
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    for (auto& x : v) {
        P.cost += E->cost(x.first, x.second, rt);
        P.ny += x.second - x.first;
    }
    return true;
}

// the cover of a part of the expression, made once (again: anew). most: ranges to look at, limit: seconds. It is
// null when the part is too large
inline int Runner::rx_cover(int root, u64 most, double limit, bool again) const {
    std::string name;
    P.A.name(root, name);
    const auto it = P.cover_of.emplace(name, (int)P.cov.size());
    const int i = it.first->second;
    if (it.second) {
        P.cov.emplace_back();
        P.names.push_back(name);
    }
    if (it.second || again)
        try {
            P.cov[i].reset(new RxCover());
            P.cov[i]->run(s, P.A.T, root, most, 1, q.T, std::max(5e-5, limit));
        } catch (const std::length_error&) {
            P.cov[i].reset();
        }
    return i;
}

// The cover of a whole alternative, for only so long as it can save: its pieces come first, and with few rows of
// one of them there is little to save
inline int Runner::rx_whole(const RxAlts::Alt& a, u64 steps, double limit, double end, RxPlan::Need& m) const {
    u64 few = drv == q.own && drv >= 0 ? total : ~0ULL;
    if (limit < 1e6) {
        for (int x : a.atoms) {
            if (x == a.root)
                continue;
            const int i = rx_cover(x, steps / 4 + 50, std::min(.3 * limit, end - now()));
            if (P.cov[i] && P.cov[i]->rest.empty())
                few = std::min(few, P.cov[i]->ny);
        }
        return rx_cover(a.root, std::min<u64>(steps, 1000), std::min((few < 50 ? .2 : .7) * limit, end - now()));
    }
    const int w = rx_cover(a.root, std::min<u64>(steps, 1000), limit);
    if (steps < 1000 || rx_few() || !P.cov[w] || P.cov[w]->rest.empty())
        return w;
    for (int x : a.atoms) {
        const int i = rx_cover(x, 800, limit);
        if (P.cov[i] && i != w)
            few = std::min(few, P.cov[i]->ny + P.cov[i]->nr);
    }
    const u64 first = P.cov[w]->steps;
    if (!(a.segs.empty() && rx_largest(w, few, a, m)) && a.fine)
        rx_grow(w, P.cov[w]->steps > first ? P.cov[w]->steps : 1000, few);
    return w;
}

// Counts of an alternative whose cover seldom pays (wide loops): are there so many rows of each of its strings that
// its own ones with the most rows can?
inline bool Runner::rx_many(const RxAlts::Alt& a) const {
    return a.segs.empty() &&
           (switches().small || rx_common(a) * cost::EVENT_LEFT_S * q.f.est / rx_threads() >= cost::RX_LARGEST_LEAST_S);
}

// events that hold all strings of an alternative, at most
inline u64 Runner::rx_common(const RxAlts::Alt& a) const {
    u64 few = drv >= 0 ? std::min(total, n) : n;
    for (int x : a.atoms) {
        const int i = rx_cover(x, 800, 1e9);
        if (P.cov[i])
            few = std::min(few, P.cov[i]->ny + P.cov[i]->nr);
    }
    return few;
}

// how many times as fast this many threads are
inline double Runner::rx_threads() const {
    return q.T > 1 ? .6 * std::min(q.T, 16) : 1;
}

// For counts of an expression with loops, when it would leave many events to read: its strings with the most rows
// first. They are few, and their sets hold most events that match, as ^[a-z]+$ does with "user" (P.got takes them).
// Then ever rarer ones, as long as that costs less than to read the events it finds; what that takes, some events show.
// few: rows that hold all matches, known otherwise. false: not worth it
inline bool Runner::rx_largest(int i, u64 few, const RxAlts::Alt& a, RxPlan::Need& m) const {
    const double threads = rx_threads(), share = q.f.est / threads;
    if (drv >= 0 && drv != q.own)
        few = std::min(few, total);
    if (shaped)
        few = std::min(few, size(*shaped));
    const bool small = switches().small;  // tests: always, and it ends after any turn
    const auto little = [&] {
        const u64 nr = P.cov[i]->nr;
        if (small)
            return false;
        return std::min(std::min({few, n, nr}) * cost::EVENT_LEFT_S, nr * cost::ROW_OPEN_S) * share <
               cost::RX_LARGEST_LEAST_S;
    };
    if (quick || little())
        return false;
    const u64 all = P.cov[i]->nr;
    rx_grow(i, 1000, few, 8000);  // some are known completely after a few steps in any order
    if (little() || (!small && P.cov[i]->nr < all / 5))
        return false;
    // the events that may match: those of the strings that all matches hold, where these sets cost little
    const std::vector<u8> in = filter_zones();
    const u8* may = in.empty() ? nullptr : in.data();
    std::vector<std::pair<double, int>> sets;
    for (int x : a.atoms) {
        const int j = rx_cover(x, 800, 1e9);
        rx_grow(j, 800, ~0ULL);
        if (P.cov[j] && j != i)
            sets.push_back({P.cov[j]->cost(*E, (bool)s.row_events) / threads, j});
    }
    if (drv >= 0 && drv == q.own) {
        if (P.own.empty())
            P.own = ranges();
        sets.push_back({total * (s.row_events ? 5e-9 : 8e-7) / threads, -1});
    }
    std::sort(sets.begin(), sets.end());
    if (!P.got)
        P.got = EvSet::get(n);
    m.may = EvSet::get(n);
    for (u64 z = 0; z < m.may->zones(); z++) {
        m.may->z[z] = 1;
        for (u64 j = z * 64; j < z * 64 + 64; j++)
            m.may->w[j] = ~P.got->w[j] & (shaped ? shaped->w[j] : ~0ULL) &
                          (n >= 64 * j + 64 ? ~0ULL
                           : n <= 64 * j    ? 0
                                            : ~0ULL >> (64 - n % 64));
    }
    zones(m.may.get(), true, q.T, [](u64, const u64*, int) {});
    u64 left = size(*m.may);
    const auto narrow = [&](double secs) {  // those sets that take a small part of the time to read the events
        while (m.by.size() < sets.size() && (small || sets[m.by.size()].first < left * secs / threads)) {
            const int j = sets[m.by.size()].second;
            EvSet::P b = EvSet::get(n);
            E->events(s, j < 0 ? P.own : P.cov[j]->rows(), *b, q.T, may);
            both(*m.may, *b);
            m.by.push_back(j);
            left = size(*m.may);
        }
    };
    narrow(.03 * cost::EVENT_LEFT_S);
    if (!small &&
        std::min(left * cost::EVENT_LEFT_S, P.cov[i]->nr * cost::ROW_OPEN_S) / threads < cost::RX_LARGEST_LEAST_S)
        return true;  // the cover stays as it is
    rx_cover(a.root, 1000, 1e9, true);
    RxCover& c = *P.cov[i];
    c.steady = true;
    double spent = 0, each = 0;  // each: seconds per event
    const auto after = [&] {     // seconds to read the events that are left or to follow the open rows
        return std::min(left * (each ? each : cost::EVENT_LEFT_S), c.nr * cost::ROW_OPEN_S) / threads;
    };
    u64 poor = 0;  // steps of a turn that saved less than it took; a second one in a row, of as many, is the last
    for (u64 rows = n / 8; rows; rows /= 4) {
        const double t0 = now(), open = after();
        if (!small && open < cost::RX_LARGEST_LEAST_S / (rows == n / 8 ? 1 : 10))
            break;
        const u64 before = c.steps;
        c.more(s, poor ? poor : 2000000, rows, q.T, small ? 1 : .3 * open);
        if (!c.yes.empty()) {
            E->events(s, c.yes, *P.got, q.T, may);
            c.yes.clear();
            less(*m.may, *P.got);
            left = size(*m.may);
        }
        const double t = now() - t0;
        spent += t;
        if (!each && !c.rest.empty()) {
            each = P.event_s = rx_taste(*m.may);
            narrow(.2 * each);
        }
        const bool pays = rows == n / 8 || t < std::clamp(.02 * open, 2e-3, 1e-2) || open - after() > t;
        if (TRACE())
            fprintf(stderr, "[from %lu rows: %lu steps, %lu left, %.0f ns each, %lu rows open, %.1f ms] ", rows,
                    c.steps, left, each * 1e9, c.nr, spent * 1e3);
        if (c.rest.empty() || (small ? c.steps % 4 == 0 : !pays && (poor || t > .1 * open)))
            break;
        poor = pays ? 0 : std::max<u64>(1000, c.steps - before);
    }
    return true;
}

// what reading an event of a takes on one thread, from some hundreds of them
inline double Runner::rx_taste(const EvSet& a) const {
    std::vector<u32> v;  // zones with events
    for (u64 z = 0; z < a.zones(); z++)
        if (a.z[z])
            v.push_back((u32)z);
    Work W;
    double each = 1e9;
    for (size_t half = 0; half < 2; half++) {  // the first ones also pay for the states of the automaton
        EvSet::P x = EvSet::get(n), y = EvSet::get(n);
        const size_t step = std::max<size_t>(1, v.size() / 32);
        u64 k = 0;
        for (size_t i = half * (step / 2); i < v.size() && k < 400; i += step)
            for (u64 j = v[i] * 64ULL, k0 = k; j < v[i] * 64ULL + 64 && k < k0 + 32; j++)
                if (a.w[j]) {
                    x->w[j] = a.w[j];
                    x->z[v[i]] = 1;
                    k += __builtin_popcountll(a.w[j]);
                }
        if (!k)
            break;
        const double t = now();
        holds(*x, W, *y);
        each = std::min(each, .4 * (now() - t) / k);  // most are read faster: next to each other, or a match ends it
    }
    return each < 1 ? std::clamp(each, 2e-8, 2e-5) : cost::EVENT_LEFT_S;
}

// the zones that the filter leaves; empty: all
inline std::vector<u8> Runner::filter_zones() const {
    std::vector<u8> in;
    if (q.f.k != Filt::ALL) {
        in.resize(E->nz);
        for (u64 z = 0; z < E->nz; z++)
            in[z] = z * Cols::Z < q.f.d1 && (z + 1) * Cols::Z > q.f.d0 && q.f.zone_may(z);
    }
    return in;
}

// For counts: more steps for a cover while they cost little against reading the events that are left without them,
// so on one thread as on many. steps: those it was given so far; few: rows that hold all matches, known otherwise
inline void Runner::rx_grow(int i, double steps, u64 few, double most) const {
    RxCover* c = P.cov[i].get();
    const double some = 50000, threads = rx_threads();
    if (q.f.k != Filt::ALL)
        few = std::min(few, (u64)passing() + 1);
    if (!c || c->taken || c->steps < steps / 2)
        return;  // there was no time for more, or nothing is left
    if (drv >= 0 && drv != q.own)
        few = std::min(few, total);
    c->patient = few >= cost::MANY_ROWS;
    // seconds to look at so many open rows, or at all events they can be of
    const auto open = [&](u64 rows) {
        return std::min(rows * cost::ROW_FOLLOW_S, std::min(few, n) * cost::EVENT_READ_S);
    };
    double spent = c->steps * 5e-7, by = 1;  // seconds so far; by: how many times as many steps the last turn took
    for (u64 was = ~0ULL; !c->rest.empty() && !c->stuck && steps < most;) {
        const double left = (steps < some ? some : most) / steps;
        // at this pace more will be open than has to be read anyway. Of millions of rows most are of the same events
        if (by > 1 && c->nr > few && few < cost::MANY_ROWS &&
            c->nr * std::pow((double)c->nr / was, std::log(left) / std::log(by)) > few)
            return;
        const double worth = .15 * (steps < some ? 4e-6 * std::min(few, c->nr) : open(c->nr)) / threads / spent;
        if (worth < 3)
            return;
        was = c->nr;
        by = std::min({worth, 8.0, left});
        const double t0 = now();
        steps *= by;
        if (c->steps >= steps)
            return;  // one step can make many more ranges than it was given
        c->more(s, (u64)steps - c->steps, 1, q.T, 1e9);
        const double t = now() - t0;
        spent += t;
        if (TRACE())
            fprintf(stderr, "[grow %lu: %zu ranges, %lu rows open, few %lu, %.1f ms] ", c->steps, c->rest.size(), c->nr,
                    few, spent * 1e3);
        if (steps >= some && (open(was) - open(c->nr)) / threads < 3 * t)
            return;
    }
}

// sets of events: f(zone, words) for the zones of a; the last ones: a |= b, a &= b, a &= ~b
inline u64 Runner::size(EvSet& a) const {
    std::atomic<u64> c{0};
    zones(&a, false, q.T, [&](u64, const u64* m, int) {
        u64 k = 0;
        for (int i = 0; i < 64; i++)
            k += __builtin_popcountll(m[i]);
        c.fetch_add(k, std::memory_order_relaxed);
    });
    return c;
}

inline void Runner::join(EvSet& a, EvSet& b) const {
    zones(&b, false, q.T, [&](u64 z, const u64* w, int) {
        a.z[z] = 1;
        for (int j = 0; j < 64; j++)
            a.w[z * 64 + j] |= w[j];
    });
}

inline void Runner::both(EvSet& a, const EvSet& b) const {
    zones(&a, false, q.T, [&](u64 z, u64* w, int) {
        u64 any = 0;
        if (!b.z[z])
            memset(w, 0, 512);
        else
            for (int j = 0; j < 64; j++)
                any |= w[j] &= b.w[z * 64 + j];
        if (!any)
            a.z[z] = 0;
    });
}

inline void Runner::less(EvSet& a, const EvSet& b) const {
    zones(&a, false, q.T, [&](u64 z, u64* w, int) {
        if (!b.z[z])
            return;
        u64 any = 0;
        for (int j = 0; j < 64; j++)
            any |= w[j] &= ~b.w[z * 64 + j];
        if (!any)
            a.z[z] = 0;
    });
}

// the pieces of m (bits) that every event in the rows of cover i holds
inline u32 Runner::holds_piece(const RxPlan::Need& m, int i) const {
    u32 o = 0;
    if (i >= 0 && m.seg >= 0 && P.cov[i]->rest.empty())
        for (size_t y = 0; y < P.segs[m.seg].size() && y < 32; y++)
            if (P.segs[m.seg][y].name == P.names[i])
                o |= 1u << y;
    return o;
}

inline void Runner::rx_sets() const {
    const bool trace = switches().trace;
    double tr = trace ? now() : 0;
    const auto TR = [&](const char* w, u64 x) {
        if (trace) {
            const double y = now();
            fprintf(stderr, "%s %.2f ms (%lu), ", w, (y - tr) * 1e3, x);
            tr = now();
        }
    };
    const int T = q.T;
    const auto pass = [](u64, const u64*, int) {
    };
    const std::vector<u8> in = filter_zones();
    const auto may = [&] {
        return in.empty() ? nullptr : in.data();
    };  // zones the filter leaves
    P.Y = P.got ? std::move(P.got) : EvSet::get(n);
    E->events(s, P.yes, *P.Y, T, may());
    zones(P.Y.get(), true, T, pass);
    TR("sure", P.ny);
    for (auto& m : P.need) {
        m.sure = 0;
        EvSet::P a;
        u64 left = 0;
        if (m.may) {  // known from rx_largest, but for what other alternatives have found since
            a = std::move(m.may);
            for (int j : m.by)
                m.sure |= holds_piece(m, j);
            less(*a, *P.Y);
            left = size(*a);
        }
        for (auto& [t, i] : m.c) {
            if (a && (!left || left * (P.event_s ? .3 * P.event_s : cost::EVENT_LEFT_S) < t))
                break;
            if (std::find(m.by.begin(), m.by.end(), i) != m.by.end())
                continue;
            EvSet::P b = EvSet::get(n);
            if (i < 0 && P.own.empty())
                P.own = ranges();
            E->events(s, i < 0 ? P.own : P.cov[i]->rows(), *b, T, may());
            m.sure |= holds_piece(m, i);
            if (a)
                both(*b, *a);
            else {
                less(*b, *P.Y);
                zones(b.get(), true, T, pass);
            }
            a = std::move(b);
            left = size(*a);
        }
        TR("atoms", left);
        if (!left)
            continue;
        if (m.seg >= 0)
            P.chains.push_back({m.seg, std::move(a), m.sure});
        else if (!P.M)
            P.M = std::move(a);
        else
            join(*P.M, *a);
    }
}

// the same from the shapes of words (shapes.hpp). false: they do not help
// tests: 1: not the shapes, 2: always
inline int Runner::shape_off() {
    const int v = switches().shapes;
    return v;
}

// before the rows: the expression has no strings, or very common ones; after them: when they leave much to read. To
// find the shapes takes 30 ms on one thread, a million events to read a second
inline double Runner::to_read(double events) const {
    return events * q.f.est * (drv >= 0 && drv != q.own ? std::min(1.0, (double)total / n) : 1.0);
}

inline bool Runner::shape_first() const {
    return shape_off() == 2 || (to_read((double)n) > 50000 && (q.own < 0 || (drv == q.own && total > 20000000)));
}

inline bool Runner::rx_words(EvSet::P& Y, EvSet::P& M, double left, double most, double secs) const {
    // this; most, secs: false when more may match, or it takes longer to know
    if (!s.shapes || !s.shapes->h || shape_off() == 1 ||
        q.rx->far /* the automaton over shapes does not know these lookarounds */ || q.rx->fw->behind || !G || !G->h)
        return false;
    const bool trace = switches().trace;
    const double t0 = trace ? now() : 0;
    Shapes::Ids sure, may;
    const bool any = shape_off() == 2;
    const std::unique_ptr<RxNfa> loose = q.rx->without_line_start(s.h.C);
    if (!RxShapes::find(loose ? *loose : *q.rx->fw, *s.shapes, q.T, sure, may, any ? ~0ULL : (u64)most,
                        any ? 1e9 : secs, (bool)loose)) {
        if (trace)
            fprintf(stderr, "no shapes %.2f ms, ", (now() - t0) * 1e3);
        return false;
    }
    if (loose) {  // it says only where a match can be
        may.insert(may.end(), sure.begin(), sure.end());
        std::sort(may.begin(), may.end());
        sure.clear();
    }
    const u64 y = s.shapes->total(sure), m = s.shapes->total(may);
    if (trace)
        fprintf(stderr, "shapes %.2f ms (%zu ranges with %lu, perhaps %zu with %lu), ", (now() - t0) * 1e3, sure.size(),
                y, may.size(), m);
    if (!any && (y + m) * 1e-9 > left * 5e-7)
        return false;
    Y = EvSet::get(n);
    s.shapes->events(sure, *Y, q.T);
    zones(Y.get(), true, q.T, [](u64, const u64*, int) {});
    if (m) {
        M = EvSet::get(n);
        s.shapes->events(may, *M, q.T);
        less(*M, *Y);
        zones(M.get(), true, q.T, [](u64, const u64*, int) {});
    }
    if (trace)
        fprintf(stderr, "with events %.2f ms (%lu, perhaps %lu), ", (now() - t0) * 1e3, size(*Y), M ? size(*M) : 0);
    return true;
}

inline bool Runner::rx_shapes(EvSet::P& Y, EvSet::P& M, double left, double most, double secs) const {
    EvSet::P y, m;
    const bool runs = shape_off() != 1 && rx_runs(y, m);
    if (runs && !m) {
        Y = std::move(y);
        M = nullptr;
        return true;
    }
    if (!rx_words(Y, M, left, most, secs)) {
        if (runs) {
            Y = std::move(y);
            M = std::move(m);
        }
        return runs;
    }
    if (runs) {  // what matches is in both
        join(*Y, *y);
        if (M) {
            both(*M, *m);
            less(*M, *Y);
        }
    }
    return true;
}

// of what the rows of the pieces leave (pieces in order take a twentieth of the time of reading)
inline void Runner::shape_sets(EvSet& Y, EvSet* M) const {
    join(*P.Y, Y);
    for (auto& x : P.chains) {
        if (M)
            both(*x.m, *M);
        else
            x.m->clear();
        less(*x.m, *P.Y);
    }
    if (P.M) {
        if (M)
            both(*P.M, *M);
        else
            P.M->clear();
        less(*P.M, *P.Y);
    }
}

// seconds to read the events of a, which may be much longer than the others
inline double Runner::read_s(EvSet& a) const {
    std::atomic<u64> events{0}, bytes{0};
    zones(&a, false, q.T, [&](u64 z, const u64* w, int) {
        u64 c = 0, b = 0;
        for (int j = 0; j < 64; j++)
            for (u64 x = w[j]; x; x &= x - 1, c++) {
                const u64 d = z * EvSet::Z + 64 * j + __builtin_ctzll(x);
                b += length(d);
            }
        events.fetch_add(c, std::memory_order_relaxed);
        bytes.fetch_add(b, std::memory_order_relaxed);
    });
    return events * cost::RX_READ_EVENT_S + bytes * cost::RX_READ_BYTE_S;
}

inline bool Runner::shape_plan() const {
    static constexpr double CHEAP = .1;
    const bool line = q.own < 0 && q.rx->without_line_start(s.h.C);
    const auto rows = [&] {  // that the plan leaves open, about
        u64 sum = 0;
        for (auto& m : P.need) {
            u64 few = ~0ULL >> 8;
            for (auto& [t, i] : m.c)
                if (i >= 0 && P.cov[i])
                    few = std::min(few, P.cov[i]->ny + P.cov[i]->nr);
            sum += few;
        }
        return sum;
    };
    if ((q.own >= 0 || line) && shape_off() != 2) {
        quick = line;
        P.ok = rx_plan(3000 * (u64)std::min(q.T, 16), 1500 * (u64)q.T);
        quick = false;
        const u64 left = line ? std::min<u64>(rows(), P.need.size() * n) : 0;  // to read for a line start, at most
        if (P.ok && P.cost < CHEAP && to_read(left) * cost::EVENT_LEFT_S < CHEAP)
            return false;
        if (line)
            P = RxPlan();
    }
    EvSet::P Y, M;
    if (!rx_shapes(Y, M, to_read((double)n), (double)n, 3e-7 * to_read((double)n) / q.T))
        return false;
    const u64 left = M ? size(*M) : 0;
    if (to_read(left) > 100000) {
        shaped = M.get();
        if (!P.tried)
            P.ok = rx_plan(3000 * (u64)std::min(q.T, 16), 1500 * (u64)q.T);
        if (P.ok && (P.cost < left * 2e-7 || (rows() < 40 * left && P.cost < .3 * read_s(*M)))) {
            rx_sets();
            shape_sets(*Y, M.get());
            shaped = nullptr;
            return true;
        }
        shaped = nullptr;
    }
    P = RxPlan();
    P.tried = P.ok = true;
    P.Y = std::move(Y);
    P.M = std::move(M);
    return true;
}

// The same where few events are left to read, by a filter or in a small segment. Few can be long, or the rows of the
// expression many, and the longest runs of the events (rx_runs) cost a byte per event to look at, whatever the
// expression. They have to leave next to nothing to read; else nothing is lost
inline bool Runner::runs_decide() const {
    const bool any = shape_off() == 3;
    if (shape_off() == 1 || !q.rx || !q.rx->fw || (q.own >= 0 && !any))
        return false;  // an expression with strings is found by these
    EvSet::P Y, M;
    if (!rx_runs(Y, M) || (M && !any && read_s(*M) > cost::RX_TRY_SHARE * rx_reading(passing())))
        return false;
    P = RxPlan();
    P.tried = P.ok = true;
    P.Y = std::move(Y);
    P.M = std::move(M);
    return true;
}

inline void Runner::shape_rest() const {
    u64 left = P.M ? size(*P.M) : 0;
    for (auto& x : P.chains)
        left += size(*x.m) / 20;
    EvSet::P Y, M;
    if ((shape_off() == 2 || to_read(left) > 500000) &&
        rx_shapes(Y, M, to_read(left), std::min((double)n, 30. * left), std::max(5e-3, 3e-7 * to_read(left) / q.T)))
        shape_sets(*Y, M.get());
}

// the newest of them, for at most `budget` seconds: true: done, else all events from `from` on are
inline bool Runner::shape_newest(const EvSet& Y, const EvSet* M, u64& from, std::vector<u64>& top, int T,
                                 double budget) const {
    const double end = now() + budget;
    std::vector<std::pair<u32, bool>> v;
    std::vector<u8> good;
    std::vector<Th> th(std::max(1, T));
    size_t batch = 16;
    while (top.size() < q.k) {
        v.clear();
        const u64 e = std::min(from, q.f.d1);
        for (u64 z = (e + EvSet::Z - 1) / EvSet::Z; z-- > q.f.d0 / EvSet::Z && v.size() < batch;) {
            if (!Y.z[z] && !(M && M->z[z]))
                continue;
            for (int j = 63; j >= 0 && v.size() < batch; j--)
                for (u64 w = Y.w[z * 64 + j] | (M ? M->w[z * 64 + j] : 0); w && v.size() < batch;) {
                    const int i = 63 - __builtin_clzll(w);
                    w ^= 1ULL << i;
                    const u64 d = z * EvSet::Z + 64 * j + i;
                    if (d < e && d >= q.f.d0 && q.f.test(d))
                        v.push_back({(u32)d, Y.has(d)});
                }
        }
        if (v.empty()) {
            from = q.f.d0;
            return true;
        }
        good.assign(v.size(), 0);
        par(v.size() < 16 ? 1 : T, (v.size() + 3) / 4, [&](size_t i, int who) {
            for (size_t j = i * 4; j < std::min(v.size(), i * 4 + 4); j++)
                good[j] = ok(v[j].first, v[j].second ? ROWS : -1, th[who]);
        });
        for (size_t i = 0; i < v.size() && top.size() < q.k; i++)
            if (good[i])
                top.push_back(v[i].first);
        from = v.back().first;
        batch = std::min<size_t>(batch * 4, 64 * th.size());
        if (now() > end)
            return top.size() >= q.k;
    }
    return true;
}

// leaves in a the events that match
inline Runner::Work& Runner::work(int i) const {
    if (P.work.empty())
        P.work.resize(P.segs.size() + 1);
    return P.work[i + 1];
}

// Adds to out those of the events a that match the alternatives in P.open. Their texts are read, or, as events can be
// long, their rows among those that the covers left open are followed. What a text takes depends on the expression (0.1
// to 1.5 ns per byte): some zones show it. The rows are given up when they turn out to take longer
inline void Runner::rx_read_or_follow(EvSet& a, EvSet& out) const {
    u64 rows = 0, bytes = 0, events = 0;
    bool can = s.row_events && !P.need.empty();
    for (auto& m : P.need)
        if (m.seg < 0) {
            can = can && m.whole >= 0 && P.cov[m.whole] && !P.cov[m.whole]->ends_left(s);
            rows += can ? P.cov[m.whole]->nr : 0;
        }
    const auto size_of = [&](const EvSet& x) {
        u64 b = 0;
        const std::vector<u32> v = list(x);
        ask_starts(v);
        for (u32 d : v)
            b += length(d);
        events += v.size();
        return b;
    };
    RxKnown& K = rx_known();
    if (K.read) {
        for (u64 z = 0; z < a.zones(); z++)
            for (u64 i = 64 * z; a.z[z] && i < 64 * z + 64; i++) {
                if (const u64 x = a.w[i] & K.good->w[i]) {
                    out.w[i] |= x;
                    out.z[z] = 1;
                }
                a.w[i] &= ~K.read->w[i];
            }
    }
    if (s.row_events)
        bytes = size_of(a);
    const bool test = rx_few() > 0;  // always the rows
    // far fewer rows than text: they are followed at once, as any sample would take longer
    const bool sample = rows * cost::ROW_FOLLOW_S > .5 * (events * cost::EVENT_READ_S + bytes * 5e-11);
    if (K.done || ((!can || sample || switches().small) && K.may() &&
                   (bytes * cost::RX_DEEP_READ_S >= cost::RX_DEEP_LEAST_S * q.T || switches().small))) {
        std::vector<u32> read, good;
        const double t = K.done ? 0 : rx_try(list(a), bytes, read, good);
        for (u32 x : read)
            a.w[x >> 6] &= ~(1ULL << (x & 63));
        for (u32 x : good)
            out.add(x);
        if ((t || K.done || switches().small) && rx_deep(K.due += cost::RX_TRY_SHARE * t)) {
            both(a, *K.all);
            join(out, a);
            return;
        }
    }
    // to look at all rows for those of these events takes a part of the time of reading at least
    if (!can || (!test && (events < 2000 || rows * cost::ROW_LOOK_S > .6 * (events * 2e-7 + bytes * 4e-10)))) {
        holds(a, work(-1), out);
        return;
    }
    std::vector<u32> v;  // zones with events
    for (u64 z = 0; z < a.zones(); z++)
        if (a.z[z])
            v.push_back((u32)z);
    const size_t step = std::clamp<size_t>(v.size() / 32, 4, 32);
    double read =
        1e9;  // seconds per byte; the first texts also pay for the states of the automaton, so the better half
    u64 left = bytes;
    if (!sample)
        read = 4e-10 / std::clamp<double>(events, 1, q.T);
    for (size_t half = 0; half < 2 && sample; half++) {
        EvSet::P some = EvSet::get(n);
        for (size_t i = half * step; i < v.size(); i += 2 * step) {
            const u64 z = v[i];
            memcpy(&some->w[z * 64], &a.w[z * 64], 512);
            memset(&a.w[z * 64], 0, 512);
            some->z[z] = 1;
            a.z[z] = 0;
        }
        const u64 part = size_of(*some);
        if (!part)
            continue;
        const double t = now();
        holds(*some, work(-1), out);
        read = std::min(read, (now() - t) / part);
        left -= std::min(part, left);
    }
    read *= left;
    bool enough = true;
    u64 before = 0;
    const double t0 = now();
    for (auto& m : P.need)
        if (m.seg < 0 && enough) {
            const u64 nr = P.cov[m.whole]->nr;
            const bool all =
                P.cov[m.whole]->among(s, a, out, q.T, test ? 1 : cost::RX_TRY_SHARE * read, [&](double share) {
                    const double done = (before + share * nr) / rows, t = now() - t0;
                    return enough = test || t < .05 * read || t * (1 - done) < 1.3 * read * done || done >= 1;
                });
            enough = enough && all;
            before += nr;
        }
    if (switches().trace)
        fprintf(stderr, "%lu rows, reading %.1f ms, rows %.1f ms%s, ", rows, read * 1e3, (now() - t0) * 1e3,
                enough ? "" : " given up");
    if (!enough) {
        less(a, out);
        holds(a, work(-1), out);
    }
}

inline void Runner::rx_check(EvSet& a) const {
    EvSet::P o = EvSet::get(n);
    const auto part = [&](EvSet& x) {
        EvSet::P y = EvSet::get(n);
        zones(&a, false, q.T, [&](u64 z, const u64* w, int) {
            if (!x.z[z])
                return;
            u64 any = 0;
            for (int j = 0; j < 64; j++)
                any |= y->w[z * 64 + j] = w[j] & x.w[z * 64 + j] & ~o->w[z * 64 + j];
            y->z[z] = any != 0;
        });
        return y;
    };
    const bool trace = switches().trace;
    if (trace && P.M) {
        u64 b = 0, c = 0;
        for (u32 d : list(*part(*P.M))) {
            b += length(d);
            c++;
        }
        fprintf(stderr, "to read %lu with %.2f GB, ", c, b / 1e9);
    }
    {
        EvSet::P y = part(*P.Y);
        join(*o, *y);
    }
    for (auto& x : P.chains) {
        const double t0 = now();
        const EvSet::P y = part(*x.m), yes = repeats(P.segs[x.seg], *y);
        // once more when many events are gone: other strings may stand out among the rest
        for (u64 left = size(*y), was = 0; !was || left < .75 * was;) {
            const EvSet::P known = by_strings(P.segs[x.seg], *y, x.sure);
            if (!known)
                break;
            join(*o, *known);
            was = left;
            left = size(*y);
        }
        in_order(P.segs[x.seg], *y, work(x.seg), x.sure, *o);
        if (trace)
            fprintf(stderr, "chain %.1f ms (%lu of %zu pieces), ", (now() - t0) * 1e3, size(*y), P.segs[x.seg].size());
        if (yes)
            join(*o, *yes);
    }
    const double t0 = now();
    if (P.M)
        rx_read_or_follow(*part(*P.M), *o);
    if (P.M && trace)
        fprintf(stderr, "checked %.1f ms, ", (now() - t0) * 1e3);
    zones(&a, false, q.T, [&](u64 z, u64* w, int) {
        u64 any = 0;
        for (int j = 0; j < 64; j++)
            any |= w[j] = o->w[z * 64 + j];
        if (!any)
            a.z[z] = 0;
    });
}

inline EvSet::P Runner::rx_all() const {
    EvSet::P a = EvSet::get(n);
    join(*a, *P.Y);
    for (auto& x : P.chains)
        join(*a, *x.m);
    if (P.M)
        join(*a, *P.M);
    return a;
}

// are read, whatever the plan
inline double Runner::rx_reading(double events) const {
    const Filt& f = q.f;
    if (f.d1 <= f.d0)
        return 0;
    return 2e-5 + events * (cost::RX_READ_EVENT_S + cost::RX_READ_BYTE_S *
                                                        ((f.d1 < n ? s.doc_start[f.d1] : s.h.n) - s.doc_start[f.d0]) /
                                                        (f.d1 - f.d0));
}

// events that pass the filter, at most, about
inline double Runner::passing() const {
    return std::min<double>(q.f.est * n, (double)(q.f.d1 - q.f.d0));
}

inline bool Runner::rx_by_cost(u64 steps, u64 follow, int force) const {
    if (q.f.k == Filt::ALL)
        return rx_plan(steps, follow);
    read_all = rx_reading(passing());
    if (force || rx_few())
        return rx_plan(steps, follow);
    const auto read = [&] {
        P = RxPlan();
        P.tried = true;
        return fields_first = true;
    };
    if (read_all < 1e-3)
        return read();
    if (read_all > .3 && q.f.k != Filt::AND)
        return rx_plan(steps, follow);
    const bool ok = rx_plan(std::min<u64>(steps, 300), follow);
    if (ok && (P.need.empty() || P.cost < .1 * read_all))
        return true;
    if (q.f.k == Filt::AND) {
        std::atomic<u64> c{0};
        zones(nullptr, true, q.T, [&](u64, const u64* m, int) { c.fetch_add(ones(m), std::memory_order_relaxed); });
        read_all = rx_reading(c);
        if (read_all < 1e-3)
            return read();
    }  // their number, as the conditions may exclude each other
    if (!ok ? read_all < .1 : P.cost > 20 * read_all)
        return read();
    P = RxPlan();
    return rx_plan(std::min(steps, std::max<u64>(1000, (u64)(read_all * (q.T > 1 ? 5e4 : 1e5)))), follow) ||
           (read_all < .1 && read());
}

// so few that no other way is clearly faster
inline bool Runner::few_pass() const {
    return q.f.k != Filt::ALL && q.f.est < .1 && rx_reading(passing()) <= 2e-2;
}

// The filter leaves few events: only those of them are read that have the strings of the query, by the sets of these
// strings as far as they cost little against reading all. False: they do not leave fewer
inline bool Runner::rx_few_with_pieces(Out& o, const Col* gc) const {
    constexpr size_t STRINGS = 16;
    const double all = rx_reading(passing());
    size_t strings = 0;
    for (auto& c : q.all)
        strings += c.size();
    if (!E->h || q.all.empty() || strings > STRINGS)
        return false;
    std::vector<Op> v;
    for (auto& c : q.all) {
        if (std::any_of(c.begin(), c.end(), [](const std::string& x) { return x.empty(); }))
            continue;
        Op x = op(false, c);
        if (x.x.empty()) {
            no_match(o);
            return true;
        }
        if (x.cost < .2 * all)
            v.push_back(std::move(x));
    }
    if (v.empty())
        return false;
    EvSet::P a;
    std::string plan;
    meet(v, nullptr, 0, 0, plan, &a);
    const u64 left = a ? size(*a) : 0;
    if (!left) {
        no_match(o);
        return true;
    }
    if (rx_reading((double)left) > .5 * all || (!q.count && !gc && left > 8 * q.k + 64))
        return false;
    P = RxPlan();
    P.tried = true;
    P.Y = EvSet::get(n);
    P.M = std::move(a);
    o.plan += "|pieces+atoms";
    by_sets(o, gc, 0, rx_all(), [&](EvSet& x, std::string&) { rx_check_best(x); });
    if (!q.count && !gc)
        o.docs = -1;
    return true;
}

// the newest ones, from the newest events that pass the filter
inline bool Runner::rx_newest_fields(Out& o) const {
    read_all = rx_reading(passing());
    Query r;
    r.none = q.none;
    for (int i = 0; i < (int)q.all.size() && !q.re_implies; i++)
        if (i != q.own)
            r.all.push_back(q.all[i]);
    r.f.finish(n);
    const Runner R(s, C, r, G);
    const bool more = !r.none.empty() || !r.all.empty();
    Th t;
    Work W;
    std::vector<u64> v;
    u64 from = q.f.d1;
    for (size_t b = 2 * q.k + 6;; b *= 4) {
        if (b > 8 * q.k && !P.tried && read_all > 1e-3) {
            if (rx_plan(300, 600, 5e-4) && (P.need.empty() ? P.cost < .5 * read_all : P.cost < .1 * read_all)) {
                Out x;
                by_rx(x, nullptr, 0);
                o.top = x.top;
                o.docs = -1;
                o.plan = "+fields" + x.plan;
                return true;
            }
            P = RxPlan();
            P.tried = true;
        }  // few matches: rather from the rows
        v.clear();
        newest_fields(from, v, b);
        const std::vector<u32> g = holds(std::vector<u32>(v.rbegin(), v.rend()), W);
        for (size_t i = g.size(); i-- > 0 && o.top.size() < q.k;)
            if (!more || R.text_ok(g[i], -1, t))
                o.top.push_back(g[i]);
        if (o.top.size() >= q.k || v.size() < b)
            break;
        from = v.back();
    }
    o.docs = -1;
    o.plan = "+fields";
    return true;
}

// exact counts
inline bool Runner::by_rx(Out& o, const Col* gc, int force) const {
    if (!force && !fields_first && !P.Y && rx_count(o, gc))
        return true;
    if (force == 8 || fields_first || (P.cost > 1e-3 && read_all < P.cost + (P.need.empty() ? 0 : .3 * read_all))) {
        P.need.clear();
        P.open.clear();
        P.Y = EvSet::get(n);
        P.M = EvSet::get(n);
        zones(nullptr, true, q.T, [&](u64 b, const u64* m, int) {
            memcpy(&P.M->w[b * 64], m, 512);
            P.M->z[b] = 1;
        });
        o.plan += "|fields";
    } else if (P.Y)
        o.plan += "|shapes";
    else {
        rx_sets();
        o.plan += "|rows";
        if (!force)
            shape_rest();
    }  // the filter leaves few events: those
    if (!P.M && P.chains.empty()) {
        by_sets(o, gc, 0, std::move(P.Y));
        return true;
    }
    o.plan += "+atoms";
    by_sets(o, gc, 0, rx_all(), [&](EvSet& a, std::string&) { rx_check_best(a); });
    return true;
}

inline Runner::Rs Runner::merged(Rs v) {
    std::sort(v.begin(), v.end());
    size_t k = 0;
    for (auto& x : v)
        if (k && v[k - 1].second >= x.first)
            v[k - 1].second = std::max(v[k - 1].second, x.second);
        else
            v[k++] = x;
    v.resize(k);
    return v;
}

// most, each: how many of them are likely to be read, and seconds for each
inline Runner::Candidates Runner::rx_candidates(size_t most, double each) const {
    Candidates o;
    const auto docs = [&](const Rs& v) {
        std::vector<u32> d;
        u64 rows = 0;
        for (auto& x : v)
            rows += x.second - x.first;
        // of many rows most are of the same few events
        if (rows > 16 * cost::TURNS_ROWS_RX && E->h) {
            const EvSet::P a = EvSet::get(n);
            E->events(s, v, *a, q.T);
            d = list(*a);
        } else
            s.docs_bag(v.data(), v.size(), d);
        if (g_on_disk && q.f.k != Filt::ALL)
            for (u32 x : d)
                q.f.ask(x);
        d.erase(std::remove_if(d.begin(), d.end(), [&](u32 x) { return x >= q.f.d1 || x < q.f.d0 || !q.f.test(x); }),
                d.end());
        return d;
    };
    if (!P.yes.empty())
        o[ZoneWalk::SURE] = docs(merged(P.yes));
    for (auto& m : P.need) {
        std::vector<u32> d = docs(rx_rows_of(m.c[0].second));
        u32 held = holds_piece(m, m.c[0].second);
        for (size_t j = 1; j < m.c.size(); j++) {
            const auto [seconds, i] = m.c[j];
            if (d.size() < 16 || std::min(most, d.size()) * each < seconds || seconds > 2e-2)
                break;
            rx_keep(d, rx_rows_of(i));
            held |= holds_piece(m, i);
        }
        if (m.seg >= 0)
            P.held[m.seg] = held;
        auto& all = o[m.seg];
        all.insert(all.end(), d.begin(), d.end());
    }
    for (auto& [id, d] : o) {
        newest_first(d);
        std::reverse(d.begin(), d.end());
    }
    return o;
}

// of a cover, -1: of the driving clause
inline Runner::Rs Runner::rx_rows_of(int cover) const {
    if (cover >= 0)
        return P.cov[cover]->rows();
    if (P.own.empty())
        P.own = ranges();
    return P.own;
}

// keeps those of the events d that one of these rows is in
inline void Runner::rx_keep(std::vector<u32>& d, const Rs& rows) const {
    std::vector<Sets::Lazy> stored;
    for (auto& x : rows) {
        const StTop* t = E->stored(x.first, x.second);
        if (!t || stored.size() > 4) {
            stored.clear();
            break;
        }
        stored.emplace_back(E->view(t->set), n);
    }
    EvSet::P set;
    if (stored.empty()) {
        set = EvSet::get(n);
        E->events(s, rows, *set, q.T);
    }
    if (g_on_disk && !stored.empty() && !d.empty()) {
        std::vector<u8> in(E->nz, 0);
        for (u32 x : d)
            in[x / EvSet::Z] = 1;
        for (auto& y : stored)
            y.v.ask_counts();
        for (auto& y : stored)
            y.v.ask(0, E->nz, [&](u64 z) { return in[z]; });
    }
    const auto has = [&](u32 x) {
        if (set)
            return set->has(x);
        for (auto& y : stored)
            if (y.has(x))
                return true;
        return false;
    };
    d.erase(std::remove_if(d.begin(), d.end(), [&](u32 x) { return !has(x); }), d.end());
}

// The candidates that match, ascending. read(id, events): those of the events that match this alternative
template <class F> inline std::vector<u32> Runner::judge(const Candidates& by, F read) {
    std::vector<u32> o, left, all;
    for (auto it = by.rbegin(); it != by.rend(); ++it) {  // those that are known to match come first
        const auto& [id, d] = *it;
        if (id == ZoneWalk::SURE) {
            o = d;
            continue;
        }
        left.clear();
        std::set_difference(d.begin(), d.end(), o.begin(), o.end(), std::back_inserter(left));
        if (left.empty())
            continue;
        const std::vector<u32> good = read(id, left);
        all.clear();
        std::set_union(o.begin(), o.end(), good.begin(), good.end(), std::back_inserter(all));
        o.swap(all);
    }
    return o;
}

// Reads a few of the events d, whose texts have so many bytes: read are those, good the ones of them that match.
// Returns what the rest takes, about; 0: not long
inline double Runner::rx_try(const std::vector<u32>& d, u64 bytes, std::vector<u32>& read,
                             std::vector<u32>& good) const {
    const double T = std::clamp<double>(d.size(), 1, q.T);  // so many read at a time, but one the sample
    RxKnown& K = rx_known();
    if (bytes * K.rate < cost::RX_DEEP_LEAST_S * T)
        return 0;
    u64 longest = 0;
    for (u32 x : d)
        longest = std::max(longest, length(x));
    Work& W = work(-1);
    make(W);
    if (d.size() < 16) {  // the shortest one: if it matches, others will, and reading ends at the first match
        const u32 y = *std::min_element(d.begin(), d.end(), [&](u32 a, u32 b) { return length(a) < length(b); });
        if (d.size() > 1) {
            read.push_back(y);
            if (!holds({y}, W).empty()) {
                good.push_back(y);
                return 0;
            }
        }
        const double t = std::min(bytes * cost::RX_DEEP_READ_S, rx_read_seconds(d)) / T;  // the lists may leave little
        return t >= cost::RX_DEEP_LEAST_S ? t : 0;
    }
    // the other threads would wait long for one of them, or a disk for each
    if (g_on_disk || (T > 1 && longest * 16 * T > bytes))
        return bytes * cost::RX_DEEP_READ_S / T;
    // at 8 places of the text as a whole, so that long events are among them as often as their bytes are; three are
    // enough when they agree
    u64 before = 0, rest = bytes;
    std::vector<double> rate;  // seconds per byte
    std::vector<u32> x;
    size_t j = 0;
    const auto agree = [&] {
        const auto r = std::minmax_element(rate.begin(), rate.end());
        return rate.size() > 1 && *r.second < 2 * *r.first;
    };
    for (int i = 0; i < 8 && !agree(); i++) {
        x.clear();
        u64 b = 0;
        for (; j < d.size() && b < bytes / 128 / T; j++) {
            const u64 len = length(d[j]);
            before += len;
            if (before > bytes / 8 * i) {
                x.push_back(d[j]);
                b += len;
            }
        }
        if (x.empty())
            break;
        const double t0 = now();
        const std::vector<u32> y = holds(x, W);
        rate.push_back((now() - t0) / b);
        rest -= b;
        if (i == 1 && rate[0] > rate[1])
            rate.erase(rate.begin());  // the first texts also paid for the states of the automaton
        read.insert(read.end(), x.begin(), x.end());
        good.insert(good.end(), y.begin(), y.end());
    }
    if (rate.empty() || 2 * good.size() > read.size())  // most match: they have to be read
        return 0;
    double t = std::accumulate(rate.begin(), rate.end(), 0.) / rate.size() * rest / T;
    if (t >= cost::RX_DEEP_LEAST_S && !agree())  // then the lists tell how much of the texts is left to read
        t = std::min(t, rx_read_seconds(d, t) / T);
    if (agree())  // so later ones need no sample, where the lists leave out most of the texts
        K.rate = std::min(K.rate, t * T / std::max<u64>(1, rest));
    if (TRACE())
        fprintf(stderr, "[tried %zu events, %zu match, reading all: %.1f ms] ", read.size(), good.size(), t * 1e3);
    return t >= cost::RX_DEEP_LEAST_S ? t : 0;
}

// In long texts the pieces of an expression can be everywhere, but seldom near each other. As such texts repeat, few
// steps of the automaton over the rows can tell that of millions of places at once, where reading takes a second. So
// they come first, for at most `most` seconds in all. true: RxKnown::all are the events that match
inline bool Runner::rx_deep(double most) const {
    RxKnown& D = rx_known();
    const bool small = switches().small;
    if (!D.tried) {
        D.tried = true;
        D.can = s.row_events && !P.open.empty() && scan().limited;
        for (int x : P.open)
            D.can = D.can && !P.A.T.holds(x, RxTree::BEHIND) && !P.A.T.holds(x, RxTree::AHEAD);
    }
    if (!D.can || D.done)
        return D.done;
    const double t0 = now(), before = D.spent, row = g_on_disk ? cost::RX_DEEP_ROW_DISK_S : cost::RX_DEEP_ROW_S;
    u64 rows = 0;
    const auto left = [&] {
        return (small ? 1 : most) - before - (now() - t0);
    };
    const auto end = [&](bool done) {
        D.spent = before + now() - t0;
        if (TRACE())
            fprintf(stderr, "[deep%s: %lu rows, %zu events, %.1f of %.1f ms] ", done ? "" : ", no end", rows,
                    done ? size(*D.all) : 0, D.spent * 1e3, most * 1e3);
        return D.done = done;
    };
    try {
        for (size_t i = 0; i < P.open.size(); i++) {
            if (D.cov.size() == i) {
                D.cov.emplace_back(new RxCover());
                D.cov[i]->steady = true;
                D.cov[i]->run(s, P.A.T, P.open[i], 500, 1, q.T, std::max(5e-5, left()));
            }
            RxCover& c = *D.cov[i];
            while (!c.rest.empty() && c.nr * row > std::max(1e-4, D.spent + now() - t0)) {
                const u64 steps = c.steps;
                if (left() > 0)
                    c.more(s, steps, 1, q.T, left());
                rows = c.nr;
                if (c.steps == steps)
                    return end(false);
            }
            if (c.ends_left(s))
                D.can = false;
        }
    } catch (const std::length_error&) {
        D.can = false;
    }
    rows = 0;
    for (auto& c : D.cov)
        rows += c->nr;
    if (!D.can || (!small && rows * row > most))
        return end(false);
    const auto wanted = [&](u32 d) {
        return d >= q.f.d0 && d < q.f.d1 && q.f.test(d);
    };
    EvSet::P found = EvSet::get(n);
    for (auto& c : D.cov) {
        // a loop can take each row through all of a long text
        const RxCover::Followed f = c->decide(s, wanted, q.T, now() + left());
        if (std::find(f.match.begin(), f.match.end(), RxCover::LATE) != f.match.end())
            return end(false);
        for (size_t i = 0; i < f.row.size(); i++)
            if (f.match[i])
                found->add(f.event[i]);
        Sets::Reading r = E->open(s, c->yes);  // millions of events can match
        if (!E->read(s, r, *found, q.T, now() + left()))
            return end(false);
    }
    D.all = std::move(found);
    return end(true);
}

inline std::vector<u32> Runner::rx_read(int id, const std::vector<u32>& d) const {
    if (id >= 0)
        return in_order(P.segs[id], d, work(id), P.held[id]);
    RxKnown& K = rx_known();
    std::vector<u32> left, good, o;
    for (u32 x : d)
        if (!K.read || !K.read->has(x))
            left.push_back(x);
        else if (K.good->has(x))
            good.push_back(x);
    u64 bytes = 0;
    ask_starts(left);
    for (u32 x : left)
        bytes += length(x);
    if (K.may()) {
        std::vector<u32> read, rest;
        const double t = rx_try(left, bytes, read, good);
        std::set_difference(left.begin(), left.end(), read.begin(), read.end(), std::back_inserter(rest));
        if (t || switches().small)
            rx_deep(K.due += cost::RX_TRY_SHARE * t);
        if (K.done)
            std::copy_if(rest.begin(), rest.end(), std::back_inserter(o), [&](u32 d) { return K.all->has(d); });
        else
            o = holds(rest, work(-1));
    } else if (K.done)
        std::copy_if(left.begin(), left.end(), std::back_inserter(o), [&](u32 d) { return K.all->has(d); });
    else
        o = holds(left, work(-1));
    o.insert(o.end(), good.begin(), good.end());
    // (to note the others takes about as long as to read them)
    if (K.shared && !K.done && (switches().small || bytes > 1 << 20)) {
        if (!K.read) {
            K.read = EvSet::get(n);
            K.good = EvSet::get(n);
        }
        for (u32 x : left)
            K.read->add(x);
        for (u32 x : o)
            K.good->add(x);
    }
    std::sort(o.begin(), o.end());
    return o;
}

// seconds for reading the events d as a whole, about: only the parts where the lists allow a match. than: is it less
// than that? Then some zones from everywhere are enough, for a part of that time, or until it is clearly more
inline double Runner::rx_read_seconds(const std::vector<u32>& d, double than) const {
    Work& W = work(-1);
    make(W);
    if (!W.gate.on)
        return 1e300;
    Gate g = W.gate;
    EvSet::P set = EvSet::get(n);
    for (u32 x : d)
        set->add(x);
    std::vector<Cand> v;
    RxGate::Spans at;
    Th t;
    u64 bytes = 0, events = 0, seen = 0;
    const double t0 = now();
    const auto zs = zones_of(d);
    // each step-th zone, then those after them, .. until the time is over
    const size_t N = zs.size(), step = than < 1e9 ? std::max<size_t>(1, N / 16) : 1;
    if (step == 1)
        ask_starts(d);
    const auto all = [&] {
        return d.size() * 1e-7 + (events * 5e-7 + bytes * 1e-9) * d.size() / std::max<u64>(1, seen);
    };
    for (size_t first = 0; first < step && now() - t0 < cost::RX_TRY_SHARE * than && all() < 2 * than; first++)
        for (size_t i = first; i < N; i += step) {
            seen += (i + 1 < N ? zs[i + 1].second : d.size()) - zs[i].second;
            if (!W.R->cands(g, zs[i].first, 0, n, v, set->w.data()))
                continue;
            for (auto& x : v) {
                const u64 len = length(x.d);
                u64 y;
                g.rx.spans(x.d, x.u, g.end(x.u), len, G->h->part, s.text.z ? nullptr : text(x.d, y, t), at);
                for (auto& y : at)
                    bytes += y.second - y.first;
                events++;
            }
        }
    return all();
}

// an exact count from few candidates
inline bool Runner::rx_count(Out& o, const Col* gc) const {
    // without rows.bin the costs of P.need are those of sets and say nothing about the rows
    if (!s.row_events && !P.need.empty())
        return false;
    if (!q.none.empty() || !q.re_implies || P.got)
        return false;
    double rows = P.ny;
    for (auto& m : P.need)
        rows += m.c[0].first * (s.row_events ? 2e8 : 1.2e6);
    if (rows > 5e4)
        return false;
    const auto read = [&](int id, const std::vector<u32>& d) {
        return rx_read(id, d);
    };
    const std::vector<u32> v = best ? rx_judge_best(rx_candidates(), read) : judge(rx_candidates(), read);
    o.docs = v.size();
    o.top.assign(v.rbegin(), v.rbegin() + std::min(v.size(), q.k));
    if (gc)
        for (u32 x : v)
            o.groups[gc->at(x) / q.per]++;
    o.plan += P.need.empty() ? "|few rows" : "|few rows+atoms";
    return true;
}

inline u64 Runner::groups_of(const Col& c) const {
    const Slots S = slots(c);
    u64 m = c.values.size();
    if (S.time)
        m = S.at(S.l->hi) + 1;
    else if (c.values.empty())
        for (auto& z : C.zone.at(q.group))
            m = std::max(m, z.second / q.per + 1);
    return m;
}

// adds the newest events of a before `from`; a may have all events of the index, so without a list of them
inline void Runner::newest_of(const EvSet& a, u64 from, std::vector<u64>& out) const {
    for (u64 z = a.zones(); out.size() < q.k && (z = a.before(z)) != ~0ULL;)
        for (u64 i = z * 64 + 64; i-- > z * 64 && out.size() < q.k;)
            for (u64 w = a.w[i]; w && out.size() < q.k;) {
                const u64 b = 63 - __builtin_clzll(w), d = i * 64 + b;
                w ^= 1ULL << b;
                if (d < from && q.f.test(d))
                    out.push_back(d);
            }
}

// The newest events of a regular expression: in turns, with growing budgets, first on one thread: the lists (or
// reading all events back), the rows of all matches or of the driving clause
inline void Runner::newest(Out& o, Gate& gate, u64& from, bool all, bool force) {
    std::vector<u64> also;
    if (!found_rest.empty()) {
        Rows S;
        const int d = drv;
        drv = ROWS;
        std::swap(found, found_rest);
        from_rows(S, found, from, also, q.T, 1e9);
        std::swap(found, found_rest);
        drv = d;
        if (also.size() + o.top.size() >= q.k) {
            std::vector<u64> x(o.top);
            x.insert(x.end(), also.begin(), also.end());
            std::sort(x.begin(), x.end(), std::greater<u64>());
            x.erase(std::unique(x.begin(), x.end()), x.end());
        }
    }
    const char* w = nullptr;
    Rows S;
    const bool few = drv >= 0 && s.newest.of64 && total <= 2000;
    std::vector<std::pair<u64, u64>> R;
    if (drv >= 0 && s.newest.of64)
        R = ranges();
    int T = force ? q.T : 1;
    bool turn = !few || force;
    const bool trace = switches().trace;
    const double t0 = now();
    const auto say = [&](const char* x) {
        if (trace)
            fprintf(stderr, "(%s %.1f: %zu) ", x, (now() - t0) * 1e3, o.top.size());
    };
    // Millions of rows can be of a few long events: the events of all rows from their sets, once the turns took as long
    // as that should. As it can take longer, too, then both by turns for the same time, twice as long each time
    const bool sets = P.ok && drv == ROWS && alone_rx() && E->h && !force;
    std::optional<Sets::Reading> reading;
    EvSet::P all_rows;
    double read_s = 0;   // the time of the sets
    bool shaped = sets;  // the shapes would only find events to read
    EvSet::P SY, SM;
    static std::atomic<u32> nth{0};  // tests: other budgets every time
    for (double b = force      ? 1e9
                    : rx_few() ? 1e-6 * (1 << nth++ % 10)
                    : few      ? 2e-3
                               : 5e-4;
         !w; b *= rx_few() ? 1.2 : 4) {
        if (turn && (gate.on ? gated(gate, from, o.top, T, b) : back(from, o.top, T, b * 5e9 * T))) {
            w = gate.on ? "+lists" : "+back";
            break;
        }
        say("lists");
        turn = true;
        if (drv != ROWS && b > 1e-3 && b < 1) {
            const int was = drv;
            rx_drive((u64)(b * 2e6));
            if (drv != was) {
                S = Rows();
                R = found;
                if (!total) {
                    w = "+no rows";
                    break;
                }
            }
            say("drive");
        }
        if (!R.empty() && (drv == ROWS || !gate.on || total <= 50000) && from_rows(S, R, from, o.top, T, b)) {
            w = drv == ROWS ? "+all rows" : "+rows";
            break;
        }
        if (!shaped && (now() - t0 > 3e-2 || shape_off() == 2) && q.rx && q.rx->fw) {
            shaped = true;
            if (!rx_shapes(SY, SM, 4e5, 2e6, .1))
                SY.reset();
            say("shapes");
        }
        if (SY && shape_newest(*SY, SM.get(), from, o.top, q.T, shape_off() == 2 ? 1e9 : std::max(3 * b, now() - t0))) {
            w = "+shapes";
            break;
        }
        if (sets) {
            const double t1 = now(), others = t1 - t0 - read_s, left = P.cost / q.T - others;
            if (rx_few() ? nth++ % 2 : left <= 0) {
                if (!reading) {
                    reading.emplace(E->open(s, found));
                    all_rows = EvSet::get(n);
                }
                const bool done = E->read(s, *reading, *all_rows, q.T, t1 + (rx_few() ? b : others - read_s));
                read_s += now() - t1;
                say("sets");
                if (done) {
                    newest_of(*all_rows, from, o.top);
                    w = "+all sets";
                    break;
                }
            }
            if (!rx_few())  // the next turn: two ways with four times this
                b = left > 0 ? std::min(b, std::max(b / 4, left / 8)) : others / 8;
        }
        T = q.T;
    }
    o.plan += w;
    if (!also.empty()) {
        o.top.insert(o.top.end(), also.begin(), also.end());
        std::sort(o.top.begin(), o.top.end(), std::greater<u64>());
        o.top.erase(std::unique(o.top.begin(), o.top.end()), o.top.end());
        if (o.top.size() > q.k)
            o.top.resize(q.k);
    }
}

// the rows of all matches are known: they drive the query
inline void Runner::complete() {
    found = merged(P.yes);
    total = 0;
    for (auto& x : found)
        total += x.second - x.first;
    drv = ROWS;
}

// no other condition than the expression
inline bool Runner::alone_rx() const {
    return q.f.k == Filt::ALL && q.none.empty() && q.re_implies;
}

}  // namespace ilogs_search
