// A query on all segments of an Index (run), its answer for Python (result, query), rankings by words (words), one
// string alone (text) and the terms of events (terms).
#pragma once
#include <climits>
#include <mutex>
#include "python/totals.hpp"
#include "query/regex/local.hpp"

namespace ilogs_search {

// The events that the rest of a query left out, those with line breaks: the expression is applied to their texts and
// what matches is added to o. It needs another automaton, which is only made when one of them can still get into the
// answer.
inline void Index::add_odd(size_t i, const Odd& odd, const Query& q, const std::shared_ptr<Regex>& re, Out& o) const {
    const Shard& s = *shards[i];
    Query w = q;
    w.f.dead = dead[i].get();  // (q leaves out all events of odd)
    if (w.own >= 0) {  // pieces of the expression for a text without line breaks: these events need not hold them
        w.all.erase(w.all.begin() + w.own);
        w.own = -1;
    }
    std::unique_ptr<Runner> runner;
    Runner::Th t;
    const auto matches = [&](u32 d) {
        if (!runner) {
            w.re = re;  // q has none when it is met by every other event
            const auto x = std::make_shared<Rx>(re->prog, s.h.C, true);
            x->check(RxLocalTest::tests(re, s.h.C));
            w.rx = x->ok ? x : nullptr;
            runner.reset(new Runner(s, *cols[i], w));
        }
        return runner->ok(d, -1, t);
    };
    const bool ranked = !q.rank.empty();
    const bool newest_only = !q.count && q.group.empty();
    // On a disk the texts are asked for together: for the newest 16 at a time, then twice as many
    size_t asked = odd.ev.size(), more = newest_only ? 16 : 1024;
    const auto ask = [&](size_t j) {
        Round r;
        asked = j + 1 - std::min(more, j + 1);
        more = std::min<size_t>(2 * more, 1024);
        for (const bool text : {false, true}) {
            for (size_t i = asked; i <= j; i++) {
                const u64 d = odd.ev[i], *const at = &s.doc_start[d];
                if (d < w.f.d0 || d >= w.f.d1)
                    continue;
                if (!text) {
                    r.add(at, 16);
                    w.f.ask(d);
                } else if (w.f.test(d) && !s.text.z && s.text.parts.size() == 1)
                    r.add(s.text.addr(*at), std::min((d + 1 < s.h.ndocs ? at[1] : s.h.n) - *at, Runner::LONG_READ));
            }
            r.send();
        }
    };
    for (size_t j = odd.ev.size(); j-- > 0;) {
        const u32 d = odd.ev[j];
        if (ranked) {
            add_ranked(cols[i]->c.at(q.rank).at(d), d, q.k, o, matches);
            continue;
        }
        if (newest_only && (!q.k || (o.top.size() >= q.k && d < o.top.back()))) {
            o.docs = -1;  // it may match too: the number is not known
            continue;
        }
        if (g_on_disk && j < asked)
            ask(j);
        if (!matches(d))
            continue;
        if (o.docs >= 0)
            o.docs++;
        if (!q.group.empty())
            o.groups[cols[i]->c.at(q.group).at(d) / q.per]++;
        if (!q.k)
            continue;
        o.top.insert(std::lower_bound(o.top.begin(), o.top.end(), (u64)d, std::greater<u64>()), d);
        if (o.top.size() > q.k)
            o.top.resize(q.k);
    }
}

// adds event d to the k with the highest scores, when it is one of them and matches
template <class F> inline void Index::add_ranked(u64 score, u32 d, size_t k, Out& o, F matches) {
    size_t p = o.top.size();
    while (p && std::make_pair(o.score[p - 1], o.top[p - 1]) < std::make_pair(score, (u64)d))
        p--;
    if (p >= k || !matches(d))
        return;
    o.top.insert(o.top.begin() + p, d);
    o.score.insert(o.score.begin() + p, score);
    if (o.top.size() > k) {
        o.top.pop_back();
        o.score.pop_back();
    }
}

// Events of segment i have no value of the number field that the query ranks or groups by, and another segment has the
// field: they are left out. Of a field of names they have the name "" (unnamed).
inline bool Index::lacks_field(size_t i, const Ask& a) const {
    return (!a.rank.empty() && !cols[i]->c.count(a.rank) && elsewhere(a.rank)) ||
           (!a.group.empty() && !cols[i]->c.count(a.group) && elsewhere(a.group) && !unnamed(i, a.group));
}

// The expression of the query for segment i: its automaton (q.rx), or nothing when every event matches, or one
// string (piece) when it is a plain string. no: the events with line breaks, which add_odd tests one by one.
inline void Index::regex_for_segment(size_t i, const Compiled& c, Query& q, std::shared_ptr<Odd>& no, Strs& piece,
                                     SegmentAnswer& r) const {
    const Shard& s = *shards[i];
    const auto& re = c.regex;
    if (!c.fuzzy)
        no = odd_of(i, false);
    if (no && no->many)
        no = nullptr;
    auto x = std::make_shared<Rx>(re->prog, s.h.C, !no);
    x->check(RxLocalTest::tests(re, s.h.C));
    if (x->ok && x->pairs) {
        auto y = no ? odd_of(i, true) : nullptr;
        if (y && !y->many)
            no = y;
        else
            x->pairs = false;
    }
    if (x->ok) {
        q.rx = x;
        if (no)
            q.f.dead = no->d.get();
        if (x->one && !count2(s, (const u8*)"\xff\xff", 2) && !count2(s, (const u8*)"\xff\xfa", 2))
            x->any = true;  // no event is empty
        if (x->any) {
            q.re = nullptr;
            q.rx = nullptr;
        }
    } else
        no = nullptr;
    std::string one;
    if (q.rx && !x->never && Rx::plain(x->T, one)) {
        RxTree y;
        y.open(re->prog, s.h.C, true);
        if (Rx::plain(y, one)) {
            q.re = nullptr;
            q.rx = nullptr;
            no = nullptr;
            q.f.dead = dead[i].get();
            piece = {one};
        }
    }
    if (q.rx || !piece.empty()) {
        r.seg.push_back({&s, q.rx, no ? &no->ev : nullptr, piece.empty() ? "" : piece[0]});
        r.hold.push_back(no);
    }
}

// The strings of the query for segment i, in every spelling when case is ignored, and the strings that every match of
// the expression holds (piece). False: a string has no spelling in the segment, so no event matches.
inline bool Index::strings_for_segment(size_t i, const Ask& a, const Compiled& c, Query& q, Strs& piece) const {
    const Shard& s = *shards[i];
    const auto& re = c.regex;
    bool never = false;
    const auto spellings = [&](const std::string& x, Strs& v) {
        if (!case_by_eights(s, cols[i]->typos.get(), x, v, q.rows.get()) &&
            !case_variants(s, x, 200000, v, q.rows.get()))
            throw std::runtime_error("too many spellings when case is ignored: use a longer string");
    };
    if (a.icase && !q.none.empty()) {
        Strs v;
        for (auto& x : q.none)
            spellings(x, v);
        q.none = std::move(v);  // empty: no event is left out
    }
    if (!(re && !q.re && a.implied))
        for (auto& group : a.all) {
            if (!q.rows && (a.icase || group.size() > 1))
                q.rows = std::make_shared<RowsOf>();
            if (!a.icase) {
                q.all.push_back(group);
                continue;
            }
            Strs v;
            for (auto& x : group)
                spellings(x, v);
            if (v.empty())
                never = true;
            q.all.push_back(v);
        }
    if (q.rx && !q.rx->never && !q.rx->one)
        rx_pieces(s, q.rx->T, piece);
    else if (q.re && !q.rx && !re->prog.empty())
        try {
            RxTree y;
            y.open(re->prog, s.h.C, true);
            rx_pieces(s, y, piece);
        } catch (const std::length_error&) {
            piece.clear();
        }
    if (!piece.empty()) {
        q.own = (int)q.all.size();
        q.all.push_back(piece);
    }
    return !never;
}

// Strings that every match of an expression holds, in whatever segment: for each of its alternatives (ways) the
// stretches of at least `least` places that allow one byte each, a letter in both cases counting as one (the strings
// have a-z for them, as the pieces of the segments do). exact: the same as they stand, so cut at letters in both cases;
// a way may have none. No way: nothing can match. False: an alternative has none, or the expression is too large.
static inline bool rx_literals(const std::string& prog, size_t least, std::vector<Strs>& ways,
                               std::vector<Strs>& exact) {
    u64 C[257];
    for (int c = 0; c <= 256; c++)
        C[c] = c;  // every byte occurs: nothing of the expression is dropped for a segment that lacks it
    std::vector<RxChain> all;
    try {
        RxTree T;
        T.open(prog, C, true);
        all = RxChains{T, 128, true, true}.all();
    } catch (const std::exception&) {
        return false;
    }
    if (all.size() > 256)
        return false;
    const auto end = [&](std::string& x, Strs& to) {
        if (x.size() >= least)
            to.push_back(x);
        x.clear();
    };
    for (auto& ch : all) {
        Strs v, w;
        bool never = false;  // a place where no byte can be
        for (auto& r : ch.r) {
            std::string cur, same;
            for (size_t i = 0; i <= r.s.size(); i++) {
                int b = -1;           // the one byte of the place, or -1
                int n = 0, last = 0;  // how many bytes the place allows, and one of them
                if (i < r.s.size())
                    for (int c = 0; c < 256; c++)
                        if (r.s[i].has((u8)c)) {
                            n++, last = c;
                            if (c == 0xFA && r.s[i].has(0xFF))
                                continue;  // both: the end of an event
                            const int f = c == 0xFA ? -2 : Pieces::fold((u8)c);
                            if (b == -1)
                                b = f;
                            else if (b != f)
                                b = -2;
                        }
                never |= b == -1 && i < r.s.size();
                if (b >= 0)
                    cur += (char)b;
                else
                    end(cur, v);
                if (n == 1)
                    same += (char)last;
                else
                    end(same, w);
            }
        }
        if (never)
            continue;
        if (v.empty())
            return false;
        ways.push_back(std::move(v));
        exact.push_back(std::move(w));
    }
    return true;
}

// needed: gets the strings of the expression
static inline void sieve(const Ask& a, const Where* where, Sieved& x, Needed* needed = nullptr) {
    if (where)
        where->needed(x.values);
    if (!(a.regex && a.implied))
        for (auto& clause : a.all)
            x.add(clause, a.icase);
    if (!a.fuzzy.empty())
        x.add_typos(a.fuzzy, a.typos);
    std::vector<Strs> ways, exact;
    if (a.regex && !a.prog.empty() && rx_literals(a.prog, Pieces::SMALL, ways, exact)) {
        x.add_ways(ways);
        if (needed)
            needed->set(exact);
    }
}

// What all segments share of a query: the compiled expression and string with typos, and the pieces of its strings
// for the bits of the segments. The strings that search.py took from an expression are left out: strings_for_segment
// drops them where the expression turns out to match every event.
inline void Index::compile(const Ask& a, Compiled& c) const {
    if (!a.fuzzy.empty())
        c.fuzzy = std::make_shared<Fuzzy>(a.fuzzy, a.typos);
    if (a.regex) {
        c.regex = std::make_shared<Regex>(a.re, a.icase, a.prog);
        c.regex->most = switches().regex_most;
        if (!c.regex->most) {
            c.regex->most = 10000000000;
            for (const Shard* s : shards)
                c.regex->most += 20 * s->h.n;
        }
    }
    c.sift.open(parts, shards.size(), [&](Sieved& x) { sieve(a, a.filt ? &a.filt->where : nullptr, x, &c.needed); });
}

// Segment i alone: its newest k (or best k; those with a value below `least` may be left out), numbers and what shown()
// needs, with T threads.
inline void Index::search_segment(size_t i, Ask& a, const Compiled& c, int T, size_t k, SegmentAnswer& r,
                                  u64 least) const {
    const Shard& s = *shards[i];
    if (!a.rank.empty() && (!cols[i]->c.count(a.rank) || !cols[i]->c.at(a.rank).values.empty()))
        throw std::runtime_error("no number field " + a.rank);
    const bool one_group = unnamed(i, a.group);  // all its events are in the group ""
    if (!a.group.empty() && !one_group && !cols[i]->c.count(a.group))
        throw std::runtime_error("no field " + a.group);
    // nothing of the segment can match: no event passes the filter, or a string is not in its text
    const bool none = a.filt && (*a.filt)[i].d1 <= (*a.filt)[i].d0;
    if (none || c.sift.refuses(i) || c.needed.missing_in(s)) {
        r.out.docs = 0;
        r.out.plan = none ? "empty" : "no match";
        r.done = true;
        return;
    }
    Query q;
    q.none = a.none;
    q.re = c.regex;
    q.fz = c.fuzzy;
    q.re_implies = a.implied;
    if (a.filt)
        q.f = std::move((*a.filt)[i]);
    else
        q.f.finish(s.h.ndocs);
    q.f.dead = dead[i].get();
    q.k = k;
    q.least = least;
    q.count = a.count || one_group;
    if (!one_group)
        q.group = a.group;
    // a step is for numbers: names are codes here, and a step of codes would give their events to other names
    q.per = q.group.empty() || cols[i]->c.at(q.group).values.empty() ? a.per : 1;
    q.rank = a.rank;
    q.every = a.every;
    q.probe = shards.size() > 1;
    q.T = std::max(1, T);
    std::shared_ptr<Odd> no;
    Strs piece;
    if (c.regex && !c.regex->prog.empty())
        regex_for_segment(i, c, q, no, piece, r);
    Out& o = r.out;
    if (!strings_for_segment(i, a, c, q, piece))
        o.docs = 0;
    else {
        if (c.fuzzy)
            run_typos(s, *cols[i], q, grams[i].get(), sets[i].get(), o);
        else
            Looks{s, *cols[i], q, grams[i].get(), sets[i].get()}.run(o);
        if (no)
            add_odd(i, *no, q, c.regex, o);
    }
    q.f.dead = dead[i].get();  // the filter is kept: a later query must not miss the events of `no`
    if (a.filt)
        (*a.filt)[i] = std::move(q.f);
    r.done = true;
}

// Segments are searched many at once for counts and groups, each with threads by its share of their text, the largest
// first: else the last one keeps the others waiting. One that has more than a quarter of all text gets all threads,
// after the others, unless there are two such. Not for an expression: its plan gets steps for its threads, and one slow
// segment would keep a single one busy. The newest events are looked for one segment after the other, as the first ones
// mostly hold enough.
inline void Index::search_small_segments(Ask& a, const Compiled& c, std::vector<SegmentAnswer>& got) const {
    const bool any_size = switches().small;  // tests: segments of any size
    if (a.T < 2 || (c.regex && !any_size))
        return;
    u64 n = 0;
    for (auto* s : shards)
        n += s->h.n;
    std::vector<size_t> v, large;
    for (size_t i = shards.size(); i-- > 0;)
        if (a.has(i) && !lacks_field(i, a))
            (any_size || shards[i]->h.n <= n / 4 ? v : large).push_back(i);
    if (large.size() > 1)
        v.insert(v.end(), large.begin(), large.end());
    if (v.size() < 2)
        return;
    std::stable_sort(v.begin(), v.end(), [&](size_t x, size_t y) { return shards[x]->h.n > shards[y]->h.n; });
    n = 0;
    for (size_t i : v)
        n += shards[i]->h.n;
    const auto each = [&](size_t i) { return std::max(1, (int)((double)a.T * shards[i]->h.n / std::max<u64>(n, 1))); };
    int most = a.T;  // segments at a time, so that all together have a.T threads
    for (size_t i : v)
        most -= each(i) - 1;
    c.sift.ask_all();
    parallel_for(std::max(1, most), v.size(), 1,
                 [&](size_t j, size_t, int) { search_segment(v[j], a, c, each(v[j]), a.k, got[v[j]]); });
}

// No event that passes the filter has a higher value of the rank field; -1: none passes
inline long long Index::highest(const Peaks& p, const Filt& f, const Col& rank) {
    const long long all = p.list(0, rank).most();
    long long x = -1;
    switch (f.k) {
    case Filt::AND:
        x = all;
        for (auto& y : f.sub)
            x = std::min(x, highest(p, y, rank));
        return x;
    case Filt::OR:
        for (auto& y : f.sub)
            x = std::max(x, highest(p, y, rank));
        return x;
    case Filt::SET:
        if (!f.col->peaks)
            return f.codes.empty() ? -1 : all;
        for (u32 v : f.codes)
            x = std::max(x, p.list(f.col->peaks + v, rank).most());
        return x;
    case Filt::RANGE:
        return f.lo > f.hi ? -1 : f.col == &rank ? (long long)std::min<u64>(all, f.hi) : all;
    default:
        return all;
    }
}

// The segments that can hold an event for this ranking, from the highest value possible on. Kept with the filter, so a
// ranking only looks at the first of them, however many there are
inline std::unique_ptr<RankOrder> Index::rank_order(const Ask& a) const {
    auto o = orders.take(a.filt && a.key.empty() ? "" : a.rank + '\n' + a.key);
    if (o)
        return o;
    o.reset(new RankOrder());
    for (size_t i = 0; i < shards.size(); i++) {
        o->bytes += shards[i]->h.n;
        if (lacks_field(i, a))
            continue;
        const auto c = cols[i]->c.find(a.rank);
        if (c == cols[i]->c.end() || !c->second.values.empty())
            throw std::runtime_error("no number field " + a.rank);
        const Peaks& p = *cols[i]->peaks;
        const Filt* f = a.filt ? &(*a.filt)[i] : nullptr;
        if (f && f->d1 <= f->d0)
            continue;
        if (!p.list(0, c->second).p) {
            o->at.push_back({~0ULL, (u32)i});
            continue;
        }
        const long long most = f ? highest(p, *f, c->second) : p.list(0, c->second).most();
        if (most >= 0)
            o->at.push_back({(u64)most, (u32)i});
    }
    std::sort(o->at.rbegin(), o->at.rend());
    return o;
}

// The best events of segment i that pass the filter, for a query without other conditions, from the stored best of a
// value that the filter asks for. Returned is the highest value that another event of the segment can still have; -1:
// none of use is left
inline long long Index::from_peaks(size_t i, const Ask& a, u64 least, Out& o) const {
    const Col& rank = cols[i]->c.at(a.rank);
    const Peaks& p = *cols[i]->peaks;
    const Filt* const f = a.filt ? &(*a.filt)[i] : nullptr;
    Peaks::List l = p.list(0, rank);
    if (!l.p)
        return LLONG_MAX;
    const auto one = [&](const Filt& x) {  // the clause with the lowest values has the fewest events to pass over
        if (x.k != Filt::SET || !x.col->peaks || x.codes.size() != 1)
            return;
        const Peaks::List y = p.list(x.col->peaks + x.codes[0], rank);
        if (y.p && (y.all || (!l.all && y.p[y.n - 1] < l.p[l.n - 1])))
            l = y;
    };
    if (f) {
        one(*f);
        if (f->k == Filt::AND)
            for (auto& x : f->sub)
                one(x);
    }
    const Dead* const gone = dead[i].get();
    o.plan = "peaks";
    for (u64 j = 0; j < l.n; j++) {
        const u64 v = l.p[j] >> 32, d = (u32)l.p[j];
        if (v < least)
            return -1;
        if ((gone && gone->has(d)) || (f && (d < f->d0 || d >= f->d1 || !f->test(d))))
            continue;
        o.top.push_back(d);
        o.score.push_back(v);
        if (o.top.size() == a.k)
            return -1;
    }
    return l.all ? -1 : (long long)(l.p[l.n - 1] >> 32);
}

// The best events of all segments, in the order of the highest value that each can hold (rank_order): once the k-th
// best so far is better than that, all other segments are ruled out. A filter alone is mostly answered by the stored
// best events of the segments (from_peaks). A segment that is searched only has to look for events that beat the k-th
// best; with equal values the newer event wins. Small segments (see above) are searched many at once, after the first.
inline void Index::search_ranked(Ask& a, const Compiled& c, Answer& ans) const {
    ans.docs = -1;
    if (!a.k)
        return;
    std::unique_ptr<RankOrder> order = rank_order(a);
    std::vector<std::pair<u64, u32>> all;  // of a share
    if (a.share)
        std::copy_if(order->at.begin(), order->at.end(), std::back_inserter(all),
                     [&](auto& x) { return a.share->has(x.second); });
    const auto& ordered = a.share ? all : order->at;
    typedef std::pair<u64, std::pair<size_t, u64>> P;  // value, segment, event: the best k so far, the best first
    std::vector<P> best;
    std::mutex mu;
    // the lowest value with which an event of a segment gets into the best k; false: none of its events can
    const auto wins = [&](const std::pair<u64, u32>& x, u64& least) {
        least = a.least;
        if (best.size() == a.k)
            least = std::max(least, best.back().first + (best.back().second.first > x.second));
        return x.first >= least;
    };
    const auto add = [&](size_t i, const Out& o) {
        const size_t old = best.size();
        for (size_t j = 0; j < o.top.size(); j++)
            best.push_back({o.score[j], {i, o.top[j]}});
        std::inplace_merge(best.begin(), best.begin() + old, best.end(), std::greater<P>());
        if (best.size() > a.k)
            best.resize(a.k);
        ans.plan += (ans.plan.empty() ? "" : ";") + o.plan;
    };
    const auto search = [&](const std::pair<u64, u32>& x, int T) {
        const size_t i = x.second;
        u64 least;
        {
            std::lock_guard<std::mutex> l(mu);
            if (!wins(x, least))
                return;
            if (a.share && a.share->leaves(i))
                return;
        }
        SegmentAnswer r;
        search_segment(i, a, c, T, a.k, r, least);
        std::lock_guard<std::mutex> l(mu);
        // those that its stored best gave are found again
        best.erase(std::remove_if(best.begin(), best.end(), [&](const P& y) { return y.second.first == i; }),
                   best.end());
        add(i, r.out);
        ans.seg.insert(ans.seg.end(), r.seg.begin(), r.seg.end());
        ans.hold.insert(ans.hold.end(), r.hold.begin(), r.hold.end());
    };
    std::vector<std::pair<u64, u32>> left;
    const bool fields_only = a.all.empty() && a.none.empty() && !a.regex && a.fuzzy.empty();
    if (!fields_only)
        left = ordered;
    else
        for (auto& x : ordered) {
            u64 least;
            if (!wins(x, least))
                break;
            Out o;
            const long long more = from_peaks(x.second, a, least, o);
            add(x.second, o);
            if (more >= 0)
                left.push_back({std::min<u64>(x.first, more), x.second});
        }
    // first the segment where most events pass the filter: it finds k good ones soonest
    if (left.size() > 1 && a.filt) {
        const auto pass = [&](const std::pair<u64, u32>& x) {
            return (*a.filt)[x.second].est * shards[x.second]->h.ndocs;
        };
        size_t most = 0;
        for (size_t j = 1; j < left.size(); j++)
            if (pass(left[j]) > pass(left[most]))
                most = j;
        std::rotate(left.begin(), left.begin() + most, left.begin() + most + 1);
    }
    const bool any_size = switches().small;
    std::vector<std::pair<u64, u32>> small;
    for (size_t j = 0; j < left.size(); j++)
        if (j && a.T > 1 && !(c.regex && !any_size) && (any_size || shards[left[j].second]->h.n <= order->bytes / 4))
            small.push_back(left[j]);
        else
            search(left[j], a.T);
    u64 least;
    small.erase(std::remove_if(small.begin(), small.end(), [&](auto& x) { return !wins(x, least); }), small.end());
    if (small.size() > 1)
        c.sift.ask_all();
    const int each = small.empty() ? 1 : std::max(1, a.T / (int)small.size());
    parallel_for(a.T, small.size(), 1, [&](size_t j, size_t, int) { search(small[j], each); });
    if (a.share && !a.share->left.empty())  // who searches a piece that is left finds its stored best events too
        best.erase(
            std::remove_if(best.begin(), best.end(), [&](const P& x) { return a.share->was_left(x.second.first); }),
            best.end());
    for (auto& x : best) {
        ans.sc.push_back(x.first);
        ans.top.push_back(doc_base[x.second.first] + x.second.second);
    }
    orders.give(a.filt && a.key.empty() ? "" : a.rank + '\n' + a.key, std::move(order));
}

// adds the groups of segment i to those of the answer. Values are numbers (gn) or strings (gv), which several segments
// may share; an index with one segment hands over its codes as they are (ans.one), the names are looked up later.
inline void Index::merge_groups(size_t i, const Ask& a, Out& o, Answer& ans,
                                std::unordered_map<std::string_view, size_t>& place) const {
    if (unnamed(i, a.group)) {
        const auto [x, fresh] = place.emplace("", ans.gv.size());
        if (!fresh)
            ans.gv[x->second].second += o.docs;
        else if (o.docs > 0)
            ans.gv.push_back({"", o.docs});
        else
            place.erase(x);
        return;
    }
    const Col& c = cols[i]->c.at(a.group);
    if (shards.size() == 1 && c.values.size() < 1000000) {
        ans.col = &c;
        ans.one = std::move(o.groups);
        return;
    }
    for (auto& [code, count] : o.groups) {
        if (c.values.empty()) {
            ans.gn[code * a.per] += count;
            continue;
        }
        const std::string_view v = c.values[code];
        if (shards.size() > 1) {
            const auto [x, fresh] = place.emplace(v, ans.gv.size());
            if (!fresh) {
                ans.gv[x->second].second += count;
                continue;
            }
        }
        ans.gv.push_back({v, count});
    }
}

// the events for a query, newest first; without the GIL
inline void Index::run(Ask& a, Answer& ans) const {
    g_disk.tick();
    const size_t k = a.k;
    const bool newest_only = !a.count && a.group.empty();
    Compiled c;
    compile(a, c);
    if (c.regex)
        ans.re = c.regex;
    if (!a.rank.empty()) {
        search_ranked(a, c, ans);
        if (c.regex)
            ans.gave_up = c.regex->gave_up;
        return;
    }
    std::vector<SegmentAnswer> got(shards.size());
    if (a.count || !a.group.empty())
        search_small_segments(a, c, got);
    auto& top = ans.top;
    std::unordered_map<std::string_view, size_t> group_place;
    for (size_t i = shards.size(); i-- > 0;) {
        if (!a.has(i) || lacks_field(i, a) || (a.share && a.share->leaves(i)))
            continue;
        SegmentAnswer& r = got[i];
        if (!r.done)
            search_segment(i, a, c, a.T, k - std::min(k, top.size()), r);
        Out& o = r.out;
        ans.seg.insert(ans.seg.end(), r.seg.begin(), r.seg.end());
        ans.hold.insert(ans.hold.end(), r.hold.begin(), r.hold.end());
        ans.plan += (ans.plan.empty() ? "" : ";") + o.plan;
        if (o.top.size() + top.size() > k)
            o.top.resize(k - top.size());
        for (u64 x : o.top)
            top.push_back(doc_base[i] + x);
        ans.docs = ans.docs < 0 || o.docs < 0 ? -1 : ans.docs + o.docs;
        if (!a.group.empty())
            merge_groups(i, a, o, ans, group_place);
        if (newest_only && top.size() >= k) {
            if (i)
                ans.docs = -1;  // older segments were not searched
            break;
        }
    }
    if (c.regex)
        ans.gave_up = c.regex->gave_up;
}

// All events of a query in ascending order, or the oldest `limit` of them (0: all). Every segment gives its whole set
// by the plan of a count (Query::every), the oldest segment first, so a limit can end the search early.
inline void Index::every(Ask& a, size_t limit, std::vector<u64>& out, u64& gave_up) const {
    g_disk.tick();
    Compiled c;
    compile(a, c);
    a.count = true;
    a.every = true;
    for (size_t i = 0; i < shards.size(); i++) {
        SegmentAnswer r;
        search_segment(i, a, c, a.T, shards[i]->h.ndocs, r);
        std::vector<u64>& top = r.out.top;  // newest first
        if (!std::is_sorted(top.begin(), top.end(), std::greater<u64>()))
            std::sort(top.begin(), top.end(), std::greater<u64>());
        for (size_t j = top.size(); j-- > 0;)
            out.push_back(doc_base[i] + top[j]);
        if (limit && out.size() >= limit) {
            out.resize(limit);
            break;
        }
    }
    if (c.regex)
        gave_up = c.regex->gave_up;
}

// (event numbers as an array, events that an expression could not decide): see Search.all_events and Search.oldest
inline py::tuple Index::query_events(const std::vector<Strs>& all, const Strs& none, const py::object& regex,
                                     bool icase, bool implied, const py::object& filt, int T, const std::string& fuzzy,
                                     int typos, const std::string& prog, size_t limit) const {
    Ask a;
    a.all = all;
    a.none = none;
    if (!regex.is_none()) {
        a.regex = true;
        a.re = py::cast<std::string>(regex);
    }
    a.icase = icase;
    a.implied = implied;
    a.filt = filts(filt, "");
    a.T = T;
    a.fuzzy = fuzzy;
    a.typos = typos;
    a.prog = prog;
    std::vector<u64> out;
    u64 gave_up = 0;
    {
        py::gil_scoped_release g;
        every(a, limit, out, gave_up);
    }
    if (a.filt)
        filters.give(a.key, std::move(a.filt));
    return py::make_tuple(py::array_t<u64>(out.size(), out.data()), gave_up);
}

inline py::dict Index::result(Ask& a, Answer& x) const {
    if (a.filt)
        filters.give(a.key, std::move(a.filt));
    py::dict r;
    r["scores"] = x.sc;
    r["events"] = x.docs;
    r["top"] = x.top;
    r["plan"] = x.plan;
    r["regex_gave_up"] = x.gave_up;
    if (!a.group.empty()) {
        py::dict g;
        if (x.col) {
            const std::vector<PyObject*>* nm = x.col->values.empty() ? nullptr : &names(*x.col);
            for (auto& [v, n] : x.one) {
                const py::object c = py::reinterpret_steal<py::object>(PyLong_FromUnsignedLongLong(n)),
                                 k = nm ? py::reinterpret_borrow<py::object>((*nm)[v])
                                        : py::reinterpret_steal<py::object>(PyLong_FromUnsignedLongLong(v * a.per));
                if (PyDict_SetItem(g.ptr(), k.ptr(), c.ptr()))
                    throw py::error_already_set();
            }
        }
        for (auto& [v, n] : x.gv)
            g[py::reinterpret_steal<py::object>(PyUnicode_DecodeUTF8(v.data(), (Py_ssize_t)v.size(), "replace"))] = n;
        for (auto& [v, n] : x.gn)
            g[py::int_(v)] = n;
        r["groups"] = g;
    }
    return r;
}

inline py::dict Index::query(const std::vector<Strs>& all, const Strs& none, const py::object& regex, bool icase,
                             bool implied, const py::object& filt, size_t k, bool count, const std::string& group,
                             u64 per, int T, const std::string& rank, const std::string& fuzzy, int typos,
                             const std::string& prog, u64 least, Share* share) const {
    Ask a;
    a.share = share;
    a.all = all;
    a.none = none;
    if (!regex.is_none()) {
        a.regex = true;
        a.re = py::cast<std::string>(regex);
    }
    a.icase = icase;
    a.implied = implied;
    a.k = k;
    a.count = count;
    a.group = group;
    a.per = per;
    a.T = T;
    a.rank = rank;
    a.least = least;
    a.fuzzy = fuzzy;
    a.typos = typos;
    a.prog = prog;
    ask_listed(a);
    Answer x;
    TablePlan plan;
    if (!plan_tables(a, filt, plan) || k)
        a.filt = filts(filt, "", share);
    {
        py::gil_scoped_release g;
        if (plan.on)
            run_tables(a, plan, x);
        else
            run(a, x);
    }
    return result(a, x);
}

// The words of a ranking in the segments whose ranks.bin is there (index/ranks.hpp)
struct RankedWords {
    const std::vector<RankPart>& parts;
    std::vector<Ranks::List> lists;  // per part, per word
    size_t words = 0;
    std::vector<u8> known;  // per segment: all its numbers are here
    std::vector<u64> has;   // per segment: the words with events there, a bit for each of the first 64
    // low: words in lower case, and pairs; use: the segments
    RankedWords(const std::vector<RankPart>& parts, const Strs& low, const std::vector<size_t>& use, size_t segments)
        : parts(parts), words(low.size()), known(segments, 0), has(segments, 0) {
        std::vector<u64> hash;
        for (auto& x : low)
            hash.push_back(whash((const u8*)x.data(), (u32)x.size()));
        lists.reserve(parts.size() * words);
        for (int step = 0; step < 2; step++)
            for (auto& p : parts)
                for (u64 h : hash)
                    p.words->ahead(h, step);
        for (auto& p : parts)
            for (u64 h : hash)
                lists.push_back(p.words->find(h));
        size_t p = 0;
        for (size_t i : use) {
            while (p < parts.size() && parts[p].end() <= i)
                p++;
            known[i] = p < parts.size() && parts[p].first <= i;
        }
    }
    // f(word, segment, Ranked) for the known segments
    template <class F> void each(F f) const {
        for (size_t p = 0; p < parts.size(); p++)
            for (size_t x = 0; x < words; x++) {
                Ranks::List l = lists[p * words + x];
                Ranked y;
                while (l.next(y))
                    if (known[parts[p].first + y.segment])
                        f(x, parts[p].first + y.segment, y);
            }
    }
    // adds the numbers of events; a segment with a pair that is not stored is not known then
    void count(std::vector<double>& df) {
        each([&](size_t, size_t i, const Ranked& y) {
            if (!y.events)
                known[i] = 0;
        });
        each([&](size_t x, size_t i, const Ranked& y) {
            df[x] += y.events;
            has[i] |= 1ULL << std::min<size_t>(x, 63);
        });
    }
    // The known segments with the highest score that an event can have there. g: what a factor of 1 is worth per word
    void bounds(const std::vector<float>& g, std::vector<Ranker::Later>& out) const {
        std::vector<Ranks::List> l(words);
        std::vector<Ranked> at(words);
        for (size_t p = 0; p < parts.size(); p++) {
            u32 next = ~0u;  // the first segment that a word is at
            for (size_t x = 0; x < words; x++) {
                l[x] = lists[p * words + x];
                if (g[x] <= 0 || !l[x].next(at[x]))
                    at[x].segment = ~0u;
                next = std::min(next, at[x].segment);
            }
            while (next != ~0u) {
                const u32 i = next;
                next = ~0u;
                float all = 0;
                __m512 v[4] = {};
                for (size_t x = 0; x < words; x++) {
                    Ranked& y = at[x];
                    if (y.segment == i) {
                        if (y.parts) {
                            const __m512i f = _mm512_maskz_expandloadu_epi8(y.parts, y.each);
                            const __m512 w = _mm512_set1_ps(g[x]);
                            const auto add = [&](__m512& to, __m128i b) {
                                to = _mm512_fmadd_ps(w, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(b)), to);
                            };
                            add(v[0], _mm512_castsi512_si128(f));
                            add(v[1], _mm512_extracti32x4_epi32(f, 1));
                            add(v[2], _mm512_extracti32x4_epi32(f, 2));
                            add(v[3], _mm512_extracti32x4_epi32(f, 3));
                        } else
                            all += g[x] * y.most;
                        if (!l[x].next(y))
                            y.segment = ~0u;
                    }
                    next = std::min(next, y.segment);
                }
                all += _mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(v[0], v[1]), _mm512_max_ps(v[2], v[3])));
                if (known[parts[p].first + i])
                    out.push_back({all, (u32)(parts[p].first + i)});
            }
        }
    }
};

// the words and pairs that say most about some events: (string, is a pair, share of the events with it). See
// Search.terms
inline std::vector<std::tuple<py::bytes, bool, double>> Index::terms(const std::vector<u64>& ev, size_t most) const {
    std::vector<std::tuple<double, std::string_view, bool, double>> v;
    Terms t;
    std::vector<std::tuple<py::bytes, bool, double>> o;
    {
        py::gil_scoped_release g;
        u64 N = 0;
        for (auto* s : shards)
            N += s->h.ndocs;
        for (u64 d : ev) {
            if (d >= N)
                throw std::runtime_error("no such event");
            size_t i = shards.size() - 1;
            while (doc_base[i] > d)
                i--;
            Query q;
            Runner r(*shards[i], *cols[i], q);
            Runner::Th th;
            u64 n;
            const u8* p = r.text(d - doc_base[i], n, th);
            hint_pages(p, n);
            t.event(p, n);
        }
        t.keep(600);
        std::vector<const Term*> w;
        Strs low;
        for (auto& x : t.v)
            if (ev.size() <= 2 || x.own >= 2) {
                w.push_back(&x);
                low.push_back(std::string(x.x));
                if (!x.two)
                    Ranker::lower(low.back());
            }
        // Events with each, from the lists of all segments at once where these are there (ranks.hpp). Of a pair they
        // are the least number that counts here, as the string may also be a part of longer words
        std::vector<double> n(w.size(), 0);
        std::vector<u8> many(w.size(), 0);  // a pair in more events than count
        std::vector<size_t> use, rest;      // all segments; those without such lists
        for (size_t i = 0; i < shards.size(); i++)
            use.push_back(i);
        static const std::vector<RankPart> no_parts;
        const RankedWords table(shards.size() > 1 ? ranks : no_parts, low, use, shards.size());
        table.each([&](size_t x, size_t, const Ranked& y) {
            n[x] += y.events;
            many[x] |= !y.events;
        });
        for (size_t i : use)
            if (!table.known[i])
                rest.push_back(i);
        // which segments can have x, by their bits; not asked for the only segment, which has the events of `ev`
        const auto sifter = [&](const std::string& x) {
            Sifter f;
            f.open(parts, shards.size(), [&](Sieved& y) { y.add({x}, true); });
            return f;
        };
        const auto worth = [&](const Term* x, double n) {
            return std::log((double)N / n) * x->tf / ev.size();
        };
        const auto put = [&](const Term* x, double n) {
            if (n > x->own && (x->two ? n < MAXP : n < N / 50.))
                v.push_back({worth(x, n), x->x, x->two, (double)x->own / ev.size()});
        };
        std::vector<std::pair<double, size_t>> pairs;  // the most that each can be worth
        size_t ahead = 0;
        for (size_t at = 0; at < w.size(); at++) {
            const Term* const x = w[at];
            if (rest.size() > 2 && at == ahead) {  // of the next 16 words
                Strs next;
                for (; ahead < w.size() && next.size() < 16; ahead++)
                    if (!w[ahead]->two)
                        next.push_back(low[ahead]);
                Ranker::read_ahead(lists, next, rest);
            }
            if (x->two) {
                if (!many[at] && n[at] < MAXP)
                    pairs.push_back({worth(x, std::max(1., n[at])), at});
                continue;
            }
            const std::string& y = low[at];
            size_t left = 0;
            std::vector<bool> no(rest.empty() ? 0 : shards.size());
            for (size_t i : rest) {
                if (const WdWord* e = lists[i]->find(y))
                    n[at] += e->df;
                else if (const u8* f = lists[i]->find_rare(y))
                    n[at] += *f;
                else {
                    no[i] = true;
                    left++;
                    if (!lists[i]->h || y.size() > 64)
                        left += x->own;
                }
            }
            if (left && n[at] + left <= x->own)
                continue;
            const Sifter can = left ? sifter(y) : Sifter();
            for (size_t k = rest.size(); k-- > 0;)  // the last first, as Sifter::several asks those before too
                if (const size_t i = rest[k]; no[i] && !can.refuses(i)) {
                    Query q;
                    Runner r(*shards[i], *cols[i], q);
                    Word z;
                    z.text = y;
                    n[at] += Ranker(r, *lists[i], {z}).w[0].df;
                }  // not stored: in one event at most
            put(x, n[at]);
        }
        // The pairs are counted in the text indexes, 16 at a time, those that can be worth most first, until no other
        // one can be among the `most` best
        std::sort(pairs.rbegin(), pairs.rend());
        std::vector<double> best;
        for (size_t a = 0; a < pairs.size() && most;) {
            best.clear();
            for (auto& x : v)
                best.push_back(std::get<0>(x));
            double least = -1;
            if (best.size() >= most) {
                std::nth_element(best.begin(), best.begin() + (most - 1), best.end(), std::greater<double>());
                least = best[most - 1] * (1 - 1e-9);
            }
            std::vector<const Term*> now;
            std::vector<Sifter> can;
            for (; a < pairs.size() && now.size() < 16 && pairs[a].first >= least; a++) {
                now.push_back(w[pairs[a].second]);
                can.push_back(sifter(low[pairs[a].second]));
            }
            if (now.empty())
                break;
            std::vector<u64> all(now.size(), 0), found;
            std::vector<BQ> here;
            std::vector<size_t> which;
            std::vector<Task> small;  // those of small segments: together, as each waits for the memory
            for (size_t i = shards.size(); i-- > 0;) {  // the last first, as above
                here.clear();
                which.clear();
                for (size_t y = 0; y < now.size(); y++)
                    if (all[y] < MAXP && !can[y].refuses(i)) {
                        here.push_back({(const u8*)now[y]->x.data(), (uint32_t)now[y]->x.size()});
                        which.push_back(y);
                    }
                if (!shards[i]->tables.q8) {
                    for (size_t y = 0; y < here.size(); y++)
                        small.push_back(Task{shards[i], here[y].q, here[y].m, false, 0, 0, which[y]});
                    continue;
                }
                found.assign(here.size(), 0);
                if (!here.empty())
                    count_block(*shards[i], here.data(), here.size(), 16, found.data());
                for (size_t y = 0; y < here.size(); y++)
                    all[which[y]] += found[y];
            }
            size_t next = 0;
            run_tasks(
                16, true,
                [&](Task& t) {
                    if (next == small.size())
                        return false;
                    t = small[next++];
                    return true;
                },
                [&](const Task& t) { all[t.out] += t.hi - t.lo; });
            for (size_t y = 0; y < now.size(); y++)
                put(now[y], all[y]);
            if (switches().trace)
                fprintf(stderr, "[terms: %zu of %zu pairs counted] ", a, pairs.size());
        }
        std::sort(v.rbegin(), v.rend());
        if (v.size() > most)
            v.resize(most);
    }
    for (auto& x : v)
        o.push_back({py::bytes(std::string(std::get<1>(x))), std::get<2>(x), std::get<3>(x)});
    return o;
}

// query() for one string without other conditions, when the answer is stored or its matches are few: (events,
// newest k, plan); false: use query()
inline bool Index::text(const std::string& q, size_t k, bool count, long long& docs, std::vector<u64>& top,
                        std::string& plan, Share* share) const {
    g_disk.tick();
    docs = 0;
    top.clear();
    plan.clear();
    if (q.empty() || g_params.tree != 1)
        return false;
    static thread_local One o;
    static thread_local std::vector<u32> d;
    static thread_local Sifter sift;
    sift.open(parts, shards.size(), [&](Sieved& x) { x.add({q}, false); });
    for (size_t i = shards.size(); i-- > 0;) {
        const Shard& s = *shards[i];
        if (share && !share->has(i))
            continue;
        if (dead[i])
            return false;
        if (share && sift.refused(i)) {  // most segments of many: a look at the clock would take longer
            share->passes(i);
            continue;
        }
        if (share && share->leaves(i))  // first: the bits of a segment that this process has not used yet take time too
            continue;
        if (sift.refuses(i)) {
            if (!share)
                plan += plan.empty() ? "no match" : ";no match";
            continue;
        }
        const size_t left = k - std::min(k, top.size());
        find_one(s, (const u8*)q.data(), q.size(), o);
        const char* how;
        if (!left && o.docs >= 0) {
            docs += o.docs;
            how = "stored";
        } else if (const EvRec* r = o.record(s)) {
            if (left > 10 && r->docs > 10)
                return false;
            for (size_t j = 0; j < std::min<size_t>(left, 10) && r->top[j] != ~0u; j++)
                top.push_back(doc_base[i] + r->top[j]);
            docs += r->docs;
            how = "stored";
        } else {
            if (o.common() || (!o.occ ? false : o.occ > 4096))
                return false;
            d.clear();
            if (o.H.direct) {
                s.docs_of(o.H, d);
            } else if (o.occ) {
                const Shard::Span x{o.H.lo, o.H.hi};
                s.docs_of(&x, 1, d);
            }
            if (o.docs >= 0 && left <= NewestEvents<std::vector<u32>>::LOOKS) {  // their number is known
                docs += o.docs;
                NewestEvents<std::vector<u32>> newest(d, left);
                for (u64 x, j = 0; j < left && (x = newest.next()) != ~0ULL; j++)
                    top.push_back(doc_base[i] + x);
            } else {
                newest_first(d);
                docs += (long long)d.size();
                for (size_t j = 0; j < std::min(left, d.size()); j++)
                    top.push_back(doc_base[i] + d[j]);
            }
            how = o.occ ? "rare" : "no match";
        }
        if (!plan.empty())
            plan += ";";
        plan += how;
        if (!count && k && top.size() >= k) {
            if (i)
                docs = -1;
            break;
        }
    }
    return true;
}

// the k best events for weighted words (whole words in any case; exact: strings as typed, such as pairs of words),
// with the conditions of query(). given: the idf of each word, when the logs are more than this index; floor: only
// higher scores count
inline py::dict Index::words(const Strs& ws, const std::vector<double>& weight, const std::vector<bool>& exact,
                             const std::vector<Strs>& all, const Strs& none, const py::object& filt, size_t k, int T,
                             const std::vector<double>& given, double floor, Share* share) const {
    if (weight.size() != ws.size() || exact.size() != ws.size() || (!given.empty() && given.size() != ws.size()))
        throw std::invalid_argument("a ranking needs a weight, and an idf if any is given, for each of its " +
                                    std::to_string(ws.size()) + " words");
    for (auto* v : {&weight, &given})
        for (double x : *v)
            if (!(std::abs(x) <= 1e15))  // also NaN. Scores are floats: they end at 3e38
                throw std::invalid_argument("weights and idf of words must be numbers up to 1e15");
    g_disk.tick();
    std::vector<double> idf(ws.size()), df(ws.size(), 0);
    Leaders lead(k, floor);
    u64 N = 0;
    std::string plan, key;
    if (!filt.is_none() && !key_of(filt.ptr(), key))
        key.clear();
    std::unique_ptr<Filts> filters_of = filts(filt, key, share);  // kept between queries
    {
        py::gil_scoped_release g;
        struct Opened {
            Query q;
            std::unique_ptr<Runner> r;
            std::unique_ptr<Ranker> k;
        };
        std::vector<std::unique_ptr<Opened>> K(shards.size());
        std::vector<size_t> use;  // the segments
        for (size_t i = 0; i < shards.size(); i++)
            if (!share || share->has(i)) {
                use.push_back(i);
                N += shards[i]->h.ndocs;
            }
        std::vector<Word> v(ws.size());
        Strs low = ws;
        bool stored = use.size() > 1;
        for (size_t x = 0; x < ws.size(); x++) {
            if (!exact[x])
                Ranker::lower(low[x]);
            v[x].text = ws[x];
            v[x].phrase = exact[x];
            v[x].weight = weight[x];
            stored = stored && Ranker::stored(low[x], exact[x]);
        }
        // what is known of the segments before they are opened; the others are opened now
        static const std::vector<RankPart> no_parts;
        RankedWords table(stored ? ranks : no_parts, low, use, shards.size());
        table.count(df);
        std::vector<size_t> rest;
        for (size_t i : use)
            if (!table.known[i])
                rest.push_back(i);
        std::vector<Sifter> can(ws.size());  // which segments can have a word
        for (size_t x = 0; x < ws.size() && !rest.empty(); x++) {
            can[x].open(parts, shards.size(), [&](Sieved& y) { y.add({low[x]}, !exact[x]); });
            can[x].ask_all();
        }
        Sifter all_of;  // which can have an event with the strings that all need
        all_of.open(parts, shards.size(), [&](Sieved& y) {
            for (auto& c : all)
                y.add(c, false);
        });
        all_of.ask_all();
        // f(segment) for these: one after the other as long as they are few, as threads take longer to wake up
        const auto each = [&](const std::vector<size_t>& of, const auto& f) {
            if (of.size() > 2)
                Ranker::read_ahead(lists, low, of);
            parallel_for(of.size() < 32 ? 1 : std::min(T, 8), of.size(), 8, [&](size_t a, size_t e, int) {
                for (size_t j = a; j < e; j++)
                    f(of[j]);
            });
        };
        const auto open = [&](size_t i) {
            K[i].reset(new Opened());
            Query& q = K[i]->q;
            if (filters_of)
                q.f = std::move((*filters_of)[i]);
            else
                q.f.finish(shards[i]->h.ndocs);
            q.f.dead = dead[i].get();
            q.all = all;
            q.none = none;
            q.T = std::max(1, T);
            K[i]->r.reset(new Runner(*shards[i], *cols[i], q, grams[i].get(), sets[i].get()));
            std::vector<Word> here = v;
            for (size_t x = 0; x < ws.size(); x++)
                here[x].absent = table.known[i] ? !(table.has[i] >> std::min<size_t>(x, 63) & 1) : can[x].refuses(i);
            K[i]->k.reset(new Ranker(*K[i]->r, *lists[i], here));
            K[i]->k->segment = (u32)i;
        };
        each(rest, open);
        for (size_t i : rest)
            for (size_t x = 0; x < ws.size(); x++)
                df[x] += K[i]->k->w[x].df;
        for (size_t x = 0; x < ws.size(); x++)
            idf[x] = given.empty() ? std::log(1 + (N - df[x] + 0.5) / (df[x] + 0.5)) : given.at(x);
        if (k) {
            const auto prepare = [&](size_t i) {
                for (size_t x = 0; x < ws.size(); x++)
                    K[i]->k->w[x].idf = idf[x];
                K[i]->k->prepare(lead, doc_base[i]);
            };
            std::vector<Ranker*> ready;
            for (size_t i : rest)
                if (!all_of.refuses(i)) {
                    prepare(i);
                    ready.push_back(K[i]->k.get());
                }
            std::vector<float> g;
            for (size_t x = 0; x < ws.size(); x++)
                g.push_back((float)std::max(0., Ranker::short_weight(weight[x] * idf[x] / 255)));
            std::vector<Ranker::Later> later;
            table.bounds(g, later);
            later.erase(std::remove_if(later.begin(), later.end(),
                                       [&](const Ranker::Later& x) {
                                           return x.high <= 0 || all_of.refuses(x.segment) ||
                                                  (filters_of && !(*filters_of)[x.segment].d1);
                                       }),
                        later.end());
            std::vector<u8> left;  // per piece of the share, once the time is over: it is left
            Ranker::best_of_all(
                std::move(ready), std::move(later), lead, T,
                [&](const Ranker::Later* x, size_t n, std::vector<Ranker*>& to) {
                    std::vector<size_t> of;
                    for (size_t j = 0; j < n; j++)
                        of.push_back(x[j].segment);
                    each(of, [&](size_t i) {
                        open(i);
                        prepare(i);
                    });
                    for (size_t i : of)
                        to.push_back(K[i]->k.get());
                },
                share ? share->until : 1e300,
                [&](const std::vector<u32>& some) {
                    left.assign(share->of(shards.size() - 1) + 1, 0);
                    for (u32 i : some)
                        left[share->of(i)] = 1;
                    // never all: then the search would not get on
                    if (std::all_of(use.begin(), use.end(), [&](size_t i) { return left[share->of(i)]; }))
                        return false;
                    share->left = some;
                    return true;
                });
            // the pieces that are left are searched elsewhere, and their events come from there
            if (share && !share->left.empty())
                lead.best.erase(std::remove_if(lead.best.begin(), lead.best.end(),
                                               [&](const Leaders::Scored& x) {
                                                   const auto next =
                                                       std::upper_bound(doc_base.begin(), doc_base.end(), x.second);
                                                   return left[share->of(next - doc_base.begin() - 1)];
                                               }),
                                lead.best.end());
        }
        plan = std::to_string(lead.did.load()) + " of " + std::to_string(N / WZ + 1) + " groups";
        for (size_t i = 0; filters_of && i < shards.size(); i++)
            if (K[i])
                (*filters_of)[i] = std::move(K[i]->q.f);
    }
    if (filters_of)
        filters.give(key, std::move(filters_of));
    py::dict o;
    std::vector<u64> top;
    std::vector<double> sc;
    for (auto& x : lead.best) {
        top.push_back(x.second);
        sc.push_back(x.first);
    }
    o["top"] = top;
    o["scores"] = sc;
    o["plan"] = plan;
    o["idf"] = idf;
    o["df"] = df;
    o["n"] = N;
    return o;
}

}  // namespace ilogs_search
