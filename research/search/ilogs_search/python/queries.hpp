// A query on all segments of an Index (run), its answer for Python (result, query), rankings by words (words), one
// string alone (text) and the terms of events (terms).
#pragma once
#include "python/index.hpp"
#include "query/regex/local.hpp"

namespace ilogs_search {

// The events that the rest of a query left out, those with line breaks: the expression is applied to their texts and
// what matches is added to o. It needs another automaton, which is only made when one of them can still get into the
// answer.
inline void Index::add_odd(size_t i, const Odd& odd, const Query& q, const std::shared_ptr<Regex>& re, Out& o) const {
    const Shard& s = *shards[i];
    Query w = q;
    std::unique_ptr<Runner> runner;
    Runner::Th t;
    const auto matches = [&](u32 d) {
        if (!runner) {
            w.f.dead = dead[i].get();
            w.re = re;  // q has none when it is met by every other event
            const auto x = std::make_shared<Rx>(re->prog, s.h.C, true);
            x->check(RxLocalTest::tests(re, s.h.C, true));
            w.rx = x->ok ? x : nullptr;
            runner.reset(new Runner(s, *cols[i], w));
        }
        return runner->ok(d, -1, t);
    };
    const bool ranked = !q.rank.empty();
    const bool newest_only = !q.count && q.group.empty();
    for (size_t j = odd.ev.size(); j-- > 0;) {
        const u32 d = odd.ev[j];
        if (ranked) {
            add_ranked(cols[i]->c.at(q.rank).at(d), d, q.k, o, matches);
            continue;
        }
        if (newest_only && (!q.k || (o.top.size() >= q.k && d < o.top.back())))
            continue;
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

// Events of segment i have no value of the field that the query ranks or groups by, and another segment has the
// field: they are left out.
inline bool Index::lacks_field(size_t i, const Ask& a) const {
    return (!a.rank.empty() && !cols[i]->c.count(a.rank) && elsewhere(a.rank)) ||
           (!a.group.empty() && !cols[i]->c.count(a.group) && elsewhere(a.group));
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
    x->check(RxLocalTest::tests(re, s.h.C, !no));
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
    if (!(re && !q.re && a.implied))
        for (auto& group : a.all) {
            if (!a.icase) {
                q.all.push_back(group);
                continue;
            }
            Strs v;
            for (auto& x : group)
                if (!case_variants(s, x, 200000, v))
                    throw std::runtime_error("too many spellings when case is ignored: use a longer string");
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
// have a-z for them, as the sieves do). False: an alternative has none, or the expression is too large.
static inline bool rx_literals(const std::string& prog, size_t least, std::vector<Strs>& ways) {
    u64 C[257];
    for (int c = 0; c <= 256; c++)
        C[c] = c;  // every byte occurs: nothing of the expression is dropped for a segment that lacks it
    std::vector<RxChain> all;
    try {
        RxTree T;
        T.open(prog, C, true);
        all = RxChains{T, 32, true}.all();
    } catch (const std::exception&) {
        return false;
    }
    if (all.empty() || all.size() > 256)
        return false;
    for (auto& ch : all) {
        Strs v;
        for (auto& r : ch.r) {
            std::string cur;
            for (size_t i = 0; i <= r.s.size(); i++) {
                int b = -1;  // the one byte of the place, or -1
                if (i < r.s.size())
                    for (int c = 0; c < 256; c++)
                        if (r.s[i].has((u8)c)) {
                            const int f = c >= 0xFA ? -2 : Sieve::fold((u8)c);
                            if (b == -1)
                                b = f;
                            else if (b != f)
                                b = -2;
                        }
                if (b >= 0) {
                    cur += (char)b;
                    continue;
                }
                if (cur.size() >= least)
                    v.push_back(cur);
                cur.clear();
            }
        }
        if (v.empty())
            return false;
        ways.push_back(std::move(v));
    }
    return true;
}

// What all segments share of a query: the compiled expression and string with typos, and the pieces of its strings
// for the sieves. The strings that search.py took from an expression are left out: strings_for_segment drops them
// where the expression turns out to match every event.
inline void Index::compile(const Ask& a, Compiled& c) const {
    if (!a.fuzzy.empty())
        c.fuzzy = std::make_shared<Fuzzy>(a.fuzzy, a.typos);
    if (a.regex)
        c.regex = std::make_shared<Regex>(a.re, a.icase, a.prog);
    c.sift.open(shards, [&](Sieved& x) {
        x.plain = a.icase;
        if (!(a.regex && a.implied))
            for (auto& clause : a.all)
                x.add(clause);
        if (!a.fuzzy.empty())
            x.add_typos(a.fuzzy, a.typos);
        std::vector<Strs> ways;
        if (a.regex && !a.prog.empty() && shards.size() > 1 && rx_literals(a.prog, x.g + x.w - 1, ways))
            x.add_ways(ways);
    });
}

// Segment i alone: its newest k (or best k), numbers and what shown() needs, with T threads.
inline void Index::search_segment(size_t i, Ask& a, const Compiled& c, int T, size_t k, SegmentAnswer& r) const {
    const Shard& s = *shards[i];
    if (!a.rank.empty() && (!cols[i]->c.count(a.rank) || !cols[i]->c.at(a.rank).values.empty()))
        throw std::runtime_error("no number field " + a.rank);
    if (!a.group.empty() && !cols[i]->c.count(a.group))
        throw std::runtime_error("no field " + a.group);
    // nothing of the segment can match: no event passes the filter, or a string is not in its text
    const bool none = a.filt && (*a.filt)[i].d1 <= (*a.filt)[i].d0;
    if (none || c.sift.refuses(i)) {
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
    q.count = a.count;
    q.group = a.group;
    q.per = a.per;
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
    if (a.filt)
        (*a.filt)[i] = std::move(q.f);
    r.done = true;
}

// Small segments, of at most a quarter of the text, are searched many at once for counts, groups and scores. Not for
// an expression: its plan gets steps for its threads, and one slow segment would keep a single one busy. The newest
// events are looked for one segment after the other, as the first ones mostly hold enough.
inline void Index::search_small_segments(Ask& a, const Compiled& c, std::vector<SegmentAnswer>& got) const {
    const bool any_size = switches().small;  // tests: segments of any size
    u64 n = 0;
    for (auto* s : shards)
        n += s->h.n;
    std::vector<size_t> v;
    for (size_t i = shards.size(); i-- > 0;)
        if ((any_size || shards[i]->h.n <= n / 4) && !lacks_field(i, a))
            v.push_back(i);
    if (a.T < 2 || v.size() < 2 || (c.regex && !any_size))
        return;
    const int each = std::max(1, a.T / (int)v.size());
    parallel_for(a.T, v.size(), 1, [&](size_t j, size_t, int) { search_segment(v[j], a, c, each, a.k, got[v[j]]); });
}

// adds the groups of segment i to those of the answer. Values are numbers (gn) or strings (gv), which several segments
// may share; an index with one segment hands over its codes as they are (ans.one), the names are looked up later.
inline void Index::merge_groups(size_t i, const Ask& a, Out& o, Answer& ans,
                                std::unordered_map<std::string_view, size_t>& place) const {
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
    const size_t k = a.k;
    const bool ranked = !a.rank.empty();
    const bool newest_only = !a.count && a.group.empty();
    Compiled c;
    compile(a, c);
    std::vector<SegmentAnswer> got(shards.size());
    if (a.count || !a.group.empty() || ranked)
        search_small_segments(a, c, got);
    auto& top = ans.top;
    std::vector<std::pair<u64, u64>> best;  // (score, event) of every segment
    std::unordered_map<std::string_view, size_t> group_place;
    for (size_t i = shards.size(); i-- > 0;) {
        if (lacks_field(i, a))
            continue;
        SegmentAnswer& r = got[i];
        if (!r.done)
            search_segment(i, a, c, a.T, ranked ? k : k - std::min(k, top.size()), r);
        Out& o = r.out;
        ans.seg.insert(ans.seg.end(), r.seg.begin(), r.seg.end());
        ans.hold.insert(ans.hold.end(), r.hold.begin(), r.hold.end());
        ans.plan += (ans.plan.empty() ? "" : ";") + o.plan;
        if (ranked) {
            for (size_t j = 0; j < o.top.size(); j++)
                best.push_back({o.score[j], doc_base[i] + o.top[j]});
            ans.docs = -1;
            continue;
        }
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
    if (ranked) {
        std::sort(best.rbegin(), best.rend());
        if (best.size() > k)
            best.resize(k);
        for (auto& x : best) {
            ans.sc.push_back(x.first);
            top.push_back(x.second);
        }
    }
    if (c.regex)
        ans.gave_up = c.regex->gave_up;
    ans.re = c.regex;
}

// All events of a query in ascending order, or the oldest `limit` of them (0: all). Every segment gives its whole set
// by the plan of a count (Query::every), the oldest segment first, so a limit can end the search early.
inline void Index::every(Ask& a, size_t limit, std::vector<u64>& out, u64& gave_up) const {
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
                             const std::string& prog) const {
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
    a.k = k;
    a.count = count;
    a.group = group;
    a.per = per;
    a.T = T;
    a.rank = rank;
    a.fuzzy = fuzzy;
    a.typos = typos;
    a.prog = prog;
    Answer x;
    {
        py::gil_scoped_release g;
        run(a, x);
    }
    return result(a, x);
}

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
            t.event(p, n);
        }
        t.keep(600);
        std::vector<const Term*> w;
        std::vector<BQ> q;
        for (auto& x : t.v)
            if (ev.size() <= 2 || x.own >= 2) {
                w.push_back(&x);
                if (x.two)
                    q.push_back({(const u8*)x.x.data(), (uint32_t)x.x.size()});
            }
        std::vector<u64> cnt(q.size(), 0);
        for (auto* s : shards)
            count_block(*s, q.data(), q.size(), 16, cnt.data());
        size_t j = 0;
        for (auto* x : w) {
            u64 n = 0;
            if (x->two)
                n = cnt[j++];
            else {
                size_t left = 0;
                std::vector<bool> no(shards.size());
                std::string y(x->x);
                for (char& c : y)
                    if (c >= 'A' && c <= 'Z')
                        c |= 32;
                for (size_t i = 0; i < shards.size(); i++) {
                    if (const WdWord* e = lists[i]->find(y))
                        n += e->df;
                    else if (const u8* f = lists[i]->find_rare(y))
                        n += *f;
                    else {
                        no[i] = true;
                        left++;
                        if (!lists[i]->h || y.size() > 64)
                            left += x->own;
                    }
                }
                if (left && n + left <= x->own)
                    continue;
                for (size_t i = 0; left && i < shards.size(); i++)
                    if (no[i]) {
                        Query q;
                        Runner r(*shards[i], *cols[i], q);
                        Word z;
                        z.text = y;
                        n += Ranker(r, *lists[i], {z}).w[0].df;
                    }
            }  // not stored: in one event at most
            if (n > x->own && (x->two ? n < MAXP : n < N / 50.))
                v.push_back({std::log((double)N / n) * x->tf / ev.size(), x->x, x->two, (double)x->own / ev.size()});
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
                        std::string& plan) const {
    docs = 0;
    top.clear();
    plan.clear();
    if (q.empty() || g_params.tree != 1)
        return false;
    static thread_local One o;
    static thread_local std::vector<u32> d;
    static thread_local Sifter sift;
    sift.open(shards, [&](Sieved& x) { x.add({q}); });
    for (size_t i = shards.size(); i-- > 0;) {
        const Shard& s = *shards[i];
        if (dead[i])
            return false;
        if (sift.refuses(i)) {
            plan += plan.empty() ? "no match" : ";no match";
            continue;
        }
        const size_t left = k - std::min(k, top.size());
        find_one(s, (const u8*)q.data(), q.size(), true, o);
        const char* how;
        if (const EvRec* r = s.record(o.z)) {
            if (left > 10 && r->docs > 10)
                return false;
            for (size_t j = 0; j < std::min<size_t>(left, 10) && r->top[j] != ~0u; j++)
                top.push_back(doc_base[i] + r->top[j]);
            docs += r->docs;
            how = "stored";
        } else {
            if (o.z || (!o.occ ? false : o.occ > 4096))
                return false;
            d.clear();
            if (o.H.direct) {
                s.docs_at(o.H.pos);
                d.assign(o.H.pos.begin(), o.H.pos.end());
            } else if (o.occ) {
                const Shard::Span x{o.H.lo, o.H.hi};
                s.docs_of(&x, 1, d);
            }
            newest_first(d);
            docs += (long long)d.size();
            for (size_t j = 0; j < std::min(left, d.size()); j++)
                top.push_back(doc_base[i] + d[j]);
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
// with the conditions of query()
inline py::dict Index::words(const Strs& ws, const std::vector<double>& weight, const std::vector<bool>& exact,
                             const std::vector<Strs>& all, const Strs& none, const py::object& filt, size_t k,
                             int T) const {
    typedef std::pair<double, u64> P;
    std::vector<P> best;
    std::vector<double> idf(ws.size()), df(ws.size(), 0);
    std::string plan;
    u64 N = 0;
    std::vector<Query> Q(shards.size());
    for (size_t i = 0; i < shards.size(); i++) {
        N += shards[i]->h.ndocs;
        if (!filt.is_none())
            Q[i].f = filter(i, filt);
        Q[i].f.dead = dead[i].get();
        Q[i].f.finish(shards[i]->h.ndocs);
        Q[i].all = all;
        Q[i].none = none;
        Q[i].T = std::max(1, T);
    }
    {
        py::gil_scoped_release g;
        std::vector<std::unique_ptr<Runner>> R;
        std::vector<std::unique_ptr<Ranker>> K;
        for (size_t i = 0; i < shards.size(); i++) {
            std::vector<Word> v(ws.size());
            for (size_t x = 0; x < ws.size(); x++) {
                v[x].text = ws[x];
                v[x].phrase = exact[x];
                v[x].weight = weight[x];
            }
            R.emplace_back(new Runner(*shards[i], *cols[i], Q[i], grams[i].get(), sets[i].get()));
            K.emplace_back(new Ranker(*R[i], *lists[i], v));
            for (size_t x = 0; x < ws.size(); x++)
                df[x] += K[i]->w[x].df;
        }
        for (size_t x = 0; x < ws.size(); x++)
            idf[x] = std::log(1 + (N - df[x] + 0.5) / (df[x] + 0.5));
        for (size_t i = shards.size(); i-- > 0;) {
            for (size_t x = 0; x < ws.size(); x++)
                K[i]->w[x].idf = idf[x];
            for (auto& x : K[i]->top(k, k && best.size() == k ? best.back().first : -1))
                best.push_back({x.first, doc_base[i] + x.second});
            plan = K[i]->plan + (plan.empty() ? "" : ";") + plan;
            std::sort(best.rbegin(), best.rend());
            if (best.size() > k)
                best.resize(k);
        }
    }  // the newest first: older ones have to be better than the k-th best so far
    py::dict o;
    std::vector<u64> top;
    std::vector<double> sc;
    for (auto& x : best) {
        top.push_back(x.second);
        sc.push_back(x.first);
    }
    o["top"] = top;
    o["scores"] = sc;
    o["plan"] = plan;
    o["idf"] = idf;
    o["df"] = df;
    return o;
}

}  // namespace ilogs_search
