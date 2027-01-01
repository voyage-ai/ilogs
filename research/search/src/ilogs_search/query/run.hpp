// Runner::run: which way a query takes.
//
// The choice is made in stages, since each stage may answer the query and the later ones use what it found:
//   1. nothing can match (no_match), or the query asks for the highest scores (run_ranked);
//   2. an expression whose matches the index can list (regex_first);
//   3. few matches: all of them are looked at (rare);
//   4. exact numbers from the stored sets and classes (counts_and_newest, by_sets);
//   5. the newest events: those stored with frequent strings (stored_newest), then the lists, the rows or reading
//      back, in turns where the better way depends on where the matches lie (newest_events);
//   6. every match, for a count or groups without sets (count_all).
// Plan holds what all stages share. The plan string of the answer names the stages that ran. The numbers that decide
// are in core/costs.hpp.
#pragma once
#include "query/runner.hpp"
#include "query/routes/lists.hpp"
#include "query/routes/meet.hpp"

namespace ilogs_search {

inline void Runner::no_match(Out& o) {
    o.docs = 0;
    o.plan = "no match";
}

// prints the time since the last call (ILOGS_TRACE)
inline void Runner::trace(Plan& p, const char* what) const {
    if (!switches().trace)
        return;
    const double x = now();
    fprintf(stderr, "%s %.1f ms, ", what, (x - p.traced) * 1e3);
    p.traced = x;
}

// a clause that must occur is made only of strings that hold a string that must not occur
inline bool Runner::excluded_by_none() const {
    if (q.none.empty())
        return false;
    const auto holds_none = [&](const std::string& x) {
        return std::any_of(q.none.begin(), q.none.end(),
                           [&](const std::string& y) { return x.find(y) != std::string::npos; });
    };
    for (auto& c : q.all)
        if (!c.empty() && std::all_of(c.begin(), c.end(), holds_none))
            return true;
    return false;
}

// Of a filter that leaves a few zones: do the sets of events answer sooner than the lists, which read every event
// there with a string of the driving clause? least: seconds that the sets take before the first string
inline bool Runner::sets_sooner(double least) const {
    double c = least;
    const double lists = in_range() * total * cost::BRIEF_MATCH_S;
    if (c >= lists)
        return false;  // most often: without a look at the sets
    const auto add = [&](const Strs& x) {
        for (auto& r : ranges(x))
            c += E->cost(r.first, r.second, (bool)s.row_events, in_range());
    };
    for (auto& x : q.all)
        add(x);
    for (auto& x : q.none)
        add({x});
    return c < lists;
}

// What the query asks for and which files can answer it. Called after pick(), which finds the driving clause.
inline void Runner::shape(Plan& p) const {
    p.group = q.group.empty() ? nullptr : &C.c.at(q.group);
    p.all = q.count || p.group;
    const bool sets_fit = p.all && E->h && !q.re && !q.fz;
    const size_t few_deleted = sets_fit ? cost::PLAIN_DELETED_SETS : cost::PLAIN_DELETED;
    p.plain = q.f.k == Filt::ALL && (!q.f.dead || q.f.dead->list.size() <= few_deleted) && !q.re && !q.fz &&
              q.none.empty() && q.all.size() == 1 && q.all[0].size() == 1 &&
              !q.every;  // the stored number and newest events are of no use when all events are wanted
    const int forced = switches().plan;
    const auto longer_than_two = [](const Strs& c) {
        return std::all_of(c.begin(), c.end(), [](const std::string& x) { return x.size() > 2; });
    };
    // the filter leaves a few zones: only the lists
    const bool brief = !forced && G && G->h && drv >= 0 && !q.re && !q.fz && q.f.k != Filt::ALL &&
                       total > cost::BRIEF_MATCHES && G->zone_of(q.f.d1 - 1) - G->zone_of(q.f.d0) < cost::BRIEF_ZONES &&
                       std::all_of(q.all.begin(), q.all.end(), longer_than_two);
    p.alone = q.all.size() == 1 && q.none.empty() && !q.re && !q.fz;
    // the newest with one string: known only after the stored ones, which are often enough
    p.later = brief && E->h && p.alone && !p.all && !g_on_disk;
    p.exact = brief && E->h && !p.later && sets_sooner(0);
    p.force = brief && !p.exact ? 1 : forced;
    p.sets = sets_fit && (!p.force || p.force > 2);
    p.table = s.row_events && G && G->h && s.newest.of64;
    p.from = q.f.d1;
}

// Few matches of the driving clause: all their events are tested. False: too many, or a test forces another way.
inline bool Runner::rare(Plan& p, Out& o, double on_disk) {
    // (more groups than matches: their numbers are counted event by event, which sets do not speed up)
    const bool wide = p.group && p.alone && groups_of(*p.group) > cost::RARE_COUNT;
    double most = p.all && (!p.sets || (p.plain && !p.group) || wide) ? cost::RARE_COUNT
                  : p.sets ? (p.alone ? cost::RARE_SETS_ALONE : cost::RARE_SETS)
                  : s.row_events
                      ? (p.alone || q.re ? cost::RARE_ROWS
                                         : std::min(cost::RARE_ROWS, cost::RARE_ROWS_FILTERED / std::max(.01, q.f.est)))
                      : cost::RARE_LOCATE;
    if (g_on_disk && s.row_events && p.alone && !p.force)
        most = std::max(most, on_disk);
    if (drv < 0 || total > most || p.force)
        return false;
    if (!p.all && q.k && !g_on_disk && !(drv == q.own && q.rx && q.rx->fw)) {
        // (one after the other, their fields are waited for one by one: if the filter drops most, it is better to sort)
        std::vector<u64> all = locate_docs(false);
        NewestEvents<std::vector<u64>> d(all, q.f.est < .5 ? ~0ULL : q.k, q.f.d1);
        o.top.clear();
        o.plan = drv == ROWS ? "rare rows" : "rare";
        for (u64 x; o.top.size() < q.k && (x = d.next()) != ~0ULL && x >= q.f.d0;)
            if (ok(x, drv, p.t0))
                o.top.push_back(x);
        if (o.top.size() < q.k)
            o.docs = (long long)o.top.size();
        return true;
    }
    std::vector<u64> d = locate_docs();
    d.erase(std::remove_if(d.begin(), d.end(), [&](u64 x) { return x < q.f.d0 || x >= q.f.d1; }), d.end());
    // long texts for an expression: only the parts of them where the lists allow a match are read
    bool parts = false;
    if (drv == q.own && q.rx && q.rx->fw && p.table) {
        u64 bytes = 0;
        for (u64 x : d)
            bytes += length(x);
        parts = bytes * 1e-9 > cost::RX_DEEP_LEAST_S;
        if (parts && (!P.open.empty() || !q.re_implies || !q.none.empty()))
            return false;
    }
    if (parts && p.all) {  // all at once, as that can use several threads
        std::vector<u32> v;
        for (size_t i = d.size(); i-- > 0;)
            if (q.f.test(d[i]))
                v.push_back((u32)d[i]);
        v = holds(v, work(-1));
        d.assign(v.rbegin(), v.rend());
    }
    long long c = 0;
    o.top.clear();
    o.plan = drv == ROWS ? "rare rows" : "rare";
    size_t asked = 0;
    for (size_t i = 0; i < d.size(); i++) {
        const u64 x = d[i];
        if (g_on_disk && i == asked) {  // fields, unlike texts, are read in few and large rounds
            const size_t more = reads_text(drv) ? (p.all ? 256 : std::max<size_t>(16, 2 * i))
                                : p.all         ? d.size()
                                : i             ? 16 * i
                                                : 256;
            ask(d, i, asked = i + more, drv);
        }
        if (!parts ? ok(x, drv, p.t0) : p.all || (q.f.test(x) && !holds({(u32)x}, work(-1)).empty())) {
            c++;
            if (o.top.size() < q.k)
                o.top.push_back(x);
            if (p.group)
                o.groups[p.group->at(x) / q.per]++;
            if (!p.all && o.top.size() >= q.k)
                return true;
        }
    }
    o.docs = c;
    return true;
}

// The newest 10 events that are stored with every frequent string, and all events of the rare strings of the driving
// clause, into d; with a full record also the newest under the filter. sure: those that pass the filter for certain,
// ascending. Returns the horizon: events below it are not all in d (n: d is of no use).
inline u64 Runner::stored_events(const Plan& p, Out& o, std::vector<u64>& d, std::vector<u32>& sure) const {
    u64 horizon = 0, rare_matches = 0;
    std::vector<Shard::Span> rows_of;  // the rare strings, whose rows are read together, as the waits then overlap
    for (auto& x : got)
        if (x.common())
            s.tree.ask_record(x.number);  // on a disk: all at once
    for (size_t i = 0; i < D().size(); i++) {
        if (!occ[i])
            continue;
        EvRec local;
        const EvRec* r = got[i].record(s, local);
        if (p.plain && r && !q.f.dead)
            o.docs = r->docs;
        // (from memory the fields of the events are read faster than the rest of the record is decoded, about 5 us)
        const bool full =
            g_on_disk && r && q.f.k != Filt::ALL && C.counts && C.counts->h && r->docs >= C.counts->h->full;
        if (const u8* rest = full ? s.tree.rest(r) : nullptr) {
            const FullRecord x(*C.counts, C, r, rest);
            u64 from = x.complete_from(q.f);
            size_t pass = 0;
            for (auto& e : x.events)
                pass += e.d >= from && x.test(q.f, e) == FullRecord::YES;
            if (from && pass < q.k && Counts::about(q.f, C) && x.complete(q.f))
                from = 0;
            for (auto& e : x.events)
                if (const auto a = x.test(q.f, e); e.d >= from && a != FullRecord::NO) {
                    d.push_back(e.d);
                    if (a == FullRecord::YES)
                        sure.push_back(e.d);
                }
            horizon = std::max(horizon, from);
            continue;
        }
        if (r) {
            int m = 0;
            while (m < 10 && r->top[m] != ~0u)
                d.push_back(r->top[m++]);
            if (r->docs > 10)
                horizon = std::max<u64>(horizon, r->top[9]);
            continue;
        }
        // all events of the rare ones. An expression reads whole events: the lists choose them better
        if (q.re || got[i].common() || (rare_matches += occ[i]) > cost::STORED_RARE_MATCHES)
            return n;
        if (got[i].H.direct) {
            s.docs_of(got[i].H, d);
            continue;
        }
        rows_of.push_back({got[i].H.lo, got[i].H.hi});
    }
    if (!rows_of.empty()) {
        std::vector<u32> part;
        if (horizon && s.newest.of64) {
            Ranges useful;
            for (const auto& r : rows_of) {
                for (u64 a = r.first; a < r.second;) {
                    const u64 b = std::min(r.second, (a / 64 + 1) * 64);
                    also_read(s.newest.of64 + a / 64);
                    if (s.newest.of64[a / 64] >= horizon) {
                        if (!useful.empty() && useful.back().second == a)
                            useful.back().second = b;
                        else
                            useful.push_back({a, b});
                    }
                    a = b;
                }
            }
            rows_of.swap(useful);
        }
        if (!rows_of.empty())
            s.docs_bag(rows_of.data(), rows_of.size(), part);
        d.insert(d.end(), part.begin(), part.end());
    }
    // those below the horizon are of no use
    d.erase(std::remove_if(d.begin(), d.end(), [&](u64 x) { return x < horizon; }), d.end());
    std::sort(sure.begin(), sure.end());
    return horizon;
}

// Fills o.top from the stored newest events and lowers p.from to where the other ways have to go on. few: give up
// after so many events that do not match (0: never).
inline void Runner::stored_newest(Plan& p, Out& o, u32 few) {
    if (drv < 0 || drv == ROWS || !q.k)
        return;
    std::vector<u64> d;
    std::vector<u32> sure;
    u64 horizon = stored_events(p, o, d, sure);
    if (horizon >= n)
        return;
    newest_first(d);
    size_t prefix = 0;
    // Both sides have a complete suffix of event IDs in their records.
    // Certify that overlap first and read text only for unresolved IDs.
    const auto literal = [](const std::string& x) {
        return !x.empty() && x.find(char(0xFF)) == std::string::npos && x.find(char(0xFA)) == std::string::npos;
    };
    if (!q.none.empty() && q.none.size() <= 4 && q.all.size() == 1 && !p.all && !p.force && !q.re && !q.fz &&
        !q.every && !q.probe && !few && !d.empty() && s.tree.record_of && s.listed && !switches().plan_forced &&
        !exact_only() && !exact_never() && std::all_of(D().begin(), D().end(), literal) &&
        std::all_of(q.none.begin(), q.none.end(), [&](const auto& x) { return x.size() >= 3 && literal(x); })) {
        u64 floor = horizon;
        alignas(64) u32 excluded[48];
        u32 n = 0;
        for (const auto& word : q.none) {
            EvRec local;
            u64 occurrences;
            const auto* r = s.ht_events((const u8*)word.data(), word.size(), occurrences, local);
            if (!r)
                break;
            floor = std::max<u64>(floor, r->docs > 10 ? r->top[9] : 0);
            memcpy(excluded + n, r->top, sizeof r->top);
            n += 10;
        }
        if (n == 10 * q.none.size()) {
            for (; prefix < d.size() && d[prefix] >= floor; prefix++) {
                const u64 x = d[prefix];
                if (x < q.f.d0 || x >= q.f.d1 || !passes(x, sure))
                    continue;
                if (std::find(excluded, excluded + n, x) != excluded + n)
                    continue;
                o.top.push_back(x);
                if (o.top.size() >= q.k) {
                    p.from = std::min(p.from, x);
                    o.plan = "stored complement";
                    return;
                }
            }
        }
    }
    size_t asked = prefix;
    u32 tries = 0;
    const bool other_conditions = q.all.size() > 1 || !q.none.empty();
    const u64 long_text = q.all.size() < 2 ? cost::STORED_LONG_TEXT : cost::STORED_LONG_TEXT_CLAUSES;
    for (size_t i = prefix; i < d.size(); i++) {
        const u64 x = d[i];
        if (x < horizon || o.top.size() >= q.k)
            break;
        if (i == asked)
            ask(d, i, asked = i + std::max<size_t>(std::min<size_t>(q.k, 16), 2 * i), drv, sure);
        if (few && tries++ >= few + 2 * o.top.size()) {
            horizon = x + 1;
            break;
        }
        // long texts: the lists and sets may do without them, but a match near the start is found at once
        const u64 len = length(x);
        const bool rx = q.rx && q.rx->fw;
        const bool early = rx && len > long_text && q.re_implies && q.none.empty() && passes(x, sure) &&
                           matches_early(x, 4 * long_text, p.t0);
        if (!early && p.table && (other_conditions || rx) && len > long_text) {
            horizon = x + 1;
            break;
        }
        if (early || ok(x, drv, p.t0, sure))
            o.top.push_back(x);
    }
    p.from = std::min(p.from, horizon);
    o.plan = "stored";
}

// the shapes of words, unless the filter leaves so few events that reading them is quick
inline bool Runner::shapes_before_rows(int force) const {
    return !force && (shape_off() == 2 || q.f.k == Filt::ALL || rx_reading(passing()) > cost::RX_SHAPES_READING_S) &&
           shape_first();
}

// makes the plan of the rows of an expression
inline bool Runner::rx_by_rows(const Plan& p) const {
    return p.all ? rx_by_cost(cost::RX_COUNT_STEPS * (u64)std::min(q.T, 16), cost::RX_COUNT_FOLLOW * (u64)q.T, p.force)
                 : rx_plan(cost::RX_NEWEST_STEPS, cost::RX_NEWEST_FOLLOW, cost::RX_NEWEST_LIMIT_S);
}

// An unanchored repetition of a single ASCII set matches iff a run
// at least this long occurs wholly inside one event. Respect all existing
// restrictions on supported regular expressions. Other shapes use the planner.
inline bool class_count(const Query& q, const Shard& s, Out& o) {
#if defined(__AVX512VBMI__) && defined(__BMI2__)
    if (!q.count || q.k || q.probe || q.every || q.fz || !q.group.empty() || !q.none.empty() || !q.all.empty() ||
        q.f.k != Filt::ALL || q.f.dead || q.T != 1 || !q.re || !q.rx || !q.rx->fw || !q.rx->ok || q.rx->far ||
        q.rx->behind || q.rx->one || q.rx->any || q.rx->never || s.text.z || s.text.parts.size() != 1 ||
        s.text.base[0] || q.f.d0 >= q.f.d1 || q.f.d1 > s.h.ndocs)
        return false;
    const auto& t = q.rx->T;
    const auto& root = t.t[t.root];
    BSet set;
    u32 len = 0;
    const auto append = [&](const RxTree::Node& p, u32 times) {
        if (p.k != RxTree::SET || times > 32 || !times || len + times > 32)
            return false;
        const auto a = p.s & t.P;
        if (len && !(a == set))
            return false;
        set = a;
        len += times;
        return true;
    };
    const auto visit = [&](int i) {
        const auto& x = t.t[i];
        if (x.k == RxTree::REP && x.v.size() == 1 && x.hi >= x.lo)
            return append(t.t[x.v[0]], x.lo);
        return append(x, 1);
    };
    if (root.k == RxTree::CAT) {
        for (int i : root.v)
            if (!visit(i))
                return false;
    } else if (!visit(t.root))
        return false;
    alignas(64) u8 table[128] = {};
    u64 mass = 0;
    long double squares = 0;
    int nbytes = 0;
    for (int i = 0; i < 256; i++)
        if (set.has((u8)i)) {
            if (i >= 128)
                return false;
            table[i] = 0xff;
            nbytes++;
            const auto frequency = s.h.C[i + 1] - s.h.C[i];
            mass += frequency;
            squares += (long double)frequency * frequency;
        }
    // A selective pattern should keep using the suffix index.
    // A wide set may still have only one or two frequent bytes. In that
    // case the existing search has few likely branches to examine.
    if (len < 3 || nbytes < 16 || mass * 5 < s.h.n || (long double)mass * mass < 10 * squares)
        return false;
    const __m512i lo = _mm512_load_si512(table), hi = _mm512_load_si512(table + 64);
    const u64 end = s.text.end(), stride = 65 - len;
    const u8* const text = s.text.parts[0]->p;
    u64 count = 0;
    for (u64 d = q.f.d0; d < q.f.d1; d++) {
        const u64 from = s.doc_start[d] + 1, to = d + 1 < s.h.ndocs ? s.doc_start[d + 1] : end;
        if (to < from || to > end)
            throw std::runtime_error("invalid event range");
        u64 hinted = 0;
        for (u64 i = from; i + len <= to; i += stride) {
            if (g_on_disk && std::min(i + 64, to) > hinted) {
                hinted = std::min(to, i + 16384);
                hint_pages(text + i, hinted - i);
            }
            const u64 valid = _bzhi_u64(~0ULL, (u32)std::min<u64>(64, to - i));
            const __m512i v = _mm512_maskz_loadu_epi8(valid, text + i);
            u64 m = valid & ~_mm512_movepi8_mask(v) & _mm512_movepi8_mask(_mm512_permutex2var_epi8(lo, v, hi));
            // After doubling, bit 1 means all positions in a window match.
            u32 k = 1;
            while (k + k <= len) {
                m &= m >> k;
                k += k;
            }
            if (m & (m >> (len - k))) {
                count++;
                break;
            }
        }
    }
    o.docs = count;
    o.plan = "class runs";
    return true;
#else
    return false;
#endif
}

// An expression with an automaton that runs forward: the quick ways first, then the plan of its rows (P), which
// answers counts and groups (by_rx). True: o is the answer.
inline bool Runner::regex_first(Plan& p, Out& o) {
    const bool all = p.all;
    const int force = p.force;
    if (drv >= 0 && (drv != q.own || total * q.f.est <= cost::RX_RARE_PIECE) && rare(p, o))
        return true;
    if (!force && !rx_few() && !rx_off() && few_pass() && rx_few_with_pieces(o, p.group))
        return true;
    if (!all && !force && !rx_few() && !rx_off() && few_pass() && rx_newest_fields(o))
        return true;
    if (!all && !force && !rx_few() && s.row_events) {  // before the ranges of rows, which take .1 to .3 ms
        p.stored = true;
        stored_newest(p, o, 2);
        if (o.top.size() >= q.k || (drv != ROWS && p.from <= q.f.d0)) {
            o.docs = -1;
            return true;
        }
    }
    if (all && shapes_before_rows(force)) {
        if (shape_plan()) {
            trace(p, "shapes");
            by_rx(o, p.group, force);
            return true;
        }
        if (!P.ok || q.f.k != Filt::ALL || rx_few())
            P = RxPlan();
    } else if (all && !force && runs_decide()) {
        trace(p, "shapes");
        by_rx(o, p.group, force);
        return true;
    }
    if (all && !force && !rx_off() && !P.ok && class_count(q, s, o))
        return true;
    P.ok = P.ok || rx_by_rows(p);
    trace(p, "covers");
    if (switches().trace)
        fprintf(stderr, "[%zu of %zu open, %zu ranges, %.2f ms of sets] ", P.need.size(), P.A.v.size(), P.yes.size(),
                P.cost * 1e3);
    // without rows.bin every row is located one by one: rather read the events when that takes longer (without
    // sets.bin it takes far longer than P.cost says)
    if (P.ok && all && !force && !s.row_events && P.cost > (E->h ? rx_reading(passing()) : cost::RX_NO_ROWS_MOST_S))
        P = RxPlan();
    if (P.ok && all) {
        by_rx(o, p.group, force);
        return true;
    }
    if (P.ok && P.need.empty() && (drv < 0 || q.re_implies || drv == q.own || P.ny < total)) {
        complete();
        if (!total) {
            no_match(o);
            return true;
        }
    }
    return false;
}

// One frequent string under a filter on fields with few values: the numbers are known without the events (classes),
// so only the newest are looked for. True: o is the answer.
inline bool Runner::counts_and_newest(const Plan& p, Out& o) {
    // (q.every: the newest few are no shortcut to all events; the sets give them at once)
    if (!(p.sets && !p.force && q.k && p.alone && !p.plain && !q.every && D().size() == 1 && C.counts &&
          C.counts->list(got[0].full_record(s))))
        return false;
    ByClass k;
    if (!by_class(p.group, k))
        return false;
    Query newest = q, numbers = q;
    newest.count = false;
    newest.group.clear();
    numbers.k = 0;
    Out x;
    Runner(s, C, newest, G, E).run(x);
    Runner(s, C, numbers, G, E).by_sets(o, p.group, 0);
    o.top = x.top;
    o.plan = x.plan + o.plan;
    return true;
}

// The newest events of one frequent string under a filter on fields with few values: true when the numbers per class
// say that no event passes. A search over several segments asks this first (q.probe): the newest events of a segment
// without any are otherwise only known to be none after all its lists or rows, which costs as much in a small
// segment as in a large one, while the numbers take a few microseconds.
inline bool Runner::nothing_passes(const Plan& p) const {
    if (!(q.probe && !p.all && !p.force && E->h && q.k && p.alone && !p.plain && !q.every && q.rank.empty() &&
          D().size() == 1 && C.counts && C.counts->list(got[0].full_record(s))))
        return false;
    ByClass k;
    if (!by_class(nullptr, k))
        return false;
    Query numbers = q;
    numbers.k = 0;
    numbers.count = true;
    numbers.probe = false;
    Out x;
    Runner(s, C, numbers, G, E).by_sets(x, nullptr, 0);
    return x.docs == 0;
}

// The newest events of an expression whose rows are known (P.ok). True: o is the answer.
inline bool Runner::regex_newest(Plan& p, Out& o) {
    o.docs = -1;
    Rows rows;
    const double open = found.size() * cost::RX_RANGE_OPEN_S + total * cost::RX_ROW_OPEN_S;  // seconds
    if (drv == ROWS && open < cost::RX_ALL_ROWS_MOST_S && s.newest.of64 && (alone_rx() || rx_few()) &&
        from_rows(rows, found, p.from, o.top, 1, alone_rx() && !E->h ? 1e9 : cost::RX_ALL_ROWS_MOST_S)) {
        o.plan += "+all rows";
        return true;
    }
    if (!P.need.empty() || (drv == ROWS && !alone_rx()) || (P.ok && !P.yes.empty() && !q.re_implies)) {
        rx_turns(o, p.from);
        trace(p, "newest");
        return true;
    }
    return false;
}

// The lists, zone by zone, and the rows of the driving clause (0.5 us each) in turns with growing budgets.
inline void Runner::lists_and_rows_in_turns(Plan& p, Gate& gate, Out& o) {
    const int T = q.T, force = p.force;
    std::vector<std::pair<u64, u64>> R;
    if (drv >= 0 && s.newest.of64 && (!gate.rx.on || total <= cost::TURNS_ROWS_RX))
        R = ranges();
    double budget = force && force < 3        ? 1e9
                    : s.row_events && p.alone ? cost::TURNS_FIRST_ALONE_S
                                              : cost::TURNS_FIRST_S;
    double spent = 0;
    Rows rows;
    if (force == 2 && !q.re && !q.fz)
        gate.prove(s, T);
    if (!R.empty() && total <= (gate.rx.on ? cost::TURNS_ROWS_RX : cost::TURNS_ROWS) && !force &&
        from_rows(rows, R, p.from, o.top, T, std::max(budget, total * cost::TURNS_ROW_S))) {
        o.plan += "+rows";
        return;
    }
    for (;; budget = budget < cost::ONE_THREAD_S ? cost::TURNS_FIRST_S : budget * 4) {
        const bool finished = gated(gate, p.from, o.top, spent > cost::ONE_THREAD_S ? T : 1, budget);
        trace(p, "lists");
        if (finished) {
            o.plan += "+lists";
            return;
        }
        const int row_threads = spent > cost::ONE_THREAD_S || budget > cost::ONE_THREAD_S ? T : 1;
        if (!R.empty() && from_rows(rows, R, p.from, o.top, row_threads, budget)) {
            trace(p, "rows");
            o.plan += "+rows";
            return;
        }
        trace(p, "rows");
        if ((spent += 2 * budget) > cost::PROVE_AFTER_S * gate.strings / T && !q.re && !q.fz && !gate.proved) {
            gate.prove(s, T);
            trace(p, "prove");
            if (gate.sure())
                o.plan += " exact";
        }
    }
}

// Without lists: reading back from the newest text, in turns with the rows of the driving clause when there are any.
inline void Runner::back_or_rows(Plan& p, Out& o) {
    const int T = q.T;
    if (drv < 0 || !s.newest.of64) {
        if (back(p.from, o.top, T, exact_cost(T) < 1e299 ? 1e9 * exact_cost(T) : 1e300))
            o.plan += "+back";
        else
            exact(o, p.from);
        return;
    }
    const std::vector<std::pair<u64, u64>> R = ranges();
    Rows rows;
    for (double budget = cost::BACK_FIRST_BYTES * T;; budget *= 4) {
        if (back(p.from, o.top, T, budget)) {
            o.plan += "+back";
            return;
        }
        if (from_rows(rows, R, p.from, o.top, T, budget * cost::BACK_BYTE_S / T)) {
            o.plan += "+rows";
            return;
        }
    }
}

// The newest events below p.from that the stored ones did not give.
inline void Runner::newest_events(Plan& p, Gate& gate, Out& o) {
    q.f.ask_zones();
    const int force = p.force;
    if (q.re && q.rx && (!force || gate.rx.on)) {
        newest(o, gate, p.from, p.all, force);
        trace(p, "newest");
    } else if (p.table && drv >= 0 && drv != ROWS && (!force || force > 2))
        turns(o, p.from, q.T);
    else if (gate.on)
        lists_and_rows_in_turns(p, gate, o);
    else
        back_or_rows(p, o);
}

// Seconds for every match: from the rows (0.5 us each, with rows.bin 5 to 20 ns) or by reading the events that pass
// the filter (0.13 us each, more for long ones).
inline Runner::CountCosts Runner::count_costs(const Plan& p) const {
    double strings = 0;
    for (auto& x : q.all)
        strings += x.size();
    strings = std::max(1.0, strings);
    CountCosts c;
    c.rows = drv < 0 ? 1e300 : total * (q.re && q.rx ? cost::COUNT_ROW_RX_S : cost::COUNT_ROW_S);
    c.rows_fast = s.row_events ? c.rows / (p.alone && total < 30000000 ? 100 : 25) : c.rows;
    const double per_event =
        drv < 0 && !q.re && q.none.empty() ? cost::COUNT_FIELDS_EVENT_S : cost::COUNT_READ_EVENT_S * strings;
    const double bytes_per_s =
        q.rx && q.rx->fw && q.rx->fw->behind ? cost::RX_BEHIND_BYTES_PER_S : cost::RX_BYTES_PER_S;
    c.reading =
        std::max(1.0, passing()) * per_event +
        (q.re && q.rx && !q.rx->one ? passing() / std::max<u64>(1, q.f.d1 - q.f.d0) *
                                          (s.doc_start[std::min(q.f.d1, n - 1)] - s.doc_start[q.f.d0]) / bytes_per_s
                                    : 0);
    return c;
}

// Every match is wanted and no set gives it. Are the lists the fastest way? Else the rows (c.rows_fast) or reading
// (c.reading). work: the seconds of the lists when they are sampled.
inline bool Runner::count_by_lists(Plan& p, Gate& gate, const CountCosts& c, double& work) {
    const int T = q.T, force = p.force;
    if (gate.rx.on && !force) {
        if (c.rows < cost::COUNT_ROWS_QUICK_RX_S && found_rest.empty())
            return false;
        const double lists = work = sample(gate);
        const double rows = c.rows_fast + (drv == ROWS ? 0 : std::min<double>(total, n) * cost::COUNT_RX_EVENT_S);
        if (switches().trace)
            fprintf(stderr, "estimates: rows %.4f, reading %.4f, lists %.4f s, ", rows, c.reading, lists);
        return lists < std::min(rows, c.reading);
    }
    if (force && gate.on && (drv >= 0 || gate.rx.on) && !(force == 1 && drv == ROWS)) {
        if (force == 2)
            gate.prove(s, T);
        return true;
    }
    if (!gate.on || drv < 0 || c.rows < cost::COUNT_ROWS_QUICK_S || (s.row_events && c.rows_fast < c.reading))
        return false;
    if (!q.re && !q.fz && c.rows > cost::PROVE_PER_STRING_S * gate.strings)
        gate.prove(s, T);
    if (!q.re && !q.fz && gate.sure())
        return true;
    double best = 1e300;
    for (auto& clause : gate.all) {
        double t = 0;
        for (auto& x : clause.v)
            t += x.got ? x.got * cost::LIST_ENTRY_S : 1e300;
        best = std::min(best, t);
    }
    trace(p, "prove");
    return q.f.est * best + cost::LISTS_PER_STRING_S * gate.strings < c.rows;
}

// Counts the matches of zone z in one of three ways and hands each to add. Runs on every thread of count_all and is
// always inlined there, so that the loop compiles as one piece.
template <class Add>
__attribute__((always_inline)) inline void Runner::count_zone(const ZoneCount& zc, u64 z, Gate& mine,
                                                              std::vector<Cand>& cands_of_zone, Th& t, long long& c,
                                                              Add add) const {
    const u64 U = zc.zone_events;
    if (zc.parts) {  // through the lists
        if (cands(mine, z, 0, n, cands_of_zone, zc.bits, zc.located ? drv : -1))
            check(mine, cands_of_zone, zc.located ? drv : -1, zc.sure, t, 1e300, [&](u64 d) {
                c++;
                add(d);
                return true;
            });
        return;
    }
    if ((C.n && !q.f.zone_may(z * U / 4096)) || (zc.located && !zc.set->z[z * U / 4096]))
        return;
    if (!zc.located) {  // reading the events that pass the filter
        const u64 a = std::max(q.f.d0, z * U), e = std::min(q.f.d1, (z + 1) * U);
        u64 m[66];
        if (a >= e || !q.f.bits(a, (u32)(e - a), m))
            return;
        for (u32 w = 0; w < (e - a + 63) / 64; w++)
            for (u64 x = m[w]; x; x &= x - 1) {
                const u64 d = a + 64 * w + __builtin_ctzll(x);
                if (!text_ok(d, -1, t))
                    continue;
                c++;
                add(d);
            }
        return;
    }
    const u64* const bits = zc.bits;  // the events of the rows
    for (u64 d = std::max(q.f.d0, z * U); d < std::min(q.f.d1, (z + 1) * U); d++) {
        if (!(bits[d >> 6] >> (d & 63) & 1)) {
            if (!bits[d >> 6])
                d |= 63;
            continue;
        }
        if (!ok(d, drv, t))
            continue;
        c++;
        add(d);
    }
}

// Every match, for a count or groups: through the lists ("|lists"), from the events of the rows ("|locate", "|all
// rows") or by reading all events that pass the filter ("|scan"), on as many threads as the work is worth.
inline void Runner::count_all(Plan& p, Gate& gate, Out& o) {
    const int T = q.T;
    const Col* gc = p.group;
    const CountCosts costs = count_costs(p);
    EvSet::P set, rest_set;
    double work = 1e300;
    const bool lists = count_by_lists(p, gate, costs, work);
    const bool loc = !lists && costs.rows_fast < costs.reading;
    const bool near = loc && s.row_events && gate.on && !p.alone && drv != ROWS && !gate.rx.on;
    if (near && !q.re && !q.fz && costs.rows > cost::PROVE_PER_STRING_S * gate.strings)
        gate.prove(s, T);
    const bool sure = gate.on && !q.re && !q.fz && gate.sure(lists ? -1 : drv);
    if (lists)
        o.plan += sure ? "|lists exact" : "|lists";
    if (loc) {
        o.plan += drv == ROWS ? "|all rows" : "|locate";
        set = EvSet::get(n);
        Sets::fill(s, ranges(), *set, T, q.f.d0, q.f.d1);
    } else if (!lists)
        o.plan += "|scan";
    if (lists && !found_rest.empty()) {
        std::vector<u32> part;
        s.docs_bag(found_rest.data(), found_rest.size(), part);
        rest_set = EvSet::get(n);
        for (u32 d : part)
            rest_set->add(d);
        gate.rx.plus = &rest_set->w;
    }
    trace(p, "find");
    ZoneCount zc;
    zc.parts = lists || near || (loc && sure && gate.on);
    zc.located = loc;
    zc.sure = sure;
    zc.set = set.get();
    zc.bits = set ? set->w.data() : nullptr;
    zc.zone_events = q.re && !loc ? 256 : 4096;  // without the lists: zones of so many events
    const u64 first = zc.parts ? G->zone_of(q.f.d0) : q.f.d0 / zc.zone_events;
    const u64 last = zc.parts ? G->zone_of(q.f.d1 - 1) : (q.f.d1 - 1) / zc.zone_events;
    if (!lists)
        work = loc ? std::min<double>(total, n) * (p.alone ? cost::COUNT_SET_EVENT_S : cost::COUNT_RX_EVENT_S)
                   : costs.reading;
    std::atomic<long long> count{0};
    std::atomic<u64> next{first};
    const u64 group_values = gc ? groups_raw(*gc) : 0;
    std::vector<std::unique_ptr<Tally>> per_thread(gc ? std::max(1, T) : 0);
    parallel(threads_for(work, T), [&](int id) {
        long long c = 0;
        Th t;
        std::unique_ptr<Tally> tally;
        Gate mine;
        if (zc.parts)
            mine = gate;
        std::vector<Cand> cands_of_zone;
        const auto add = [&](u64 d) {
            if (!gc)
                return;
            if (!tally)
                tally.reset(new Tally(group_values));
            add_group(*tally, d, *gc);
        };
        for (u64 z; (z = next.fetch_add(1)) <= last;)
            count_zone(zc, z, mine, cands_of_zone, t, c, add);
        count += c;
        if (tally)
            per_thread[id] = std::move(tally);
    });
    trace(p, "check");
    o.docs = count;
    Tally::merge(per_thread, o.groups);
}

// The highest scores: the same start as run(), then ranked().
inline void Runner::run_ranked(Out& o) {
    if (!q.k)
        return;
    pick();
    // Case expansion can produce many spellings. Spend at most 1,024
    // substring tests proving that the exclusions rule out a whole clause.
    const auto excluded = [&] {
        if (q.none.empty() || q.re || q.fz)
            return false;
        size_t left = 1024 / q.none.size();
        if (q.all.size() > left)
            return false;
        for (const auto& clause : q.all) {
            if (clause.size() > left)
                return false;
            left -= clause.size();
        }
        return excluded_by_none();
    };
    if ((drv >= 0 && !total) || excluded()) {
        o.docs = 0;
        return;
    }
    ranked(o);
}

inline void Runner::run(Out& o) {
    if (q.re && q.rx && q.rx->never)
        return no_match(o);
    if (!q.rank.empty())
        return run_ranked(o);
    Plan p;
    p.traced = switches().trace ? now() : 0;
    if (q.f.d1 <= q.f.d0) {
        o.docs = 0;
        o.plan = "empty";
        return;
    }
    pick();
    if ((drv >= 0 && !total) || excluded_by_none())
        return no_match(o);
    shape(p);
    trace(p, "pick");
    const bool all = p.all;
    const int force = p.force;
    if (q.re && q.rx && q.rx->fw && !q.fz && (!force || force > 6) && !(rx_off() & 1) && regex_first(p, o))
        return;
    // several conditions on strings (tests: ILOGS_EXACT takes the ways below)
    if (!all && !force && !p.alone && !q.re && !q.fz && drv >= 0 && p.table && E->h && !g_on_disk && !exact_only() &&
        !exact_never() && std::none_of(q.all.begin(), q.all.end(), [](const Strs& c) {
            return std::any_of(c.begin(), c.end(), [](const std::string& x) { return x.empty(); });
        })) {
        o.docs = -1;
        // the newest events of the rarest string; two strings are often never together. (Up to MEET_ALL_ROWS all its
        // events are taken, unless its rows are still to be looked up)
        if (total > cost::MEET_ALL_ROWS || q.all.size() == 1 ||
            std::any_of(got.begin(), got.end(), [](const One& x) { return x.common(); })) {
            stored_newest(p, o, q.all.size() > 1 ? cost::MEET_MISSES : 0);
            if (o.top.size() >= q.k || p.from <= q.f.d0)
                return;
        }
        return meet_newest(o, p.from);
    }
    // (an expression whose matches are not all known has better ways than reading all events of its rarest piece,
    // unless they are very few)
    if (p.plain && !p.group && !force && got[0].docs >= 0 && (!q.k || got[0].common())) {  // listed.bin
        if (!q.k) {
            o.docs = got[0].docs - dead_with(D()[0]);
            o.plan = "stored";
            return;
        }
    } else if ((all || !P.ok || P.need.empty() || total <= cost::RX_RARE_PIECE || force) && rare(p, o))
        return;
    if (counts_and_newest(p, o))
        return;
    if (nothing_passes(p))
        return no_match(o);
    if (p.sets && !(p.plain && !p.group && s.tree.header))
        return by_sets(o, p.group, force);
    if (!P.tried)
        rx_drive(all ? cost::RX_DRIVE_STEPS_COUNT : cost::RX_DRIVE_STEPS);
    trace(p, "strings");
    if (switches().trace && q.rx)
        fprintf(stderr, "[%s%s, total %lu] ", drv == ROWS ? "rows" : "no rows", q.rx->back ? "" : " possible", total);
    if (drv == ROWS) {
        if (!total)
            return no_match(o);
        if (rare(p, o))
            return;
    }
    if (!all && drv < 0 && !q.re && !q.fz && q.none.empty()) {  // only a filter
        newest_fields(p.from, o.top, q.k);
        o.docs = -1;
        o.plan = "+fields";
        return;
    }
    if (p.plain && !p.group)
        if (EvRec local; const EvRec* r = got[0].record(s, local)) {  // the number of events is stored too
            o.docs = r->docs - (all ? dead_with(D()[0]) : 0);
            if (!all && q.f.dead)
                o.docs = -1;
            if (!q.k) {
                o.plan = "stored";
                return;
            }
        }
    if (!p.stored)
        stored_newest(p, o, 0);
    const bool counted = p.plain && o.docs >= 0 && !p.group;
    if (o.top.size() >= q.k && (!all || counted)) {
        if (!all && !p.plain)
            o.docs = -1;
        return;
    }
    if (!all && (o.top.size() >= q.k || p.from <= q.f.d0)) {
        if (!p.plain)
            o.docs = -1;
        return;
    }
    if (!all && (p.exact || (p.later && sets_sooner(cost::SETS_LEAST_S)))) {
        exact(o, p.from);
        o.docs = -1;
        return;
    }
    // on a disk: from all rows in four or five rounds, where the lists and the newest rows in turns take many
    if (!all && g_on_disk && p.alone && rare(p, o, cost::RARE_LEFT_ON_DISK)) {
        o.docs = -1;
        return;
    }
    if (!all && P.ok && !force && regex_newest(p, o))
        return;
    Gate gate = lists();
    if (switches().trace && q.rx) {
        fprintf(stderr, "[%s, %zu ways, %.0f keys] ", gate.rx.on ? "lists" : "no lists", gate.rx.w.size(),
                gate.rx.keys);
        trace(p, "ways");
    }
    if (gate.rx.never)
        return no_match(o);
    if (o.top.size() < q.k && p.from > q.f.d0)
        newest_events(p, gate, o);
    if (!all || (p.plain && o.docs >= 0 && !p.group)) {
        if (!all && !p.plain)
            o.docs = -1;
        return;
    }
    if (p.sets)
        return by_sets(o, p.group, force);
    count_all(p, gate, o);
}

}  // namespace ilogs_search
