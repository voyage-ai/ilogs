// The newest events that match an expression, and those with the highest scores. No way of finding them is always the
// fastest, and none can tell its time beforehand, so they take turns with growing budgets and go on where they stopped
// (included after Runner, query.hpp):
//   sets:  candidates from the sets of events of the covers (rxzones.hpp), whose texts are read, or only their rows
//   followed lists: the 3-byte lists of the expression (gate.hpp), or all events back from the newest steps: more steps
//   of the automaton, after which fewer events are candidates, or all matches are known
#pragma once
#include "core/switches.hpp"
#include <cstddef>
#include "query/runner.hpp"
#include "query/regex/rows.hpp"
namespace ilogs_search {
// The candidates from the sets, and what is known about the time they take
struct RxSets {
    // with ILOGS_TRACE: what the last turn was and how far all of them came
    void trace(const char* what, size_t found, double share) const {
        const bool on = switches().trace;
        if (on)
            fprintf(stderr, "(%s %.2f: %zu, %.0f%%) ", what, (now() - begin) * 1e3, found, 100 * share);
    }
    typedef Runner::RxPlan RxPlan;
    const Runner& R;
    const Shard& s;
    const Query& q;
    RxPlan& P;
    const bool few = Runner::rx_few() > 0;  // tests: all ways in turns, whatever their times
    ZoneWalk walk;
    double long_read =
        0;  // seconds: set when newest() stops before texts that take long, so that more steps come first
    bool steps_first = true;  // whether it does

    explicit RxSets(const Runner& R)
        : R(R), s(R.s), q(R.q), P(R.P), walk(s, *R.E, q.f, R.C.nh && R.C.nh->n == R.n), batch(few ? 2 : 2 * q.k + 6) {
        if (!P.yes.empty())
            walk.sure = walk.open(P.yes);
        for (auto& m : P.need)
            open(m);
        // the conditions besides the expression and the filter
        others.none = q.none;
        if (!q.re_implies)
            for (int i = 0; i < (int)q.all.size(); i++)
                if (i != q.own)
                    others.all.push_back(q.all[i]);
        others.f.finish(R.n);
        if (!others.none.empty() || !others.all.empty())
            rest.reset(new Runner(s, R.C, others, R.G));
    }

    // The newest matches before `from`, in batches. false: the budget (seconds) is used up; from: where to go on
    bool newest(Out& o, u64& from, double budget, int T) {
        double end = now() + budget;
        for (int turns = 0; from > q.f.d0 && o.top.size() < q.k; turns++) {
            const double t0 = now();
            if (few ? turns > 0 : t0 > end)
                return false;
            if (at >= list.size()) {
                low = std::min(low, from);
                at = 0;
                if (turns && walk.due(low, T) > 2 * std::max(0.0, end - t0)) {
                    list.clear();
                    return false;
                }
                const double filled = walk.filled;
                walk.next(low, batch, T, end, list);
                end += walk.filled - filled;  // what is looked up once is of use later too
                note_held();
                if (list.empty()) {
                    from = std::min(from, low);
                    continue;
                }
            }
            if (steps_first && takes_long(from, end - t0))
                return false;
            const u64 before = looked;
            for (u32 d : matches(from))
                if (o.top.size() < q.k && other_conditions(d)) {
                    o.top.push_back(d);
                    hits++;
                }
            // so many as are likely needed, and for which the time left suffices
            const double t1 = now(), each = (t1 - t0) / (looked - before + 1),
                         needed = 1.2 * (q.k - std::min(q.k, o.top.size())) * (looked + 1) / (hits + .5);
            batch = (u64)std::max(16.0, std::min({needed, 3.0 * batch, (end - t1) / each}));
        }
        return true;
    }

    // More steps for the alternatives that are not complete. true: they left clearly less of them
    bool steps(double budget, int T) {
        const double end = now() + budget;
        bool less = false;
        for (size_t i = 0; i < P.need.size();) {
            RxPlan::Need& m = P.need[i];
            RxCover* c = m.whole < 0 ? nullptr : P.cov[m.whole].get();
            if (!c || c->stuck || c->rest.empty() || now() > end) {
                i++;
                continue;
            }
            const u64 rows = c->nr, steps = c->steps;
            c->more(s, ~0ULL >> 1, 1, T, (end - now()) / (P.need.size() - i));
            if (c->nr * 1e-6 < 2 * budget * std::min(T, 8))
                c->follow(s, [&](u32 d) { return d >= q.f.d0 && d < q.f.d1 && q.f.test(d); }, T);
            if (c->steps == steps)
                c->stuck = true;
            if (c->nr * 5 > rows * 4 && c->yes.empty()) {
                i++;
                continue;
            }
            less = true;
            P.yes.insert(P.yes.end(), c->yes.begin(), c->yes.end());
            P.ny += c->ny;
            c->yes.clear();
            c->ny = 0;
            if (c->rest.empty()) {
                P.need.erase(P.need.begin() + i);
                walk.need.erase(walk.need.begin() + i);
                continue;
            }
            replace(walk.need[i], m.whole);
            for (auto& x : m.c)
                if (x.second == m.whole)
                    x.first = c->cost(*R.E, (bool)s.row_events);
            std::sort(m.c.begin(), m.c.end());
            i++;
        }
        if (!less)
            return false;
        std::sort(P.yes.begin(), P.yes.end());
        walk.sure = P.yes.empty() ? -1 : walk.open(P.yes);
        list.clear();  // the candidates are others now
        at = 0;
        low = ~0ULL;
        falling.reset();
        return true;
    }

    double rows_left() const {
        double k = 1;
        for (auto& m : P.need)
            if (m.whole >= 0 && P.cov[m.whole])
                k += P.cov[m.whole]->nr;
        return k;
    }
    // seconds for reading the alternatives that more steps could complete
    double reading() const {
        double t = 0;
        for (size_t i = 0; i < P.need.size(); i++)
            if (P.need[i].whole >= 0)
                t += walk.need[i].spent;
        return t;
    }

    // seconds for all candidates, without reading them
    double all_seconds() const {
        if (few_rows())
            return least_rows() * 3e-8;
        double t = 0;
        const auto add = [&](int i) {
            const ZoneWalk::Source& x = walk.sources[i];
            t += walk.seconds(x, 0, q.T) +
                 std::min(x.size(), R.n / ZoneWalk::Z) * (3e-7 + x.sets.size() * ZoneWalk::ZONE_SECONDS);
        };
        if (walk.sure >= 0)
            add(walk.sure);
        for (auto& m : walk.need)
            add(m.of[0].source);
        return t;
    }
    // The events with the highest scores: the candidates are read in the order of their scores. false: the budget
    // (seconds) is used up; it goes on there
    bool best(Out& o, const Col& c, double budget) {
        o.plan = "rank sets";
        if (!falling) {
            const double likely =
                1.2 * q.k * (looked + 1) / (hits + .5);  // candidates to read, from what was read before more steps
            walk.plan = (u64)std::max(64.0, std::min(likely, budget * 1e6));
            falling.reset(new Falling());
            if (few_rows())
                falling->add(listed_candidates(), c);
            else
                zones_by_score();
        }
        Falling& f = *falling;
        const double end = now() + budget;
        for (bool first = true; f.found.top.size() < q.k; first = false) {
            const double t0 = now();
            if (!first && t0 > end)
                return false;
            if (f.at >= f.sorted.size()) {
                if (f.sort_next(f.zone < f.zones.size() ? last_of_zone(f.zones[f.zone]) : 0))
                    continue;
                if (f.zone >= f.zones.size())
                    break;
                next_zones(c);
                continue;
            }
            const size_t i = f.at, e = std::min(f.sorted.size(), i + f.batch);
            const std::vector<u32> good =
                R.judge(f.events(i, e), [&](int id, const std::vector<u32>& d) { return read(id, d); });
            std::vector<u64>& top = f.found.top;
            for (size_t j = i; j < e && top.size() < q.k; j++) {
                const u64 x = f.sorted[j].first;
                const u32 d = (u32)x;
                if (!top.empty() && top.back() == d)
                    continue;  // a candidate of two alternatives
                if (!std::binary_search(good.begin(), good.end(), d) || !other_conditions(d))
                    continue;
                top.push_back(d);
                f.found.score.push_back(x >> 32);
                hits++;
            }
            looked += e - i;
            f.tried += e - i;
            f.at = e;
            const double t1 = now(), each = (t1 - t0) / (e - i),
                         needed = 1.2 * (q.k - top.size()) * (f.tried + 1) / (top.size() + .5);
            f.batch = (size_t)std::max(q.T > 1 ? 16.0 : 4.0, std::min({needed, 3.0 * f.batch, (end - t1) / each}));
        }
        o.top = f.found.top;
        o.score = f.found.score;
        return true;
    }

private:
    const double begin = now();
    std::map<int, int> source;              // of the walk, per cover (-1: the driving clause)
    std::vector<ZoneWalk::Candidate> list;  // the next candidates, latest first; `at`: the first that is not read
    size_t at = 0;
    u64 low = ~0ULL;           // all candidates from there on were in the list
    u64 batch;                 // events to read next
    u64 looked = 0, hits = 0;  // events read, and matches among them
    double read_time = 0,
           read_expected = 0;  // seconds for reading events as a whole so far, and what their lengths let expect
    // The candidates in the order of their scores. Those of the zones with the highest scores come first, so that few
    // zones are looked at when matches are frequent
    struct Falling {
        typedef std::pair<u64, int> Scored;  // score << 32 | event, id of the alternative
        std::vector<Scored> open, sorted;    // `at`: the first of the sorted ones that is not read
        std::vector<u32> zones;              // by their highest score; `zone`: the next
        size_t at = 0, zone = 0, zones_next = 64, part = 64, batch = 12;
        u64 tried = 0;
        Out found;

        void add(const Runner::Candidates& all, const Col& c) {
            for (auto& [id, d] : all)
                for (u32 x : d)
                    open.push_back({(u64)c.at(x) << 32 | x, id});
        }
        // the highest of those from `bound` on, which no later zone exceeds. false: there are none
        bool sort_next(u64 bound) {
            at = 0;
            const auto e = std::partition(open.begin(), open.end(), [&](const Scored& x) { return x.first < bound; });
            const size_t some = std::min<size_t>(part, open.end() - e);
            if (some < (size_t)(open.end() - e))
                std::nth_element(e, open.end() - some, open.end());
            sorted.assign(open.end() - some, open.end());
            open.resize(open.size() - some);
            std::sort(sorted.rbegin(), sorted.rend());
            part = std::min<size_t>(4 * part, 1 << 30);  // a search of many zones comes here often: no overflow to 0
            return some;
        }
        // the sorted ones i .. e, per alternative
        Runner::Candidates events(size_t i, size_t e) const {
            Runner::Candidates by;
            for (; i < e; i++)
                by[sorted[i].second].push_back((u32)sorted[i].first);
            for (auto& [id, d] : by) {
                std::sort(d.begin(), d.end());
                d.erase(std::unique(d.begin(), d.end()), d.end());  // two alternatives can have the same id
            }
            return by;
        }
    };
    std::unique_ptr<Falling> falling;
    Query others;
    std::unique_ptr<Runner> rest;
    Runner::Th text;

    bool other_conditions(u32 d) { return !rest || rest->text_ok(d, -1, text); }

    void open(const RxPlan::Need& m) {
        std::vector<std::pair<u64, int>> covers;  // by their rows
        for (auto& x : m.c)
            covers.push_back({x.second < 0 ? R.total : P.cov[x.second]->ny + P.cov[x.second]->nr, x.second});
        std::stable_sort(covers.begin(), covers.end());
        ZoneWalk::Need y;
        y.id = m.seg;
        for (auto& [rows, i] : covers) {
            if (!y.of.empty() && rows >= R.n)
                break;  // more rows than events say next to nothing
            const auto it = source.emplace(i, 0);
            if (it.second)
                it.first->second = walk.open(R.rx_rows_of(i));
            y.of.push_back({it.first->second, R.holds_piece(m, i)});
        }
        walk.need.push_back(std::move(y));
    }
    // the cover has fewer rows now
    void replace(ZoneWalk::Need& m, int cover) {
        const int x = walk.open(P.cov[cover]->rows());
        const auto was = source.find(cover);
        bool found = false;
        if (was != source.end())
            for (auto& y : m.of)
                if (y.source == was->second) {
                    y.source = x;
                    found = true;
                }
        if (!found)
            m.of.push_back({x, 0});
        source[cover] = x;
        std::stable_sort(m.of.begin(), m.of.end(), [&](const ZoneWalk::Use& a, const ZoneWalk::Use& b) {
            return walk.sources[a.source].size() < walk.sources[b.source].size();
        });
        m.used = 1;
    }
    // which pieces all candidates of the walk hold
    void note_held() {
        for (auto& m : walk.need)
            if (m.id >= 0)
                P.held[m.id] = m.held;
    }

    // the matches among the next batch of the list, latest first
    std::vector<u32> matches(u64& from) {
        Runner::Candidates by;
        u32 last = ~0u;
        u64 events = 0;
        for (; at < list.size(); at++) {
            const auto [d, id] = list[at];
            if (d >= from)
                continue;
            if (d != last && events++ == batch) {
                events--;
                break;
            }
            last = d;
            auto& v = by[id];
            if (v.empty() || v.back() != d)
                v.push_back(d);  // two alternatives can have the same id
        }
        looked += events;
        from = at < list.size() ? last : std::min(from, low);
        for (auto& [id, d] : by)
            std::reverse(d.begin(), d.end());
        std::vector<u32> o = R.judge(by, [&](int id, const std::vector<u32>& d) { return read(id, d); });
        std::reverse(o.begin(), o.end());
        return o;
    }
    // the matches of one alternative (-1: of all that are read as a whole) among these events, by the faster way
    std::vector<u32> read(int id, const std::vector<u32>& d) {
        const bool rows = id < 0 && by_rows(d);
        const double t0 = now();
        std::vector<u32> o = rows ? follow_rows(d) : R.rx_read(id, d);
        if (id < 0 && !rows) {
            read_time += now() - t0;
            read_expected += text_seconds(d);
        }
        for (auto& m : walk.need)
            if (m.id == id) {
                m.spent += now() - t0;
                m.tried += d.size();
            }
        return o;
    }
    // Events can be long. Instead of reading them, their rows among those that are left of the covers can be followed
    bool by_rows(const std::vector<u32>& d) const {
        const Seconds t = seconds(d);
        if (few && (s.row_events || t.follow < 1e-3))  // tests; without rows.bin every row takes long to locate
            return t.can_follow && d[0] % 2;
        return t.can_follow && t.follow < t.read;
    }
    std::vector<u32> follow_rows(const std::vector<u32>& d) const {
        std::vector<u32> o;
        for (auto& m : P.need) {
            if (m.seg >= 0)
                continue;
            const std::vector<u32> x = P.cov[m.whole]->among(s, d, q.T);
            o.insert(o.end(), x.begin(), x.end());
        }
        std::sort(o.begin(), o.end());
        o.erase(std::unique(o.begin(), o.end()), o.end());
        return o;
    }
    struct Seconds {
        double follow = 0, read = 0;
        bool can_follow = true;
    };
    Seconds seconds(const std::vector<u32>& d) const {
        Seconds t;
        for (auto& m : P.need) {
            if (m.seg >= 0)
                continue;
            if (m.whole < 0 || !P.cov[m.whole]) {
                t.can_follow = false;
                continue;
            }
            t.follow += P.cov[m.whole]->nr * (s.row_events ? 5e-9 : 8e-7);
        }
        t.follow += d.size() * 3e-6;
        t.read = text_seconds(d) * (read_time + 2e-5) /
                 (read_expected + 2e-5);  // the lists may leave out most of these texts
        return t;
    }
    // for reading these texts to the end
    double text_seconds(const std::vector<u32>& d) const {
        double t = 0;
        for (u32 x : d)
            t += 5e-7 + 1e-9 * ((x + 1 < R.n ? s.doc_start[x + 1] : s.h.n) - s.doc_start[x]);
        return t;
    }
    // are the next events so long that more steps should come before them?
    bool takes_long(u64 from, double left) {
        std::vector<u32> d;
        for (size_t i = at; i < list.size() && d.size() < batch; i++) {
            const auto [x, id] = list[i];
            if (id != ZoneWalk::SURE && x < from && (d.empty() || d.back() != x))
                d.push_back(x);
        }
        if (d.empty())
            return false;
        const Seconds t = seconds(d);
        const double most = std::max(5e-4, 2 * left);
        double best = t.can_follow ? std::min(t.follow, t.read) : t.read;
        if (best > most && !few)
            best = std::min(best, R.rx_read_seconds(d));
        if (few ? d[0] % 3 != 0 : best <= most)
            return false;
        long_read = best;
        return true;
    }

    // so few candidates that a list of them takes less than going through the zones
    bool few_rows() const { return few ? R.total % 2 : least_rows() < 1e5; }
    double least_rows() const {
        double k = P.ny;
        for (auto& m : walk.need)
            k += walk.sources[m.of[0].source].size();
        return k;
    }
    Runner::Candidates listed_candidates() const {
        double each = 1e-6;  // seconds for reading one
        for (auto& m : walk.need)
            each = std::max(each, m.each(0));
        return R.rx_candidates(walk.plan, each);
    }
    // the highest score << 32 | event that a zone can have
    u64 last_of_zone(u32 z) const { return R.C.zone.at(q.rank)[z].second << 32 | (z * ZoneWalk::Z + ZoneWalk::Z - 1); }
    void zones_by_score() {
        std::vector<u64> v;
        for (u64 z = q.f.d0 / ZoneWalk::Z; z * ZoneWalk::Z < q.f.d1; z++)
            v.push_back(last_of_zone((u32)z));
        std::sort(v.rbegin(), v.rend());
        for (u64 x : v)
            falling->zones.push_back((u32)x / ZoneWalk::Z);
        if (few)
            falling->zones_next = 1;  // as many steps on a small index as on a large one
        P.held.assign(P.held.size(), ~0u);
    }
    void next_zones(const Col& c) {
        Falling& f = *falling;
        const size_t e = std::min(f.zones.size(), f.zone + f.zones_next);
        std::vector<ZoneWalk::Candidate> part;
        walk.in_zones(std::vector<u32>(f.zones.begin() + f.zone, f.zones.begin() + e), q.T, part);
        for (auto& [d, id] : part)
            f.open.push_back({(u64)c.at(d) << 32 | d, id});
        for (auto& m : walk.need)
            if (m.id >= 0)
                P.held[m.id] &= m.held;
        f.zone = e;
        if (!few)
            f.zones_next = std::min<size_t>(2 * f.zones_next, 512);
    }
};

// The newest events by turns
struct RxTurns {
    Runner& R;
    Out& o;
    u64& from;  // all matches from there on are in o
    const Query& q;
    RxSets sets;

    RxTurns(Runner& R, Out& o, u64& from) : R(R), o(o), from(from), q(R.q), sets(R), lists_on(R.G != nullptr) {}

    void run() {
        skip_zones();
        while (from > q.f.d0 && o.top.size() < q.k) {
            if (sets.long_read > 0) {
                steps_before_reading();
                if (R.P.need.empty() && all_rows())
                    return;
            }
            const double spent = list_time + set_time + fill_time;
            const int T = spent > 5e-4 ? q.T : 1;
            const double due = sets.walk.due(from, T);
            if (more_steps(spent, due)) {
                steps_between(spent, T);
                if (R.P.need.empty() && all_rows())
                    return;
                continue;
            }
            const double budget = sets.few ? 1e-6 * (1 << turn % 10) : std::max(3e-4, spent / 2);
            const bool by_sets = choose_sets(due);
            turn++;
            if (by_sets ? from_sets(std::max(budget, 2 * due), T) : from_lists(budget, T))
                break;
            if (no_match)
                return;
        }
        if (used_lists)
            o.plan += "+lists";
        if (used_back)
            o.plan += "+back";
        if (used_sets)
            o.plan += "+atoms";
    }

private:
    std::unique_ptr<Gate> gate;
    bool lists_on, used_lists = false, used_back = false, used_sets = false, no_match = false;
    double list_time = 0, set_time = 0, step_time = 0;  // seconds so far
    double fill_time = 0;                               // for looking up rows of the sets
    double list_rate = 0, set_rate = 0;                 // seconds per event in the last turn
    double steps_at = 1e-3;                             // more steps when the turns took so long
    u32 turn = 0, long_reads = 0;

    void trace(const char* what) const { sets.trace(what, o.top.size(), (double)(R.n - from) / R.n); }
    // the newest zones that cannot pass the filter
    void skip_zones() {
        if (q.f.k == Filt::ALL)
            return;
        u64 z = (from - 1) / Cols::Z;
        while (z > q.f.d0 / Cols::Z && !q.f.zone_may(z))
            z--;
        from = std::min(from, (z + 1) * Cols::Z);
    }
    bool choose_sets(double due) const {
        if (sets.few)
            return turn % 2;
        if (due > std::max(1.5e-4, list_time / 1.5))
            return false;
        if (!set_time)
            return true;
        if (!list_time)
            return set_time < 1e-3;
        if (list_time < set_time / 3)
            return false;
        if (set_time < list_time / 3)
            return true;
        return set_rate <= list_rate;
    }
    // Steps pay when most of the time goes into candidates that do not match, or into looking up rows
    bool more_steps(double spent, double due) const {
        if (R.P.need.empty())
            return false;
        if (sets.few)
            return turn % 7 == 6;
        return spent > steps_at && 3 * o.top.size() < q.k && (2.5 * sets.reading() > spent || due > spent);
    }
    bool steps(double budget, int T) {
        const double t0 = now();
        const bool less = sets.steps(budget, T);
        if (less)
            set_rate = 0;
        turn++;
        step_time += now() - t0;
        trace("steps");
        return less;
    }
    void steps_between(double spent, int T) {
        const double rows = sets.rows_left();
        const bool less = steps((spent + step_time) / 2, T);
        steps_at = (!less ? 8 : sets.rows_left() < rows / 20 ? 0 : 1.2) * spent;
    }
    void steps_before_reading() {
        const double t = sets.long_read;
        sets.long_read = 0;
        const bool less = steps(std::min(t / 3, 5e-3), t > 2e-3 ? q.T : 1);
        if (less && ++long_reads < 3)
            return;
        sets.steps_first = false;
        steps_at = std::max(steps_at, 8 * step_time);
    }
    // the steps found the rows of all matches: they are all that is needed
    bool all_rows() {
        if (!q.re_implies && R.drv >= 0 && R.drv != q.own)
            return false;
        R.complete();
        Runner::Rows S;
        if (R.total && !R.from_rows(S, R.found, from, o.top, q.T, 1e9)) {  // no mx.bin: the events of all rows
            Runner::Th t;
            for (u64 d : R.locate_docs()) {
                if (o.top.size() >= q.k)
                    break;
                if (d < from && R.ok(d, R.drv, t))
                    o.top.push_back(d);
            }
        }
        o.plan += "+all rows";
        return true;
    }
    // true: all are found
    bool from_sets(double budget, int T) {
        const u64 was = from;
        const double t0 = now(), filled = sets.walk.filled;
        const bool done = sets.newest(o, from, budget, T);
        const double fill = sets.walk.filled - filled, t = now() - t0 - fill;
        fill_time += fill;
        set_time += t;
        set_rate = t / (was - from + 1);
        used_sets = true;
        trace("sets");
        return done;
    }
    bool from_lists(double budget, int T) {
        const u64 was = from;
        const double t0 = now();
        if (!gate) {
            gate.reset(new Gate(R.lists()));
            lists_on = gate->on;
            if (gate->rx.never) {
                no_match = true;
                return false;
            }
        }
        (lists_on ? used_lists : used_back) = true;
        const bool done = lists_on ? R.gated(*gate, from, o.top, T, budget) : R.back(from, o.top, T, budget * 5e9 * T);
        const double t = now() - t0;
        list_time += t;
        list_rate = t / (was - from + 1);
        trace("lists");
        return done;
    }
};
inline void Runner::rx_turns(Out& o, u64& from) {
    RxTurns(*this, o, from).run();
}

// The events with the highest scores by turns, each time for twice as long: the best events of all in their order, all
// candidates from the sets, more steps
struct RxRanked {
    const Runner& R;
    Out& o;
    const Col& c;
    const Query& q;
    RxSets sets;

    RxRanked(const Runner& R, Out& o, const Col& c) : R(R), o(o), c(c), q(R.q), sets(R) {
        const auto it = R.C.best.find(q.rank);
        if (it != R.C.best.end())
            order = &it->second;
        lists = order && R.C.tops && !R.C.tops->of.empty();
    }
    void run(bool best_first) {
        bool steps = true;
        const double begin = now();
        for (double budget = sets.few ? 1e-7 : 2e-4;;
             budget = sets.few ? 2 * budget
                               : std::max(2 * budget,
                                          (now() - begin) / 2)) {  // one long event can take more than the budget
            if (R.P.need.empty() && R.P.yes.empty()) {
                o.docs = 0;
                o.plan = "no match";
                return;
            }
            const bool sets_first = !best_first || (budget > 1e-3 && sets.all_seconds() < 2 * budget);
            if (sets_first && from_sets(budget))
                return;
            if (from_best(budget))
                return;
            if (!sets_first && from_sets(budget))
                return;
            if (steps && !R.P.need.empty()) {
                steps = sets.steps(budget, q.T);
                sets.trace("steps", 0, 0);
            }
        }
    }

private:
    const Array<u32>* order = nullptr;  // the events with the highest scores of all; `at`: the first that is not read
    size_t at = 0;
    bool lists;  // they have lists of their own
    Runner::BestAt best_at;
    Out found;  // among those before `at`
    Runner::Th text;

    void clear() {
        o.top.clear();
        o.score.clear();
    }
    bool from_sets(double budget) {
        const double all = sets.all_seconds();
        if (all >= 8 * budget) {  // the turns took about twice the budget so far
            sets.trace("sets take", 0, all);
            return false;
        }
        const bool done = sets.best(o, c, budget);
        sets.trace("sets", o.top.size(), 0);
        if (!done)
            clear();
        return done;
    }
    bool from_best(double budget) {
        if (lists) {
            const bool done = R.scored(o, c, budget, &best_at);
            sets.trace("best lists", o.top.size(), 0);
            if (done)
                return true;
            clear();
            lists = !best_at.over;
            return false;
        }
        if (!order)
            return false;
        const double end = now() + budget;
        for (; at < order->size() && found.top.size() < q.k; at++) {
            if (at % 16 == 15 && now() > end)
                return false;
            if (at + 8 < order->size())
                hint(&R.s.doc_start[(*order)[at + 8]]);
            const u32 d = (*order)[at];
            if (!R.ok(d, -1, text))
                continue;
            found.top.push_back(d);
            found.score.push_back(c.at(d));
        }
        sets.trace("best", found.top.size(), (double)at / R.n);
        if (found.top.size() < q.k && at < R.n)
            return false;
        o.top = found.top;
        o.score = found.score;
        o.plan = "best";
        return true;
    }
};
// false: the expression is too large for that, or the driving clause has much fewer rows than all matches
inline bool Runner::rx_ranked(Out& o, const Col& c, bool best_first) {
    P.ok = rx_plan(1000, 600, 5e-4);
    if (P.ok && P.need.empty() && drv >= 0 && 4 * total < P.ny && !rx_few())
        P.ok = false;
    if (P.ok)
        RxRanked(*this, o, c).run(best_first);
    return P.ok;
}
}  // namespace ilogs_search
