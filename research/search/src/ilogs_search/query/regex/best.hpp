// The matches of an expression with the highest scores by the way of a count (rows.hpp): the same sets of events, but
// those that may match are read in parts, those with the highest scores first, until enough of them match. So it takes
// about as long as the count when every match is needed, and less otherwise (included after Runner, query.hpp).
#pragma once
#include <functional>
#include "query/runner.hpp"
#include "query/regex/rows.hpp"
namespace ilogs_search {
struct RxBest {
    typedef std::pair<u64, u64> P;
    const Col* const c;    // null: the newest are the best
    const Array<P>* zone;  // least and highest value of every 4096 events
    const size_t k;        // so many are needed
    const u64 least;       // those with a lower value are of no use
    const int T;
    std::vector<u32> from;   // the least value of every bin; none: a value of one byte is its own bin
    std::vector<u64> found;  // value << 32 | event of matches: the best are among them

    RxBest(const Query& q, const Cols& C, size_t k)
        : c(q.rank.empty() ? nullptr : &C.c.at(q.rank)), zone(c ? &C.zone.at(q.rank) : nullptr), k(k), least(q.least),
          T(q.T), bytes(c && c->w == 1) {
        if (bytes)
            return;
        if (!c) {
            from = {0, 1};
            return;
        }
        // bins with about as many events each; one for every frequent value
        const auto it = C.some.find(q.rank);
        from.push_back(0);
        if (it == C.some.end())
            return;
        const auto& v = it->second;
        u32 last = 0;
        for (size_t i = 1; i < 256 && !v.empty(); i++) {
            const u32 x = v[i * v.size() / 256];
            if (x > from.back())
                from.push_back(x);
            else if (x == last && x == from.back() && x != ~0u)
                from.push_back(x + 1);
            last = x;
        }
    }
    u32 at(u64 d) const { return c ? c->at(d) : 0; }
    size_t bins() const { return bytes ? 256 : from.size(); }
    size_t bin(u32 x) const { return bytes ? x : std::upper_bound(from.begin(), from.end(), x) - from.begin() - 1; }
    // only one value: its events are ordered by their number
    bool single(size_t b) const { return bytes || (b + 1 < from.size() && from[b] + 1 == from[b + 1]); }

    // Reading the candidates stops at this time (seconds); resume() goes on there
    double until = 1e300;
    bool stopped() const { return walk || part; }
    double reading = 0;  // seconds, so far

    // The candidates that match, or enough of them with the highest scores. Those of `sure` match. Stopped: none yet
    void check(const Runner& R, EvSet& a, const EvSet* sure) {
        std::vector<u64> all, known;
        count(R, a, nullptr, all);
        u64 left = 0;
        for (size_t b = 0; b < all.size(); b++)
            if (bytes ? b < least : b + 1 < from.size() && from[b + 1] <= least)
                all[b] = 0;  // of no use
            else
                left += all[b];
        const size_t want = until < 1e300 ? first(R, a) : std::max<size_t>(4 * k, first());
        if (left <= 2 * want) {
            R.rx_check(a);
            return;
        }
        if (until < 1e300 && left <= 64 * first()) {  // few long ones: one by one, not by zones
            std::vector<std::pair<u64, int>> v;
            for (u32 d : R.list(a))
                if (at(d) >= least)
                    v.push_back({(u64)at(d) << 32 | d, 0});
            std::sort(v.rbegin(), v.rend());
            part.reset(new Part{std::move(v),
                                0,
                                want,
                                k,
                                until,
                                reading,
                                [&R](const Runner::Candidates& x) {
                                    const EvSet::P some = EvSet::get(R.n);
                                    for (u32 d : x.at(0))
                                        some->add(d);
                                    R.rx_check(*some);
                                    return R.list(*some);
                                },
                                {}});
            a.clear(T);
            if (part->go()) {
                for (u32 d : part->o)
                    a.add(d);
                part.reset();
            }
            return;
        }
        count(R, a, sure, known);
        walk.reset(
            new Walk{EvSet::get(R.n), EvSet::get(R.n), std::move(all), std::move(known), {}, {bins(), 0}, want, left});
        R.join(*walk->a, a);
        a.clear(T);
        if (go(R)) {
            R.join(a, *walk->out);
            walk.reset();
        }
    }
    // true: all that is needed is found
    bool resume(const Runner& R) {
        if (part) {
            if (!part->go())
                return false;
            for (u32 d : part->o)
                add(d);
            part.reset();
        } else {
            if (!go(R))
                return false;
            take(R, *walk->out);
            walk.reset();
        }
        return true;
    }
    // share of the work of reading that is done, about
    double done() const {
        const double got = walk ? walk->got : part->o.size(), tried = walk ? walk->tried : part->i,
                     all = walk ? walk->tried + walk->left : part->v.size();
        return std::max(got / std::max<size_t>(1, k), tried / std::max(1., all));
    }

    // the best of all matches a
    void take(const Runner& R, EvSet& a) {
        const double t0 = now();
        std::vector<u64> ord;
        for (u64 b = 0; b < a.zones(); b++)
            if (a.z[b])
                ord.push_back(last_of(b));
        std::make_heap(ord.begin(), ord.end());
        u64 bar = least << 32;
        std::vector<std::vector<u64>> own(std::max(1, T));
        std::vector<u32> part;
        for (size_t most = 4; !ord.empty() && ord.front() >= bar; most = std::min<size_t>(2 * most, 1024)) {
            part.clear();
            for (; part.size() < most && !ord.empty() && ord.front() >= bar; ord.pop_back()) {
                part.push_back((u32)((u32)ord.front() / Cols::Z));
                std::pop_heap(ord.begin(), ord.end());
            }
            par(part.size() < 32 ? 1 : T, part.size(), [&](size_t j, int who) {
                std::vector<u64>& o = own[who];
                const u64* m = &a.w[part[j] * 64];
                for (int i = 0; i < 64; i++) {
                    const u64 d = part[j] * Cols::Z + 64 * i;
                    for (u64 x = from_on(d, m[i], bar >> 32); x; x &= x - 1) {
                        const u64 e = d + __builtin_ctzll(x), y = (u64)at(e) << 32 | e;
                        if (y >= bar)
                            o.push_back(y);
                    }
                }
            });
            for (auto& o : own) {
                found.insert(found.end(), o.begin(), o.end());
                o.clear();
            }
            bar = std::max(bar, keep());
        }
        if (switches().trace)
            fprintf(stderr, "best of them %.2f ms, ", (now() - t0) * 1e3);
    }
    void add(u64 d) { found.push_back((u64)at(d) << 32 | d); }

    void give(Out& o) {
        keep();
        std::sort(found.rbegin(), found.rend());
        for (u64 x : found) {
            o.top.push_back((u32)x);
            o.score.push_back(x >> 32);
        }
    }

    // candidates that are read at once at least: about a millisecond (tests: many steps)
    size_t first() const { return Runner::rx_few() > 0 ? 2 : 1024; }
    // the same, when it may only take so long: fewer of long events, as some of them (from the newest zones) show
    size_t first(const Runner& R, EvSet& a) const {
        std::vector<u32> v;
        for (u64 z = a.zones(); z-- > 0 && v.size() < first();)
            for (u64 i = 64 * z; a.z[z] && i < 64 * z + 64; i++)
                for (u64 x = a.w[i]; x; x &= x - 1)
                    v.push_back((u32)(64 * i + __builtin_ctzll(x)));
        return first(R, v);
    }
    size_t first(const Runner& R, const std::vector<u32>& v) const {
        u64 bytes = 0;
        R.ask_starts(v);
        for (u32 d : v)
            bytes += R.length(d);
        const double each = cost::RX_READ_EVENT_S + cost::RX_READ_BYTE_S * bytes / std::max<size_t>(1, v.size());
        return std::min(first(), (size_t)(1e-3 * T / each) + 1);
    }

    // the candidates of a list (rx_judge_best), the highest first
    struct Part {
        std::vector<std::pair<u64, int>> v;
        size_t i, want, k;
        const double& until;
        double& reading;
        std::function<std::vector<u32>(const Runner::Candidates&)> judge;
        std::vector<u32> o;
        bool go() {
            while (i < v.size() && o.size() < k) {
                const double t0 = now();
                if (i && t0 > until)
                    return false;
                const size_t was = i;
                size_t e = std::min(v.size(), i + want);
                while (e < v.size() && v[e].first == v[e - 1].first)
                    e++;  // an event can be a candidate of two alternatives
                Runner::Candidates some;
                for (; i < e; i++)
                    some[v[i].second].push_back((u32)v[i].first);
                for (auto& [id, d] : some)
                    std::sort(d.begin(), d.end());
                const std::vector<u32> good = judge(some);
                o.insert(o.end(), good.begin(), good.end());
                reading += now() - t0;
                want = in_time(4 * want, i - was, now() - t0);
            }
            return true;
        }
        size_t in_time(size_t want, size_t read, double seconds) const {
            return RxBest::in_time(want, read, seconds, until);
        }
    };
    std::unique_ptr<Part> part;

private:
    // so many events of those wanted can be read until then, as fast as the last ones
    static size_t in_time(double want, size_t read, double seconds, double until) {
        const double most = (until - now()) * read / std::max(1e-9, seconds);
        return (size_t)std::max(std::min(want, most), std::min(want, (double)read / 2 + 1));
    }
    const bool bytes;
    P range(u64 b) const { return zone ? (*zone)[b] : P(0, 0); }
    // all events in the bins above `bin`, and those of `bin` in the zones from `zone` on (0: all)
    struct Cut {
        size_t bin;
        u64 zone;
    };
    // where reading the candidates is
    struct Walk {
        EvSet::P a, out;              // the candidates, the matches
        std::vector<u64> all, known;  // events of every bin that are left; those that are known to match
        std::vector<u32> at;          // of the bin that is cut: events per zone
        Cut to;
        size_t want;
        u64 left, tried = 0, got = 0;
    };
    std::unique_ptr<Walk> walk;
    bool go(const Runner& R) {
        auto& [a, out, all, known, at, to, want, left, tried, got] = *walk;
        while (left && got < k) {
            const double t0 = now();
            if (tried && t0 > until)
                return false;
            const Cut was = to;
            u64 some = 0, certain = got;
            const auto enough = [&] {
                return some >= want || certain >= k;
            };
            if (2 * want >= left && until >= 1e300)
                want = left;
            if (to.zone) {  // the rest of a bin of one value
                for (; to.zone && !enough(); some += at[to.zone])
                    to.zone--;
                all[to.bin] -= some;
            }
            while (!enough() && to.bin && !to.zone) {
                to.bin--;
                if (all[to.bin] <= 2 * want || !single(to.bin)) {
                    some += all[to.bin];
                    certain += known[to.bin];
                    all[to.bin] = 0;
                    continue;
                }
                per_zone(R, *a, to.bin, at);
                to.zone = a->zones();
                const u64 before = some;
                for (; to.zone && !enough(); some += at[to.zone])
                    to.zone--;
                all[to.bin] -= some - before;
            }
            EvSet::P part = EvSet::get(R.n);
            R.zones(a.get(), false, T,
                    [&](u64 b, const u64* m, int) { part->z[b] = between(b, m, was, to, &part->w[b * 64]); });
            R.rx_check(*part);
            R.zones(part.get(), false, T, [&](u64 b, const u64* m, int) {
                for (int i = 0; i < 64; i++)
                    out->w[b * 64 + i] |= m[i];
                out->z[b] = 1;
            });
            got = R.size(*out);
            left -= std::min(left, some);
            tried += some;
            reading += now() - t0;
            const double needed = 1.5 * (k - std::min<u64>(k, got)) * (tried + 1) / (got + .5);
            want = in_time(std::clamp(needed, 2. * want, 16. * want), some, now() - t0, until);
        }
        if (switches().trace)
            fprintf(stderr, "best: read %lu, left %lu, %lu match, ", tried, left, got);
        return true;
    }
    u64 last_of(u64 b) const { return range(b).second << 32 | (b * Cols::Z + Cols::Z - 1); }
    // keeps the best k; returns the least of them, 0 if there are fewer
    u64 keep() {
        if (found.size() < k || !k)
            return 0;
        std::nth_element(found.begin(), found.begin() + (k - 1), found.end(), std::greater<u64>());
        found.resize(k);
        return found.back();
    }
    // those of the 64 events from d on with at least this value, for values of one byte; else all
    u64 from_on(u64 d, u64 m, u64 least) const {
        if (!m || !bytes || !least)
            return m;
        return _mm512_mask_cmpge_epu8_mask(m, _mm512_maskz_loadu_epi8(m, c->p + d), _mm512_set1_epi8((char)least));
    }
    // how many events of a, and of `only` if given, are in each bin
    void count(const Runner& R, EvSet& a, const EvSet* only, std::vector<u64>& o) const {
        std::vector<std::vector<u64>> own(std::max(1, T));
        R.zones(&a, false, T, [&](u64 b, const u64* m, int who) {
            if (only && !only->z[b])
                return;
            std::vector<u64>& h = own[who];
            if (h.empty())
                h.resize(bins());
            u64 w[64];
            for (int i = 0; i < 64; i++)
                w[i] = only ? m[i] & only->w[b * 64 + i] : m[i];
            if (const size_t x = bin((u32)range(b).first); x == bin((u32)range(b).second)) {
                h[x] += ones(w);
                return;
            }
            for (int i = 0; i < 64; i++)
                for (u64 x = w[i]; x; x &= x - 1)
                    h[bin(at(b * Cols::Z + 64 * i + __builtin_ctzll(x)))]++;
        });
        o.assign(bins(), 0);
        for (auto& h : own)
            for (size_t i = 0; i < h.size(); i++)
                o[i] += h[i];
    }
    void per_zone(const Runner& R, EvSet& a, size_t x, std::vector<u32>& at) const {
        at.assign(a.zones(), 0);
        R.zones(&a, false, T, [&](u64 b, const u64* m, int) {
            u64 w[64];
            at[b] = between(b, m, {x + 1, 0}, {x, 0}, w) ? ones(w) : 0;
        });
    }
    // the events m of zone b after the cut `was`, up to `to`, into w. false: none
    bool between(u64 b, const u64* m, Cut was, Cut to, u64* w) const {
        // the bins [lo, hi) of this zone
        const size_t lo = to.bin + (to.zone && b < to.zone), hi = was.bin + (was.zone && b < was.zone),
                     x = bin((u32)range(b).first), y = bin((u32)range(b).second);
        if (lo >= hi || y < lo || x >= hi)
            return false;
        u64 any = 0;
        if (x >= lo && y < hi) {
            for (int i = 0; i < 64; i++)
                any |= w[i] = m[i];
            return any;
        }
        for (int i = 0; i < 64; i++) {
            const u64 d = b * Cols::Z + 64 * i;
            u64 o = 0;
            if (bytes) {
                if (m[i]) {
                    const __m512i v = _mm512_maskz_loadu_epi8(m[i], c->p + d);
                    o = _mm512_mask_cmpge_epu8_mask(m[i], v, _mm512_set1_epi8((char)lo));
                    o = _mm512_mask_cmple_epu8_mask(o, v, _mm512_set1_epi8((char)(hi - 1)));
                }
            } else
                for (u64 r = m[i]; r; r &= r - 1) {
                    const int j = __builtin_ctzll(r);
                    const size_t z = bin(at(d + j));
                    o |= (u64)(z >= lo && z < hi) << j;
                }
            any |= w[i] = o;
        }
        return any;
    }
};

inline void Runner::rx_check_best(EvSet& a) const {
    best ? best->check(*this, a, P.Y.get()) : rx_check(a);
}
inline void Runner::rx_take(EvSet& a) const {
    best->take(*this, a);
}

// as judge(), but only as many as are needed, the highest scores first
template <class F> inline std::vector<u32> Runner::rx_judge_best(const Candidates& by, F read) const {
    std::vector<std::pair<u64, int>> v;
    for (auto& [id, d] : by)
        for (u32 x : d)
            v.push_back({(u64)best->at(x) << 32 | x, id});
    std::sort(v.rbegin(), v.rend());
    size_t want = std::max<size_t>(4 * best->k, best->first());
    if (best->until < 1e300) {
        std::vector<u32> some;
        for (size_t i = 0; i < std::min(v.size(), best->first()); i++)
            some.push_back((u32)v[i].first);
        want = best->first(*this, some);
    }
    if (v.size() <= 2 * want)
        return judge(by, read);
    best->part.reset(new RxBest::Part{std::move(v),
                                      0,
                                      want,
                                      best->k,
                                      best->until,
                                      best->reading,
                                      [read](const Candidates& x) { return judge(x, read); },
                                      {}});
    if (!best->part->go())
        return {};
    std::vector<u32> o = std::move(best->part->o);
    best->part.reset();
    std::sort(o.begin(), o.end());
    return o;
}

// A count that gives the matches with the highest scores, or the newest. It is planned when it is likely needed, as the
// plan alone can take long
class RxCount {
    Query r;
    RxBest best;
    Runner R;
    Runner::Plan p;
    enum { NONE, RARE, SHAPES, ROWS, ALL_ROWS, READY } state;

    static Query counting(const Query& q, u64 n, u64 before) {
        Query r = q;
        r.f.d1 = std::min(r.f.d1, before);
        r.rank.clear();
        r.count = true;
        r.k = n;  // all, where they are listed
        return r;
    }
    double seconds_of(double events) const { return seconds_of(R, events); }
    // seconds for reading what the sets leave, or for following its rows
    double reading() const {
        double events = R.P.M ? (double)R.size(*R.P.M) : 0, rows = 0;
        for (auto& x : R.P.chains)
            events += R.size(*x.m);
        if (R.P.Y)  // the sets hold all of them
            return seconds_of(events);
        bool follow = R.s.row_events && !R.P.need.empty();
        for (auto& m : R.P.need) {
            u64 few = R.n;
            for (auto& [t, i] : m.c)
                few = std::min(few, i < 0 ? R.total : R.P.cov[i]->ny + R.P.cov[i]->nr);
            events += few * R.q.f.est;
            follow = follow && m.seg < 0 && m.whole >= 0 && R.P.cov[m.whole];
            rows += follow ? R.P.cov[m.whole]->nr : 0;
        }
        const double read = seconds_of(events);
        return follow ? std::min(read, rows * cost::ROW_FOLLOW_S) : read;
    }
    // The rows of an expression: a plan with little time shows whether the whole one is worth its time, which can be a
    // second where many events have to be read
    void few_rows(double limit) {
        const bool all = !R.rx_plan(cost::RX_COUNT_STEPS, cost::RX_COUNT_FOLLOW, limit);
        const double most = seconds_of(R.n), about = all ? most : std::min(most, R.P.cost + reading());
        if (!R.P.ok)
            R.P = Runner::RxPlan();
        seconds = std::min(about, std::max(about / 50, all ? cost::RX_RANK_COUNT_S : cost::RX_ALL_ROWS_S));
        state = ALL_ROWS;
    }
    // (long ones are mostly several times shorter than their estimate)
    void ready(double about) {
        seconds = (g_on_disk ? cost::RX_COUNT_LEAST_DISK_S : cost::RX_COUNT_LEAST_S) +
                  std::min(about, std::max(cost::RX_COUNT_LONG_S, about / 4));
        state = READY;
    }

public:
    // seconds for reading so many events as a count does it, which leaves out most of their texts
    static double seconds_of(const Runner& R, double events) {
        return cost::RX_COUNT_READS * R.rx_reading(std::min(R.passing(), events));
    }
    double seconds = 0;  // that it takes, or its plan if that is not made yet, about

    // the best k of the events before `before`
    RxCount(const Runner& S, size_t k, u64 before)
        : r(counting(S.q, S.n, before)), best(S.q, S.C, k), R(S.s, S.C, r, S.G, S.E) {
        R.best = &best;
        R.rx_knows = S.rx_knows;
        R.pick();
        R.shape(p);
        state = R.drv >= 0 && !R.total                                     ? NONE
                : R.drv >= 0 && R.total * R.q.f.est <= cost::RX_RARE_PIECE ? RARE
                : R.shapes_before_rows(p.force)                            ? SHAPES
                                                                           : ROWS;
        if (state > RARE)
            seconds = state == SHAPES ? cost::RX_SHAPES_S : cost::RX_RANK_COUNT_S;
    }
    bool planned() const { return state == READY || state < SHAPES; }
    // what the search has read so far came from a disk: the shapes are gigabytes, so without them where the filter
    // leaves fewer events to read
    void from_disk() {
        if (state != SHAPES)
            return;
        if (R.rx_reading(R.passing()) < cost::RX_SHAPES_DISK_S) {
            state = ROWS;
            seconds = cost::RX_RANK_COUNT_S;
        } else
            seconds = cost::RX_SHAPES_DISK_S;
    }
    // The next step of the plan, about as long as `limit`, or as `seconds` says. false: there is no such way for this
    // expression
    bool plan(double limit) {
        switch (state) {
        case SHAPES:
            if (R.shape_plan()) {
                ready(reading());
                return true;
            }
            if (R.P.ok && R.q.f.k == Filt::ALL && !R.rx_few()) {  // it made the plan of the rows
                ready(R.P.cost + reading());
                return true;
            }
            R.P = Runner::RxPlan();
            [[fallthrough]];
        case ROWS:
            few_rows(std::min(limit, cost::RX_RANK_COUNT_S));
            return true;
        default:
            R.P.ok = R.P.ok || R.rx_by_rows(p);
            ready(R.fields_first ? cost::RX_COUNT_READS * R.read_all : R.P.cost + reading());
            return R.P.ok;
        }
    }
    enum End { FOUND, LATER, NEVER };
    // For about `limit` seconds. LATER: it goes on with the next call, NEVER: it cannot find them
    End run(Out& o, double limit) {
        const double t0 = now();
        best.until = t0 + limit;
        bool all = true;
        if (name.empty()) {
            Out x;
            p.traced = switches().trace ? t0 : 0;
            if (state == RARE ? !R.regex_first(p, x) : state != NONE && !R.by_rx(x, nullptr, p.force))
                return NEVER;
            name = "count" + x.plan;
            all = !best.stopped();
            for (u64 d : x.top)
                best.add(d);
        } else
            all = best.resume(R);
        if (switches().trace)
            fprintf(stderr, "counted %.2f of %.2f ms%s, ", (now() - t0) * 1e3, limit * 1e3, all ? "" : ", not all");
        if (!all) {
            const double part = best.done();
            seconds = best.reading * (1 - std::min(1., part)) / std::max(1e-3, part);
            return LATER;
        }
        best.give(o);
        o.plan = name;
        return FOUND;
    }
    bool begun() const { return !name.empty(); }

private:
    std::string name;  // of its plan, once it runs
};

// Whether a search that goes other ways in turns should go the way of a count, which finds all matches
struct RxInstead {
    std::unique_ptr<RxCount> count;
    bool open = true;
    double paid = 0;   // seconds that it took so far, with its plan
    double limit = 0;  // for the next run
    u32 asked = 0;
    const long read = g_on_disk ? disk_reads() : 0;

    // It should when the turns took as long as it will, unless one of them will be there sooner; and it stops when it
    // took its share of their time, so that a search never takes much longer than by the turns alone.
    // all: seconds since the turns began, next: what they are about to spend at once
    // (estimates of this are up to twice too high), other: seconds of other new ways in it. make(): it.
    // most: seconds for reading all events as a count does. When all ways together, with what they are about to pay,
    // take longer than that, none of them was the right one: the count goes on to its end then, which takes no longer
    // than reading once more
    template <class F>
    bool due(double all, double next, double other, double share, double sooner, double most, F make) {
        const bool few = Runner::rx_few() > 0;  // tests: now and then
        const bool last = !few && all + next / 2 > std::max(most, cost::RX_RANK_COUNT_S);
        const double may = last ? 1e300 : (all - paid - other + next / 2) * share;
        if (!open || (few && asked++ % 4 != 3) || (!few && !last && std::min(may, sooner) < cost::RX_RANK_COUNT_S))
            return false;
        if (!count) {
            count = make();
            if (g_on_disk && !few && disk_reads() != read)
                count->from_disk();
        }
        while (open && (few || last ||
                        (may - paid >= (count->begun() ? std::min(count->seconds, paid / 2) : count->seconds) &&
                         sooner >= count->seconds))) {
            if (count->planned()) {
                limit = few ? 0 : may - paid;
                return true;
            }
            const double t0 = now(), price = count->seconds;
            open = count->plan(few ? 1 : last ? most : may - paid);
            const double t = now() - t0;
            if (switches().trace)
                fprintf(stderr, "(plan: %.1f of %.1f ms, %.1f allowed, now %.1f) ", t * 1e3, price * 1e3,
                        (may - paid) * 1e3, count->seconds * 1e3);
            paid += t;
        }
        return false;
    }
    // false: it did not find them, or not yet
    bool run(Out& o) {
        const double t0 = now();
        const RxCount::End e = count->run(o, limit);
        paid += now() - t0;
        open = e == RxCount::LATER;
        return e == RxCount::FOUND;
    }
};
}  // namespace ilogs_search
