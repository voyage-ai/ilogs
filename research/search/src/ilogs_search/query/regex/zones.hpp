// The events that can match an expression, from the sets of events of its covers (rxset.hpp), zone by zone of 4096
// events from the newest on, so that nothing is made that is not looked at (included by query.hpp before Runner). Sets
// of frequent strings are read from sets.bin one zone at a time; the events of the other rows are looked up for a
// newest stretch at first, then for all.
#pragma once
#include <atomic>
#include <vector>
#include "core/types.hpp"
#include "index/sets.hpp"
#include "query/filter.hpp"
#include "query/routes/newest.hpp"
namespace ilogs_search {
struct ZoneWalk {
    typedef std::vector<std::pair<u64, u64>> Ranges;
    typedef std::pair<u32, int> Candidate;  // event, id of the alternative that it may match, or SURE
    static constexpr int SURE = 1 << 30;    // the event matches
    static constexpr u64 Z = EvSet::Z;
    static constexpr double ZONE_SECONDS = 1.5e-7;  // to read one zone of a stored set, about
    static constexpr size_t GROUP = 32;             // zones that are worked on together

    // The events of some rows
    struct Source {
        std::vector<Sets::View> sets;  // of the ranges with a stored set
        Ranges loose;                  // the other rows, merged; `rows`: how many
        u64 rows = 0;
        EvSet::P found;  // the events of the loose rows, from `low` on
        u64 low = ~0ULL;
        std::vector<u32> sample;  // the newest events of some units of loose rows, latest first, each for `each` units
        double each = 0;
        double paid = 0;  // seconds for looking up rows so far, about
        u64 size() const {
            u64 k = rows;
            for (auto& x : sets)
                k += x.docs;
            return k;
        }
        bool may(u64 z) const {
            if (found && found->z[z])
                return true;
            for (auto& x : sets)
                if (x.count(z))
                    return true;
            return false;
        }
    };
    struct Use {
        int source;
        u32 pieces;  // of the alternative (bits) that every event of the source holds
    };
    // An alternative of the expression that is not known completely: its events are in all of these sources
    struct Need {
        std::vector<Use> of;  // the smallest first
        size_t used = 1;      // so many are looked at
        int id = 0;
        u32 held = 0;      // pieces that all candidates of the last call of next() hold
        double spent = 0;  // seconds for reading `tried` of its candidates
        u64 tried = 0;
        double each(double unknown) const { return tried ? spent / tried : unknown; }
    };

    const Shard& s;
    const Sets& E;
    const Filt& f;
    const u64 n;
    const bool any;  // no filter
    std::vector<Source> sources;
    std::vector<Need> need;
    int sure = -1;            // the source of events that match, if there is one
    Need beside{{}, 0};       // sources that events of `sure` are in too: the conditions next to the expression
    u64 plan = 0;             // candidates that are likely to be read; 0: as many as next() is asked for
    double filled = 0;        // seconds for looking up rows
    bool met = false;         // the last candidates of `sure` were in all sources of `beside`
    bool beside_all = false;  // all sources of `beside` are used, for the alternatives of `need` too
    u64 most_zones = 8;       // in the next step; doubles

    ZoneWalk(const Shard& s, const Sets& E, const Filt& f, bool near)
        : s(s), E(E), f(f), n(s.h.ndocs), any(f.k == Filt::ALL && !f.dead) {
        u64 count = 0;
        if (near && s.newest.of64 && !any && Direct::values(f, tables, count) && !tables.empty())
            unit = Near::BL;
    }

    int open(const Ranges& rows) {
        Source x;
        const u64 least = E.h ? s.h.n / 50000 : ~0ULL;
        for (auto& r : rows) {
            const StTop* t = r.second - r.first >= least ? E.stored(r.first, r.second) : nullptr;
            if (t && t->docs > Z)
                x.sets.push_back(E.view(t->set));
            else
                x.loose.push_back(r);
        }
        merge(x.loose);
        for (auto& r : x.loose)
            x.rows += r.second - r.first;
        x.low = x.loose.empty() ? 0 : n;
        if (x.rows > 10000 && s.newest.of64)
            take_sample(x);
        sources.push_back(std::move(x));
        return (int)sources.size() - 1;
    }

    // seconds to look up the loose rows with events from lo on
    double seconds(const Source& x, u64 lo, int T) const {
        if (x.low <= lo)
            return 0;
        if (!lo || x.sample.empty())
            return cost(x.rows, x, T);
        const auto older = std::partition_point(x.sample.begin(), x.sample.end(), [&](u32 d) { return d >= lo; });
        return cost(unit * x.each * (1 + (older - x.sample.begin())), x, T);
    }

    // the same for all loose rows of those sources of `beside` that are not in use
    double beside_seconds(int T) const {
        double t = 0;
        for (size_t i = beside.used; i < beside.of.size(); i++)
            t += seconds(sources[beside.of[i].source], 0, T);
        return t;
    }
    // seconds for rows that have to be looked up before the events before `from` are known
    double due(u64 from, int T) const {
        double t = 0;
        const auto add = [&](const Source& x) {
            t += due(x, from, T);
        };
        const auto add_used = [&](const Need& m) {
            for (size_t i = 0; i < std::min(m.used, m.of.size()); i++)
                add(sources[m.of[i].source]);
        };
        if (sure >= 0) {
            add(sources[sure]);
        }
        if (sure >= 0 || beside_all)
            add_used(beside);
        for (auto& m : need)
            add_used(m);
        return t;
    }

    // The next candidates before `from`, latest first, about `want`; an event is in `out` once per alternative.
    // from: all from there on are in `out`
    void next(u64& from, size_t want, int T, double end, std::vector<Candidate>& out) {
        out.clear();
        met = true;
        for (auto& m : need)
            m.held = ~0u;
        for (bool first = true; from > f.d0 && out.size() < want; first = false) {
            if (!first && due(from, T) > 2 * std::max(0.0, end - now()))
                return;  // the next stretch takes more time than there is
            const u64 low = look_up(from, want, T), to = choose(from, low, T);
            if (!zones.empty()) {
                meet(std::min(from, f.d1), low, T);
                put(out);
            }
            from = to;
            if (now() > end)
                return;
        }
    }

    // The candidates in some zones, in any order of the zones
    void in_zones(const std::vector<u32>& which, int T, std::vector<Candidate>& out) {
        out.clear();
        for (auto& m : need)
            m.held = ~0u;
        look_up(0, which.size() * 64, T);
        zones.clear();
        for (u32 z : which)
            if (may(z) && (any || f.zone_may(z)))
                zones.push_back(z);
        if (zones.empty())
            return;
        meet(f.d1, 0, T);
        put(out);
    }

private:
    std::vector<NearCol> tables;  // near.hpp: the newest event that may pass the filter in every unit of rows
    u64 unit = 64;                // rows
    // the work of one step: `zones`, for each of them 64 words per alternative (then those of `sure`, then those of the
    // filter), and which are not empty
    std::vector<u32> zones;
    std::vector<u64> words;
    std::vector<u8> live;

    size_t columns() const { return need.size() + (sure >= 0); }
    u64* words_of(size_t column, size_t i) { return &words[(column * zones.size() + i) * 64]; }
    u8* live_of(size_t column, size_t i) { return &live[column * zones.size() + i]; }

    static void merge(Ranges& v) {
        std::sort(v.begin(), v.end());
        size_t k = 0;
        for (auto& r : v) {
            if (k && v[k - 1].second >= r.first)
                v[k - 1].second = std::max(v[k - 1].second, r.second);
            else
                v[k++] = r;
        }
        v.resize(k);
    }
    // of a unit of rows
    u64 newest(u64 b) const {
        if (tables.empty())
            return s.newest.of64[b];
        u32 x = 0;
        for (const NearCol& t : tables)
            x = std::max(x, t.at(b));
        return x ? x - 1 : 0;
    }
    void take_sample(Source& x) const {
        const u64 step = std::max<u64>(1, x.rows / unit / 1024);
        u64 b = 0;
        if (g_on_disk && tables.empty())
            for (auto& r : x.loose)
                for (b = std::max(b, r.first / unit); b * unit < r.second; b += step)
                    hint(s.newest.of64 + b);
        b = 0;
        for (auto& r : x.loose)
            for (b = std::max(b, r.first / unit); b * unit < r.second; b += step)
                x.sample.push_back((u32)newest(b));
        std::sort(x.sample.rbegin(), x.sample.rend());
        x.each = (double)x.rows / unit / x.sample.size();
    }
    double cost(double rows, const Source& x, int T) const {
        const double each = s.row_events ? 5e-9 : 8e-7;
        return rows * each / (rows > 1e5 ? std::min(T, 8) : 1) + x.rows * 1e-11 + x.loose.size() * 5e-8;
    }
    double due(const Source& x, u64 from, int T) const {
        return x.low && x.low >= from ? seconds(x, floor(x, from, T), T) : 0;
    }
    // where the next stretch of loose rows ends: as far as twice the time so far goes, or at 0
    u64 floor(const Source& x, u64 from, int T) const {
        const double budget = std::max(1e-4, 2 * x.paid);
        if (x.sample.empty() || cost(x.rows, x, T) <= 2 * budget)
            return 0;
        const u64 top = std::min(from, x.low);
        if (top <= Z)
            return 0;
        size_t lo = 0, hi = x.sample.size();
        while (lo < hi) {
            const size_t mid = (lo + hi) / 2;
            if (cost(unit * x.each * (mid + 1), x, T) <= budget)
                lo = mid + 1;
            else
                hi = mid;
        }
        if (lo >= x.sample.size())
            return 0;
        return std::min((top - 1) / Z * Z, ((u64)x.sample[lo] + Z) / Z * Z);
    }
    void fill(Source& x, u64 lo, int T) {
        if (x.low <= lo)
            return;
        x.paid += seconds(x, lo, T);
        const double t0 = now();
        if (!x.found)
            x.found = EvSet::get(n);
        if (tables.empty() || !lo)
            E.fill(s, x.loose, *x.found, T, lo, x.low);
        else
            E.fill(s, newer(x.loose, lo), *x.found, T, lo, x.low);
        filled += now() - t0;
        x.low = lo;
    }
    // the units of these rows with an event from lo on that may pass the filter
    Ranges newer(const Ranges& rows, u64 lo) const {
        Ranges v;
        for (auto& r : rows)
            for (u64 b = r.first / unit; b * unit < r.second; b++) {
                if (!tables.empty() && b % Near::L2 == 0) {  // a group of blocks without such an event
                    u32 x = 0;
                    for (const NearCol& t : tables) {
                        also_read(t.top + b / Near::L2);
                        x = std::max(x, t.top[b / Near::L2]);
                    }
                    if (lo && x <= lo) {
                        b += Near::L2 - 1;
                        continue;
                    }
                }
                if (newest(b) < lo)
                    continue;
                const u64 a = std::max(r.first, b * unit), e = std::min(r.second, b * unit + unit);
                if (!v.empty() && v.back().second == a)
                    v.back().second = e;
                else
                    v.push_back({a, e});
            }
        return v;
    }

    // Chooses the sources of every alternative and looks up their next loose rows. Returns from where on all of them
    // are known
    u64 look_up(u64 from, size_t want, int T) {
        u64 low = f.d0 / Z * Z;
        const auto ready = [&](Source& x) {
            if (x.low && x.low >= from)
                fill(x, floor(x, from, T), T);
            low = std::max(low, x.low);
        };
        const auto use = [&](Need& m, size_t least) {
            const double reading =
                m.spent + (plan ? plan : want) * m.each(1e-6);  // one more source must take less than reading does
            m.used = least;
            while (m.used < m.of.size() && reading >= due(sources[m.of[m.used].source], from, T))
                m.used++;
        };
        if (sure >= 0) {
            ready(sources[sure]);
        }
        if (beside_all)
            beside.used = beside.of.size();
        else if (sure >= 0)
            use(beside, 0);
        for (size_t i = 0; (sure >= 0 || beside_all) && i < beside.used; i++)
            ready(sources[beside.of[i].source]);
        for (auto& m : need) {
            ready(sources[m.of[0].source]);
            use(m, 1);
            u32 held = 0;
            for (size_t i = 0; i < m.used; i++)
                held |= m.of[i].pieces;
            m.held &= held;
            for (size_t i = 1; i < m.used; i++)
                ready(sources[m.of[i].source]);
        }
        return low;
    }

    // The next zones before `from` that may have a candidate. Returns where they end
    u64 choose(u64 from, u64 low, int T) {
        zones.clear();
        const size_t most = std::min<u64>(most_zones, GROUP * std::max(1, T));
        u64 z = (from - 1) / Z + 1;
        for (u32 seen = 0; z > low / Z && zones.size() < most && seen < 65536; seen++) {
            z--;
            if (may(z) && (any || f.zone_may(z)))
                zones.push_back((u32)z);
        }
        most_zones = std::min<u64>(2 * most_zones, 4096);
        return std::max(z * Z, f.d0);
    }
    bool may(u64 z) const {
        const auto all = [&](const Need& m) {
            for (size_t i = 0; i < std::min(m.used, m.of.size()); i++)
                if (!sources[m.of[i].source].may(z))
                    return false;
            return true;
        };
        if (sure >= 0 && sources[sure].may(z) && all(beside))
            return true;
        if (beside_all && !all(beside))
            return false;
        for (auto& m : need)
            if (all(m))
                return true;
        return false;
    }

    // the events before `hi` that pass the filter
    bool filter(u64 z, u64 hi, u64* w) const {
        memset(w, 255, 512);
        const u64 z0 = z * Z;
        if (z0 + Z > hi || z0 < f.d0)
            for (u64 j = 0; j < 64; j++) {
                const u64 d = z0 + 64 * j;
                if (d >= hi || d + 64 <= f.d0) {
                    w[j] = 0;
                    continue;
                }
                if (d + 64 > hi)
                    w[j] &= ~0ULL >> (64 - (hi - d));
                if (d < f.d0)
                    w[j] &= ~0ULL << (f.d0 - d);
            }
        return any || f.mask(z, w);
    }
    // the candidates of every alternative in the zones
    void meet(u64 hi, u64 low, int T) {
        const size_t N = columns(), K = zones.size();
        std::atomic<bool> all{!beside.of.empty()};
        words.resize((N + 1) * K * 64);
        live.assign((N + 1) * K, 0);
        par(T, (K + GROUP - 1) / GROUP, [&](size_t p, int) {
            const size_t a = p * GROUP, k = std::min(GROUP, K - a);
            for (size_t i = a; i < a + k && g_on_disk && !any; i++)
                if (f.zone_may(zones[i]))
                    f.ask_zone(zones[i]);
            for (size_t i = a; i < a + k; i++)
                *live_of(N, i) = filter(zones[i], hi, words_of(N, i));
            for (size_t y = 0; y < N; y++) {
                memcpy(words_of(y, a), words_of(N, a), k * 512);
                memcpy(live_of(y, a), live_of(N, a), k);
                if (y == need.size()) {
                    keep(sources[sure], a, k, y);
                    for (size_t j = 0; j < beside.of.size(); j++) {
                        const Source& x = sources[beside.of[j].source];
                        if (j < beside.used || (x.low <= low && saves(beside, x, a, k, y)))
                            keep(x, a, k, y);
                        else
                            all = false;
                    }
                } else {
                    for (size_t j = 0; j < need[y].of.size(); j++) {
                        const Source& x = sources[need[y].of[j].source];
                        if (j < need[y].used || (x.low <= low && saves(need[y], x, a, k, y)))
                            keep(x, a, k, y);
                    }
                    for (size_t j = 0; beside_all && j < beside.of.size(); j++)
                        keep(sources[beside.of[j].source], a, k, y);
                }
            }
        });
        met = all && met;
    }
    // is reading the candidates that are left slower than one more source that needs no rows looked up?
    bool saves(const Need& m, const Source& x, size_t a, size_t k, size_t column) {
        u32 events = 0, open = 0;
        for (size_t i = a; i < a + k; i++)
            if (*live_of(column, i)) {
                open++;
                events += ones(words_of(column, i));
            }
        return open && events * m.each(2e-5) >= open * x.sets.size() * ZONE_SECONDS;
    }
    // zones a .. a + k of the column keep only the events of x
    void keep(const Source& x, size_t a, size_t k, size_t column) {
        static thread_local std::vector<Sets::View::At>
            at;  // where the data of each zone and set is: found first, so that the reads overlap
        const size_t V = x.sets.size();
        if (at.size() < k * V)
            at.resize(k * V);
        for (size_t i = 0; i < k; i++)
            if (*live_of(column, a + i))
                for (size_t j = 0; j < V; j++) {
                    if (x.sets[j].count(zones[a + i]))
                        x.sets[j].find(zones[a + i], at[i * V + j]);
                    else
                        at[i * V + j].n = 0;
                }
        for (size_t i = 0; i < k; i++) {
            u8& on = *live_of(column, a + i);
            if (!on)
                continue;
            u64 o[64], more[64];
            bool have = false;
            const u64 z = zones[a + i];
            if (x.found && x.found->z[z]) {
                memcpy(o, &x.found->w[z * 64], 512);
                have = true;
            }
            for (size_t j = 0; j < V; j++) {
                if (!at[i * V + j].n)
                    continue;
                x.sets[j].get(at[i * V + j], z, have ? more : o);
                if (have)
                    for (int y = 0; y < 64; y++)
                        o[y] |= more[y];
                have = true;
            }
            u64 any_left = 0, *w = words_of(column, a + i);
            if (have)
                for (int y = 0; y < 64; y++)
                    any_left |= w[y] &= o[y];
            on = any_left != 0;
        }
    }
    void put(std::vector<Candidate>& out) {
        for (size_t i = 0; i < zones.size(); i++) {
            u64 all[64] = {};
            for (size_t y = 0; y < columns(); y++)
                if (*live_of(y, i))
                    for (int j = 0; j < 64; j++)
                        all[j] |= words_of(y, i)[j];
            const u64* match = sure >= 0 && *live_of(need.size(), i) ? words_of(need.size(), i) : nullptr;
            for (int j = 63; j >= 0; j--)
                for (u64 x = all[j]; x;) {
                    const int b = 63 - __builtin_clzll(x);
                    x ^= 1ULL << b;
                    const u32 d = (u32)(zones[i] * Z + 64 * j + b);
                    if (match && match[j] >> b & 1) {
                        out.push_back({d, SURE});
                        continue;
                    }
                    for (size_t y = 0; y < need.size(); y++)
                        if (*live_of(y, i) && words_of(y, i)[j] >> b & 1)
                            out.push_back({d, need[y].id});
                }
        }
    }
};
}  // namespace ilogs_search
