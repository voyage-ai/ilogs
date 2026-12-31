// Runner::meet_newest: the newest events that meet several conditions on their text, from the events of the strings.
// The rarest condition that must hold gives candidates, newest first, a stretch at a time that grows. Whether an event
// holds another string is looked up in that string's stored set, or in the events of its rows when these are read
// faster than the texts of the candidates; only what is left is read. If the rarest has a stored set too, the zones
// where all can hold are gone through from the newest, all sets at once. Of a rare string all events are known from the
// start (pick), and the others are looked up in the index only when that is worth more than reading texts (meet_rare).
#pragma once
#include "index/zone_sets.hpp"
#include "query/answers/numbers.hpp"
#include "query/routes/newest.hpp"
#include "query/runner.hpp"

namespace ilogs_search {

struct Meeting {
    struct Clause {
        bool no;
        const Strs* x;
        size_t i;                   // its place in the query
        std::vector<ZoneAt> at;     // the stored sets of its strings
        Ranges rest;                // rows of the others,
        std::unique_ptr<Direct> D;  // through which their events are found
        Marks::P m;                 // and those found so far, down to `known`
        u64 known = ~0ULL, rows = 0;
        double read = 0;  // seconds spent on texts for it
    };
    const Runner& R;
    std::vector<u32> among;  // the only events that matter, if not empty
    std::vector<Clause> v;   // the rarest one that must hold first, those that must not at the end
    explicit Meeting(const Runner& R) : R(R) {}

    // false: no event can meet the clause
    bool add(bool no, const Strs& x, size_t i) {
        for (auto& y : x)
            if (y.empty())
                return !no;  // every event
        Clause c{no, &x, i, {}, {}, nullptr, nullptr};
        for (auto& y : x) {
            u64 lo, hi;
            if (!R.rows(y, lo, hi))
                continue;
            c.rows += hi - lo;
            if (const StTop* t = R.E->stored(lo, hi))
                c.at.emplace_back(R.E->view(t->set));
            else
                c.rest.push_back({lo, hi});
        }
        if (c.at.empty() && c.rest.empty())
            return no;
        v.push_back(std::move(c));
        return true;
    }
    void open(Clause& c) const {
        if (!c.D)
            c.D.reset(new Direct(R.s.row_events, R.q.f, R.s.newest.of64, R.s.newest.of4096, c.rest, R.q.T));
    }
    // all events of the rows of c from `cut` on, below `upto`
    void find(Clause& c, u64 cut, u64 upto) const {
        open(c);
        if (!c.m)
            c.m = Marks::get(R.n);
        const double t0 = switches().trace ? now() : 0;
        if (cut > R.q.f.d0 && c.D->cost(cut) > .4 * c.D->cost(R.q.f.d0))
            cut = R.q.f.d0;  // one pass over all rows takes hardly longer
        c.D->more(cut, upto, *c.m);
        if (switches().trace)
            fprintf(stderr, "[rows of %d of %lu: %zu blocks from %lu, %.3f ms] ", (int)(&c - v.data()), c.rows,
                    c.D->opened, cut, (now() - t0) * 1e3);
        c.known = std::min(c.known, cut);
    }

    // those of the events `among` that are in the rows of c. (Marks of all events in the rows would each touch a zone
    // of their own when a segment has many)
    void find_among(Clause& c) const {
        const Marks::P want = Marks::get(R.n);
        for (u32 x : among)
            want->add(x);
        c.m = Marks::get(R.n);
        constexpr u64 PIECE = 4096;
        Ranges piece;
        for (auto& r : c.rest)
            for (u64 a = r.first; a < r.second; a += PIECE)
                piece.push_back({a, std::min(r.second, a + PIECE)});
        const int T = c.rows * cost::ROW_READ_S < cost::MEET_THREADS_S ? 1 : R.q.T;
        par(T, piece.size(), [&](size_t i, int) {
            static thread_local std::vector<u32> d;
            R.s.docs_bag(&piece[i], 1, d);
            for (u32 x : d)
                if (want->z[x >> 12] && want->has(x))
                    c.m->add_shared(x);
        });
        c.known = 0;
        if (switches().trace)
            fprintf(stderr, "[%zu events among %lu rows of %d] ", among.size(), c.rows, (int)(&c - v.data()));
    }

    // adds the events of zone z in the stored sets of c to m; in: only of these
    void sets_of(Clause& c, u64 z, u64* m, const u64* in) {
        uint16_t p[64], few[64];
        u32 k = 0;
        if (in) {
            for (int j = 0; j < 64; j++)
                m[j] &= in[j];
            if (ones(in) <= 64)
                for (u64 g = nonzero(in); g; g &= g - 1)
                    for (u64 x = in [__builtin_ctzll(g)]; x; x &= x - 1)
                        few[k++] = (uint16_t)(64 * __builtin_ctzll(g) + __builtin_ctzll(x));
        }
        const u32 all = (u32)std::min<u64>(4096, R.n - z * 4096);
        for (auto& y : c.at) {
            Sets::View::At a;
            y.find(z, a);
            if (!a.n)
                continue;
            if (!k) {
                y.v.add(a, z, m);
                continue;
            }
            memcpy(p, few, 2 * k);
            const u32 h = ZoneSets::hits_of(p, k, a, all, room);
            for (u32 i = 0; i < h; i++)
                m[p[i] >> 6] |= 1ULL << (p[i] & 63);
        }
        if (in && !k)
            for (int j = 0; j < 64; j++)
                m[j] &= in[j];
    }

    // which of the events d[0, k), all of one zone, have a string of c with a stored set
    u64 stored(Clause& c, const u32* d, u32 k, const Sets::View::At* a, u32 all) {
        uint16_t p[64];
        u64 is = 0;
        for (size_t i = 0; i < c.at.size(); i++) {
            if (!a[i].n)
                continue;
            u32 m = k;
            for (u32 j = 0; j < k; j++)
                p[j] = d[j] & 4095;
            if (k <= ZoneSum::FOLLOW)
                m = ZoneSets::hits_of(p, k, a[i], all, room);
            else {
                ZoneSets::bits(a[i], 0, all, bits);
                m = ZoneSets::keep_in(p, k, bits);
            }
            for (u32 j = 0, y = 0; y < m; j++)
                if ((d[j] & 4095) == p[y]) {
                    is |= 1ULL << j;
                    y++;
                }
        }
        return is;
    }
    // keeps the events that hold (or, no, do not hold) a string of c, as far as sets and marks tell
    void keep(Clause& c, std::vector<u32>& d) {
        const size_t k = c.at.size(), nd = d.size();
        size_t zs = 0;
        begin.clear();
        for (size_t i = 0; i < nd; i++)
            if (!i || d[i] >> 12 != d[i - 1] >> 12 || i - begin.back() == 64) {
                begin.push_back((u32)i);
                for (auto& y : c.at)
                    for (int l = 0; l < y.v.n; l++)
                        hint(&y.v.entry(l, (d[i] >> 12) / Sets::PER));
            }
        zs = begin.size();
        begin.push_back((u32)nd);
        if (ring.size() < zs * k)
            ring.resize(zs * k);
        for (size_t i = 0; i < zs; i++)
            for (size_t j = 0; j < k; j++)
                c.at[j].find(d[begin[i]] >> 12, ring[i * k + j]);
        size_t o = 0;
        for (size_t i = 0; i < zs; i++) {
            const u32 a = begin[i], n = begin[i + 1] - a;
            const u64 z = d[a] >> 12;
            u64 is = stored(c, &d[a], n, ring.data() + i * k, (u32)std::min<u64>(4096, R.n - z * 4096));
            if (c.m && c.m->z[z])
                for (u32 j = 0; j < n; j++)
                    is |= (u64)c.m->has(d[a + j]) << j;
            for (u32 j = 0; j < n; j++) {
                const u32 x = d[a + j];
                d[o] = x;
                o += (is >> j & 1) != c.no;
            }
        }
        d.resize(o);
    }
    // The first events of a source that meet all conditions but that of the first clause, up to `want`, go to out.
    // first: those before this clause, and the filter, are met. All events are at least `cut` and below `upto`.
    // next(n, some): the next n events or some more, newest first; false: there are none. all: how many it has, about
    template <class S>
    void check(S next, double all, u64 cut, u64 upto, size_t want, std::vector<u64>& out, Runner::Th& t,
               size_t first = 1) {
        later.clear();
        for (size_t step = 32; out.size() < want;) {
            if (!later.empty()) {
                some.swap(later);
                later.clear();
            } else {
                if (!next(step, some))
                    break;
                step *= 4;
                all -= some.size();
                if (first == 1 && (R.q.f.k != Filt::ALL || R.q.f.dead))
                    some.erase(std::remove_if(some.begin(), some.end(), [&](u32 x) { return !R.q.f.test(x); }),
                               some.end());
            }
            std::vector<Clause*> read;
            for (size_t j = first; j < v.size() && !some.empty(); j++)
                if (v[j].rest.empty())
                    keep(v[j], some);
            bool lists = false;
            for (size_t j = first; j < v.size() && !some.empty(); j++) {
                Clause& c = v[j];
                if (c.rest.empty())
                    continue;
                if (c.known > cut) {
                    // Texts are read until that took as long as the rows of c would take, then these are read: at most
                    // about twice the time of the better way, whatever the strings are. Sooner, if it will take much
                    // longer, going by the texts read so far and how many of them were found
                    double rows = cost::MEET_OPEN_S;
                    if (!among.empty())
                        rows = c.rows * cost::ROW_READ_S;
                    else if (c.read + reading(some, some.size(), lists) > rows) {
                        open(c);
                        rows = c.D->cost(cut);
                    }
                    size_t k = some.size();
                    const double left = std::min(all + k, (want - out.size()) * (tried + 10.0) / (found + 1.0));
                    if (tried && left / tried * read_s > 2 * rows)
                        k = 0;
                    while (k && c.read + reading(some, k, lists) > rows)
                        k /= 2;
                    if (k) {
                        later.insert(later.begin(), some.begin() + k, some.end());
                        some.resize(k);
                        read.push_back(&c);
                        continue;
                    }
                    if (!among.empty())
                        find_among(c);
                    else
                        find(c, cut, upto);
                }
                keep(c, some);
            }
            if (read.empty()) {
                for (size_t j = 0; j < some.size() && out.size() < want; j++)
                    out.push_back(some[j]);
                continue;
            }
            const double t0 = now();
            const size_t had = out.size();
            reading(some, some.size(), lists);
            if (lists) {
                parts(some, read, out);
                listed_s += now() - t0;
                listed += whole_s;
            } else
                whole(some, read, want, out, t);
            const double s = now() - t0;
            if (switches().trace)
                fprintf(stderr, "[read %zu, %.3f ms, all of them about %.3f] ", some.size(), s * 1e3, whole_s * 1e3);
            for (auto* c : read)
                c->read += s;
            read_s += s;
            tried += some.size();
            found += out.size() - had;
        }
    }

    // the same for a list of events
    void check(const std::vector<u32>& d, u64 cut, u64 upto, size_t want, std::vector<u64>& out, Runner::Th& t,
               size_t first = 1) {
        size_t i = 0;
        check(
            [&](size_t n, std::vector<u32>& o) {
                const size_t e = std::min(d.size(), i + n);
                o.assign(d.begin() + i, d.begin() + e);
                i = e;
                return !o.empty();
            },
            (double)d.size(), cut, upto, want, out, t, first);
    }

    static u64 bytes(const Runner& R, u64 d) {
        return (d + 1 < R.n ? R.s.doc_start[d + 1] : R.s.h.n) - R.s.doc_start[d];
    }
    // The strings that the choices of a query have beyond one each: an event without a match is searched for all of
    // them
    static double further_strings(const Runner& R) {
        size_t n = 0;
        for (size_t i = 0; i < R.q.all.size(); i++)
            if ((int)i != R.drv && !R.q.all[i].empty())
                n += R.q.all[i].size() - 1;
        return (double)n;
    }
    // to read so many events with so many bytes, about
    static double seconds(double events, double bytes, double further) {
        return events * (cost::MEET_TEXT_S + further * cost::MEET_NEXT_S) +
               bytes * (cost::MEET_BYTE_S + further * cost::MEET_NEXT_BYTE_S);
    }
    static void ahead(const Runner& R, u64 d) {
        if (R.s.text.z)
            return;  // compressed: nothing to ask for ahead
        const u64 a = R.s.doc_start[d] + 1;
        const auto& B = R.s.text.base;
        const size_t b = R.s.text.part_of(a);
        if (a + 640 <= B[b + 1])
            for (int l = 0; l < 10; l++)
                hint(R.s.text.addr(a) + 64 * l);
    }

private:
    // reads the texts of the events d
    void whole(const std::vector<u32>& d, const std::vector<Clause*>& read, size_t want, std::vector<u64>& out,
               Runner::Th& t) const {
        Query left;
        for (auto* c : read)
            if (c->no)
                left.none.insert(left.none.end(), c->x->begin(), c->x->end());
            else
                left.all.push_back(*c->x);
        const Runner r(R.s, R.C, left, R.G, R.E);
        for (size_t j = 0; j < std::min<size_t>(4, d.size()); j++)
            ahead(R, d[j]);
        for (size_t j = 0; j < d.size() && out.size() < want; j++) {
            if (j + 4 < d.size())
                ahead(R, d[j + 4]);
            if (r.text_ok(d[j], -1, t))
                out.push_back(d[j]);
        }
    }
    // the same through the lists of 3 bytes, which leave out most events, and most parts of long ones
    void parts(const std::vector<u32>& d, const std::vector<Clause*>& read, std::vector<u64>& out) {
        if (!gate)
            gate.reset(new Gate(R.s, *R.G, R.q.all, R.q.none));
        const Marks::P m = Marks::get(R.n);
        for (u32 x : d)
            m->add(x);
        std::vector<char> have(R.q.all.size(), 1), haven(R.q.none.size(), 1);
        for (auto* c : read)
            (c->no ? haven : have)[c->i] = 0;
        Scan S(*gate, R.q.f, R.C.n, {{m.get(), false}}, have, haven);
        u64 from = (u64)d[0] + 1;
        R.newest(S, *gate, from, d.back(), out, d.size() < cost::MEET_THREADS ? 1 : R.q.T, 1e9, 1);
    }
    std::unique_ptr<Gate> gate;
    // seconds: all of some events, about; through the lists so far, and what all of these would have taken
    double whole_s = 0, listed_s = 0, listed = 0;
    const double further = further_strings(R);
    double read_s = 0, tried = 0, found = 0;  // of all texts read: seconds, events, those that hold
    std::vector<u32> begin, some, later;
    std::vector<Sets::View::At> ring;
    Places room;
    alignas(64) u64 bits[64];
    // seconds to read the first k of d, about; lists: through the lists. What these save depends on how rare the pieces
    // of the strings are: nothing at first, then as much as with the events so far
    double reading(const std::vector<u32>& d, size_t k, bool& lists) {
        const u64* const at = R.s.doc_start;
        for (size_t i = 0; i < k; i++)
            hint(at + d[i]);
        u64 sum = 0;
        for (size_t i = 0; i < k; i++)
            sum += bytes(R, d[i]);
        whole_s = seconds((double)k, (double)sum, further);
        lists = R.G && R.G->h && (k >= cost::MEET_LISTS || whole_s > 2 * cost::MEET_LISTS * cost::MEET_TEXT_S);
        return !lists ? whole_s : whole_s * (listed_s + cost::MEET_LISTS_S) / (listed + cost::MEET_LISTS_S);
    }
};

// The same as meet_newest when the driving clause has few rows, so that all its events are at hand. Of the others only
// the numbers of their matches are known. Texts are read before anything is looked up: while they match, for as long as
// looking up would take, and on to the end if the rest does not take longer than that
inline void Runner::meet_rare(Out& o, u64 from) const {
    const Filt& f = q.f;
    const bool test = f.k != Filt::ALL || f.dead;
    std::vector<u64> d = locate_docs();  // newest first
    d.erase(std::remove_if(d.begin(), d.end(), [&](u64 x) { return x < f.d0 || x >= from; }), d.end());
    // seconds to look up the other strings, and for what that gives: rows, or (as many rows have, see sets.hpp) a
    // stored set, in which each event of d is looked for
    double other = 0;
    const double stored = std::max(s.h.n / 200000., n / 2048.);
    const auto add = [&](const std::string& x) {
        other += 1e-9 * (x.size() * cost::STEP_NS + cost::TO_EVENTS_NS);
    };
    for (size_t i = 0; i < q.all.size(); i++) {
        if ((int)i == drv)
            continue;
        for (auto& x : q.all[i])
            add(x);
        other += cost::MEET_OPEN_S + (occ_of[i] >= stored * q.all[i].size() ? 1e-9 * d.size() * cost::EVENT_OPEN_NS
                                                                            : occ_of[i] * cost::ROW_READ_S);
    }
    for (auto& x : q.none) {
        add(x);
        other += cost::MEET_OPEN_S + 1e-9 * d.size() * cost::EVENT_OPEN_NS;
    }
    if (switches().small)
        other = 0;
    const double further = Meeting::further_strings(*this);
    const auto rest_is_little = [&](size_t i) {
        if (test)
            d.erase(std::remove_if(d.begin() + i, d.end(), [&](u64 x) { return !f.test(x); }), d.end());
        double left = 0;
        for (; i < d.size() && left <= other; i++)
            left += Meeting::seconds(1, (double)Meeting::bytes(*this, d[i]), further);
        return left <= other;
    };
    const double t0 = now();
    const size_t had = o.top.size();
    bool all = false;
    Th t;
    size_t i = 0, read = 0;
    for (size_t j = 0; j < std::min<size_t>(4, d.size()); j++)
        Meeting::ahead(*this, d[j]);
    for (; i < d.size() && o.top.size() < q.k; i++) {
        if (test && !all && !f.test(d[i]))
            continue;
        if (!all) {  // (strings that have nothing to do with each other are seldom together: as in stored_newest)
            const double long_s = Meeting::seconds(0, (double)Meeting::bytes(*this, d[i]), further);
            const bool enough = read >= cost::MEET_MISSES + 2 * (o.top.size() - had) ||
                                ((read % 4 == 0 || long_s > cost::MEET_TEXT_S) && now() - t0 + long_s > other);
            if (enough && !(all = rest_is_little(i)))
                break;
        }
        if (i + 4 < d.size())
            Meeting::ahead(*this, d[i + 4]);
        read++;
        if (text_ok(d[i], drv, t))
            o.top.push_back(d[i]);
    }
    if (switches().trace)
        fprintf(stderr, "[read %zu of %zu, %.3f ms; looking up %.3f] ", i, d.size(), (now() - t0) * 1e3, other * 1e3);
    if (i == d.size() || o.top.size() >= q.k)
        return;
    Meeting M(*this);
    M.v.push_back({false, &q.all[drv], (size_t)drv, {}, {}, nullptr, nullptr});
    std::vector<Strs> alone(q.none.size());
    for (size_t j = 0; j < q.all.size(); j++)
        if ((int)j != drv && !M.add(false, q.all[j], j))
            return;
    std::sort(M.v.begin() + 1, M.v.end(), [](auto& a, auto& b) { return a.rows < b.rows; });
    for (size_t j = 0; j < q.none.size(); j++) {
        alone[j] = {q.none[j]};
        if (!M.add(true, alone[j], j))
            return;
    }
    for (auto& c : M.v)
        c.read = now() - t0;
    M.among.assign(d.begin() + i, d.end());
    M.check(M.among, 0, n, q.k, o.top, t);
}

// adds events below `from` to o.top
inline void Runner::meet_newest(Out& o, u64 from) const {
    const Filt& f = q.f;
    o.plan += "+meet";
    if (total <= cost::MEET_ALL_ROWS)
        return meet_rare(o, from);
    Meeting M(*this);
    for (size_t i = 0; i < q.all.size(); i++)
        if (!M.add(false, q.all[i], i))
            return;
    std::sort(M.v.begin(), M.v.end(), [](auto& a, auto& b) { return a.rows < b.rows; });
    std::vector<Strs> alone;
    alone.reserve(q.none.size());
    for (size_t i = 0; i < q.none.size(); i++) {
        alone.push_back({q.none[i]});
        if (!M.add(true, alone.back(), i))
            return;
    }
    auto& A = M.v[0];
    std::vector<u32> d;
    Th t;
    const u64 d0 = f.d0;
    const double t0 = now();
    if (!A.rest.empty()) {
        M.open(A);
        u64 stop = ~0ULL;
        const bool few = f.est < 1.0 / 64;  // events of a zone that pass the filter
        for (double b = cost::MEET_FIRST_S; from > d0; b *= 4) {
            u64 cut = A.D->reach(from, d0, b);
            if (cut >= from)
                continue;
            M.find(A, cut, from);
            cut = std::min(cut, std::max(A.known, d0));
            u64 z = ((from - 1) >> 12) + 1;
            const auto events = [&](size_t want, std::vector<u32>& d) {
                d.clear();
                if (q.T > 1 && now() - t0 > cost::MEET_LONG_S) {
                    stop = z;
                    return false;
                }
                while (z > cut >> 12 && d.size() < want) {
                    z--;
                    const bool found = A.m->z[z];
                    bool any = found;
                    for (auto& y : A.at)
                        any |= y.count(z) != 0;
                    for (size_t i = 1; i < M.v.size() && any; i++) {  // what is known of the others already
                        const auto& c = M.v[i];
                        any = c.no || !c.at.empty() || c.known > cut || c.m->z[z];
                    }
                    if (!any || !f.zone_may(z))
                        continue;
                    alignas(64) u64 m[64], w[64];
                    const bool test = (f.k != Filt::ALL || f.dead) && !f.zone_all(z);
                    if (test && few) {  // first which events pass: the strings are looked for in those
                        every(z, w);
                        within(z, cut, from, w);
                        if (!f.mask(z, w))
                            continue;
                    }
                    if (found)
                        memcpy(m, &A.m->w[z * 64], 512);
                    else
                        memset(m, 0, 512);
                    M.sets_of(A, z, m, test && few ? w : nullptr);
                    for (size_t i = 1; i < M.v.size(); i++) {
                        const auto& c = M.v[i];
                        if (!c.no && c.at.empty() && c.known <= cut)
                            for (int j = 0; j < 64; j++)
                                m[j] &= c.m->w[z * 64 + j];
                    }
                    // many: by zones what check() does event by event
                    if (ones(m) > cost::MEET_LISTS) {
                        if (test && !few && !f.mask(z, m))
                            continue;
                        for (size_t i = 1; i < M.v.size(); i++) {
                            auto& c = M.v[i];
                            if (c.at.empty() || (!c.no && !c.rest.empty()))
                                continue;
                            memset(w, 0, 512);
                            M.sets_of(c, z, w, nullptr);
                            for (int j = 0; j < 64; j++)
                                m[j] &= c.no ? ~w[j] : w[j];
                        }
                    }
                    for (u64 y = nonzero(m); y;) {
                        const int i = 63 - __builtin_clzll(y);
                        y ^= 1ULL << i;
                        for (u64 x = m[i]; x;) {
                            const int j = 63 - __builtin_clzll(x);
                            x ^= 1ULL << j;
                            const u64 e = z * 4096 + 64 * i + j;
                            if (e >= cut && e < from)
                                d.push_back((u32)e);
                        }
                    }
                }
                return !d.empty();
            };
            M.check(events, 48.0 * A.D->opened + A.D->few.size(), cut, from, q.k, o.top, t);
            if (o.top.size() >= q.k)
                return;
            if (stop != ~0ULL) {                                       // all threads from here
                exact(o, std::min(from, std::max(stop * 4096, cut)));  // the last zone was read down to cut only
                return;
            }
            from = cut;
        }
        return;
    }
    // the rarest has a stored set: zone by zone
    size_t sets = 0, known = 1;  // clauses whose strings all have one come first
    std::stable_sort(M.v.begin() + 1, M.v.end(), [](auto& a, auto& b) { return a.rest.empty() > b.rest.empty(); });
    while (known < M.v.size() && M.v[known].rest.empty())
        known++;
    for (size_t i = 0; i < known; i++)
        sets += M.v[i].at.size();
    constexpr size_t AHEAD = 4;
    std::vector<Sets::View::At> at(sets * 8);
    u64 zs[8];
    std::vector<std::vector<ZonePart>> P(known);
    std::unique_ptr<ZoneSum> S(new ZoneSum);
    std::vector<size_t> order;  // of the clauses: those that must hold first
    for (int no = 0; no < 2; no++)
        for (size_t i = 0; i < known; i++)
            if (M.v[i].no == no)
                order.push_back(i);
    size_t must = 0;
    for (size_t i : order)
        must += !M.v[i].no;
    u64 line = (from - 1) / 4096 / Sets::PER + 1;
    u32 in = 0;  // zones of the line that are left
    const u64 z0 = d0 >> 12, z1 = (from - 1) >> 12;
    size_t a = 0, e = 0;
    const auto next = [&] {
        for (;;) {
            while (!in) {
                if (line == 0 || line * Sets::PER <= z0)
                    return;
                line--;
                in = 0x3FFF;
                for (size_t i = 0; i < must; i++) {
                    u32 x = 0;
                    for (auto& y : M.v[order[i]].at) {
                        const StDir& l = y.v.entry(0, line);
                        x |= zones_with(l);
                        hint(&l - 4);
                    }
                    in &= x;
                }
            }
            const int j = 31 - __builtin_clz(in);
            in ^= 1u << j;
            const u64 z = line * Sets::PER + j;
            if (z > z1 || z < z0 || !f.zone_may(z))
                continue;
            zs[e & 7] = z;
            Sets::View::At* x = &at[(e & 7) * sets];
            for (size_t i = 0; i < known; i++)
                for (auto& y : M.v[i].at)
                    y.find(z, *x++);
            e++;
            return;
        }
    };
    for (size_t i = 0; i < AHEAD; i++)
        next();
    for (; a < e; next()) {
        if (q.T > 1 && a % 256 == 255 && now() - t0 > cost::MEET_THREADS_S) {
            exact(o, zs[a & 7] * 4096 + 4096);
            return;
        }
        const u64 z = zs[a & 7];
        const Sets::View::At* x = &at[(a++ & 7) * sets];
        S->all = (u32)std::min<u64>(4096, n - z * 4096);
        for (size_t i = 0; i < known; i++) {
            auto& p = P[std::find(order.begin(), order.end(), i) - order.begin()];
            p.clear();
            for (size_t j = 0; j < M.v[i].at.size(); j++, x++)
                if (x->n)
                    p.push_back({x, nullptr, 0});
        }
        alignas(64) u64 m[64];
        every(z, m);
        if (z == z0 || z == z1)
            within(z, d0, from, m);
        if (!zone_bits(*S, P, must, m))
            continue;
        if ((f.k != Filt::ALL || f.dead) && !f.zone_all(z) && !f.mask(z, m))
            continue;
        d.clear();
        const size_t want = known < M.v.size() ? ~0ULL : q.k - o.top.size();
        for (int i = 63; i >= 0 && d.size() < want; i--)
            for (u64 y = m[i]; y && d.size() < want;) {
                const int j = 63 - __builtin_clzll(y);
                y ^= 1ULL << j;
                d.push_back((u32)(z * 4096 + 64 * i + j));
            }
        if (known == M.v.size())
            o.top.insert(o.top.end(), d.begin(), d.end());
        else
            M.check(d, z * 4096, std::min(from, z * 4096 + 4096), q.k, o.top, t, known);
        if (o.top.size() >= q.k)
            return;
    }
}

}  // namespace ilogs_search
