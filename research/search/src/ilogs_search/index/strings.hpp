#pragma once
#include "index/shard.hpp"

namespace ilogs_search {

// ---- many strings at a time
// One thread advances G backward searches in turn, half a step each (Shard::fetch_step, count_step), and fetches ahead
// what each needs next, so that their waits for memory overlap. Same result as Shard::find.
struct Task {
    const Shard* sh;
    const u8* q;
    uint32_t k;    // bytes of q still to step over
    bool fetched;  // the blocks of this step were asked for
    u64 lo, hi;
    size_t out;
    uint32_t run = 0;
};

static inline void task_prefetch(const Task& t) {
    if (!t.fetched) {
        const u8 c = t.q[t.k - 1];
        t.sh->bwt.fetch_counts(c, t.lo);
        t.sh->bwt.fetch_counts(c, t.hi);
    }
}

// false: the task is finished (count in t.hi - t.lo, or empty). With early = true a task whose range got small is
// finished by comparing in the text (count stored as hi - lo with lo = 0).
static inline bool task_step(Task& t, bool early = false) {
    const Header& h = t.sh->h;
    const u8 c = t.q[t.k - 1];
    if (!t.fetched) {
        t.sh->fetch_step(c, t.lo, t.hi);
        t.fetched = true;
        return true;
    }
    t.sh->count_step(c, t.lo, t.hi);
    t.lo += h.C[c];
    t.hi += h.C[c];
    if (t.lo >= t.hi) {
        t.lo = t.hi = 0;
        return false;
    }
    if (--t.k == 0)
        return false;
    t.run = t.hi - t.lo <= 4 ? t.run + 1 : 0;
    if (early && t.sh->early(t.lo, t.hi, t.k, t.run)) {
        t.hi = t.sh->verify(t.q, t.k, t.lo, t.hi);
        t.lo = 0;
        return false;
    }
    const u8 c2 = t.q[t.k - 1];
    if (!t.sh->occurs(c2)) {
        t.lo = t.hi = 0;
        return false;
    }
    t.fetched = false;
    return true;
}

// false: already finished (empty query: all rows; one character or absent last character: C range)
static inline bool task_init(Task& t, size_t m) {
    const Header& h = t.sh->h;
    t.fetched = false;
    if (m == 0) {
        t.lo = 0;
        t.hi = h.n;
        t.k = 0;
        return false;
    }
    t.k = (uint32_t)t.sh->start(t.q, m, t.lo, t.hi);
    if (t.lo >= t.hi) {
        t.lo = t.hi = 0;
        return false;
    }
    if (t.k == 0)
        return false;
    if (!t.sh->occurs(t.q[t.k - 1])) {
        t.lo = t.hi = 0;
        return false;
    }
    return true;
}

// run tasks with up to G in flight; done(task) is called for every finished task
template <class Next, class Done> static inline void run_tasks(int G, bool early, Next next, Done done) {
    std::vector<Task> act;
    act.reserve(G);
    Task t;
    for (;;) {
        while ((int)act.size() < G && next(t)) {
            if (task_init(t, t.k)) {
                task_prefetch(t);
                act.push_back(t);
            } else
                done(t);
        }
        if (act.empty())
            return;
        for (size_t j = 0; j < act.size();) {
            if (task_step(act[j], early)) {
                task_prefetch(act[j]);
                j++;
            } else {
                done(act[j]);
                act[j] = act.back();
                act.pop_back();
            }
        }
    }
}

// ---- one string
static inline Shard::Hits search2(const Shard& s, const u8* q, size_t m);
// long patterns with the anchor table: rare ones from its entries at once, common ones from the heavy-string tree, the
// rest from the entries or, when those are too many, the FM-index
static inline u64 count_anchor(const Shard& s, const u8* q, size_t m) {
    static thread_local std::vector<u64> pos;
    Anchors::Run a, b;
    u64 c, p;
    s.anchors.probe(q, m, a, b);
    if (a.n > g_params.anchor_few && g_params.tree && s.ht_count(q, m, c, p))
        return c;
    if (s.an_check(q, m, a, b, pos, cost::anchor_checks(m)))
        return pos.size();
    return s.search(q, m).count();
}
// different events, newest first. From 100 on by 3 passes over 9 bits each (5 us for 1,000 events, std::sort 25)
template <class V> static inline void newest_first(V& d) {
    const size_t n = d.size();
    typedef typename V::value_type X;
    u64 any = 0;
    for (X x : d)
        any |= x;
    if (n < 100 || any >> 27)
        std::sort(d.begin(), d.end(), std::greater<X>());
    else {
        static thread_local V t;
        t.resize(n);
        uint32_t c[3][512] = {};
        for (X x : d) {
            c[0][x & 511]++;
            c[1][x >> 9 & 511]++;
            c[2][x >> 18]++;
        }
        for (auto& h : c) {
            uint32_t a = 0;
            for (int i = 512; i-- > 0;) {
                const uint32_t y = h[i];
                h[i] = a;
                a += y;
            }
        }
        X *a = d.data(), *b = t.data();
        for (int k = 0; k < 3; k++) {
            for (size_t i = 0; i < n; i++)
                b[c[k][a[i] >> 9 * k & 511]++] = a[i];
            std::swap(a, b);
        }
        d.swap(t);
    }
    d.erase(std::unique(d.begin(), d.end()), d.end());
}
// One string by the fastest way there is: anchors (long ones), the table of starts, the tree of common strings,
// backward search. rec: also the tree's slot of a common string
struct One {
    u64 occ = 0;
    const HtSlot* z = nullptr;
    Shard::Hits H;                  // not set when only the tree answered
    long long docs = -1;            // on a disk, if listed.bin tells: its events,
    const EvRec* listed = nullptr;  // and the record of a common string
    const EvRec* record(const Shard& s) const { return listed ? listed : s.record(z); }
};
static inline void find_one(const Shard& s, const u8* q, size_t m, bool rec, One& o) {
    u64 pos;
    o.occ = 0;
    o.z = nullptr;
    o.H.lo = o.H.hi = 0;
    o.H.direct = false;
    o.H.pos.clear();
    o.H.docs.clear();
    o.docs = -1;
    o.listed = nullptr;
    if (Listing::Hit x; s.listed && g_params.tree == 1 && m && s.by_list(q, m, x, o.H)) {
        if (x.found) {
            o.H.lo = x.lo;
            o.H.hi = x.hi;
            o.docs = x.docs;
            if (x.record != Listing::NO_RECORD)
                o.listed = s.tree.at(x.record);
        } else
            o.H.direct = !o.H.pos.empty();
        o.occ = o.H.count();
        return;
    }
    if (g_params.tree != 1 || !m) {
        o.H = search2(s, q, m);
        o.occ = o.H.count();
        if (rec && s.tree)
            o.z = s.ht_find(q, m, o.occ, pos);
        return;
    }
    if (s.an_fits(q, m)) {
        Anchors::Run a, b;
        s.anchors.probe(q, m, a, b);
        if (a.n > g_params.anchor_few && (o.z = s.ht_find(q, m, o.occ, pos)))
            return;
        if (s.an_check(q, m, a, b, o.H.pos, cost::anchor_checks_or_steps(m))) {
            o.H.direct = true;
            o.occ = o.H.pos.size();
            return;
        }
        o.H = s.search(q, m);
        o.occ = o.H.count();
        return;
    }
    const bool part = s.parts_fit(q, m);
    if (part && s.by_part(q, m, o.H.pos)) {
        o.H.direct = true;
        o.occ = o.H.pos.size();
        return;
    }
    bool tree = s.tree && (rec || m >= 2);
    const u64 T = s.tree ? s.tree.header->T : 0;
    if (s.starts && m >= 4 && !s.text.z) {
        u32 L;
        Starts::Hit x;
        // the text is compared only where the entry is of use
        const auto whole = [&](const Starts::Hit& x, u32 l) {
            return l == m && (x.n < T || !rec || !tree);
        };
        const auto rare = [&](const Starts::Hit& x, u32 l) {
            return !whole(x, l) && tree && x.n < T;
        };
        if (s.starts.find(q, m, L, x, [&](const Starts::Hit& x, u32 l) {
                const bool w = whole(x, l), r = rare(x, l);
                if (g_on_disk && (w || r)) {  // what comes next, with the text
                    s.text.fetch(x.at);
                    if (r)
                        s.fetch_step(q[m - l - 1], x.lo, x.lo + x.n);
                    else if (rec && s.row_events)
                        s.row_events.ask(x.lo, x.n);
                }
                return !(w || r) || s.text.eq(x.at, q + m - l, l);
            })) {
            if (whole(x, L)) {
                o.H.lo = x.lo;
                o.H.hi = o.H.lo + x.n;
                o.occ = x.n;
                return;
            } else if (rare(x, L))
                tree = false;
        } else if (g_on_disk && tree && s.starts.all_from(T) && s.tables.last3(q, m) < Starts::MOST)
            tree = false;  // its last 4 bytes already have fewer rows
    }
    if (tree && (rec || m > 8) && (o.z = s.ht_find(q, m, o.occ, pos)))
        return;
    o.H = s.search(q, m, true, !part);
    o.occ = o.H.count();
}
static inline u64 count2(const Shard& s, const u8* q, size_t m) {
    if (g_params.tree == 1) {
        static thread_local One o;
        find_one(s, q, m, false, o);
        return o.occ;
    }
    if (s.an_fits(q, m))
        return count_anchor(s, q, m);
    if (g_params.tree == 2 && s.tree)
        return s.search(q, m).count();
    return search2(s, q, m).count();
}
// Shard::search, for long strings after the anchor table
static inline Shard::Hits search2(const Shard& s, const u8* q, size_t m) {
    Shard::Hits H;
    if (s.an_fits(q, m)) {
        Anchors::Run a, b;
        s.anchors.probe(q, m, a, b);
        if (s.an_check(q, m, a, b, H.pos, cost::anchor_checks(m))) {
            H.direct = true;
            return H;
        }
        H.pos.clear();
    }
    return s.search(q, m);
}

// Counts of a block of queries on one shard by one thread, as count2 but with G queries in flight: the lookups of the
// tree advance in turn, each fetching its next slot (or text line) ahead, so the waits of different queries overlap;
// the others go through interleaved backward searches. Adds to cnt[].
struct BQ {
    const u8* q;
    uint32_t m;
};
static inline void count_block(const Shard& s, const BQ* Q, size_t n, int G, u64* cnt) {
    std::vector<uint32_t> rest;
    rest.reserve(n);
    const bool ht = s.tree && g_params.tree && !s.text.z;
    if (!ht)
        for (size_t i = 0; i < n; i++)
            rest.push_back((uint32_t)i);
    else {
        struct W {
            uint32_t i, a, b, f, have, last;
            u64 h;
            const HtSlot* z;
            std::array<u64, HT_MAXD / 8 + 1> st;
        };
        std::vector<W> w(G);
        std::vector<uint32_t> act;
        size_t nx = 0;
        auto ask = [&](W& x) {  // choose the next prefix length, hash it, fetch its slot
            const BQ& q = Q[x.i];
            x.last = x.a >= x.b;
            x.f = x.last ? x.a + 1 : fattest(x.a, x.b);
            for (; x.have < x.f / 8; x.have++) {
                u64 v;
                memcpy(&v, q.q + 8 * x.have, 8);
                x.st[x.have + 1] = ht_mix(x.st[x.have], v);
            }
            x.h = ht_tail(x.st[x.f / 8], q.q, x.f);
            hint(&s.tree.slots[s.tree.slot_of(x.h)]);
        };
        auto next = [&](W& x) {
            while (nx < n) {
                const uint32_t i = (uint32_t)nx++;
                if (s.an_fits(Q[i].q, Q[i].m)) {
                    cnt[i] += count_anchor(s, Q[i].q, Q[i].m);
                    continue;
                }
                if (Q[i].m <= 8 || Q[i].m > s.tree.header->maxd) {
                    rest.push_back(i);
                    continue;
                }
                x.i = i;
                x.a = 0;
                x.b = Q[i].m;
                x.have = 0;
                x.z = nullptr;
                x.st[0] = 0x243F6A8885A308D3ULL;
                ask(x);
                return true;
            }
            return false;
        };
        for (int g = 0; g < G; g++)
            if (next(w[g]))
                act.push_back(g);
        while (!act.empty()) {
            for (size_t j = 0; j < act.size();) {
                W& x = w[act[j]];
                const uint32_t m = Q[x.i].m;
                bool done = false;
                if (x.z) {  // text line fetched: confirm
                    const u64 p = x.z->b & ((1ULL << 36) - 1);
                    if (s.text.eq(p, Q[x.i].q, m))
                        cnt[x.i] += ((x.z->a & 255) << 28) | (x.z->b >> 36);
                    else
                        rest.push_back(x.i);
                    done = true;
                } else {
                    const HtSlot* z = s.tree.probe(x.h);
                    const uint32_t d = z ? (z->a >> 21) & 8191 : 0, pd = z ? (z->a >> 8) & 8191 : 0;
                    if (z && d >= m) {  // locus candidate
                        if (pd < m) {
                            x.z = z;
                            s.text.fetch(z->b & ((1ULL << 36) - 1));
                        } else {
                            rest.push_back(x.i);
                            done = true;
                        }
                    } else if (x.last || (z && d < x.f)) {
                        rest.push_back(x.i);
                        done = true;
                    } else {
                        if (z)
                            x.a = d;
                        else
                            x.b = x.f - 1;
                        ask(x);
                    }
                }
                if (done && !next(x)) {
                    act[j] = act.back();
                    act.pop_back();
                } else
                    j++;
            }
        }
    }
    std::vector<uint32_t> fm;
    for (uint32_t i : rest) {
        if (s.an_fits(Q[i].q, Q[i].m)) {
            cnt[i] += count_anchor(s, Q[i].q, Q[i].m);
            continue;
        }
        fm.push_back(i);
    }
    size_t k = 0;
    run_tasks(
        G, true,
        [&](Task& t) {
            if (k >= fm.size())
                return false;
            const uint32_t i = fm[k++];
            t = Task{&s, Q[i].q, Q[i].m, false, 0, 0, i};
            return true;
        },
        [&](const Task& t) { cnt[t.out] += t.hi - t.lo; });
}

}  // namespace ilogs_search
