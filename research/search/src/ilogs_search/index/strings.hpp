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
    u64 c;
    s.anchors.probe(q, m, a, b);
    if (a.n > g_params.anchor_few && g_params.tree) {
        if (s.record_of(q, m, c) != Listing::NO_RECORD)
            return c;
    }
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

// The newest of some events d, one after the other, each once, from the last one below `end` on. A look at all of them
// per event takes less time than sorting them if only a few are asked for. With a filter it is not known how many it
// takes: after two looks per event that is wanted, they are sorted. d may be sorted
template <class V> class NewestEvents {
    typedef typename V::value_type X;
    V& d;
    u64 last;
    u64 looks;  // so many more, then they are sorted
    bool sorted = false;
    size_t at = 0;  // the next one then

public:
    static constexpr u64 LOOKS = 64;  // at most; if more events are wanted, there are none
    NewestEvents(V& d, u64 wanted, u64 end = ~0ULL)
        : d(d), last(end), looks(wanted > LOOKS ? 0 : std::min(2 * wanted, LOOKS)) {}
    // ~0: there are no more
    u64 next() {
        if (looks) {
            looks--;
            return last = look();
        }
        if (!sorted) {
            sorted = true;
            newest_first(d);
        }
        while (at < d.size() && d[at] >= last)
            at++;
        return last = at < d.size() ? d[at] : ~0ULL;
    }

private:
    u64 look() const {
        const size_t n = d.size();
        u32 any = 0;
        if constexpr (sizeof(X) == 4) {
            // (all are below 2^32 - 1)
            const __m512i below = _mm512_set1_epi32((int)(u32)std::min<u64>(last, ~0u));
            __m512i most = _mm512_setzero_si512();
            for (size_t i = 0; i < n; i += 16) {
                const __m512i x = _mm512_maskz_loadu_epi32(n - i < 16 ? (1u << (n - i)) - 1 : 0xFFFF, &d[i]);
                const __mmask16 m = _mm512_mask_cmplt_epu32_mask(n - i < 16 ? (1u << (n - i)) - 1 : 0xFFFF, x, below);
                any |= m;
                most = _mm512_mask_max_epu32(most, m, most, x);
            }
            return any ? _mm512_reduce_max_epu32(most) : ~0ULL;
        }
        const __m512i below = _mm512_set1_epi64((long long)last);
        __m512i most = _mm512_setzero_si512();
        for (size_t i = 0; i < n; i += 8) {
            const __m512i x = _mm512_maskz_loadu_epi64(n - i < 8 ? (1u << (n - i)) - 1 : 0xFF, &d[i]);
            const __mmask8 m = _mm512_mask_cmplt_epu64_mask(n - i < 8 ? (1u << (n - i)) - 1 : 0xFF, x, below);
            any |= m;
            most = _mm512_mask_max_epu64(most, m, most, x);
        }
        return any ? _mm512_reduce_max_epu64(most) : ~0ULL;
    }
};

// One string by the fastest way there is: anchors (long ones), the list of common strings, the tree of long common
// ones, backward search
struct One {
    u64 occ = 0;
    Shard::Hits H;                    // not set when only the tree answered
    long long docs = -1;              // its events, if they are known
    u32 number = Listing::NO_RECORD;  // of the record of a common string
    const EvRec* record(const Shard& s, EvRec& local) const {
        return number == Listing::NO_RECORD ? nullptr : s.tree.at(number, local);
    }
    const EvRec* full_record(const Shard& s) const {
        return number == Listing::NO_RECORD ? nullptr : s.tree.direct(number);
    }
    bool common() const { return number != Listing::NO_RECORD; }
};
static inline void find_one(const Shard& s, const u8* q, size_t m, One& o) {
    o.occ = 0;
    o.H.lo = o.H.hi = 0;
    o.H.direct = false;
    o.H.pos.clear();
    o.H.docs.clear();
    o.docs = -1;
    o.number = Listing::NO_RECORD;
    const auto listed = [&](const Listing::Hit& x) {
        o.H.lo = x.lo;
        o.H.hi = x.hi;
        o.occ = x.hi - x.lo;
        o.docs = x.docs;
        o.number = x.record;
    };
    if (!s.listed || g_params.tree != 1 || !m) {
        o.H = search2(s, q, m);
        o.occ = o.H.count();
        return;
    }
    if (!g_on_disk && s.starts.partial(m) && Listing::fits(q, m)) {
        Listing::Hit x;
        if (s.partial_key(q, (u32)m, x))
            return listed(x);
    }
    const auto tree = [&] {
        return (o.number = s.record_of(q, m, o.occ)) != Listing::NO_RECORD;
    };
    const auto list = [&] {
        return s.starts && !g_on_disk && m >= 4 && Listing::fits(q, m);
    };
    std::optional<Shard::End> end;  // the rows of an end of it
    if (g_on_disk && Listing::fits(q, m)) {
        if (Listing::Hit x; s.by_list(q, m, x, o.H)) {
            if (x.found)
                return listed(x);
            o.H.direct = !o.H.pos.empty();
            o.occ = o.H.count();
            return;
        }
    } else if (s.an_fits(q, m)) {
        Anchors::Run a, b;
        s.anchors.probe(q, m, a, b);
        // q has at most a.n rows, and one of more than SHORT bytes needs MANY to be listed or in the tree
        if (a.n > g_params.anchor_few && (m <= Listing::SHORT || a.n > Listing::MANY)) {
            Listing::Hit x, whole;
            if (list()) {
                if (const size_t k = s.list_or_end(q, m, true, x, whole); k < m)
                    end = {x.lo, x.hi, k};
                if (whole.found)
                    return listed(whole);
            } else if (Listing::fits(q, m)) {
                if (x = s.list_find(q, m); x.found)
                    return listed(x);
            } else if (tree())
                return;
        }
        if (s.an_check(q, m, a, b, o.H.pos, cost::anchor_checks_or_steps(m))) {
            o.H.direct = true;
            o.occ = o.H.pos.size();
            return;
        }
    } else if (list()) {
        Listing::Hit x, whole;
        const size_t k = s.list_or_end(q, m, true, x, whole);
        if (whole.found)
            return listed(whole);
        end = {x.lo, x.hi, k};
        if (k == m)
            end->k = s.start_unlisted(q, m, end->lo, end->hi);
    } else if (m < 4 && Shard::in_event(q, m)) {
        if (Listing::Hit x = s.list_find(q, m); x.found)
            return listed(x);
    } else if (!Listing::fits(q, m) && tree())  // longer than the listed ones, or with an end of an event
        return;
    o.H = s.search(q, m, true, end ? &*end : nullptr);
    o.occ = o.H.count();
}
// The rows of a common string of a length that a table has, in memory: found with a few looks, no search. False: it is
// rare, or of another length
static inline bool count_at_once(const Shard& s, const u8* q, size_t m, u64& rows) {
    if (g_on_disk || g_params.tree != 1)
        return false;
    if (m >= 4 && !s.starts.has((u32)std::min<size_t>(m, 33))) {
        Listing::Hit x;
        if (!s.starts.partial(m) || !Listing::fits(q, m) || !s.partial_key(q, (u32)m, x))
            return false;
        rows = x.hi - x.lo;
        return true;
    }
    if (m < 4)
        return s.tables.rows(q, m, rows);
    const u64 g = Starts::hash(q, (u32)m);
    const u8* const line = s.starts.line(g);
    hint(line);
    const u32 at = s.starts.place(g, line);
    if (at == Starts::NONE)
        return false;
    s.listed.fetch_at(at);
    Listing::Hit x;
    if (!s.listed.find_at(at, q, (u32)m, x))
        return false;
    rows = x.hi - x.lo;
    return true;
}
static inline u64 count2(const Shard& s, const u8* q, size_t m) {
    if (g_params.tree == 1) {
        if (u64 rows; count_at_once(s, q, m, rows))
            return rows;
        static thread_local One o;
        find_one(s, q, m, o);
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

// Counts of a block of queries on one shard by one thread, as count2 but with G queries in flight, so that the waits of
// different queries overlap: first the list of common strings, then interleaved backward searches. Adds to cnt[].
struct BQ {
    const u8* q;
    uint32_t m;
};
static inline void count_block(const Shard& s, const BQ* Q, size_t n, int G, u64* cnt) {
    std::vector<uint32_t> rest;
    rest.reserve(n);
    std::vector<bool> found(n);
    if (s.listed && g_params.tree)
        s.listed_of(
            n,
            [&](size_t i) {
                const bool in = !s.an_fits(Q[i].q, Q[i].m) && Listing::fits(Q[i].q, Q[i].m);
                return std::make_pair(Q[i].q, in ? (size_t)Q[i].m : 0);
            },
            false,
            [&](size_t i, const Listing::Hit& x) {
                found[i] = true;
                cnt[i] += x.hi - x.lo;
            });
    for (uint32_t i = 0; i < n; i++)
        if (!found[i])
            rest.push_back(i);
    std::vector<uint32_t> fm;
    for (uint32_t i : rest) {
        if (s.an_fits(Q[i].q, Q[i].m)) {
            cnt[i] += count_anchor(s, Q[i].q, Q[i].m);
            continue;
        }
        fm.push_back(i);
    }
    size_t next = 0;
    run_tasks(
        G, true,
        [&](Task& t) {
            if (next >= fm.size())
                return false;
            const uint32_t i = fm[next++];
            t = Task{&s, Q[i].q, Q[i].m, false, 0, 0, i};
            return true;
        },
        [&](const Task& t) { cnt[t.out] += t.hi - t.lo; });
}

}  // namespace ilogs_search
