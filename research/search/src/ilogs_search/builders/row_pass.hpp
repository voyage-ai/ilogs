// One pass over the events of all rows (rows.bin) for everything that depends on which rows of a string are of the same
// event: per node of the tree of frequent strings its numbers of events and groups and its newest events (ev.bin), per
// string with many rows also its events per class, the newest with each common value of some fields and the latest by
// their times (counts.bin), per very frequent string the set of its events (sets.bin); and the newest event with each
// value of near.bin in every block of rows.
//
// The rows of two strings are apart, or one's are inside the other's. So the strings that hold a row are nested
// ("open", the outermost first), and the event of a row is new in those that do not hold its last row before. That row
// is in the outer ones: how many of them is all that has to be found out per row. The rows are cut into stretches, one
// per core; what the strings over a border counted twice is taken off at the end.
#pragma once
#include "builders.hpp"
#include "index/near.hpp"
#include "query/event_classes.hpp"
#include "zones.hpp"
#include <fstream>
#include <parallel/algorithm>
#include <sched.h>

namespace ilogs_search {

constexpr u32 NONE = ~0u;

// the newest 10 events of some rows, as event + 1, the newest first; 0: none
struct Newest {
    alignas(64) u32 v[16] = {};
    void add(u32 x) {  // x > v[9]
        const __m512i a = _mm512_load_si512(v), b = _mm512_set1_epi32((int)x);
        if (_mm512_cmpeq_epi32_mask(a, b))
            return;
        const u32 newer = _mm512_cmpgt_epu32_mask(a, b);  // they stay; x comes next, then the others
        _mm512_store_si512(v, _mm512_maskz_mov_epi32(0x3FF, _mm512_mask_expand_epi32(b, (__mmask16) ~(newer + 1), a)));
    }
    void add(const Newest& o) {
        for (int i = 0; i < 10 && o.v[i] > v[9]; i++)
            add(o.v[i]);
    }
};

// Events per class of one string. A bit per class says which numbers are in use
struct ClassCounts {
    std::vector<int> n;
    std::vector<u64> on;
    void size(u32 classes) {
        n.assign(classes, 0);
        on.assign((classes + 63) / 64, 0);
    }
    void add(u32 c, int x) {
        n[c] += x;
        on[c >> 6] |= 1ULL << (c & 63);
    }
    // f(class, events) for those with some, in order; all are 0 then
    template <class F> void take(F f) {
        for (size_t i = 0; i < on.size(); i++)
            for (u64& w = on[i]; w; w &= w - 1) {
                const u32 c = (u32)(64 * i + __builtin_ctzll(w));
                if (n[c])
                    f(c, n[c]);
                n[c] = 0;
            }
    }
};

typedef std::vector<std::pair<u32, long long>> ClassList;  // (class, events) by class

// The nodes with at least so many rows, by number
struct Frequent {
    std::vector<u32> node;
    template <class Nodes> void find(const Nodes& v, u64 rows, int threads) {
        std::vector<std::vector<u32>> part(threads);
#pragma omp parallel for schedule(static, 1) num_threads(threads)
        for (int t = 0; t < threads; t++)
            for (u64 i = v.size() * t / threads; i < v.size() * (t + 1) / threads; i++)
                if (v[i].hi - v[i].lo >= rows)
                    part[t].push_back((u32)i);
        for (auto& p : part)
            node.insert(node.end(), p.begin(), p.end());
    }
    size_t size() const { return node.size(); }
    u32 at(u32 i) const { return (u32)(std::lower_bound(node.begin(), node.end(), i) - node.begin()); }
};

// what is known of the events before the pass
struct EventFacts {
    // many events share a kind: their class, and which of the values of near.bin they have, a bit each
    struct Kind {
        u64 values;
        u32 cls;
    };
    std::vector<Kind> kinds;
    std::vector<u32> kind, group;  // per event
    u64 groups = 0;
    // group << shift | kind of an event
    int shift() const { return 64 - __builtin_clzll(kinds.size()); }
    bool narrow() const { return groups <= 1ULL << (32 - shift()); }  // it fits into 32 bits
    u32 classes = 0;
    int values = 0;
    // for the full records (query/record.hpp): the common values that the events of a class have; the time of every
    // event, the events in the order of their times, the place of each there, and the last one of every ZONE
    static constexpr int ZONE = 10;
    std::vector<std::vector<u8>> common;
    size_t ncommon = 0;
    std::vector<u32> time, by_time, place, last_place;
    u32 cls(u32 event) const { return kinds[kind[event]].cls; }

    void set_times(const Col& c, u64 n) {
        time.resize(n);
        by_time.resize(n);
        place.resize(n);
        last_place.assign((n >> ZONE) + 1, 0);
        std::vector<u64> k(n);
#pragma omp parallel for schedule(static)
        for (u64 d = 0; d < n; d++)
            k[d] = (u64)(time[d] = (u32)c.at(d)) << 32 | d;
        __gnu_parallel::sort(k.begin(), k.end());
#pragma omp parallel for schedule(static)
        for (u64 i = 0; i < n; i++)
            place[by_time[i] = (u32)k[i]] = (u32)i;
#pragma omp parallel for schedule(static)
        for (u64 z = 0; z < last_place.size(); z++)
            for (u64 d = z << ZONE; d < std::min(n, (z + 1) << ZONE); d++)
                last_place[z] = std::max(last_place[z], place[d]);
    }

    // values: a word per event
    void set_kinds(const std::vector<u32>& cls, const std::vector<u64>& values, int threads) {
        const u64 n = cls.size();
        struct Hash {
            size_t operator()(const std::pair<u64, u32>& x) const { return ht_mix(x.first, x.second); }
        };
        typedef std::unordered_map<std::pair<u64, u32>, u32, Hash> Map;
        Map all;
        std::vector<Map> own(threads);
        std::vector<std::vector<u32>> to(threads);
        kind.resize(n);
#pragma omp parallel for schedule(static, 1) num_threads(threads)
        for (int t = 0; t < threads; t++)
            for (u64 d = n * t / threads; d < n * (t + 1) / threads; d++)
                kind[d] = own[t].emplace(std::make_pair(values[d], cls[d]), (u32)own[t].size()).first->second;
        for (int t = 0; t < threads; t++) {
            to[t].resize(own[t].size());
            for (auto& x : own[t]) {
                const auto [e, fresh] = all.emplace(x.first, (u32)all.size());
                if (fresh)
                    kinds.push_back({x.first.first, x.first.second});
                to[t][x.second] = e->second;
            }
        }
#pragma omp parallel for schedule(static, 1) num_threads(threads)
        for (int t = 0; t < threads; t++)
            for (u64 d = n * t / threads; d < n * (t + 1) / threads; d++)
                kind[d] = to[t][kind[d]];
    }
};

// The full records of counts.bin (query/record.hpp) as they are written, one after the other, each with two hashes and
// the string it belongs to
struct RecordWriter {
    struct Rec {
        u64 h, h2;
        const u8* at;
        u32 string, n;
    };
    std::vector<u8> b;  // one record
    std::vector<u32> more;
    std::vector<Rec> recs;
    void num(u64 x) {
        for (; x > 127; x >>= 7)
            b.push_back((u8)(x | 128));
        b.push_back((u8)x);
    }
    // full: with the newest events. of_value: those with each common value; latest: with the latest times, as places in
    // that order
    void put(u32 string, const EvRec& r, const ClassList& l, bool full, const std::vector<Newest>& of_value,
             const Newest& latest, const EventFacts& facts, Memory::Part& to) {
        b.assign((const u8*)&r, (const u8*)(&r + 1));
        b.resize(sizeof r + 2);
        long long t = 0;
        for (u32 i = 0; full && i < 10; i++) {
            num(facts.cls(r.top[i]));
            const long long x = facts.time[r.top[i]], d = x - t;
            num(((u64)d << 1) ^ (u64) - (d < 0));
            t = x;
        }
        if (full) {
            u32 before = facts.time[facts.by_time[latest.v[0] - 1]];
            num(before);
            for (int i = 0; i < 10; i++) {
                const u32 e = facts.by_time[latest.v[i] - 1], x = facts.time[e];
                if (e < r.top[9])
                    num(9 + r.top[9] - e);
                else
                    num(std::find(r.top, r.top + 10, e) - r.top);
                num(before - x);
                before = x;
            }
            more.clear();
            for (auto& x : of_value)
                for (int i = 10; i-- > 0 && x.v[i] <= r.top[9];)
                    if (x.v[i])
                        more.push_back(x.v[i] - 1);
            std::sort(more.begin(), more.end(), std::greater<u32>());
            more.erase(std::unique(more.begin(), more.end()), more.end());
            num(more.size());
            u32 e = r.top[9];
            for (u32 x : more)
                __builtin_prefetch(&facts.kind[x]);
            for (u32 x : more) {
                num(e - x);
                num(facts.cls(x));
                e = x;
            }
        }
        const u32 at_classes = (u32)(b.size() - sizeof r);
        b[sizeof r] = (u8)at_classes;
        b[sizeof r + 1] = (u8)(at_classes >> 8);
        num(l.size());
        u32 p = 0;
        for (auto& x : l) {
            num(x.first - p);
            num((u64)x.second);
            p = x.first;
        }
        u64 h = 1, h2 = 7;
        for (u64 i = 0; i < b.size(); i += 8) {
            u64 w = 0;
            memcpy(&w, &b[i], std::min<u64>(8, b.size() - i));
            h = ht_mix(h, w);
            h2 = ht_mix(h2 ^ 0x9E3779B97F4A7C15ULL, w);
        }
        // The next allocation may hold u32 near values or u16 zone
        // counts. The temporary record itself starts with an EvRec.
        u8* const at = to.get((b.size() + 7) & ~size_t(7));
        memcpy(at, b.data(), b.size());
        recs.push_back({h, h2, at, string, (u32)b.size()});
    }
};

// How many of so many threads have a core of their own. Every row of the pass waits for memory, and a core does not
// wait less with two threads: the second one would take a table of all events more and next to no time off
static inline int on_own_cores(int threads) {
    int two = 0;
    if (FILE* f = fopen("/sys/devices/system/cpu/smt/active", "r")) {
        if (fscanf(f, "%d", &two) != 1)
            two = 0;
        fclose(f);
    }
    return std::min(threads, std::max(1, omp_get_num_procs() / (two ? 2 : 1)));
}

// The calling thread stays on the t-th core that the process may use (on either of its hardware threads) until this
// ends. With half as many threads as hardware threads the system often leaves two on one core for seconds, while other
// cores are idle: the pass took 12 to 16% more CPU time, and its slowest stretch 20% longer
struct OnCore {
    cpu_set_t before;
    bool moved = false;
    explicit OnCore(int t) {
        if (sched_getaffinity(0, sizeof before, &before))
            return;
        std::map<std::pair<int, int>, cpu_set_t> cores;  // by socket and number there, so that neighbours share memory
        for (int i = 0; i < CPU_SETSIZE; i++)
            if (CPU_ISSET(i, &before)) {
                const std::string dir = "/sys/devices/system/cpu/cpu" + std::to_string(i) + "/topology/";
                std::pair<int, int> at;
                if (!(std::ifstream(dir + "physical_package_id") >> at.first) ||
                    !(std::ifstream(dir + "core_id") >> at.second))
                    return;
                CPU_SET(i, &cores.try_emplace(at, cpu_set_t{}).first->second);
            }
        if (t < (int)cores.size())
            moved = !sched_setaffinity(0, sizeof before, &std::next(cores.begin(), t)->second);
    }
    OnCore(const OnCore&) = delete;
    ~OnCore() {
        if (moved)
            sched_setaffinity(0, sizeof before, &before);
    }
};

template <class Nodes> struct RowPass {
    std::function<void(u64, u32*, u64)> inspect;
    static constexpr u64 AT_ONCE = 1 << 16, FAR = 32, GROUP = Near::BL * Near::L2;
    static_assert(AT_ONCE % Near::BL == 0 && GROUP % AT_ONCE == 0);

    const Shard& s;
    const Nodes& v;                  // the nodes by rows, a node before those inside it
    const std::vector<u32>& parent;  // the innermost node around each, or NONE
    const EventFacts& facts;
    const Frequent &counted, &with_set;  // which nodes get a record in counts.bin, and a set
    const u64 full_docs;                 // a record of so many events is full
    const u64 n, N, zones;
    const int K;  // stretches

    // what comes out
    BigArray<EvRec> rec;             // per node
    std::vector<RecordWriter> full;  // per stretch, then those of the strings over the borders
    std::vector<RawSet> sets;        // per string of with_set
    // near.bin: per value its groups of blocks (`at` is not set), and per stretch and value the numbers
    std::vector<NearGroup> groups;
    std::vector<std::vector<Chain<u32>>> numbers;
    Memory memory;  // where records, sets and numbers lie

    RowPass(const Shard& s, const Nodes& v, const std::vector<u32>& parent, const EventFacts& facts,
            const Frequent& counted, const Frequent& with_set, u64 full_docs, int threads)
        : s(s), v(v), parent(parent), facts(facts), counted(counted), with_set(with_set), full_docs(full_docs),
          n(s.h.n), N(s.h.ndocs), zones((N + 4095) / 4096),
          K((int)std::max<u64>(std::min<u64>({(u64)on_own_cores(threads), n / GROUP + 1, tables(n, N)}),
                               (n >> 31) + 1)),
          rec(v.size()), full(K + 1), sets(with_set.size()),
          groups(facts.values * ((n + GROUP - 1) / GROUP), NearGroup{}), numbers(K), docs(K), seen(K), part(K),
          twice(K) {}

    // Every stretch has a table of all events: no more stretches than have tables of 2 bytes per byte of text, else
    // 100 M short events took 100 GB; a few in any case
    static u64 tables(u64 n, u64 N) { return std::max<u64>(16, 2 * n / (N * sizeof(u32))); }
    u64 from(int c) const { return c >= K ? n : n / GROUP * c / K * GROUP; }

    void run(int threads) { facts.narrow() ? run_as<u32>(threads) : run_as<u64>(threads); }

private:
    template <class What> void run_as(int threads) {
        const int shift = facts.shift();
        BigArray<What> all(N);
#pragma omp parallel for schedule(static) num_threads(threads)
        for (u64 d = 0; d < N; d++)
            all[d] = (What)facts.group[d] << shift | facts.kind[d];
        what = all.data();
        // next to the row, if there is room for it: both are read for every row
        step = sizeof(What) == sizeof(u32) && 2 * n >= K * N * 2 * sizeof(u32) ? 2 : 1;
#pragma omp parallel for schedule(static, 1) num_threads(threads)
        for (int c = 0; c < K; c++) {
            const OnCore here(c);
            stretch<What>(c);
        }
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (int c = 1; c < K; c++)
            count_twice<What>(c);
        by_few(K, PAGE_THREADS / 2, [&](u64 c) {
            big_free(docs[c], N * step * sizeof(u32));
            seen[c] = Seen();
        });
        of_seen.clear();
        join();
    }

    // An event in a stretch: a row of it, as row - first row of the stretch + 1 (0: none). The row is in the same open
    // nodes as its last one, which is all that is asked of it. The group and kind of an event are the same in every
    // stretch. A copy of them next to the rows (step 2) saves a look into memory, a tenth of the time; with many short
    // events all stretches read one table of them, so that there is room for twice as many stretches

    // of a stretch: the last row per group too; and the first rows of the events, and of the groups, as far as the
    // nodes go that begin before the stretch
    struct Seen {
        static constexpr int NEAR = 18;  // events that lie near each other in the table: in the same list
        std::vector<u32> group;
        std::vector<Chain<std::pair<u32, u32>>> first[2];
    };
    // what a node with a full record collects: the newest events with each common value, the latest
    struct ForRecord {
        std::vector<Newest> of_value;
        Newest latest;
        void add(u32 d, u32 cls, const EventFacts& facts) {
            for (u8 i : facts.common[cls])
                if (Newest& x = of_value[i]; d >= x.v[9])
                    x.add(d + 1);
            if (facts.last_place[d >> EventFacts::ZONE] >= latest.v[9])
                if (const u32 p = facts.place[d]; p >= latest.v[9])
                    latest.add(p + 1);
        }
        void add(const ForRecord& o) {
            for (size_t i = 0; i < o.of_value.size(); i++)
                of_value[i].add(o.of_value[i]);
            latest.add(o.latest);
        }
    };
    // what a node over the border of a stretch has in it
    struct Part {
        u32 node;
        u64 again[2];
        Newest top;
        ClassList classes;
        ForRecord for_record;
        RawSet set;
    };
    const void* what = nullptr;  // per event: group << shift | kind, as What of run_as
    std::vector<u32*> docs;      // per stretch and event, `step` numbers for each event
    u64 step = 1;
    std::vector<Seen> seen;
    Memory of_seen;
    KnownSets known;
    std::vector<std::vector<Part>> part;
    // per border: how many events, groups, and events per class have rows on both sides in the first so many of the
    // nodes over it, and in no more of them
    struct Twice {
        std::vector<u32> open;
        std::vector<std::array<u64, 2>> n;
        std::vector<ClassCounts> classes;
    };
    std::vector<Twice> twice;

    u32 first_from(u64 a) const {  // the first node that starts at row a or later
        return (u32)(std::lower_bound(v.begin(), v.end(), a, [](const auto& x, u64 a) { return x.lo < a; }) -
                     v.begin());
    }
    std::vector<u32> nodes_over(u64 a) const {  // the nodes with rows a - 1 and a, the outermost first
        std::vector<u32> o;
        const u32 k = first_from(a);
        for (u32 x = k ? k - 1 : NONE; x != NONE; x = parent[x])
            if (v[x].hi > a)
                o.push_back(x);
        std::reverse(o.begin(), o.end());
        return o;
    }

    bool many(u32 x) const { return v[x].hi - v[x].lo >= full_docs; }  // may its record be full?
    // The nodes that hold the current row, numbered from 1, the outermost; 0 stands for none. Those with a record in
    // counts.bin are the first `ncounted` of them, those that collect for a full one the first `nfull` of these, those
    // with an explicitly materialized set may lie anywhere on this path. set_depth gives the
    // corresponding depth for each level of their separate stack.
    struct Open {
        struct One {
            u64 hi, again[2];
            u32 node;
            Newest top;
        };
        std::vector<One> one{1};
        std::vector<u32> lo;  // the first rows as in docs (1 if before the stretch), one after the other
        std::vector<ClassCounts> classes{1};
        std::vector<ForRecord> full{1};
        std::vector<ZoneSet> set{1};
        std::vector<u32> set_depth{0};
        u32 depth = 0, ncounted = 0, nfull = 0, nset = 0;
        // how many of the nodes hold row x (as in docs; 0: no row) too
        u32 holding(u32 x) const {
            const __m512i a = _mm512_set1_epi32((int)x);
            for (u32 i = 0;; i += 16) {
                const u32 m = _mm512_cmpgt_epu32_mask(_mm512_loadu_si512(lo.data() + i), a);
                if (m)
                    return i + __builtin_ctz(m);
            }
        }
    };

    template <class What> void stretch(int c) {
        const u64 A = from(c), B = from(c + 1);
        const int shift = facts.shift();
        const u64 step = this->step;
        docs[c] = (u32*)big_alloc(N * step * sizeof(u32));
        get_pages(docs[c], N * step * sizeof(u32));
        u32* const D = docs[c];
        const What* W = (const What*)what;
        if (step == 2) {
            for (u64 d = 0; d < N; d++)
                D[2 * d + 1] = (u32)W[d];
            W = (const What*)(D + 1);
        }
        seen[c].group.assign(facts.groups, 0);
        seen[c].first[0].resize((N >> Seen::NEAR) + 1);
        seen[c].first[1].resize(1);
        u32* const G = seen[c].group.data();
        const EventFacts::Kind* const kinds = facts.kinds.data();

        Open open;
        open.lo.assign(64, ~0u);
        ZonePool pool;
        Memory::Part mem(memory), mem_seen(of_seen);
        std::vector<u32> fresh(AT_ONCE);  // events that are new in the innermost node with a set, not yet in it
        size_t nfresh = 0;
        const auto add_fresh = [&] {
            open.set[open.nset].add(fresh.data(), nfresh, pool);
            nfresh = 0;
        };
        ClassList l;
        u32 next = first_from(A), next_counted = counted.at(next), next_set = with_set.at(next);
        const auto push = [&](u32 x) {
            const u32 k = ++open.depth;
            if (open.one.size() <= k)
                open.one.resize(2 * k);
            if (open.lo.size() < k + 32)
                open.lo.resize(2 * k + 64, ~0u);
            auto& o = open.one[k];
            o.hi = v[x].hi;
            o.again[0] = o.again[1] = 0;
            o.node = x;
            o.top = Newest();
            open.lo[k - 1] = v[x].lo < A ? 1 : (u32)(v[x].lo - A + 1);
        };
        const auto open_lists = [&](u32 x, bool list, bool set) {
            if (list) {
                if (++open.ncounted == open.classes.size()) {
                    open.classes.emplace_back();
                    open.classes.back().size(facts.classes);
                }
                if (many(x) && ++open.nfull == open.full.size()) {
                    open.full.emplace_back();
                    open.full.back().of_value.resize(facts.ncommon);
                }
            }
            if (set) {
                add_fresh();
                if (++open.nset == open.set.size()) {
                    open.set.emplace_back();
                    open.set.back().size(zones);
                    open.set_depth.push_back(0);
                }
                // A skipped set inherits its membership from a suffix.
                // Row updates still flow to the nearest selected ancestor.
                open.set_depth[open.nset] = open.depth;
            }
        };
        const auto close = [&] {
            const u32 k = open.depth, x = open.one[k].node;
            auto &o = open.one[k], &up = open.one[k - 1];
            const u64 lo = std::max(A, v[x].lo), hi = std::min(B, v[x].hi);
            const bool whole = v[x].lo >= A && v[x].hi <= B;
            Part* p = nullptr;
            if (!whole) {
                part[c].emplace_back();
                p = &part[c].back();
                p->node = x;
                p->again[0] = o.again[0];
                p->again[1] = o.again[1];
                p->top = o.top;
            } else {
                EvRec& r = rec[x];
                r.docs = (u32)(hi - lo - o.again[0]);
                r.groups = (u32)(hi - lo - o.again[1]);
                for (int i = 0; i < 10; i++)
                    r.top[i] = o.top.v[i] - 1;
            }
            if (open.ncounted == k) {
                l.clear();
                ClassCounts* const to = k > 1 ? &open.classes[k - 1] : nullptr;
                open.classes[k].take([&](u32 q, int m) {
                    l.push_back({q, m});
                    if (to)
                        to->add(q, m);
                });
                const bool full_too = open.nfull == k;
                ForRecord& y = open.full[full_too ? k : 0];
                if (whole)
                    full[c].put(counted.at(x), rec[x], l, rec[x].docs >= full_docs, y.of_value, y.latest, facts, mem);
                else {
                    p->classes = l;
                    p->for_record = y;
                }
                if (full_too) {
                    if (k > 1)
                        open.full[k - 1].add(y);
                    std::fill(y.of_value.begin(), y.of_value.end(), Newest());
                    y.latest = Newest();
                    open.nfull--;
                }
                open.ncounted--;
            }
            if (open.set_depth[open.nset] == k) {
                add_fresh();
                const u32 j = open.nset;
                RawSet r = open.set[j].packed(N, mem, known);
                if (whole)
                    sets[with_set.at(x)] = std::move(r);
                else
                    p->set = std::move(r);
                if (j > 1)
                    open.set[j].move_to(open.set[j - 1], pool);
                else
                    open.set[j].clear(pool);
                open.nset--;
            }
            if (k > 1) {
                up.again[0] += o.again[0];
                up.again[1] += o.again[1];
                up.top.add(o.top);
            }
            open.lo[k - 1] = ~0u;
            open.depth--;
        };
        const std::vector<u32> before = nodes_over(A);
        const u32 over = before.empty() ? 0 : (u32)(std::min(B, v[before[0]].hi) - A);  // rows of nodes from before
        for (u32 x : before) {
            push(x);
            const u32 i = counted.at(x), j = with_set.at(x);
            open_lists(x, i < counted.size() && counted.node[i] == x, j < with_set.size() && with_set.node[j] == x);
        }

        // near.bin: the newest event of every kind in the block, then of every value
        struct InBlock {
            u64 block;
            u32 newest;
        };
        std::vector<InBlock> of_kind(facts.kinds.size(), {~0ULL, 0});
        std::vector<u32> here(facts.kinds.size() + 1);
        u32 nhere = 0;
        const u64 ngroups = (n + GROUP - 1) / GROUP;
        numbers[c].resize(facts.values);
        const auto end_block = [&](u64 b) {
            u32 top[64] = {};
            u64 any = 0;
            for (u32 i = 0; i < nhere; i++) {
                const u64 w = kinds[here[i]].values;
                const u32 x = of_kind[here[i]].newest;
                any |= w;
                for (u64 z = w; z; z &= z - 1) {
                    u32& t = top[__builtin_ctzll(z)];
                    t = std::max(t, x);
                }
            }
            nhere = 0;
            for (; any; any &= any - 1) {
                const int j = __builtin_ctzll(any);
                NearGroup& g = groups[j * ngroups + b / Near::L2];
                g.has |= 1ULL << (b % Near::L2);
                g.top = std::max(g.top, top[j]);
                numbers[c][j].push(top[j], mem);
            }
        };

        std::vector<u32> buf(AT_ONCE + FAR + 8, 0);
        const u32* const e = buf.data();
        for (u64 a = A; a < B; a += AT_ONCE) {
            const u64 end = std::min(B, a + AT_ONCE);
            s.row_events.docs(a, end, buf.data());
            if (inspect)
                inspect(a, buf.data(), end - a);
            for (u64 i = end - a; i < end - a + FAR; i++)
                buf[i] = buf[end - a - 1];
            const auto fetch = [&](u32 d) {
                __builtin_prefetch(&D[d * step], 1);
                if (step == 1)
                    __builtin_prefetch(&W[d]);
            };
            for (u64 i = 0; i < FAR; i++)
                fetch(e[i]);
            for (u64 r = a; r < end;) {
                while (open.depth && open.one[open.depth].hi <= r)
                    close();
                while (next < v.size() && v[next].lo == r) {
                    const u32 x = next;
                    const bool list = next_counted < counted.size() && counted.node[next_counted] == next,
                               set = next_set < with_set.size() && with_set.node[next_set] == next;
                    push(next++);
                    open_lists(x, list, set);
                    next_counted += list;
                    next_set += set;
                }
                // the rows up to the next place where a node starts or ends, or a block does
                u64 stop = std::min(end, (r / Near::BL + 1) * Near::BL);
                if (next < v.size())
                    stop = std::min(stop, v[next].lo);
                if (open.depth)
                    stop = std::min(stop, open.one[open.depth].hi);
                const u64 block = r / Near::BL;
                auto& top = open.one[open.depth];
                const u32 inner = open.depth ? open.lo[open.depth - 1] : 0, nc = open.ncounted, nf = open.nfull,
                          ns = open.set_depth[open.nset];
                u32 oldest = top.top.v[9];
                u64 again = 0, again2 = 0;
                for (; r < stop; r++) {
                    fetch(e[r - a + FAR]);
                    const u32 d = e[r - a];
                    u32& last = D[d * step];
                    const What of_d = W[d * step];
                    const u32 kind = (u32)(of_d & (((What)1 << shift) - 1));
                    InBlock& q = of_kind[kind];
                    if (q.block != block) {
                        q = {block, 0};
                        here[nhere++] = kind;
                    }
                    q.newest = std::max(q.newest, d + 1);
                    if (last && last >= inner) {  // so its group is in the innermost node too
                        again++;
                        continue;
                    }
                    const u32 at = (u32)(r - A + 1);
                    u32& g = G[of_d >> shift];
                    if (at <= over) {
                        if (!last)
                            seen[c].first[0][d >> Seen::NEAR].push({d, at}, mem_seen);
                        if (!g)
                            seen[c].first[1][0].push({(u32)(of_d >> shift), at}, mem_seen);
                    }
                    if (d >= oldest) {
                        top.top.add(d + 1);
                        oldest = top.top.v[9];
                    }
                    const u32 k = open.holding(last);  // the event is new in the nodes after the k-th
                    open.one[k].again[0]++;
                    if (k < nc) {
                        const u32 cls = kinds[kind].cls;
                        open.classes[nc].add(cls, 1);
                        if (k)
                            open.classes[k].add(cls, -1);
                        if (k < nf)
                            open.full[nf].add(d, cls, facts);
                    }
                    fresh[nfresh] = d;
                    nfresh += k < ns;
                    if (g && g >= inner)
                        again2++;
                    else
                        open.one[open.holding(g)].again[1]++;
                    last = g = at;
                }
                if (nfresh + Near::BL > fresh.size())
                    add_fresh();
                top.again[0] += again;
                top.again[1] += again + again2;
                if (r % Near::BL == 0 || r == n)
                    end_block(block);
            }
        }
        while (open.depth)
            close();
    }

    // events and groups with rows on both sides of the border before stretch c
    template <class What> void count_twice(int c) {
        const u64 A = from(c);
        Twice& t = twice[c];
        t.open = nodes_over(A);
        const size_t m = t.open.size();
        if (!m)
            return;
        t.n.assign(m + 1, {0, 0});
        size_t nc = 0;
        while (nc < m && std::binary_search(counted.node.begin(), counted.node.end(), t.open[nc]))
            nc++;
        t.classes.resize(nc + 1);
        for (auto& x : t.classes)
            x.size(facts.classes);
        const u64 lo0 = v[t.open[0]].lo;
        // the number of nodes that hold rows p and r, p < A <= r
        const auto both = [&](u64 p, u64 r) {
            size_t a = 0, b = m;
            while (a < b) {
                const size_t q = (a + b) / 2;
                if (v[t.open[q]].lo <= p && v[t.open[q]].hi > r)
                    a = q + 1;
                else
                    b = q;
            }
            return a;
        };
        const int shift = facts.shift();
        for (int k = 0; k < 2; k++)
            for (auto& list : seen[c].first[k])
                list.each([&](const std::pair<u32, u32>* e, u64 m) {
                    for (u64 i = 0; i < m; i++)
                        for (int q = c; q-- > 0 && from(q + 1) > lo0;) {
                            const u32 x = e[i].first, last = k ? seen[q].group[x] : docs[q][x * step];
                            if (last) {
                                const size_t y = both(from(q) + last - 1, A + e[i].second - 1);
                                t.n[y][k]++;
                                if (!k && y && nc) {
                                    const What w = ((const What*)what)[x];
                                    t.classes[std::min(y, nc)].add(facts.kinds[w & (((What)1 << shift) - 1)].cls, 1);
                                }
                                break;
                            }
                        }
                });
    }

    // the nodes over the borders, from their parts
    void join() {
        std::vector<std::pair<u32, Part*>> all;
        for (auto& p : part)
            for (auto& x : p)
                all.push_back({x.node, &x});
        std::sort(all.begin(), all.end());
        std::vector<size_t> at;
        for (size_t i = 0; i < all.size(); i++)
            if (!i || all[i].first != all[i - 1].first)
                at.push_back(i);
        at.push_back(all.size());
        // what the first k nodes over a border have on both sides, k and more of them
        std::map<u32, std::vector<std::pair<int, size_t>>> borders;  // node -> (border, its place there)
        for (int c = 1; c < K; c++) {
            Twice& t = twice[c];
            for (size_t k = t.open.size(); k-- > 0;) {
                borders[t.open[k]].push_back({c, k + 1});
                if (k)
                    for (int q = 0; q < 2; q++)
                        t.n[k][q] += t.n[k + 1][q];
            }
        }
        // classes of the inner nodes count for the outer ones too
        std::vector<std::vector<ClassList>> less(K);
#pragma omp parallel for schedule(dynamic, 1)
        for (int c = 1; c < K; c++) {
            auto& x = twice[c].classes;
            less[c].resize(x.size());
            for (size_t k = x.size(); k-- > 1;)
                x[k].take([&](u32 q, int m) {
                    less[c][k].push_back({q, m});
                    if (k > 1)
                        x[k - 1].add(q, m);
                });
            std::vector<ClassCounts>().swap(x);
        }
#pragma omp parallel
        {
            ZonePool pool;
            Memory::Part mem(memory);
            ZoneSet set;
            set.size(zones);
            ClassCounts sum;
            sum.size(facts.classes);
            ClassList l;
            ForRecord sum_full;
#pragma omp for schedule(dynamic, 1)
            for (size_t i = 0; i < at.size() - 1; i++) {
                const u32 x = all[at[i]].first;
                u64 again[2] = {0, 0};
                Newest top;
                sum_full.of_value.assign(facts.ncommon, Newest());
                sum_full.latest = Newest();
                const u32 j = counted.at(x), z = with_set.at(x);
                const bool list = j < counted.size() && counted.node[j] == x,
                           with = z < with_set.size() && with_set.node[z] == x;
                for (size_t q = at[i]; q < at[i + 1]; q++) {
                    const Part& p = *all[q].second;
                    again[0] += p.again[0];
                    again[1] += p.again[1];
                    top.add(p.top);
                    for (auto& y : p.classes)
                        sum.add(y.first, (int)y.second);
                    sum_full.add(p.for_record);
                    if (with)
                        set.add(*p.set, N, pool);
                }
                const auto b = borders.find(x);
                if (b != borders.end())
                    for (auto& [c, k] : b->second) {
                        again[0] += twice[c].n[k][0];
                        again[1] += twice[c].n[k][1];
                        if (list)
                            for (auto& y : less[c][k])
                                sum.add(y.first, -(int)y.second);
                    }
                EvRec& r = rec[x];
                r.docs = (u32)(v[x].hi - v[x].lo - again[0]);
                r.groups = (u32)(v[x].hi - v[x].lo - again[1]);
                for (int q = 0; q < 10; q++)
                    r.top[q] = top.v[q] - 1;
                if (list) {
                    l.clear();
                    sum.take([&](u32 q, int m) { l.push_back({q, m}); });
#pragma omp critical(full_over)
                    full[K].put(j, r, l, r.docs >= full_docs, sum_full.of_value, sum_full.latest, facts, mem);
                }
                if (with) {
                    sets[z] = set.packed(N, mem, known);
                    set.clear(pool);
                }
            }
        }
        std::vector<std::vector<Part>>().swap(part);
        std::vector<Twice>().swap(twice);
    }
};

}  // namespace ilogs_search
