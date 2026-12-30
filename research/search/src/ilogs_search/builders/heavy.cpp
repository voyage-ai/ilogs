// ilogs_heavy INDEX THREADS T [MAXDEPTH]          counts the nodes only
// ilogs_heavy INDEX THREADS T [MAXDEPTH] write    writes ht.bin (Shard::ht_count) and, by one pass over the events of
//                                                 the rows (row_pass.hpp), ev.bin, counts.bin, sets.bin and near.bin
// Counts the suffix-tree internal nodes (right-maximal strings) with at least T rows, by row count and depth: the size
// of the "heavy-string tree" (every pattern with >= T matches has one such node as its locus). A node W is held as the
// row boundaries of its children (W followed by each byte); aW has the boundaries' ranks, and is a node when at least
// two children survive. Every suffix of a heavy right-maximal string is one too, so left extension from the root
// reaches all.
#include "builders.hpp"
#include "query.hpp"
#include "events.hpp"
#include "counts_file.hpp"
#include "listed_file.hpp"
#include "near_file.hpp"
#include "sets_file.hpp"
#include "prefixes.hpp"
#include <atomic>
#include <future>
#include <parallel/algorithm>
using namespace ilogs_search;

// Options: ILOGS_NO_EVENTS (ht.bin only), ILOGS_GROUP (the field whose values the events of a node are counted by,
// session), COUNT_ROWS (strings with at least so many rows get their numbers per class stored, 4096), FULL_DOCS (those
// with so many events also newest events per value and by time, 16384), SET_TOP (strings with at least 1 / SET_TOP of
// the rows, and one for 2048 events, get a set, 200000)
struct Options {
    bool events = !getenv("ILOGS_NO_EVENTS");
    u64 min_rows = option("COUNT_ROWS", 4096), top = option("SET_TOP", 200000),
        full_docs = std::max<u64>(11, option("FULL_DOCS", 16384));
    const char* group_field = getenv("ILOGS_GROUP") ? getenv("ILOGS_GROUP") : "session";
};

// a node while the tree is walked: its depth and the row boundaries of its children
struct Nd {
    uint32_t depth;
    std::vector<u64> b;
};
static const u64 NONE64 = ~0ULL;  // no place in the text yet
typedef HeavyNode N;              // a node as it is stored
typedef Items<N> Nodes;
// what one thread counted: nodes by the power of two of their rows and of their depth
struct St {
    u64 nodes = 0, by_t[40] = {}, by_d[40] = {}, capped = 0;
};
static int lg(u64 v) {
    return 63 - __builtin_clzll(v | 1);
}

// ranks of all boundaries for byte a, dropping empty children; false: fewer than T rows or not right-maximal
static bool extend(const Shard& s, u8 a, const Nd& w, u64 T, Nd& r) {
    u64 lo = w.b.front(), hi = w.b.back();
    s.bstep(a, lo, hi);
    if (hi - lo < T)
        return false;
    r.b.clear();
    r.b.push_back(lo);
    for (size_t i = 1; i + 1 < w.b.size(); i += 2) {  // two boundaries per walk
        u64 x = w.b[i], y = i + 2 < w.b.size() ? w.b[i + 1] : w.b[i];
        x = s.h.C[a] + s.bwt.rank(a, x);
        y = s.h.C[a] + s.bwt.rank(a, y);
        if (x > r.b.back())
            r.b.push_back(x);
        if (y > r.b.back())
            r.b.push_back(y);
    }
    if (r.b.back() == hi) {
        if (r.b.size() < 3)
            return false;
    } else {
        r.b.push_back(hi);
        if (r.b.size() < 3)
            return false;
    }
    r.depth = w.depth + 1;
    return true;
}

// All nodes with at least T rows, from the root by one byte to the left at a time. Work sharing: every thread walks
// depth-first on a private stack that it fills from the pool; a thread whose stack is large while others idle hands
// the older half back. The end: every thread of the team is idle (the team may be smaller than `threads`: a limit on
// threads, OMP_DYNAMIC). `idle` and `done` are read outside the lock.
static St enumerate(const Shard& s, u64 T, uint32_t MD, int threads, bool keep, std::vector<Nodes>& out) {
    std::vector<u8> sym;
    for (int c = 0; c < 256; c++)
        if (s.h.C[c + 1] - s.h.C[c] >= T && s.h.code_len[c])
            sym.push_back((u8)c);
    std::vector<Nd> pool(1);  // the root: the empty string, its children are the bytes
    pool[0].depth = 0;
    for (int c = 0; c <= 256; c++)
        if (pool[0].b.empty() || s.h.C[c] > pool[0].b.back())
            pool[0].b.push_back(s.h.C[c]);
    std::vector<St> st(threads);
    std::atomic<int> idle{0};
    std::atomic<bool> done{false};
#pragma omp parallel num_threads(threads)
    {
        const int team = omp_get_num_threads();
        St& z = st[omp_get_thread_num()];
        std::vector<Nd> stk;
        Nd r;
        bool was_idle = false;
        while (!done) {
            if (stk.empty()) {
#pragma omp critical(pool)
                {
                    if (!pool.empty()) {
                        size_t k = std::max<size_t>(1, std::min<size_t>(256, pool.size() / (2 * threads)));
                        while (k-- && !pool.empty()) {
                            stk.push_back(std::move(pool.back()));
                            pool.pop_back();
                        }
                        if (was_idle) {
                            idle--;
                            was_idle = false;
                        }
                    } else {
                        if (!was_idle) {
                            idle++;
                            was_idle = true;
                        }
                        if (idle == team)
                            done = true;
                    }
                }
                if (stk.empty()) {
                    usleep(50);
                    continue;
                }
            }
            for (int it = 0; it < 256 && !stk.empty(); it++) {
                Nd w = std::move(stk.back());
                stk.pop_back();
                if (w.depth) {
                    z.nodes++;
                    z.by_t[lg(w.b.back() - w.b.front())]++;
                    z.by_d[lg(w.depth)]++;
                }
                if (w.depth && keep)
                    out[omp_get_thread_num()].push_back({w.b.front(), w.b.back(), NONE64, w.depth, 0});
                if (w.depth >= MD) {
                    z.capped++;
                    continue;
                }
                for (u8 a : sym)
                    if (extend(s, a, w, T, r))
                        stk.push_back(r);
            }
            if (stk.size() > 8 && idle.load(std::memory_order_relaxed) > 0) {
#pragma omp critical(pool)
                {
                    const size_t h = stk.size() / 2;
                    for (size_t i = 0; i < h; i++)
                        pool.push_back(std::move(stk[i]));
                    stk.erase(stk.begin(), stk.begin() + h);
                }
            }
        }
    }
    St a;
    for (auto& z : st) {
        a.nodes += z.nodes;
        a.capped += z.capped;
        for (int i = 0; i < 40; i++) {
            a.by_t[i] += z.by_t[i];
            a.by_d[i] += z.by_d[i];
        }
    }
    return a;
}

static void print_counts(const St& a, u64 T, double seconds) {
    printf("{\"T\": %llu, \"nodes\": %llu, \"at_depth_cap\": %llu, \"seconds\": %.1f, \"nodes_with_rows_at_least\": {",
           (unsigned long long)T, (unsigned long long)a.nodes, (unsigned long long)a.capped, seconds);
    u64 c = 0;
    bool f = true;
    for (int i = 39; i >= lg(T); i--) {
        c += a.by_t[i];
        if (c) {
            printf("%s\"%llu\": %llu", f ? "" : ", ", 1ULL << i, (unsigned long long)c);
            f = false;
        }
    }
    printf("}, \"nodes_by_depth_from\": {");
    f = true;
    for (int i = 0; i < 40; i++)
        if (a.by_d[i]) {
            printf("%s\"%llu\": %llu", f ? "" : ", ", 1ULL << i, (unsigned long long)a.by_d[i]);
            f = false;
        }
    printf("}}\n");
}

// The nodes sorted by rows, each with its parent = the innermost interval around it. Every ancestor of a node is in v
// (same or more rows, smaller depth), so the spans (pd, d] are those of the full suffix tree; nothing may be dropped
// before this step.
static void link_parents(Nodes& v, std::vector<uint32_t>& par) {
    __gnu_parallel::sort(v.begin(), v.end(),
                         [](const N& x, const N& y) { return x.lo != y.lo ? x.lo < y.lo : x.hi > y.hi; });
    std::vector<u64> stk;
    par.assign(v.size(), ~0u);
    if (v.size() >> 32)
        throw std::runtime_error("over 2^32 nodes");
    for (u64 i = 0; i < v.size(); i++) {
        while (!stk.empty() && v[stk.back()].hi <= v[i].lo)
            stk.pop_back();
        v[i].pd = stk.empty() ? 0 : v[stk.back()].d;
        if (!stk.empty())
            par[i] = (uint32_t)stk.back();
        if (v[i].pd >= v[i].d || (!stk.empty() && v[i].hi > v[stk.back()].hi))
            throw std::runtime_error("intervals do not nest");
        stk.push_back(i);
    }
}

// Every node into the table under one or two prefixes of its string (the depths a query looks up first), with a place
// of the string in the text. node_of: the node of every slot, if wanted. Returns the nodes left out.
static u64 fill_slots(const Shard& s, const Nodes& v, HtSlot* HS, u64 ns, std::vector<uint32_t>& node_of, int threads) {
    const bool events = !node_of.empty();
    u64 bad = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) reduction(+ : bad)
    for (u64 c = 0; c < v.size(); c += 64) {
        const u64 e = std::min<u64>(c + 64, v.size());
        std::vector<u64> rows, pos;
        for (u64 i = c; i < e; i++)
            if (v[i].pos == NONE64)
                rows.push_back(v[i].lo);
            else
                pos.push_back(v[i].pos);
        if (!rows.empty())  // all or none
            s.locate_rows(rows, pos);
        // the text, the slots and their nodes are far apart in memory: each is asked for ahead, for all 64 nodes
        struct Key {
            u64 h, slot;
            uint32_t node;
        } keys[128];
        int nk = 0;
        if (!s.text.z)
            for (u64 p : pos)
                if (p < s.text.end())
                    s.text.fetch(p);
        std::string tmp;
        for (u64 i = c; i < e; i++) {
            const N& x = v[i];
            const uint32_t f1 = x.pd + 1, f2 = fattest(x.pd, x.d);
            if (pos[i - c] + x.d > s.text.end()) {
                bad++;
                continue;
            }  // string runs into the terminator: left out, queries fall back
            tmp.clear();
            s.text.copy(pos[i - c], std::max(f1, f2), tmp);
            for (int k = 0; k < (f1 == f2 ? 1 : 2); k++) {
                const u64 h = ht_hash((const u8*)tmp.data(), k ? f2 : f1), y = reduce(h, ns);
                keys[nk++] = {h, y, (uint32_t)i};
                __builtin_prefetch(HS + y, 1);
                if (events)
                    __builtin_prefetch(&node_of[y], 1);
            }
        }
        for (int k = 0; k < nk; k++) {
            const N& x = v[keys[k].node];
            const u64 h = keys[k].h, cnt = x.hi - x.lo;
            const HtSlot z{((h & ((1ULL << 30) - 1)) << 34) | ((u64)x.d << 21) | ((u64)x.pd << 8) | (cnt >> 28),
                           ((cnt & ((1ULL << 28) - 1)) << 36) | pos[keys[k].node - c]};
            u64 tried = 0;
            for (u64 y = keys[k].slot;; y = y + 1 == ns ? 0 : y + 1) {
                u64 zero = 0;
                if (tried++ == ns) {  // never with a table of zeros that has a slot per key
                    fprintf(stderr, "ilogs_heavy: no free slot among %llu\n", (unsigned long long)ns);
                    abort();
                }
                if (!HS[y].a &&
                    __atomic_compare_exchange_n(&HS[y].a, &zero, z.a, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
                    HS[y].b = z.b;
                    if (events)
                        node_of[y] = keys[k].node;
                    break;
                }
            }
        }
    }
    return bad;
}

static bool write_tree(const std::string& fn, const HtHeader& hd, const HtSlot* HS) {
    FILE* g = fopen((fn + ".tmp").c_str(), "wb");
    bool ok = g && fwrite(&hd, sizeof(hd), 1, g) == 1 && fwrite(HS, sizeof(HtSlot), hd.nslots, g) == hd.nslots;
    ok = g && fclose(g) == 0 && ok;
    if (ok)
        rename((fn + ".tmp").c_str(), fn.c_str());
    return ok;
}

// The strings of the nodes f with the rows of each without its first byte
static std::vector<SetString> set_strings(const Shard& s, const Nodes& v, const Frequent& f) {
    std::vector<SetString> out(f.size());
#pragma omp parallel for schedule(dynamic, 64)
    for (size_t i = 0; i < f.size(); i++) {
        const N& x = v[f.node[i]];
        std::vector<u64> at{x.pos};
        if (x.pos == NONE64)
            s.locate_rows({x.lo}, at);
        std::string t;
        s.text.copy(at[0] + 1, x.d - 1, t);
        SetString& o = out[i] = {x.lo, x.hi, 0, 0};
        if (t.find_first_of("\xff\xfa") != std::string::npos)
            continue;  // the rest lies in the next event
        o.hi1 = s.h.n;
        for (size_t k = t.size(); k-- > 0 && o.lo1 < o.hi1;)
            s.bstep((u8)t[k], o.lo1, o.hi1);
    }
    return out;
}

// group number of every document: equal values of "session": "..." in the metadata line get one number
static std::vector<uint32_t> doc_groups(const Shard& s, int T, const std::string& key, u64& ng) {
    const u64 nd = s.h.ndocs;
    std::vector<u64> h(nd);
    const std::string k = "\"" + key + "\"";
#pragma omp parallel for schedule(static) num_threads(T)
    for (u64 d = 0; d < nd; d++) {
        std::string m;
        s.meta.copy(s.meta_start[d], s.meta_start[d + 1] - s.meta_start[d], m);
        size_t a = m.find(k);
        u64 v = d | 1ULL << 63;  // without the field: a group of its own
        if (a != std::string::npos && (a = m.find('"', m.find(':', a + k.size()))) != std::string::npos) {
            const size_t e = m.find('"', a + 1);
            v = ht_hash((const u8*)m.data() + a + 1, (uint32_t)(e - a - 1)) >> 1;
        }
        h[d] = v;
    }
    std::vector<u64> u(h);
    __gnu_parallel::sort(u.begin(), u.end());
    u.erase(std::unique(u.begin(), u.end()), u.end());
    ng = u.size();
    std::vector<uint32_t> g(nd);
#pragma omp parallel for schedule(static) num_threads(T)
    for (u64 d = 0; d < nd; d++)
        g[d] = (uint32_t)(std::lower_bound(u.begin(), u.end(), h[d]) - u.begin());
    return g;
}

// What the pass over the rows needs from the fields (cols.bin)
struct Fields {
    Classes classes;
    std::vector<NearValue> values;
    std::vector<CtValue> common;
    EventFacts facts;
    Fields(const std::string& dir, const Shard& s, int threads, const Options& opt) {
        Cols cols;
        cols.read(dir, false, s.h.ndocs);
        if (!s.row_events || !cols.c.count("tool"))
            throw std::runtime_error("needs rows.bin and cols.bin");
        classes = event_classes(cols, s.h.ndocs);
        std::vector<u64> has;
        values = near_values(cols, s.h.ndocs, has);
        facts.set_kinds(classes.of_event, has, threads);
        facts.group = doc_groups(s, threads, opt.group_field, facts.groups);
        facts.classes = (u32)classes.list.size();
        facts.values = (int)values.size();
        common = common_values(classes, s.h.ndocs, facts.common);
        facts.ncommon = common.size();
        facts.set_times(cols.c.at("time"), s.h.ndocs);
    }
};

// What the pass over the rows gives: ev.bin (the events of every node, equal records once), counts.bin, sets.bin and
// near.bin. node_of: the node of every slot of the table
static void write_events_of_rows(const std::string& dir, const Shard& s, const Nodes& v,
                                 const std::vector<uint32_t>& par, const HtSlot* slots, std::vector<uint32_t>& node_of,
                                 const Fields& fields, int threads, const Options& opt) {
    // left by ilogs_build2; without them listed.bin is not made
    unlink((dir + "/listed.bin").c_str());
    const bool list = list_left(dir, "few");
    const EventFacts& facts = fields.facts;
    Frequent counted, with_set;
    counted.find(v, opt.min_rows, threads);
    // and 2 rows for every zone of events, as a set has 2 bytes per zone. (With 8, counts of two strings together
    // took 1.5 times as long on 175 M short events)
    with_set.find(v, std::max<u64>({s.h.n / opt.top, 1024, s.h.ndocs / 2048}), threads);
    const double t0 = now();
    RowPass<Nodes> pass(s, v, par, facts, counted, with_set, opt.full_docs, threads);
    pass.run(threads);
    const double t1 = now();
    printf("{\"kinds\": %zu, \"classes\": %u, \"groups\": %lu, \"rows_s\": %.1f}\n", facts.kinds.size(), facts.classes,
           facts.groups, t1 - t0);
    fflush(stdout);
    // the sets take as long to write as the other files together
    std::future<void> sets = std::async(std::launch::async, [&] {
        omp_set_num_threads(threads);
        write_sets(dir + "/sets.bin", s, set_strings(s, v, with_set), std::move(pass.sets), threads);
    });
    write_near(dir + "/near.bin", s.h.n, s.h.ndocs, fields.values, pass.groups, pass.numbers);
    const Packed packed = pack_records(pass.full, counted.size());
    const CtHeader counts =
        write_counts(dir + "/counts.bin", s, opt.min_rows, opt.full_docs, fields.classes, fields.common, packed);
    printf("{\"count_bytes\": %lu, \"strings\": %zu, \"records\": %lu}\n", counts.bytes, counted.size(),
           packed.records);
    const u64 before = pass.rec.size();
    std::vector<u32> full(before, 0);  // per node: the number of its full record
#pragma omp parallel for schedule(static) num_threads(threads)
    for (size_t i = 0; i < counted.size(); i++) {
        full[counted.node[i]] = packed.number[i];
        pass.rec[counted.node[i]] = EvRec{};  // not in ev.bin too
    }
    std::vector<u32> record;  // of every node, by way of one of its slots
    if (list) {
        record.assign(v.size(), Listing::NO_RECORD);
#pragma omp parallel for schedule(static) num_threads(threads)
        for (u64 y = 0; y < node_of.size(); y++)
            if (slots[y].a)
                __atomic_store_n(&record[node_of[y]], (u32)y, __ATOMIC_RELAXED);
    }
    unique_records(pass.rec, node_of, threads, full);
    std::vector<u32>().swap(full);
#pragma omp parallel for schedule(static) num_threads(threads)
    for (u64 i = 0; i < record.size(); i++)
        if (record[i] != Listing::NO_RECORD)
            record[i] = node_of[record[i]];
    EvHeader about;
    about.full_at = counts.at_data;
    about.full_shift = counts.shift;
    about.full_bytes = counts.bytes;
    if (!write_events(dir + "/ev.bin", v.size(), pass.rec, node_of, about))
        throw std::runtime_error("write ev.bin failed");
    const double t2 = now();
    if (list) {
        auto few = take_list<SmallNode>(list_name(dir, "few"), s.h.n, Listing::FEW, Listing::SHORT, threads);
        const auto events_of = [&](u32 x) {
            return x & HeavyTree::FULL ? ((const EvRec*)&packed.data[(u64)(x & ~HeavyTree::FULL) << packed.shift])->docs
                                       : pass.rec[x].docs;
        };
        write_listed(dir + "/listed.bin", s, v, par, record, events_of, pass.rec.size(), std::move(few), threads);
    }
    const double t3 = now();
    sets.get();
    printf("{\"records\": %lu, \"different\": %lu, \"near_counts_events_s\": %.1f, \"listed_s\": %.1f, ", before,
           pass.rec.size(), t2 - t1, t3 - t2);
    printf("\"then_sets_s\": %.1f}\n", now() - t3);
}

// the nodes of all threads in one list
static Nodes gather(std::vector<Nodes>& out, u64 nodes) {
    Nodes v;
    v.reserve(nodes);
    for (auto& o : out) {
        v.insert(v.end(), o.begin(), o.end());
        Nodes().swap(o);
    }
    return v;
}

// slots of the table: a node has one or two keys, and three of four slots are used
static u64 slots_for(const Nodes& v, int threads) {
    u64 keys = 0;
#pragma omp parallel for schedule(static) num_threads(threads) reduction(+ : keys)
    for (u64 i = 0; i < v.size(); i++)
        keys += v[i].pd + 1 == fattest(v[i].pd, v[i].d) ? 1 : 2;
    return std::max<u64>(1024, keys + keys / 3);
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: ilogs_heavy SHARD THREADS T [MAXDEPTH]\n");
        return 1;
    }
    const std::string dir = argv[1];
    const int threads = atoi(argv[2]);
    const u64 T = strtoull(argv[3], nullptr, 10);
    const uint32_t MD = argc > 4 ? std::min<uint32_t>(atoi(argv[4]), HT_MAXD) : HT_MAXD;
    const bool write = argc > 5 && !strcmp(argv[5], "write");
    const Options opt;
    if (write)
        unlink((dir + "/ht.bin").c_str());
    std::vector<Nodes> out(threads);
    Shard s;
    s.open(dir, false);
    if (!s.row_events)  // written by ilogs_build2, with the list
        s.row_events.open(dir + "/rows.bin", false, s.h.n, s.h.ndocs);
    std::vector<const Region*> files{&s.wt, &s.row_events.r};
    files.insert(files.end(), s.text.parts.begin(), s.text.parts.end());
    in_memory(files, threads);
    const double t0 = now();
    Nodes v;
    if (write)  // left by ilogs_build2, else searched for in the index
        v = take_list<N>(list_name(dir, "nodes"), s.h.n, T, MD, threads);
    if (v.empty() && s.wt.p) {
        const St a = enumerate(s, T, MD, threads, write, out);
        print_counts(a, T, now() - t0);
        v = gather(out, a.nodes);
    }
    if (!write)
        return 0;
    const double t1 = now();
    if (s.h.n >> 36) {
        fprintf(stderr, "text over 2^36 bytes\n");
        return 1;
    }
    omp_set_num_threads(threads);
    std::future<std::unique_ptr<Fields>> fields;  // meanwhile
    if (opt.events)
        fields = std::async(std::launch::async, [&] {
            omp_set_num_threads(threads);  // it holds for the thread that sets it
            return std::make_unique<Fields>(dir, s, threads, opt);
        });
    std::vector<uint32_t> par;
    try {
        link_parents(v, par);
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    const double t2 = now();
    const u64 ns = slots_for(v, threads);
    HtHeader hd;
    hd.nslots = ns;
    hd.nnodes = v.size();
    hd.T = T;
    hd.maxd = MD;
    hd.pad[0] = 1;
    BigArray<HtSlot> table(ns);
    HtSlot* const HS = &table[0];
    std::vector<uint32_t> node_of(opt.events ? ns : 0, 0);
    unlink((dir + "/ev.bin").c_str());
    const u64 bad = fill_slots(s, v, HS, ns, node_of, threads);
    const double t3 = now();
    std::future<bool> tree = std::async(std::launch::async, [&] { return write_tree(dir + "/ht.bin", hd, HS); });
    if (opt.events) {
        try {
            write_events_of_rows(dir, s, v, par, HS, node_of, *fields.get(), threads, opt);
        } catch (const std::exception& e) {
            fprintf(stderr, "%s\n", e.what());
            return 1;
        }
    }
    if (!tree.get()) {
        fprintf(stderr, "write failed\n");
        return 1;
    }
    printf(
        "{\"ht_nodes\": %llu, \"slots\": %llu, \"bytes\": %llu, \"left_out\": %llu, \"enumerate_s\": %.1f, \"sort_parents_s\": %.1f, \"locate_hash_s\": %.1f, \"write_s\": %.1f, \"seconds\": %.1f}\n",
        (unsigned long long)v.size(), (unsigned long long)ns, (unsigned long long)(sizeof(hd) + ns * sizeof(HtSlot)),
        (unsigned long long)bad, t1 - t0, t2 - t1, t3 - t2, now() - t3, now() - t0);
    // the program would take as long to give back the pages of the files at its end, by one thread
    constexpr u64 STEP = 1 << 26;
    for (const Region* r : files)
        by_few(r->mapped ? (r->n + STEP - 1) / STEP : 0, PAGE_THREADS / 2,
               [&](u64 k) { madvise(r->p + k * STEP, std::min(STEP, r->n - k * STEP), MADV_DONTNEED); });
}
