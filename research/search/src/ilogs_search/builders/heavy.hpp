// The frequent strings with their events, for ilogs_heavy and, while it still has the rows in memory, ilogs_build2:
// write_tree_files writes ht.bin (tree.hpp) and, by one pass over the events of the rows (row_pass.hpp), ev.bin,
// counts.bin, sets.bin, near.bin, listed.bin and starts.bin
#pragma once
#include "builders.hpp"
#include "query.hpp"
#include "events.hpp"
#include "counts_file.hpp"
#include "listed_file.hpp"
#include "near_file.hpp"
#include "sets_file.hpp"
#include "prefixes.hpp"
#include <atomic>
#include <functional>
#include <future>
#include <parallel/algorithm>

namespace ilogs_search {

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

static const u64 NONE64 = ~0ULL;  // no place in the text yet
typedef HeavyNode N;              // a node as it is stored
typedef Items<N> Nodes;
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

// The part of every node that listed.bin does not have: the lengths above this one. listed.bin has the strings of up to
// LONG bytes that lie in one event
static std::vector<u8> listed_part(const Shard& s, const Nodes& v, int threads) {
    if (!v.empty() && v[0].pos == NONE64)
        throw std::runtime_error("nodes without a place in the text");
    std::vector<u8> to(v.size());
#pragma omp parallel for schedule(dynamic, 4096) num_threads(threads)
    for (u64 i = 0; i < v.size(); i++) {
        // where the next event starts, or the text ends
        const u64* const e = std::lower_bound(s.doc_start, s.doc_start + s.h.ndocs, v[i].pos);
        const u64 end = e == s.doc_start + s.h.ndocs ? s.h.n - 1 : *e;
        to[i] = (u8)std::min<u64>(Listing::LONG, end - v[i].pos);
    }
    return to;
}
static u32 above(const N& x, u8 listed) {
    return std::max<u32>(x.pd, listed);
}

// Every node, but for what listed.bin has, into the table under one or two prefixes of its string (the depths a query
// looks up first), with a place of the string in the text. listed: listed_part; node_of: the node of every slot, if
// wanted. Returns the nodes left out.
static u64 fill_slots(const Shard& s, const Nodes& v, const std::vector<u8>& listed, HtSlot* HS, u64 ns,
                      std::vector<uint32_t>& node_of, int threads) {
    const bool events = !node_of.empty();
    u64 bad = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) reduction(+ : bad)
    for (u64 c = 0; c < v.size(); c += 64) {
        const u64 e = std::min<u64>(c + 64, v.size());
        std::vector<u32> deep;
        for (u64 i = c; i < e; i++)
            if (v[i].d > listed[i])
                deep.push_back((u32)i);
        // the text, the slots and their nodes are far apart in memory: each is asked for ahead, for all 64 nodes
        struct Key {
            u64 h, slot;
            uint32_t node;
        } keys[128];
        int nk = 0;
        if (!s.text.z)
            for (u32 i : deep)
                if (v[i].pos < s.text.end())
                    s.text.fetch(v[i].pos);
        std::string tmp;
        for (size_t i = 0; i < deep.size(); i++) {
            const N& x = v[deep[i]];
            const u32 from = above(x, listed[deep[i]]), f1 = from + 1, f2 = fattest(from, x.d);
            if (x.pos + x.d > s.text.end()) {
                bad++;
                continue;
            }  // string runs into the terminator: left out, queries fall back
            tmp.clear();
            s.text.copy(x.pos, std::max(f1, f2), tmp);
            for (int k = 0; k < (f1 == f2 ? 1 : 2); k++) {
                const u64 h = ht_hash((const u8*)tmp.data(), k ? f2 : f1), y = reduce(h, ns);
                keys[nk++] = {h, y, deep[i]};
                __builtin_prefetch(HS + y, 1);
                if (events)
                    __builtin_prefetch(&node_of[y], 1);
            }
        }
        for (int k = 0; k < nk; k++) {
            const u32 node = keys[k].node;
            const N& x = v[node];
            const u64 h = keys[k].h, cnt = x.hi - x.lo;
            const HtSlot z{((h & ((1ULL << 30) - 1)) << 34) | ((u64)x.d << 21) | ((u64)above(x, listed[node]) << 8) |
                               (cnt >> 28),
                           ((cnt & ((1ULL << 28) - 1)) << 36) | x.pos};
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
                        node_of[y] = node;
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
    return ok && !rename((fn + ".tmp").c_str(), fn.c_str());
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

// group number of every event: those with equal values of `key` in the metadata line get one number. The number of its
// session is known (cols.bin); the metadata, larger than the text if events are short, is read for the other events
static std::vector<uint32_t> doc_groups(const Shard& s, const Cols& cols, int T, const std::string& key, u64& ng) {
    const u64 nd = s.h.ndocs;
    const auto c = cols.c.find(key);
    const bool known = key == "session" && c != cols.c.end() && c->second.w == 4;
    const u32* const code = known ? (const u32*)c->second.p : nullptr;
    const std::string k = "\"" + key + "\"";
    std::vector<uint32_t> g(nd);
    std::vector<std::vector<std::pair<u64, u32>>> part(T);  // (what stands for the value, event) of the others
    ng = 0;
#pragma omp parallel num_threads(T) reduction(max : ng)
    {
        auto& own = part[omp_get_thread_num()];
        std::string m;
#pragma omp for schedule(static)
        for (u64 d = 0; d < nd; d++) {
            if (known && code[d]) {
                g[d] = code[d] - 1;
                ng = std::max<u64>(ng, code[d]);
                continue;
            }
            m.clear();
            s.meta.copy(s.meta_start[d], s.meta_start[d + 1] - s.meta_start[d], m);
            size_t a = m.find(k);
            u64 v = d | 1ULL << 63;  // without the field: a group of its own
            if (a != std::string::npos && (a = m.find('"', m.find(':', a + k.size()))) != std::string::npos) {
                const size_t e = m.find('"', a + 1);
                v = ht_hash((const u8*)m.data() + a + 1, (uint32_t)(e - a - 1)) >> 1;
            }
            own.push_back({v, (u32)d});
        }
    }
    std::vector<std::pair<u64, u32>> all;
    for (auto& p : part) {
        all.insert(all.end(), p.begin(), p.end());
        std::vector<std::pair<u64, u32>>().swap(p);
    }
    __gnu_parallel::sort(all.begin(), all.end());
    for (size_t i = 0; i < all.size(); i++) {
        ng += !i || all[i].first != all[i - 1].first;
        g[all[i].second] = (uint32_t)(ng - 1);
    }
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
        if (!cols.c.count("tool"))
            throw std::runtime_error("needs cols.bin");
        classes = event_classes(cols, s.h.ndocs);
        std::vector<u64> has;
        values = near_values(cols, s.h.ndocs, has);
        facts.set_kinds(classes.of_event, has, threads);
        facts.group = doc_groups(s, cols, threads, opt.group_field, facts.groups);
        facts.classes = (u32)classes.list.size();
        facts.values = (int)values.size();
        common = common_values(classes, s.h.ndocs, facts.common);
        facts.ncommon = common.size();
        facts.set_times(cols.c.at("time"), s.h.ndocs);
    }
};

// What write_tree_files calls
struct TreeCalls {
    std::function<void()> rows;  // returns when s.row_events can be read
    std::function<void()> passed = [] {
    };  // all rows were gone through: that took the most memory
    std::function<void()> rows_read = [] {
    };  // s.row_events is not read any more
    std::function<void()> written = [] {
    };  // all files are there; the memory is given back afterwards
};

// What the pass over the rows gives: ev.bin (the events of every node, equal records once), counts.bin, sets.bin and
// near.bin, and from the nodes and `few`, the strings of fewer rows, listed.bin and starts.bin. node_of: the node of
// every slot of the table; in_tree: how many nodes it has
static void write_events_of_rows(const std::string& dir, const Shard& s, const Nodes& v,
                                 const std::vector<uint32_t>& par, std::vector<uint32_t> node_of, u64 in_tree,
                                 const Fields& fields, const SortedFew& few, int threads, const Options& opt,
                                 const TreeCalls& call) {
    unlink((dir + "/listed.bin").c_str());
    unlink((dir + "/starts.bin").c_str());
    const EventFacts& facts = fields.facts;
    Frequent counted, with_set;
    counted.find(v, opt.min_rows, threads);
    // and 2 rows for every zone of events, as a set has 2 bytes per zone. (With 8, counts of two strings together
    // took 1.5 times as long on 175 M short events)
    with_set.find(v, std::max<u64>({s.h.n / opt.top, 1024, s.h.ndocs / 2048}), threads);
    const double t0 = now();
    RowPass<Nodes> pass(s, v, par, facts, counted, with_set, opt.full_docs, threads);
    pass.run(threads);
    call.passed();
    const double t1 = now();
    printf("{\"kinds\": %zu, \"classes\": %u, \"groups\": %lu, \"rows_s\": %.1f}\n", facts.kinds.size(), facts.classes,
           facts.groups, t1 - t0);
    fflush(stdout);
    // the sets take as long to write as the other files together
    std::future<void> sets = std::async(std::launch::async, [&] {
        omp_set_num_threads(threads);
        write_sets(dir + "/sets.bin", s, set_strings(s, v, with_set), std::move(pass.sets), threads);
    });
    std::future<void> near = std::async(std::launch::async, [&] {
        omp_set_num_threads(threads);
        write_near(dir + "/near.bin", s.h.n, s.h.ndocs, fields.values, pass.groups, pass.numbers);
    });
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
    std::vector<u32> number;  // of the record of every node
    unique_records(pass.rec, full, number, threads);
    std::vector<u32>().swap(full);
#pragma omp parallel for schedule(static) num_threads(threads)
    for (u64 y = 0; y < node_of.size(); y++)
        node_of[y] = number[node_of[y]];  // (any for an empty slot)
    EvHeader about;
    about.full_at = counts.at_data;
    about.full_shift = counts.shift;
    about.full_bytes = counts.bytes;
    std::future<bool> events = std::async(
        std::launch::async, [&] { return write_events(dir + "/ev.bin", in_tree, pass.rec, node_of, about); });
    const double t2 = now();
    const auto events_of = [&](u32 x) {
        return x & HeavyTree::FULL ? ((const EvRec*)&packed.data[(u64)(x & ~HeavyTree::FULL) << packed.shift])->docs
                                   : pass.rec[x].docs;
    };
    write_listed(dir + "/listed.bin", dir + "/starts.bin", s, v, par, number, events_of, pass.rec.size(), few, threads);
    const double t3 = now();
    call.rows_read();
    sets.get();
    near.get();
    if (!events.get())
        throw std::runtime_error("write ev.bin failed");
    call.written();
    printf("{\"records\": %lu, \"different\": %lu, \"counts_events_s\": %.1f, \"listed_s\": %.1f, ", before,
           pass.rec.size(), t2 - t1, t3 - t2);
    printf("\"then_waited_s\": %.1f}\n", now() - t3);
}

// slots of the table: a node has one or two keys, and three of four slots are used. nodes: how many it has
static u64 slots_for(const Nodes& v, const std::vector<u8>& listed, u64& nodes, int threads) {
    u64 keys = 0, n = 0;
#pragma omp parallel for schedule(static) num_threads(threads) reduction(+ : keys, n)
    for (u64 i = 0; i < v.size(); i++)
        if (v[i].d > listed[i]) {
            const u32 from = above(v[i], listed[i]);
            keys += from + 1 == fattest(from, v[i].d) ? 1 : 2;
            n++;
        }
    nodes = n;
    return std::max<u64>(1024, keys + keys / 3);
}

// ht.bin and, with opt.events, the files of write_events_of_rows, from the nodes v (in any order). s is as after
// Shard::open, or as much of it as is asked for here: text, metadata, BWT and, once call.rows() returns, row_events
static void write_tree_files(const std::string& dir, Shard& s, Nodes v, Items<SmallNode> few, u64 T, uint32_t MD,
                             int threads, const Options& opt, TreeCalls call) {
    const double t1 = now();
    if (s.h.n >> 36)
        throw std::runtime_error("text over 2^36 bytes");
    omp_set_num_threads(threads);
    std::future<std::unique_ptr<Fields>> fields;  // meanwhile
    if (opt.events)
        fields = std::async(std::launch::async, [&] {
            omp_set_num_threads(threads);  // it holds for the thread that sets it
            return std::make_unique<Fields>(dir, s, threads, opt);
        });
    std::vector<uint32_t> par;
    link_parents(v, par);
    const double t2 = now();
    HtHeader hd;
    std::vector<u8> listed = listed_part(s, v, threads);
    const u64 ns = slots_for(v, listed, hd.nnodes, threads);
    hd.nslots = ns;
    hd.T = T;
    hd.maxd = MD;
    hd.any_size = 1;
    hd.above = Listing::LONG;
    BigArray<HtSlot> table(ns);
    HtSlot* const HS = &table[0];
    std::vector<uint32_t> node_of(opt.events ? ns : 0, 0);
    unlink((dir + "/ev.bin").c_str());
    const u64 bad = fill_slots(s, v, listed, HS, ns, node_of, threads);
    std::vector<u8>().swap(listed);
    const double t3 = now();
    std::future<bool> tree = std::async(std::launch::async, [&] { return write_tree(dir + "/ht.bin", hd, HS); });
    double t4 = t3;
    if (opt.events) {
        const auto have = fields.get();
        const SortedFew sorted(std::move(few), s.h.n, threads);
        call.rows();
        t4 = now();
        const auto written = call.written;
        call.written = [&] {
            if (!tree.get())
                throw std::runtime_error("write failed");
            written();
        };
        write_events_of_rows(dir, s, v, par, std::move(node_of), hd.nnodes, *have, sorted, threads, opt, call);
    } else if (!tree.get())
        throw std::runtime_error("write failed");
    printf("{\"ht_nodes\": %llu, \"slots\": %llu, \"bytes\": %llu, \"left_out\": %llu, \"sort_parents_s\": %.1f, "
           "\"locate_hash_s\": %.1f, \"waited_s\": %.1f, \"write_s\": %.1f, \"seconds\": %.1f}\n",
           (unsigned long long)hd.nnodes, (unsigned long long)ns,
           (unsigned long long)(sizeof(hd) + ns * sizeof(HtSlot)), (unsigned long long)bad, t2 - t1, t3 - t2, t4 - t3,
           now() - t4, now() - t1);
}

}  // namespace ilogs_search
