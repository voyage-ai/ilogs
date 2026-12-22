// fsx_heavy INDEX THREADS T [MAXDEPTH]          counts the nodes only
// fsx_heavy INDEX THREADS T [MAXDEPTH] write    writes ht.bin (Shard::ht_count)
// Counts the suffix-tree internal nodes (right-maximal strings) with at least T rows, by row count and depth: the size of the
// "heavy-string tree" (every pattern with >= T matches has one such node as its locus). A node W is held as the row
// boundaries of its children (W followed by each byte); aW has the boundaries' ranks, and is a node when at least two
// children survive. Every suffix of a heavy right-maximal string is one too, so left extension from the root reaches all.
#include "fsx.hpp"
#include "events.hpp"
#include <parallel/algorithm>
using namespace fsx;

struct Nd { uint32_t depth; std::vector<u64> b; };

// ranks of all boundaries for byte a, dropping empty children; false: fewer than T rows or not right-maximal
static bool extend(const Shard& s, u8 a, const Nd& w, u64 T, Nd& r) {
    u64 lo = w.b.front(), hi = w.b.back();
    s.bstep(a, lo, hi);
    if (hi - lo < T) return false;
    r.b.clear(); r.b.push_back(lo);
    for (size_t i = 1; i + 1 < w.b.size(); i += 2) {  // two boundaries per walk
        u64 x = w.b[i], y = i + 2 < w.b.size() ? w.b[i + 1] : w.b[i];
        int nd = 0;
        for (uint32_t d = 0; d < s.h.code_len[a]; d++) s.level(nd, s.h.code[a], d, x, y);
        x += s.h.C[a]; y += s.h.C[a];
        if (x > r.b.back()) r.b.push_back(x);
        if (y > r.b.back()) r.b.push_back(y);
    }
    if (r.b.back() == hi) { if (r.b.size() < 3) return false; }
    else { r.b.push_back(hi); if (r.b.size() < 3) return false; }
    r.depth = w.depth + 1;
    return true;
}

int main(int argc, char** argv) {
    setenv("FSX_RAW_TEXT", "1", 1);  // build from the raw text even when a coded copy exists
    if (argc < 4) { fprintf(stderr, "usage: fsx_heavy SHARD THREADS T [MAXDEPTH]\n"); return 1; }
    const int threads = atoi(argv[2]);
    const u64 T = strtoull(argv[3], nullptr, 10);
    const uint32_t MD = argc > 4 ? std::min<uint32_t>(atoi(argv[4]), HT_MAXD) : HT_MAXD;
    const bool write = argc > 5 && !strcmp(argv[5], "write");
    if (write) unlink((std::string(argv[1]) + "/ht.bin").c_str());
    struct N { u64 lo, hi; uint32_t d, pd; };
    std::vector<std::vector<N>> out(threads);
    Shard s; s.open(argv[1], true);
    std::vector<u8> sym;
    for (int c = 0; c < 256; c++) if (s.h.C[c + 1] - s.h.C[c] >= T && s.h.code_len[c]) sym.push_back((u8)c);
    double t0 = now();
    std::vector<Nd> fr(1);
    fr[0].depth = 0;
    for (int c = 0; c <= 256; c++) if (fr[0].b.empty() || s.h.C[c] > fr[0].b.back()) fr[0].b.push_back(s.h.C[c]);
    struct St { u64 nodes = 0, by_t[40] = {}, by_d[40] = {}, capped = 0; };
    std::vector<St> st(threads);
    auto lg = [](u64 v) { return 63 - __builtin_clzll(v | 1); };
    auto rec = [&](St& z, const Nd& w) { z.nodes++; z.by_t[lg(w.b.back() - w.b.front())]++; z.by_d[lg(w.depth)]++; };
    // work sharing: levels are expanded in parallel until the frontier is large; then depth-first per item, and a thread
    // whose private stack is large while others idle hands the older half back
    std::vector<Nd> pool = std::move(fr);
    int idle = 0; bool done = false;
#pragma omp parallel num_threads(threads)
    {
        St& z = st[omp_get_thread_num()];
        std::vector<Nd> stk; Nd r; bool was_idle = false;
        while (!done) {
            if (stk.empty()) {
#pragma omp critical(pool)
                {
                    if (!pool.empty()) {
                        size_t k = std::max<size_t>(1, std::min<size_t>(256, pool.size() / (2 * threads)));
                        while (k-- && !pool.empty()) { stk.push_back(std::move(pool.back())); pool.pop_back(); }
                        if (was_idle) { idle--; was_idle = false; }
                    } else {
                        if (!was_idle) { idle++; was_idle = true; }
                        if (idle == threads) done = true;
                    }
#pragma omp flush
                }
                if (stk.empty()) { usleep(50); continue; }
            }
            for (int it = 0; it < 256 && !stk.empty(); it++) {
                Nd w = std::move(stk.back()); stk.pop_back();
                if (w.depth) rec(z, w);
                if (w.depth && write) out[omp_get_thread_num()].push_back({w.b.front(), w.b.back(), w.depth, 0});
                if (w.depth >= MD) { z.capped++; continue; }
                for (u8 a : sym) if (extend(s, a, w, T, r)) stk.push_back(r);
            }
            if (stk.size() > 8 && *(volatile int*)&idle > 0) {
#pragma omp critical(pool)
                {
                    const size_t h = stk.size() / 2;
                    for (size_t i = 0; i < h; i++) pool.push_back(std::move(stk[i]));
                    stk.erase(stk.begin(), stk.begin() + h);
                }
            }
        }
    }
    St a;
    for (auto& z : st) { a.nodes += z.nodes; a.capped += z.capped; for (int i = 0; i < 40; i++) { a.by_t[i] += z.by_t[i]; a.by_d[i] += z.by_d[i]; } }
    printf("{\"T\": %llu, \"nodes\": %llu, \"at_depth_cap\": %llu, \"seconds\": %.1f, \"nodes_with_rows_at_least\": {", (unsigned long long)T, (unsigned long long)a.nodes, (unsigned long long)a.capped, now() - t0);
    u64 c = 0; bool f = true;
    for (int i = 39; i >= lg(T); i--) { c += a.by_t[i]; if (c) { printf("%s\"%llu\": %llu", f ? "" : ", ", 1ULL << i, (unsigned long long)c); f = false; } }
    printf("}, \"nodes_by_depth_from\": {"); f = true;
    for (int i = 0; i < 40; i++) if (a.by_d[i]) { printf("%s\"%llu\": %llu", f ? "" : ", ", 1ULL << i, (unsigned long long)a.by_d[i]); f = false; }
    printf("}}\n");
    if (!write) return 0;
    const double t1 = now();
    if (s.h.n >> 36) { fprintf(stderr, "text over 2^36 bytes\n"); return 1; }
    std::vector<N> v; v.reserve(a.nodes);
    for (auto& o : out) { v.insert(v.end(), o.begin(), o.end()); std::vector<N>().swap(o); }
    omp_set_num_threads(threads);
    __gnu_parallel::sort(v.begin(), v.end(), [](const N& x, const N& y) { return x.lo != y.lo ? x.lo < y.lo : x.hi > y.hi; });
    // parent = innermost enclosing interval. Every ancestor of a node is in v (same or more rows, smaller depth), so the
    // spans (pd, d] are those of the full suffix tree; nothing may be dropped before this step.
    std::vector<u64> stk;
    std::vector<uint32_t> par(v.size(), ~0u);
    if (v.size() >> 32) { fprintf(stderr, "over 2^32 nodes\n"); return 1; }
    for (u64 i = 0; i < v.size(); i++) {
        while (!stk.empty() && v[stk.back()].hi <= v[i].lo) stk.pop_back();
        v[i].pd = stk.empty() ? 0 : v[stk.back()].d;
        if (!stk.empty()) par[i] = (uint32_t)stk.back();
        if (v[i].pd >= v[i].d || (!stk.empty() && v[i].hi > v[stk.back()].hi)) { fprintf(stderr, "intervals do not nest\n"); return 1; }
        stk.push_back(i);
    }
    const double t2 = now();
    u64 keys = 0;
#pragma omp parallel for schedule(static) num_threads(threads) reduction(+ : keys)
    for (u64 i = 0; i < v.size(); i++) keys += v[i].pd + 1 == fattest(v[i].pd, v[i].d) ? 1 : 2;
    const u64 ns = std::max<u64>(1024, keys + keys / 3);  // load 0.75
    HtHeader hd; hd.nslots = ns; hd.nnodes = v.size(); hd.T = T; hd.maxd = MD; hd.pad[0] = 1;
    HtSlot* HS = (HtSlot*)big_alloc(ns * sizeof(HtSlot));
    const bool events = !getenv("FSX_NO_EVENTS");
    std::vector<uint32_t> node_of(events ? ns : 0, 0);  // ev.bin: the node of every slot
    unlink((std::string(argv[1]) + "/ev.bin").c_str());
    u64 bad = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) reduction(+ : bad)
    for (u64 c = 0; c < v.size(); c += 64) {
        const u64 e = std::min<u64>(c + 64, v.size());
        std::vector<u64> rows, pos;
        for (u64 i = c; i < e; i++) rows.push_back(v[i].lo);
        s.locate_rows(rows, pos);
        std::string tmp;
        for (u64 i = c; i < e; i++) {
            const N& x = v[i];
            const u64 p = pos[i - c], cnt = x.hi - x.lo;
            const uint32_t f1 = x.pd + 1, f2 = fattest(x.pd, x.d);
            if (p + x.d > s.text.end()) { bad++; continue; }  // string runs into the terminator: left out, queries fall back
            tmp.clear(); s.text.copy(p, std::max(f1, f2), tmp);
            for (int k = 0; k < (f1 == f2 ? 1 : 2); k++) {
                const u64 h = ht_hash((const u8*)tmp.data(), k ? f2 : f1);
                const HtSlot z{((h & ((1ULL << 30) - 1)) << 34) | ((u64)x.d << 21) | ((u64)x.pd << 8) | (cnt >> 28), ((cnt & ((1ULL << 28) - 1)) << 36) | p};
                for (u64 y = reduce(h, ns);; y = y + 1 == ns ? 0 : y + 1) {
                    u64 zero = 0;
                    if (!HS[y].a && __atomic_compare_exchange_n(&HS[y].a, &zero, z.a, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) { HS[y].b = z.b; if (events) node_of[y] = (uint32_t)i; break; }
                }
            }
        }
    }
    const double t3 = now();
    const std::string fn = std::string(argv[1]) + "/ht.bin";
    FILE* g = fopen((fn + ".tmp").c_str(), "wb");
    bool ok = g && fwrite(&hd, sizeof(hd), 1, g) == 1 && fwrite(HS, sizeof(HtSlot), ns, g) == ns;
    ok = g && fclose(g) == 0 && ok;
    if (!ok) { fprintf(stderr, "write failed\n"); return 1; }
    rename((fn + ".tmp").c_str(), fn.c_str());
    if (events) {
        const double t4 = now();
        const std::vector<EvRec> rec = node_events(s, v, par, threads, getenv("FSX_GROUP") ? getenv("FSX_GROUP") : "session");
        EvHeader eh; eh.nslots = ns; eh.nnodes = v.size();
        const std::string en = std::string(argv[1]) + "/ev.bin"; const uint32_t zero = 0;
        FILE* e = fopen((en + ".tmp").c_str(), "wb");
        bool good = e && fwrite(&eh, sizeof(eh), 1, e) == 1 && fwrite(node_of.data(), 4, ns, e) == ns && (ns % 2 == 0 || fwrite(&zero, 4, 1, e) == 1) && fwrite(rec.data(), sizeof(EvRec), rec.size(), e) == rec.size();
        if (!e || fclose(e) || !good) { fprintf(stderr, "write ev.bin failed\n"); return 1; }
        rename((en + ".tmp").c_str(), en.c_str());
        printf("{\"events_bytes\": %llu, \"events_s\": %.1f}\n", (unsigned long long)(sizeof(eh) + (ns + 1) / 2 * 8 + rec.size() * sizeof(EvRec)), now() - t4);
    }
    printf("{\"ht_nodes\": %llu, \"slots\": %llu, \"bytes\": %llu, \"left_out\": %llu, \"enumerate_s\": %.1f, \"sort_parents_s\": %.1f, \"locate_hash_s\": %.1f, \"write_s\": %.1f, \"seconds\": %.1f}\n",
           (unsigned long long)v.size(), (unsigned long long)ns, (unsigned long long)(sizeof(hd) + ns * sizeof(HtSlot)), (unsigned long long)bad, t1 - t0, t2 - t1, t3 - t2, now() - t3, now() - t0);
}
