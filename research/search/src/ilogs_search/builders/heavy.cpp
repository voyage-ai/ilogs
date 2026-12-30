// ilogs_heavy INDEX THREADS T [MAXDEPTH]          counts the nodes only
// ilogs_heavy INDEX THREADS T [MAXDEPTH] write    writes ht.bin, listed.bin, starts.bin and, by one pass over the
//                                                 events of the rows (row_pass.hpp), ev.bin, counts.bin, sets.bin and
//                                                 near.bin
// Counts the suffix-tree internal nodes (right-maximal strings) with at least T rows, by row count and depth: the size
// of the "heavy-string tree" (every pattern with >= T matches has one such node as its locus). A node W is held as the
// row boundaries of its children (W followed by each byte); aW has the boundaries' ranks, and is a node when at least
// two children survive. Every suffix of a heavy right-maximal string is one too, so left extension from the root
// reaches all.
#include "heavy.hpp"
using namespace ilogs_search;

// a node while the tree is walked: its depth and the row boundaries of its children
struct Nd {
    uint32_t depth;
    std::vector<u64> b;
};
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
static St enumerate(const Shard& s, u64 T, uint32_t MD, int threads) {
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
    if (write) {
        if (!list_left("nodes") || (opt.events && !list_left("few"))) {
            fprintf(stderr, "ilogs_heavy: needs the lists that ilogs_build2 leaves (ILOGS_LISTS)\n");
            return 1;
        }
        unlink((dir + "/ht.bin").c_str());
    }
    Shard s;
    s.open(dir, false);
    if (!s.row_events)  // written by ilogs_build2, with the list
        s.row_events.open(dir + "/rows.bin", false, s.h.n, s.h.ndocs);
    std::vector<const Region*> files{&s.wt, &s.row_events.r};
    files.insert(files.end(), s.text.parts.begin(), s.text.parts.end());
    in_memory(files, threads);
    const double t0 = now();
    if (!write) {
        const St a = enumerate(s, T, MD, threads);
        print_counts(a, T, now() - t0);
        return 0;
    }
    // left by ilogs_build2
    Nodes v = take_list<N>(list_name("nodes"), s.h.n, T, MD, threads);
    Items<SmallNode> few;
    if (opt.events)
        few = take_list<SmallNode>(list_name("few"), s.h.n, Listing::FEW, Listing::SHORT, threads);
    write_tree_files(dir, s, std::move(v), std::move(few), T, MD, threads, opt, {[&] {
                         if (!s.row_events)
                             throw std::runtime_error("needs rows.bin");
                     }});
    // the program would take as long to give back the pages of the files at its end, by one thread
    constexpr u64 STEP = 1 << 26;
    for (const Region* r : files)
        by_few(r->mapped ? (r->n + STEP - 1) / STEP : 0, PAGE_THREADS / 2,
               [&](u64 k) { madvise(r->p + k * STEP, std::min(STEP, r->n - k * STEP), MADV_DONTNEED); });
}
