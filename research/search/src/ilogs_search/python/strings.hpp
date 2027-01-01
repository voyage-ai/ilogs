// Plain strings on an Index, without the query planner: how often a string occurs, where, the text around it and its
// newest events. The first versions of the engine had only these; benchmarks and tests still use them.
#pragma once
#include "python/index.hpp"

namespace ilogs_search {

inline std::vector<std::pair<u64, u64>> Index::find(const std::string& q) const {
    std::vector<std::pair<u64, u64>> r(shards.size());
    // a single query is microseconds per shard in RAM: waking a thread team costs more than that for a few shards
    if (shards.size() <= 8) {
        for (size_t i = 0; i < shards.size(); i++)
            r[i] = shards[i]->find((const u8*)q.data(), q.size());
    } else {
        Disk::Team team;
#pragma omp parallel for schedule(dynamic, 1) num_threads(std::min<size_t>(shards.size(), 32))
        for (size_t i = 0; i < shards.size(); i++) {
            const Disk::Team::Part pages{team};
            r[i] = shards[i]->find((const u8*)q.data(), q.size());
        }
    }
    return r;
}

inline u64 Index::count(const std::string& q) const {
    u64 c = 0;
    for (auto& p : find(q))
        c += p.second - p.first;
    return c;
}

inline py::tuple Index::snippet(size_t s, u64 row, u64 qlen, u64 ctx) const {
    Shard::Snip r;
    {
        py::gil_scoped_release g;
        r = shards.at(s)->snippet(row, qlen, ctx);
    }
    return py::make_tuple(doc_base[s] + r.doc, py::bytes(r.text), r.needle_off, py::bytes(r.meta));
}

// total count with the early-verification search
inline u64 Index::count_fast(const std::string& q) const {
    u64 c = 0;
    if (shards.size() <= 8) {
        for (auto* s : shards)
            c += count2(*s, (const u8*)q.data(), q.size());
    } else {
        Disk::Team team;
#pragma omp parallel for schedule(dynamic, 1) num_threads(std::min<size_t>(shards.size(), 32)) reduction(+ : c)
        for (size_t i = 0; i < shards.size(); i++) {
            const Disk::Team::Part pages{team};
            c += count2(*shards[i], (const u8*)q.data(), q.size());
        }
    }
    return c;
}

// up to k snippets (first occurrences of each shard in suffix order, shards in order) and the total count
inline std::pair<u64, std::vector<std::pair<size_t, Shard::Snip>>> Index::snippets(const std::string& q, size_t k,
                                                                                   u64 ctx) const {
    if (k == 1 && shards.size() == 1 && g_params.tree == 1 && q.size() > 8) {
        u64 c, p;
        std::vector<u64> ps;
        if (shards[0]->an_rare((const u8*)q.data(), q.size(), ps)) {
            if (ps.empty())
                return {0, {}};
            return {ps.size(), {{0, shards[0]->snippet_at(ps[0], q.size(), ctx)}}};
        }
        const Shard& s = *shards[0];
        const u8* const t = (const u8*)q.data();
        if (const Listing::Hit x = s.list_find(t, q.size()); x.found)
            return {x.hi - x.lo, {{0, s.snippet_at(s.place(t, q.size(), x), q.size(), ctx)}}};
        if (q.size() > Listing::LONG && s.ht_find(t, q.size(), c, p))
            return {c, {{0, s.snippet_at(p, q.size(), ctx)}}};
    }
    std::vector<Shard::Hits> H(shards.size());
    if (shards.size() <= 8) {
        for (size_t i = 0; i < shards.size(); i++)
            H[i] = search2(*shards[i], (const u8*)q.data(), q.size());
    } else {
        Disk::Team team;
#pragma omp parallel for schedule(dynamic, 1) num_threads(std::min<size_t>(shards.size(), 32))
        for (size_t i = 0; i < shards.size(); i++) {
            const Disk::Team::Part pages{team};
            H[i] = search2(*shards[i], (const u8*)q.data(), q.size());
        }
    }
    u64 total = 0;
    std::vector<std::pair<size_t, Shard::Snip>> out;
    for (size_t i = 0; i < shards.size(); i++) {
        total += H[i].count();
        if (H[i].direct) {
            for (u64 p : H[i].pos)
                if (out.size() < k)
                    out.push_back({i, shards[i]->snippet_at(p, q.size(), ctx)});
        } else {
            if (g_params.snip_scan) {
                std::vector<u64> ps;
                shards[i]->positions(H[i].lo, H[i].hi, k - out.size(), ps);
                for (u64 p : ps)
                    out.push_back({i, shards[i]->snippet_at(p, q.size(), ctx)});
            } else {
                for (u64 r = H[i].lo; r < H[i].hi && out.size() < k; r++)
                    out.push_back({i, shards[i]->snippet(r, q.size(), ctx)});
            }
        }
    }
    return {total, out};
}

inline std::vector<u64> Index::count_many(const std::vector<std::string>& qs, int threads) const {
    std::vector<u64> out(qs.size(), 0);
    const double t0 = now();
    const size_t S = shards.size();
    Disk::Team team;
#pragma omp parallel for schedule(dynamic, 64) num_threads(threads)
    for (size_t t = 0; t < qs.size() * S; t++) {
        const Disk::Team::Part pages{team};
        size_t i = t / S, s = t % S;
        __atomic_fetch_add(&out[i], count2(*shards[s], (const u8*)qs[i].data(), qs[i].size()), __ATOMIC_RELAXED);
    }
    g_params.last_seconds = now() - t0;
    return out;
}

// count_many with G queries in flight per thread (count_block), blocks of B queries
inline std::vector<u64> Index::count_batch(const std::vector<std::string>& qs, int threads, int G, int B) const {
    std::vector<u64> out(qs.size(), 0);
    const double t0 = now();
    const size_t nb = (qs.size() + B - 1) / B;
    Disk::Team team;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (size_t b = 0; b < nb; b++) {
        const Disk::Team::Part pages{team};
        const size_t a = b * B, e = std::min(qs.size(), a + B);
        std::vector<BQ> q;
        for (size_t i = a; i < e; i++)
            q.push_back({(const u8*)qs[i].data(), (uint32_t)qs[i].size()});
        std::vector<u64> c(e - a, 0);  // blocks belong to one thread: no sharing of result lines
        for (auto* s : shards)
            count_block(*s, q.data(), q.size(), G, c.data());
        std::copy(c.begin(), c.end(), out.begin() + a);
    }
    g_params.last_seconds = now() - t0;
    return out;
}

// interleaved version of count_many: each thread runs G (query, shard) searches in lockstep, early verification on
inline std::vector<u64> Index::count_many_il(const std::vector<std::string>& qs, int threads, int G) const {
    std::vector<u64> out(qs.size(), 0);
    const size_t S = shards.size(), NT = qs.size() * S;
    const size_t BLK = (size_t)G * 8;
    Disk::Team team;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (size_t b0 = 0; b0 < NT; b0 += BLK) {
        const Disk::Team::Part pages{team};
        size_t nx = b0, end = std::min(NT, b0 + BLK);
        run_tasks(
            G, true,
            [&](Task& t) {
                if (nx >= end)
                    return false;
                size_t i = nx / S, sh = nx % S;
                nx++;
                t = Task{shards[sh], (const u8*)qs[i].data(), (uint32_t)qs[i].size(), false, 0, 0, i};
                return true;
            },
            [&](const Task& t) { __atomic_fetch_add(&out[t.out], t.hi - t.lo, __ATOMIC_RELAXED); });
    }
    return out;
}

// one query over all shards: shards spread over up to 32 threads (one per shard when S <= 32, so page faults and
// dependent steps run in parallel), each thread interleaving the shards it gets
inline u64 Index::count_il(const std::string& q) const {
    const size_t S = shards.size();
    if (q.size() <= 1) {  // answered by the C arrays in the shard headers: no threads, no index pages
        u64 t = 0;
        for (auto* s : shards)
            t += q.empty() ? s->h.n : s->h.C[(u8)q[0] + 1] - s->h.C[(u8)q[0]];
        return t;
    }
    if (g_params.tree == 1 && shards[0]->tree.header) {
        u64 c = 0;
        if (S == 1 || g_params.segment_threads <= 1) {
            for (auto* s : shards)
                c += count2(*s, (const u8*)q.data(), q.size());
            return c;
        }
    }
    if (S == 1 && shards[0]->an_fits((const u8*)q.data(), q.size()))
        return count_anchor(*shards[0], (const u8*)q.data(), q.size());
    if (S > 1 && shards[0]->tree.header) {  // segments, each with its own tables: one after another, or
                                            // g_params.segment_threads at a time
        u64 c = 0;
        Disk::Team team;
#pragma omp parallel for schedule(dynamic, 1) num_threads(std::min<size_t>(S, std::max(1u, g_params.segment_threads))) \
    reduction(+ : c) if (g_params.segment_threads > 1)
        for (size_t i = 0; i < S; i++) {
            const Disk::Team::Part pages{team};
            c += count2(*shards[i], (const u8*)q.data(), q.size());
        }
        return c;
    }
    const int T = (int)std::min<size_t>(g_params.count_threads, S);
    const int G = (int)((S + T - 1) / std::max(1, T));
    u64 total = 0;
    Disk::Team team;
#pragma omp parallel for schedule(static) num_threads(std::max(1, T)) reduction(+ : total) if (T > 1)
    for (int j = 0; j < std::max(1, T); j++) {
        const Disk::Team::Part pages{team};
        size_t a = S * j / std::max(1, T), e = S * (j + 1) / std::max(1, T), nx = a;
        run_tasks(
            G, true,
            [&](Task& t) {
                if (nx >= e)
                    return false;
                t = Task{shards[nx], (const u8*)q.data(), (uint32_t)q.size(), false, 0, 0, nx};
                nx++;
                return true;
            },
            [&](const Task& t) { total += t.hi - t.lo; });
    }
    return total;
}

// ---- prototypes for report 00 (queries beyond counting)
// text positions of every occurrence in shard s, or (docs) the event of each; false when there are more than most
inline bool Index::all_positions(const Shard& s, const std::string& q, u64 most, std::vector<u64>& pos,
                                 bool& docs) const {
    docs = false;
    const u8* p = (const u8*)q.data();
    pos.clear();
    if (s.an_rare(p, q.size(), pos))
        return true;
    const Shard::Hits H = search2(s, p, q.size());
    if (H.count() > most)
        return false;
    if (H.direct) {
        pos = H.pos;
        return true;
    }
    std::vector<u32> p2;
    const Shard::Span x{H.lo, H.hi};
    s.docs_of(&x, 1, p2);
    pos.assign(p2.begin(), p2.end());
    docs = true;
    return true;
}

// newest documents of shard s that hold q, before document d0, appended to out until it has k: read back through
// the text, chunk by chunk. A document's text is searched on its own (matches across two documents do not count).
// Gives up after reading budget bytes: false; out holds the ones found so far and d0 the document to go on from
inline bool Index::read_back(const Shard& s, const std::string& q, u64& d0, size_t k, std::vector<u64>& out, int T,
                             u64 budget) {
    const u64 CH = 1 << 20;  // text per piece
    u64 e = d0;
    const u64 from = d0 < s.h.ndocs ? s.doc_start[d0] : s.text.end();
    while (e && out.size() < k) {
        if (from - (e < s.h.ndocs ? s.doc_start[e] : s.text.end()) > budget) {
            d0 = e;
            return false;
        }
        std::vector<u64> cut{e};
        for (int i = 0; i < T && cut.back(); i++) {
            const u64 z = s.doc_start[cut.back() - 1], a = z > CH ? z - CH : 0;
            cut.push_back(std::min(cut.back() - 1, a ? s.doc_of(a) : 0));
        }
        const int n = (int)cut.size() - 1;
        std::vector<std::vector<u64>> hit(n);
        Disk::Team team;
#pragma omp parallel for schedule(static, 1) num_threads(T) if (T > 1)
        for (int i = 0; i < n; i++) {
            const Disk::Team::Part pages{team};
            const u64 a = cut[i + 1], b = cut[i], pa = s.doc_start[a],
                      pb = b < s.h.ndocs ? s.doc_start[b] : s.text.end();
            std::string own;
            const u8* t;
            const auto& B = s.text.base;
            const size_t j = B.empty() ? 0 : s.text.part_of(pa);
            if (!s.text.z && pb <= B[j + 1])
                t = s.text.addr(pa);
            else {
                s.text.copy(pa, pb - pa, own);
                t = (const u8*)own.data();
            }
            for (u64 d = a; d < b;) {
                const u64 p = s.doc_start[d] - pa;
                const void* m = memmem(t + p, pb - pa - p, q.data(), q.size());
                if (!m)
                    break;
                const u64 at = (const u8*)m - t + pa;
                d = s.doc_of(at);
                if (at + q.size() <= (d + 1 < s.h.ndocs ? s.doc_start[d + 1] : s.h.n - 1))
                    hit[i].push_back(d);
                d++;
            }
        }
        for (auto& h : hit)
            for (size_t i = h.size(); i-- > 0 && out.size() < k;)
                out.push_back(h[i]);
        e = cut.back();
    }
    return true;
}

// newest documents before d0 of the rows [lo, hi), appended to out until it has k: opens (locates) the 64 rows with
// the newest document first and stops when no unopened ones can hold a newer document than the k found. false: not
// done after opening budget rows, out unchanged
inline bool Index::newest_rows(const Shard& s, u64 lo, u64 hi, u64 d0, size_t k, std::vector<u64>& out, int T,
                               u64 budget) {
    if ((hi - lo) / 4096 > budget)
        return false;  // (the list of blocks alone is longer)
    u64 used = 0;
    struct It {
        uint32_t m;
        u32 lev;
        u64 b;
        bool operator<(const It& o) const { return m < o.m; }
    };
    std::vector<It> h;
    for (u64 b = lo / 64; b * 64 < hi;) {  // whole blocks of 4096 rows where possible
        if (b % 64 == 0 && b * 64 >= lo && (b + 64) * 64 <= hi) {
            h.push_back({s.newest.of4096[b / 64], 2, b / 64});
            b += 64;
        } else {
            h.push_back({s.newest.of64[b], 1, b});
            b++;
        }
    }
    std::make_heap(h.begin(), h.end());
    std::vector<u64> found;
    std::vector<Shard::Span> rows;
    std::vector<std::vector<u64>> part;
    const size_t few = s.row_events ? 16384 : 128;
    size_t batch = 4 * T;
    while (!h.empty()) {
        const u64 bar = found.size() >= k
                            ? found[k - 1] + 1
                            : 0;  // found: distinct, newest first; only newer documents than the k-th matter
        rows.clear();
        size_t nb = 0;
        while (!h.empty() && nb < batch && h.front().m >= bar) {
            const It x = h.front();
            std::pop_heap(h.begin(), h.end());
            h.pop_back();
            if (x.lev == 2) {
                for (u64 b = x.b * 64; b < x.b * 64 + 64; b++) {
                    h.push_back({s.newest.of64[b], 1, b});
                    std::push_heap(h.begin(), h.end());
                }
                continue;
            }
            rows.push_back({std::max(lo, x.b * 64), std::min(hi, x.b * 64 + 64)});
            nb++;
        }
        if (rows.empty())
            break;
        if ((used += s.row_events ? 3 * nb : 65 * nb) > budget)
            return false;
        std::sort(rows.begin(), rows.end());
        const int U = (int)std::min<size_t>(T, (rows.size() * 64 + few - 1) / few);
        part.assign(U, {});
        Disk::Team team;
#pragma omp parallel for schedule(static, 1) num_threads(U) if (U > 1)
        for (int u = 0; u < U; u++) {
            const Disk::Team::Part pages{team};
            std::vector<u32> p;
            const size_t a = rows.size() * u / U;
            s.docs_of(&rows[a], rows.size() * (u + 1) / U - a, p);
            for (u64 d : p)
                if (d < d0 && d >= bar)
                    part[u].push_back(d);
        }
        for (auto& p : part)
            found.insert(found.end(), p.begin(), p.end());
        std::sort(found.begin(), found.end(), std::greater<u64>());
        found.erase(std::unique(found.begin(), found.end()), found.end());
        if (found.size() > k)
            found.resize(k);
        batch = std::min<size_t>(batch * 2, 4096);  // many matches per event: more at a time
    }
    out.insert(out.end(), found.begin(), found.end());
    return true;
}

// the rows of a string: backward search (no text checks, which would give positions)
inline bool Index::find_rows(const Shard& s, const std::string& q, u64& lo, u64& hi) {
    int k = (int)q.size();
    lo = 0;
    hi = s.h.n;
    while (k > 0 && lo < hi)
        s.bstep((u8)q[--k], lo, hi);
    return lo < hi;
}

// later: when not null and the matches have to be located, returns without doing it and stores their number there
inline Index::Ev Index::shard_events(const Shard& s, u64 base, const std::string& q, u64 most, size_t k,
                                     u64* later) const {
    Ev e;
    std::vector<u64>& top = e.top;
    static thread_local std::vector<u64> pos;
    const u8* p = (const u8*)q.data();
    u64 c;
    static thread_local One one;
    if (g_params.tree == 1)
        find_one(s, p, q.size(), one);
    const bool rare = g_params.tree == 1 ? one.H.direct : s.an_rare(p, q.size(), pos);
    if (rare && g_params.tree == 1)
        pos.swap(one.H.pos);
    EvRec local;
    if (const EvRec* r = rare                 ? nullptr
                         : g_params.tree == 1 ? one.record(s, local)
                                              : s.ht_events(p, q.size(), c, local)) {
        if (g_params.tree == 1)
            c = one.occ;
        e.occ = c;
        e.docs = r->docs;
        e.groups = r->groups;
        int have = 0;
        for (; have < 10 && r->top[have] != ~0u && top.size() < k; have++)
            top.push_back(base + r->top[have]);
        if (have < 10 || top.size() >= k || r->docs <= 10)
            return e;
        if (later) {
            *later = std::max<u64>(1, c);
            return Ev();
        }
        // Two ways to go on, each very slow for some strings (read back: events far apart; rows: the same events in
        // very many rows), and nothing stored tells which: they take turns with budgets that grow, so the time
        // stays within a small factor of the better one. 1 row counts as 1,000 bytes (it costs up to 5,000; opening
        // rows is the better way for most strings, so it gets more).
        const u64 left = std::min<u64>(k - top.size(), r->docs - 10);
        std::vector<u64> more;
        const int T = (int)std::max(1u, g_params.event_threads);
        u64 from = r->top[9], lo = 0, hi = 0;
        bool done = false;
        if (g_params.event_plan == 1)
            done = read_back(s, q, from, left, more, T, ~0ULL);
        else if (s.newest.of64 && g_params.event_plan != 2 && find_rows(s, q, lo, hi)) {
            if (g_params.event_plan == 3)
                done = newest_rows(s, lo, hi, from, left, more, T, ~0ULL);
            for (u64 bytes = (u64)1000000 * T; !done; bytes *= 4)
                done = read_back(s, q, from, left, more, T, bytes) ||
                       newest_rows(s, lo, hi, from, left - more.size(), more, T, bytes / 1000);
        }
        if (!done) {
            const Shard::Hits H = s.search(p, q.size());
            std::vector<u64> at(H.direct ? H.pos.size() : H.hi - H.lo);
            if (H.direct)
                for (size_t x = 0; x < at.size(); x++)
                    at[x] = s.doc_of(H.pos[x]);
            else {
                const u64 n = at.size(), G = 4096;
                par(T, (n + G - 1) / G, [&](size_t i, int) {
                    const u64 g = i * G;
                    std::vector<u32> ps;
                    const Shard::Span x{H.lo + g, H.lo + std::min(n, g + G)};
                    s.docs_of(&x, 1, ps);
                    std::copy(ps.begin(), ps.end(), at.begin() + g);
                });
            }
            std::sort(at.begin(), at.end(), std::greater<u64>());
            at.erase(std::unique(at.begin(), at.end()), at.end());
            for (u64 x : at)
                if (x < from && more.size() < left)
                    more.push_back(x);
        }
        for (u64 x : more)
            top.push_back(base + x);
        return e;
    }
    e.groups = -1;
    if (g_params.tree == 1 && !rare && (!one.common() || q.size() <= Listing::LONG)) {  // its rows are known
        if (later && !s.row_events && one.occ > 16) {
            *later = one.occ;
            return Ev();
        }
        e.occ = one.occ;
        if (one.occ > most) {
            e.docs = -1;
            return e;
        }
        static thread_local std::vector<u32> d;
        const Shard::Span x{one.H.lo, one.H.hi};
        s.docs_of(&x, 1, d);
        newest_first(d);
        e.docs = (long long)d.size();
        for (u32 y : d) {
            if (top.size() >= k)
                break;
            top.push_back(base + y);
        }
        return e;
    }
    if (!rare && later) {
        const u64 n = count2(s, p, q.size());
        if (n > 16) {
            *later = n;
            return Ev();
        }
    }
    bool docs = false;
    if (!rare && !all_positions(s, q, most, pos, docs)) {
        e.occ = count2(s, p, q.size());
        e.docs = -1;
        return e;
    }
    e.occ = pos.size();
    if (!docs)
        s.docs_at(pos);
    std::sort(pos.begin(), pos.end(), std::greater<u64>());
    pos.erase(std::unique(pos.begin(), pos.end()), pos.end());
    e.docs = (long long)pos.size();
    for (u64 x : pos)
        if (top.size() < k)
            top.push_back(base + x);
    return e;
}

// every string in every shard, one after another or on g_params.segment_threads threads
inline std::vector<Index::Ev> Index::all_events(const std::vector<std::string>& qs, u64 most, size_t k) const {
    const size_t S = shards.size(), N = S * qs.size();
    std::vector<Ev> r(N);
    const int T = (int)std::min<size_t>(std::max(1u, g_params.segment_threads), N);
    if (T == 1) {
        for (size_t x = 0; x < N; x++)
            r[x] = shard_events(*shards[x % S], doc_base[x % S], qs[x / S], most, k);
        return r;
    }
    // stored answers and rare strings take a few microseconds each, less than waking a thread: they are answered
    // here first; the rest is shared when there is enough of it (one match takes about 2 microseconds)
    std::vector<std::pair<u64, size_t>> todo;
    for (size_t x = 0; x < N; x++) {
        u64 later = 0;
        r[x] = shard_events(*shards[x % S], doc_base[x % S], qs[x / S], most, k, &later);
        if (later)
            todo.push_back({later, x});
    }
    u64 all = 0, big = 0;
    for (auto& t : todo) {
        all += t.first;
        big = std::max(big, t.first);
    }
    std::sort(todo.rbegin(), todo.rend());
    const int U = all - big < 32 ? 1 : (int)std::min<size_t>(T, todo.size());
    Disk::Team team;
#pragma omp parallel for schedule(dynamic, 1) num_threads(U) if (U > 1)
    for (size_t y = 0; y < todo.size(); y++) {
        const Disk::Team::Part pages{team};
        const size_t x = todo[y].second;
        r[x] = shard_events(*shards[x % S], doc_base[x % S], qs[x / S], most, k);
    }
    return r;
}

inline std::tuple<u64, long long, std::vector<u64>, long long> Index::events(const std::string& q, u64 most,
                                                                             size_t k) const {
    if (shards.size() == 1) {
        Ev e = shard_events(*shards[0], doc_base[0], q, most, k);
        return {e.occ, e.docs, std::move(e.top), e.groups};
    }  // the common case, no lists
    const std::vector<Ev> r = all_events({q}, most, k);
    u64 occ = 0;
    long long docs = 0, groups = 0;
    std::vector<u64> top;
    for (size_t i = r.size(); i-- > 0;) {
        const Ev& e = r[i];
        occ += e.occ;
        docs = docs < 0 || e.docs < 0 ? -1 : docs + e.docs;
        groups = groups < 0 || e.groups < 0 ? -1 : groups + e.groups;
        for (size_t x = 0; x < e.top.size() && top.size() < k; x++)
            top.push_back(e.top[x]);
    }
    return {occ, docs, top, groups};
}

// alternatives (a|b|c): for every string its occurrences and documents (-1: not known), and the newest k documents
// that hold any of them (a document among the newest k of the union is among the newest k of each string it holds,
// so merging the lists is exact; empty and docs -1 for a string that was not answered)
inline std::pair<std::vector<std::pair<u64, long long>>, std::vector<u64>>
Index::events_any(const std::vector<std::string>& qs, u64 most, size_t k) const {
    const std::vector<Ev> r = all_events(qs, most, k);
    const size_t S = shards.size();
    std::vector<std::pair<u64, long long>> n(qs.size(), {0, 0});
    std::vector<u64> top;
    for (size_t x = 0; x < r.size(); x++) {
        auto& c = n[x / S];
        c.first += r[x].occ;
        c.second = c.second < 0 || r[x].docs < 0 ? -1 : c.second + r[x].docs;
        top.insert(top.end(), r[x].top.begin(), r[x].top.end());
    }
    std::sort(top.begin(), top.end(), std::greater<u64>());
    top.erase(std::unique(top.begin(), top.end()), top.end());
    if (top.size() > k)
        top.resize(k);
    return {n, top};
}

}  // namespace ilogs_search
