// Python bindings: fsx.Index(path, ram) over one shard dir (has hdr.bin) or a dir of shard dirs (shard_*), searched together.
#define PY_SSIZE_T_CLEAN
#include "fsx.hpp"
#include <map>
#include <dirent.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
using namespace pybind11::literals;
using namespace fsx;

#include <set>
#include "query.hpp"
#include <pthread.h>
struct Index {
    std::vector<Shard*> shards;
    std::vector<u64> doc_base;
    std::vector<std::shared_ptr<Shard>> own;
    std::vector<std::shared_ptr<Dead>> dead;  // null: nothing deleted
    // The few events with line breaks (as a rule none): regular expressions run on the other events, where ^ and $ are the ends of the event, and on these one by one. d: deleted events and these.
    // tiny: also the events of one or two bytes, for expressions with pieces that short
    struct Odd { const Shard* s = nullptr; const Dead* from = nullptr; bool many = false; std::vector<u32> ev; std::shared_ptr<Dead> d; }; mutable std::vector<std::shared_ptr<Odd>> odd, tiny;
    static std::mutex& odd_lock() { static std::mutex m; return m; }
    std::shared_ptr<Odd> odd_of(size_t i, bool small) const { auto& v = small ? tiny : odd; std::lock_guard<std::mutex> l(odd_lock()); v.resize(shards.size()); const Shard& s = *shards[i]; const auto was = v[i] && v[i]->s == &s ? v[i] : nullptr; if (was && was->from == dead[i].get()) return was; auto o = std::make_shared<Odd>(); o->s = &s; o->from = dead[i].get(); o->d = dead[i];
        if (was) { o->many = was->many; o->ev = was->ev; } else { const u64 a = s.h.C['\n'], n = s.h.C['\n' + 1] - a, N = s.h.ndocs; o->many = n > 1000; if (n && !o->many) { const Shard::Span x{a, a + n}; s.docs_of(&x, 1, o->ev); }
            if (small) for (u64 d = 0; d < N && !o->many; d++) if ((d + 1 < N ? s.D[d + 1] : s.h.n - 1) - s.D[d] <= 3) { o->ev.push_back((u32)d); o->many = o->ev.size() > 10000; } std::sort(o->ev.begin(), o->ev.end()); o->ev.erase(std::unique(o->ev.begin(), o->ev.end()), o->ev.end()); }
        if (!o->ev.empty() && !o->many) { o->d = std::make_shared<Dead>(); if (dead[i]) *o->d = *dead[i]; else o->d->bits.assign(s.h.ndocs / 64 + 1, 0); for (u32 d : o->ev) if (!o->d->has(d)) { o->d->list.push_back(d); o->d->bits[d >> 6] |= 1ULL << (d & 63); } std::sort(o->d->list.begin(), o->d->list.end()); }
        return v[i] = o; }
    std::vector<std::shared_ptr<Cols>> cols;
    std::vector<std::shared_ptr<Words>> lists; std::vector<std::shared_ptr<Grams>> grams; std::vector<std::shared_ptr<Sets>> sets;
    std::vector<std::string> label;  // per shard, "" if the index was not split
    Index(const std::string& path, bool ram) {
        std::vector<std::string> dirs;
        if (access((path + "/hdr.bin").c_str(), F_OK) == 0) dirs.push_back(path);
        else {
            DIR* d = opendir(path.c_str());
            if (!d) throw std::runtime_error("no index at " + path);
            while (auto* e = readdir(d)) if (strncmp(e->d_name, "shard_", 6) == 0) dirs.push_back(path + "/" + e->d_name);
            closedir(d);
            std::sort(dirs.begin(), dirs.end());
        }
        for (auto& d : dirs) attach(d, ram);
    }
    // one more segment, after the others: its events count as newer
    void attach(const std::string& dir, bool ram) {
        auto s = std::make_shared<Shard>(); s->open(dir, ram); auto c = std::make_shared<Cols>(); c->open(dir, ram, s->h.ndocs); auto w = std::make_shared<Words>(); w->open(dir, ram, s->h.ndocs); auto gr = std::make_shared<Grams>(); gr->open(dir, ram, s->h.ndocs); if (gr->h) { s->GR = gr.get(); s->narrow = Grams::places; } c->tops = std::make_shared<Best>(); c->tops->open(dir, ram, *c, s->h.ndocs); auto se = std::make_shared<Sets>(); se->open(dir, ram, *s); c->counts = std::make_shared<Counts>(); c->counts->open(dir, ram, *s); if (s->RT) Marks::warm(s->h.ndocs, 4);
        char buf[256] = {0}; if (FILE* f = fopen((dir + "/label.txt").c_str(), "r")) { if (fscanf(f, "%255s", buf) != 1) buf[0] = 0; fclose(f); }  // label.txt: the class every document of the segment has (split_key)
        doc_base.push_back(shards.empty() ? 0 : doc_base.back() + shards.back()->h.ndocs); label.push_back(buf); shards.push_back(s.get()); own.push_back(s); dead.push_back(nullptr); cols.push_back(c); lists.push_back(w); grams.push_back(gr); sets.push_back(se); odd_of(shards.size() - 1, true);
    }
    // the same index without these events (all that are deleted, not only new ones)
    std::shared_ptr<Index> without(std::vector<u64> ids) const {
        auto o = std::make_shared<Index>(*this); std::sort(ids.begin(), ids.end()); ids.erase(std::unique(ids.begin(), ids.end()), ids.end()); size_t j = 0;
        for (size_t i = 0; i < shards.size(); i++) { const u64 a = doc_base[i], n = shards[i]->h.ndocs; std::shared_ptr<Dead> x; for (; j < ids.size() && ids[j] < a + n; j++) { if (!x) { x = std::make_shared<Dead>(); x->bits.assign(n / 64 + 2, 0); } const u64 d = ids[j] - a; x->bits[d >> 6] |= 1ULL << (d & 63); x->list.push_back((u32)d); } o->dead[i] = x; }
        if (j < ids.size()) throw std::runtime_error("no such event"); return o;
    }
    // the first n segments, shared with this index, and the segments in dirs: searches that run on this one are not disturbed
    std::shared_ptr<Index> with(size_t n, const std::vector<std::string>& dirs, bool ram) const {
        auto o = std::make_shared<Index>(*this); n = std::min(n, shards.size()); o->shards.resize(n); o->own.resize(n); o->dead.resize(n); o->doc_base.resize(n); o->label.resize(n); o->cols.resize(n); o->lists.resize(n); o->grams.resize(n); o->sets.resize(n); for (auto& d : dirs) o->attach(d, ram); return o;
    }

    std::vector<std::pair<u64, u64>> find(const std::string& q) const {
        std::vector<std::pair<u64, u64>> r(shards.size());
        // a single query is microseconds per shard in RAM: waking a thread team costs more than that for a few shards
        if (shards.size() <= 8) {
            for (size_t i = 0; i < shards.size(); i++) r[i] = shards[i]->find((const u8*)q.data(), q.size());
        } else {
#pragma omp parallel for schedule(dynamic, 1) num_threads(std::min<size_t>(shards.size(), 32))
            for (size_t i = 0; i < shards.size(); i++) r[i] = shards[i]->find((const u8*)q.data(), q.size());
        }
        return r;
    }
    u64 count(const std::string& q) const {
        u64 c = 0;
        for (auto& p : find(q)) c += p.second - p.first;
        return c;
    }
    py::tuple snippet(size_t s, u64 row, u64 qlen, u64 ctx) const {
        Shard::Snip r;
        {
            py::gil_scoped_release g;
            r = shards.at(s)->snippet(row, qlen, ctx);
        }
        return py::make_tuple(doc_base[s] + r.doc, py::bytes(r.text), r.needle_off, py::bytes(r.meta));
    }
    // total count with the early-verification search
    u64 count_fast(const std::string& q) const {
        u64 c = 0;
        if (shards.size() <= 8) {
            for (auto* s : shards) c += count2(*s, (const u8*)q.data(), q.size());
        } else {
#pragma omp parallel for schedule(dynamic, 1) num_threads(std::min<size_t>(shards.size(), 32)) reduction(+ : c)
            for (size_t i = 0; i < shards.size(); i++) c += count2(*shards[i], (const u8*)q.data(), q.size());
        }
        return c;
    }
    // up to k snippets (first occurrences of each shard in suffix order, shards in order) and the total count
    std::pair<u64, std::vector<std::pair<size_t, Shard::Snip>>> snippets(const std::string& q, size_t k, u64 ctx) const {
        if (k == 1 && shards.size() == 1 && g_ht == 1 && q.size() > 8) {
            u64 c, p;
            std::vector<u64> ps;
            if (shards[0]->an_rare((const u8*)q.data(), q.size(), ps)) {
                if (ps.empty()) return {0, {}};
                return {ps.size(), {{0, shards[0]->snippet_at(ps[0], q.size(), ctx)}}};
            }
            if (shards[0]->ht_count((const u8*)q.data(), q.size(), c, p)) return {c, {{0, shards[0]->snippet_at(p, q.size(), ctx)}}};
        }
        std::vector<Shard::Hits> H(shards.size());
        if (shards.size() <= 8) {
            for (size_t i = 0; i < shards.size(); i++) H[i] = search2(*shards[i], (const u8*)q.data(), q.size());
        } else {
#pragma omp parallel for schedule(dynamic, 1) num_threads(std::min<size_t>(shards.size(), 32))
            for (size_t i = 0; i < shards.size(); i++) H[i] = search2(*shards[i], (const u8*)q.data(), q.size());
        }
        u64 total = 0;
        std::vector<std::pair<size_t, Shard::Snip>> out;
        for (size_t i = 0; i < shards.size(); i++) {
            total += H[i].count();
            if (H[i].direct) {
                for (u64 p : H[i].pos) if (out.size() < k) out.push_back({i, shards[i]->snippet_at(p, q.size(), ctx)});
            } else {
                if (g_snip_scan) {
                    std::vector<u64> ps;
                    shards[i]->positions(H[i].lo, H[i].hi, k - out.size(), ps);
                    for (u64 p : ps) out.push_back({i, shards[i]->snippet_at(p, q.size(), ctx)});
                } else {
                    for (u64 r = H[i].lo; r < H[i].hi && out.size() < k; r++) out.push_back({i, shards[i]->snippet(r, q.size(), ctx)});
                }
            }
        }
        return {total, out};
    }
    u64 locate(size_t s, u64 row) const { return shards.at(s)->locate(row); }
    std::vector<u64> count_many(const std::vector<std::string>& qs, int threads) const {
        std::vector<u64> out(qs.size(), 0);
        const double t0 = now();
        const size_t S = shards.size();
#pragma omp parallel for schedule(dynamic, 64) num_threads(threads)
        for (size_t t = 0; t < qs.size() * S; t++) {
            size_t i = t / S, s = t % S;
            __atomic_fetch_add(&out[i], count2(*shards[s], (const u8*)qs[i].data(), qs[i].size()), __ATOMIC_RELAXED);
        }
        g_last_s = now() - t0;
        return out;
    }
    // count_many with G queries in flight per thread (count_block), blocks of B queries
    std::vector<u64> count_batch(const std::vector<std::string>& qs, int threads, int G, int B) const {
        std::vector<u64> out(qs.size(), 0);
        const double t0 = now();
        const size_t nb = (qs.size() + B - 1) / B;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (size_t b = 0; b < nb; b++) {
            const size_t a = b * B, e = std::min(qs.size(), a + B);
            std::vector<BQ> q;
            for (size_t i = a; i < e; i++) q.push_back({(const u8*)qs[i].data(), (uint32_t)qs[i].size()});
            std::vector<u64> c(e - a, 0);  // blocks belong to one thread: no sharing of result lines
            for (auto* s : shards) count_block(*s, q.data(), q.size(), G, c.data());
            std::copy(c.begin(), c.end(), out.begin() + a);
        }
        g_last_s = now() - t0;
        return out;
    }
    // interleaved version of count_many: each thread runs G (query, shard) searches in lockstep, early verification on
    std::vector<u64> count_many_il(const std::vector<std::string>& qs, int threads, int G) const {
        std::vector<u64> out(qs.size(), 0);
        const size_t S = shards.size(), NT = qs.size() * S;
        const size_t BLK = (size_t)G * 8;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (size_t b0 = 0; b0 < NT; b0 += BLK) {
            size_t nx = b0, end = std::min(NT, b0 + BLK);
            run_tasks(G, true,
                [&](Task& t) {
                    if (nx >= end) return false;
                    size_t i = nx / S, sh = nx % S; nx++;
                    t = Task{shards[sh], (const u8*)qs[i].data(), (uint32_t)qs[i].size(), 0, 0, 0, 0, i};
                    return true;
                },
                [&](const Task& t) { __atomic_fetch_add(&out[t.out], t.hi - t.lo, __ATOMIC_RELAXED); });
        }
        return out;
    }
    // one query over all shards: shards spread over up to 32 threads (one per shard when S <= 32, so page faults and
    // dependent steps run in parallel), each thread interleaving the shards it gets
    // per shard counts over the shards in `sel` (all if empty), as count_il computes them
    std::vector<u64> count_sel(const std::string& q, const std::vector<size_t>& sel) const {
        std::vector<size_t> ids = sel;
        if (ids.empty()) for (size_t i = 0; i < shards.size(); i++) ids.push_back(i);
        const size_t S = ids.size();
        std::vector<u64> per(shards.size(), 0);
        if (q.size() <= 1) {
            for (size_t i : ids) { auto* s = shards[i]; per[i] = q.empty() ? s->h.n : s->h.C[(u8)q[0] + 1] - s->h.C[(u8)q[0]]; }
            return per;
        }
        const int T = (int)std::max<size_t>(1, std::min<size_t>(32, S));
        const int G = (int)((S + T - 1) / T);
#pragma omp parallel for schedule(static) num_threads(T) if (T > 1)
        for (int j = 0; j < T; j++) {
            size_t a = S * j / T, e = S * (j + 1) / T, nx = a;
            run_tasks(G, true,
                [&](Task& t) {
                    if (nx >= e) return false;
                    size_t i = ids[nx++];
                    t = Task{shards[i], (const u8*)q.data(), (uint32_t)q.size(), 0, 0, 0, 0, i};
                    return true;
                },
                [&](const Task& t) { per[t.out] = t.hi - t.lo; });
        }
        return per;
    }
    std::vector<size_t> shards_with(const std::vector<std::string>& labels) const {
        std::vector<size_t> r;
        for (size_t i = 0; i < shards.size(); i++)
            if (std::find(labels.begin(), labels.end(), label[i]) != labels.end()) r.push_back(i);
        return r;
    }
    u64 count_il(const std::string& q) const {
        const size_t S = shards.size();
        if (q.size() <= 1) {  // answered by the C arrays in the shard headers: no threads, no index pages
            u64 t = 0;
            for (auto* s : shards) t += q.empty() ? s->h.n : s->h.C[(u8)q[0] + 1] - s->h.C[(u8)q[0]];
            return t;
        }
        if (chunk_w() && q.size() >= 2 * chunk_w()) return count_fast(q);  // long pattern: chunked search per shard
        if (g_ht == 1 && !g_willneed && shards[0]->HT) { u64 c = 0; if (S == 1 || g_seg_threads <= 1) { for (auto* s : shards) c += count2(*s, (const u8*)q.data(), q.size()); return c; } }
        if (S == 1 && shards[0]->an_fits(q.size())) return count_anchor(*shards[0], (const u8*)q.data(), q.size());
        if (S > 1 && shards[0]->HT) {  // segments, each with its own tables: one after another, or g_seg_threads at a time
            u64 c = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(std::min<size_t>(S, std::max(1u, g_seg_threads))) reduction(+ : c) if (g_seg_threads > 1)
            for (size_t i = 0; i < S; i++) c += count2(*shards[i], (const u8*)q.data(), q.size());
            return c;
        }
        if (S == 1 && g_ht == 1 && q.size() > 8) {
            u64 c, p;
            ST_BEGIN
            const bool hit = shards[0]->ht_count((const u8*)q.data(), q.size(), c, p);
            ST_END(0)
            if (hit) return c;
        }
        if (g_kg && shards[0]->KH && q.size() >= 2 * shards[0]->KH->k() - 1) {
            if (S == 1 && g_ht == 1) {  // tree already tried
                std::vector<u64> pos;
                if (shards[0]->kg_search((const u8*)q.data(), q.size(), pos)) return pos.size();
                ST_BEGIN
                const u64 c = shards[0]->search((const u8*)q.data(), q.size()).count();
                ST_END(6)
                return c;
            }
            return count_fast(q);
        }  // k-gram table first
        static const int TMAX = getenv("FSX_IL_THREADS") ? atoi(getenv("FSX_IL_THREADS")) : 32;  // threads per query
        const int T = (int)std::min<size_t>(TMAX, S);
        const int G = (int)((S + T - 1) / std::max(1, T));
        u64 total = 0;
        ST_BEGIN
#pragma omp parallel for schedule(static) num_threads(std::max(1, T)) reduction(+ : total) if (T > 1)
        for (int j = 0; j < std::max(1, T); j++) {
            size_t a = S * j / std::max(1, T), e = S * (j + 1) / std::max(1, T), nx = a;
            run_tasks(G, true,
                [&](Task& t) {
                    if (nx >= e) return false;
                    t = Task{shards[nx], (const u8*)q.data(), (uint32_t)q.size(), 0, 0, 0, 0, nx}; nx++;
                    return true;
                },
                [&](const Task& t) { total += t.hi - t.lo; });
        }
        ST_END(6)
        return total;
    }
    // ---- prototypes for report 00 (queries beyond counting)
    // text positions of every occurrence in shard s, or (docs) the event of each; false when there are more than most
    bool all_positions(const Shard& s, const std::string& q, u64 most, std::vector<u64>& pos, bool& docs) const {
        docs = false;        const u8* p = (const u8*)q.data(); pos.clear();
        if (s.an_rare(p, q.size(), pos)) return true;
        const Shard::Hits H = search2(s, p, q.size());
        if (H.count() > most) return false;
        if (H.direct) { pos = H.pos; return true; }
        std::vector<u32> p2; const Shard::Span x{H.lo, H.hi}; s.docs_of(&x, 1, p2); pos.assign(p2.begin(), p2.end()); docs = true;
        return true;
    }
    // newest documents of shard s that hold q, before document d0, appended to out until it has k: read back through the text, chunk by chunk. A document's
    // text is searched on its own (matches across two documents do not count).
    // Gives up after reading budget bytes: false; out holds the ones found so far and d0 the document to go on from
    static bool read_back(const Shard& s, const std::string& q, u64& d0, size_t k, std::vector<u64>& out, int T, u64 budget) {
        const u64 CH = 1 << 20;  // text per piece
        u64 e = d0;
        const u64 from = d0 < s.h.ndocs ? s.D[d0] : s.text.end();
        while (e && out.size() < k) {
            if (from - (e < s.h.ndocs ? s.D[e] : s.text.end()) > budget) { d0 = e; return false; }
            std::vector<u64> cut{e};
            for (int i = 0; i < T && cut.back(); i++) { const u64 z = s.D[cut.back() - 1], a = z > CH ? z - CH : 0; cut.push_back(std::min(cut.back() - 1, a ? s.doc_of(a) : 0)); }
            const int n = (int)cut.size() - 1; std::vector<std::vector<u64>> hit(n);
#pragma omp parallel for schedule(static, 1) num_threads(T) if (T > 1)
            for (int i = 0; i < n; i++) {
                const u64 a = cut[i + 1], b = cut[i], pa = s.D[a], pb = b < s.h.ndocs ? s.D[b] : s.text.end();
                std::string own; const u8* t;
                const auto& B = s.text.base; const size_t j = B.empty() ? 0 : std::upper_bound(B.begin(), B.end(), pa) - B.begin() - 1;
                if (!s.text.z && !s.text.tc && pb <= B[j + 1]) t = s.text.addr(pa); else { s.text.copy(pa, pb - pa, own); t = (const u8*)own.data(); }
                for (u64 d = a; d < b;) {
                    const u64 p = s.D[d] - pa; const void* m = memmem(t + p, pb - pa - p, q.data(), q.size()); if (!m) break;
                    const u64 at = (const u8*)m - t + pa; d = s.doc_of(at);
                    if (at + q.size() <= (d + 1 < s.h.ndocs ? s.D[d + 1] : s.h.n - 1)) hit[i].push_back(d);
                    d++;
                }
            }
            for (auto& h : hit) for (size_t i = h.size(); i-- > 0 && out.size() < k;) out.push_back(h[i]);
            e = cut.back();
        }
        return true;
    }
    // newest documents before d0 of the rows [lo, hi), appended to out until it has k: opens (locates) the 64 rows with the newest document first and stops
    // when no unopened ones can hold a newer document than the k found. false: not done after opening budget rows, out unchanged
    static bool newest_rows(const Shard& s, u64 lo, u64 hi, u64 d0, size_t k, std::vector<u64>& out, int T, u64 budget) {
        if ((hi - lo) / 4096 > budget) return false;  // (the list of blocks alone is longer)
        u64 used = 0;
        struct It { uint32_t m; u32 lev; u64 b; bool operator<(const It& o) const { return m < o.m; } };
        std::vector<It> h;
        for (u64 b = lo / 64; b * 64 < hi;) {  // whole blocks of 4096 rows where possible
            if (b % 64 == 0 && b * 64 >= lo && (b + 64) * 64 <= hi) { h.push_back({s.X2[b / 64], 2, b / 64}); b += 64; } else { h.push_back({s.X1[b], 1, b}); b++; }
        }
        std::make_heap(h.begin(), h.end());
        std::vector<u64> found; std::vector<Shard::Span> rows; std::vector<std::vector<u64>> part; const size_t few = s.RT ? 16384 : 128;
        size_t batch = 4 * T;
        while (!h.empty()) {
            const u64 bar = found.size() >= k ? found[k - 1] + 1 : 0;  // found: distinct, newest first; only newer documents than the k-th matter
            rows.clear(); size_t nb = 0;
            while (!h.empty() && nb < batch && h.front().m >= bar) {
                const It x = h.front(); std::pop_heap(h.begin(), h.end()); h.pop_back();
                if (x.lev == 2) { for (u64 b = x.b * 64; b < x.b * 64 + 64; b++) { h.push_back({s.X1[b], 1, b}); std::push_heap(h.begin(), h.end()); } continue; }
                rows.push_back({std::max(lo, x.b * 64), std::min(hi, x.b * 64 + 64)});
                nb++;
            }
            if (rows.empty()) break;
            if ((used += s.RT ? 3 * nb : 65 * nb) > budget) return false;
            std::sort(rows.begin(), rows.end());
            const int U = (int)std::min<size_t>(T, (rows.size() * 64 + few - 1) / few); part.assign(U, {});
#pragma omp parallel for schedule(static, 1) num_threads(U) if (U > 1)
            for (int u = 0; u < U; u++) {
                std::vector<u32> p; const size_t a = rows.size() * u / U; s.docs_of(&rows[a], rows.size() * (u + 1) / U - a, p);
                for (u64 d : p) if (d < d0 && d >= bar) part[u].push_back(d);
            }
            for (auto& p : part) found.insert(found.end(), p.begin(), p.end());
            std::sort(found.begin(), found.end(), std::greater<u64>()); found.erase(std::unique(found.begin(), found.end()), found.end());
            if (found.size() > k) found.resize(k);
            batch = std::min<size_t>(batch * 2, 4096);  // many matches per event: more at a time
        }
        out.insert(out.end(), found.begin(), found.end());
        return true;
    }
    // (occurrences, distinct documents, newest k documents, distinct groups): of a common string from its node in the heavy-string tree (results after
    // the 10th: by reading back from the newest text when the string is in many documents, else by locating its matches), else from the
    // positions of its at most most occurrences; documents = -1: not known (no ev.bin, and more than most occurrences in a shard). Groups of several
    // shards are added, so a group cut by a shard border counts twice; -1 for strings that are not in the tree.
    struct Ev { u64 occ = 0; long long docs = 0, groups = 0; std::vector<u64> top; };
    // the rows of a string: backward search (no text checks, which would give positions)
    static bool find_rows(const Shard& s, const std::string& q, u64& lo, u64& hi) {
        int k = (int)q.size(); lo = 0; hi = s.h.n;
        while (k > 0 && lo < hi) s.bstep((u8)q[--k], lo, hi);
        return lo < hi;
    }
    // later: when not null and the matches have to be located, returns without doing it and stores their number there
    Ev shard_events(const Shard& s, u64 base, const std::string& q, u64 most, size_t k, u64* later = nullptr) const {
        Ev e; std::vector<u64>& top = e.top; static thread_local std::vector<u64> pos;
        const u8* p = (const u8*)q.data(); u64 c;
        static thread_local One one; if (g_ht == 1) find_one(s, p, q.size(), true, one); const bool rare = g_ht == 1 ? one.H.direct : s.an_rare(p, q.size(), pos); if (rare && g_ht == 1) pos.swap(one.H.pos);
        if (const EvRec* r = rare ? nullptr : g_ht == 1 ? s.record(one.z) : s.ht_events(p, q.size(), c)) {
            if (g_ht == 1) c = one.occ;
            e.occ = c; e.docs = r->docs; e.groups = r->groups;
            int have = 0;
            for (; have < 10 && r->top[have] != ~0u && top.size() < k; have++) top.push_back(base + r->top[have]);
            if (have < 10 || top.size() >= k || r->docs <= 10) return e;
            if (later) { *later = std::max<u64>(1, c); return Ev(); }
            // Two ways to go on, each very slow for some strings (read back: events far apart; rows: the same events in very many rows), and nothing stored tells
            // which: they take turns with budgets that grow, so the time stays within a small factor of the better one. 1 row counts as 1,000 bytes (it costs up to 5,000; opening rows is the better way for most strings, so it gets more).
            const u64 left = std::min<u64>(k - top.size(), r->docs - 10); std::vector<u64> more; const int T = (int)std::max(1u, g_ev_threads);
            u64 from = r->top[9], lo = 0, hi = 0; bool done = false;
            if (g_ev_plan == 1) done = read_back(s, q, from, left, more, T, ~0ULL);
            else if (s.X1 && g_ev_plan != 2 && find_rows(s, q, lo, hi)) {
                if (g_ev_plan == 3) done = newest_rows(s, lo, hi, from, left, more, T, ~0ULL);
                for (u64 bytes = (u64)1000000 * T; !done; bytes *= 4) done = read_back(s, q, from, left, more, T, bytes) || newest_rows(s, lo, hi, from, left - more.size(), more, T, bytes / 1000);
            }
            if (!done) {
                const Shard::Hits H = s.search(p, q.size()); std::vector<u64> at(H.direct ? H.pos.size() : H.hi - H.lo);
                if (H.direct) for (size_t x = 0; x < at.size(); x++) at[x] = s.doc_of(H.pos[x]);
                else {
                    const u64 n = at.size(), G = 4096;
                    par(T, (n + G - 1) / G, [&](size_t i, int) { const u64 g = i * G; std::vector<u32> ps; const Shard::Span x{H.lo + g, H.lo + std::min(n, g + G)}; s.docs_of(&x, 1, ps); std::copy(ps.begin(), ps.end(), at.begin() + g); });
                }
                std::sort(at.begin(), at.end(), std::greater<u64>()); at.erase(std::unique(at.begin(), at.end()), at.end());
                for (u64 x : at) if (x < from && more.size() < left) more.push_back(x);
            }
            for (u64 x : more) top.push_back(base + x);
            return e;
        }
        e.groups = -1;
        if (g_ht == 1 && !rare && !one.z) {  // its rows are known
            if (later && !s.RT && one.occ > 16) { *later = one.occ; return Ev(); } e.occ = one.occ; if (one.occ > most) { e.docs = -1; return e; }
            static thread_local std::vector<u32> d; const Shard::Span x{one.H.lo, one.H.hi}; s.docs_of(&x, 1, d); newest_first(d); e.docs = (long long)d.size(); for (u32 y : d) { if (top.size() >= k) break; top.push_back(base + y); }
            return e;
        }
        if (!rare && later) { const u64 n = count2(s, p, q.size()); if (n > 16) { *later = n; return Ev(); } }
        bool docs = false; if (!rare && !all_positions(s, q, most, pos, docs)) { e.occ = count2(s, p, q.size()); e.docs = -1; return e; }
        e.occ = pos.size(); if (!docs) s.docs_at(pos);
        std::sort(pos.begin(), pos.end(), std::greater<u64>()); pos.erase(std::unique(pos.begin(), pos.end()), pos.end());
        e.docs = (long long)pos.size();
        for (u64 x : pos) if (top.size() < k) top.push_back(base + x);
        return e;
    }
    // every string in every shard, one after another or on g_seg_threads threads
    std::vector<Ev> all_events(const std::vector<std::string>& qs, u64 most, size_t k) const {
        const size_t S = shards.size(), N = S * qs.size();
        std::vector<Ev> r(N);
        const int T = (int)std::min<size_t>(std::max(1u, g_seg_threads), N);
        if (T == 1) { for (size_t x = 0; x < N; x++) r[x] = shard_events(*shards[x % S], doc_base[x % S], qs[x / S], most, k); return r; }
        // stored answers and rare strings take a few microseconds each, less than waking a thread: they are answered here first; the rest is shared when
        // there is enough of it (one match takes about 2 microseconds)
        std::vector<std::pair<u64, size_t>> todo;
        for (size_t x = 0; x < N; x++) { u64 later = 0; r[x] = shard_events(*shards[x % S], doc_base[x % S], qs[x / S], most, k, &later); if (later) todo.push_back({later, x}); }
        u64 all = 0, big = 0; for (auto& t : todo) { all += t.first; big = std::max(big, t.first); }
        std::sort(todo.rbegin(), todo.rend());
        const int U = all - big < 32 ? 1 : (int)std::min<size_t>(T, todo.size());
#pragma omp parallel for schedule(dynamic, 1) num_threads(U) if (U > 1)
        for (size_t y = 0; y < todo.size(); y++) { const size_t x = todo[y].second; r[x] = shard_events(*shards[x % S], doc_base[x % S], qs[x / S], most, k); }
        return r;
    }
    std::tuple<u64, long long, std::vector<u64>, long long> events(const std::string& q, u64 most, size_t k) const {
        if (shards.size() == 1) { Ev e = shard_events(*shards[0], doc_base[0], q, most, k); return {e.occ, e.docs, std::move(e.top), e.groups}; }  // the common case, no lists
        const std::vector<Ev> r = all_events({q}, most, k);
        u64 occ = 0; long long docs = 0, groups = 0; std::vector<u64> top;
        for (size_t i = r.size(); i-- > 0;) {
            const Ev& e = r[i];
            occ += e.occ; docs = docs < 0 || e.docs < 0 ? -1 : docs + e.docs; groups = groups < 0 || e.groups < 0 ? -1 : groups + e.groups;
            for (size_t x = 0; x < e.top.size() && top.size() < k; x++) top.push_back(e.top[x]);
        }
        return {occ, docs, top, groups};
    }
    // alternatives (a|b|c): for every string its occurrences and documents (-1: not known), and the newest k documents that hold any of them (a document among the
    // newest k of the union is among the newest k of each string it holds, so merging the lists is exact; empty and docs -1 for a string that was not answered)
    std::pair<std::vector<std::pair<u64, long long>>, std::vector<u64>> events_any(const std::vector<std::string>& qs, u64 most, size_t k) const {
        const std::vector<Ev> r = all_events(qs, most, k); const size_t S = shards.size();
        std::vector<std::pair<u64, long long>> n(qs.size(), {0, 0}); std::vector<u64> top;
        for (size_t x = 0; x < r.size(); x++) { auto& c = n[x / S]; c.first += r[x].occ; c.second = c.second < 0 || r[x].docs < 0 ? -1 : c.second + r[x].docs; top.insert(top.end(), r[x].top.begin(), r[x].top.end()); }
        std::sort(top.begin(), top.end(), std::greater<u64>()); top.erase(std::unique(top.begin(), top.end()), top.end());
        if (top.size() > k) top.resize(k);
        return {n, top};
    }
    // ---- queries (query.hpp). Filter from Python: ["And", [f, ...]], ["Or", [f, ...]], ["Not", f], [field, op, value]
    Filt filter(size_t i, const py::handle& h) const {
        const Shard& s = *shards[i]; const Cols& C = *cols[i]; Filt f; const py::sequence q = py::reinterpret_borrow<py::sequence>(h); const std::string a = py::cast<std::string>(q[0]);
        if (a == "And" || a == "Or") { f.k = a == "And" ? Filt::AND : Filt::OR; for (auto x : py::reinterpret_borrow<py::sequence>(q[1])) f.sub.push_back(filter(i, x));
            if (f.k == Filt::AND) for (size_t x = 0; x < f.sub.size(); x++) for (size_t y = f.sub.size(); y-- > x + 1;) { Filt &g = f.sub[x], &h = f.sub[y]; if (g.k != Filt::RANGE || h.k != Filt::RANGE || g.col != h.col) continue; g.lo = std::max(g.lo, h.lo); g.hi = std::min(g.hi, h.hi); g.est = std::min(g.est, h.est); for (auto& [nm, k] : C.c) if (&k == g.col) g.est = std::min(g.est, C.share(nm, g.lo, g.hi)); f.sub.erase(f.sub.begin() + y); }  // from .. to: one range
            return f; }
        if (a == "Not") { f.k = Filt::NOT; f.sub.push_back(filter(i, q[1])); return f; }
        const std::string op = py::cast<std::string>(q[1]); const py::object v = q[2];
        if (op == "NotEq" || op == "NotIn") { f.k = Filt::NOT; f.sub.push_back(filter(i, py::make_tuple(a, op == "NotEq" ? "Eq" : "In", v))); return f; }
        const Col* c = nullptr; if (a != "bytes") { auto it = C.c.find(a); if (it == C.c.end()) throw std::runtime_error("no field " + a + (C.n ? "" : " (index without fields: run fields.py)")); c = &it->second; f.zone = &C.zone.at(a); }
        f.col = c;
        if (c && !c->values.empty()) {
            if (op != "Eq" && op != "In") throw std::runtime_error(op + " needs a number, " + a + " is a name");
            f.k = Filt::SET; f.lut.assign(c->values.size(), 0); std::vector<std::string> vs; if (op == "Eq") vs.push_back(py::cast<std::string>(v)); else vs = py::cast<std::vector<std::string>>(v); u64 n = 0; bool ses = a == "session"; if (ses) { f.d0 = ~0ULL; f.d1 = 0; }
            for (auto& x : vs) { auto it = c->code.find(x); if (it == c->code.end() || f.lut[it->second]) continue; const u32 k = it->second; f.lut[k] = 1; f.codes.push_back(k); f.zmask |= 1ULL << (k & 63); n += c->count[k]; if (a == "tool") { auto e = C.extra.find(k); if (e != C.extra.end()) f.also.insert(f.also.end(), e->second.begin(), e->second.end()); } if (ses) { f.d0 = std::min<u64>(f.d0, C.ses[k].first); f.d1 = std::max<u64>(f.d1, C.ses[k].second); } }
            if (ses && f.d1 <= f.d0) f.d0 = f.d1 = 0;
            std::sort(f.also.begin(), f.also.end()); f.est = (double)(n + f.also.size()) / std::max<u64>(1, C.n);
        } else {
            f.k = Filt::RANGE; f.len = !c; f.D = s.D; f.nd = s.h.ndocs; f.end = s.h.n - 1; const long long x = op == "In" ? 0 : py::cast<long long>(v);
            if (op == "Eq") f.lo = f.hi = x; else if (op == "Lt") { f.hi = x - 1; if (x <= 0) { f.lo = 1; f.hi = 0; } } else if (op == "Lte") { f.hi = x; if (x < 0) { f.lo = 1; f.hi = 0; } } else if (op == "Gt") f.lo = x < 0 ? 0 : x + 1; else if (op == "Gte") f.lo = std::max(0LL, x); else throw std::runtime_error("unknown operator " + op);
            if (c) { u64 z = 0, nz = 0; for (size_t b = 0; b < f.zone->size(); b += f.zone->size() / 1024 + 1) { const auto& x = (*f.zone)[b]; nz++; z += x.second >= f.lo && x.first <= f.hi; } f.est = std::min((double)z / std::max<u64>(1, nz), C.share(a, f.lo, f.hi)); } else f.est = 0.5;
        }
        return f;
    }
    py::dict query(const std::vector<Strs>& all, const Strs& none, const py::object& regex, bool icase, bool implied, const py::object& filt, size_t k, bool count, const std::string& group, u64 per, int T, const std::string& rank, const std::string& fuzzy, int typos, const std::string& prog) const {
        std::shared_ptr<Fuzzy> fz; if (!fuzzy.empty()) fz = std::make_shared<Fuzzy>(fuzzy, typos);
        std::vector<std::pair<u64, u64>> best;
        std::vector<u64> top; long long docs = 0; std::vector<std::pair<std::string_view, u64>> gv; std::unordered_map<std::string_view, size_t> gat; std::map<u64, u64> gn; std::string plan; u64 gave_up = 0; std::shared_ptr<Regex> re; if (!regex.is_none()) re = std::make_shared<Regex>(py::cast<std::string>(regex), icase, prog);
        for (size_t i = shards.size(); i-- > 0;) {
            const Shard& s = *shards[i]; Query q; q.none = none; q.re = re; q.fz = fz; q.re_implies = implied; if (!filt.is_none()) q.f = filter(i, filt); q.f.dead = dead[i].get(); q.f.finish(s.h.ndocs); q.k = k - std::min(k, top.size()); q.count = count; q.group = group; q.per = per; q.rank = rank; if (!rank.empty()) { q.k = k; if (!cols[i]->c.count(rank) || !cols[i]->c.at(rank).values.empty()) throw std::runtime_error("no number field " + rank); } q.T = std::max(1, T);
            if (!group.empty() && !cols[i]->c.count(group)) throw std::runtime_error("no field " + group);
            std::shared_ptr<Odd> no; Strs piece; if (re && !re->prog.empty()) { if (rank.empty() && !fz) no = odd_of(i, false); if (no && no->many) no = nullptr; auto x = std::make_shared<Rx>(re->prog, s.h.C, !no); if (x->ok && x->pairs) { auto y = no ? odd_of(i, true) : nullptr; if (y && !y->many) no = y; else x->pairs = false; } if (x->ok) { q.rx = x; if (no) q.f.dead = no->d.get(); if (x->any) { q.re = nullptr; q.rx = nullptr; } } else no = nullptr;
                std::string one; if (q.rx && !x->never && Rx::plain(x->T, one)) { RxTree y; y.open(re->prog, s.h.C, true); if (Rx::plain(y, one)) { q.re = nullptr; q.rx = nullptr; no = nullptr; q.f.dead = dead[i].get(); piece = {one}; } } }
            Out o; bool never = false; { py::gil_scoped_release g;
                if (!(re && !q.re && implied)) for (auto& c : all) { if (!icase) { q.all.push_back(c); continue; } Strs v; bool fits = true; for (auto& x : c) if (!case_variants(s, x, 200000, v)) { fits = false; break; } if (!fits) throw std::runtime_error("too many spellings when case is ignored: use a longer string"); if (v.empty()) never = true; q.all.push_back(v); }
                if (q.rx && !q.rx->never && !q.rx->one) rx_pieces(s, q.rx->T, piece); else if (q.re && !q.rx && !re->prog.empty()) try { RxTree y; y.open(re->prog, s.h.C, true); rx_pieces(s, y, piece); } catch (const std::length_error&) { piece.clear(); } if (!piece.empty()) { q.own = (int)q.all.size(); q.all.push_back(piece); }
                if (never) o.docs = 0; else {
                    if (fz) run_typos(s, *cols[i], q, grams[i].get(), sets[i].get(), o); else Runner(s, *cols[i], q, grams[i].get(), sets[i].get()).run(o);
                    if (no && !no->ev.empty()) { Query w = q; w.f.dead = dead[i].get(); w.re = re; w.rx = std::make_shared<Rx>(re->prog, s.h.C, true); if (!w.rx->ok) w.rx = nullptr; Runner R(s, *cols[i], w); Runner::Th t; const bool some = !count && group.empty(); for (size_t j = no->ev.size(); j-- > 0;) { const u32 d = no->ev[j]; if ((some && (!q.k || (o.top.size() >= q.k && d < o.top.back()))) || !R.ok(d, -1, t)) continue; if (o.docs >= 0) o.docs++; if (!group.empty()) o.groups[cols[i]->c.at(group).at(d) / per]++; if (q.k) { o.top.insert(std::lower_bound(o.top.begin(), o.top.end(), (u64)d, std::greater<u64>()), d); if (o.top.size() > q.k) o.top.resize(q.k); } } } } }
            if (!rank.empty()) { for (size_t j = 0; j < o.top.size(); j++) best.push_back({o.score[j], doc_base[i] + o.top[j]}); plan += (plan.empty() ? "" : ";") + o.plan; docs = -1; continue; }
            for (u64 x : o.top) top.push_back(doc_base[i] + x); docs = docs < 0 || o.docs < 0 ? -1 : docs + o.docs; plan += (plan.empty() ? "" : ";") + o.plan;
            if (!group.empty()) { const Col& c = cols[i]->c.at(group); for (auto& [a, b] : o.groups) if (c.values.empty()) gn[a * per] += b; else { const std::string_view v = c.values[a]; if (shards.size() > 1) { const auto [x, fresh] = gat.emplace(v, gv.size()); if (!fresh) { gv[x->second].second += b; continue; } } gv.push_back({v, b}); } }
            if (!count && group.empty() && top.size() >= k && i) docs = -1;
            if (!count && group.empty() && top.size() >= k) break;
        }
        std::vector<u64> sc; if (!rank.empty()) { std::sort(best.rbegin(), best.rend()); if (best.size() > k) best.resize(k); for (auto& x : best) { sc.push_back(x.first); top.push_back(x.second); } }
        if (re) gave_up = re->gave_up; py::dict r; r["scores"] = sc; r["events"] = docs; r["top"] = top; r["plan"] = plan; r["regex_gave_up"] = gave_up; if (!group.empty()) { py::dict g; for (auto& [a, b] : gv) g[py::reinterpret_steal<py::object>(PyUnicode_DecodeUTF8(a.data(), (Py_ssize_t)a.size(), "replace"))] = b; for (auto& [a, b] : gn) g[py::int_(a)] = b; r["groups"] = g; } return r;
    }
    // the words and pairs that say most about some events: (string, is a pair, share of the events with it). See Search.terms
    std::vector<std::tuple<py::bytes, bool, double>> terms(const std::vector<u64>& ev, size_t most) const {
        std::vector<std::tuple<double, std::string_view, bool, double>> v; Terms t; std::vector<std::tuple<py::bytes, bool, double>> o;
        { py::gil_scoped_release g; u64 N = 0; for (auto* s : shards) N += s->h.ndocs; for (u64 d : ev) { if (d >= N) throw std::runtime_error("no such event"); size_t i = shards.size() - 1; while (doc_base[i] > d) i--; Query q; Runner r(*shards[i], *cols[i], q); Runner::Th th; u64 n; const u8* p = r.text(d - doc_base[i], n, th); t.event(p, n); }
          t.keep(600); std::vector<const Term*> w; std::vector<BQ> q; for (auto& x : t.v) if (ev.size() <= 2 || x.own >= 2) { w.push_back(&x); if (x.two) q.push_back({(const u8*)x.x.data(), (uint32_t)x.x.size()}); }
          std::vector<u64> cnt(q.size(), 0); for (auto* s : shards) count_block(*s, q.data(), q.size(), 16, cnt.data()); size_t j = 0;
          for (auto* x : w) { u64 n = 0; if (x->two) n = cnt[j++]; else { size_t left = 0; std::vector<bool> no(shards.size()); std::string y(x->x); for (char& c : y) if (c >= 'A' && c <= 'Z') c |= 32; for (size_t i = 0; i < shards.size(); i++) { if (const WdWord* e = lists[i]->find(y)) n += e->df; else if (const u8* f = lists[i]->find_rare(y)) n += *f; else { no[i] = true; left++; if (!lists[i]->h || y.size() > 64) left += x->own; } }
                  if (left && n + left <= x->own) continue; for (size_t i = 0; left && i < shards.size(); i++) if (no[i]) { Query q; Runner r(*shards[i], *cols[i], q); Word z; z.text = y; n += Ranker(r, *lists[i], {z}).w[0].df; } }  // not stored: in one event at most
              if (n > x->own && (x->two ? n < MAXP : n < N / 50.)) v.push_back({std::log((double)N / n) * x->tf / ev.size(), x->x, x->two, (double)x->own / ev.size()}); }
          std::sort(v.rbegin(), v.rend()); if (v.size() > most) v.resize(most); }
        for (auto& x : v) o.push_back({py::bytes(std::string(std::get<1>(x))), std::get<2>(x), std::get<3>(x)}); return o; }
    // query() for one string without other conditions, when the answer is stored or its matches are few: (events, newest k, plan); false: use query()
    bool text(const std::string& q, size_t k, bool count, long long& docs, std::vector<u64>& top, std::string& plan) const {
        docs = 0; top.clear(); plan.clear(); if (q.empty() || g_ht != 1) return false; static thread_local One o; static thread_local std::vector<u32> d;
        for (size_t i = shards.size(); i-- > 0;) { const Shard& s = *shards[i]; if (dead[i]) return false; const size_t left = k - std::min(k, top.size()); find_one(s, (const u8*)q.data(), q.size(), true, o); const char* how;
            if (const EvRec* r = s.record(o.z)) { if (left > 10 && r->docs > 10) return false; for (size_t j = 0; j < std::min<size_t>(left, 10) && r->top[j] != ~0u; j++) top.push_back(doc_base[i] + r->top[j]); docs += r->docs; how = "stored"; }
            else { if (o.z || (!o.occ ? false : o.occ > 4096)) return false; d.clear(); if (o.H.direct) { s.docs_at(o.H.pos); d.assign(o.H.pos.begin(), o.H.pos.end()); } else if (o.occ) { const Shard::Span x{o.H.lo, o.H.hi}; s.docs_of(&x, 1, d); }
                newest_first(d); docs += (long long)d.size(); for (size_t j = 0; j < std::min(left, d.size()); j++) top.push_back(doc_base[i] + d[j]); how = o.occ ? "rare" : "no match"; }
            if (!plan.empty()) plan += ";"; plan += how; if (!count && k && top.size() >= k) { if (i) docs = -1; break; } }
        return true;
    }
    // the k best events for weighted words (whole words in any case; exact: strings as typed, such as pairs of words), with the conditions of query()
    py::dict words(const Strs& ws, const std::vector<double>& weight, const std::vector<bool>& exact, const std::vector<Strs>& all, const Strs& none, const py::object& filt, size_t k, int T) const {
        typedef std::pair<double, u64> P; std::vector<P> best; std::vector<double> idf(ws.size()), df(ws.size(), 0); std::string plan; u64 N = 0; std::vector<Query> Q(shards.size());
        for (size_t i = 0; i < shards.size(); i++) { N += shards[i]->h.ndocs; if (!filt.is_none()) Q[i].f = filter(i, filt); Q[i].f.dead = dead[i].get(); Q[i].f.finish(shards[i]->h.ndocs); Q[i].all = all; Q[i].none = none; Q[i].T = std::max(1, T); }
        { py::gil_scoped_release g; std::vector<std::unique_ptr<Runner>> R; std::vector<std::unique_ptr<Ranker>> K;
          for (size_t i = 0; i < shards.size(); i++) { std::vector<Word> v(ws.size()); for (size_t x = 0; x < ws.size(); x++) { v[x].text = ws[x]; v[x].phrase = exact[x]; v[x].weight = weight[x]; } R.emplace_back(new Runner(*shards[i], *cols[i], Q[i], grams[i].get(), sets[i].get())); K.emplace_back(new Ranker(*R[i], *lists[i], v)); for (size_t x = 0; x < ws.size(); x++) df[x] += K[i]->w[x].df; }
          for (size_t x = 0; x < ws.size(); x++) idf[x] = std::log(1 + (N - df[x] + 0.5) / (df[x] + 0.5));
          for (size_t i = shards.size(); i-- > 0;) { for (size_t x = 0; x < ws.size(); x++) K[i]->w[x].idf = idf[x]; for (auto& x : K[i]->top(k, k && best.size() == k ? best.back().first : -1)) best.push_back({x.first, doc_base[i] + x.second}); plan = K[i]->plan + (plan.empty() ? "" : ";") + plan; std::sort(best.rbegin(), best.rend()); if (best.size() > k) best.resize(k); } }  // the newest first: older ones have to be better than the k-th best so far
        py::dict o; std::vector<u64> top; std::vector<double> sc; for (auto& x : best) { top.push_back(x.second); sc.push_back(x.first); } o["top"] = top; o["scores"] = sc; o["plan"] = plan; o["idf"] = idf; o["df"] = df; return o;
    }
    // occurrences ignoring ASCII case: backward search that follows both cases of a letter; steps = backward-search steps taken, at most limit
    std::pair<u64, u64> icount(const std::string& q, u64 limit) const {
        u64 tot = 0, steps = 0;
        struct St { int k; u64 lo, hi; };
        for (auto* s : shards) {
            std::vector<St> st{{(int)q.size(), 0, s->h.n}};
            while (!st.empty()) {
                const St x = st.back(); st.pop_back();
                if (!x.k) { tot += x.hi - x.lo; continue; }
                const u8 c = q[x.k - 1], alt = isalpha(c) ? c ^ 32 : c;
                for (int v = 0; v < (alt != c ? 2 : 1); v++) {
                    u64 lo = x.lo, hi = x.hi; s->bstep(v ? alt : c, lo, hi);
                    if (++steps > limit) return {0, steps};
                    if (lo < hi) st.push_back({x.k - 1, lo, hi});
                }
            }
        }
        return {tot, steps};
    }
    // every file the index maps (for cache eviction in benchmarks)
    std::vector<std::string> files() const {
        std::vector<std::string> f;
        for (auto* s : shards) {
            for (const char* b : {"/hdr.bin", "/wt.bin", "/samp.bin", "/doff.bin", "/moff.bin"}) f.push_back(s->dir + b);
            if (s->h.samp_mode == 1 && !s->h.rl_marks) f.push_back(s->dir + (s->MB ? "/mk8.bin" : "/marks.bin"));
            if (s->Q3) f.push_back(s->dir + "/q3.bin");
            if (s->KH) f.push_back(s->dir + "/kg.bin");
            if (s->Q8H) f.push_back(s->dir + "/q8.bin");
            if (s->HT) f.push_back(s->dir + "/ht.bin");
            if (s->EI) f.push_back(s->dir + "/ev.bin");
            if (s->X1) f.push_back(s->dir + "/mx.bin");
            if (s->RT) f.push_back(s->dir + "/rows.bin");
            if (s->SB) f.push_back(s->dir + "/starts.bin");
            if (std::ifstream(s->dir + "/near.bin").good()) f.push_back(s->dir + "/near.bin");
            if (s->AH) f.push_back(s->dir + "/an.bin");
            for (auto& p : s->text.paths) f.push_back(p);
            for (auto& p : s->meta.paths) f.push_back(p);
        }
        return f;
    }
    py::bytes text_slice(size_t s, u64 pos, u64 len) const { std::string o; shards.at(s)->text.copy(pos, len, o); return py::bytes(o); }
    u64 n() const { u64 t = 0; for (auto* s : shards) t += s->h.n; return t; }
    size_t num_shards() const { return shards.size(); }
};

// Methods called for every query, without the argument handling of pybind11 (about 0.2 us)
static const Index& self_of(PyObject* o) { return *(const Index*)((py::detail::instance*)o)->simple_value_holder[0]; }
static PyObject* fast_count(PyObject* self, PyObject* q) { char* p; Py_ssize_t n; if (PyBytes_AsStringAndSize(q, &p, &n)) return nullptr; try { u64 c; const std::string s(p, n); { py::gil_scoped_release g; c = self_of(self).count_il(s); } return PyLong_FromUnsignedLongLong(c); } catch (const std::exception& e) { PyErr_SetString(PyExc_RuntimeError, e.what()); return nullptr; } }
// text(string, k, count): the answer of raw() for a string alone, or None: ask query()
static PyObject* fast_text(PyObject* self, PyObject* const* a, Py_ssize_t na) {
    char* p; Py_ssize_t n; if (na != 3) { PyErr_SetString(PyExc_TypeError, "text(string, k, count)"); return nullptr; } if (PyBytes_AsStringAndSize(a[0], &p, &n)) return nullptr; const size_t k = PyLong_AsSize_t(a[1]); if (k == (size_t)-1 && PyErr_Occurred()) return nullptr; const int count = PyObject_IsTrue(a[2]);
    static thread_local std::vector<u64> top; static thread_local std::string plan; long long docs; bool ok; const std::string s(p, n);
    try { py::gil_scoped_release g; ok = self_of(self).text(s, k, count, docs, top, plan); } catch (const std::exception& e) { PyErr_SetString(PyExc_RuntimeError, e.what()); return nullptr; } if (!ok) Py_RETURN_NONE;
    PyObject* l = PyList_New(top.size()); if (!l) return nullptr; for (size_t i = 0; i < top.size(); i++) PyList_SET_ITEM(l, i, PyLong_FromUnsignedLongLong(top[i]));
    return Py_BuildValue("{s:[],s:L,s:N,s:s#,s:i}", "scores", "events", docs, "top", l, "plan", plan.data(), (Py_ssize_t)plan.size(), "regex_gave_up", 0);
}
static PyMethodDef FAST[] = {{"count_il", (PyCFunction)fast_count, METH_O, nullptr}, {"text", (PyCFunction)(void*)fast_text, METH_FASTCALL, nullptr}};
extern "C" void GOMP_critical_start(void); extern "C" void GOMP_critical_end(void);  // the lock of `omp critical`
static void after_fork() { GOMP_critical_end(); Marks::lock().unlock(); EvSet::lock().unlock(); Index::odd_lock().unlock(); }
PYBIND11_MODULE(fsx, m) {
    // a forked process has none of the threads of OpenMP and would wait for them forever: they end before a fork and start again with the next query. No lock is held by another thread meanwhile
    pthread_atfork([] { Index::odd_lock().lock(); EvSet::lock().lock(); Marks::lock().lock(); omp_pause_resource_all(omp_pause_hard); GOMP_critical_start(); }, after_fork, after_fork);
    m.def("stages", []() {  // per-stage seconds since the last call (builds with -DFSX_PROF)
        std::vector<double> v;
#ifdef FSX_PROF
        v.assign(g_stage, g_stage + 8); std::fill(g_stage, g_stage + 8, 0.0);
#endif
        return v;
    });
    m.def("last_seconds", []() { return g_last_s; });  // engine time of the last count_many / count_batch, without conversions
    m.def("ht_count", [](const Index& x, py::bytes q) {  // tree alone: count, or -1 (tests)
        std::string s = q; u64 c, p;
        return x.shards.at(0)->ht_count((const u8*)s.data(), s.size(), c, p) ? (long long)c : -1LL;
    });
    m.def("kg_last", []() { auto r = py::make_tuple(g_kg_state, g_kg_cands); g_kg_state = 0; g_kg_cands = 0; return r; });
    m.def("set_param", [](const std::string& k, uint64_t v) {
        if (k == "early_delay") g_early_delay = (uint32_t)v;
        else if (k == "chunk") g_chunk_w = (uint32_t)v;
        else if (k == "chunk_rmax") g_chunk_rmax = v;
        else if (k == "chunk_max") g_chunk_max = (uint32_t)v;
        else if (k == "chunk_threads") g_chunk_threads = (uint32_t)v;
        else if (k == "snip_scan") g_snip_scan = v;
        else if (k == "willneed") g_willneed = (uint32_t)v;
        else if (k == "kg") g_kg = (uint32_t)v;
        else if (k == "ht") g_ht = (uint32_t)v;
        else if (k == "an_few") g_an_few = (uint32_t)v;
        else if (k == "seg_threads") g_seg_threads = (uint32_t)v;
        else if (k == "ev_threads") g_ev_threads = (uint32_t)v;
        else if (k == "ev_plan") g_ev_plan = (uint32_t)v;
        else if (k == "q8") g_q8 = (uint32_t)v;
        else if (k == "kg_cap") g_kg_cap = v;
        else if (k == "kg_deep") g_kg_deep = (uint32_t)v;
        else throw std::invalid_argument("unknown parameter " + k);
    }, "name"_a, "value"_a);
    py::class_<Index, std::shared_ptr<Index>> cls(m, "Index"); cls
        .def(py::init<const std::string&, bool>(), py::call_guard<py::gil_scoped_release>())
        .def("find", [](const Index& x, py::bytes q) { std::string s = q; py::gil_scoped_release g; return x.find(s); })
        .def("count", [](const Index& x, py::bytes q) { std::string s = q; py::gil_scoped_release g; return x.count(s); })
        .def("snippet", &Index::snippet)
        .def("count_fast", [](const Index& x, py::bytes q) { std::string s = q; py::gil_scoped_release g; return x.count_fast(s); })
        .def("snippets", [](const Index& x, py::bytes q, size_t k, u64 ctx) {
            std::string s = q;
            std::pair<u64, std::vector<std::pair<size_t, Shard::Snip>>> r;
            {
                py::gil_scoped_release g;
                r = x.snippets(s, k, ctx);
            }
            py::list l;
            for (auto& [i, sn] : r.second)
                l.append(py::make_tuple(x.doc_base[i] + sn.doc, py::bytes(sn.text), sn.needle_off, py::bytes(sn.meta)));
            return py::make_tuple(r.first, l);
        }, "q"_a, "k"_a, "ctx"_a)
        .def("locate", &Index::locate, py::call_guard<py::gil_scoped_release>())
        .def("count_batch", [](const Index& x, std::vector<std::string> qs, int threads, int G, int B) {
            py::gil_scoped_release g; return x.count_batch(qs, threads, G, B); }, "qs"_a, "threads"_a, "G"_a = 16, "B"_a = 256)
        .def("count_many", [](const Index& x, std::vector<std::string> qs, int threads) {
            py::gil_scoped_release g; return x.count_many(qs, threads); })
        .def("count_label", [](const Index& x, py::bytes q, std::vector<std::string> labels) {
            // occurrences in the shards whose label is in `labels` (the others are not searched)
            std::string s = q;
            auto sel = x.shards_with(labels);
            if (sel.empty()) return (u64)0;
            py::gil_scoped_release g;
            auto per = x.count_sel(s, sel);
            u64 t = 0; for (size_t i : sel) t += per[i];
            return t;
        })
        .def("count_by_label", [](const Index& x, py::bytes q) {
            // {label: occurrences} over every shard in one pass
            std::string s = q;
            std::vector<u64> per;
            { py::gil_scoped_release g; per = x.count_sel(s, {}); }
            std::map<std::string, u64> r;
            for (size_t i = 0; i < per.size(); i++) r[x.label[i]] += per[i];
            return r;
        })
        .def_property_readonly("labels", [](const Index& x) { return x.label; })
        .def("count_many_il", [](const Index& x, std::vector<std::string> qs, int threads, int G) {
            py::gil_scoped_release g; return x.count_many_il(qs, threads, G); })
        .def("events", [](const Index& x, py::bytes q, u64 most, size_t k) { std::string s = q; py::gil_scoped_release g; return x.events(s, most, k); })
        .def("events_any", [](const Index& x, std::vector<std::string> qs, u64 most, size_t k) { py::gil_scoped_release g; return x.events_any(qs, most, k); })
        .def("query", &Index::query, "all"_a, "none"_a, "regex"_a, "icase"_a, "implied"_a, "filter"_a, "k"_a, "count"_a, "group"_a, "per"_a, "threads"_a, "rank"_a = "", "fuzzy"_a = "", "typos"_a = 0, "prog"_a = "")
        .def("words", &Index::words, "words"_a, "weight"_a, "exact"_a, "all"_a, "none"_a, "filter"_a, "k"_a, "threads"_a)
        .def("terms", &Index::terms, "events"_a, "most"_a)
        .def("icount", [](const Index& x, py::bytes q, u64 limit) { std::string s = q; py::gil_scoped_release g; return x.icount(s, limit); })
        .def("files", &Index::files)
        .def("text_slice", &Index::text_slice)
        .def("doc_text", [](const Index& x, u64 d) { size_t i = x.shards.size() - 1; while (x.doc_base[i] > d) i--; Runner r(*x.shards[i], *x.cols[i], Query()); Runner::Th t; u64 n; const u8* p = r.text(d - x.doc_base[i], n, t); return py::bytes((const char*)p, n); })
        .def("with_segments", &Index::with, "keep"_a, "dirs"_a, "ram"_a = true, py::call_guard<py::gil_scoped_release>())
        .def("expand", [](const Index& x, const Strs& sets, u64 most, size_t keep) -> py::object { std::set<std::string> u; bool ok = true; { py::gil_scoped_release g; for (auto* s : x.shards) { Strs o; if (!expand_sets(*s, sets, most, keep, o)) { ok = false; break; } u.insert(o.begin(), o.end()); } }
            if (!ok || u.size() > keep) return py::none(); py::list l; for (auto& y : u) l.append(py::bytes(y)); return l; })
        .def("without", &Index::without, "events"_a, py::call_guard<py::gil_scoped_release>())
        .def("ndocs", [](const Index& x) { u64 n = 0; for (auto* s : x.shards) n += s->h.ndocs; return n; })
        .def("meta_line", [](const Index& x, u64 d) { size_t i = x.shards.size() - 1; while (x.doc_base[i] > d) i--; const Shard& s = *x.shards[i]; d -= x.doc_base[i]; std::string m; s.meta.copy(s.M[d], s.M[d + 1] - s.M[d], m); return py::bytes(m); })
        .def("shard_n", [](const Index& x, size_t s) { return x.shards.at(s)->h.n; })
        .def_property_readonly("n", &Index::n)
        .def_property_readonly("num_shards", &Index::num_shards);
    for (auto& f : FAST) { PyObject* d = PyDescr_NewMethod((PyTypeObject*)cls.ptr(), &f); if (!d) throw py::error_already_set(); cls.attr(f.ml_name) = py::reinterpret_steal<py::object>(d); }
}
