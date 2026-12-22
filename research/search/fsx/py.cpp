// Python bindings: fsx.Index(path, ram) over one shard dir (has hdr.bin) or a dir of shard dirs (shard_*), searched together.
#include "fsx.hpp"
#include <map>
#include <dirent.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
using namespace pybind11::literals;
using namespace fsx;

struct Index {
    std::vector<Shard*> shards;
    std::vector<u64> doc_base;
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
        shards.resize(dirs.size());
        for (size_t i = 0; i < dirs.size(); i++) { shards[i] = new Shard(); shards[i]->open(dirs[i], ram); }
        label.resize(dirs.size());
        for (size_t i = 0; i < dirs.size(); i++) {  // label.txt: the class every document of the shard has (split_key)
            FILE* f = fopen((dirs[i] + "/label.txt").c_str(), "r");
            char buf[256] = {0};
            if (f) { if (fscanf(f, "%255s", buf) == 1) label[i] = buf; fclose(f); }
        }
        u64 b = 0;
        for (auto* s : shards) { doc_base.push_back(b); b += s->h.ndocs; }
    }
    ~Index() { for (auto* s : shards) delete s; }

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
        if (S > 1 && shards[0]->HT) {  // segments, each with its own tables: one after another, or g_seg_threads at a time
            u64 c = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(std::min<size_t>(S, std::max(1u, g_seg_threads))) reduction(+ : c) if (g_seg_threads > 1)
            for (size_t i = 0; i < S; i++) c += count2(*shards[i], (const u8*)q.data(), q.size());
            return c;
        }
        if (S == 1 && g_ht == 1 && q.size() > 8) {
            u64 c, p;
            if (shards[0]->ht_count((const u8*)q.data(), q.size(), c, p)) return c;
        }
        if (g_kg && shards[0]->KH && q.size() >= 2 * shards[0]->KH->K - 1) {
            if (S == 1 && g_ht == 1) return search2(*shards[0], (const u8*)q.data(), q.size()).count();  // tree already tried
            return count_fast(q);
        }  // k-gram table first
        static const int TMAX = getenv("FSX_IL_THREADS") ? atoi(getenv("FSX_IL_THREADS")) : 32;  // threads per query
        const int T = (int)std::min<size_t>(TMAX, S);
        const int G = (int)((S + T - 1) / std::max(1, T));
        u64 total = 0;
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
        return total;
    }
    // every file the index maps (for cache eviction in benchmarks)
    std::vector<std::string> files() const {
        std::vector<std::string> f;
        for (auto* s : shards) {
            for (const char* b : {"/hdr.bin", "/wt.bin", "/samp.bin", "/doff.bin", "/moff.bin"}) f.push_back(s->dir + b);
            if (s->h.samp_mode == 1) f.push_back(s->dir + "/marks.bin");
            if (s->Q3) f.push_back(s->dir + "/q3.bin");
            if (s->KH) f.push_back(s->dir + "/kg.bin");
            if (s->Q8H) f.push_back(s->dir + "/q8.bin");
            if (s->HT) f.push_back(s->dir + "/ht.bin");
            for (auto& p : s->text.paths) f.push_back(p);
            for (auto& p : s->meta.paths) f.push_back(p);
        }
        return f;
    }
    py::bytes text_slice(size_t s, u64 pos, u64 len) const { std::string o; shards.at(s)->text.copy(pos, len, o); return py::bytes(o); }
    u64 n() const { u64 t = 0; for (auto* s : shards) t += s->h.n; return t; }
    size_t num_shards() const { return shards.size(); }
};

PYBIND11_MODULE(fsx, m) {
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
        else if (k == "seg_threads") g_seg_threads = (uint32_t)v;
        else if (k == "q8") g_q8 = (uint32_t)v;
        else if (k == "kg_cap") g_kg_cap = v;
        else if (k == "kg_deep") g_kg_deep = (uint32_t)v;
        else throw std::invalid_argument("unknown parameter " + k);
    }, "name"_a, "value"_a);
    py::class_<Index>(m, "Index")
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
        .def("count_il", [](const Index& x, py::bytes q) { std::string s = q; py::gil_scoped_release g; return x.count_il(s); })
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
        .def("files", &Index::files)
        .def("text_slice", &Index::text_slice)
        .def("shard_n", [](const Index& x, size_t s) { return x.shards.at(s)->h.n; })
        .def_property_readonly("n", &Index::n)
        .def_property_readonly("num_shards", &Index::num_shards);
}
