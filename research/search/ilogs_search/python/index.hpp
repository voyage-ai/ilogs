// Index: what Python holds as ilogs_search.Index: the segments of an index with their tables, the events deleted from
// them, and the compiled filters. Its methods are defined in strings.hpp (plain strings: counts, places, events),
// filters.hpp (the filters of a query, from Python) and queries.hpp (queries and rankings).
#pragma once
#include <dirent.h>
#include <map>
#include <pthread.h>
#include <set>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "core/cache.hpp"
#include "index/sessions.hpp"
#include "index/shapes.hpp"
#include "index/strings.hpp"
#include "query.hpp"
#include "query/regex/front.hpp"
#include "python/hits.hpp"

namespace ilogs_search {

namespace py = pybind11;
using namespace pybind11::literals;

// A query with its strings and expression made ready (nothing of Python is left in it, so it runs without the GIL), and
// what comes out
struct Ask {
    std::vector<Strs> all;
    Strs none;
    bool regex = false, icase = false, implied = false, count = false;
    std::string re, prog, group, rank, fuzzy;
    std::string key;
    std::unique_ptr<std::vector<Filt>> filt;
    size_t k = 10;
    u64 per = 1;
    int T = 1, typos = 1;
    bool every = false;    // all events are wanted, not the newest: see Index::every
    bool as_text = false;  // no engine accepts the expression: it is searched as plain text, and the answer says so
};
struct Answer {
    std::vector<u64> top, sc;
    long long docs = 0;
    std::vector<std::pair<std::string_view, u64>> gv;
    std::map<u64, u64> gn;
    const Col* col = nullptr;
    Groups one; /* of an index with one segment */
    std::string plan;
    u64 gave_up = 0;
    std::shared_ptr<Regex> re;
    std::vector<Seg> seg;
    std::vector<std::shared_ptr<void>> hold;
};
// Which segments can hold the strings of a query, by their sieves (index/sieve.hpp). The pieces of the strings are
// hashed once for all segments; a segment is asked when the search comes to it, and by then the lines of its sieve
// are in the cache, as each question sends for those of the segment AHEAD older. An index with one segment does
// not ask its sieve.
struct Sifter {
    static constexpr size_t AHEAD = 4;
    const std::vector<Shard*>* shards = nullptr;
    std::vector<Sieved> kinds;      // one per size of pieces among the sieves: as a rule one
    std::vector<signed char> kind;  // of every segment; -1: no sieve, or nothing that it could refuse
    bool on = false;
    // fill(Sieved&): adds the clauses of the query
    template <class F> void open(const std::vector<Shard*>& all, F fill) {
        shards = &all;
        kinds.clear();
        kind.assign(all.size(), -1);
        on = false;
        if (all.size() < 2)
            return;  // one segment: its own lookup says as fast that a string is not there (0.3 us for the sieve)
        for (size_t i = all.size(); i-- > 0;) {
            const Sieve& s = all[i]->sieve;
            if (!s)
                continue;
            size_t k = 0;
            while (k < kinds.size() && (kinds[k].g != s.h->g || kinds[k].w != s.h->w))
                k++;
            if (k == kinds.size()) {
                kinds.emplace_back();
                kinds[k].g = s.h->g;
                kinds[k].w = s.h->w;
                fill(kinds[k]);
            }
            if (kinds[k].empty())
                continue;
            kind[i] = (signed char)k;
            on = true;
        }
        for (size_t i = all.size(), n = 0; on && i-- > 0 && n < AHEAD;)
            n += ahead(i);
    }
    bool ahead(size_t i) const {
        if (kind[i] < 0)
            return false;
        kinds[kind[i]].fetch((*shards)[i]->sieve);
        return true;
    }
    // true: no event of segment i can match
    bool refuses(size_t i) const {
        if (!on)
            return false;
        for (size_t j = i, n = 0; j-- > 0 && n < AHEAD;)
            if (kind[j] >= 0 && ++n == AHEAD)
                ahead(j);
        return kind[i] >= 0 && kinds[kind[i]].refuses((*shards)[i]->sieve);
    }
};
// The expression and the string with typos of a query, compiled once for all segments, and the segments that its
// strings leave
struct Compiled {
    std::shared_ptr<Fuzzy> fuzzy;
    std::shared_ptr<Regex> regex;
    Sifter sift;
};
// What one segment gave: its events and numbers, and what shown() needs to mark the matches in their texts
struct SegmentAnswer {
    Out out;
    std::vector<Seg> seg;
    std::vector<std::shared_ptr<void>> hold;
    bool done = false;
};
struct Index {
    std::vector<Shard*> shards;
    std::vector<u64> doc_base;
    std::vector<std::shared_ptr<Shard>> own;
    std::vector<std::shared_ptr<Shapes>> shapes;
    std::vector<std::shared_ptr<Dead>> dead;     // null: nothing deleted
    mutable std::shared_ptr<void> pattern_view;  // audit/patterns.hpp: patterns.bin of all segments, made on first use
    // The few events with line breaks (as a rule none): regular expressions run on the other events, where ^ and $ are
    // the ends of the event, and on these one by one. d: deleted events and these. tiny: also the events of one or two
    // bytes, for expressions with pieces that short
    struct Odd {
        const Shard* s = nullptr;
        const Dead* from = nullptr;
        bool many = false;
        std::vector<u32> ev;
        std::shared_ptr<Dead> d;
    };
    mutable std::vector<std::shared_ptr<Odd>> odd, tiny;
    static std::mutex& odd_lock() {
        static std::mutex m;
        return m;
    }
    std::shared_ptr<Odd> odd_of(size_t i, bool small) const {
        auto& v = small ? tiny : odd;
        std::lock_guard<std::mutex> l(odd_lock());
        v.resize(shards.size());
        const Shard& s = *shards[i];
        const auto was = v[i] && v[i]->s == &s ? v[i] : nullptr;
        if (was && was->from == dead[i].get())
            return was;
        auto o = std::make_shared<Odd>();
        o->s = &s;
        o->from = dead[i].get();
        o->d = dead[i];
        if (was) {
            o->many = was->many;
            o->ev = was->ev;
        } else {
            const u64 a = s.h.C['\n'], n = s.h.C['\n' + 1] - a, N = s.h.ndocs;
            o->many = n > 1000;
            if (n && !o->many) {
                const Shard::Span x{a, a + n};
                s.docs_of(&x, 1, o->ev);
            }
            if (small)
                for (u64 d = 0; d < N && !o->many; d++)
                    if ((d + 1 < N ? s.doc_start[d + 1] : s.h.n - 1) - s.doc_start[d] <= 3) {
                        o->ev.push_back((u32)d);
                        o->many = o->ev.size() > 10000;
                    }
            std::sort(o->ev.begin(), o->ev.end());
            o->ev.erase(std::unique(o->ev.begin(), o->ev.end()), o->ev.end());
        }
        if (!o->ev.empty() && !o->many) {
            o->d = std::make_shared<Dead>();
            if (dead[i])
                *o->d = *dead[i];
            else
                o->d->bits.assign(s.h.ndocs / 64 + 1, 0);
            for (u32 d : o->ev)
                if (!o->d->has(d)) {
                    o->d->list.push_back(d);
                    o->d->bits[d >> 6] |= 1ULL << (d & 63);
                }
            std::sort(o->d->list.begin(), o->d->list.end());
        }
        return v[i] = o;
    }
    std::vector<std::shared_ptr<Cols>> cols;
    std::vector<std::shared_ptr<Words>> lists;
    std::vector<std::shared_ptr<Grams>> grams;
    std::vector<std::shared_ptr<Sets>> sets;
    Kept<std::vector<Filt>> filters;  // compiled, by what search.py passed
    Index(const std::string& path, bool ram) {
        std::vector<std::string> dirs;
        if (access((path + "/hdr.bin").c_str(), F_OK) == 0)
            dirs.push_back(path);
        else {
            DIR* d = opendir(path.c_str());
            if (!d)
                throw std::runtime_error("no index at " + path);
            while (auto* e = readdir(d))
                if (strncmp(e->d_name, "shard_", 6) == 0)
                    dirs.push_back(path + "/" + e->d_name);
            closedir(d);
            std::sort(dirs.begin(), dirs.end());
        }
        for (auto& d : dirs)
            attach(d, ram);
    }
    // one more segment, after the others: its events count as newer
    void attach(const std::string& dir, bool ram) {
        double open_t = now();
        const bool open_times = getenv("ILOGS_OPEN_TIMES") != nullptr;
        const auto took = [&](const char* what) {
            if (open_times)
                fprintf(stderr, "open %s: %.3f s\n", what, now() - open_t);
            open_t = now();
        };
        auto s = std::make_shared<Shard>();
        s->open(dir, ram);
        took("s");
        auto c = std::make_shared<Cols>();
        c->open(dir, ram, s->h.ndocs);
        took("c");
        auto w = std::make_shared<Words>();
        w->open(dir, ram, s->h.ndocs);
        took("w");
        auto gr = std::make_shared<Grams>();
        gr->open(dir, ram, s->h.ndocs);
        took("gr");
        if (gr->h) {
            s->grams = gr.get();
            s->narrow = Grams::places;
        }
        auto sp = std::make_shared<Shapes>();
        sp->open(dir, ram, *s);
        took("sp");
        if (sp->h) {
            s->shapes = sp.get();
            shapes.push_back(sp);
        }
        c->tops = std::make_shared<Best>();
        c->tops->open(dir, ram, *c, s->h.ndocs);
        took("c->tops");
        auto se = std::make_shared<Sets>();
        se->open(dir, ram, *s);
        took("se");
        c->counts = std::make_shared<Counts>();
        c->counts->open(dir, ram, *s);
        took("c->counts");
        c->typos = std::make_shared<Typos>();
        c->typos->open(dir, ram, s->h.n);
        took("c->typos");
        c->runs = std::make_shared<Runs>();
        c->runs->open(*c, s->doc_start, s->h.n - 1);
        took("c->runs");
        if (c->runs->len.empty())
            c->runs = nullptr; /* no fields */
        c->session_files = std::make_shared<SessionFiles>();
        c->session_files->open(dir, ram, *c);
        took("c->session_files");
        if (s->row_events)
            Marks::warm(s->h.ndocs, 4);
        took("Marks");
        Scratch::warm(s->h.ndocs);
        took("Scratch");
        doc_base.push_back(shards.empty() ? 0 : doc_base.back() + shards.back()->h.ndocs);
        shards.push_back(s.get());
        own.push_back(s);
        dead.push_back(nullptr);
        cols.push_back(c);
        lists.push_back(w);
        grams.push_back(gr);
        sets.push_back(se);
        odd_of(shards.size() - 1, true);
    }
    // the same index without these events (all that are deleted, not only new ones)
    std::shared_ptr<Index> without(std::vector<u64> ids) const {
        auto o = std::make_shared<Index>(*this);
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        size_t j = 0;
        for (size_t i = 0; i < shards.size(); i++) {
            const u64 a = doc_base[i], n = shards[i]->h.ndocs;
            std::shared_ptr<Dead> x;
            for (; j < ids.size() && ids[j] < a + n; j++) {
                if (!x) {
                    x = std::make_shared<Dead>();
                    x->bits.assign(n / 64 + 2, 0);
                }
                const u64 d = ids[j] - a;
                x->bits[d >> 6] |= 1ULL << (d & 63);
                x->list.push_back((u32)d);
            }
            o->dead[i] = x;
        }
        if (j < ids.size())
            throw std::runtime_error("no such event");
        return o;
    }
    // the first n segments, shared with this index, and the segments in dirs: searches that run on this one are not
    // disturbed
    std::shared_ptr<Index> with(size_t n, const std::vector<std::string>& dirs, bool ram) const {
        auto o = std::make_shared<Index>(*this);
        n = std::min(n, shards.size());
        o->shards.resize(n);
        o->own.resize(n);
        o->dead.resize(n);
        o->doc_base.resize(n);
        o->cols.resize(n);
        o->lists.resize(n);
        o->grams.resize(n);
        o->sets.resize(n);
        for (auto& d : dirs)
            o->attach(d, ram);
        return o;
    }

    std::vector<std::pair<u64, u64>> find(const std::string& q) const;
    u64 count(const std::string& q) const;
    py::tuple snippet(size_t s, u64 row, u64 qlen, u64 ctx) const;
    u64 count_fast(const std::string& q) const;
    std::pair<u64, std::vector<std::pair<size_t, Shard::Snip>>> snippets(const std::string& q, size_t k, u64 ctx) const;
    u64 locate(size_t s, u64 row) const { return shards.at(s)->locate(row); }
    std::vector<u64> count_many(const std::vector<std::string>& qs, int threads) const;
    std::vector<u64> count_batch(const std::vector<std::string>& qs, int threads, int G, int B) const;
    std::vector<u64> count_many_il(const std::vector<std::string>& qs, int threads, int G) const;
    u64 count_il(const std::string& q) const;
    bool all_positions(const Shard& s, const std::string& q, u64 most, std::vector<u64>& pos, bool& docs) const;
    static bool read_back(const Shard& s, const std::string& q, u64& d0, size_t k, std::vector<u64>& out, int T,
                          u64 budget);
    static bool newest_rows(const Shard& s, u64 lo, u64 hi, u64 d0, size_t k, std::vector<u64>& out, int T, u64 budget);
    // (occurrences, distinct documents, newest k documents, distinct groups): of a common string from its node in the
    // heavy-string tree (results after the 10th: by reading back from the newest text when the string is in many
    // documents, else by locating its matches), else from the positions of its at most most occurrences; documents =
    // -1: not known (no ev.bin, and more than most occurrences in a shard). Groups of several shards are added, so a
    // group cut by a shard border counts twice; -1 for strings that are not in the tree.
    struct Ev {
        u64 occ = 0;
        long long docs = 0, groups = 0;
        std::vector<u64> top;
    };
    static bool find_rows(const Shard& s, const std::string& q, u64& lo, u64& hi);
    Ev shard_events(const Shard& s, u64 base, const std::string& q, u64 most, size_t k, u64* later = nullptr) const;
    std::vector<Ev> all_events(const std::vector<std::string>& qs, u64 most, size_t k) const;
    std::tuple<u64, long long, std::vector<u64>, long long> events(const std::string& q, u64 most, size_t k) const;
    std::pair<std::vector<std::pair<u64, long long>>, std::vector<u64>> events_any(const std::vector<std::string>& qs,
                                                                                   u64 most, size_t k) const;
    // ---- queries (query.hpp). Filter from Python: ["And", [f, ...]], ["Or", [f, ...]], ["Not", f], [field, op, value]
    bool elsewhere(const std::string& a) const {
        for (auto& c : cols)
            if (c->c.count(a))
                return true;
        return false;
    }  // another segment has the field
    double mean() const {
        const Words& w = *lists[0];
        return w.h && w.h->mean > 0 ? w.h->mean : (double)shards[0]->h.n / std::max<u64>(1, shards[0]->h.ndocs);
    }
    std::vector<std::string> scored() const { return cols[0]->scored; }
    Filt filter(size_t i, const py::handle& h) const;
    static const std::vector<PyObject*>& names(const Col& c);
    std::unique_ptr<std::vector<Filt>> filts(const py::handle& h, const std::string& key) const;
    void run(Ask& a, Answer& ans) const;
    void compile(const Ask& a, Compiled& c) const;
    void add_odd(size_t i, const Odd& odd, const Query& q, const std::shared_ptr<Regex>& re, Out& o) const;
    template <class F> static void add_ranked(u64 score, u32 d, size_t k, Out& o, F matches);
    bool lacks_field(size_t i, const Ask& a) const;
    void regex_for_segment(size_t i, const Compiled& c, Query& q, std::shared_ptr<Odd>& no, Strs& piece,
                           SegmentAnswer& r) const;
    bool strings_for_segment(size_t i, const Ask& a, const Compiled& c, Query& q, Strs& piece) const;
    void search_segment(size_t i, Ask& a, const Compiled& c, int T, size_t k, SegmentAnswer& r) const;
    void search_small_segments(Ask& a, const Compiled& c, std::vector<SegmentAnswer>& got) const;
    void merge_groups(size_t i, const Ask& a, Out& o, Answer& ans,
                      std::unordered_map<std::string_view, size_t>& place) const;
    void every(Ask& a, size_t limit, std::vector<u64>& out, u64& gave_up) const;
    py::tuple query_events(const std::vector<Strs>& all, const Strs& none, const py::object& regex, bool icase,
                           bool implied, const py::object& filt, int T, const std::string& fuzzy, int typos,
                           const std::string& prog, size_t limit) const;
    py::dict result(Ask& a, Answer& x) const;
    py::dict query(const std::vector<Strs>& all, const Strs& none, const py::object& regex, bool icase, bool implied,
                   const py::object& filt, size_t k, bool count, const std::string& group, u64 per, int T,
                   const std::string& rank, const std::string& fuzzy, int typos, const std::string& prog) const;
    std::vector<std::tuple<py::bytes, bool, double>> terms(const std::vector<u64>& ev, size_t most) const;
    bool text(const std::string& q, size_t k, bool count, long long& docs, std::vector<u64>& top,
              std::string& plan) const;
    py::dict words(const Strs& ws, const std::vector<double>& weight, const std::vector<bool>& exact,
                   const std::vector<Strs>& all, const Strs& none, const py::object& filt, size_t k, int T) const;
    // every file the index maps (for cache eviction in benchmarks)
    std::vector<std::string> files() const {
        std::vector<std::string> f;
        for (auto* s : shards) {
            for (const char* b : {"/hdr.bin", "/wt.bin", "/samp.bin", "/doff.bin", "/moff.bin"})
                f.push_back(s->dir + b);
            if (!s->h.rl_marks)
                f.push_back(s->dir + (s->mark_count ? "/mk8.bin" : "/marks.bin"));
            if (s->tables.three)
                f.push_back(s->dir + "/q3.bin");
            if (s->tables.q8)
                f.push_back(s->dir + "/q8.bin");
            if (s->tree.header)
                f.push_back(s->dir + "/ht.bin");
            if (s->tree.record_of)
                f.push_back(s->dir + "/ev.bin");
            if (s->newest.of64)
                f.push_back(s->dir + "/mx.bin");
            if (s->row_events)
                f.push_back(s->dir + "/rows.bin");
            if (s->starts)
                f.push_back(s->dir + "/starts.bin");
            if (std::ifstream(s->dir + "/near.bin").good())
                f.push_back(s->dir + "/near.bin");
            if (std::ifstream(s->dir + "/typos.bin").good())
                f.push_back(s->dir + "/typos.bin");
            if (s->anchors.header)
                f.push_back(s->dir + "/an.bin");
            if (s->sieve)
                f.push_back(s->dir + "/sieve.bin");
            for (auto& p : s->text.paths)
                f.push_back(p);
            for (auto& p : s->meta.paths)
                f.push_back(p);
        }
        return f;
    }
    py::bytes text_slice(size_t s, u64 pos, u64 len) const {
        std::string o;
        shards.at(s)->text.copy(pos, len, o);
        return py::bytes(o);
    }
    u64 n() const {
        u64 t = 0;
        for (auto* s : shards)
            t += s->h.n;
        return t;
    }
    size_t num_shards() const { return shards.size(); }
};

}  // namespace ilogs_search
