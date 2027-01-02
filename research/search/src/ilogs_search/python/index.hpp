// Index: what Python holds as ilogs_search.Index: the segments of an index with their tables, the events deleted from
// them, and the compiled filters. Its methods are defined in strings.hpp (plain strings: counts, places, events),
// filters.hpp (the filters of a query, from Python) and queries.hpp (queries and rankings).
#pragma once
#include <mutex>
#include <dirent.h>
#include <future>
#include <map>
#include <pthread.h>
#include <set>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "core/cache.hpp"
#include "index/catalog.hpp"
#include "index/ranks.hpp"
#include "index/sessions.hpp"
#include "index/shapes.hpp"
#include "index/strings.hpp"
#include "query.hpp"
#include "query/regex/front.hpp"
#include "query/totals.hpp"
#include "python/hits.hpp"

namespace ilogs_search {

namespace py = pybind11;
using namespace pybind11::literals;

// The filter of a query for every segment, and for the bits that say which segments can have an event that passes
struct Filts : std::vector<Filt> {
    Where where;
    std::vector<u8> made;  // per segment: those that a Share left out are compiled when they are asked for
};
// The part of a query that one process does (serve.py): only some of the segments, and no new one is begun when the
// time is over. Those that are then left are named, and other processes get them
struct Share {
    std::vector<u8> mine;  // per segment; empty: all
    double until = 1e300;
    std::vector<u32> piece;  // per segment; empty: each is one. What is begun of a piece is done
    size_t done = 0;
    enum : u8 { BEGUN = 1, LEFT };  // the first of the two that a piece gets stays: all of it is done here, or nothing
    std::vector<u8> begun;          // per piece
    std::vector<u32> left;
    bool has(size_t i) const { return mine.empty() || mine[i]; }
    // called for a segment that has to be searched: true if it is left
    bool leaves(size_t i) {
        const size_t p = of(i);
        if (begun.size() <= p)
            begun.resize(p + 1);
        if (begun[p] == LEFT || (done && !begun[p] && now() >= until)) {
            begun[p] = LEFT;
            left.push_back((u32)i);
            return true;
        }
        passes(i);
        return false;
    }
    // called for a segment that is done without looking at the time
    void passes(size_t i) {
        const size_t p = of(i);
        if (begun.size() <= p)
            begun.resize(p + 1);
        done++;
        if (!begun[p])  // else a segment without a match would let the others of a piece that is left be searched
            begun[p] = BEGUN;
    }
    size_t of(size_t i) const { return piece.empty() ? i : piece[i]; }
    // after the search: whether the piece of segment i is left
    bool was_left(size_t i) const {
        return std::any_of(left.begin(), left.end(), [&](u32 x) { return of(x) == of(i); });
    }
};
// A query with its strings and expression made ready (nothing of Python is left in it, so it runs without the GIL), and
// what comes out
struct Ask {
    std::vector<Strs> all;
    Strs none;
    bool regex = false, icase = false, implied = false, count = false;
    std::string re, prog, group, rank, fuzzy;
    std::string key;
    std::unique_ptr<Filts> filt;
    size_t k = 10;
    u64 least = 0;  // with rank: events with a lower value may be left out, as better ones are known from elsewhere
    u64 per = 1;
    int T = 1, typos = 1;
    bool every = false;      // all events are wanted, not the newest: see Index::every
    Share* share = nullptr;  // null: all segments
    bool has(size_t i) const { return !share || share->has(i); }
    int how = 0;  // no engine accepts the expression: it is searched as plain text (1) or as grep reads it (2)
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
// The bits of some segments of an index that follow each other (index/catalog.hpp)
struct Part {
    std::shared_ptr<Catalog> bits;
    size_t first = 0;
    size_t end() const { return first + bits->h->segments; }
    bool has(const Part& x, size_t j) const {  // from its segment j on it has those of x
        const u64 n = x.bits->h->segments;
        bool same = j + n <= bits->h->segments;
        for (u64 i = 0; same && i < n; i++)
            same = x.bits->facts[i].id == bits->facts[j + i].id;
        return same;
    }
};
// The words of some segments of an index that follow each other (index/ranks.hpp)
struct RankPart {
    std::shared_ptr<Ranks> words;
    size_t first = 0;
    size_t end() const { return first + words->h->segments; }
    bool has(const RankPart& x, size_t j) const {
        const u64 n = x.words->h->segments;
        return j + n <= words->h->segments && !memcmp(x.words->seg, words->seg + j, n * sizeof(RankedSegment));
    }
};
// Which segments can hold the strings of a query. The pieces of the strings are hashed once for all segments; a part is
// asked when the search comes to one of its segments (the newest first), and by then its rows are in the cache, as each
// question sends for those of the AHEAD parts before it. An index with one segment does not ask.
struct Sifter {
    static constexpr size_t AHEAD = 4;
    static constexpr size_t FEWEST = 8, MOST = 64;  // parts that are asked at once for a plain string
    const std::vector<Part>* parts = nullptr;
    Sieved pieces;
    bool on = false;
    mutable std::vector<u64> may;  // a bit per segment, those of part p from at[p] on, valid once it is asked
    mutable std::vector<u32> at;
    mutable std::vector<u8> asked;
    mutable size_t sent = 0;  // the parts from here on are on their way or asked
    bool plain = false;       // a plain string, and every part has one segment
    mutable size_t next = 0;  // so many are asked at once the next time
    // fill(Sieved&): adds the strings of the query
    template <class F> void open(const std::vector<Part>& all, size_t segments, F fill) {
        parts = &all;
        on = false;
        pieces = Sieved();
        if (segments < 2 || all.empty())
            return;  // one segment: its own lookup says as fast that a string is not there
        fill(pieces);
        on = !pieces.empty();
        if (!on)
            return;
        at.resize(all.size() + 1);
        for (size_t p = 0; p < all.size(); p++)
            at[p + 1] = at[p] + (u32)all[p].bits->words;
        may.assign(at.back(), ~0ULL);
        asked.assign(all.size(), 0);
        sent = all.size();
        plain = pieces.plain() && at.back() == all.size() &&
                std::all_of(all.begin(), all.end(), [](const Part& p) { return p.bits->text; });
        next = FEWEST;
        if (!plain)
            send(all.size());
    }
    // Asks part p and those before it. Two rows of each at a time, and the next two only of those that had both: most
    // segments are refused by the first few of about ten rows. The reads of many parts wait together
    void several(size_t p) const {
        static thread_local std::vector<u32> left;
        static constexpr size_t FAR = 12;
        left.clear();
        for (size_t i = p + 1, n = next; i-- > 0 && n; n--)
            if (!asked[i]) {
                left.push_back((u32)i);
                asked[i] = 1;
                may[i] = 0;
            }
        next = std::min(2 * next, MOST);
        const auto& rows = pieces.rows;
        for (size_t r = 0; r < rows.size() && !left.empty(); r += 2) {
            const u64 x = rows[r].h, y = rows[std::min(r + 1, rows.size() - 1)].h;
            const auto fetch = [&](size_t i) {
                const Catalog& c = *(*parts)[left[i]].bits;
                hint(c.single(x));
                hint(c.single(y));
            };
            const size_t n = left.size();
            for (size_t i = 0; i < std::min(n, FAR); i++)
                fetch(i);
            size_t kept = 0;
            for (size_t i = 0; i < n; i++) {
                if (i + FAR < n)
                    fetch(i + FAR);
                const Catalog& c = *(*parts)[left[i]].bits;
                const bool both = *c.single(x) >> (x & 7) & *c.single(y) >> (y & 7) & 1;
                left[kept] = left[i];
                kept += both;
            }
            left.resize(kept);
        }
        for (u32 i : left)
            may[i] = 1;
    }
    void send(size_t p) const {
        while (sent && sent + AHEAD > p)
            pieces.fetch(*(*parts)[--sent].bits);
    }
    const u64* ask(size_t p) const {
        if (!asked[p] && plain)
            several(p);
        if (!asked[p]) {
            send(p);
            pieces.keep(*(*parts)[p].bits, &may[at[p]]);
            asked[p] = 1;
        }
        return &may[at[p]];
    }
    void ask_all() const {  // before several threads ask
        for (size_t p = on ? parts->size() : 0; p-- > 0;)
            ask(p);
    }
    // true: no event of segment i can match, and that is known without reading anything
    bool refused(size_t i) const {
        return on && plain && i < parts->size() && (*parts)[i].first == i && asked[i] && !may[i];
    }
    // true: no event of segment i can match
    bool refuses(size_t i) const {
        if (!on)
            return false;
        size_t p = i + 1;  // the part after that of the segment: so when all before it have one segment each
        if (p > parts->size() || (*parts)[i].first != i)
            p = std::upper_bound(parts->begin(), parts->end(), i, [](size_t x, const Part& y) { return x < y.first; }) -
                parts->begin();
        if (!p || i >= (*parts)[p - 1].end())
            return false;  // a segment without bits
        const size_t j = i - (*parts)[p - 1].first;
        return !(ask(p - 1)[j >> 6] >> (j & 63) & 1);
    }
};
// The strings that an expression needs: a match holds all strings of one of the ways. The bits of the segments say
// "maybe" too often, as they know only pieces. A segment itself can say for sure that it has no such string, in some
// lookups; an automaton for it takes many times longer to make
struct Needed {
    Strs strings;  // each once
    std::vector<std::vector<u32>> ways;
    void set(const std::vector<Strs>& all) {
        if (std::any_of(all.begin(), all.end(), [](const Strs& x) { return x.empty(); }))
            return;  // a way that needs none
        std::map<std::string, u32> at;
        for (auto& needs : all) {
            std::vector<u32> way;
            for (std::string x : needs) {
                // The index does not count the separator after the last event of a segment, so an end that only this
                // event has would seem missing: asked without the separator
                while (!x.empty() && (u8)x.back() == 0xFF)
                    x.pop_back();
                if (x.empty())
                    continue;
                const auto [i, fresh] = at.emplace(x, (u32)strings.size());
                if (fresh)
                    strings.push_back(x);
                way.push_back(i->second);
            }
            // the longest first: it is the one most likely not there
            std::sort(way.begin(), way.end(), [&](u32 x, u32 y) { return strings[x].size() > strings[y].size(); });
            ways.push_back(std::move(way));
        }
    }
    // true: no event of the segment can match
    bool missing_in(const Shard& s) const {
        if (ways.empty())
            return false;
        thread_local std::vector<u8> known;  // per string: 0 not looked up yet, 1 there, 2 not there
        known.assign(strings.size(), 0);
        const auto has = [&](u32 i) {
            if (!known[i])
                known[i] = count2(s, (const u8*)strings[i].data(), strings[i].size()) ? 1 : 2;
            return known[i] == 1;
        };
        return std::none_of(ways.begin(), ways.end(),
                            [&](const std::vector<u32>& way) { return std::all_of(way.begin(), way.end(), has); });
    }
};
// The expression and the string with typos of a query, compiled once for all segments, and the segments that its
// strings leave
struct Compiled {
    std::shared_ptr<Fuzzy> fuzzy;
    std::shared_ptr<Regex> regex;
    Sifter sift;
    Needed needed;
};
// What one segment gave: its events and numbers, and what shown() needs to mark the matches in their texts
struct SegmentAnswer {
    Out out;
    std::vector<Seg> seg;
    std::vector<std::shared_ptr<void>> hold;
    bool done = false;
};
struct Index;
struct TableRead;
struct TablePlan;
// Which classes of a table pass a filter, kept with the table: there are thousands
struct Passing {
    bool by_class = false;  // the filter depends on the class alone
    std::vector<u8> ok;     // per class
    long long events = -1;  // all that pass, once a query asked for it
};
// a table of numbers with the segments it stands for (python/totals.hpp)
struct Covered {
    struct Gone {
        u32 segment, event, cls, day;
    };
    std::shared_ptr<Totals> table;
    std::shared_ptr<Index> part;  // its segments
    size_t from = 0;              // the first of them
    bool usable = true;           // false: too many deleted events
    std::vector<Gone> gone;       // deleted events, which the table still counts
    Kept<Passing> passing;        // by filter
};
// The segments in the order in which a ranking by a field searches them: the one that can hold the highest value first,
// the newer of equal ones first
struct RankOrder {
    std::vector<std::pair<u64, u32>> at;  // highest value possible, segment
    u64 bytes = 0;                        // of all segments
};
struct Index {
    std::vector<Shard*> shards;
    std::vector<u64> doc_base;
    std::vector<std::shared_ptr<Shard>> own;
    std::vector<std::shared_ptr<Shapes>> shapes;
    std::vector<std::shared_ptr<Dead>> dead;  // null: nothing deleted
    // What searches make on first use while another thread copies the index for a delete(), add() or merge()
    struct View {
        std::shared_ptr<void> p;
        View() {}
        View(const View& x) : p(x.get()) {}
        View& operator=(const View& x) { return set(x.get()), *this; }
        std::shared_ptr<void> get() const { return std::atomic_load(&p); }
        void set(std::shared_ptr<void> x) { std::atomic_store(&p, std::move(x)); }
    };
    mutable View pattern_view;  // audit/patterns.hpp: patterns.bin of all segments, made on first use
    // The few events with line breaks (as a rule none): regular expressions run on the other events, where ^ and $ are
    // the ends of the event, and on these one by one. d: deleted events and these. tiny: also the events of one or two
    // bytes, for expressions with pieces that short
    struct Odd {
        // Of which segment and deletions. Not by their addresses: later ones can get those of others that are gone.
        // These do not keep them alive, but tell them apart from all later ones
        std::weak_ptr<Shard> s;
        std::weak_ptr<Dead> from;
        template <class T> static bool same(const std::weak_ptr<T>& x, const std::shared_ptr<T>& y) {
            return !x.owner_before(y) && !y.owner_before(x);
        }
        bool many = false;
        std::vector<u32> ev;
        std::shared_ptr<Dead> d;
    };
    static Lock& odd_lock() {
        static Lock m;
        return m;
    }
    struct Odds : std::vector<std::shared_ptr<Odd>> {  // copied under the lock too: a search may put one in meanwhile
        Odds() {}
        Odds(const Odds& x) : Odds() { *this = x; }
        Odds& operator=(const Odds& x) {
            std::lock_guard<Lock> l(odd_lock());
            assign(x.begin(), x.end());
            return *this;
        }
    };
    mutable Odds odd, tiny;
    std::shared_ptr<Odd> odd_of(size_t i, bool small) const {
        auto& v = small ? tiny : odd;
        std::lock_guard<Lock> l(odd_lock());
        v.resize(shards.size());
        const Shard& s = *shards[i];
        const auto was = v[i] && Odd::same(v[i]->s, own[i]) ? v[i] : nullptr;
        if (was && Odd::same(was->from, dead[i]))
            return was;
        auto o = std::make_shared<Odd>();
        o->s = own[i];
        o->from = dead[i];
        o->d = dead[i];
        if (was) {
            o->many = was->many;
            o->ev = was->ev;
        } else {
            const Array<u32>& known = cols[i]->tiny;  // of open.bin: whether they are many, then they
            if (small && !known.empty()) {
                o->many = known[0];
                o->ev.assign(known.begin() + 1, known.end());
            } else
                o->ev = s.odd_events(small, o->many);
        }
        if (!o->ev.empty() && !o->many) {
            o->d = std::make_shared<Dead>();
            if (dead[i])
                *o->d = *dead[i];
            else
                o->d->bits.assign(s.h.ndocs / 64 + 2, 0);  // Filt::bits reads one more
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
    std::vector<u64> marks;  // segment_mark of every segment
    std::vector<std::shared_ptr<Totals>> tables;
    std::vector<Covered> covered;
    std::shared_ptr<Index> rest;  // the segments without a table; null: none, or no table at all
    std::vector<Part> parts;      // the bits that say which segments a query has to ask, in the order of the segments
    std::vector<RankPart> ranks;  // what a ranking by words knows of the segments before it opens them, likewise
    struct Owner {
        size_t segment;
        std::shared_ptr<Cols> cols;
    };
    std::unordered_map<std::string, Owner> owners;  // of every field: the first segment that has it
    // Something made from the fields of all segments when it is first asked for. An index with other segments, or
    // without some, makes its own
    struct OfAll {
        mutable std::mutex mu;
        mutable std::shared_ptr<void> made;
        mutable std::vector<std::weak_ptr<Cols>> from;
        OfAll() = default;
        OfAll(const OfAll& o) {
            const std::lock_guard<std::mutex> g(o.mu);
            made = o.made;
            from = o.from;
        }
        template <class T> std::shared_ptr<const T> get(const std::vector<std::shared_ptr<Cols>>& cols) const {
            const std::lock_guard<std::mutex> g(mu);
            const auto same = [](const std::weak_ptr<Cols>& x, const std::shared_ptr<Cols>& y) {
                return x.lock() == y;
            };
            if (!made || from.size() != cols.size() || !std::equal(from.begin(), from.end(), cols.begin(), same)) {
                made = std::make_shared<T>(cols);
                from.assign(cols.begin(), cols.end());
            }
            return std::static_pointer_cast<const T>(made);
        }
    };
    OfAll session_places;  // audit::SessionPlaces
    // Something that only this very index can use: a copy, of which the segments are then changed, starts without it
    struct Own {
        mutable std::mutex mu;
        mutable std::shared_ptr<const void> made;
        mutable std::atomic<const void*> ready{nullptr};  // without the lock, which a fork could find taken
        Own() = default;
        Own(const Own&) {}
        template <class T> const T* made_already() const {
            return static_cast<const T*>(ready.load(std::memory_order_acquire));
        }
        template <class T, class F> const T& get(F make) const {
            if (const void* const x = ready.load(std::memory_order_acquire))
                return *static_cast<const T*>(x);
            const std::lock_guard<std::mutex> g(mu);
            if (!made)
                made = std::shared_ptr<const T>(make());
            ready.store(made.get(), std::memory_order_release);
            return *static_cast<const T*>(made.get());
        }
    };
    Own segments_made, places_made;  // audit::Segments, audit::SessionPlaces
    Own marks_linked, marks_alone;   // audit::CallMarks: with the calls of sessions in several segments, or without
    Kept<Filts> filters;             // compiled, by what search.py passed
    Kept<RankOrder> orders;          // of rankings, by the field and the filter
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
            if (dirs.empty())
                throw std::runtime_error("no index at " + path +
                                         ": it has no hdr.bin, as a segment has, and no folders shard_*");
        }
        for (auto& d : dirs)
            attach(d, ram);
    }
    // of every segment what tells its events from others: how many, and the checksum of their text ("": it has none)
    std::vector<std::pair<u64, std::string>> contents() const {
        std::vector<std::pair<u64, std::string>> v;
        for (auto* s : shards) {
            const SumsFile* const f = s->text_id();
            v.push_back({s->h.ndocs, f ? std::to_string(f->all) : ""});
        }
        return v;
    }
    // of every segment what is the same only for copies: the checksums of its text and metadata, with their order
    // ("": it has none). No file is read for it
    std::vector<std::string> copy_marks() const {
        std::vector<std::string> v;
        for (auto* s : shards) {
            v.emplace_back();
            for (const char* x : {"text.bin", "doff.bin", "moff.bin", "meta.run", "meta.zst"})
                if (const SumsFile* const f = s->identity(x))
                    v.back() += std::to_string(f->size) + "." + std::to_string(f->all) + " ";
        }
        return v;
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
        // add.py makes this file first, and ilogs_check removes it when all others are on the disk
        if (!access((dir + "/unfinished").c_str(), F_OK) && access((dir + "/sums.bin").c_str(), F_OK))
            throw std::runtime_error(dir + " is not finished: its build still runs or was ended. Build it again");
        auto s = std::make_shared<Shard>();
        // Offline tools that need one contiguous text address retain the
        // default even if a serving process starts them with its environment.
        const char* packed = std::getenv("ILOGS_MAPPED_EVENTS");
        s->open(dir, ram, switches().text_only, ram && packed && !strcmp(packed, "1"));
        took("s");
        // the two that read most, at the same time; a small file is not worth the threads
        auto w = std::make_shared<Words>();
        const auto words = [&, n = s->h.ndocs] {
            w->open(dir, ram, n);
            g_disk.settle();
        };
        const bool beside = !access((dir + "/words.bin").c_str(), F_OK) && file_size(dir + "/words.bin") > 64 << 20;
        std::future<void> done = std::async(beside ? std::launch::async : std::launch::deferred, words);
        auto c = std::make_shared<Cols>();
        c->open(dir, ram, s->h.ndocs);
        took("c");
        done.get();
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
        c->peaks = std::make_shared<Peaks>();
        c->peaks->open(dir, ram, *c);
        took("c->peaks");
        auto se = std::make_shared<Sets>();
        se->open(dir, ram, *s);
        took("se");
        c->counts = std::make_shared<Counts>();
        c->counts->open(*s);
        took("c->counts");
        c->typos = std::make_shared<Typos>();
        c->typos->open(dir, ram, s->h.n);
        if (c->typos->h && s->listed) {
            s->typos = c->typos.get();
            s->ask_eights = Typos::ask_eights;
            s->eights_occur = Typos::eights_occur;
        }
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
        own_fields(cols.size() - 1);
        lists.push_back(w);
        grams.push_back(gr);
        sets.push_back(se);
        Array<u64> mark;
        if (c->shelf) {
            c->shelf.take(c->tiny);
            c->shelf.take(mark);
        }
        marks.push_back(mark.empty() ? segment_mark(*s, *c) : mark[0]);
        odd_of(shards.size() - 1, true);
        bits_of(shards.size() - 1, ram);
        ranks_of(shards.size() - 1, ram);
        g_disk.settle();
    }
    // the bits of segment i alone, after those of the segments before it; without them the segment is always asked
    void bits_of(size_t i, bool ram) {
        const Shard& s = *shards[i];
        auto bits = std::make_shared<Catalog>();
        if (!switches().no_route && bits->open(s.dir + "/route.bin", ram) && bits->h->segments == 1 &&
            bits->facts[0].text == s.h.n && bits->facts[0].events == s.h.ndocs)
            parts.push_back({bits, i});
        else if (bits->file.p)  // as if it had not been built
            Region::left_aside(s.dir + "/route.bin");
    }
    // the same for the words of segment i; without them a ranking opens it always
    void ranks_of(size_t i, bool ram) {
        const Shard& s = *shards[i];
        auto x = std::make_shared<Ranks>();
        if (!switches().no_ranks && lists[i]->h && x->open(s.dir + "/ranks.bin", ram) && x->h->segments == 1 &&
            x->seg[0].text == s.h.n && x->seg[0].events == s.h.ndocs)
            ranks.push_back({x, i});
        else if (x->file.p)
            Region::left_aside(s.dir + "/ranks.bin");
    }
    // the same index with the bits of many segments in one file each (ilogs_route merge), in place of their own. A file
    // that is not made from the bits of segments that follow each other here is left out
    std::shared_ptr<Index> with_routes(const std::vector<std::string>& files, bool ram) const {
        auto o = std::make_shared<Index>(*this);
        for (auto& f : files) {
            auto bits = std::make_shared<Catalog>();
            if (!switches().no_route && bits->open(f, ram))
                together(o->parts, Part{bits, 0});
        }
        return o;
    }
    // the same with their words (ilogs_ranks)
    std::shared_ptr<Index> with_ranks(const std::vector<std::string>& files, bool ram) const {
        auto o = std::make_shared<Index>(*this);
        for (auto& f : files) {
            auto words = std::make_shared<Ranks>();
            if (!switches().no_ranks && words->open(f, ram))
                together(o->ranks, RankPart{words, 0});
        }
        return o;
    }
    // puts `many` in place of the parts that have its segments
    template <class P> static void together(std::vector<P>& v, P many) {
        const size_t n = many.end();
        for (size_t a = 0; a < v.size(); a++) {
            size_t e = a, j = 0;  // the parts from a to e have the first j of them
            for (; j < n && e < v.size() && v[e].first == v[a].first + j && many.has(v[e], j); e++)
                j += v[e].end() - v[e].first;
            if (j < n)
                continue;
            many.first = v[a].first;
            v[a] = many;
            v.erase(v.begin() + a + 1, v.begin() + e);
            return;
        }
    }
    // the segment of event d, or the last one
    size_t segment_at(u64 d) const {
        if (doc_base.back() <= d)
            return doc_base.size() - 1;  // the newest events are asked for most
        return std::upper_bound(doc_base.begin(), doc_base.end(), d) - doc_base.begin() - 1;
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
        o->arrange();
        return o;
    }
    // the segments of all these indexes, in this order, without tables: they are shared, not opened again
    static std::shared_ptr<Index> joined(const std::vector<std::shared_ptr<Index>>& all) {
        auto o = std::make_shared<Index>(*all.at(0));
        o->tables.clear();
        o->pattern_view.set(nullptr);
        o->odd.resize(o->shards.size());
        o->tiny.resize(o->shards.size());
        for (size_t j = 1; j < all.size(); j++) {
            const Index& x = *all[j];
            const size_t first = o->shards.size();
            const u64 events = o->doc_base.back() + o->shards.back()->h.ndocs;
            const auto add = [](auto& to, const auto& v) {
                to.insert(to.end(), v.begin(), v.end());
            };
            add(o->shards, x.shards);
            add(o->own, x.own);
            add(o->shapes, x.shapes);
            add(o->dead, x.dead);
            add(o->cols, x.cols);
            for (auto& [name, f] : x.owners)
                o->owners.emplace(name, Owner{first + f.segment, f.cols});
            add(o->lists, x.lists);
            add(o->grams, x.grams);
            add(o->sets, x.sets);
            add(o->marks, x.marks);
            add(o->odd, Odds(x.odd));
            add(o->tiny, Odds(x.tiny));
            o->odd.resize(o->shards.size());
            o->tiny.resize(o->shards.size());
            for (u64 b : x.doc_base)
                o->doc_base.push_back(events + b);
            for (auto& p : x.parts)
                o->parts.push_back({p.bits, first + p.first});
            for (auto& p : x.ranks)
                o->ranks.push_back({p.words, first + p.first});
        }
        o->arrange();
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
        for (auto f = o->owners.begin(); f != o->owners.end();)
            f = f->second.segment < n ? std::next(f) : o->owners.erase(f);
        o->lists.resize(n);
        o->grams.resize(n);
        o->sets.resize(n);
        o->marks.resize(n);
        // those of segments that are gone would keep their files open
        if (n < shards.size()) {
            std::unordered_set<const void*> used;
            for (const Shard* s : o->shards)
                used.insert(s->shapes);
            o->shapes.erase(
                std::remove_if(o->shapes.begin(), o->shapes.end(), [&](const auto& x) { return !used.count(x.get()); }),
                o->shapes.end());
        }
        while (!o->parts.empty() && o->parts.back().end() > n)
            o->parts.pop_back();
        for (size_t i = o->parts.empty() ? 0 : o->parts.back().end(); i < n; i++)
            o->bits_of(i, ram);  // they shared a file with segments that are gone
        while (!o->ranks.empty() && o->ranks.back().end() > n)
            o->ranks.pop_back();
        for (size_t i = o->ranks.empty() ? 0 : o->ranks.back().end(); i < n; i++)
            o->ranks_of(i, ram);
        for (auto& d : dirs)
            o->attach(d, ram);
        o->arrange();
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
    // the field in the first segment that has it, or null
    const Col* elsewhere(const std::string& a) const {
        const auto x = owners.find(a);
        return x == owners.end() ? nullptr : &x->second.cols->c.at(a);
    }
    void own_fields(size_t i) {
        for (auto& f : cols[i]->c)
            owners.emplace(f.first, Owner{i, cols[i]});
    }
    // Segment i has no such field and another has it, with names: then its events have the name "", as events without
    // the field have in a segment with some that name it
    bool unnamed(size_t i, const std::string& a) const {
        if (a.empty() || a == "bytes" || cols[i]->c.count(a))
            return false;
        const Col* const c = elsewhere(a);
        return c && !c->values.empty();
    }
    double mean() const {
        const Words& w = *lists[0];
        return w.h && w.h->mean > 0 ? w.h->mean : (double)shards[0]->h.n / std::max<u64>(1, shards[0]->h.ndocs);
    }
    std::vector<std::string> scored() const { return cols[0]->scored; }
    Filt filter(size_t i, const py::handle& h) const;
    static const std::vector<PyObject*>& names(const Col& c);
    Where where(const py::handle& h) const;
    std::unique_ptr<Filts> filts(const py::handle& h, const std::string& key, const Share* share = nullptr) const;
    void fill(Filts& v, const py::handle& h, const Share* share) const;
    // on a disk: asks for the pages that the strings are looked up in first; they come while the filter is made
    void ask_listed(const Ask& a) const {
        constexpr size_t FEW = 8;  // segments
        if (g_on_disk && shards.size() <= FEW)
            for (auto& c : a.all)
                for (auto& y : c)
                    for (auto& s : shards)
                        if (s->listed && Listing::fits((const u8*)y.data(), y.size()))
                            s->listed.ask((const u8*)y.data(), y.size());
    }
    void run(Ask& a, Answer& ans) const;
    void compile(const Ask& a, Compiled& c) const;
    void add_odd(size_t i, const Odd& odd, const Query& q, const std::shared_ptr<Regex>& re, Out& o) const;
    template <class F> static void add_ranked(u64 score, u32 d, size_t k, Out& o, F matches);
    bool lacks_field(size_t i, const Ask& a) const;
    void regex_for_segment(size_t i, const Compiled& c, Query& q, std::shared_ptr<Odd>& no, Strs& piece,
                           SegmentAnswer& r) const;
    bool strings_for_segment(size_t i, const Ask& a, const Compiled& c, Query& q, Strs& piece) const;
    void search_segment(size_t i, Ask& a, const Compiled& c, int T, size_t k, SegmentAnswer& r, u64 least = 0) const;
    void search_small_segments(Ask& a, const Compiled& c, std::vector<SegmentAnswer>& got) const;
    static long long highest(const Peaks& p, const Filt& f, const Col& rank);
    std::unique_ptr<RankOrder> rank_order(const Ask& a) const;
    long long from_peaks(size_t i, const Ask& a, u64 least, Out& o) const;
    void search_ranked(Ask& a, const Compiled& c, Answer& ans) const;
    void merge_groups(size_t i, const Ask& a, Out& o, Answer& ans,
                      std::unordered_map<std::string_view, size_t>& place) const;
    void every(Ask& a, size_t limit, std::vector<u64>& out, u64& gave_up) const;
    py::tuple query_events(const std::vector<Strs>& all, const Strs& none, const py::object& regex, bool icase,
                           bool implied, const py::object& filt, int T, const std::string& fuzzy, int typos,
                           const std::string& prog, size_t limit) const;
    py::dict result(Ask& a, Answer& x) const;
    py::dict query(const std::vector<Strs>& all, const Strs& none, const py::object& regex, bool icase, bool implied,
                   const py::object& filt, size_t k, bool count, const std::string& group, u64 per, int T,
                   const std::string& rank, const std::string& fuzzy, int typos, const std::string& prog, u64 least,
                   Share* share) const;
    std::vector<std::tuple<py::bytes, bool, double>> terms(const std::vector<u64>& ev, size_t most) const;
    bool text(const std::string& q, size_t k, bool count, long long& docs, std::vector<u64>& top, std::string& plan,
              Share* share = nullptr) const;
    py::dict words(const Strs& ws, const std::vector<double>& weight, const std::vector<bool>& exact,
                   const std::vector<Strs>& all, const Strs& none, const py::object& filt, size_t k, int T,
                   const std::vector<double>& given, double floor, Share* share) const;
    static bool one_string(const Ask& a, std::string& x);
    static bool table_classes(const Totals& t, const py::handle& where, std::vector<u8>& ok);
    static bool table_times(const py::handle& where, u64& lo, u64& hi);
    bool plan_tables(const Ask& a, const py::handle& where, TablePlan& p) const;
    void read_table(const Covered& c, const TableRead& r, const Ask& a, const std::string& text, Answer& x) const;
    void run_tables(Ask& a, TablePlan& p, Answer& ans) const;
    std::shared_ptr<Index> pick(const std::vector<size_t>& keep) const;
    static void find_gone(Covered& c);
    void arrange();
    std::shared_ptr<Index> with_tables(const std::vector<std::string>& files, bool ram) const;
    // every file the index maps (for cache eviction in benchmarks)
    std::vector<std::string> files() const {
        std::vector<std::string> f;
        for (auto* s : shards) {
            for (const char* b : {"/hdr.bin", "/wt.bin", "/samp.bin", "/doff.bin",
                                  s->meta_runs ? MetaRuns::name() : "/moff.bin"})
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
            if (s->listed)
                f.push_back(s->dir + "/listed.bin");
            if (s->starts)
                f.push_back(s->dir + "/starts.bin");
            if (std::ifstream(s->dir + "/near.bin").good())
                f.push_back(s->dir + "/near.bin");
            if (std::ifstream(s->dir + "/typos.bin").good())
                f.push_back(s->dir + "/typos.bin");
            if (s->anchors.header)
                f.push_back(s->dir + "/an.bin");
            if (std::ifstream(s->dir + "/peaks.bin").good())
                f.push_back(s->dir + "/peaks.bin");
            for (auto& p : s->text.paths)
                f.push_back(p);
            for (auto& p : s->meta.paths)
                f.push_back(p);
        }
        for (auto& p : parts)
            f.push_back(p.bits->path);
        for (auto& p : ranks)
            f.push_back(p.words->path);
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
