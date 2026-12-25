// Which segments a query has to ask. route.bin (ilogs_route) says for one segment, ilogs_catalog puts those of many
// into one file, so that one read answers for all of them. They answer "no" or "maybe", never a wrong "no".
//
// Two tables of rows, with a column of bits per segment; a row belongs to a hash. All segments share the hashes.
//   text: the pieces of the events, A-Z as a-z (one file serves searches that ignore case): every 8 bytes that follow
//         each other, and of every 4 runs of 12 bytes in a row the one with the lowest hash. A string can only be in
//         the segments that have all its pieces. Half of the bits are set: a string has many pieces, and more bits for
//         each would hardly refuse more (what fails is a string whose pieces are all there, but not together).
//   keys: ROWS rows for every value of a field, for the hours and days with events, and for the highest score of each
//         classifier among the events with a value (levels).
// And per segment: its first and last time and highest scores (Facts).
//
// Layout: CatalogHeader, Facts per segment, the names of the fields; at `keys` and `text` the rows of the tables,
// `width` bits each: 1 for one segment, else a power of two from 64. A table has 2^k rows, and a hash names one by its
// low bits: so the table of a segment with fewer rows is repeated when it is put together with larger ones.
#pragma once
#include "core/files.hpp"
#include <map>
#include <memory>

namespace ilogs_search {

struct CatalogHeader {
    static constexpr u64 MAGIC = 0x3147544143534C49ULL;
    static constexpr int SCORES = 16;
    u64 magic = MAGIC, segments = 0, width = 0, key_rows = 0, text_rows = 0, names = 0, names_bytes = 0, keys = 0,
        text = 0, unused[7] = {};
};
static_assert(sizeof(CatalogHeader) == 128, "catalog");

struct Facts {
    u64 id = 0, events = 0, text = 0;      // id: of the text and fields that the bits were made from
    u32 first = 0, last = 0;               // time of the events (0: some have none)
    u16 best[CatalogHeader::SCORES] = {};  // highest score + 1 per classifier (names); 0: the segment has none
};
static_assert(sizeof(Facts) == 64, "catalog");

struct Pieces {
    static constexpr u64 SHORT = 8, LONG = 12, RUN = 4;
    static u8 fold(u8 c) { return c >= 'A' && c <= 'Z' ? c | 32 : c; }
    static u64 mix(u64 x) {
        x ^= x >> 33;
        x *= 0xFF51AFD7ED558CCDULL;
        x ^= x >> 33;
        x *= 0xC4CEB9FE1A85EC53ULL;
        return x ^ (x >> 33);
    }
    // The pieces of p[0, m), a stretch of text without the separators of events: a(hash) for those of 8 bytes, b(hash)
    // for the chosen ones of 12. plain: only pieces and runs that are all ASCII, for a search that ignores case (which
    // other bytes count as letters there is not ours to say)
    template <class A, class B> static void of(const u8* p, u64 m, bool plain, A a, B b) {
        u64 v = 0, high = 0, last = ~0ULL;
        u64 before[4] = {}, high_before[4] = {}, ring[RUN], bad[RUN];
        for (u64 i = 0; i < m; i++) {
            const u64 v4 = before[i & 3], h4 = high_before[i & 3];  // the 8 bytes that ended 4 bytes ago
            v = v << 8 | fold(p[i]);
            high = high << 8 | (p[i] >= 128);
            before[i & 3] = v;
            high_before[i & 3] = high;
            if (i + 1 < SHORT)
                continue;
            if (!plain || !high)
                a(mix(v));
            if (i + 1 < LONG)
                continue;
            const u64 j = i + 1 - LONG;
            ring[j % RUN] = mix(v ^ mix(v4 + 0x9E3779B97F4A7C15ULL));
            bad[j % RUN] = high | h4;
            if (j + 1 < RUN)
                continue;
            u64 best = 0, other = 0;
            for (u64 k = 1; k < RUN; k++)
                if (ring[k] < ring[best])
                    best = k;
            if (ring[best] == last)
                continue;
            last = ring[best];
            for (u64 k = 0; plain && k < RUN; k++)
                other |= bad[k];
            if (!other)
                b(mix(~last));  // the lowest hashes are all small: mixed again, they are spread evenly
        }
    }
};

// Keys: values of fields and what else a segment has
struct Key {
    static constexpr int ROWS = 12;
    static u64 hash(const std::string& s, u64 seed) {
        u64 h = Pieces::mix(s.size() + (seed << 32) + 1);
        for (size_t i = 0; i < s.size(); i += 8) {
            u64 x = 0;
            memcpy(&x, s.data() + i, std::min<size_t>(8, s.size() - i));
            h = Pieces::mix(h ^ x) * 0x9E3779B97F4A7C15ULL + 1;
        }
        return h;
    }
    static u64 value(const std::string& field, const std::string& v) { return hash(v, hash(field, 1)); }
    static u64 hour(u64 t) { return Pieces::mix(t / 3600 + (2ULL << 40)); }
    static u64 day(u64 t) { return Pieces::mix(t / 86400 + (3ULL << 40)); }
    // the best score of the events with a value: it has the levels up to there
    static constexpr int LEVELS = 9;
    static int level(int i) {
        static const int L[LEVELS] = {64, 128, 192, 224, 240, 248, 252, 254, 255};
        return L[i];
    }
    static u64 scored(u64 value, const std::string& classifier, int i) {
        return Pieces::mix(value ^ hash(classifier, 4 + i));
    }
    static u64 levels(const std::string& field) { return hash(field, 3); }  // its values have levels
    static u64 row(u64 key, int i) { return Pieces::mix(key + (u64)i * 0x9E3779B97F4A7C15ULL); }
};

// One file: the bits of some segments that follow each other
struct Catalog {
    Region file;
    const CatalogHeader* h = nullptr;
    const Facts* facts = nullptr;
    std::vector<std::string> fields, scores;  // the names of the fields that a segment has; of the classifiers in best
    size_t words = 0;                         // per row, for the bits of all segments
    std::string path;

    // false: no file, or not one of this kind
    bool open(const std::string& p, bool ram) {
        if (access(p.c_str(), F_OK) != 0)
            return false;
        path = p;
        file.open_file(p, ram);
        const CatalogHeader* x = (const CatalogHeader*)file.p;
        if (file.n < sizeof *x || x->magic != CatalogHeader::MAGIC || file.n != x->text + x->text_rows / 8 * x->width ||
            x->names + x->names_bytes > x->keys)
            return false;
        h = x;
        facts = (const Facts*)(x + 1);
        words = (h->width + 63) / 64;
        std::vector<std::string>* to = &scores;
        for (const char *a = (const char*)file.p + h->names, *e = a + h->names_bytes; a < e; a += strlen(a) + 1)
            if (*a)
                to->push_back(a);
            else
                to = &fields;  // an empty name parts the two lists
        return true;
    }
    int kind(const std::string& name) const {  // 0: no segment has this field, 1: a field, 2: a classifier
        const auto in = [&](const std::vector<std::string>& v) {
            return std::find(v.begin(), v.end(), name) != v.end();
        };
        return in(scores) ? 2 : in(fields);
    }
    const u8* at(bool text, u64 x) const {
        const u64 r = x & ((text ? h->text_rows : h->key_rows) - 1);
        return file.p + (text ? h->text : h->keys) + r * h->width / 8;
    }
    void fetch(bool text, u64 x) const {
        const u8* p = at(text, x);
        for (u64 i = 0; i < std::max<u64>(1, words * 8); i += 64)
            hint(p + i);
    }
    // and: keeps in o[0, words) the segments that have the row
    void keep(bool text, u64 x, u64* o) const {
        const u8* p = at(text, x);
        if (h->width == 1) {
            o[0] &= *p >> (x & 7) & 1;
            return;
        }
        const u64* w = (const u64*)p;
        for (size_t i = 0; i < words; i++)
            o[i] &= w[i];
    }
};

// The strings of a query as rows of the text table, hashed once for all segments
struct Sieved {
    struct Str {
        u32 from, to;  // its hashes in h
    };
    typedef std::vector<Str> Clause;
    static constexpr size_t MOST = 8;  // pieces asked per string and length of piece
    std::vector<u64> h;
    std::vector<Clause> clauses;  // the query needs every clause: one of its strings
    std::vector<Clause> ways;     // of an expression; it needs one of them: all its strings
    std::vector<u64> fuzzy;       // of a string with typos: at most `spare` of these may be missing
    int spare = 0;
    bool empty() const { return clauses.empty() && fuzzy.empty() && ways.empty(); }
    bool string(const std::string& x, bool plain, Clause& c) {
        const u32 a = (u32)h.size();
        thread_local std::vector<u64> longer;
        longer.clear();
        Pieces::of((const u8*)x.data(), x.size(), plain, [&](u64 y) { h.push_back(y); },
                   [&](u64 y) { longer.push_back(y); });
        few(h, a);
        few(longer, 0);
        h.insert(h.end(), longer.begin(), longer.end());
        if (h.size() == a)
            return false;
        c.push_back({a, (u32)h.size()});
        return true;
    }
    // A clause with a string too short for the pieces refuses nothing and is left out
    void add(const Strs& any, bool plain) {
        Clause c;
        const size_t was = h.size();
        for (auto& x : any)
            if (!string(x, plain, c)) {
                h.resize(was);
                return;
            }
        if (!c.empty())
            clauses.push_back(std::move(c));
    }
    // A string with up to `typos` bytes added, dropped or replaced: cut into stretches of 8 bytes, all but `typos` of
    // them are in the text as they are
    void add_typos(const std::string& x, int typos) {
        if (typos < 0 || x.size() / Pieces::SHORT <= (u64)typos)
            return;
        for (u64 a = 0; a + Pieces::SHORT <= x.size(); a += Pieces::SHORT)
            Pieces::of((const u8*)x.data() + a, Pieces::SHORT, false, [&](u64 y) { fuzzy.push_back(y); }, [](u64) {});
        spare = typos;
    }
    // An expression: every match holds all strings of one of the ways (they are given with A-Z as a-z). A way without
    // a string that is long enough: nothing can be refused
    void add_ways(const std::vector<Strs>& all) {
        const size_t was = h.size();
        std::vector<Clause> v;
        for (auto& strs : all) {
            Clause c;
            for (auto& x : strs)
                string(x, false, c);
            if (c.empty()) {
                h.resize(was);
                return;
            }
            v.push_back(std::move(c));
        }
        ways = std::move(v);
    }
    static void few(std::vector<u64>& h, size_t a) {  // at most MOST of those from h[a], spread over the string
        const size_t n = h.size() - a;
        if (n <= MOST)
            return;
        for (size_t k = 0; k < MOST; k++)
            h[a + k] = h[a + k * (n - 1) / (MOST - 1)];
        h.resize(a + MOST);
    }
    void fetch(const Catalog& c) const {
        for (u64 x : h)
            c.fetch(true, x);
        for (u64 x : fuzzy)
            c.fetch(true, x);
    }
    // keep() for the bits of one segment: can it hold a match? No early end within a string: the reads of its rows wait
    // together
    bool one(const Catalog& c) const {
        const auto has = [&](u64 x) {
            return *c.at(true, x) >> (x & 7) & 1;
        };
        const auto all = [&](const Str& x) {
            bool y = true;
            for (u32 i = x.from; i < x.to; i++)
                y &= has(h[i]);
            return y;
        };
        for (auto& clause : clauses)
            if (std::none_of(clause.begin(), clause.end(), all))
                return false;
        int lost = 0;
        for (u64 x : fuzzy)
            lost += !has(x);
        return lost <= spare && (ways.empty() || std::any_of(ways.begin(), ways.end(), [&](const Clause& way) {
                                     return std::all_of(way.begin(), way.end(), all);
                                 }));
    }
    // keeps in may[0, c.words) the segments of c that can hold a match
    void keep(const Catalog& c, u64* may) const {
        if (c.h->width == 1) {
            may[0] = may[0] & 1 && one(c);
            return;
        }
        const size_t W = c.words;
        thread_local std::vector<u64> buffer;
        buffer.assign((3 + (size_t)spare) * W, 0);
        u64 *one = buffer.data(), *any = one + W, *left = any + W;
        const auto all = [&](const Str& x) {
            for (u32 i = x.from; i < x.to; i++)
                c.keep(true, h[i], one);
        };
        for (auto& clause : clauses) {
            std::fill(any, any + W, 0);
            for (auto& x : clause) {
                std::copy(may, may + W, one);
                all(x);
                for (size_t i = 0; i < W; i++)
                    any[i] |= one[i];
            }
            std::copy(any, any + W, may);
        }
        if (!ways.empty()) {
            std::fill(any, any + W, 0);
            for (auto& way : ways) {
                std::copy(may, may + W, one);
                for (auto& x : way)
                    all(x);
                for (size_t i = 0; i < W; i++)
                    any[i] |= one[i];
            }
            std::copy(any, any + W, may);
        }
        if (fuzzy.empty())
            return;
        // left[j]: the segments that miss at most j of the stretches so far
        for (int j = 0; j <= spare; j++)
            std::copy(may, may + W, left + j * W);
        for (u64 x : fuzzy) {
            std::fill(one, one + W, ~0ULL);
            c.keep(true, x, one);
            for (int j = spare; j >= 0; j--)
                for (size_t i = 0; i < W; i++)
                    left[j * W + i] = (left[j * W + i] & one[i]) | (j ? left[(j - 1) * W + i] : 0);
        }
        std::copy(left + spare * W, left + (spare + 1) * W, may);
    }
};

// The filter of a query for the segments of a catalog. What the catalog does not know (Not, the length of events, a
// field that no segment has) refuses nothing
struct Where {
    enum K { ALL, AND, OR, VALUE, TIME, SCORE } k = ALL;
    std::vector<Where> sub;
    std::vector<u64> values;  // keys, one of which the segment must have
    std::string field;
    u64 lo = 0, hi = ~0ULL;
    static constexpr u64 HOURS = 24, DAYS = 31;  // a longer time is only compared with the first and last event

    static void has(const Catalog& c, u64 key, u64* o) {
        for (int i = 0; i < Key::ROWS; i++)
            c.keep(false, Key::row(key, i), o);
    }
    static void fetch(const Catalog& c, u64 key) {
        for (int i = 0; i < Key::ROWS; i++)
            c.fetch(false, Key::row(key, i));
    }
    // one of the keys, among the segments in may
    static void one_of(const Catalog& c, const std::vector<u64>& keys, u64* may) {
        const size_t W = c.words;
        std::vector<u64> any(W, 0), one(W);
        for (u64 x : keys)
            fetch(c, x);
        for (u64 x : keys) {
            std::copy(may, may + W, one.begin());
            has(c, x, one.data());
            for (size_t i = 0; i < W; i++)
                any[i] |= one[i];
        }
        std::copy(any.begin(), any.end(), may);
    }
    template <class F> static void only(const Catalog& c, u64* may, F f) {  // the segments for which f says so
        for (size_t i = 0; i < c.words; i++)
            for (u64 x = may[i]; x; x &= x - 1)
                if (!f(c.facts[64 * i + __builtin_ctzll(x)]))
                    may[i] &= ~(x & -x);
    }
    void keep(const Catalog& c, u64* may) const {
        if (k == AND)
            for (auto& s : sub)
                s.keep(c, may);
        if (k == OR) {
            std::vector<u64> any(c.words, 0), one(c.words);
            for (auto& s : sub) {
                std::copy(may, may + c.words, one.begin());
                s.keep(c, one.data());
                for (size_t i = 0; i < c.words; i++)
                    any[i] |= one[i];
            }
            std::copy(any.begin(), any.end(), may);
        }
        if (k == VALUE)
            one_of(c, values, may);
        if (k == SCORE) {
            const size_t j = std::find(c.scores.begin(), c.scores.end(), field) - c.scores.begin();
            only(c, may, [&](const Facts& f) { return j < c.scores.size() && lo <= hi && f.best[j] > lo; });
        }
        if (k == TIME) {
            only(c, may, [&](const Facts& f) { return lo <= hi && f.first <= hi && f.last >= lo; });
            std::vector<u64> keys;
            if (lo && lo <= hi && hi / 3600 - lo / 3600 < HOURS)
                for (u64 t = lo / 3600; t <= hi / 3600; t++)
                    keys.push_back(Key::hour(t * 3600));
            else if (lo && lo <= hi && hi / 86400 - lo / 86400 < DAYS)
                for (u64 t = lo / 86400; t <= hi / 86400; t++)
                    keys.push_back(Key::day(t * 86400));
            if (!keys.empty())
                one_of(c, keys, may);
        }
    }
    // no event of segment i that passes has more than top[i] in the number field `rank`
    void lower(const Catalog& c, const std::string& rank, const u64* may, std::vector<u64>& top) const {
        if (k == AND)
            for (auto& s : sub)
                s.lower(c, rank, may, top);
        if (k == TIME && rank == "time")
            for (auto& x : top)
                x = std::min(x, hi);
        if (k != VALUE || std::find(c.scores.begin(), c.scores.end(), rank) == c.scores.end())
            return;
        const auto most = [](int l) {
            return l + 1 < Key::LEVELS ? Key::level(l + 1) - 1 : 255;
        };
        if (c.h->width == 1) {  // the same for the bits of one segment
            const auto has = [&](u64 key) {
                bool y = true;
                for (int i = 0; y && i < Key::ROWS; i++) {
                    const u64 x = Key::row(key, i);
                    y = *c.at(false, x) >> (x & 7) & 1;
                }
                return y;
            };
            if (!has(Key::levels(field)))
                return;
            int l = Key::LEVELS;
            while (l-- > 0 &&
                   std::none_of(values.begin(), values.end(), [&](u64 v) { return has(Key::scored(v, rank, l)); })) {
            }
            top[0] = std::min<u64>(top[0], most(l));
            return;
        }
        std::vector<u64> left(may, may + c.words), one(c.words), keys;  // left: those without a higher level so far
        has(c, Key::levels(field), left.data());
        for (int l = Key::LEVELS; l-- > 0;) {
            keys.clear();
            for (u64 v : values)
                keys.push_back(Key::scored(v, rank, l));
            one = left;
            one_of(c, keys, one.data());
            u64 more = 0;
            for (size_t i = 0; i < c.words; i++) {
                for (u64 x = one[i]; x; x &= x - 1) {
                    u64& t = top[64 * i + __builtin_ctzll(x)];
                    t = std::min<u64>(t, most(l));
                }
                more |= left[i] &= ~one[i];
            }
            if (!more)
                return;
        }
        for (size_t i = 0; i < c.words; i++)
            for (u64 x = left[i]; x; x &= x - 1) {
                u64& t = top[64 * i + __builtin_ctzll(x)];
                t = std::min<u64>(t, most(-1));
            }
    }
    // the highest value of a number field in every segment, as far as known
    static void tops(const Catalog& c, const std::string& rank, std::vector<u64>& top) {
        const size_t j = std::find(c.scores.begin(), c.scores.end(), rank) - c.scores.begin();
        for (size_t i = 0; i < c.h->segments; i++)
            if (j < c.scores.size())
                top[i] = std::max<u64>(c.facts[i].best[j], 1) - 1;
            else if (rank == "time")
                top[i] = c.facts[i].last;
    }
};

}  // namespace ilogs_search
