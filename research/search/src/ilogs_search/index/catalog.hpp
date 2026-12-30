// Which segments a query has to ask. route.bin (ilogs_route) says for one segment, ilogs_catalog puts those of many
// into one file, so that one read answers for all of them. They answer "no" or "maybe", never a wrong "no".
//
// Two tables of rows, with a column of bits per segment; a row belongs to a hash. All segments share the hashes.
//   text: the pieces of the events, A-Z as a-z (one file serves searches that ignore case): every 8 bytes that follow
//         each other, and of every 4 runs of 12 bytes in a row the one with the lowest hash. A string can only be in
//         the segments that have all its pieces. Half of the bits are set: a string has many pieces, and more bits for
//         each would hardly refuse more (what fails is a string whose pieces are all there, but not together).
//         Also every 2 to 5 bytes, for short strings, expressions and strings with typos: there are few different
//         ones, so they get more bits each. And for some fields (Key::paired) the pieces of the events with a value, as
//         long as these are a small part of the text: they refuse a string that only occurs in other events.
//   keys: ROWS rows for every value of a field, for the hours and days with events, and for the highest score of each
//         classifier among the events with a value (levels).
// And per segment: its first and last time and highest scores (Facts).
//
// Layout: CatalogHeader, Facts per segment, the names of the fields; at `keys` and `text` the rows of the tables,
// `width` bits each: 1 for one segment, else a power of two from 64. A table has 2^k rows, and a hash names one by its
// low bits: so the table of a segment with fewer rows is repeated when it is put together with larger ones.
#pragma once
#include "core/files.hpp"
#include "core/switches.hpp"
#include <map>
#include <memory>

namespace ilogs_search {

struct CatalogHeader {
    static constexpr u64 MAGIC = 0x3247544143534C49ULL;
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
    static constexpr int SMALL = 2, SMALLS = 4, BITS[SMALLS] = {4, 4, 4, 3};  // 2 to 5 bytes, bits for each
    static u8 fold(u8 c) { return c >= 'A' && c <= 'Z' ? c | 32 : c; }
    static u64 mix(u64 x) {
        x ^= x >> 33;
        x *= 0xFF51AFD7ED558CCDULL;
        x ^= x >> 33;
        x *= 0xC4CEB9FE1A85EC53ULL;
        return x ^ (x >> 33);
    }
    // the n < 8 bytes at the low end of v
    static u64 small(u64 v, int n) { return mix((v & ((1ULL << 8 * n) - 1)) + (u64)n * 0x9E3779B97F4A7C15ULL); }
    // All other rows of a piece are among the 512 around its first: in one segment they are one read of the memory
    static u64 more(u64 h, int bit) { return bit ? (h & ~511ULL) | (h >> (28 + 9 * bit) & 511) : h; }
    // a piece of an event with this value (Key::value)
    static u64 with(u64 h, u64 value) { return (h & ~511ULL) | (mix(h ^ value) & 511); }
    static bool paired(int n) { return n == 5 || n == 8; }  // the lengths that are kept with a value too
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
    static u64 hash(std::string_view s, u64 seed) {
        u64 h = Pieces::mix(s.size() + (seed << 32) + 1);
        for (size_t i = 0; i < s.size(); i += 8) {
            u64 x = 0;
            memcpy(&x, s.data() + i, std::min<size_t>(8, s.size() - i));
            h = Pieces::mix(h ^ x) * 0x9E3779B97F4A7C15ULL + 1;
        }
        return h;
    }
    static u64 value(const std::string& field, std::string_view v) { return hash(v, hash(field, 1)); }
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
    // Fields whose values have pieces of their own. Not with too many events: the value is named as left_out then
    static bool paired(const std::string& field) { return field == "tool" || field == "error" || field == "role"; }
    static u64 left_out(u64 value) { return Pieces::mix(value + 5); }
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
    const u8* text = nullptr;                 // the text table of a file with one segment (kept here: the header is
    u64 last_row = 0;                         // on another page), and its rows less one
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
        text = h->width == 1 ? file.p + h->text : nullptr;
        last_row = h->text_rows - 1;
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
    // the byte with the bit of the row, where the file has one segment
    const u8* single(u64 x) const { return text + ((x & last_row) >> 3); }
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
        u32 from, to;  // its rows
    };
    struct Row {
        u64 h;
        int value;  // -1, or a piece of the events with values[value]
    };
    typedef std::vector<Str> Clause;
    static constexpr size_t MOST = 8;  // pieces of 8 and of 12 bytes asked per string
    std::vector<u64> values;           // that every event of the answer has, of the fields Key::paired. Given first
    std::vector<Row> rows;
    std::vector<Clause> clauses;  // the query needs every clause: one of its strings
    std::vector<Clause> ways;     // of an expression; it needs one of them: all its strings
    std::string fuzzy;            // with a-z for A-Z
    std::vector<u64> whole;       // the rows of its pieces as they are, in the order in which Near reads them
    int typos = 0;
    bool never = false;  // no event of any segment matches
    bool empty() const { return !never && clauses.empty() && fuzzy.empty() && ways.empty(); }
    bool string(const std::string& x, bool plain, Clause& c) {
        const u32 a = (u32)rows.size();
        thread_local std::vector<u64> h;
        const auto put = [&](int n, size_t most) {  // so many pieces of n bytes, spread over the string
            const size_t all = h.size(), m = std::min(all, most);
            const int bits = n < (int)Pieces::SHORT ? Pieces::BITS[n - Pieces::SMALL] : 1;
            for (size_t k = 0; k < m; k++) {
                const u64 y = h[all <= most ? k : k * (all - 1) / (most - 1)];
                for (int b = 0; b < bits; b++)
                    rows.push_back({Pieces::more(y, b), -1});
                for (size_t v = 0; Pieces::paired(n) && v < values.size(); v++)
                    rows.push_back({Pieces::with(y, values[v]), (int)v});
            }
        };
        thread_local std::vector<u64> longer;
        h.clear();
        longer.clear();
        Pieces::of((const u8*)x.data(), x.size(), plain, [&](u64 y) { h.push_back(y); },
                   [&](u64 y) { longer.push_back(y); });
        put(Pieces::SHORT, MOST);
        h.swap(longer);
        put(Pieces::LONG, MOST);
        if (x.size() < Pieces::LONG && x.size() >= (size_t)Pieces::SMALL) {  // a longer one has enough of 8 bytes
            // the longest that fit; the next shorter ones too when there are few bits else
            const int most = std::min<int>(x.size(), Pieces::SMALL + Pieces::SMALLS - 1);
            for (int n = most; n >= Pieces::SMALL && n >= most - (x.size() < Pieces::SHORT); n--) {
                u64 v = 0;
                int ascii = 0;
                h.clear();
                for (size_t i = 0; i < x.size(); i++) {
                    v = v << 8 | Pieces::fold((u8)x[i]);
                    ascii = (u8)x[i] < 128 ? ascii + 1 : 0;
                    if (i + 1 >= (size_t)n && (!plain || ascii >= n))
                        h.push_back(Pieces::small(v, n));
                }
                put(n, 3);
            }
        }
        if (rows.size() == a)
            return false;
        c.push_back({a, (u32)rows.size()});
        return true;
    }
    // A clause with a string too short for the pieces refuses nothing and is left out
    void add(const Strs& any, bool plain) {
        Clause c;
        const size_t was = rows.size();
        for (auto& x : any)
            if (!string(x, plain, c)) {
                rows.resize(was);
                return;
            }
        if (!c.empty())
            clauses.push_back(std::move(c));
    }
    // A string with up to n bytes added, dropped or replaced
    void add_typos(const std::string& x, int n) {
        if (n < 0 || x.size() > 64 || x.size() < (size_t)Pieces::SMALL)
            return;
        fuzzy = x;
        for (char& c : fuzzy)
            c = (char)Pieces::fold((u8)c);
        typos = n;
        u64 v = 0;
        for (size_t e = 1; e <= x.size(); e++) {
            v = v << 8 | (u8)fuzzy[e - 1];
            for (int l : Near::LENGTHS)
                for (int b = 0; e >= (size_t)l && b < Near::bits(l); b++)
                    whole.push_back(Pieces::more(Near::hash(v, l), b));
        }
    }
    // An expression: every match holds all strings of one of the ways (they are given with A-Z as a-z). A way without
    // a string that is long enough: nothing can be refused. No way at all: it never matches
    void add_ways(const std::vector<Strs>& all) {
        const size_t was = rows.size();
        never |= all.empty();
        std::vector<Clause> v;
        for (auto& strs : all) {
            Clause c;
            for (auto& x : strs)
                string(x, false, c);
            if (c.empty()) {
                rows.resize(was);
                return;
            }
            v.push_back(std::move(c));
        }
        ways = std::move(v);
    }
    // one string and nothing else
    bool plain() const {
        return clauses.size() == 1 && clauses[0].size() == 1 && ways.empty() && fuzzy.empty() && values.empty() &&
               !never;
    }
    void fetch(const Catalog& c) const {
        for (auto& x : rows)
            c.fetch(true, x.h);
        for (u64 x : whole)
            c.fetch(true, x);
    }
    // in free[c.words * v ..]: the segments whose pieces of events with values[v] were left out
    void left_out(const Catalog& c, std::vector<u64>& free) const {
        free.assign(values.size() * c.words, ~0ULL);
        for (size_t v = 0; v < values.size(); v++)
            for (u64 i = 0, some = 1; some && i < Key::ROWS; i++) {
                u64* const f = &free[v * c.words];
                c.keep(false, Key::row(Key::left_out(values[v]), (int)i), f);
                some = 0;
                for (size_t w = 0; w < c.words; w++)
                    some |= f[w];
            }
    }
    // keep() for the bits of one segment, without typos: can it hold a match? No early end within a string: the reads
    // of its rows wait together
    bool one(const Catalog& c, const std::vector<u64>& free) const {
        const auto all = [&](const Str& x) {
            bool y = true;
            for (u32 i = x.from; i < x.to; i++)
                y &= (*c.at(true, rows[i].h) >> (rows[i].h & 7) & 1) || (rows[i].value >= 0 && free[rows[i].value] & 1);
            return y;
        };
        for (auto& clause : clauses)
            if (std::none_of(clause.begin(), clause.end(), all))
                return false;
        return ways.empty() || std::any_of(ways.begin(), ways.end(),
                                           [&](const Clause& way) { return std::all_of(way.begin(), way.end(), all); });
    }
    // keeps in may[0, c.words) the segments of c that can hold a match
    void keep(const Catalog& c, u64* may) const {
        const size_t W = c.words;
        if (never) {
            std::fill(may, may + W, 0);
            return;
        }
        thread_local std::vector<u64> buffer, free;
        left_out(c, free);
        if (c.h->width == 1) {
            may[0] = may[0] & 1 && one(c, free);
            if (may[0] && !fuzzy.empty())
                Near(c, *this, may).run();
            return;
        }
        buffer.resize(3 * W);
        u64 *one = buffer.data(), *any = one + W, *row = any + W;
        const auto all = [&](const Str& x) {
            for (u32 i = x.from; i < x.to; i++) {
                if (rows[i].value < 0) {
                    c.keep(true, rows[i].h, one);
                    continue;
                }
                std::copy(one, one + W, row);
                c.keep(true, rows[i].h, row);
                const u64* const f = &free[rows[i].value * W];
                for (size_t w = 0; w < W; w++)
                    one[w] &= row[w] | f[w];
            }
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
        if (!fuzzy.empty())
            Near(c, *this, may).run();
    }
    // A string with typos: every string that it can stand for is written byte by byte, together with the segments that
    // have all pieces of what is written so far. That ends early: after a wrong byte hardly a segment is left. No piece
    // of these strings is unknown, so this refuses about as much as for a string without typos
    struct Near {
        static constexpr int LENGTHS[] = {3, 4, 5, 8};
        static constexpr int KINDS = 4;
        // The rows to read: 20,000 are mostly enough for one typo, some millions for two. Many segments are worth them,
        // as each that is asked costs time. When they are used up, and at once for few segments, those are left that
        // have the pieces between the typos
        static u64 rows(u64 segments, int typos) {
            const u64 few = switches().small ? 0 : typos < 2 ? 64 : 512;
            return segments < few ? 0 : 32768 + std::min<u64>(segments * segments, 1 << 22);
        }
        const u64 most;
        const Catalog& c;
        const Sieved& s;
        const std::string& x;
        const int m, k;
        const size_t W;
        u64* const may;
        std::vector<u64> found, rest, level;  // rest: see left()
        std::vector<u64> known, segments;     // see three()
        u64 steps = 0;
        Near(const Catalog& c, const Sieved& s, u64* may)
            : most(rows(c.h->segments, s.typos)), c(c), s(s), x(s.fuzzy), m((int)x.size()), k(std::min(s.typos, m)),
              W(c.words), may(may), found(W, 0) {}
        // the segments that have all pieces of the rest of the string, x[p, m), with at most j typos in it
        u64* left(int j, int p) { return &rest[((size_t)j * (m + 1) + p) * W]; }
        // the piece of the last n bytes of v, and its bits
        static u64 hash(u64 v, int n) { return n < 8 ? Pieces::small(v, n) : Pieces::mix(v); }
        static int bits(int n) { return n < 8 ? Pieces::BITS[n - Pieces::SMALL] : 1; }
        // keeps in o the segments that have it; false: none
        bool piece(u64 v, int n, u64* o) {
            const u64 h = hash(v, n);
            for (int b = 0; b < bits(n); b++) {
                c.keep(true, Pieces::more(h, b), o);
                steps++;
                u64 some = 0;
                for (size_t i = 0; i < W; i++)
                    some |= o[i];
                if (!some)
                    return false;
            }
            return true;
        }
        // piece() for 3 bytes, which come again and again: the segments that have them are kept
        bool three(u64 v, u64* o) {
            constexpr size_t KEPT = 1 << 12;
            if (known.empty()) {
                known.assign(KEPT, ~0ULL);
                segments.resize(KEPT * W);
            }
            v &= 0xFFFFFF;
            const size_t at = v * 0x9E3779B97F4A7C15ULL >> 52;
            u64* const k = &segments[at * W];
            if (known[at] != v) {
                std::fill(k, k + W, ~0ULL);
                piece(v, 3, k);
                known[at] = v;
            }
            u64 some = 0;
            for (size_t i = 0; i < W; i++)
                some |= o[i] &= k[i];
            return some != 0;
        }
        void run() {
            if (!most && x.size() / Pieces::SHORT <= (size_t)k)
                return;  // little is refused then, and a search in few segments takes hardly longer
            rest.assign((size_t)(k + 1) * (m + 1) * W, 0);
            thread_local std::vector<u64> end, all;
            end.assign((size_t)(m + 1) * KINDS * W, ~0ULL);
            all.resize(W);  // the segments with the piece that ends there
            const u64* row = s.whole.data();
            for (int e = 1; e <= m; e++)
                for (int n = 0; n < KINDS; n++)
                    for (int b = 0; e >= LENGTHS[n] && b < bits(LENGTHS[n]); b++)
                        c.keep(true, *row++, &end[(e * KINDS + n) * W]);
            for (int j = 0; j <= k; j++)
                for (int p = m; p >= 0; p--) {
                    u64* const o = left(j, p);
                    std::copy(may, may + W, all.begin());
                    for (int e = p; e <= m; e++) {  // no typo in x[p, e), then one
                        for (int n = 0; n < KINDS; n++)
                            for (size_t i = 0; e - p >= LENGTHS[n] && i < W; i++)
                                all[i] &= end[(e * KINDS + n) * W + i];
                        for (size_t i = 0; i < W; i++)
                            o[i] |= all[i] & (e == m ? ~0ULL : !j ? 0 : left(j - 1, e)[i] | left(j - 1, e + 1)[i]);
                    }
                }
            if (!most) {
                std::copy(left(k, 0), left(k, 0) + W, may);
                return;
            }
            level.resize((size_t)(m + 2 * k + 2) * W);
            std::copy(may, may + W, level.begin());
            next(0, k, 0, 0);
            for (size_t i = 0; i < W; i++)
                may[i] &= steps < most ? found[i] : left(k, 0)[i];
        }
        // n bytes are written, v ends with them; the segments that have their pieces are level[n]. To come: x[p, m)
        // with at most j typos
        void next(int p, int j, u64 v, int n) {
            u64* const o = &level[n * W];
            const auto some = [&](const u64* a) {
                u64 y = 0;
                for (size_t i = 0; i < W; i++)
                    y |= o[i] & a[i] & ~found[i];
                return y != 0;
            };
            if (++steps >= most || !some(left(j, p)))
                return;
            if (p == m) {
                for (size_t i = 0; i < W; i++)
                    found[i] |= o[i];
                return;
            }
            // one more byte, for the segments that have the rest a (or z) too
            const auto write = [&](u8 b, const u64* a, const u64* z) {
                u64* const y = o + W;
                u64 any = 0;
                for (size_t i = 0; i < W; i++)
                    any |= y[i] = o[i] & (a[i] | z[i]) & ~found[i];
                for (int l : LENGTHS)
                    if (any && n + 1 >= l && !(l == 3 ? three(v << 8 | b, y) : piece(v << 8 | b, l, y)))
                        return false;
                return any != 0;
            };
            if (write((u8)x[p], left(j, p + 1), left(j, p + 1)))
                next(p + 1, j, v << 8 | (u8)x[p], n + 1);
            if (!j)
                return;
            next(p + 1, j - 1, v, n);  // x[p] is not in the text
            if (!n)
                return;  // another byte at the start: the text holds the rest too
            for (int b = 0; b < 256; b++) {
                if ((b >= 'A' && b <= 'Z') || b == (u8)x[p])
                    continue;
                if (!write((u8)b, left(j - 1, p + 1), left(j - 1, p)))
                    continue;
                next(p + 1, j - 1, v << 8 | b, n + 1);  // in place of x[p]
                next(p, j - 1, v << 8 | b, n + 1);      // before x[p]
            }
        }
    };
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
    // adds the values that every event has that passes, of the fields whose values have pieces of their own
    void needed(std::vector<u64>& o) const {
        if (k == VALUE && values.size() == 1 && Key::paired(field))
            o.push_back(values[0]);
        for (auto& s : sub)
            if (k == AND)
                s.needed(o);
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
