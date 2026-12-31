// Ranking by words (included by query.hpp)
#pragma once
#include <string>
#include "index/words.hpp"
#include "query/runner.hpp"
namespace ilogs_search {
// ---- ranking by words (BM25, words.hpp). score = sum over the words of weight * idf * factor / 255. Words and pairs
// of words in 2 or more events have their events stored; those of any other string come from the rows of the text
// index. The highest possible score of 4096 events (a zone) is the sum of the words' largest factors there. Zones are
// scored from the highest one on, until none can bring an event into the best k: equal scores go to the newer event, so
// a zone whose highest score only equals the k-th best has to be newer too. The zones of all segments are one pool
// (best_of_all): a segment whose zones all stay below the k-th best is never scored.
struct Word {
    std::string text;
    bool phrase = false, absent = false;
    double weight = 1, idf = 0;
    const WdWord* w = nullptr;
    const u8* few = nullptr;
    std::vector<u32> doc;
    std::vector<u8> fac, tf;
    u64 df = 0;
};  // phrase: exact string, as typed; absent: known not to be in this segment. w, few: stored list, frequent or rare;
    // doc, fac: the list read or located; tf, if not empty: how often the event has it (0: more than 255 times), then
    // fac is that of an event without length, never below the event's own, see fac_of
// The best k events so far, of all segments; events count from the first one of the first segment
struct Leaders {
    typedef std::pair<double, u64> Scored;  // score, event
    const size_t k;
    std::vector<Scored> best;  // a heap, the worst first
    std::mutex mu;
    // bar: k-th best score; last: its event, written before bar and read after it, so never too new for the bar that
    // was read
    alignas(64) std::atomic<double> bar{-1};
    std::atomic<u64> last{0};
    alignas(64) std::atomic<u64> did{0};  // zones scored
    // floor: only higher scores count; until there are k of them no event of a score like the bar's is new enough
    explicit Leaders(size_t k, double floor = -1) : k(k), bar(floor), last(~0ULL) {}
};
struct Ranker {
    const Runner& R;
    const Shard& s;
    const Words& W;
    std::vector<Word> w;
    const u64 N;
    const int T;
    std::string plan;
    double mean;
    Ranker(const Runner& R, const Words& W, std::vector<Word> words)
        : R(R), s(R.s), W(W), w(std::move(words)), N(R.n), T(R.q.T) {
        mean = W.h && W.h->mean > 0 ? W.h->mean : (double)s.h.n / std::max<u64>(1, N);
        for (auto& x : w)
            list(x);
    }
    static bool all_rows() {
        return switches().rank_rows;
    }  // tests: words that are not stored always from ranges of rows, sorted by parts
    // Asks for the memory that find and find_rare read for these words (in lower case) and pairs in every segment, so
    // that the segments do not wait for it one after the other
    // use: only these segments; none: all
    static void read_ahead(const std::vector<std::shared_ptr<Words>>& all, const std::vector<std::string>& words,
                           const std::vector<size_t>& use = {}) {
        std::vector<u64> hash;
        for (auto& x : words)
            hash.push_back(whash((const u8*)x.data(), (u32)x.size()));
        for (int step = 0; step < 3; step++)
            for (size_t i = 0; i < (use.empty() ? all.size() : use.size()); i++)
                for (u64 h : hash)
                    all[use.empty() ? i : use[i]]->ahead(h, step);
    }
    static void lower(std::string& t) {
        for (char& c : t)
            if (c >= 'A' && c <= 'Z')
                c |= 32;
    }
    // whether words.bin has a string, if any event has it; a word in lower case
    static bool stored(const std::string& t, bool phrase) {
        return phrase ? is_pair(t) : t.size() >= 2 && t.size() <= 64 && std::all_of(t.begin(), t.end(), [](char c) {
                                         return wchar((u8)c);
                                     });
    }
    void list(Word& x) const {
        if (!x.phrase)
            lower(x.text);
        const std::string& t = x.text;
        const bool kept = W.h && stored(t, x.phrase);
        if (kept) {
            if ((x.w = W.find(t))) {
                x.df = x.w->df;
                return;
            }
            if ((x.few = W.find_rare(t))) {
                x.df = *x.few;
                return;
            }
            if (x.absent)
                return;
            std::vector<u64> d;
            W.find_one(t, d);
            if (one(x, d) || !x.phrase)
                return;
        } else if (x.absent)
            return;  // a word in no list is nowhere
        Strs forms;
        if (x.phrase)
            forms.push_back(x.text);
        else if (!case_forms(x.text, forms))
            return tally_by_reading(x);  // too many spellings to follow each
        const int way = switches().rank_read;
        const bool readable = way && !x.text.empty() && x.text.find_first_of("\xff\xfa") == std::string::npos;
        const double read_s = s.h.n * (g_on_disk ? cost::RANK_READ_DISK_S : cost::RANK_READ_BYTE_S);
        const double row_s = s.row_events ? cost::RANK_ROW_S : cost::RANK_WALK_ROW_S;
        std::vector<Shard::Span> v;
        std::vector<u32> d;  // every spelling that occurs
        for (auto& f : forms) {
            u64 lo, hi;
            if (f.empty() || !R.rows(f, lo, hi))
                continue;
            const bool L = !x.phrase || wchar(f[0]), E = !x.phrase || wchar(f.back());
            if (kept && hi - lo < MAXP)
                return;  // a pair in no list is nowhere, or in MAXP events or more
            if (!L && !E) {
                v.push_back({lo, hi});
                continue;
            }
            if (hi - lo > (all_rows() ? 0 : 128)) {
                whole(f, L, E, v);
                continue;
            }
            std::vector<u64> p;
            s.places((const u8*)f.data(), f.size(), lo, hi, p, 1);
            std::string t;
            for (u64 y : p) {
                t.clear();
                const u64 a = y > 8 ? y - 8 : 0, i = y - a;
                s.text.copy(a, i + f.size() + 6, t);
                const u8* z = (const u8*)t.data();
                const u8 c = i + f.size() < t.size() ? z[i + f.size()] : 0xFF;
                if ((L && !word_starts(z, i, t.size())) || (E && c != 0xFF && c != 0xFA && wchar(c)))
                    continue;
                d.push_back((u32)s.doc_of(y));
            }
        }
        double rows = d.size();
        for (auto& span : v)
            rows += span.second - span.first;
        if (readable && rows && (way > 0 || rows * row_s > read_s))
            return tally_by_reading(x);
        tally(x, v, d);
    }
    // A string in very many places: counted in the text of every event, whose time and memory do not grow with the
    // places. Not for strings with the bytes that separate events
    void tally_by_reading(Word& x) const {
        const bool L = !x.phrase || wchar(x.text[0]), E = !x.phrase || wchar(x.text.back());
        const Needle needle(x.text, s.h.C);
        const ShortFactors low = short_factors();
        const u64 zones = (N + WZ - 1) / WZ, m = x.text.size();
        std::vector<Got> got(zones);
        par(T, zones, [&](size_t z, int) {
            static thread_local Got g;  // room for a zone
            g.doc.resize(WZ);
            g.fac.resize(WZ);
            g.tf.resize(WZ);
            size_t k = 0;
            Runner::Th t;
            std::string lowered;
            for (u64 d = z * WZ; d < std::min<u64>(N, (z + 1) * WZ); d++) {
                u64 n;
                const u8 *p = R.text(d, n, t), *l = p;
                if (n < m)
                    continue;
                if (!x.phrase) {
                    lowered.resize(n);
                    for (u64 i = 0; i < n; i++)
                        lowered[i] = (char)(p[i] + ((u8)(p[i] - 'A') < 26 ? 32 : 0));
                    l = (const u8*)lowered.data();
                }
                u32 c = 0;
                needle.each(l, n, [&](size_t y) {
                    c += (!L || word_starts(p, y, n)) && (!E || y + m == n || p[y + m] == 0xFA || !wchar(p[y + m]));
                });
                if (c)
                    put_entry(low, (u32)d, c, &g.doc[k], &g.fac[k], &g.tf[k]), k++;
            }
            got[z].doc.assign(g.doc.begin(), g.doc.begin() + k);
            got[z].fac.assign(g.fac.begin(), g.fac.begin() + k);
            got[z].tf.assign(g.tf.begin(), g.tf.begin() + k);
        });
        x.df = 0;
        for (auto& g : got)
            x.df += g.doc.size();
        x.doc.reserve(x.df);
        x.fac.reserve(x.df);
        x.tf.reserve(x.df);
        for (auto& g : got) {
            x.doc.insert(x.doc.end(), g.doc.begin(), g.doc.end());
            x.fac.insert(x.fac.end(), g.fac.begin(), g.fac.end());
            x.tf.insert(x.tf.end(), g.tf.begin(), g.tf.end());
        }
    }
    // rows of f where a word can start before it (L) and end after it (E), as ranges: what comes before and after f is
    // made part of the string. The rows of f and any of some neighboring bytes after it are one range
    void whole(const std::string& f, bool L, bool E, std::vector<Shard::Span>& out) const {
        const auto ends = [](int c) {
            return !wchar((u8)c) || c == 0xFF || c == 0xFA;
        };
        std::vector<Shard::Span> v;
        const auto put = [&](u8 c, Shard::Span x) {
            if (x.first < x.second)
                s.bstep(c, x.first, x.second);
            return x;
        };
        const auto back = [&](Shard::Span x) {
            for (size_t i = f.size(); i-- > 0 && x.first < x.second;)
                x = put((u8)f[i], x);
            if (x.first < x.second)
                v.push_back(x);
        };
        if (!E)
            back({0, s.h.n});
        else
            for (int a = 0; a < 256;) {
                if (!ends(a)) {
                    a++;
                    continue;
                }
                int b = a;
                while (b < 256 && ends(b))
                    b++;
                if (s.h.C[a] < s.h.C[b])
                    back({s.h.C[a], s.h.C[b]});
                a = b;
            }
        if (!L) {
            out.insert(out.end(), v.begin(), v.end());
            return;
        }
        const auto add = [&](Shard::Span x) {
            if (x.first < x.second)
                out.push_back(x);
        };
        const std::string e = "\\" + f;
        const bool esc = escape_len((const u8*)e.data(), e.size()) == 1;
        for (auto& x : v) {
            for (int c = 0; c < 256; c++)
                if ((!wchar((u8)c) || c == 0xFF) && s.h.C[c + 1] > s.h.C[c] && (c != '\\' || esc))
                    add(put((u8)c, x));
            for (char c : {'n', 'r', 't'})
                add(put('\\', put(c, x)));  // after \n, \r, \t and \uXXXX
            std::vector<Shard::Span> h{x}, g;
            for (int i = 0; i < 4 && !h.empty(); i++) {
                g.clear();
                for (auto& y : h)
                    for (char c : std::string("0123456789abcdefABCDEF")) {
                        const auto w = put(c, y);
                        if (w.first < w.second)
                            g.push_back(w);
                    }
                h.swap(g);
            }
            for (auto& y : h)
                add(put('\\', put('u', y)));
        }
    }
    struct Got {
        std::vector<u32> doc;
        std::vector<u8> fac, tf;
        size_t n = 0;
    };
    static std::vector<Got>& spare() {
        static thread_local std::vector<Got> g;
        return g;
    }  // long lists are kept for the next ones: new memory costs as much as filling it. Such lists have room behind
       // their df events
    static Got take() {
        auto& g = spare();
        if (g.empty())
            return Got();
        Got x = std::move(g.back());
        g.pop_back();
        return x;
    }
    ~Ranker() {
        for (auto& x : at.few)  // head stays all 0 between queries
            at.head[ws[x.i].x->doc[x.at] / WZ] = 0;
        if (spare_zones().size() < 64 && at.head.size() < 1000000)
            spare_zones().push_back(std::move(at));
        auto& g = spare();
        for (auto& x : w)
            if (!x.tf.empty() && g.size() < 4 && x.doc.size() < 4000000) {
                g.emplace_back();
                g.back().doc.swap(x.doc);
                g.back().fac.swap(x.fac);
                g.back().tf.swap(x.tf);
            }
    }
    u64 length(u64 e) const { return (e + 1 < N ? s.doc_start[e + 1] : s.h.n - 1) - s.doc_start[e] - 1; }
    u8 fac_of(const Word& x, u32 i) const {
        return x.tf.empty() || !x.tf[i] ? x.fac[i] : wfactor(x.tf[i], length(x.doc[i]), mean);
    }
    // The factor of an event that has a word n < 256 times, as if the event had no length. A list made from places
    // keeps n next to it and fac_of gives the true factor where it is needed: the lengths of all events of a frequent
    // string would take longer than finding them
    struct ShortFactors {
        u8 of[256];
    };
    ShortFactors short_factors() const {
        ShortFactors low;
        low.of[0] = 0;
        for (int n = 1; n < 256; n++)
            low.of[n] = wfactor(n, 0, mean);
        return low;
    }
    void put_entry(const ShortFactors& low, u32 event, u32 times, u32* doc, u8* fac, u8* tf) const {
        *doc = event;
        if (times < 256) {
            *fac = low.of[times];
            *tf = (u8)times;
        } else {
            *fac = wfactor(times, length(event), mean);
            *tf = 0;
        }
    }
    // The list of a word from its places: the events of ranges of rows, and the events of others; an event that comes
    // several times has the word so often
    void tally(Word& x, const std::vector<Shard::Span>& spans, std::vector<u32>& others) const {
        std::vector<u64> rows_before{0};
        for (auto& span : spans)
            rows_before.push_back(rows_before.back() + span.second - span.first);
        const u64 rows = rows_before.back();
        const ShortFactors low = short_factors();
        if (rows + others.size() < (all_rows() ? 1 : T > 1 ? 100000 : 300000))
            tally_sorted(x, spans, rows_before, others, low);
        else
            tally_in_parts(x, spans, rows_before, others, low);
    }
    // sorts a by the lowest `bits` bits, `by` bits per pass; b is its spare
    static void radix_sort(std::vector<u32>& a, std::vector<u32>& b, int bits, int by) {
        static thread_local std::vector<u32> starts;
        const u32 mask = (1u << by) - 1;
        for (int shift = 0; shift < bits; shift += by) {
            starts.assign((1u << by) + 1, 0);
            for (u32 y : a)
                starts[(y >> shift & mask) + 1]++;
            for (u32 i = 0; i < mask; i++)
                starts[i + 1] += starts[i];
            for (u32 y : a)
                b[starts[y >> shift & mask]++] = y;
            a.swap(b);
        }
    }
    // few places: all events sorted, then counted
    void tally_sorted(Word& x, const std::vector<Shard::Span>& spans, const std::vector<u64>& rows_before,
                      const std::vector<u32>& others, const ShortFactors& low) const {
        static thread_local std::vector<u32> events, ends;
        events.clear();
        s.docs_part(spans, rows_before, 0, rows_before.back(), events, true);
        events.insert(events.end(), others.begin(), others.end());
        const size_t n = events.size();
        if (!n) {
            x.df = 0;
            return;
        }
        ends.resize(n);
        const int bits = 64 - __builtin_clzll(N), by = n < 64 ? 0 : n < 6000 ? 8 : n < 40000 ? 11 : 13;
        if (!by)
            std::sort(events.begin(), events.end());
        else
            radix_sort(events, ends, bits, by);
        size_t different = 0;
        ends[0] = 0;
        for (size_t i = 0; i < n; i++) {  // ends: where each different event ends in the sorted ones
            events[different] = events[i];
            ends[different] = (u32)i + 1;
            different += i + 1 == n || events[i + 1] != events[i];
        }
        {
            Got y = take();
            if (y.doc.size() < different) {
                y.doc.resize(different);
                y.fac.resize(different);
                y.tf.resize(different);
            }
            x.doc.swap(y.doc);
            x.fac.swap(y.fac);
            x.tf.swap(y.tf);
        }
        for (size_t i = 0; i < different; i++)
            put_entry(low, events[i], ends[i] - (i ? ends[i - 1] : 0), &x.doc[i], &x.fac[i], &x.tf[i]);
        x.df = different;
    }
    // Many places: the events are sorted into up to 400 parts of 2^bits events each, then counted part by part.
    // A Pile is what one thread sorted: blocks of PILE_BLOCK events, the blocks of a part chained from its last one
    // (first[part]: that block + 1, 0: none; next: the block before; fill[part]: how full the last one is)
    static constexpr u32 PILE_BLOCK = 512;
    struct Pile {
        std::unique_ptr<u32[]> blocks;
        size_t cap = 0;
        std::vector<u32> next, first, fill;
        void reset(size_t most, u64 parts) {
            if (cap < most) {
                blocks.reset(new u32[most * PILE_BLOCK]);
                cap = most;
            }
            next.clear();
            first.assign(parts, 0);
            fill.assign(parts, PILE_BLOCK);
        }
        void add(const std::vector<u32>& events, int bits) {
            u32 *const p = blocks.get(), *const n = fill.data(), *const f = first.data();
            for (u32 y : events) {
                const u32 part = y >> bits;
                if (n[part] == PILE_BLOCK) {
                    next.push_back(f[part]);
                    f[part] = (u32)next.size();
                    n[part] = 0;
                }
                p[(size_t)(f[part] - 1) * PILE_BLOCK + n[part]++] = y;
            }
        }
    };
    // the factors of 0 to 127 times for the lookup of 64 counts at once (the last one stands for all above)
    struct FactorLookup {
        __m512i low, high;
        explicit FactorLookup(const ShortFactors& f) {
            alignas(64) u8 t[128];
            for (int i = 0; i < 127; i++)
                t[i] = i ? f.of[i] : 0;
            t[127] = f.of[255];
            low = _mm512_load_si512(t);
            high = _mm512_load_si512(t + 64);
        }
    };
    // Counts the events of one part from all piles in `times` (one byte per event of the part, all 0 before and
    // after) and appends its entries to `out` from entry `filled` on, in the order of the events; returns the new end
    size_t count_part(const Pile* piles, int users, u64 part, int bits, std::vector<u8>& times, std::vector<u32>& over,
                      Got& out, size_t filled, const ShortFactors& low, const FactorLookup& lookup) const {
        const u64 size = 1ULL << bits;
        u64 rows = 0;
        over.clear();  // events whose byte went past 255, once for every time
        for (int t = 0; t < users; t++) {
            const Pile& pile = piles[t];
            u32 n = pile.fill[part];
            for (u32 block = pile.first[part]; block; block = pile.next[block - 1], n = PILE_BLOCK) {
                rows += n;
                const u32* p = &pile.blocks[(size_t)(block - 1) * PILE_BLOCK];
                for (u32 i = 0; i < n; i++) {
                    const u32 e = p[i] & (size - 1);
                    if (!++times[e])
                        over.push_back(e);
                }
            }
        }
        if (!rows)
            return filled;
        const size_t most = filled + std::min(rows, size) + 64, from = filled;
        if (out.doc.size() < most) {
            out.doc.resize(2 * most);
            out.fac.resize(2 * most);
            out.tf.resize(2 * most);
        }
        u32* doc = out.doc.data();
        u8 *fac = out.fac.data(), *tf = out.tf.data();
        std::map<u32, u32> big;  // events with 256 times or more: their numbers
        for (u32 e : over)
            big[e] += 256;
        for (auto& y : big) {
            y.second += times[y.first];
            times[y.first] = 255;
        }
        const __m512i lanes =
            _mm512_set_epi8(63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48, 47, 46, 45, 44, 43, 42, 41,
                            40, 39, 38, 37, 36, 35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18,
                            17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        for (u64 i = 0; i < size; i += 64) {  // 64 events at a time: those with a count, packed
            const __m512i v = _mm512_loadu_si512(&times[i]);
            const u64 present = _mm512_test_epi8_mask(v, v);
            if (!present)
                continue;
            _mm512_storeu_si512(&times[i], _mm512_setzero_si512());
            const u32 k = __builtin_popcountll(present);
            const __m512i c = _mm512_maskz_compress_epi8(present, v), e = _mm512_maskz_compress_epi8(present, lanes),
                          base = _mm512_set1_epi32((int)(part * size + i));
            _mm512_storeu_si512(tf + filled, c);
            _mm512_storeu_si512(fac + filled, _mm512_permutex2var_epi8(
                                                  lookup.low, _mm512_min_epu8(c, _mm512_set1_epi8(127)), lookup.high));
            _mm512_storeu_si512(doc + filled, _mm512_add_epi32(base, _mm512_cvtepu8_epi32(_mm512_castsi512_si128(e))));
            if (k > 16) {
                _mm512_storeu_si512(doc + filled + 16,
                                    _mm512_add_epi32(base, _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(e, 1))));
                _mm512_storeu_si512(doc + filled + 32,
                                    _mm512_add_epi32(base, _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(e, 2))));
                _mm512_storeu_si512(doc + filled + 48,
                                    _mm512_add_epi32(base, _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(e, 3))));
            }
            filled += k;
        }
        for (auto& y : big) {
            const u32 e = (u32)(part * size + y.first);
            const size_t i = std::lower_bound(doc + from, doc + filled, e) - doc;
            put_entry(low, e, y.second, doc + i, fac + i, tf + i);
        }
        return filled;
    }
    void tally_in_parts(Word& x, const std::vector<Shard::Span>& spans, const std::vector<u64>& rows_before,
                        const std::vector<u32>& others, const ShortFactors& low) const {
        const u64 rows = rows_before.back();
        int bits = 14;
        while (N >> bits > 400)
            bits++;
        const u64 parts = (N >> bits) + 1;
        const int users = rows < (all_rows() ? 100 : 100000) ? 1 : std::min(T, 16);
        static thread_local std::vector<Pile> kept_piles;
        if ((int)kept_piles.size() < users)
            kept_piles.resize(users);
        Pile* const piles = kept_piles.data();
        par(users, users, [&](size_t t, int) {  // every thread sorts its share of the rows into its pile
            Pile& pile = piles[t];
            const u64 a = rows * t / users, e = rows * (t + 1) / users;
            pile.reset((e - a + (t ? 0 : others.size())) / PILE_BLOCK + parts + 1, parts);
            if (!t)
                pile.add(others, bits);
            std::vector<u32> events;
            for (u64 i = a; i < e; i += 8192) {
                s.docs_part(spans, rows_before, i, std::min(e, i + 8192), events, true);
                pile.add(events, bits);
            }
        });
        const size_t runs = users == 1 ? 1 : std::min<size_t>(parts, 64);  // runs of parts, each with its own list
        std::vector<Got> got(runs);
        if (runs == 1)
            got[0] = take();
        const FactorLookup lookup(low);
        par(users, runs, [&](size_t run, int) {
            std::vector<u8> times(1ULL << bits, 0);
            std::vector<u32> over;
            size_t filled = 0;
            for (u64 part = parts * run / runs; part < parts * (run + 1) / runs; part++)
                filled = count_part(piles, users, part, bits, times, over, got[run], filled, low, lookup);
            got[run].n = filled;
        });
        x.df = 0;
        for (auto& g : got)
            x.df += g.n;
        if (runs == 1) {
            x.doc.swap(got[0].doc);
            x.fac.swap(got[0].fac);
            x.tf.swap(got[0].tf);
        } else
            for (auto& g : got) {
                x.doc.insert(x.doc.end(), g.doc.begin(), g.doc.begin() + g.n);
                x.fac.insert(x.fac.end(), g.fac.begin(), g.fac.begin() + g.n);
                x.tf.insert(x.tf.end(), g.tf.begin(), g.tf.begin() + g.n);
            }
        size_t cap = 0;
        for (auto& pile : kept_piles)
            cap += pile.cap;
        if (cap * PILE_BLOCK > 24000000)  // not kept for the next word when this large
            kept_piles.clear();
    }
    bool case_forms(const std::string& x, Strs& out) const;
    // the only event with a word or pair, one of these
    bool one(Word& x, const std::vector<u64>& near) const {
        Runner::Th t;
        std::string low;
        for (u64 d : near) {
            u64 n;
            const u8 *p = R.text(d, n, t), *l = p;
            hint_pages(p, n);
            if (!x.phrase) {
                low.assign((const char*)p, n);
                for (char& c : low)
                    if (c >= 'A' && c <= 'Z')
                        c |= 32;
                l = (const u8*)low.data();
            }
            const u64 m = x.text.size();
            u32 c = 0;
            for (const u8 *y = l, *e = l + n; (y = (const u8*)memmem(y, e - y, x.text.data(), m)); y++)
                c += word_starts(p, y - l, n) && (y + m == e || y[m] == 0xFA || !wchar(y[m]));
            if (c) {
                x.doc = {(u32)d};
                x.fac = {wfactor(c, n, mean)};
                x.df = 1;
                return true;
            }
        }
        return false;
    }
    // one word for scoring: very frequent: its largest factor per zone and the records of the zones, read where they
    // are needed; else its events in the word's own list
    struct Lst {
        const Word* x;
        double g;
        float gf;
        u16 q = 0;
        const u8* top = nullptr;
        const u32* at = nullptr;
        const u8* rec = nullptr;
    };
    struct Few {
        u32 next, i, at, n;
        u8 most;
    };  // the events of listed word i in a zone; next: 1 + those of another word there
    // conditions as bitmaps over the events: all that come at little cost. The others: the lists of 3 bytes, zone by
    // zone, and the text of what is left
    static u8 most_of(const u8* f, u32 n) {
        u8 v = 0;
        if (n < 8) {
            for (u32 i = 0; i < n; i++)
                v = std::max(v, f[i]);
            return v;
        }
        __m512i m = _mm512_setzero_si512();
        for (u32 i = 0; i < n; i += 64)
            m = _mm512_max_epu8(m, _mm512_maskz_loadu_epi8(n - i >= 64 ? ~0ULL : (1ULL << (n - i)) - 1, f + i));
        const __m256i a = _mm256_max_epu8(_mm512_castsi512_si256(m), _mm512_extracti64x4_epi64(m, 1));
        __m128i b = _mm_max_epu8(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
        b = _mm_xor_si128(b, _mm_set1_epi8(-1));
        return (u8)~_mm_cvtsi128_si32(_mm_minpos_epu16(_mm_min_epu8(b, _mm_srli_epi16(b, 8))));
    }
    struct Must {
        bool no = false;
        std::vector<Sets::View> m;
        EvSet::P own;
    };
    std::vector<Must> musts(bool& rest, bool& tested) const {
        const Query& q = R.q;
        std::vector<Must> o;
        rest = q.re || q.fz;
        std::vector<Strs> no;
        for (auto& x : q.none)
            no.push_back({x});
        const auto add = [&](const Strs& c, bool no) {
            Must m;
            m.no = no;
            std::vector<Shard::Span> v;
            double cost = 0;
            for (auto& x : c) {
                u64 lo, hi;
                if (x.empty()) {
                    rest = true;
                    return;
                }
                if (no && x.find_first_of("\xff\xfa") != std::string::npos)
                    continue;
                if (!R.rows(x, lo, hi))
                    continue;
                if (const StTop* b = R.E->stored(lo, hi)) {
                    m.m.push_back(R.E->view(b->set));
                    continue;
                }
                v.push_back({lo, hi});
                cost += (hi - lo) * (s.row_events ? cost::RANK_ROW_S : 1e300) / std::min(T, 8);
            }
            if (switches().plan_forced ? switches().plan == 2 || !s.row_events : cost > cost::RANK_ROWS_MOST_S) {
                rest = true;
                return;
            }
            if (!v.empty() || m.m.empty()) {
                m.own = EvSet::get(N);
                if (!v.empty())
                    Sets::fill(s, v, *m.own, T);
            }
            o.push_back(std::move(m));
        };
        for (auto& c : q.all)
            add(c, false);
        for (auto& c : no)
            add(c, true);
        tested = false;
        const double few = std::min(q.f.est, (double)(q.f.d1 - q.f.d0) / N) * N;
        if (q.f.k != Filt::ALL && few < std::min(cost::RANK_FEW_PASS_MOST, cost::RANK_FEW_PASS * N)) {
            std::vector<u32> v;
            if (R.filtered(v, 2000)) {
                Must m;
                m.own = EvSet::get(N);
                for (u32 d : v)
                    m.own->add(d);
                o.push_back(std::move(m));
                tested = true;
            }
        }  // few events meet the filter
        return o;
    }
    // g with 32 significant bits: a sum of a few weights times factors (8 bits) is then exact, the same in any order of
    // the words, so events with equal scores stay equal and come newest first
    static double short_weight(double g) {
        int e = 0;
        const double m = std::frexp(g, &e);
        return std::ldexp(std::nearbyint(m * 0x1p32), e - 32);
    }

    // The highest score any event of 16 neighboring zones can have (top16), and for the words with a list of their own
    // the stretches of it per zone (few), chained per zone from head (1 + index in few, 0: none). The memory is kept
    // between queries
    struct Zones {
        std::vector<float> top16;
        std::vector<u32> head;
        std::vector<Few> few;
    };
    static std::vector<Zones>& spare_zones() {
        static thread_local std::vector<Zones> v;
        return v;
    }
    Zones at;
    // The words that count, each as stored (very frequent: its largest factor per zone) or with its own list of events,
    // read here if it was not; adds each word's largest possible score to the bound of every 16 zones. Returns whether
    // a word has its own list
    bool word_lists(u64 nz, std::vector<Lst>& ws) {
        constexpr u32 Z = WZ;
        std::vector<float>& top16 = at.top16;
        std::vector<u32>& head = at.head;
        std::vector<Few>& few = at.few;
        few.clear();
        for (auto& x : w) {
            if (!x.df || x.weight * x.idf <= 0)
                continue;
            Lst l;
            l.x = &x;
            l.g = short_weight(x.weight * x.idf / 255);
            l.gf = (float)l.g;
            if (x.w && x.w->top) {
                l.top = W.top(*x.w);
                l.at = W.top_at(*x.w);
                l.rec = W.d + x.w->block;
            }
            ws.push_back(l);
        }
        if (ws.empty())
            return false;
        std::vector<std::pair<const u8*, __m512>> tops;
        for (auto& l : ws)
            if (l.top)
                tops.push_back({W.top16(*l.x->w), _mm512_set1_ps(l.gf)});
        top16.resize((nz + 255) / 256 * 16);
        for (size_t g = 0; g < top16.size(); g += 16) {
            __m512 v = _mm512_setzero_ps();
            for (auto& t : tops)
                v = _mm512_fmadd_ps(t.second, factors16(t.first + g), v);
            _mm512_storeu_ps(&top16[g], v);
        }
        bool lists = false;
        for (u32 id = 0; id < ws.size(); id++) {
            if (ws[id].top)
                continue;
            Word& x = const_cast<Word&>(*ws[id].x);
            const float gf = ws[id].gf;
            if (x.doc.empty()) {
                x.doc.resize(x.df + WBLK + 16);
                x.fac.resize(x.df);
                if (x.few)
                    Words::read_rare(x.few, x.doc.data(), x.fac.data());
                else
                    for (u32 y = 0; y < x.df; y += WBLK) {
                        const u8* f;
                        const u32 n = (u32)std::min<u64>(WBLK, x.df - y);
                        Words::decode(W.b[x.w->block + y / WBLK], W.d, n, &x.doc[y], f);
                        memcpy(&x.fac[y], f, n);
                    }
                x.doc.resize(x.df);
            }
            if (!lists) {
                if (head.size() < nz + 16)
                    head.resize(nz + 16, 0);
                lists = true;
            }
            const u32* d = x.doc.data();
            const u8* f = x.fac.data();
            const u32 n = (u32)x.df;
            u32 a = 0, group = d[0] / Z / 16, most = 0;
            const auto zone = [&](u32 e) {
                const u32 z = d[a] / Z;
                const u8 v = most_of(f + a, e - a);
                few.push_back({head[z], id, a, e - a, v});
                head[z] = (u32)few.size();
                if (z / 16 != group) {
                    top16[group] += gf * most;
                    group = z / 16;
                    most = 0;
                }
                most = std::max<u32>(most, v);
                a = e;
            };  // events a .. e are those of one zone
            __m512i last = _mm512_set1_epi32((int)(d[0] / Z));
            for (u32 y = 0; y < n; y += 16) {
                const __mmask16 in = n - y >= 16 ? 0xFFFF : (1u << (n - y)) - 1;
                const __m512i v = _mm512_srli_epi32(_mm512_maskz_loadu_epi32(in, d + y), __builtin_ctz(Z));
                for (u32 r = _mm512_mask_cmpneq_epu32_mask(in, v, _mm512_alignr_epi32(v, last, 15)); r; r &= r - 1)
                    zone(y + __builtin_ctz(r));
                last = v;
            }
            zone(n);
            top16[group] += gf * most;
        }
        return lists;
    }
    static __m512 factors16(const u8* p) {
        return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)p)));
    }
    // the highest score any event can have in each of the 16 zones from z on
    __m512 bounds(u64 z) const {
        __m512 v = _mm512_setzero_ps();
        for (auto& l : ws)
            if (l.top)
                v = _mm512_fmadd_ps(_mm512_set1_ps(l.gf), factors16(l.top + z), v);
        if (!lists)
            return v;
        const __m512i h = _mm512_loadu_si512(&at.head[z]);
        if (u32 some = _mm512_test_epi32_mask(h, h)) {
            alignas(64) float x[16];
            _mm512_store_ps(x, v);
            for (; some; some &= some - 1) {
                const int i = __builtin_ctz(some);
                for (u32 y = at.head[z + i]; y; y = at.few[y - 1].next)
                    x[i] += ws[at.few[y - 1].i].gf * at.few[y - 1].most;
            }
            v = _mm512_load_ps(x);
        }
        return v;
    }
    // How many times 16 zones may have one whose bound reaches y
    u32 groups_from(float y) const {
        u32 c = 0;
        for (size_t i = 0; i < at.top16.size(); i += 16)
            c += __builtin_popcount(_mm512_cmp_ps_mask(_mm512_loadu_ps(&at.top16[i]), _mm512_set1_ps(y), _CMP_GE_OQ));
        return c;
    }
    // The zones of one round, into ord: those whose bound is in [lo, hi), from about the highest on. Zones that the
    // filter or a condition rules out are left out
    void next_zones(float lo, float hi, std::vector<std::pair<float, u32>>& ord,
                    std::vector<std::pair<float, u32>>& tmp) const {
        const Query& q = R.q;
        ord.clear();
        // from the highest on, those of one of 64 steps between lo and hi from the newest on: no sort by the exact
        // bound, which would take as long as many a zone
        u32 n[65] = {};
        tmp.clear();
        const float top = std::min(hi, mx), step = 63.99f / std::max(top - lo, 1e-30f);
        const __m512 L = _mm512_set1_ps(std::max(lo, 1e-30f)), H = _mm512_set1_ps(hi);  // never a bound of 0
        // the sums of top16 are added in another order: a bound of a zone can be a little higher than that of its group
        const __m512 L16 = _mm512_mul_ps(L, _mm512_set1_ps(0.99999f));
        static thread_local std::vector<u32> from;  // the first of 16 zones that may have some, the newest first
        from.clear();
        for (size_t i = at.top16.size(); i > 0;) {
            i -= 16;
            for (u32 g = _mm512_cmp_ps_mask(_mm512_loadu_ps(&at.top16[i]), L16, _CMP_GE_OQ); g;) {
                const int j = 31 - __builtin_clz(g);
                g ^= 1u << j;
                from.push_back((u32)(16 * (i + j)));
            }
        }
        const auto read_ahead = [&](u64 y) {
            for (auto& l : ws)
                if (l.top)
                    hint(l.top + y);
            if (lists)
                hint(&at.head[y]);
        };
        for (size_t g = 0; g < std::min<size_t>(from.size(), 8); g++)
            read_ahead(from[g]);
        for (size_t g = 0; g < from.size(); g++) {
            if (g + 8 < from.size())
                read_ahead(from[g + 8]);
            const u64 y = from[g];
            const __m512 v = bounds(y);
            alignas(64) float bound[16];
            _mm512_store_ps(bound, v);
            for (u32 r = _mm512_mask_cmp_ps_mask(_mm512_cmp_ps_mask(v, L, _CMP_GE_OQ), v, H, _CMP_LT_OQ); r;) {
                const int i = 31 - __builtin_clz(r);
                const u64 z = y + i;
                r ^= 1u << i;
                if (z < q.f.d0 / WZ || z > (q.f.d1 - 1) / WZ || (some && !q.f.zone_may(z)))
                    continue;
                bool no = false;
                for (auto& x : must)
                    no |= !x.no && x.own && x.m.empty() && !x.own->z[z];
                if (!no) {
                    // rounding: a bound can be a little above `top`
                    const u32 s = (u32)std::min(63.f, std::max(0.f, (top - bound[i]) * step));
                    n[s + 1]++;
                    tmp.push_back({bound[i], (u32)z | s << 26});
                }
            }
        }
        for (int i = 0; i < 64; i++)
            n[i + 1] += n[i];
        ord.resize(tmp.size());
        for (auto& x : tmp)
            ord[n[x.second >> 26]++] = {x.first, x.second & ((1u << 26) - 1)};
    }
    // ---- scoring the zones
    typedef Leaders::Scored Scored;

    // sums of 16 bits for a first look at a slot: `unit` is their 1, l.q: 256 units of a word's factor 1. Every sum is
    // too low by less than 2 per word. Returns the unit
    static double set_units(std::vector<Lst>& ws) {
        double all = 0;
        for (auto& l : ws)
            all += 255 * l.g;
        const double unit = all / 65000;
        for (auto& l : ws)
            l.q = (u16)(256 * l.g / unit);
        return unit;
    }

    // One segment of a ranking: what its threads share. They read everything but the best events so far
    struct Scoring {
        const Ranker& rk;
        const Query& q;
        Leaders& lead;
        const u64 base;  // the first event of the segment
        const std::vector<Lst>& ws;
        const std::vector<Must>& must;
        const Gate& gate0;      // the conditions that are tested on the text, if `rest`
        const bool some, rest;  // some: the filter is tested per zone
        const float mx;         // no zone has a higher bound
        const double unit;
        std::vector<u32> first;                  // the words, the heaviest first
        std::vector<const Col*> use;             // what the filter reads
        const Few* FW;                           // few - 1: 0 ends a chain
        const u32* HD;                           // head, if a word has its own list
        std::vector<std::pair<float, u32>> ord;  // the zones of this turn: bound, zone
        std::atomic<size_t> next{0};             // the first of them that no thread has taken

        Scoring(const Ranker& rk, Leaders& lead, u64 base, double unit)
            : rk(rk), q(rk.R.q), lead(lead), base(base), ws(rk.ws), must(rk.must), gate0(rk.gate0), some(rk.some),
              rest(rk.rest), mx(rk.mx), unit(unit), first(ws.size()), FW(rk.at.few.data() - 1),
              HD(rk.lists ? rk.at.head.data() : nullptr) {
            if (some)
                rk.R.fields(q.f, use);
            for (u32 i = 0; i < first.size(); i++)
                first[i] = i;
            std::sort(first.begin(), first.end(),
                      [&](u32 a, u32 b) { return ws[a].g != ws[b].g ? ws[a].g > ws[b].g : a < b; });
        }

        // events c of one slot, best first, into the answer; raises the bar when the answer is full
        void offer(const std::vector<Scored>& c, Runner::Th& t) {
            const auto better = std::greater<Scored>();
            Leaders& l = lead;
            for (const Scored& y : c) {
                const double now_ = l.bar.load();
                const Scored x{y.first, base + y.second};
                if (x.first < now_ || (x.first == now_ && x.second <= l.last.load()))
                    break;
                if (rest && !rk.R.text_ok(y.second, -1, t))
                    continue;
                std::lock_guard<std::mutex> g(l.mu);
                if (l.best.size() == l.k) {
                    if (!(x > l.best.front()))
                        break;
                    std::pop_heap(l.best.begin(), l.best.end(), better);
                    l.best.pop_back();
                }
                l.best.push_back(x);
                std::push_heap(l.best.begin(), l.best.end(), better);
                if (l.best.size() == l.k) {
                    l.last = l.best.front().second;
                    l.bar = l.best.front().first;
                }
            }
        }
    };

#define ILOGS_STEP __attribute__((always_inline)) inline  // a named step of a hot loop: no call

    // One thread on the zones of a segment. It takes 16 zones at a time and does each step for all of them before the
    // next step, so that the memory one step asks for has arrived when the next step reads it: read ahead -> the words
    // of each zone (list_parts) -> the highest score of each slot (slot_bounds) -> the events of the slots that can
    // reach the bar (score_zone: allowed_events, screen, exact_scores, offer).
    struct ZoneScorer {
        static constexpr int A = 16;  // zones at a time
        static constexpr u32 Z = WZ, NS = WZ / SL;
        // a word in a zone. slots: those with events of it, most: its largest factor in each, r: the record; y: its
        // next event in the word's own list; at: when most slots are read, where each one is in the record
        struct alignas(64) Part {
            u8 most[NS];
            u64 slots;
            const u8* r;
            u32 i, y;
            u16 at[NS];
        };
        Scoring& sh;
        const u32 W0;                // words
        u8* F;                       // per word the factors of the 64 events of the slot at hand
        Part* zp;                    // per zone of the 16, per word
        u32 np[A];                   // words in each zone; 0: the zone is done
        alignas(64) float S[A][NS];  // per zone, per slot: its highest score
        Runner::Th t;
        Gate gate;
        std::vector<Cand> cand;
        std::vector<Scored> c;
        u64 zones = 0;
        std::vector<u32> pos, high;  // high: the words of a zone, those with the highest possible scores first
        std::vector<float> max;
        std::vector<u8> top;

        explicit ZoneScorer(Scoring& sh)
            : sh(sh), W0((u32)sh.ws.size()), gate(sh.gate0), pos(W0, ~0u), high(W0), max(W0), top(W0) {
            static thread_local std::vector<u8> mem;
            if (mem.size() < W0 * (SL + A * sizeof(Part)) + 64)
                mem.resize(W0 * (SL + A * sizeof(Part)) + 64);
            F = (u8*)(((uintptr_t)mem.data() + 63) / 64 * 64);
            zp = (Part*)(F + W0 * SL);
        }

        // the slots of zone j whose highest score reaches the bar (with some room for rounding)
        ILOGS_STEP u64 cut(int j) const {
            const __m512 L = _mm512_set1_ps((float)sh.lead.bar.load()), O = _mm512_set1_ps(1.00001f),
                         O0 = _mm512_setzero_ps();
            u64 r = 0;
            for (u32 a = 0; a < NS; a += 16) {
                const __m512 v = _mm512_load_ps(S[j] + a);
                r |= (u64)(_mm512_cmp_ps_mask(_mm512_mul_ps(v, O), L, _CMP_GE_OQ) &
                           _mm512_cmp_ps_mask(v, O0, _CMP_GT_OQ))
                     << a;
            }
            return r;
        }

        ILOGS_STEP void read_ahead(u64 z) const {
            const Few* const FW = sh.FW;
            for (auto& l : sh.ws)
                if (l.top) {
                    hint(l.top + z);
                    hint(l.at + z);
                }
            if (sh.HD)
                for (u32 y = sh.HD[z]; y; y = FW[y].next) {
                    const Word& x = *sh.ws[FW[y].i].x;
                    hint(&x.doc[FW[y].at]);
                    hint(&x.fac[FW[y].at]);
                }
        }

        // On a disk: the records of the zones up to ord[to], as far as their bounds reach the bar by now
        size_t known = 0;  // those before were asked for
        void read_further(size_t to) {
            const std::vector<std::pair<float, u32>>& ord = sh.ord;
            const float lim = (float)sh.lead.bar.load();
            to = std::min(ord.size(), to);
            for (size_t o = known; o < to; o++)
                read_ahead(ord[o].second);
            for (; known < to && ord[known].first * 1.00001f >= lim; known++)
                for (auto& l : sh.ws)
                    if (const u64 z = ord[known].second; l.top && l.top[z])
                        hint_pages(l.rec + l.at[z], 128);
        }

        // The words with events in zone o of the 16 (j), the last word first, as in the lists of `few`. Returns how
        // many; 0 if the zone cannot reach the bar
        ILOGS_STEP u32 list_parts(int j, const std::pair<float, u32>& o) {
            const std::vector<Lst>& ws = sh.ws;
            const Few* const FW = sh.FW;
            const u32* const HD = sh.HD;
            const double lim = sh.lead.bar.load();
            const u64 z = o.second;
            if (o.first * 1.00001f < lim)
                return 0;
            if (o.first * 0.99999f < lim) {
                // near the bar: the bound again, added in the order of the scores, so never lower than one of them
                std::fill(top.begin(), top.end(), 0);
                for (u32 i = 0; i < W0; i++)
                    if (ws[i].top)
                        top[i] = ws[i].top[z];
                if (HD)
                    for (u32 y = HD[z]; y; y = FW[y].next)
                        top[FW[y].i] = FW[y].most;
                double S = 0;
                for (u32 i = 0; i < W0; i++)
                    if (top[i])
                        S = std::fma(ws[i].g, (double)top[i], S);
                if (S < lim || (S == lim && sh.lead.last.load() >= sh.base + (z + 1) * Z))
                    return 0;
            }
            Part* p = zp + j * W0;
            u32 y = HD ? HD[z] : 0;
            for (u32 i = W0; i-- > 0;) {
                if (ws[i].top) {
                    if (!ws[i].top[z])
                        continue;
                    p->i = i;
                    p->r = ws[i].rec + ws[i].at[z];
                    hint(p->r);
                    hint(p->r + 64);
                    p++;
                } else if (y && FW[y].i == i) {
                    p->i = i;
                    p->r = nullptr;
                    p->y = y;
                    p++;
                    y = FW[y].next;
                }
            }
            return (u32)(p - zp - j * W0);
        }

        // The highest score of every slot of zone z (j of the 16) into S[j]: per word its largest factor per slot.
        // Reads ahead what the slots that reach the bar will need; np[j] = 0 if none does
        ILOGS_STEP void slot_bounds(int j, u64 z) {
            const std::vector<Lst>& ws = sh.ws;
            const Few* const FW = sh.FW;
            __m512 v[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
            Part* const Q = zp + j * W0;
            for (u32 x = 0; x < np[j]; x++) {
                Part& p = Q[x];
                const Lst& l = ws[p.i];
                if (p.r) {
                    memcpy(&p.slots, p.r, 8);
                    _mm512_store_si512(p.most, _mm512_maskz_expandloadu_epi8(p.slots, p.r + 8));
                } else {
                    const Few& e = FW[p.y];
                    _mm512_store_si512(p.most, _mm512_setzero_si512());
                    p.slots = 0;
                    p.y = e.at;
                    const u32* d = &l.x->doc[e.at];
                    const u8* f = &l.x->fac[e.at];
                    for (u32 a = 0; a < e.n; a++) {
                        const u32 b = d[a] / SL % NS;
                        p.most[b] = std::max(p.most[b], f[a]);
                        p.slots |= 1ULL << b;
                    }
                }
                const __m512 G = _mm512_set1_ps(l.gf);
                for (int a = 0; a < 4; a++)
                    v[a] = _mm512_fmadd_ps(
                        G, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)(p.most + 16 * a)))),
                        v[a]);
            }
            for (int a = 0; a < 4; a++)
                _mm512_store_ps(S[j] + 16 * a, v[a]);
            const u64 sl = cut(j);
            if (!sl) {
                np[j] = 0;
                return;
            }
            const u64 base = z * Z;
            for (const Col* c : sh.use) {
                u64 y = sl;
                for (int i = 0; y && i < 16; i++, y &= y - 1)
                    for (u32 b = 0; b < (u32)c->w; b++)
                        hint(c->p + (base + SL * __builtin_ctzll(y)) * c->w + 64 * b);
            }
            for (u32 x = 0; x < np[j]; x++)
                if (Q[x].r) {
                    u64 y = Q[x].slots & sl;
                    for (int i = 0; y && i < 2; i++) {
                        const u32 a = 63 - __builtin_clzll(y);
                        y &= ~(1ULL << a);
                        u32 n;
                        const u8* e = Words::slot(Q[x].r, Q[x].slots, a, n);
                        hint(e);
                    }
                }
        }

        // the slots with a bit in may
        static ILOGS_STEP u64 slots_left(const u64* may) {
            u64 r = 0;
            for (u32 a = 0; a < NS; a += 8) {
                const __m512i v = _mm512_loadu_si512(may + a);
                r |= (u64)_mm512_test_epi64_mask(v, v) << a;
            }
            return r;
        }

        // may: the events of zone z = [base, end) that may be in the answer: inside the range of the query (part: the
        // zone is not), with every condition that is a bitmap, the filter and the lists of 3 bytes. S1: the slots that
        // are still wanted, in and out. Returns whether one is left
        ILOGS_STEP bool allowed_events(u64 z, u32 base, u32 end, bool part, u64& S1, u64* may) {
            const Query& q = sh.q;
            const Runner& R = sh.rk.R;
            const u64 N = sh.rk.N;
            memset(may, 255, sizeof(u64) * (Z / 64));
            if (part)
                for (u32 a = 0; a < NS; a++) {
                    const u64 d = base + 64ULL * a;
                    if (d + 64 <= q.f.d0 || d >= q.f.d1)
                        may[a] = 0;
                    else {
                        if (d < q.f.d0)
                            may[a] &= ~0ULL << (q.f.d0 - d);
                        if (d + 64 > q.f.d1)
                            may[a] &= ~0ULL >> (d + 64 - q.f.d1);
                    }
                }
            const u64 lw = (N + 63) / 64;
            for (auto& y : sh.must) {
                u64 v[NS];
                if (y.own && z * NS < lw)
                    memcpy(v, &y.own->w[z * NS], sizeof v);
                else
                    memset(v, 0, sizeof v);
                for (auto& b : y.m)
                    if (z < b.nz && b.count(z)) {
                        Sets::View::At at;
                        u64 t[NS];
                        b.find(z, at);
                        b.get(at, z, t);
                        for (u32 a = 0; a < NS; a++)
                            v[a] |= t[a];
                    }
                for (u32 a = 0; a < NS; a++)
                    may[a] &= y.no ? ~v[a] : v[a];
            }
            for (u64 y = ~S1; y; y &= y - 1)
                may[__builtin_ctzll(y)] = 0;
            if (!(S1 &= slots_left(may)))
                return false;
            if (sh.some && !q.f.mask(z, may))
                return false;
            if (sh.rest && gate.on) {
                u64 g[Z / 64] = {};
                for (u64 y = R.G->zone_of(base), e = R.G->zone_of(std::min<u64>(end, N) - 1); y <= e; y++)
                    if (R.cands(gate, y, base, end, cand))
                        for (auto& x : cand)
                            g[(x.d - base) >> 6] |= 1ULL << (x.d & 63);
                for (u32 a = 0; a < NS; a++)
                    may[a] &= g[a];
            }
            return (S1 &= slots_left(may)) != 0;
        }

        // high: the nq words Q of a zone, those with the highest possible scores first
        ILOGS_STEP void order_words(const Part* Q, u32 nq) {
            const std::vector<Lst>& ws = sh.ws;
            for (u32 p = 0; p < nq; p++)
                pos[Q[p].i] = p;
            u32 n = 0;
            for (u32 i : sh.first)
                if (pos[i] != ~0u) {
                    const u32 p = pos[i];
                    const float v = max[p] = ws[i].gf * most_of(Q[p].most, NS);
                    u32 y = n++;
                    for (; y && max[high[y - 1]] < v; y--)
                        high[y] = high[y - 1];
                    high[y] = p;
                    pos[i] = ~0u;
                }
        }

        // when most slots of a zone are read: where each slot is in the record of every stored word
        ILOGS_STEP void slot_places(Part* Q, u32 nq) {
            for (u32 p = 0; p < nq; p++)
                if (Q[p].r) {
                    Part& x = Q[p];
                    const u8* n = x.r + 8 + __builtin_popcountll(x.slots);
                    u32 at = (u32)(n - x.r) + __builtin_popcountll(x.slots);
                    for (u64 y = x.slots; y; y &= y - 1) {
                        x.at[__builtin_ctzll(y)] = (u16)at;
                        at += *n++;
                    }
                }
        }

        // Slot a = events [lo, hi) of a zone with words Q: the factors of every word into F, the heaviest word first,
        // with sums of 16 bits per event. Returns the events of `ok` that may reach `low`; when the words that are left
        // cannot lift any event to it, the slot is done. bound: the highest score of the slot; again: an earlier slot
        // than one before. on_disk: the pages of the factors are compared first (also_read); without it the loop
        // calls nothing
        template <bool on_disk>
        ILOGS_STEP u64 screen(Part* Q, u32 nq, float bound, u32 a, u32 lo, u32 hi, float low, u64 ok, bool again,
                              bool dense) {
            const std::vector<Lst>& ws = sh.ws;
            u8* const F = this->F;
            const u32* const high = this->high.data();
            __m512i v0 = _mm512_setzero_si512(), v1 = v0;
            const __m512i O = v0;
            u64 can = ok;
            float left = bound;
            const float thr = (float)(low / sh.unit) - 2 * nq - 2, per = (float)(1 / sh.unit);
            // the 16-byte lanes of the factors are split in halves: back in the order of the events
            const auto reach = [&](__m512i B) {
                const u64 r0 = _mm512_cmpge_epu16_mask(v0, B), r1 = _mm512_cmpge_epu16_mask(v1, B);
                return _pdep_u64(r0, 0x00FF00FF00FF00FFULL) | _pdep_u64(r1, 0xFF00FF00FF00FF00ULL);
            };
            for (u32 x = 0; x < nq && can; x++) {
                Part& p = Q[high[x]];
                if (!(p.slots >> a & 1))
                    continue;
                const Lst& l = ws[p.i];
                u8* f = F + p.i * SL;
                __m512i E;
                left -= l.gf * p.most[a];
                if (p.r) {
                    u32 b;
                    const u8* e;
                    if (dense) {
                        e = p.r + p.at[a];
                        b = p.r[8 + __builtin_popcountll(p.slots) + __builtin_popcountll(p.slots & ((1ULL << a) - 1))];
                    } else
                        e = Words::slot(p.r, p.slots, a, b);
                    if (on_disk)
                        also_read(e);
                    E = Words::factors(e, b);
                    _mm512_store_si512(f, E);
                } else {
                    _mm512_store_si512(f, O);
                    const u32* D = l.x->doc.data();
                    const u8* fa = l.x->fac.data();
                    const u32 nd = (u32)l.x->df;
                    u32 y = p.y;
                    if (again)
                        while (y && D[y - 1] >= lo)
                            y--;
                    while (y < nd && D[y] < lo)
                        y++;
                    for (; y < nd && D[y] < hi; y++)
                        f[D[y] - lo] = l.x->tf.empty() ? fa[y] : sh.rk.fac_of(*l.x, y);
                    p.y = y;
                    E = _mm512_load_si512(f);
                }
                const __m512i G = _mm512_set1_epi16((short)l.q),
                              B = _mm512_set1_epi16((short)(u16)std::max(0.f, thr - left * per));
                v0 = _mm512_add_epi16(v0, _mm512_mulhi_epu16(_mm512_unpacklo_epi8(O, E), G));
                v1 = _mm512_add_epi16(v1, _mm512_mulhi_epu16(_mm512_unpackhi_epi8(O, E), G));
                if (nq < 7 || x & 1)
                    can &= reach(B);
            }
            if (!can)
                return 0;
            return can & reach(_mm512_set1_epi16((short)(u16)std::max(0.f, thr)));
        }

        // c: the events `can` of slot a (from event lo on) that reach lim, with their scores, added in the order of
        // the words; best first
        ILOGS_STEP void exact_scores(const Part* Q, u32 nq, u32 a, u32 lo, u64 can, double lim) {
            const std::vector<Lst>& ws = sh.ws;
            const u8* const F = this->F;
            c.clear();
            for (u64 y = can; y; y &= y - 1) {
                const u32 e = __builtin_ctzll(y);
                double S = 0;
                for (u32 x = nq; x-- > 0;) {
                    const Part& p = Q[x];
                    if (p.slots >> a & 1)
                        S = std::fma(ws[p.i].g, (double)F[p.i * SL + e], S);
                }
                if (S >= lim && S > 0)
                    c.push_back({S, lo + e});
            }
            if (c.size() > 1)
                std::sort(c.begin(), c.end(), std::greater<Scored>());
        }

        // zone o (j of the 16): its slots from the newest on (from the highest bound on while the answer is not full)
        ILOGS_STEP void score_zone(int j, const std::pair<float, u32>& o) {
            const Query& q = sh.q;
            const std::vector<Lst>& ws = sh.ws;
            const float mx = sh.mx;
            double lim = sh.lead.bar.load();
            if (o.first * 1.00001f < lim)
                return;
            const u64 z = o.second;
            const u32 base = (u32)(z * Z), end = base + Z, nq = np[j];
            Part* const Q = zp + j * W0;
            zones++;
            u64 S1 = cut(j);
            if (!S1)
                return;  // rounding: these sums only have to be nearly right, as they are compared with some room
            u64 may[Z / 64];
            const bool part = base < q.f.d0 || end > q.f.d1, limits = sh.some || sh.rest || part || !sh.must.empty();
            if (limits && !allowed_events(z, base, end, part, S1, may))
                return;
            order_words(Q, nq);
            u64 back = 0;
            const bool dense = __builtin_popcountll(S1) > 8;
            if (dense)
                slot_places(Q, nq);
            while (S1) {
                lim = sh.lead.bar.load();
                u32 a;
                if (lim <= 0) {
                    a = __builtin_ctzll(S1);
                    for (u64 y = S1; y; y &= y - 1) {
                        const u32 b = __builtin_ctzll(y);
                        if (S[j][b] > S[j][a])
                            a = b;
                    }
                } else
                    a = 63 - __builtin_clzll(S1);
                S1 &= ~(1ULL << a);
                const float low = lim > 0 ? std::max(0.f, (float)(lim * 0.9999) - mx * 1e-5f) : 0;
                if (S[j][a] < low)
                    continue;
                const u32 lo = base + SL * a, hi = lo + SL;
                const u64 ok = limits ? may[a] : ~0ULL;
                const bool again = back >> a;
                back |= ~0ULL >> (63 - a);
                if (lim > 0 && S[j][a] * 0.9999f - mx * 1e-5f < lim) {
                    double S = 0;  // near the bar: the bound again, as for the zone
                    for (u32 x = nq; x-- > 0;)
                        S = std::fma(ws[Q[x].i].g, (double)Q[x].most[a], S);
                    if (S < lim || (S == lim && sh.lead.last.load() >= sh.base + hi))
                        continue;
                }
                const u64 can = __builtin_expect(g_on_disk, 0)
                                    ? screen<true>(Q, nq, S[j][a], a, lo, hi, low, ok, again, dense)
                                    : screen<false>(Q, nq, S[j][a], a, lo, hi, low, ok, again, dense);
                if (!can)
                    continue;
                exact_scores(Q, nq, a, lo, can, lim);
                sh.offer(c, t);
            }
        }

        // zones of sh.ord, 16 at a time, until none is left; false: some are at the time `end`
        bool run(double end) {
            const std::vector<std::pair<float, u32>>& ord = sh.ord;
            bool all = true;
            for (size_t o0; (all = now() < end) && (o0 = sh.next.fetch_add(A)) < ord.size();) {
                const int m = (int)std::min<size_t>(A, ord.size() - o0);
                for (int j = 0; j < m; j++)
                    read_ahead(ord[o0 + j].second);
                if (g_on_disk && o0) {  // further with every turn, so that a short ranking reads nothing in vain
                    known = std::max(known, o0 + A);
                    read_further(o0 + A + std::min<size_t>(o0, 8 * A));
                }
                for (int j = 0; j < m; j++)
                    np[j] = list_parts(j, ord[o0 + j]);
                for (int j = 0; j < m; j++)
                    if (np[j])
                        slot_bounds(j, ord[o0 + j].second);
                for (int j = 0; j < m; j++)
                    if (np[j])
                        score_zone(j, ord[o0 + j]);
            }
            sh.lead.did.fetch_add(zones);
            return all || sh.next >= ord.size();
        }
    };
#undef ILOGS_STEP

    // What a ranking needs of this segment, ready once the idf of the words are known
    std::vector<Lst> ws;
    std::vector<Must> must;
    bool lists = false, some = false, rest = false;
    float mx = 0;       // no zone has a higher bound; 0: no event can have a score
    bool fresh = true;  // no zone was looked at so far
    u32 segment = 0;    // its number, for best_of_all
    Gate gate0;
    std::unique_ptr<Scoring> scoring;
    void prepare(Leaders& lead, u64 base) {
        const Query& q = R.q;
        constexpr u32 Z = WZ;
        if (q.f.d1 <= q.f.d0)
            return;
        if (!spare_zones().empty()) {
            at = std::move(spare_zones().back());
            spare_zones().pop_back();
        }
        lists = word_lists(N / Z + 1, ws);
        if (ws.empty())
            return;
        // only the zones of the query's range count
        std::vector<float>& t = at.top16;
        std::fill(t.begin(), t.begin() + q.f.d0 / Z / 16, 0.f);
        std::fill(t.begin() + (q.f.d1 - 1) / Z / 16 + 1, t.end(), 0.f);
        __m512 m = _mm512_setzero_ps();
        for (size_t g = 0; g < t.size(); g += 16)
            m = _mm512_max_ps(m, _mm512_loadu_ps(&t[g]));
        mx = _mm512_reduce_max_ps(m);
        scoring_base = base;
        this->lead = &lead;
    }
    Leaders* lead = nullptr;
    u64 scoring_base = 0;
    // before the first zones are scored: most segments never get here
    void open() {
        if (scoring)
            return;
        bool tested;
        must = musts(rest, tested);
        some = !tested && (R.q.f.k != Filt::ALL || R.q.f.dead);
        if (rest)
            gate0 = Gate(s, R.G ? *R.G : NOGRAMS, R.q.all, R.q.none);
        const double unit = set_units(ws);
        scoring.reset(new Scoring(*this, *lead, scoring_base, unit));
    }

    // A segment that is not opened yet, and the highest score that an event of it can have (ranks.bin)
    struct Later {
        float high;
        u32 segment;
    };
    typedef std::function<void(const Later*, size_t, std::vector<Ranker*>&)> Open;
    // How many of the segments that are not opened can reach a score, about: they are counted by 1024 steps of it
    struct Reach {
        std::vector<u32> n;
        float step = 0;
        Reach(const std::vector<Later>& all, float top) : n(all.empty() ? 0 : 1025), step(1023 / top) {
            for (auto& x : all)
                n[(size_t)(x.high * step)]++;
            for (size_t i = n.size(); i-- > 1;)
                n[i - 1] += n[i];
        }
        u32 from(float y) const { return n.empty() ? 0 : n[std::min<size_t>(1024, (size_t)(y * step))]; }
    };
    // The best k events of all segments: scores are sums of weight * idf * factor / 255. The zones of all segments by
    // their highest score, a part at a time: most queries need few of them. all: prepared; later: those that `open`
    // prepares (these, how many, where to put them) when the search comes down to their highest score. stop: asked when
    // the time `until` is over, with the segments that can still have events for the answer; true: it ends without them
    static void best_of_all(std::vector<Ranker*> all, std::vector<Later> later, Leaders& lead, int T, const Open& open,
                            double until, const std::function<bool(const std::vector<u32>&)>& stop) {
        constexpr u32 OPEN = 4;  // to open a segment takes as long as so many groups of zones
        const auto none = [](const Ranker* r) {
            return r->mx <= 0;
        };
        all.erase(std::remove_if(all.begin(), all.end(), none), all.end());
        float top = 0;
        for (auto& x : later)
            top = std::max(top, x.high);
        const Reach reach(later, top);
        size_t opened = 0;  // so many of `later`
        for (auto* r : all)
            top = std::max(top, r->mx);
        if (top <= 0 || !lead.k)
            return;
        const double t0 = now();
        std::vector<std::pair<float, u32>> tmp;
        std::vector<Ranker*> more;
        float hi = 2 * top;
        for (u32 want = later.empty() ? 16 : 4; hi > 0; want *= 4) {
            float lo = (float)std::max(0., lead.bar.load()) / 1.0001f, up = std::min(hi, top * 1.0001f);
            if (lo >= hi)
                break;
            // lo: about `want` groups of zones reach it, or a few times more
            for (int i = 0; i < 12; i++) {
                const float y = (lo + up) / 2;
                const u32 before = (u32)opened, n = reach.from(y);
                u32 c = n > before ? OPEN * (n - before) : 0;
                for (size_t j = 0; j < all.size(); j++)
                    if (all[j]->mx >= y)
                        c += all[j]->groups_from(y);
                if (c < want)
                    up = y;
                else {
                    lo = y;
                    if (c <= 3 * want)
                        break;
                }
            }
            const size_t from = opened;
            opened = std::partition(later.begin() + from, later.end(), [&](const Later& x) { return x.high >= lo; }) -
                     later.begin();
            if (opened > from) {
                more.clear();
                open(&later[from], opened - from, more);
                all.insert(all.end(), more.begin(), std::remove_if(more.begin(), more.end(), none));
            }
            std::sort(all.begin(), all.end(), [](const Ranker* a, const Ranker* b) {
                return a->mx != b->mx ? a->mx > b->mx : a->scoring_base > b->scoring_base;
            });
            size_t segments = 0;
            for (; segments < all.size() && all[segments]->mx * 1.00001f >= lo; segments++) {
                Ranker& r = *all[segments];
                r.open();
                r.next_zones(lo, r.fresh ? 2 * r.mx : hi, r.scoring->ord, tmp);
                r.fresh = false;
                r.scoring->next = 0;
            }
            const auto score = [&](double end) {  // false: not all zones by then
                for (size_t j = 0; j < segments; j++) {
                    Scoring& x = *all[j]->scoring;
                    if (x.next < x.ord.size() && x.mx * 1.0001f >= lead.bar.load() && !ZoneScorer(x).run(end))
                        return false;
                }
                return true;
            };
            // several threads for what takes longer than 0.1 ms: the caller does not wait for them to wake up
            // (crew.hpp); more than 8 gain nothing. rank_par: always, for tests
            if (!score(T < 2 ? 1e300 : switches().rank_par ? 0 : t0 + cost::RANK_PARALLEL_S))
                parallel(std::min(T, 8), [&](int) { score(1e300); });
            hi = lo;
            if (now() < until)
                continue;
            const float least = (float)std::max(0., lead.bar.load()) / 1.0001f;
            std::vector<u32> left;
            for (size_t i = opened; i < later.size(); i++)
                if (later[i].high >= least)
                    left.push_back(later[i].segment);
            for (size_t j = 0; j < all.size() && all[j]->mx >= least && least < hi; j++) {
                Ranker& r = *all[j];
                r.open();
                r.next_zones(least, r.fresh ? 2 * r.mx : hi, r.scoring->ord, tmp);
                if (!r.scoring->ord.empty())
                    left.push_back(r.segment);
            }
            if (!left.empty() && stop(left))
                break;
        }
        std::sort(lead.best.begin(), lead.best.end(), std::greater<Scored>());
        if (switches().trace)
            fprintf(stderr, "[rank: %lu zones, %zu of %zu segments in %.3f ms] ", (unsigned long)lead.did.load(),
                    all.size(), all.size() + later.size() - opened, (now() - t0) * 1e3);
    }
};
}  // namespace ilogs_search
