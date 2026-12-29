// The suffixes of a text in order, without sorting repeated text again (prefix-free parsing: Boucher et al. 2019).
//
// The text is cut into phrases where its own bytes say so: before every event (0xFF) and wherever a hash of the next W
// bytes is small, every CUT-th byte or so. A phrase goes on for the W bytes after its end, so the same stretch of text
// gives the same phrases wherever it is, and most phrases occur many times. Of the distinct phrases,
//   - the order of their suffixes longer than W is that of the text there: no such suffix is the start of another, as
//     it would end with a cut within the other. Only these are compared by their bytes (0.33 per byte of agent logs);
//   - the rows of one phrase suffix are the occurrences of its phrases in the order of what follows them, the suffixes
//     of the sequence of phrases (0.03 numbers per byte).
// Two phrases with the same end share their suffixes up to where they differ. So the distinct phrases are sorted by
// their bytes read backwards ("back order"): the phrases with a given suffix are then neighbours, and so are their
// occurrences. An occurrence knows its event, so the event of a row costs no search.
// (Where they have many occurrences, the order of these is found once, not for every suffix within the end: see Group.)
//
// The sequence of phrases repeats itself as the text does, so its suffixes are put in order in the same way: the ranks
// of the phrases, 4 bytes each with the highest first, are a text again (`unit` 4), about an eighth as long in phrases.
//
// The phrase suffixes are sorted in many small buckets, each by one thread within its own cache: a bucket holds those
// between two of the strings of 10 bytes that a sample gave. A suffix goes to its bucket with 8 of its bytes, read
// while the phrases are gone through in order, so that the text is read again only for suffixes that share more. The
// rows of a bucket (their BWT, stored places, events and frequent strings) are read off as soon as it is sorted.
#pragma once
#include "libsais.h"
#include "prefixes.hpp"
#include "strsort.hpp"
#include <array>
#include <atomic>
#include <malloc.h>
#include <memory>
#include <parallel/algorithm>

namespace ilogs_search {

struct Phrases {
    static constexpr u32 W = 16, CUT = 32;
    static constexpr u64 FEW = 1 << 25;  // a sequence of fewer phrases is sorted by libsais
    static constexpr u64 LONG = 1024;    // the suffixes of phrases from this length on are put in order once: long_ones
    static_assert(LONG >= 255);          // (what suffixes of these share is not known better than 255: see share)
    static constexpr u64 PLACE = (1ULL << 56) - 1;
    static constexpr u64 PAIRS = 65536;
    static constexpr u64 BUCKET = 1 << 15;  // suffixes per bucket, about
    static constexpr u64 HUGE = 1 << 20;    // a bucket of more is sorted and read by all threads
    static constexpr u64 STEP = 1 << 14;    // suffixes of it that one thread reads at a time
    static constexpr u64 TASK = 1 << 20;    // rows that one thread reads at a time
    static constexpr u64 OFTEN = 1 << 12;   // phrases with an end in common and so many rows are put in order once
    static constexpr u32 HAVE = 32;         // a phrase with so many occurrences keeps what follows them in common
    static constexpr u32 CAP = Prefixes::CAP;
    static constexpr u32 ROOM = 1 << 16;  // libsais is faster with some room after its result

    // An occurrence of a phrase
    struct Occurrence {
        u64 x;  // where it ends (with the W bytes): 43 bits | bytes after it that the one before shares: 13 | the
                // byte before it: 8
        u32 event;
        u32 rank;  // of what follows it
        static constexpr u64 END = (1ULL << 43) - 1, SAME = 8191ULL << 43;
        u64 end() const { return x & END; }
        u32 same() const { return x >> 43 & 8191; }
        u8 before() const { return x >> 56; }
        void set_same(u32 k) { x = (x & ~SAME) | (u64)k << 43; }
        void set_before(u8 c) { x = (x & (END | SAME)) | (u64)c << 56; }
    };
    // A distinct phrase
    struct Phrase {
        Occurrence only;  // the only occurrence; if there are more, only `end` counts (of any of them)
        u32 length, at;   // at: the first of its occurrences in `occ`, which has those of phrases with two or more
    };
    // A phrase suffix: with it goes all that its rows need, as far as it fits, so that the phrases are not looked up
    // once more for most of them
    struct Ref {
        enum Kind { ONE, SOME, MANY, MIXED };  // one row; up to 254, or more, all of one phrase; of several phrases
        static constexpr u8 WHOLE = 0xFE;      // instead of the byte before it, if it is the phrase; not in the text
        u64 a;  // its place in the text (one of them): 43 | the byte before it: 8 | kind: 2 | length >> 25: 6
        u64 b;  // ONE: event. SOME: first occurrence: 31 | length: 25 | rows: 8. Else: phrase: 31 | length: 25
        static u64 place(u64 a) { return a & Occurrence::END; }
        u64 place() const { return place(a); }
        u8 before() const { return a >> 43; }
        Kind kind() const { return (Kind)(a >> 51 & 3); }
        u32 event() const { return (u32)b; }
        u32 number() const { return b & 0x7FFFFFFF; }
        u32 length() const { return (b >> 31 & 0x1FFFFFF) | (u32)(a >> 53) << 25; }
        u32 some() const { return b >> 56; }
    };

    template <class X> using Big = Zeros<X>;

    const u8* const T;  // zeros after its end, for 128 bytes
    const u64 n;
    const int threads;
    const u32 unit;      // bytes per symbol: 1, or 4; only what starts at a multiple of it counts
    u64 m = 0, d = 0;    // phrases, distinct ones
    Big<u64> start;      // of every phrase | the byte before << 56
    Big<u32> event, id;  // its event; its number: any below m, then in back order
    Big<Phrase> phrase;  // the distinct phrases, in back order
    Big<u32> common;     // what each shares with the one before (from the end)
    Big<Occurrence> occ;
    // The buckets of a pair of first bytes: from[pair] and on; split: the 8 bytes after the pair that each starts with.
    // The suffixes are listed in a few ranges of pairs, one after the other in the same memory
    std::vector<u32> from, range;
    std::vector<u64> split;
    // The phrases that are LONG; by place, where each ends in the text and k: its suffix of l units is number k + l;
    // and the order of the suffixes with these numbers
    std::vector<u32> longs;
    std::vector<std::pair<u64, int64_t>> long_at;
    Big<u32> long_order;

    Phrases(const u8* T, u64 n, int threads, u32 unit = 1) : T(T), n(n), threads(threads), unit(unit) {}

    // the strings to sort
    struct Whole {
        static constexpr bool BACK = false, SHARED = false;
        static constexpr u64 MOST = ~0ULL >> 1;
        const u8* T;
        const u64* start;
        void fetch(u64 r) const { __builtin_prefetch(start + r); }
        u64 at(u64 r) const { return start[r] & PLACE; }
        u64 order(u64) const { return 0; }
    };
    struct Backwards {
        static constexpr bool BACK = true, SHARED = false;
        static constexpr u64 MOST = ~0ULL >> 1;
        const u8* T;
        const u64* start;
        void fetch(u64 r) const { __builtin_prefetch(start + r + 1); }
        u64 at(u64 r) const { return (start[r + 1] & PLACE) + W; }
        u64 order(u64) const { return 0; }
    };
    struct Suffix {
        static constexpr bool BACK = false, SHARED = true;
        static constexpr u64 MOST = LONG;
        const u8* T;
        const Phrases& p;
        void fetch(u64) const {}
        u64 at(u64 r) const { return Ref::place(r); }
        u64 order(u64 r) const {
            // the first long phrase that ends after it (the one before may go on for W bytes there)
            const u64 at = Ref::place(r);
            const auto x = std::upper_bound(p.long_at.begin(), p.long_at.end(), std::make_pair(at + W, INT64_MAX));
            return p.long_order[x->second + (int64_t)((x->first - at) / p.unit)];
        }
    };
    template <class S> void sort_all(const S& s, u64* a, u64 k) const {
        const StringSort<S> sorter(s, a);
#pragma omp parallel num_threads(threads)
#pragma omp single
        sorter.sort(a, k, 0);
    }

    static u64 mix(u64 h, u64 x) {
        h = (h ^ x) * 0x9FB21C651E98DF25ULL;
        return h ^ h >> 32;
    }

    // whether the W bytes at p repeat after 8 or fewer (of any unit). No phrase starts there: a long run of one byte
    // would be cut at every byte
    bool repeats(const u8* p) const {
        const __m128i x = _mm_loadu_si128((const __m128i*)p);
        for (u32 s = unit; s <= 8; s += unit)
            if (const u32 all = (1u << (W - s)) - 1;
                (_mm_movemask_epi8(_mm_cmpeq_epi8(x, _mm_loadu_si128((const __m128i*)(p + s)))) & all) == all)
                return true;
        return false;
    }

    // 1. the phrases, about `every` units long, and their hashes to `hash`
    void cut(Big<u64>& hash, u64 every) {
        u32 G[256];
        u64 x = 88172645463325252ULL;
        for (u32& g : G) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            g = x >> 16;
        }
        const u32 least = ~0u / every * unit;
        constexpr u64 C = 1 << 24;
        const u64 nc = (n + C - 1) / C;
        struct Part {
            std::vector<u64> start, hash;
            std::vector<u32> event;
            u32 events = 0;
        };
        std::vector<Part> part(nc);
        // the phrases that start in [c * C, (c + 1) * C)
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u64 c = 0; c < nc; c++) {
            const u64 a = c * C, e = std::min(n, a + C);
            Part& o = part[c];
            for (auto* v : {&o.start, &o.hash})
                v->reserve(C / every * 5 / 4);
            o.event.reserve(C / every * 5 / 4);
            u32 g = 0;  // the last bits of a byte leave it after W bytes
            for (u32 k = 0; k + 1 < W; k++)
                g = (g << 2) + G[T[a + k]];
            u64 h = 0;
            for (u64 i = a;; i += unit) {
                u32 symbol = T[i];
                if (unit == 4) {
                    memcpy(&symbol, T + i, 4);
                    g = mix(1, symbol) >> 32;
                } else if (i < n)
                    g = (g << 2) + G[T[i + W - 1]];
                if (i >= n || T[i] == 0xFF || (g < least && !repeats(T + i))) {
                    if (!o.start.empty()) {
                        u64 w[2];
                        memcpy(w, T + i, W);
                        o.hash.push_back(mix(mix(h, w[0]), w[1]));
                    }
                    if (i >= e)
                        break;
                    h = 0x9E3779B97F4A7C15ULL;
                    o.events += T[i] == 0xFF;
                    o.start.push_back(i | (u64)T[i ? i - 1 : n - 1] << 56);
                    o.event.push_back(o.events);
                }
                if (i >= e && o.start.empty())
                    break;
                h = mix(h, symbol);
            }
        }
        std::vector<u64> pa(nc + 1, 0), ea(nc + 1, 0);
        for (u64 c = 0; c < nc; c++) {
            pa[c + 1] = pa[c] + part[c].start.size();
            ea[c + 1] = ea[c] + part[c].events;
        }
        m = pa[nc];
        start.make(m + 1);
        event.make(m);
        hash.make(m);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u64 c = 0; c < nc; c++) {
            Part& o = part[c];
            std::copy(o.start.begin(), o.start.end(), start + pa[c]);
            std::copy(o.hash.begin(), o.hash.end(), hash + pa[c]);
            for (size_t k = 0; k < o.event.size(); k++)
                event[pa[c] + k] = (u32)(ea[c] + o.event[k] - 1);
            o = Part();
        }
        malloc_trim(0);  // (half as much as the text)
        start[m] = n;
    }
    u64 begin(u64 i) const { return start[i] & PLACE; }

    // where the items of every bucket go if P parts of the input are written side by side, from counts per part
    static std::vector<u64> places(std::vector<std::vector<u64>>& count, u64 buckets) {
        std::vector<u64> at(buckets + 1);
        u64 z = 0;
        for (u64 b = 0; b < buckets; b++) {
            at[b] = z;
            for (auto& c : count)
                z += std::exchange(c[b], z);
        }
        at[buckets] = z;
        return at;
    }

    // 2. the distinct phrases: `id` is any number of its own; an occurrence of each, and how many there are (by id).
    // Equal hashes are not enough: the bytes are compared
    void distinct(Big<u64>& hash, Big<u64>& one, Big<u32>& many) {
        constexpr u64 SH = 4096;
        struct Item {
            u64 hash, i;
        };
        Big<Item> item;
        item.make(m);
        id.make(m);
        const u64 P = threads * 4;
        std::vector<std::vector<u64>> count(P, std::vector<u64>(SH, 0));
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u64 p = 0; p < P; p++)
            for (u64 i = m * p / P; i < m * (p + 1) / P; i++)
                count[p][hash[i] >> 52]++;
        const std::vector<u64> sh = places(count, SH);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u64 p = 0; p < P; p++)
            for (u64 i = m * p / P; i < m * (p + 1) / P; i++)
                item[count[p][hash[i] >> 52]++] = {hash[i], i};
        hash.drop();
        many.make(m);
        std::vector<std::vector<u64>> first(SH);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u64 s = 0; s < SH; s++) {
            const Item* x = item + sh[s];
            const u64 k = sh[s + 1] - sh[s];
            u64 size = 64;
            while (size < 2 * k)
                size *= 2;
            std::vector<u32> table(size, ~0u);
            std::vector<u64> hashes;
            u32* const times = many + sh[s];
            for (u64 j = 0; j < k; j++) {
                if (j + 16 < k) {
                    __builtin_prefetch(start + x[j + 16].i);
                    __builtin_prefetch(id + x[j + 16].i, 1);
                }
                if (j + 8 < k)
                    __builtin_prefetch(T + begin(x[j + 8].i));
                const u64 i = x[j].i, a = begin(i), l = begin(i + 1) + W - a;
                for (u64 y = x[j].hash & (size - 1);; y = (y + 1) & (size - 1)) {
                    const u32 r = table[y];
                    if (r == ~0u) {
                        table[y] = (u32)hashes.size();
                        id[i] = (u32)(sh[s] + hashes.size());
                        times[hashes.size()] = 1;
                        hashes.push_back(x[j].hash);
                        first[s].push_back(i);
                        break;
                    }
                    if (hashes[r] == x[j].hash) {
                        const u64 o = first[s][r], b = begin(o);
                        if (begin(o + 1) + W - b == l && !memcmp(T + a, T + b, l)) {
                            id[i] = (u32)(sh[s] + r);
                            times[r]++;
                            break;
                        }
                    }
                }
            }
        }
        std::vector<u64> to(SH + 1, 0);
        for (u64 s = 0; s < SH; s++)
            to[s + 1] = to[s] + first[s].size();
        d = to[SH];
        one.make(d);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u64 s = 0; s < SH; s++)
            std::copy(first[s].begin(), first[s].end(), one + to[s]);
    }

    // 3. the sequence of phrases as their ranks (for its suffixes), then all about the distinct phrases in back order;
    // false: too long a phrase
    bool order(const Big<u64>& one, const Big<u32>& many, Big<int32_t>& sequence) {
        constexpr u64 AHEAD = 24;
        Big<u64> a;
        struct Rank {
            u32 order, back;
        };
        Big<Rank> rank;  // by id
        a.make(d);
        rank.make(m);
        const auto sorted = [&](const auto& strings, u32 Rank::* which) {
#pragma omp parallel for schedule(static) num_threads(threads)
            for (u64 i = 0; i < d; i++)
                a[i] = one[i];
            sort_all(strings, a, d);
#pragma omp parallel for schedule(static) num_threads(threads)
            for (u64 i = 0; i < d; i++) {
                if (i + 2 * AHEAD < d)
                    __builtin_prefetch(id + a[i + 2 * AHEAD]);
                if (i + AHEAD < d)
                    __builtin_prefetch(rank + id[a[i + AHEAD]], 1);
                rank[id[a[i]]].*which = (u32)i;
            }
        };
        sorted(Whole{T, start}, &Rank::order);
        sorted(Backwards{T, start}, &Rank::back);
        phrase.make(d + 1);
        common.make(d + 1);
        std::atomic<bool> ok{true};
#pragma omp parallel for schedule(static) num_threads(threads)
        for (u64 i = 0; i < d; i++) {
            if (i + 2 * AHEAD < d) {
                __builtin_prefetch(id + a[i + 2 * AHEAD]);
                __builtin_prefetch(start + a[i + 2 * AHEAD]);
            }
            if (i + AHEAD < d)
                __builtin_prefetch(many + id[a[i + AHEAD]]);
            const u64 x = begin(a[i]), l = begin(a[i] + 1) + W - x;
            if (l >> 31)
                ok = false;
            const u32 k = many[id[a[i]]];
            phrase[i] = {{x + l, 0, 0}, (u32)l, k > 1 ? k : 0};
        }
        std::vector<u64> before(threads * 4 + 1, 0);
        const u64 P = threads * 4;
#pragma omp parallel for schedule(static) num_threads(threads)
        for (u64 p = 0; p < P; p++)
            for (u64 i = d * p / P; i < d * (p + 1) / P; i++)
                before[p + 1] += phrase[i].at;
        for (u64 p = 0; p < P; p++)
            before[p + 1] += before[p];
#pragma omp parallel for schedule(static) num_threads(threads)
        for (u64 p = 0; p < P; p++)
            for (u64 i = d * p / P, z = before[p]; i < d * (p + 1) / P; i++)
                z += std::exchange(phrase[i].at, (u32)z);
        const u64 z = before[P];
        phrase[d] = {{0, 0, 0}, 0, (u32)z};
        common[0] = common[d] = 0;
#pragma omp parallel for schedule(dynamic, 4096) num_threads(threads)
        for (u64 i = 1; i < d; i++) {
            if (i + 16 < d)
                __builtin_prefetch(T + phrase[i + 16].only.end() - 32);
            const u8 *x = T + phrase[i].only.end() - 1, *y = T + phrase[i - 1].only.end() - 1;
            const u32 most = std::min(phrase[i].length, phrase[i - 1].length);
            u32 l = 0;
            while (l < most && x[-(int64_t)l] == y[-(int64_t)l])
                l++;
            common[i] = l;
        }
        sequence.make(m);
#pragma omp parallel for schedule(static) num_threads(threads)
        for (u64 i = 0; i < m; i++) {
            if (i + AHEAD < m)
                __builtin_prefetch(rank + id[i + AHEAD]);
            const Rank r = rank[id[i]];
            sequence[i] = (int32_t)r.order;
            id[i] = r.back;
        }
        return ok;
    }

    // for every occurrence of a phrase the rank of what follows it: of the suffix of the sequence of phrases there; the
    // last one has 0
    void rank_sequence(Big<int32_t>& sequence, Big<u32>& next) const {
        next.make(m);
        next[m - 1] = 0;
        // f(set) for many (row, place in the sequence), place > 0: writes that wait for memory side by side
        struct Set {
            u32* const next;
            std::array<std::pair<u32*, u32>, 32> late{};
            u32 i = 0, none = 0;
            explicit Set(u32* next) : next(next) {
                for (auto& x : late)
                    x.first = &none;
            }
            void operator()(u64 row, u64 at) {
                auto& x = late[i++ % late.size()];
                *x.first = x.second;
                x = {next + at - 1, (u32)row + 1};
                __builtin_prefetch(x.first, 1);
            }
            ~Set() {
                for (auto& x : late)
                    *x.first = x.second;
            }
        };
        if (m >= FEW) {
            // as a text. It starts with a symbol that is greater than all others and starts a phrase, as an event does
            Big<u8> text;
            text.make((m + 1) * 4 + 128);
            memset(text, 0, 4);
            memset(text + (m + 1) * 4, 0, 128);
            text[0] = 0xFF;
#pragma omp parallel for schedule(static) num_threads(threads)
            for (u64 i = 0; i < m; i++) {
                const u32 x = __builtin_bswap32((u32)sequence[i]);
                memcpy(text + 4 * (i + 1), &x, 4);
            }
            Phrases p(text, (m + 1) * 4, threads, 4);
            if (p.sort()) {
                sequence.drop();
                p.walk(nullptr, [&](u64) {
                    return [set = std::make_unique<Set>(next)](u64 row, u64 k, const Occurrence* o, int, u32 l, u64) {
                        for (u64 j = 0; j < k; j++)
                            if (const u64 at = (o[j].end() - l) / 4; at > 1)
                                (*set)(row + j, at - 1);
                    };
                });
                return;
            }
        }
        Big<int32_t> sa;
        sa.make(m + ROOM);
        if (libsais_int_omp(sequence, sa, (int32_t)m, (int32_t)d, ROOM, threads))
            throw std::runtime_error("libsais");
        sequence.drop();
#pragma omp parallel num_threads(threads)
        {
            Set set(next);
#pragma omp for schedule(static)
            for (u64 j = 0; j < m; j++)
                if (sa[j])
                    set(j, sa[j]);
        }
    }

    // 4. the occurrences of every phrase, in the order of what follows
    void occurrences(Big<int32_t>& sequence) {
        const u64 B = std::min<u64>(4096, d), P = threads * 4;
        Big<u32> next;
        rank_sequence(sequence, next);
#pragma pack(push, 4)
        struct Item {
            Occurrence o;
            u32 q;
        };
#pragma pack(pop)
        Big<Item> item;
        item.make(m);
        const auto bucket = [&](u64 q) {
            return q * B / d;
        };
        std::vector<std::vector<u64>> count(P, std::vector<u64>(B, 0));
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u64 p = 0; p < P; p++)
            for (u64 i = m * p / P; i < m * (p + 1) / P; i++)
                count[p][bucket(id[i])]++;
        const std::vector<u64> to = places(count, B);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u64 p = 0; p < P; p++)
            for (u64 i = m * p / P; i < m * (p + 1) / P; i++)
                item[count[p][bucket(id[i])]++] = {{(begin(i + 1) + W) | start[i] >> 56 << 56, event[i], next[i]},
                                                   id[i]};
        next.drop();
        id.drop();
        start.drop();
        event.drop();
        occ.make(phrase[d].at);
        const auto facts = [&](u64 q, std::vector<u64>& ends, std::vector<uint16_t>& same) {
            const u32 k = phrase[q + 1].at - phrase[q].at;
            if (k < HAVE || unit > 1)  // (for the strings)
                return;
            Occurrence* const o = occ + phrase[q].at;
            if (ends.size() < k) {
                ends.resize(k * 2);
                same.resize(k * 2);
            }
            for (u32 j = 0; j < k; j++)
                ends[j] = o[j].end();
            shared(ends.data(), k, same.data());
            for (u32 j = 1; j < k; j++)
                o[j].set_same(same[j]);
        };
        const auto less = [](const Occurrence& x, const Occurrence& y) {
            return x.rank < y.rank;
        };
        std::vector<u32> large;  // phrases with very many
#pragma omp parallel num_threads(threads)
        {
            std::vector<u32> have;
            std::vector<u64> ends, k, v, tk, tv;
            std::vector<Occurrence> t;
            std::vector<uint16_t> same;
#pragma omp for schedule(dynamic, 1)
            for (u64 b = 0; b < B; b++) {
                const u64 lo = (d * b + B - 1) / B, hi = (d * (b + 1) + B - 1) / B;
                have.assign(hi - lo, 0);
                for (u64 j = to[b]; j < to[b + 1]; j++) {
                    const Item& x = item[j];
                    Phrase& p = phrase[x.q];
                    if (p.at == (&p)[1].at)
                        p.only = x.o;
                    else
                        occ[p.at + have[x.q - lo]++] = x.o;
                }
                for (u64 q = lo; q < hi; q++) {
                    const u32 n = have[q - lo];
                    if (n < 2)
                        continue;
                    Occurrence* const o = occ + phrase[q].at;
                    if (n == 2) {
                        if (o[1].rank < o[0].rank)
                            std::swap(o[0], o[1]);
                    } else if (n < 32)
                        std::sort(o, o + n, less);
                    else if (n >> 20) {
#pragma omp critical
                        large.push_back((u32)q);
                        continue;
                    } else {
                        if (k.size() < n + 16)
                            for (auto* x : {&k, &v, &tk, &tv})
                                x->resize(2 * n + 16);
                        for (u32 j = 0; j < n; j++) {
                            k[j] = o[j].rank;
                            v[j] = j;
                        }
                        PairSort::sort(k.data(), v.data(), n, tk.data(), tv.data());
                        t.assign(o, o + n);
                        for (u32 j = 0; j < n; j++)
                            o[j] = t[v[j]];
                    }
                    facts(q, ends, same);
                }
            }
        }
        for (u32 q : large)
            __gnu_parallel::sort(occ + phrase[q].at, occ + phrase[q + 1].at, less);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (size_t i = 0; i < large.size(); i++) {
            std::vector<u64> ends;
            std::vector<uint16_t> same;
            facts(large[i], ends, same);
        }
    }

    u32 equal(u64 a, u64 b, u32 from, u32 most) const {  // bytes that the text at a and b shares, `from` or more
        for (u32 k = from; k < most; k += 64) {
            if (std::max(a, b) + k >= n)
                return std::min(k, most);
            const u64 x = _mm512_cmpneq_epi8_mask(_mm512_loadu_si512(T + a + k), _mm512_loadu_si512(T + b + k));
            if (x)
                return std::min(most, k + (u32)__builtin_ctzll(x));
        }
        return most;
    }
    // k rows in order whose texts from a[j] on follow equal ones: same[j], j > 0: the bytes that row j shares with the
    // row before from there on; right up to START_LENS and to the depth of the nodes around it. Nodes hold two
    // neighbours of the rows that are multiples of GAP, which bounds their depth (see prefixes.hpp)
    void shared(const u64* a, u64 k, uint16_t* same) const {
        constexpr u64 GAP = Prefixes::GAP, FEW = 16;
        const auto gap = [&](u64 g) {
            return (g + 1) * GAP < k ? equal(a[g * GAP], a[(g + 1) * GAP], 0, CAP) : 0;
        };
        u32 before = 0, here = gap(0);
        for (u64 g = 0; g * GAP < k; g++) {
            const u32 after = gap(g + 1), most = std::max(W, std::max(before, std::max(here, after)));
            for (u64 x = g * GAP, e = std::min(k - 1, x + GAP); x < e; x += FEW) {
                const u64 z = std::min(e, x + FEW);
                for (u64 j = z; j < std::min(k, z + FEW); j++)
                    __builtin_prefetch(T + a[j]);
                const u32 all = equal(a[x], a[z], here, most);
                for (u64 j = x + 1; j <= z; j++)
                    same[j] = (uint16_t)(all >= most ? most : equal(a[j - 1], a[j], all, most));
            }
            before = here;
            here = after;
        }
    }

    u32 times(u64 q) const { return std::max(1u, phrase[q + 1].at - phrase[q].at); }
    const Occurrence* first(u64 q) const {  // the occurrences of phrase q
        const Phrase& p = phrase[q];
        return p.at == (&p)[1].at ? &p.only : occ + p.at;
    }
    // f(pair of bytes, the 8 bytes after it, suffix) for the suffixes of phrase q that start with pairs lo to hi
    template <class F> void each_suffix(u64 q, u32 lo, u32 hi, F f) const {
        const Phrase& p = phrase[q];
        const u32 l = p.length, next = common[q + 1], i0 = std::max(common[q], W) / unit * unit + unit;
        const u8 *const e = T + p.only.end(), *const s = e - l;
        const u32 k = times(q);
        const auto one = [&](u32 o) {
            const u32 i = l - o;
            u64 key;
            memcpy(&key, s + o + 2, 8);
            const Ref::Kind kind = next >= i ? Ref::MIXED : k == 1 ? Ref::ONE : k < 255 ? Ref::SOME : Ref::MANY;
            const u8 before = o ? s[o - 1] : kind == Ref::ONE ? p.only.before() : Ref::WHOLE;
            f((u32)s[o] << 8 | s[o + 1], __builtin_bswap64(key),
              Ref{(p.only.end() - i) | (u64)before << 43 | (u64)kind << 51 | (u64)(i >> 25) << 53,
                  kind == Ref::ONE    ? p.only.event
                  : kind == Ref::SOME ? p.at | (u64)(i & 0x1FFFFFF) << 31 | (u64)k << 56
                                      : q | (u64)(i & 0x1FFFFFF) << 31});
        };
        if (l < i0)
            return;
        const u32 many = l - i0 + 1;
        if (unit > 1) {
            for (u32 o = 0; o < many; o += unit)
                if (const u32 pair = (u32)s[o] << 8 | s[o + 1]; pair >= lo && pair <= hi)
                    one(o);
            return;
        }
        const __m512i a1 = _mm512_set1_epi8((char)(lo >> 8)), a2 = _mm512_set1_epi8((char)lo),
                      b1 = _mm512_set1_epi8((char)(hi >> 8)), b2 = _mm512_set1_epi8((char)hi);
        for (u32 o = 0; o < many; o += 64) {
            const __m512i x = _mm512_loadu_si512(s + o), y = _mm512_loadu_si512(s + o + 1);
            u64 m = (_mm512_cmpgt_epu8_mask(x, a1) | (_mm512_cmpeq_epi8_mask(x, a1) & _mm512_cmpge_epu8_mask(y, a2))) &
                    (_mm512_cmplt_epu8_mask(x, b1) | (_mm512_cmpeq_epi8_mask(x, b1) & _mm512_cmple_epu8_mask(y, b2)));
            if (many - o < 64)
                m &= (1ULL << (many - o)) - 1;
            for (; m; m &= m - 1)
                one(o + __builtin_ctzll(m));
        }
    }
    // 5. the buckets and the ranges, from the suffixes of some phrases
    void plan() {
        constexpr u64 PER = 32;  // suffixes of the sample per bucket
        struct Some {
            u64 key;
            u32 pair;
            bool operator<(const Some& x) const { return pair != x.pair ? pair < x.pair : key < x.key; }
        };
        const u64 every = std::max<u64>(1, std::min<u64>(BUCKET / PER, d >> 12));
        std::vector<std::vector<Some>> part(threads);
#pragma omp parallel for schedule(static, 1) num_threads(threads)
        for (int t = 0; t < threads; t++)
            for (u64 i = d / every * t / threads; i < d / every * (t + 1) / threads; i++)
                if (const u64 q = i * every + mix(1, i) % every; phrase[q].length < LONG)
                    each_suffix(q, 0, PAIRS - 1, [&](u32 pair, u64 key, Ref) { part[t].push_back({key, pair}); });
        // of the long ones some suffixes of each, as one may have many
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u32 q : longs) {
            const u8 *const e = T + phrase[q].only.end(), *s = e - phrase[q].length + mix(1, q) % every * unit;
            for (; s + std::max(common[q], W) < e; s += every * unit) {
                u64 key;
                memcpy(&key, s + 2, 8);
                part[omp_get_thread_num()].push_back({__builtin_bswap64(key), (u32)s[0] << 8 | s[1]});
            }
        }
        std::vector<Some> some;
        for (auto& p : part)
            some.insert(some.end(), p.begin(), p.end());
        __gnu_parallel::sort(some.begin(), some.end());
        const u64 all = some.size() * every, per = std::max<u64>(1, BUCKET / every);
        from.assign(1, 0);
        range.assign(1, 0);
        split.clear();
        u64 i = 0, in_range = 0, before = 0;
        // What was read off takes memory (the BWT, events and strings), and every range costs a look at all phrases. So
        // the first ranges are the largest
        const auto most = [&] {
            const double bytes = (1.8 - 1.2 * before / (some.size() + 1)) * n;
            return std::max(bytes, 6e9) / sizeof(Listed) / every;
        };
        for (u64 b = 0; b < PAIRS; b++) {
            split.push_back(0);
            const u64 a = i;
            for (; i < some.size() && some[i].pair == b; i++)
                if (i > a && (i - a) % per == 0 && some[i].key > split.back())
                    split.push_back(some[i].key);
            from.push_back((u32)split.size());
            in_range += i - a;
            if (b + 1 == PAIRS || in_range > most()) {
                range.push_back((u32)b + 1);
                before += in_range;
                in_range = 0;
            }
        }
        printf("[stat] phrase suffixes, about %llu in %zu buckets, %zu ranges\n", (unsigned long long)all, split.size(),
               range.size() - 1);
    }
    u32 bucket(u32 pair, u64 key) const {
        const u64* x = &split[from[pair]];
        for (u32 k = from[pair + 1] - from[pair]; k > 1; k -= k / 2)
            x += x[k / 2] <= key ? k / 2 : 0;
        return (u32)(x - split.data());
    }

    // The suffixes per bucket, as threads list them: every thread has a chain of small pieces for each bucket
    struct Listed {
        u64 key;
        Ref ref;
    };
    struct Lists {
        static constexpr u64 PIECE = 1024, TAKE = 1 << 24;  // bytes; a piece starts with where the one before ends
        static constexpr u64 HEAD = PIECE % sizeof(Listed);
        static_assert(HEAD >= 8);
        std::mutex mu;
        std::vector<u8*> all;
        size_t used = 0;
        struct alignas(128) Thread {
            Lists& to;
            u8 *at = nullptr, *end = nullptr;
            struct List {
                Listed* last;  // where the next one goes, or null
                u64 rows;
            };
            std::vector<List> of;  // per bucket
            explicit Thread(Lists& to) : to(to) {}
            void start(size_t buckets) {
                at = end = nullptr;
                of.assign(buckets, {nullptr, 0});
            }
            void put(u32 b, const Listed& x, u64 k) {
                Listed* p = of[b].last;
                if (((u64)p & (PIECE - 1)) == 0) {  // none yet, or the piece is full
                    if (at == end) {
                        at = to.take();
                        get_pages(at, TAKE);
                        end = at + TAKE;
                    }
                    u8* const q = at;
                    at += PIECE;
                    memcpy(q, &p, 8);
                    p = (Listed*)(q + HEAD);
                }
                *p = x;
                of[b].last = p + 1;
                of[b].rows += k;
            }
            // f(items, how many) for the pieces of bucket b, the last one first
            template <class F> void each(u32 b, F f) const {
                for (const Listed* e = of[b].last; e;) {
                    const u8* const p = (const u8*)(((u64)e - 1) & ~(PIECE - 1));
                    f((const Listed*)(p + HEAD), (u64)(e - (const Listed*)(p + HEAD)));
                    memcpy(&e, p, 8);
                }
            }
        };
        u8* take() {
            std::unique_lock<std::mutex> l(mu);
            if (used < all.size())
                return all[used++];
            // many at a time: all threads wait while the system finds room for one
            constexpr u64 MANY = 256;
            u8* const p = big_alloc(MANY * TAKE);
            for (u64 i = 0; i < MANY; i++)
                all.push_back(p + i * TAKE);
            return all[used++];
        }
        void give_back() {  // what this range does not use
            by_few(all.size() - used, PAGE_THREADS / 2, [&](u64 i) { madvise(all[used + i], TAKE, MADV_DONTNEED); });
        }
        ~Lists() {
            by_few(all.size(), PAGE_THREADS / 2, [&](u64 i) { big_free(all[i], TAKE); });
        }
    };
    // The suffixes of the long phrases share much with each other (runs of one byte, short periods), so they are put in
    // order once: by their first 8 bytes, then by 24, 72 and so on, as what follows the first k bytes of one is another
    // of them, and so is what follows 2 k (prefix doubling). A phrase adds only the suffixes that the long one before
    // it in back order does not have: many runs with the same end take as much as the longest. False: too many
    bool long_ones() {
#pragma omp parallel num_threads(threads)
        {
            std::vector<u32> own;
#pragma omp for schedule(static) nowait
            for (u64 q = 0; q < d; q++)
                if (phrase[q].length >= LONG)
                    own.push_back((u32)q);
#pragma omp critical
            longs.insert(longs.end(), own.begin(), own.end());
        }
        std::sort(longs.begin(), longs.end());
        const u64 L = longs.size();
        std::vector<u32> same(L, 0);  // units at the end that it has in common with the one before
#pragma omp parallel for schedule(dynamic, 64) num_threads(threads)
        for (u64 j = 1; j < L; j++)
            same[j] = *std::min_element(common + longs[j - 1] + 1, common + longs[j] + 1) / unit;
        // numbers from 1 on; 0 is the end of a phrase
        u64 z = 0;
        std::vector<int64_t> base(L);
        std::vector<u32> first(L), on;  // what follows the first unit of its first own suffix; phrases that go on
        for (u64 j = 0; j < L; j++) {
            while (!on.empty() && same[on.back()] >= same[j])
                on.pop_back();
            first[j] = on.empty() ? 0 : (u32)(base[on.back()] + same[j]);
            on.push_back((u32)j);
            base[j] = (int64_t)z - same[j];
            z += phrase[longs[j]].length / unit - same[j];
            long_at.push_back({phrase[longs[j]].only.end(), base[j]});
        }
        std::sort(long_at.begin(), long_at.end());
        if (z >> 32)
            return false;
        if (!z)
            return true;
        struct Part {
            u64 at, n;
        };
        constexpr u64 FEW = 1 << 20;  // are sorted by one thread
        Big<u32>& rank = long_order;  // 1 + how many are smaller
        Big<u32> next, then;          // what follows the first k units of each
        Big<u64> key, id, k1, i1;
        for (auto* x : {&rank, &next, &then})
            x->make(z + 1);
        for (auto* x : {&key, &id, &k1, &i1})
            x->make(z + 16);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u64 j = 0; j < L; j++) {
            const Phrase& p = phrase[longs[j]];
            for (u64 i = same[j] + 1, x = base[j] + i; i <= p.length / unit; i++, x++) {
                next[x] = i == same[j] + 1 ? first[j] : (u32)(x - 1);
                memcpy(&key[x - 1], T + p.only.end() - i * unit, 8);
                key[x - 1] = __builtin_bswap64(key[x - 1]);
                id[x - 1] = x;
            }
        }
        const auto follow = [&](Big<u32>& to, const Big<u32>& a, const Big<u32>& b) {
#pragma omp parallel for schedule(static) num_threads(threads)
            for (u64 x = 1; x <= z; x++)
                to[x] = a[b[x]];
        };
        for (u32 k = unit; k < 8; k *= 2) {
            follow(then, next, next);
            std::swap(next.p, then.p);
        }
        std::vector<Part> open{{0, z}}, large, small;  // those that share all bytes so far
        for (bool ends = false;; ends = true) {
            // equal ones still differ, except those whose phrases have ended (key 0): one of these is the start of the
            // other, and such suffixes are never compared
            const auto again = [&](u64 i, u64 e) {
                return e - i > 1 && !(ends && !key[i]);
            };
            for (const Part& x : open)
                (x.n > FEW ? large : small).push_back(x);
            open.clear();
            // by a middle key into smaller, equal and greater ones: most of a run are equal
            while (!large.empty()) {
                const Part x = large.back();
                large.pop_back();
                std::array<u64, 9> some;
                for (u64 i = 0; i < 9; i++)
                    some[i] = key[x.at + x.n * (2 * i + 1) / 18];
                std::sort(some.begin(), some.end());
                const u64 P = threads * 4;
                std::vector<std::vector<u64>> count(P, std::vector<u64>(3, 0));
                const auto which = [&](u64 i) {
                    return (key[i] >= some[4]) + (key[i] > some[4]);
                };
#pragma omp parallel for schedule(static) num_threads(threads)
                for (u64 p = 0; p < P; p++)
                    for (u64 i = x.at + x.n * p / P; i < x.at + x.n * (p + 1) / P; i++)
                        count[p][which(i)]++;
                const std::vector<u64> to = places(count, 3);
#pragma omp parallel for schedule(static) num_threads(threads)
                for (u64 p = 0; p < P; p++)
                    for (u64 i = x.at + x.n * p / P; i < x.at + x.n * (p + 1) / P; i++) {
                        const u64 o = x.at + count[p][which(i)]++;
                        k1[o] = key[i];
                        i1[o] = id[i];
                    }
#pragma omp parallel for schedule(static) num_threads(threads)
                for (u64 i = x.at; i < x.at + x.n; i++) {
                    key[i] = k1[i];
                    id[i] = i1[i];
                    if (i - x.at >= to[1] && i - x.at < to[2])
                        rank[id[i]] = (u32)(x.at + to[1] + 1);
                }
                for (int w = 0; w < 3; w++)
                    if (const Part y{x.at + to[w], to[w + 1] - to[w]}; w == 1) {
                        if (again(y.at, y.at + y.n))
                            open.push_back(y);
                    } else if (y.n)
                        (y.n > FEW ? large : small).push_back(y);
            }
            // the largest first
            std::sort(small.begin(), std::partition(small.begin(), small.end(), [](auto& x) { return x.n > FEW / 64; }),
                      [](const Part& x, const Part& y) { return x.n > y.n; });
#pragma omp parallel num_threads(threads)
            {
                std::vector<Part> own;
                std::vector<u64> k, v;
#pragma omp for schedule(dynamic, 1) nowait
                for (size_t s = 0; s < small.size(); s++) {
                    const Part& x = small[s];
                    if (k.size() < x.n + 16) {
                        k.resize(x.n + 16);
                        v.resize(x.n + 16);
                    }
                    PairSort::sort(key + x.at, id + x.at, x.n, k.data(), v.data());
                    for (u64 i = x.at, e; i < x.at + x.n; i = e) {
                        for (e = i; e < x.at + x.n && key[e] == key[i]; e++)
                            rank[id[e]] = (u32)i + 1;
                        if (again(i, e))
                            own.push_back({i, e - i});
                    }
                }
#pragma omp critical
                open.insert(open.end(), own.begin(), own.end());
            }
            small.clear();
            if (open.empty())
                return true;
            follow(then, next, next);
            const auto mid = std::partition(open.begin(), open.end(), [](const Part& x) { return x.n > FEW; });
            const auto set = [&](u64 i) {
                key[i] = (u64)rank[next[id[i]]] << 32 | rank[then[id[i]]];
            };
#pragma omp parallel num_threads(threads)
            {
                for (auto x = open.begin(); x < mid; x++)
#pragma omp for schedule(static) nowait
                    for (u64 i = x->at; i < x->at + x->n; i++)
                        set(i);
#pragma omp for schedule(dynamic, 64)
                for (auto x = mid; x < open.end(); x++)
                    for (u64 i = x->at; i < x->at + x->n; i++)
                        set(i);
            }
            follow(then, next, then);
            std::swap(next.p, then.p);
        }
    }

    bool has_mark() const {  // whether the text has the byte that says WHOLE
        std::atomic<bool> yes{false};
#pragma omp parallel for schedule(static) num_threads(threads)
        for (u64 a = 0; a < n; a += 1 << 20)
            if (memchr(T + a, Ref::WHOLE, std::min<u64>(n - a, 1 << 20)))
                yes = true;
        return yes;
    }

    // all but the suffixes of the phrases and the rows; false (only for a sequence of phrases): it repeats too much
    bool sort() {
        if (unit == 1 && has_mark())
            throw std::runtime_error("the text is not UTF-8: it has a byte 0xFE");
        Timer tm;
        Big<u64> hash, one;
        Big<u32> many;
        Big<int32_t> sequence;
        for (u64 every = std::max<u64>(CUT, n / 1900000000);; every *= 2) {  // numbers of phrases have 31 and 30 bits
            cut(hash, every);
            tm.step("cut into phrases");
            if (m + ROOM >= 1ULL << 31)
                continue;
            distinct(hash, one, many);
            tm.step("distinct phrases");
            if (!(d >> 30))
                break;
        }
        const bool ok = order(one, many, sequence) && long_ones();
        if (!ok && unit > 1)
            return false;
        if (!ok)
            throw std::runtime_error("over 4 GB of long runs of one byte, or of bytes that repeat, which all differ: "
                                     "too much for one segment, split the logs");
        one.drop();
        many.drop();
        malloc_trim(0);
        printf("[stat] phrases %llu distinct %llu\n", (unsigned long long)m, (unsigned long long)d);
        tm.step("order of the phrases");
        occurrences(sequence);
        tm.step("occurrences of the phrases");
        groups();
        tm.step("groups");
        plan();
        return true;
    }

    // Phrases that follow each other in back order and share an end that the ones around them do not: all suffixes
    // within that end have the rows of all their occurrences, in the same order. Where these are many, the order is
    // found once
    struct Group {
        u32 q, phrases, shared;  // the first; how many; the bytes that they share
        u64 rows, at;            // where they start in `turn`
        bool operator<(const Group& x) const { return q != x.q ? q < x.q : phrases < x.phrases; }
    };
#pragma pack(push, 2)
    struct Turn {
        u32 phrase;     // whose next occurrence it is, from the first of the group on
        uint16_t same;  // as in Occurrence
    };
#pragma pack(pop)
    std::vector<Group> group;
    Big<Turn> turn;
    u64 often = OFTEN;  // rows from which on a group is in `group`

    void groups() {
#pragma omp parallel num_threads(threads)
        {
            std::vector<Group> own;
#pragma omp for schedule(dynamic, 16384) nowait
            for (u64 q = 0; q < d; q++) {
                const u32 least = std::max(common[q], W);
                u64 rows = times(q);
                u32 low = ~0u;
                for (u64 e = q + 1; low > least; e++) {
                    const u32 c = common[e];  // (0 after the last one)
                    if (c < low) {
                        if (e > q + 1 && rows >= OFTEN)
                            own.push_back({(u32)q, (u32)(e - q), low, rows, 0});
                        low = c;
                    }
                    if (e < d)
                        rows += times(e);
                }
            }
#pragma omp critical
            group.insert(group.end(), own.begin(), own.end());
        }
        // a phrase may be in many groups, each inside the next: the largest are kept, up to some rows per phrase
        const auto all = [&] {
            u64 z = 0;
            for (const Group& g : group)
                z += g.rows;
            return z;
        };
        for (; all() > 2 * m; often *= 2)
            group.erase(std::remove_if(group.begin(), group.end(), [&](const Group& g) { return g.rows < 2 * often; }),
                        group.end());
        std::sort(group.begin(), group.end());
        u64 z = 0;
        std::vector<u32> by(group.size());
        for (size_t i = 0; i < group.size(); i++) {
            group[i].at = z;
            z += group[i].rows;
            by[i] = (u32)i;
        }
        turn.make(z);
        std::sort(by.begin(), by.end(), [&](u32 a, u32 b) { return group[a].rows > group[b].rows; });
        const auto list = [&](const Group& g, u64* key, u64* end) {
            for (u32 p = 0; p < g.phrases; p++) {
                const Occurrence* const o = first(g.q + p);
                for (u32 j = 0, k = times(g.q + p); j < k; j++) {
                    *key++ = (u64)o[j].rank << 32 | p;
                    *end++ = o[j].end();
                }
            }
        };
        const auto put = [&](const Group& g, const u64* key, const u64* end, uint16_t* same, u64 a, u64 e) {
            // (what a row shares depends on the rows up to two gaps away)
            const u64 from = a ? a - Prefixes::GAP : 0, to = std::min(g.rows, e + 2 * Prefixes::GAP);
            if (unit == 1)
                shared(end + from, to - from, same);
            for (u64 i = a; i < e; i++)
                turn[g.at + i] = {(u32)key[i], same[i - from]};
        };
        size_t large = 0;
        constexpr u64 PART = 1 << 20;
        static_assert(PART % Prefixes::GAP == 0);
        for (; large < by.size() && group[by[large]].rows > 4 * PART; large++) {
            const Group& g = group[by[large]];
            std::vector<std::pair<u64, u64>> x(g.rows);
            Items<u64> key(g.rows), end(g.rows);
            list(g, key.data(), end.data());
#pragma omp parallel for schedule(static) num_threads(threads)
            for (u64 i = 0; i < g.rows; i++)
                x[i] = {key[i], end[i]};
            __gnu_parallel::sort(x.begin(), x.end());
#pragma omp parallel for schedule(static) num_threads(threads)
            for (u64 i = 0; i < g.rows; i++) {
                key[i] = x[i].first;
                end[i] = x[i].second;
            }
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
            for (u64 a = 0; a < g.rows; a += PART) {
                std::vector<uint16_t> same(PART + 4 * Prefixes::GAP);
                put(g, key.data(), end.data(), same.data(), a, std::min(g.rows, a + PART));
            }
        }
#pragma omp parallel num_threads(threads)
        {
            std::vector<u64> key, end, tk, te;
            std::vector<uint16_t> same;
#pragma omp for schedule(dynamic, 1)
            for (size_t i = large; i < by.size(); i++) {
                const Group& g = group[by[i]];
                if (key.size() < g.rows + 16) {
                    for (auto* x : {&key, &end, &tk, &te})
                        x->resize(g.rows + 16);
                    same.resize(g.rows + 16);
                }
                list(g, key.data(), end.data());
                PairSort::sort(key.data(), end.data(), g.rows, tk.data(), te.data());
                put(g, key.data(), end.data(), same.data(), 0, g.rows);
            }
        }
    }

    // The rows of one phrase suffix that several phrases have
    struct Mixed {
        std::vector<u64> k, t;  // rank << 32 | number
        std::vector<u32> from;
        std::vector<Occurrence> all, sorted;
        std::vector<u64> ends;
        std::vector<uint16_t> same;
        const Turn* turn = nullptr;           // of a group
        std::vector<const Occurrence*> next;  // of every phrase of it
        std::vector<uint16_t> byte;           // before its suffix; 256: each has its own
        void room(u64 x) {
            if (k.size() < x) {
                k.resize(x);
                t.resize(x);
                all.resize(x);
                sorted.resize(x);
                ends.resize(x);
                same.resize(x);
            }
        }
    };
    // the lists in x.k, which start at x.from and are in order each, to one: two by two
    static void merge(Mixed& x, u64 k) {
        x.from.push_back((u32)k);
        while (x.from.size() > 2) {
            size_t to = 0;
            for (size_t i = 0; i + 1 < x.from.size(); i += 2) {
                const u32 lo = x.from[i], mid = x.from[i + 1], hi = i + 2 < x.from.size() ? x.from[i + 2] : mid;
                u32 u = lo, v = mid, o = lo;
                while (u < mid && v < hi) {
                    const u64 y = x.k[u], z = x.k[v];
                    x.t[o++] = y < z ? y : z;
                    u += y < z;
                    v += y >= z;
                }
                memcpy(&x.t[o], &x.k[u], (mid - u) * 8);
                memcpy(&x.t[o + mid - u], &x.k[v], (hi - v) * 8);
                x.from[to++] = lo;
            }
            x.from[to++] = (u32)k;
            x.from.resize(to);
            x.k.swap(x.t);
        }
    }
    u64 rows_of(const Ref& r) const {  // how many
        if (r.kind() < Ref::MANY)
            return r.kind() == Ref::ONE ? 1 : r.some();
        u64 q = r.number(), k = times(q);
        if (r.kind() == Ref::MIXED)
            while (common[++q] >= r.length())
                k += times(q);
        return k;
    }
    // how many rows a suffix has that several phrases have; they go to x.sorted, each with the byte before it, or, if
    // they are `often` or more, are taken from x by `some`
    u64 mixed(const Ref& r, Mixed& x) const {
        const u64 q = r.number();
        const u32 l = r.length();
        u64 e = q, k = 0;
        bool all = true;  // the same byte before all
        do {
            all &= e == q || common[e] > l;
            k += times(e++);
        } while (common[e] >= l);
        x.room(std::max(k < often ? k : 0, OFTEN));
        if (k >= often) {
            const Group& g = *std::lower_bound(group.begin(), group.end(), Group{(u32)q, (u32)(e - q), 0, 0, 0});
            x.turn = turn + g.at;
            x.next.resize(g.phrases);
            x.byte.resize(g.phrases);
            for (u32 p = 0; p < g.phrases; p++) {
                x.next[p] = first(q + p);
                x.byte[p] = phrase[q + p].length == l ? 256 : all ? r.before() : T[x.next[p]->end() - l - 1];
            }
            return k;
        }
        x.from.clear();
        u32 j = 0;
        for (u64 p = q; p < e; p++) {
            x.from.push_back(j);
            const Occurrence* const o = first(p);
            const bool whole = phrase[p].length == l;
            const u8 c = whole ? 0 : all ? r.before() : T[o->end() - l - 1];
            for (const u32 n = times(p), a = j; j < a + n; j++) {
                x.all[j] = o[j - a];
                if (!whole)
                    x.all[j].set_before(c);
                x.k[j] = (u64)o[j - a].rank << 32 | j;
            }
        }
        merge(x, k);
        for (u64 i = 0; i < k; i++)
            x.sorted[i] = x.all[(u32)x.k[i]];
        return k;
    }

    // the rows [i, e) of all those of a group to x.sorted, with what each shares in x.same
    static void some(Mixed& x, u64 i, u64 e, u64 all) {
        Occurrence* to = x.sorted.data();
        uint16_t* same = x.same.data();
        for (; i < e; i++) {
            if (i + 16 < all)
                __builtin_prefetch(x.next[x.turn[i + 16].phrase]);
            const Turn t = x.turn[i];
            *to = *x.next[t.phrase]++;
            if (x.byte[t.phrase] < 256)
                to->set_before((u8)x.byte[t.phrase]);
            to++;
            *same++ = t.same;
        }
    }

    // Suffixes in order, a bucket or a part of one
    struct Sorted {
        const u64 *a, *b, *key;  // Ref; the 8 bytes after the pair of the bucket
        const u8* share;         // the bytes that each shares with the one before; 255: or more. Not of the first one
        u64 n, row;              // row: the first of theirs
        u32 pair;
    };
    // The rows of these suffixes: rows(first row, how many, their occurrences, the byte before all of them or -1 if
    // each has its own, length of the suffix, its first 8 bytes); and the frequent strings
    template <class Rows>
    void read(const Sorted& v, Prefixes* strings, Prefixes::Block* B, Mixed& x, Rows& rows) const {
        const int thread = omp_get_thread_num();
        u64 row = v.row, before = 0;  // before: the place of the last row
        Prefixes::Bits late;
        if (strings)
            B->clear();
        for (u64 i = 0; i < v.n; i++) {
            if (i + 32 < v.n) {
                const Ref r{v.a[i + 32], v.b[i + 32]};
                if (r.kind() == Ref::SOME)
                    __builtin_prefetch(occ + r.number());
                else if (r.kind() != Ref::ONE)
                    __builtin_prefetch(phrase + r.number());
                if (r.kind() == Ref::MIXED)
                    __builtin_prefetch(common + r.number() + 1);
            }
            if (i + 16 < v.n)
                if (const Ref r{v.a[i + 16], v.b[i + 16]}; r.kind() > Ref::SOME)
                    __builtin_prefetch(first(r.number()));
            const Ref r{v.a[i], v.b[i]};
            const u64 text = (u64)v.pair << 48 | v.key[i] >> 16;
            const bool one = r.kind() != Ref::MIXED;  // of one phrase
            const Occurrence only{r.place(), r.event(), 0};
            const Occurrence* o = &only;
            u32 l = 0;  // from there to the end of the occurrence
            u64 k = 1;
            if (r.kind() != Ref::ONE) {
                l = r.length();
                k = one ? rows_of(r) : mixed(r, x);
                o = !one ? x.sorted.data() : r.kind() == Ref::SOME ? occ + r.number() : first(r.number());
            }
            u32 same = 0;
            for (u64 at = 0, h = k; at < k; at += h) {  // those of a group piece by piece
                if (!one && k >= often) {
                    h = std::min(k - at, OFTEN);
                    some(x, at, at + h, k);
                }
                rows(row + at, h, o, one && r.before() != Ref::WHOLE ? r.before() : -1, l, text);
                if (!strings)
                    continue;
                if (!at) {
                    const u64 p = o->end() - l;
                    u32 s = i ? v.share[i] : 0;
                    if (s == 255)
                        s = equal(before, p, 0, CAP);
                    if (s < 8 && p + 8 < n)  // not those with the end of the text
                        strings->put_bytes(__builtin_bswap64(text), late);
                    if (!i)
                        B->begin(row, p);
                    else {
                        if (s < 32)
                            strings->start(*B, row, p, s, thread);
                        strings->range(*B, row, before, s, thread);
                    }
                    before = p;
                }
                // what the rows share beyond the suffix matters only if a string or a node can be within them
                if (k >= NODE_ROWS || (l < 32 && k >= START_ROWS)) {
                    if (!one && k < often) {
                        for (u64 j = 0; j < k; j++)
                            x.ends[j] = o[j].end();
                        shared(x.ends.data(), k, x.same.data());
                    }
                    for (u64 j = !at; j < h; j++) {
                        const u32 s = std::min(CAP, l + (one ? o[j].same() : x.same[j]));
                        if (s == same && s >= 32)  // as for the row before: nothing starts or ends
                            continue;
                        same = s;
                        if (s < 32)
                            strings->start(*B, row + at + j, o[j].end() - l, s, thread);
                        strings->range(*B, row + at + j, j ? o[j - 1].end() - l : before, s, thread);
                    }
                } else if (k > 1) {
                    strings->range(*B, row + 1, before, std::min(CAP, l), thread);
                    if (l < Listing::SHORT)
                        strings->range_of_few(*B, row + 1, before, l, thread);
                }
                before = o[h - 1].end() - l;
            }
            row += k;
        }
        if (strings) {
            B->last = before;
            strings->finish(late);
        }
    }

    // All rows, by many threads: make(first row) gives a thread what takes rows that follow each other (see read). The
    // distinct phrases are gone afterwards
    template <class Make> void walk(Prefixes* strings, Make make) {
        Lists lists;
        std::vector<Lists::Thread> by(threads, Lists::Thread(lists));
        u64 row = 0;
        if (strings)
            strings->blocks.resize(split.size());
        for (size_t g = 0; g + 1 < range.size(); g++) {
            const u32 lo = range[g], hi = range[g + 1] - 1, b0 = from[lo], nb = from[hi + 1] - b0;
            lists.used = 0;
            std::vector<u64> count(nb, 0), first_row(nb + 1, 0);
#pragma omp parallel num_threads(threads)
            {
                Lists::Thread& to = by[omp_get_thread_num()];
                to.start(nb);
#pragma omp for schedule(dynamic, 16384)
                for (u64 q = 0; q < d; q++) {
                    if (q + 12 < d)
                        __builtin_prefetch(T + phrase[q + 12].only.end() - phrase[q + 12].length);
                    each_suffix(q, lo, hi, [&](u32 pair, u64 key, const Ref& r) {
                        to.put(bucket(pair, key) - b0, {key, r}, rows_of(r));
                    });
                }
#pragma omp for schedule(static)
                for (u32 b = 0; b < nb; b++)
                    for (auto& t : by) {
                        first_row[b + 1] += t.of.empty() ? 0 : t.of[b].rows;
                        if (!t.of.empty())
                            t.each(b, [&](const Listed*, u64 k) { count[b] += k; });
                    }
            }
            lists.give_back();
            first_row[0] = row;
            for (u32 b = 0; b < nb; b++)
                first_row[b + 1] += first_row[b];
            row = first_row[nb];
            if (row > n / unit)
                break;
            // what thread t listed of bucket b, to a1, b1 and key
            const auto take_of = [&](int t, u32 b, u64* a1, u64* b1, u64* key) {
                if (!by[t].of.empty())
                    by[t].each(b, [&](const Listed* x, u64 k) {
                        for (u64 i = 0; i < k; i++) {
                            *a1++ = x[i].ref.a;
                            *b1++ = x[i].ref.b;
                            *key++ = x[i].key;
                        }
                    });
            };
            const auto listed = [&](int t, u32 b) {
                u64 z = 0;
                if (!by[t].of.empty())
                    by[t].each(b, [&](const Listed*, u64 k) { z += k; });
                return z;
            };
            const auto take = [&](u32 b, u64* a1, u64* b1, u64* key) {
                std::vector<u64> at(threads + 1, 0);
                for (int t = 0; t < threads; t++)
                    at[t + 1] = at[t] + listed(t, b);
#pragma omp taskloop grainsize(1) default(shared) if (at[threads] > HUGE)
                for (int t = 0; t < threads; t++)
                    take_of(t, b, a1 + at[t], b1 + at[t], key + at[t]);
            };
            const auto pair_of = [&](u32 b) {
                return (u32)(std::upper_bound(from.begin() + lo, from.begin() + hi + 1, b + b0) - from.begin()) - 1;
            };
            const Suffix s{T, *this};
            struct Task {  // buckets that follow each other
                u32 from, to;
                u64 rows;
            };
            std::vector<Task> tasks;
            std::vector<u32> huge;
            for (u32 b = 0; b < nb; b++)
                if (count[b] > HUGE)
                    huge.push_back(b);
                else if (const u64 k = first_row[b + 1] - first_row[b]) {
                    if (tasks.empty() || tasks.back().to != b || tasks.back().rows + k > TASK)
                        tasks.push_back({b, b, 0});
                    tasks.back().to = b + 1;
                    tasks.back().rows += k;
                }
            std::stable_sort(tasks.begin(), tasks.end(),
                             [](const Task& x, const Task& y) { return x.rows / TASK > y.rows / TASK; });
            // what a thread needs for a bucket
            struct Room {
                std::vector<u64> a, b, key;
                std::vector<u8> share;
            };
            const auto one = [&](u32 b, Room& r, Mixed& mixed, auto& rows) {
                const u64 k = count[b];
                if (r.a.size() < k) {
                    for (auto* v : {&r.a, &r.b, &r.key})
                        v->resize(k + k / 4);
                    r.share.resize(k + k / 4);
                }
                take(b, r.a.data(), r.b.data(), r.key.data());
                const StringSort<Suffix> sorter(s, r.a.data(), r.b.data(), r.share.data());
                sorter.keyed(r.a.data(), r.key.data(), k, 2, 0);
                Prefixes::Block* B = nullptr;
                if (strings) {
                    strings->blocks[b0 + b].resize(1);
                    B = &strings->blocks[b0 + b][0];
                }
                read({r.a.data(), r.b.data(), r.key.data(), r.share.data(), k, first_row[b], pair_of(b)}, strings, B,
                     mixed, rows);
            };
            std::vector<Mixed> rooms(threads);
#pragma omp parallel num_threads(threads)
            {
#pragma omp single nowait
                for (u32 b : huge)
#pragma omp task firstprivate(b)
                    walk_huge(b, count[b], first_row[b], pair_of(b), take, strings,
                              strings ? &strings->blocks[b0 + b] : nullptr, rooms, make);
                Room room;
#pragma omp for schedule(dynamic, 1)
                for (size_t i = 0; i < tasks.size(); i++)
// (a task of its own: a sort waits for its own parts only, and does not start on a huge bucket meanwhile)
#pragma omp task if (0) default(shared) firstprivate(i)
                {
                    auto rows = make(first_row[tasks[i].from]);
                    for (u32 b = tasks[i].from; b < tasks[i].to; b++)
                        if (count[b])
                            one(b, room, rooms[omp_get_thread_num()], rows);
                }
            }
        }
        if (row != n / unit)
            throw std::runtime_error("phrases: rows lost");
        phrase.drop();
        common.drop();
        occ.drop();
        turn.drop();
    }
    // a bucket of so many suffixes that several threads sort and read it, as tasks
    template <class Take, class Make>
    void walk_huge(u32 b, u64 k, u64 row, u32 pair, const Take& take, Prefixes* strings,
                   std::vector<Prefixes::Block>* blocks, std::vector<Mixed>& rooms, const Make& make) const {
        Items<u64> ref(k), more(k), key(k);
        Items<u8> share(k);
        take(b, ref.data(), more.data(), key.data());
        const Suffix s{T, *this};
        const StringSort<Suffix> sorter(s, ref.data(), more.data(), share.data());
        sorter.keyed(ref.data(), key.data(), k, 2, 0);
        // (more than 64 tasks per thread would all be done by this one: a rule of libgomp)
        const u64 steps = (k + STEP - 1) / STEP, tasks = std::min<u64>(steps, 16 * threads);
        std::vector<u64> at(steps + 1, 0);
        if (blocks)
            blocks->resize(steps);
#pragma omp taskloop num_tasks(tasks) default(shared)
        for (u64 x = 0; x < steps; x++)
            for (u64 i = x * STEP; i < std::min(k, (x + 1) * STEP); i++)
                at[x + 1] += rows_of(Ref{ref[i], more[i]});
        at[0] = row;
        for (u64 x = 0; x < steps; x++)
            at[x + 1] += at[x];
#pragma omp taskloop num_tasks(tasks) default(shared)
        for (u64 x = 0; x < steps; x++) {
            const u64 a = x * STEP;
            auto rows = make(at[x]);
            read({&ref[a], &more[a], &key[a], &share[a], std::min(k - a, STEP), at[x], pair}, strings,
                 blocks ? &(*blocks)[x] : nullptr, rooms[omp_get_thread_num()], rows);
        }
    }
};

}  // namespace ilogs_search
