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
// between two of the strings of 16 bytes that a sample gave. A suffix goes there in two steps, by way of a shelf of
// some buckets, with 16 of its bytes, read while the phrases are gone through in the order of the text, so that the
// text is read again only for suffixes that share more. The
// rows of a bucket (their BWT, stored places, events and frequent strings) are read off as soon as it is sorted.
#pragma once
#include "libsais.h"
#include "prefixes.hpp"
#include "strsort.hpp"
#include <array>
#include <atomic>
#include <malloc.h>
#include <map>
#include <memory>
#include <parallel/algorithm>

namespace ilogs_search {

struct Phrases {
    static constexpr u32 W = 8, CUT = 32;
    static constexpr u64 FEW = 1 << 25;  // a sequence of fewer phrases is sorted by libsais
    static constexpr u64 LONG = 1024;    // the suffixes of phrases from this length on are put in order once: long_ones
    static_assert(LONG >= 255);          // (what suffixes of these share is not known better than 255: see share)
    static constexpr u64 PLACE = (1ULL << 56) - 1;
    static constexpr u64 PAIRS = 65536;
    static constexpr u64 BUCKET = 1 << 14;  // suffixes per bucket, about
    static constexpr u64 SHELVES = 1024;    // shelves per range, about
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
        // one row; two; up to 254, or more, all of one phrase; of several phrases, merged on demand or in advance
        enum Kind { ONE, TWO, SOME, MANY, MIXED, MERGED };
        static constexpr u8 WHOLE = 0xFE;  // instead of the byte before it, if it is the phrase; not in the text
        u64 a;  // its place in the text (one of them; TWO: of the first row): 40 | the byte before it: 8 | kind: 3 |
                // length >> 25, TWO: length: 13
        u64 b;  // ONE: event. TWO: the events. SOME and MERGED: first occurrence: 31 | length: 25 | rows: 8
                // (255: read the count at that occurrence). Otherwise phrase: 31 | length: 25
        static constexpr u64 PLACES = (1ULL << 40) - 1;
        static u64 place(u64 a) { return a & PLACES; }
        u64 place() const { return place(a); }
        u8 before() const { return a >> 40; }
        Kind kind() const { return (Kind)(a >> 48 & 7); }
        u32 event() const { return (u32)b; }
        u32 second() const { return b >> 32; }
        u32 number() const { return b & 0x7FFFFFFF; }
        u32 length() const { return (b >> 31 & 0x1FFFFFF) | (u32)(a >> 51) << 25; }
        u32 length_of_two() const { return a >> 51; }
        u32 some() const { return b >> 56; }
    };
    // What of a phrase its suffixes need, in the order of the text, which is read once per range
    struct Source {
        static constexpr u32 LONG = 8191;  // so long or longer: look at the phrase
        u64 a;                             // where it ends: 40 | the byte before it, if it occurs once: 8 | length: 13
        u32 q;                             // the phrase
        u32 c;  // bytes that it shares with the one before: 13, with the one after: 13 | Ref::Kind: 3 (not MIXED)
        u64 b;  // ONE, TWO: as in Ref. SOME: first occurrence: 31 | 0: 25 | rows: 8
        u64 end() const { return a & Ref::PLACES; }
        u32 length() const { return a >> 48; }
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
    // The buckets of a pair of first bytes: from[pair] and on; split: the 16 bytes that each starts with. The suffixes
    // are listed in a few ranges of pairs, one after the other in the same memory. Shelves are buckets that follow each
    // other: `shelf` has the first bucket of each, shelf_from[pair] the shelf that holds the first bucket of a pair
    typedef unsigned __int128 Key;
    static Key key_of(u64 k1, u64 k2) { return (Key)k1 << 64 | k2; }
    std::vector<u32> from, range, shelf, shelf_from;
    std::vector<Key> split, shelf_key;  // shelf_key: the 16 bytes that each shelf starts with
    Big<Source> source;
    u64 stored = 0;  // places in the text that are multiples of it are asked for (a power of two): no TWO at these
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

    // whether the W bytes at p repeat after W / 2 or fewer (of any unit). No phrase starts there: a long run of one
    // byte would be cut at every byte
    bool repeats(const u8* p) const {
        const __m128i x = _mm_loadu_si128((const __m128i*)p);
        for (u32 s = unit; s <= W / 2; s += unit)
            if (const u32 all = (1u << (W - s)) - 1;
                (_mm_movemask_epi8(_mm_cmpeq_epi8(x, _mm_loadu_si128((const __m128i*)(p + s)))) & all) == all)
                return true;
        return false;
    }

    u64 hash_of(u64 a, u64 e) const {  // of the text there
        u64 h = 0x9E3779B97F4A7C15ULL ^ (e - a), x;
        for (; a + 8 <= e; a += 8) {
            memcpy(&x, T + a, 8);
            h = mix(h, x);
        }
        memcpy(&x, T + a, 8);
        return e > a ? mix(h, x << (64 - 8 * (e - a))) : h;
    }

    // SplitMix64 on each 8-byte window. Prefer cuts at non-alphanumeric bytes so more phrases end at
    // a field boundary and share a suffix. The decision depends only on the W bytes starting at the cut.
    struct Starts1024 {
        static constexpr u64 N = 1024;
        u32 least;
        void find(const u8* t, u64* bits) const {
            static_assert(W == 8);
            const __m512i one = _mm512_set1_epi64(0xbf58476d1ce4e5b9ULL);
            const __m512i two = _mm512_set1_epi64(0x94d049bb133111ebULL);
            const __m512i high = _mm512_set1_epi64((u64)least * 25 / 12), low = _mm512_set1_epi64(least / 2);
            for (u64 i = 0; i < N; i += 64) {
                const __m512i c = _mm512_loadu_si512(t + i);
                u64 cuts = _mm512_cmpeq_epi8_mask(c, _mm512_set1_epi8((char)0xFF));
                const __m512i lower = _mm512_or_si512(c, _mm512_set1_epi8(32));
                const auto digit =
                    _mm512_cmplt_epu8_mask(_mm512_sub_epi8(c, _mm512_set1_epi8('0')), _mm512_set1_epi8(10));
                const auto alpha =
                    _mm512_cmplt_epu8_mask(_mm512_sub_epi8(lower, _mm512_set1_epi8('a')), _mm512_set1_epi8(26));
                const u64 preferred = ~(alpha | digit);
                // Each lane considers one of eight words of the same alignment.
                for (u64 j = 0; j < 8; j++) {
                    __m512i x = _mm512_loadu_si512(t + i + j);
                    x = _mm512_mullo_epi64(_mm512_xor_si512(x, _mm512_srli_epi64(x, 30)), one);
                    x = _mm512_mullo_epi64(_mm512_xor_si512(x, _mm512_srli_epi64(x, 27)), two);
                    x = _mm512_and_si512(_mm512_xor_si512(x, _mm512_srli_epi64(x, 31)),
                                         _mm512_set1_epi64(0xFFFFFFFFULL));
                    constexpr u64 M = 0x0101010101010101ULL;
                    const __m512i gate = _mm512_mask_blend_epi64(_pext_u64(preferred >> j, M), low, high);
                    cuts |= _pdep_u64(_mm512_cmplt_epu64_mask(x, gate), M) << j;
                }
                bits[i / 64] = cuts;
            }
        }
    };

    // f(place) for the places from a on, a multiple of the unit, where a phrase starts, in order, until it is false;
    // the end of the text is the last one
    template <class F> void each_start(const Starts1024& s, u64 a, F f) const {
        if (unit > 1) {
            for (;; a += unit) {
                u32 symbol;
                memcpy(&symbol, T + a, 4);
                if ((a >= n || T[a] == 0xFF || ((u32)(mix(1, symbol) >> 32) < s.least && !repeats(T + a))) && !f(a))
                    return;
            }
        }
        u64 bits[Starts1024::N / 64];
        for (;; a += Starts1024::N) {
            // (readable for 128 bytes after the text)
            u8 last[Starts1024::N + 128];
            const u8* t = T + a;
            if (a + Starts1024::N > n) {
                memset(last, 0, sizeof last);
                memcpy(last, t, n - std::min(a, n));
                t = last;
            }
            s.find(t, bits);
            for (u64 w = 0; w < Starts1024::N / 64; w++)
                for (u64 x = bits[w]; x; x &= x - 1) {
                    const u64 i = a + 64 * w + __builtin_ctzll(x);
                    if (i < n && (T[i] == 0xFF || !repeats(T + i)) && !f(i))
                        return;
                }
            if (a + Starts1024::N >= n) {
                f(n);
                return;
            }
        }
    }

    // 1. the phrases, about `every` units long, and their hashes to `hash`
    void cut(Big<u64>& hash, u64 every) {
        Starts1024 s;
        // Recursive passes test once per 4-byte symbol, targeting a cut every 24 symbols.
        s.least = unit == 1 ? ~0u / every : ~0u / (every * 24 / CUT);
        constexpr u64 C = 1 << 24;
        const u64 nc = (n + C - 1) / C;
#pragma pack(push, 4)
        struct One {
            u64 start, hash;
            u32 event;
        };
#pragma pack(pop)
        struct Part {
            Chain<One> phrase;
            u32 events = 0;
        };
        Memory memory;
        std::vector<Part> part(nc);
        // the phrases that start in [c * C, (c + 1) * C)
#pragma omp parallel num_threads(threads)
        {
            Memory::Part mem(memory);
#pragma omp for schedule(dynamic, 1)
            for (u64 c = 0; c < nc; c++) {
                const u64 e = std::min(n, (c + 1) * C);
                Part& o = part[c];
                u64 last = ~0ULL;  // where the phrase starts that has begun
                each_start(s, c * C, [&](u64 i) {
                    if (last != ~0ULL)
                        o.phrase.push({last | (u64)T[last ? last - 1 : n - 1] << 56, hash_of(last, i + W), o.events},
                                      mem);
                    if (i >= e)
                        return false;
                    last = i;
                    o.events += T[i] == 0xFF;
                    return true;
                });
            }
        }
        std::vector<u64> pa(nc + 1, 0), ea(nc + 1, 0);
        for (u64 c = 0; c < nc; c++) {
            pa[c + 1] = pa[c] + part[c].phrase.n;
            ea[c + 1] = ea[c] + part[c].events;
        }
        m = pa[nc];
        start.make(m + 1);
        event.make(m);
        hash.make(m);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u64 c = 0; c < nc; c++) {
            u64 at = pa[c];
            part[c].phrase.each([&](const One* x, u64 k) {
                for (u64 i = 0; i < k; i++, at++) {
                    start[at] = x[i].start;
                    hash[at] = x[i].hash;
                    event[at] = (u32)(ea[c] + x[i].event - 1);
                }
            });
        }
        memory.clear();  // (more than half as much as the text)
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

    // 2. the distinct phrases: `id` is the first occurrence of the same phrase, `one` has these in order, `many` how
    // often each occurs (by id). They are found by their hashes. Equal hashes are not enough: the bytes are compared
    // afterwards, in the order of the text, as what follows a repeated phrase mostly repeats too, and lies next to it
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
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u64 s = 0; s < SH; s++) {
            const Item* x = item + sh[s];  // by i
            const u64 k = sh[s + 1] - sh[s];
            u64 size = 64;
            while (size < 2 * k)
                size *= 2;
            struct Slot {
                u64 hash;
                u32 first, times;
            };
            std::vector<Slot> table(size, {0, 0, 0});
            for (u64 j = 0; j < k; j++) {
                if (j + 16 < k)
                    __builtin_prefetch(id + x[j + 16].i, 1);
                if (j + 8 < k)
                    __builtin_prefetch(&table[x[j + 8].hash & (size - 1)], 1);
                u64 y = x[j].hash & (size - 1);
                while (table[y].times && table[y].hash != x[j].hash)
                    y = (y + 1) & (size - 1);
                Slot& t = table[y];
                if (!t.times++) {
                    t.hash = x[j].hash;
                    t.first = (u32)x[j].i;
                }
                id[x[j].i] = t.first;
            }
            for (const Slot& t : table)
                if (t.times)
                    many[t.first] = t.times;
        }
        item.drop();
        std::vector<u64> other;  // whose bytes are not those of the first with their hash
        std::vector<u64> to(P + 1, 0);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u64 p = 0; p < P; p++)
            for (u64 i = m * p / P; i < m * (p + 1) / P; i++) {
                const u64 o = id[i];
                if (i + 16 < m) {
                    __builtin_prefetch(start + id[i + 16]);
                    __builtin_prefetch(T + begin(id[i + 8]));
                }
                if (o == i) {
                    to[p + 1]++;
                    continue;
                }
                const u64 a = begin(i), l = begin(i + 1) + W - a, b = begin(o);
                if (begin(o + 1) + W - b != l || memcmp(T + a, T + b, l))
#pragma omp critical
                    other.push_back(i);
            }
        if (!other.empty()) {
            std::sort(other.begin(), other.end());
            std::map<std::string, u32> firsts;
            for (u64 i : other) {
                many[id[i]]--;
                const std::string text((const char*)T + begin(i), begin(i + 1) + W - begin(i));
                id[i] = firsts.emplace(text, (u32)i).first->second;
                if (many[id[i]]++ == 0)
                    to[upper_part(i, P) + 1]++;
            }
            printf("[stat] %zu phrases have the hash of another\n", other.size());
        }
        for (u64 p = 0; p < P; p++)
            to[p + 1] += to[p];
        d = to[P];
        one.make(d);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u64 p = 0; p < P; p++)
            for (u64 i = m * p / P, z = to[p]; i < m * (p + 1) / P; i++)
                if (id[i] == i)
                    one[z++] = i;
    }
    u64 upper_part(u64 i, u64 P) const {  // the part [m * p / P, m * (p + 1) / P) that has i
        u64 p = 0;
        while (m * (p + 1) / P <= i)
            p++;
        return p;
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
                if (i + AHEAD < d)
                    __builtin_prefetch(rank + a[i + AHEAD], 1);
                rank[a[i]].*which = (u32)i;
            }
        };
        sorted(Whole{T, start}, &Rank::order);
        sorted(Backwards{T, start}, &Rank::back);
        phrase.make(d + 1);
        common.make(d + 1);
        std::atomic<bool> ok{true};
#pragma omp parallel for schedule(static) num_threads(threads)
        for (u64 i = 0; i < d; i++) {
            if (i + AHEAD < d) {
                __builtin_prefetch(start + a[i + AHEAD]);
                __builtin_prefetch(many + a[i + AHEAD]);
            }
            const u64 x = begin(a[i]), l = begin(a[i] + 1) + W - x;
            if (l >> 31)
                ok = false;
            const u32 k = many[a[i]];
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
        for (u32 q : large) {
            Occurrence* const o = occ + phrase[q].at;
            const u64 k = phrase[q + 1].at - phrase[q].at;
            __gnu_parallel::sort(o, o + k, less);
            if (unit > 1)
                continue;
            Items<u64> ends(k);
#pragma omp parallel for schedule(static) num_threads(threads)
            for (u64 j = 0; j < k; j++)
                ends[j] = o[j].end();
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
            for (u64 a = 0; a < k; a += PART) {
                std::vector<uint16_t> same(PART + 4 * Prefixes::GAP);
                const u64 e = std::min(k, a + PART), from = shared_part(ends.data(), k, same.data(), a, e);
                for (u64 j = std::max<u64>(a, 1); j < e; j++)
                    o[j].set_same(same[j - from]);
            }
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
            // At least W bytes already agree. Even outside the heavy nodes we need the rest through SHORT.
            const u32 after = gap(g + 1);
            const u32 most = std::max(Listing::SHORT - W, std::max(before, std::max(here, after)));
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

    // the same for the rows [a, e) alone, a a multiple of PART: same[j - from] for row j. Returns from
    static constexpr u64 PART = 1 << 16;
    static_assert(PART % Prefixes::GAP == 0);
    u64 shared_part(const u64* at, u64 k, uint16_t* same, u64 a, u64 e) const {
        // (what a row shares depends on the rows up to two gaps away)
        const u64 from = a ? a - Prefixes::GAP : 0, to = std::min(k, e + 2 * Prefixes::GAP);
        shared(at + from, to - from, same);
        return from;
    }

    u32 times(u64 q) const { return std::max(1u, phrase[q + 1].at - phrase[q].at); }
    const Occurrence* first(u64 q) const {  // the occurrences of phrase q
        const Phrase& p = phrase[q];
        return p.at == (&p)[1].at ? &p.only : occ + p.at;
    }
    Source source_of(u64 q) const {
        const Phrase& p = phrase[q];
        const u32 k = times(q), most = Source::LONG;
        const Occurrence* const o = first(q);
        Source x;
        Ref::Kind kind = k == 1 ? Ref::ONE : k < 255 ? Ref::SOME : Ref::MANY;
        if (unit == 1 && k == 2 && p.length < LONG && (o[1].end() & (stored - 1)) >= p.length)
            kind = Ref::TWO;  // (the second one holds no place that is asked for)
        x.a = (kind == Ref::TWO ? o->end() : p.only.end()) | (u64)p.only.before() << 40 |
              (u64)std::min(p.length, most) << 48;
        x.q = (u32)q;
        x.c = std::min(common[q], most) | std::min(common[q + 1], most) << 13 | (u32)kind << 26;
        x.b = kind == Ref::ONE    ? p.only.event
              : kind == Ref::TWO  ? o->event | (u64)o[1].event << 32
              : kind == Ref::SOME ? p.at | (u64)k << 56
                                  : 0;
        return x;
    }
    // all of them by where they are in the text, in two steps, as most of the time would go into waiting for memory
    void sources() {
        constexpr u64 PART = 1 << 24, PAGE = 1 << 13;
        const u64 B = n / PART + 1, P = threads * 4;
        source.make(d);
        const auto place = [&](const Source& x) {
            return x.end() - 1;
        };
        std::vector<std::vector<u64>> count(P, std::vector<u64>(B, 0));
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u64 p = 0; p < P; p++)
            for (u64 q = d * p / P; q < d * (p + 1) / P; q++)
                count[p][place(source_of(q)) / PART % B]++;
        const std::vector<u64> to = places(count, B);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u64 p = 0; p < P; p++)
            for (u64 q = d * p / P; q < d * (p + 1) / P; q++) {
                const Source x = source_of(q);
                source[count[p][place(x) / PART % B]++] = x;
            }
#pragma omp parallel num_threads(threads)
        {
            std::vector<Source> own;
            std::vector<u32> at;
#pragma omp for schedule(dynamic, 1)
            for (u64 b = 0; b < B; b++) {
                Source* const x = source + to[b];
                const u64 k = to[b + 1] - to[b];
                own.assign(x, x + k);
                at.assign(PART / PAGE + 1, 0);
                for (const Source& y : own)
                    at[place(y) % PART / PAGE + 1]++;
                for (u64 i = 0; i < PART / PAGE; i++)
                    at[i + 1] += at[i];
                for (const Source& y : own)
                    x[at[place(y) % PART / PAGE]++] = y;
            }
        }
    }
    // f(first 16 bytes, suffix) for the suffixes of a phrase that start with pairs of bytes lo to hi
    template <class F> void each_suffix(const Source& x, u32 lo, u32 hi, F f) const {
        const bool look = x.length() == Source::LONG;
        const u32 l = look ? phrase[x.q].length : x.length(), next = look ? common[x.q + 1] : x.c >> 13 & 8191,
                  i0 = std::max(look ? common[x.q] : x.c & 8191, W) / unit * unit + unit;
        const u8 *const e = T + x.end(), *const s = e - l;
        const Ref::Kind own = (Ref::Kind)(x.c >> 26);
        const auto one = [&](u32 o) {
            const u32 i = l - o;
            u64 k1, k2;
            memcpy(&k1, s + o, 8);
            memcpy(&k2, s + o + 8, 8);
            Ref::Kind kind = next >= i ? Ref::MIXED : own;
            if (kind == Ref::TWO && !o)
                kind = Ref::SOME;  // the bytes before the two may differ
            const u8 before = o ? s[o - 1] : kind == Ref::ONE ? (u8)(x.a >> 40) : Ref::WHOLE;
            const u64 low = (u64)(i & 0x1FFFFFF) << 31;
            f(__builtin_bswap64(k1), __builtin_bswap64(k2),
              Ref{(x.end() - i) | (u64)before << 40 | (u64)kind << 48 | (u64)(kind == Ref::TWO ? i : i >> 25) << 51,
                  kind < Ref::SOME                   ? x.b
                  : kind == Ref::SOME && own == kind ? x.b | low
                  : kind == Ref::SOME                ? phrase[x.q].at | low | 2ULL << 56
                                                     : x.q | low});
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
        const u64 every = std::max<u64>(1, std::min<u64>(BUCKET / PER, d >> 12));
        std::vector<std::vector<Key>> part(threads);
#pragma omp parallel for schedule(static, 1) num_threads(threads)
        for (int t = 0; t < threads; t++)
            for (u64 i = d / every * t / threads; i < d / every * (t + 1) / threads; i++)
                if (const u64 q = i * every + mix(1, i) % every; phrase[q].length < LONG)
                    each_suffix(source_of(q), 0, PAIRS - 1,
                                [&](u64 k1, u64 k2, Ref) { part[t].push_back(key_of(k1, k2)); });
        // of the long ones some suffixes of each, as one may have many
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u32 q : longs) {
            const u8 *const e = T + phrase[q].only.end(), *s = e - phrase[q].length + mix(1, q) % every * unit;
            for (; s + std::max(common[q], W) < e; s += every * unit) {
                u64 k[2];
                memcpy(k, s, 16);
                part[omp_get_thread_num()].push_back(key_of(__builtin_bswap64(k[0]), __builtin_bswap64(k[1])));
            }
        }
        std::vector<Key> some;
        for (auto& p : part)
            some.insert(some.end(), p.begin(), p.end());
        __gnu_parallel::sort(some.begin(), some.end());
        const u64 all = some.size() * every, per = std::max<u64>(1, BUCKET / every);
        from.assign(1, 0);
        range.assign(1, 0);
        split.clear();
        u64 i = 0, in_range = 0, before = 0;
        // Each range costs a pass over all phrases. Start smaller while the other builders still hold
        // the original text, then allow larger lists until the BWT, events and strings need the room.
        const auto most = [&] {
            const double fraction = before || unit > 1 ? 1.8 - 1.2 * before / (some.size() + 1) : 0.75;
            const double bytes = fraction * n - (double)d * sizeof(Source);
            return std::max(bytes, 4e9) / sizeof(Listed) / every;
        };
        std::vector<u64> size;  // of every bucket, in the sample
        for (u64 b = 0; b < PAIRS; b++) {
            split.push_back((Key)b << 112);
            const u64 a = i;
            u64 last = i;
            for (; i < some.size() && some[i] >> 112 == b; i++)
                if (i > a && (i - a) % per == 0 && some[i] > split.back()) {
                    split.push_back(some[i]);
                    size.push_back(i - last);
                    last = i;
                }
            size.push_back(i - last);
            from.push_back((u32)split.size());
            in_range += i - a;
            if (b + 1 == PAIRS || in_range > most()) {
                range.push_back((u32)b + 1);
                before += in_range;
                in_range = 0;
            }
        }
        // a bucket of very many suffixes (long equal starts) has a shelf of its own
        shelf.clear();
        shelf_key.clear();
        shelf_from.assign(PAIRS + 1, 0);
        for (size_t g = 0; g + 1 < range.size(); g++) {
            const u32 lo = from[range[g]], hi = from[range[g + 1]];
            u64 z = 0, here = 0;
            for (u32 b = lo; b < hi; b++)
                z += size[b];
            const u64 much = HUGE / 2 / every;
            for (u32 b = lo; b < hi; here += size[b++])
                if (b == lo || here >= z / SHELVES || size[b] > much || size[b - 1] > much) {
                    shelf.push_back(b);
                    shelf_key.push_back(split[b]);
                    here = 0;
                }
        }
        for (u64 b = 0, x = 0; b < PAIRS; b++) {
            while (x + 1 < shelf.size() && shelf[x + 1] <= from[b])
                x++;
            shelf_from[b] = (u32)x;
        }
        shelf_from[PAIRS] = (u32)shelf.size() - 1;
        shelf.push_back((u32)split.size());
        printf("[stat] phrase suffixes, about %llu in %zu buckets, %zu ranges\n", (unsigned long long)all, split.size(),
               range.size() - 1);
    }
    // the last bucket of [lo, hi) that starts with x or less
    u32 bucket(Key x, u32 lo, u32 hi) const {
        const Key* p = &split[lo];
        for (u32 k = hi - lo; k > 1; k -= k / 2)
            p += p[k / 2] <= x ? k / 2 : 0;
        return (u32)(p - split.data());
    }
    u32 shelf_of(Key x) const {
        const u32 pair = (u32)(x >> 112), lo = shelf_from[pair];
        const Key* p = &shelf_key[lo];
        for (u32 k = shelf_from[pair + 1] - lo + 1; k > 1; k -= k / 2)
            p += p[k / 2] <= x ? k / 2 : 0;
        return (u32)(p - shelf_key.data());
    }

    // The suffixes per shelf, as threads list them: every thread has a chain of pieces for each shelf. Eight suffixes
    // go to memory at a time, past the caches: with pages of 4 KB, every write to one of many places far apart may wait
    // for the page table
    struct Listed {
        u64 k1, k2;
        Ref ref;
    };
    static_assert(sizeof(Listed) == 32);
    struct Lists {
        static constexpr u64 PIECE = 1 << 14, TAKE = 1 << 24;  // bytes
        static constexpr u64 WIDTH = 8, LINE = WIDTH * sizeof(Listed);
        // The first batch of a piece stores the end pointer of its predecessor.
        static_assert(LINE % 64 == 0 && PIECE % LINE == 0 && !(WIDTH & (WIDTH - 1)));
        std::mutex mu;
        std::vector<u8*> all;
        size_t used = 0;
        struct alignas(128) Thread {
            Lists& to;
            u8 *at = nullptr, *end = nullptr;
            struct List {
                u8* last;  // where the next line goes, or null
                u64 n, rows;
            };
            std::vector<List> of;  // per shelf
            struct alignas(64) Line {
                Listed x[WIDTH];
            };
            std::vector<Line> line;  // per shelf: one pending batch
            explicit Thread(Lists& to) : to(to) {}
            void start(size_t shelves) {
                at = end = nullptr;
                of.assign(shelves, {nullptr, 0, 0});
                line.resize(shelves);
            }
            void put(u32 s, const Listed& x, u64 k) {
                List& o = of[s];
                Line& l = line[s];
                l.x[o.n++ & (WIDTH - 1)] = x;
                o.rows += k;
                if (o.n & (WIDTH - 1))
                    return;
                if (((u64)o.last & (PIECE - 1)) == 0) {  // none yet, or the piece is full
                    if (at == end) {
                        at = to.take();
                        get_pages(at, TAKE);
                        end = at + TAKE;
                    }
                    u8* const q = at;
                    at += PIECE;
                    memcpy(q, &o.last, 8);
                    o.last = q + LINE;
                }
                for (u64 j = 0; j < WIDTH; j += 2)
                    _mm512_stream_si512((__m512i*)(o.last + sizeof(Listed) * j), _mm512_load_si512(&l.x[j]));
                o.last += LINE;
            }
            // f(items, how many) for the pieces of shelf s, the last one first
            template <class F> void each(u32 s, F f) const {
                if (of.empty())
                    return;
                if (const u64 pending = of[s].n & (WIDTH - 1))
                    f(line[s].x, pending);
                for (const u8* e = of[s].last; e;) {
                    const u8* const p = (const u8*)(((u64)e - 1) & ~(PIECE - 1));
                    f((const Listed*)(p + LINE), (u64)(e - p - LINE) / sizeof(Listed));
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
            u8* p = big_alloc(MANY * TAKE + PIECE);
            p += -(u64)p & (PIECE - 1);  // a piece ends where the address says so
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
        materialize();
        tm.step("groups");
        sources();
        tm.step("phrases by place");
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
            std::vector<Segment> local;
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
                        const u32 floor = std::max(c, least);
                        if (unit == 1 && e > q + 1 && rows >= 4 && rows < OFTEN && low - floor >= 4)
                            local.push_back({(u32)q, floor, low, (u32)rows, 0, 0});
                        low = c;
                    }
                    if (e < d)
                        rows += times(e);
                }
            }
#pragma omp critical
            {
                group.insert(group.end(), own.begin(), own.end());
                segments.insert(segments.end(), local.begin(), local.end());
            }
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
        __gnu_parallel::sort(group.begin(), group.end());
        u64 z = 0;
        std::vector<u32> by(group.size());
        for (size_t i = 0; i < group.size(); i++) {
            group[i].at = z;
            z += group[i].rows;
            by[i] = (u32)i;
        }
        turn.make(z);
        __gnu_parallel::sort(by.begin(), by.end(), [&](u32 a, u32 b) { return group[a].rows > group[b].rows; });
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
            const u64 from = unit == 1 ? shared_part(end, g.rows, same, a, e) : a;
            for (u64 i = a; i < e; i++)
                turn[g.at + i] = {(u32)key[i], same[i - from]};
        };
        size_t large = 0;
        for (; large < by.size() && group[by[large]].rows > 1 << 22; large++) {
            const Group& g = group[by[large]];
            struct Row {
                u64 key, end;
                bool operator<(const Row& r) const { return key != r.key ? key < r.key : end < r.end; }
            };
            Items<Row> x(g.rows);
            Items<u64> key(g.rows), end(g.rows);
            std::vector<u64> to(g.phrases + 1, 0);  // where the rows of each phrase go
            for (u32 p = 0; p < g.phrases; p++)
                to[p + 1] = to[p] + times(g.q + p);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
            for (u64 a = 0; a < g.rows; a += PART) {
                u32 p = (u32)(std::upper_bound(to.begin(), to.end(), a) - to.begin()) - 1;
                for (u64 i = a; i < std::min(g.rows, a + PART); i++) {
                    for (; to[p + 1] <= i; p++) {
                    }
                    const Occurrence& o = first(g.q + p)[i - to[p]];
                    x[i] = {(u64)o.rank << 32 | p, o.end()};
                }
            }
            __gnu_parallel::sort(x.begin(), x.end());
#pragma omp parallel for schedule(static) num_threads(threads)
            for (u64 i = 0; i < g.rows; i++) {
                key[i] = x[i].key;
                end[i] = x[i].end;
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
        if (r.kind() == Ref::MERGED)
            return r.some() < 255 ? r.some() : merged[r.number()].rank;
        if (r.kind() < Ref::MANY)
            return r.kind() == Ref::SOME ? r.some() : r.kind() + 1;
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
        const u64 *a, *b, *key;  // Ref; the first 8 bytes
        const u8* share;         // the bytes that each shares with the one before; 255: or more. Not of the first one
        u64 n, row;              // row: the first of theirs
    };
    // When the same phrases share several suffix lengths (low, high], their occurrences have the same
    // rank order for all of them. Keep one merge per such interval. Large groups already have turns.
    struct Segment {
        u32 q, low, high, rows, at, link;
    };
    Big<u32> heads;
    Big<Occurrence> merged;
    std::vector<Segment> segments;

    void materialize() {
        if (segments.empty())
            return;
        // Drop the shortest intervals first. Keep at most m entries, so every offset fits in Ref's 31 bits.
        u64 width = 4;
        for (;; width *= 2) {
            u64 requested = 0;
            for (const Segment& s : segments)
                if (s.high - s.low >= width)
                    requested += s.rows;
            if (requested <= m)
                break;
        }
        heads.make(d);
        u64 total = 0, count = 0;
        for (const Segment s : segments) {
            if (s.high - s.low < width)
                continue;
            segments[count++] = {s.q, s.low, s.high, s.rows, (u32)total, heads[s.q]};
            heads[s.q] = (u32)count;
            total += s.rows;
        }
        segments.resize(count);
        merged.make(total);
#pragma omp parallel num_threads(threads)
        {
            Mixed x;
#pragma omp for schedule(dynamic, 128)
            for (u64 i = 0; i < count; i++) {
                const Segment& s = segments[i];
                // Only the longest suffix can have different preceding bytes. mixed() collects them there.
                const Ref r{(u64)Ref::MIXED << 48 | (u64)(s.high >> 25) << 51, (u64)s.q | (u64)(s.high & 0x1FFFFFF)
                                                                                              << 31};
                const u64 k = mixed(r, x);
                if (k != s.rows)
                    std::abort();
                if (k >= HAVE) {
                    for (u64 j = 0; j < k; j++)
                        x.ends[j] = x.sorted[j].end();
                    shared(x.ends.data(), k, x.same.data());
                    for (u64 j = 1; j < k; j++)
                        x.sorted[j].set_same(x.same[j]);
                }
                x.sorted[0].rank = (u32)k;  // ranks are no longer needed after the merge
                memcpy(merged + s.at, x.sorted.data(), k * sizeof(Occurrence));
            }
        }
    }

    Ref collapse(const Ref& r) const {
        if (r.kind() != Ref::MIXED || !heads.p)
            return r;
        const u32 l = r.length();
        for (u32 i = heads[r.number()]; i; i = segments[i - 1].link) {
            const Segment& s = segments[i - 1];
            if (l > s.high || l <= s.low)
                continue;
            const u64 a = (r.a & ~((7ULL << 48) | (255ULL << 40))) | ((u64)Ref::MERGED << 48) |
                          ((u64)(l == s.high ? Ref::WHOLE : r.before()) << 40);
            const u64 b = (r.b & ~0x7FFFFFFFULL) | s.at | ((u64)std::min(255u, s.rows) << 56);
            return {a, b};
        }
        return r;
    }

    // The rows of these suffixes: rows(first row, how many, their occurrences, the byte before all of them or -1 if
    // each has its own, length of the suffix, its first 8 bytes); and the frequent strings. Returns the row after
    template <class Rows> u64 read(const Sorted& v, Prefixes* strings, Prefixes::Block* B, Mixed& x, Rows& rows) const {
        const int thread = omp_get_thread_num();
        u64 row = v.row, before = 0;  // before: the place of the last row
        Prefixes::Bits late;
        Prefixes::SparseStack sparse;
        constexpr u64 PREF = 64;
        u64 second = 0;
        if (strings)
            B->clear();
        for (u64 i = 0; i < v.n; i++) {
            // Kinds ONE and TWO have all fields in the reference. Collect
            // the other lanes in one mask, then chase just those offsets.
            static_assert(Ref::ONE == 0 && Ref::TWO == 1 && Ref::SOME >= 2 && Ref::MERGED <= 7);
            if (!(i & (PREF - 1))) {
                // Second dependent loads from the preceding batch of requests.
                for (u64 mask = second; mask; mask &= mask - 1) {
                    const u64 j = i + __builtin_ctzll(mask);
                    const auto off = (u32)(v.b[j] & 0x7fffffff);
                    __builtin_prefetch(first(off));
                }
                second = 0;
                if (i + 2 * PREF <= v.n) {
                    const auto test = _mm512_set1_epi64(6ull << 48);
                    u64 mask = 0;
                    for (u64 j = 0; j < PREF; j += 8) {
                        const auto kind = _mm512_loadu_si512(v.a + i + PREF + j);
                        mask |= (u64)_mm512_test_epi64_mask(kind, test) << j;
                    }
                    while (mask) {
                        const u64 at = __builtin_ctzll(mask), j = i + PREF + at;
                        mask &= mask - 1;
                        const Ref x{v.a[j], v.b[j]};
                        if (x.kind() == Ref::SOME)
                            __builtin_prefetch(occ + x.number());
                        else if (x.kind() == Ref::MERGED)
                            __builtin_prefetch(merged + x.number());
                        else {
                            __builtin_prefetch(phrase + x.number());
                            if (x.kind() == Ref::MIXED)
                                __builtin_prefetch(common + x.number() + 1);
                            second |= 1ull << at;
                        }
                    }
                }
            }
            const Ref r{v.a[i], v.b[i]};
            const u64 text = v.key[i];
            const auto begin = [&](u64 p) {
                u32 s = i ? v.share[i] : 0;
                if (s == 255)
                    s = equal(before, p, 0, CAP);
                if (s < 8 && p + 8 < n)  // not those with the end of the text
                    strings->put_bytes(__builtin_bswap64(text), late);
                if (!i)
                    B->begin(row, p);
                else {
                    if (s < 32)
                        strings->start(*B, row, p, thread);
                    sparse.range(*B, *strings, row, before, s, thread);
                }
                before = p;
            };
            // Most references contribute one row. Keep this count constant
            // across the callback so it can omit the general list loops.
            if (r.kind() == Ref::ONE) {
                const Occurrence item{r.place(), r.event(), 0};
                const int prior = r.before() == Ref::WHOLE ? item.before() : r.before();
                rows(row, std::integral_constant<u64, 1>{}, &item, prior, 0, text);
                if (strings)
                    begin(r.place());
                row++;
                continue;
            }
            const bool one = r.kind() != Ref::MIXED;  // one ready list of occurrences
            // (the second one is at another place, which nobody asks for: source_of)
            const Occurrence few[2] = {{r.place(), r.event(), 0}, {r.place() | 1, r.second(), 0}};
            const Occurrence* o = few;
            u32 l = 0;  // from there to the end of the occurrence
            u64 k = r.kind() + 1;
            if (r.kind() > Ref::TWO) {
                l = r.length();
                k = one ? rows_of(r) : mixed(r, x);
                o = r.kind() == Ref::MERGED ? merged + r.number()
                    : !one                  ? x.sorted.data()
                    : r.kind() == Ref::SOME ? occ + r.number()
                                            : first(r.number());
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
                if (!at)
                    begin(o->end() - l);
                // what the rows share beyond the suffix matters only if a string or a node can be within them
                if (k >= NODE_ROWS || (l < Listing::SHORT && k >= Listing::FEW)) {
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
                            strings->start(*B, row + at + j, o[j].end() - l, thread);
                        sparse.range(*B, *strings, row + at + j, j ? o[j - 1].end() - l : before, s, thread);
                    }
                } else if (k > 1) {
                    const u32 length = r.kind() == Ref::TWO ? r.length_of_two() : l;
                    sparse.range(*B, *strings, row + 1, before, std::min(CAP, length), thread);
                }
                if (r.kind() != Ref::TWO)
                    before = o[h - 1].end() - l;
            }
            row += k;
        }
        if (strings) {
            B->last = before;
            sparse.flush(*B, *strings, thread);
            strings->finish(late);
        }
        return row;
    }

    // All rows, by many threads: make(first row) gives a thread what takes rows that follow each other (see read). The
    // distinct phrases are gone afterwards
    template <class Make> void walk(Prefixes* strings, Make make) {
        Lists lists;
        std::vector<Lists::Thread> by(threads, Lists::Thread(lists));
        const Suffix s{T, *this};
        // what a thread needs for a shelf, and for a bucket
        struct Room {
            Items<Listed> all;
            std::vector<u32> bucket;
            std::vector<u64> at;
            std::vector<u64> a, b, k1, k2;
            std::vector<u8> share;
        };
        u64 row = 0;
        if (strings)
            strings->blocks.resize(split.size());
        for (size_t g = 0; g + 1 < range.size(); g++) {
            const u32 lo = range[g], hi = range[g + 1] - 1,
                      s0 = (u32)(std::lower_bound(shelf.begin(), shelf.end(), from[lo]) - shelf.begin()),
                      ns = (u32)(std::lower_bound(shelf.begin(), shelf.end(), from[hi + 1]) - shelf.begin()) - s0;
            lists.used = 0;
            std::vector<u64> count(ns, 0), first_row(ns + 1, 0);
#pragma omp parallel num_threads(threads)
            {
                Lists::Thread& to = by[omp_get_thread_num()];
                to.start(ns);
#pragma omp for schedule(dynamic, 16384)
                for (u64 i = 0; i < d; i++) {
                    if (i + 12 < d) {
                        const Source& y = source[i + 12];
                        __builtin_prefetch(T + y.end() - y.length());
                        if ((y.c >> 13 & 8191) > W) {
                            __builtin_prefetch(phrase + y.q);
                            __builtin_prefetch(common + y.q);
                        }
                    }
                    each_suffix(source[i], lo, hi, [&](u64 k1, u64 k2, const Ref& r) {
                        const Ref v = collapse(r);
                        to.put(shelf_of(key_of(k1, k2)) - s0, {k1, k2, v}, rows_of(v));
                    });
                }
                _mm_sfence();
            }
            lists.give_back();
            for (auto& t : by)
                for (u32 x = 0; x < ns && !t.of.empty(); x++) {
                    count[x] += t.of[x].n;
                    first_row[x + 1] += t.of[x].rows;
                }
            first_row[0] = row;
            for (u32 x = 0; x < ns; x++)
                first_row[x + 1] += first_row[x];
            row = first_row[ns];
            if (row > n / unit)
                break;
            const auto one = [&](u32 b, const Listed* x, u64 k, u64 row, Room& r, Mixed& mixed, auto& rows) {
                if (r.a.size() < k) {
                    for (auto* v : {&r.a, &r.b, &r.k1, &r.k2})
                        v->resize(k + k / 4);
                    r.share.resize(k + k / 4);
                }
                for (u64 i = 0; i < k; i++) {
                    r.a[i] = x[i].ref.a;
                    r.b[i] = x[i].ref.b;
                    r.k1[i] = x[i].k1;
                    r.k2[i] = x[i].k2;
                }
                const StringSort<Suffix> sorter(s, r.a.data(), r.b.data(), r.share.data());
                sorter.keyed(r.a.data(), r.k1.data(), k, 0, 0, r.k2.data());
                Prefixes::Block* B = nullptr;
                if (strings) {
                    strings->blocks[b].resize(1);
                    B = &strings->blocks[b][0];
                }
                return read({r.a.data(), r.b.data(), r.k1.data(), r.share.data(), k, row}, strings, B, mixed, rows);
            };
            const auto one_shelf = [&](u32 x, Room& r, Mixed& mixed) {
                const u32 b0 = shelf[s0 + x], nb = shelf[s0 + x + 1] - b0;
                const u64 k = count[x];
                if (r.all.size() < k) {
                    Items<Listed>().swap(r.all);
                    r.all.resize(k + k / 8);
                }
                r.bucket.resize(k);
                r.at.assign(nb + 1, 0);
                u64 z = 0;
                for (auto& t : by)
                    t.each(x, [&](const Listed* y, u64 m) {
                        for (u64 i = 0; i < m; i++)
                            r.at[(r.bucket[z++] = bucket(key_of(y[i].k1, y[i].k2), b0, b0 + nb) - b0) + 1]++;
                    });
                for (u32 b = 0; b < nb; b++)
                    r.at[b + 1] += r.at[b];
                z = 0;
                for (auto& t : by)
                    t.each(x, [&](const Listed* y, u64 m) {
                        for (u64 i = 0; i < m; i++)
                            r.all[r.at[r.bucket[z++]]++] = y[i];
                    });
                auto rows = make(first_row[x]);
                u64 to = first_row[x];
                for (u32 b = 0; b < nb; b++)
                    if (const u64 a = b ? r.at[b - 1] : 0; r.at[b] > a)
                        to = one(b0 + b, &r.all[a], r.at[b] - a, to, r, mixed, rows);
                if (to != first_row[x + 1])
                    throw std::runtime_error("phrases: rows of a shelf");
            };
            std::vector<u32> tasks, huge;
            for (u32 x = 0; x < ns; x++)
                if (count[x] > HUGE && shelf[s0 + x + 1] - shelf[s0 + x] == 1)
                    huge.push_back(x);
                else if (count[x])
                    tasks.push_back(x);
            std::stable_sort(tasks.begin(), tasks.end(), [&](u32 x, u32 y) {
                return first_row[x + 1] - first_row[x] > first_row[y + 1] - first_row[y];
            });
            std::vector<Mixed> rooms(threads);
#pragma omp parallel num_threads(threads)
            {
#pragma omp single nowait
                for (u32 x : huge)
#pragma omp task firstprivate(x)
                    walk_huge(by, x, count[x], first_row[x], strings,
                              strings ? &strings->blocks[shelf[s0 + x]] : nullptr, rooms, make);
                Room room;
#pragma omp for schedule(dynamic, 1)
                for (size_t i = 0; i < tasks.size(); i++)
// (a task of its own: a sort waits for its own parts only, and does not start on a huge bucket meanwhile)
#pragma omp task if (0) default(shared) firstprivate(i)
                    one_shelf(tasks[i], room, rooms[omp_get_thread_num()]);
            }
        }
        if (row != n / unit)
            throw std::runtime_error("phrases: rows lost");
        phrase.drop();
        common.drop();
        occ.drop();
        merged.drop();
        heads.drop();
        segments.clear();
        turn.drop();
        source.drop();
    }
    // a shelf of one bucket with so many suffixes that several threads sort and read it, as tasks
    template <class Make>
    void walk_huge(const std::vector<Lists::Thread>& by, u32 shelf, u64 k, u64 row, Prefixes* strings,
                   std::vector<Prefixes::Block>* blocks, std::vector<Mixed>& rooms, const Make& make) const {
        Items<u64> ref(k), more(k), key(k);
        Items<u8> share(k);
        std::vector<u64> first(by.size() + 1, 0);
        for (size_t t = 0; t < by.size(); t++)
            first[t + 1] = first[t] + (by[t].of.empty() ? 0 : by[t].of[shelf].n);
#pragma omp taskloop grainsize(1) default(shared)
        for (size_t t = 0; t < by.size(); t++) {
            u64 i = first[t];
            by[t].each(shelf, [&](const Listed* x, u64 m) {
                for (u64 j = 0; j < m; j++, i++) {
                    ref[i] = x[j].ref.a;
                    more[i] = x[j].ref.b;
                    key[i] = x[j].k1;
                }
            });
        }
        const Suffix s{T, *this};
        const StringSort<Suffix> sorter(s, ref.data(), more.data(), share.data());
        sorter.keyed(ref.data(), key.data(), k, 0, 0);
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
            read({&ref[a], &more[a], &key[a], &share[a], std::min(k - a, STEP), at[x]}, strings,
                 blocks ? &(*blocks)[x] : nullptr, rooms[omp_get_thread_num()], rows);
        }
    }
};

}  // namespace ilogs_search
