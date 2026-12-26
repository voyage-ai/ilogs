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
//
// The sequence of phrases repeats itself as the text does, so its suffixes are put in order in the same way: the ranks
// of the phrases, 4 bytes each with the highest first, are a text again (`unit` 4), about an eighth as long in phrases.
//
// The rows are gone through twice. The first time (walk, read) gives the BWT, the stored places and the frequent
// strings (prefixes.hpp): neighbouring phrase suffixes share what the sorting found, and the rows of one suffix share
// all of it. The second time (events) needs neither the text nor the sorted suffixes, only 4 bytes of each that are
// kept.
#pragma once
#include "libsais.h"
#include "prefixes.hpp"
#include "strsort.hpp"
#include <atomic>

namespace ilogs_search {

struct Phrases {
    static constexpr u32 W = 16, CUT = 32;
    static constexpr u64 FEW = 1 << 25;  // a sequence of fewer phrases is sorted by libsais
    static constexpr u64 LONG = 1024;    // the suffixes of phrases from this length on are also sorted by libsais
    static_assert(LONG >= 255);          // (what suffixes of these share is not known better than 255: see share)
    static constexpr u64 PLACE = (1ULL << 56) - 1;
    static constexpr u32 HAVE = 32;  // a phrase with so many occurrences keeps what follows them in common
    static constexpr u32 CAP = Prefixes::CAP;
    static constexpr u32 ROOM = 1 << 16;  // libsais is faster with some room after its result

    // An occurrence of a phrase
    struct Occurrence {
        u64 x;  // where it ends (with the W bytes): 43 bits | bytes after it that the one before shares: 13 | the
                // byte before it: 8
        u32 event;
        u32 rank;  // of what follows it
        u64 end() const { return x & ((1ULL << 43) - 1); }
        u32 same() const { return x >> 43 & 8191; }
        u8 before() const { return x >> 56; }
    };
    // A phrase suffix: a phrase in back order: 30 | the byte before it (WHOLE: it is the phrase): 8 | whether no other
    // phrase has it: 1 | length: 25
    struct Ref {
        static constexpr u8 WHOLE = 0xFE;  // not in the text
        static constexpr u32 LENGTH = 25;
        static u64 make(u64 q, u8 before, bool one, u64 l) { return q << 34 | (u64)before << 26 | (u64)one << 25 | l; }
        static u64 phrase(u64 r) { return r >> 34; }
        static u8 before(u64 r) { return r >> 26; }
        static bool one(u64 r) { return r >> 25 & 1; }
        static u32 length(u64 r) { return r & ((1u << LENGTH) - 1); }
    };

    template <class X> struct Big {  // memory that is given back by many threads
        X* p = nullptr;
        u64 n = 0;
        void make(u64 k) {
            drop();
            n = k;
            p = (X*)big_alloc(k * sizeof(X) + 64);
        }
        void drop() {
            if (p)
                big_drop(p, n * sizeof(X) + 64);
            p = nullptr;
        }
        operator X*() const { return p; }
        Big() = default;
        Big(const Big&) = delete;
        ~Big() { drop(); }
    };

    const u8* const T;  // zeros after its end, for 128 bytes
    const u64 n;
    const int threads;
    const u32 unit;               // bytes per symbol: 1, or 4; only what starts at a multiple of it counts
    u64 m = 0, d = 0;             // phrases, distinct ones
    Big<u64> start;               // of every phrase | the byte before << 56
    Big<u32> event, id;           // its event; its number: any, then in back order
    Big<u64> end;                 // of the distinct phrases, in back order: where one of them ends
    Big<u32> length, common, at;  // its length, what it shares with the one before (from the end), its first occurrence
    Big<Occurrence> occ;
    // The phrase suffixes are put in order and read in a few ranges, one after the other in the same memory: they take
    // more than all else. A range is the suffixes that start with some pairs of bytes
    static constexpr u64 PAIRS = 65536, RANGES = 4;
    std::vector<std::vector<u64>> pairs;  // by part of the phrases: the suffixes per pair of bytes
    std::vector<u32> range;               // the pairs where the ranges start; the end
    std::vector<u64> first_step;          // of every range; the end
    u64 nr = 0;                           // suffixes in this range
    Big<u64> refs;
    Big<u8> share;          // the bytes that each shares with the one before; 255: or more
    std::vector<u64> last;  // where the last row of every step is in the text
    // For the second time: per suffix (STEP for every step) its phrase in back order: 30 | whether it is the only one:
    // 1; per step the lengths of those that are not; the first row of every step
    Big<u32> kept;
    std::vector<std::vector<u32>> kept_lengths;
    std::vector<u64> first_row;
    // the phrases that are LONG, one after the other, and the order of the suffixes of that
    std::vector<std::pair<u32, u32>> long_at;  // phrase, its end there
    std::vector<int32_t> long_order;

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
        void fetch(u64 r) const { __builtin_prefetch(p.end + Ref::phrase(r)); }
        u64 at(u64 r) const { return p.end[Ref::phrase(r)] - Ref::length(r); }
        u64 order(u64 r) const {
            const std::pair<u32, u32> q((u32)Ref::phrase(r), 0);
            const auto x = std::lower_bound(p.long_at.begin(), p.long_at.end(), q);
            return (u32)p.long_order[x->second - Ref::length(r)];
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

    // 1. the phrases, and their hashes to `hash`
    void cut(Big<u64>& hash) {
        u32 G[256];
        u64 x = 88172645463325252ULL;
        for (u32& g : G) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            g = x >> 16;
        }
        const u32 every = std::max<u64>(CUT, n / 1900000000), least = ~0u / every * unit;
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
                if (i >= n || g < least || T[i] == 0xFF) {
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

    // 2. the distinct phrases: `id` is any number of its own; an occurrence of each, and how many there are. Equal
    // hashes are not enough: the bytes are compared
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
        std::vector<std::vector<u64>> first(SH);
        std::vector<std::vector<u32>> times(SH);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u64 s = 0; s < SH; s++) {
            const Item* x = item + sh[s];
            const u64 k = sh[s + 1] - sh[s];
            u64 size = 64;
            while (size < 2 * k)
                size *= 2;
            std::vector<u32> table(size, ~0u);
            std::vector<u64> hashes;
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
                        id[i] = table[y] = (u32)hashes.size();
                        hashes.push_back(x[j].hash);
                        first[s].push_back(i);
                        times[s].push_back(1);
                        break;
                    }
                    if (hashes[r] == x[j].hash) {
                        const u64 o = first[s][r], b = begin(o);
                        if (begin(o + 1) + W - b == l && !memcmp(T + a, T + b, l)) {
                            id[i] = r;
                            times[s][r]++;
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
        many.make(d);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u64 s = 0; s < SH; s++) {
            for (u64 j = sh[s]; j < sh[s + 1]; j++) {
                if (j + 16 < sh[s + 1])
                    __builtin_prefetch(id + item[j + 16].i, 1);
                id[item[j].i] += to[s];
            }
            std::copy(first[s].begin(), first[s].end(), one + to[s]);
            std::copy(times[s].begin(), times[s].end(), many + to[s]);
        }
    }

    // 3. the sequence of phrases as their ranks (for its suffixes), then all about the distinct phrases in back order;
    // false: too long a phrase
    bool order(const Big<u64>& one, const Big<u32>& many, Big<int32_t>& sequence) {
        constexpr u64 AHEAD = 24;
        Big<u64> a;
        Big<u32> rank;
        a.make(d);
        rank.make(d);
        const auto copy = [&] {
#pragma omp parallel for schedule(static) num_threads(threads)
            for (u64 i = 0; i < d; i++)
                a[i] = one[i];
        };
        const auto ranks = [&] {  // by the number of a phrase
#pragma omp parallel for schedule(static) num_threads(threads)
            for (u64 i = 0; i < d; i++) {
                if (i + 2 * AHEAD < d)
                    __builtin_prefetch(id + a[i + 2 * AHEAD]);
                if (i + AHEAD < d)
                    __builtin_prefetch(rank + id[a[i + AHEAD]], 1);
                rank[id[a[i]]] = (u32)i;
            }
        };
        copy();
        sort_all(Whole{T, start}, a, d);
        ranks();
        sequence.make(m);
#pragma omp parallel for schedule(static) num_threads(threads)
        for (u64 i = 0; i < m; i++) {
            if (i + AHEAD < m)
                __builtin_prefetch(rank + id[i + AHEAD]);
            sequence[i] = (int32_t)rank[id[i]];
        }
        copy();
        sort_all(Backwards{T, start}, a, d);
        ranks();
        end.make(d);
        length.make(d);
        common.make(d + 1);
        at.make(d + 1);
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
            if (l >> Ref::LENGTH)
                ok = false;
            end[i] = x + l;
            length[i] = (u32)l;
            at[i + 1] = many[id[a[i]]];
        }
        for (u64 i = 0; i < d; i++)
            at[i + 1] += at[i];
#pragma omp parallel for schedule(dynamic, 4096) num_threads(threads)
        for (u64 i = 1; i < d; i++) {
            if (i + 16 < d)
                __builtin_prefetch(T + end[i + 16] - 32);
            const u8 *x = T + end[i] - 1, *y = T + end[i - 1] - 1;
            const u32 most = std::min(length[i], length[i - 1]);
            u32 l = 0;
            while (l < most && x[-(int64_t)l] == y[-(int64_t)l])
                l++;
            common[i] = l;
        }
#pragma omp parallel for schedule(static) num_threads(threads)
        for (u64 i = 0; i < m; i++) {
            if (i + AHEAD < m)
                __builtin_prefetch(rank + id[i + AHEAD]);
            id[i] = rank[id[i]];
        }
        return ok;
    }

    // the suffixes of the sequence of phrases, in order
    void sort_sequence(Big<int32_t>& sequence, Big<int32_t>& sa) const {
        sa.make(m + ROOM);
        if (m >= FEW) {
            // as a text. It starts with a symbol that is greater than all others and starts a phrase, as an event does
            Big<u8> text;
            text.make((m + 1) * 4 + 128);
            text[0] = 0xFF;
#pragma omp parallel for schedule(static) num_threads(threads)
            for (u64 i = 0; i < m; i++) {
                const u32 x = __builtin_bswap32((u32)sequence[i]);
                memcpy(text + 4 * (i + 1), &x, 4);
            }
            Phrases p(text, (m + 1) * 4, threads, 4);
            if (p.sort()) {
                sequence.drop();
                p.walk(false, [&](u64 g, u64 s, u64 row, Mixed& room) {
                    p.read(g, s, row, nullptr, 4, nullptr, room, 0, [&](u64 r, u64 at) {
                        if (at)
                            sa[r] = (int32_t)(at / 4 - 1);
                    });
                });
                return;
            }
        }
        if (libsais_int_omp(sequence, sa, (int32_t)m, (int32_t)d, ROOM, threads))
            throw std::runtime_error("libsais");
        sequence.drop();
    }

    // 4. the occurrences of every phrase, in the order of what follows
    void occurrences(Big<int32_t>& sequence) {
        constexpr u64 B = 2048, AHEAD = 24;
        Big<int32_t> sa;
        sort_sequence(sequence, sa);
        struct Item {
            u32 q, rank, i;
        };
        Big<Item> item;
        item.make(m);
        const u64 P = threads * 4, per = m / B + 1;
        std::vector<std::vector<u64>> count(P, std::vector<u64>(B, 0));
        const auto each = [&](u64 p, auto f) {  // f(phrase, rank of what follows, occurrence)
            if (!p)
                f(id[m - 1], 0, m - 1);
            const u64 e = m * (p + 1) / P;
            for (u64 j = m * p / P; j < e; j++) {
                if (j + AHEAD < e)
                    __builtin_prefetch(id + sa[j + AHEAD] - 1);
                if (sa[j])
                    f(id[sa[j] - 1], j + 1, sa[j] - 1);
            }
        };
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u64 p = 0; p < P; p++)
            each(p, [&](u32 q, u64, u64) { count[p][at[q] / per]++; });
        const std::vector<u64> to = places(count, B);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u64 p = 0; p < P; p++)
            each(p, [&](u32 q, u64 r, u64 i) { item[count[p][at[q] / per]++] = {q, (u32)r, (u32)i}; });
        sa.drop();
        id.drop();
        occ.make(m);
#pragma omp parallel num_threads(threads)
        {
            std::vector<u32> have;
            std::vector<u64> ends;
            std::vector<uint16_t> same;
#pragma omp for schedule(dynamic, 1)
            for (u64 b = 0; b < B; b++) {
                const u64 a = to[b], e = to[b + 1];
                if (a == e)
                    continue;
                u32 lo = ~0u, hi = 0;
                for (u64 j = a; j < e; j++) {
                    lo = std::min(lo, item[j].q);
                    hi = std::max(hi, item[j].q);
                }
                have.assign(hi - lo + 1, 0);
                for (u64 j = a; j < e; j++) {
                    if (j + AHEAD < e) {
                        __builtin_prefetch(start + item[j + AHEAD].i);
                        __builtin_prefetch(event + item[j + AHEAD].i);
                    }
                    const Item& x = item[j];
                    const u64 to_end = (begin(x.i + 1) + W) | start[x.i] >> 56 << 56;
                    occ[at[x.q] + have[x.q - lo]++] = {to_end, event[x.i], x.rank};
                }
                for (u64 q = lo; q <= hi; q++) {
                    const u32 k = have[q - lo];
                    if (k < HAVE || unit > 1)  // (for the strings)
                        continue;
                    Occurrence* const o = occ + at[q];
                    if (ends.size() < k) {
                        ends.resize(k * 2);
                        same.resize(k * 2);
                    }
                    for (u32 j = 0; j < k; j++)
                        ends[j] = o[j].end();
                    shared(ends.data(), k, same.data());
                    for (u32 j = 1; j < k; j++)
                        o[j].x |= (u64)same[j] << 43;
                }
            }
        }
        start.drop();
        event.drop();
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

    // f(pair of bytes, suffix) for the suffixes of the distinct phrases in part p of them
    template <class F> void each_suffix(u64 p, F f) const {
        const u64 P = pairs.size(), e = d * (p + 1) / P;
        for (u64 q = d * p / P; q < e; q++) {
            if (q + 8 < e)
                __builtin_prefetch(T + end[q + 8] - length[q + 8]);
            const u64 l = length[q], next = common[q + 1];
            for (u64 i = std::max(common[q], W) / unit * unit + unit; i <= l; i += unit) {
                const u8* t = T + end[q] - i;
                f((u32)t[0] << 8 | t[1], Ref::make(q, i == l ? Ref::WHOLE : t[-1], next < i, i));
            }
        }
    }
    // 5. how many there are, and the ranges
    void ranges() {
        pairs.assign(std::min<u64>(threads * 8, d / 4096 + 1), std::vector<u64>(PAIRS, 0));
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u64 p = 0; p < pairs.size(); p++)
            each_suffix(p, [&](u32 b, u64) { pairs[p][b]++; });
        std::vector<u64> k(PAIRS, 0);
        u64 all = 0, most = 0, z = 0;
        for (auto& p : pairs)
            for (u64 b = 0; b < PAIRS; b++) {
                k[b] += p[b];
                all += p[b];
            }
        const u64 want = all / std::min(RANGES, all / (1 << 28) + 1) + 1;
        range.assign(1, 0);
        first_step.assign(1, 0);
        for (u64 b = 0; b < PAIRS; b++) {
            z += k[b];
            if (b + 1 == PAIRS || z >= want) {
                range.push_back((u32)b + 1);
                first_step.push_back(first_step.back() + (z + STEP - 1) / STEP);
                most = std::max(most, z);
                z = 0;
            }
        }
        refs.make(most);
        share.make(most);
        last.assign(steps(), 0);
        printf("[stat] phrase suffixes %llu\n", (unsigned long long)all);
    }
    // 6. the suffixes of range g, in order
    void suffixes(u64 g) {
        const u64 P = pairs.size(), from = range[g], B = range[g + 1] - from;
        std::vector<std::vector<u64>> count(P);
        for (u64 p = 0; p < P; p++)
            count[p].assign(pairs[p].begin() + from, pairs[p].begin() + from + B);
        const std::vector<u64> to = places(count, B);
        nr = to[B];
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u64 p = 0; p < P; p++)
            each_suffix(p, [&](u32 b, u64 r) {
                if (b - from < B)
                    refs[count[p][b - from]++] = r;
            });
        std::vector<u32> by(B);
        for (u64 b = 0, before = PAIRS; b < B; b++) {
            by[b] = (u32)b;
            if (to[b] < to[b + 1]) {
                if (before == PAIRS && g)  // the last pair of the ranges before
                    before = last_pair;
                share[to[b]] = before < PAIRS && before >> 8 == (from + b) >> 8;
                before = last_pair = from + b;
            }
        }
        std::sort(by.begin(), by.end(), [&](u32 x, u32 y) { return to[x + 1] - to[x] > to[y + 1] - to[y]; });
        const Suffix s{T, *this};
        const StringSort<Suffix> sorter(s, refs, share);
#pragma omp parallel num_threads(threads)
#pragma omp single
        for (u32 b : by)
#pragma omp task firstprivate(b) if (to[b + 1] - to[b] > 64)
            sorter.sort(refs + to[b], to[b + 1] - to[b], 2);
    }
    u64 last_pair = PAIRS;
    // the long phrases: their suffixes share much with each other (runs of one byte), so they are sorted once; false:
    // too many
    bool long_ones() {
        u64 z = 0;
        for (u64 q = 0; q < d; q++)
            if (length[q] >= LONG) {
                z += length[q];
                if (z >> 30)
                    return false;
                long_at.push_back({(u32)q, (u32)z});
            }
        std::vector<u8> text(z);
        std::vector<int32_t> sa(z);
        for (auto& x : long_at)
            memcpy(text.data() + x.second - length[x.first], T + end[x.first] - length[x.first], length[x.first]);
        if (z && libsais_omp(text.data(), sa.data(), (int32_t)z, 0, nullptr, threads))
            throw std::runtime_error("libsais");
        long_order.resize(z);
        for (u64 i = 0; i < z; i++)
            long_order[sa[i]] = (int32_t)i;
        return true;
    }

    bool has_mark() const {  // whether the text has the byte that says WHOLE
        std::atomic<bool> yes{false};
#pragma omp parallel for schedule(static) num_threads(threads)
        for (u64 a = 0; a < n; a += 1 << 20)
            if (memchr(T + a, Ref::WHOLE, std::min<u64>(n - a, 1 << 20)))
                yes = true;
        return yes;
    }

    // all but the suffixes of the phrases and the rows; false: not a text for this
    bool sort() {
        if (n < 1000 || T[0] != 0xFF || n >> 43 || (unit == 1 && (T[n - 1] != 0xFA || has_mark())))
            return false;
        Timer tm;
        Big<u64> hash, one;
        Big<u32> many;
        Big<int32_t> sequence;
        cut(hash);
        if (m + ROOM >= 1ULL << 31)
            return false;
        tm.step("cut into phrases");
        distinct(hash, one, many);
        tm.step("distinct phrases");
        if (d >> 30 || !order(one, many, sequence) || !long_ones())
            return false;
        one.drop();
        many.drop();
        printf("[stat] phrases %llu distinct %llu\n", (unsigned long long)m, (unsigned long long)d);
        tm.step("order of the phrases");
        occurrences(sequence);
        tm.step("occurrences of the phrases");
        ranges();
        return true;
    }

    // The rows of one phrase suffix that several phrases have
    struct Mixed {
        std::vector<u64> k, t;  // rank << 32 | number
        std::vector<u64> ends;
        std::vector<u32> event, from;
        std::vector<u8> before;
        std::vector<uint16_t> same;
        void room(u64 x) {
            if (k.size() < x) {
                k.resize(2 * x);
                t.resize(2 * x);
                ends.resize(2 * x);
                event.resize(2 * x);
                before.resize(2 * x);
                same.resize(2 * x);
            }
        }
    };
    u64 last_phrase(u64 r) const {  // past the phrases that have it
        return Ref::one(r) ? Ref::phrase(r) + 1 : past(Ref::phrase(r), Ref::length(r));
    }
    u64 past(u64 q, u32 l) const {  // the phrases from q on that share their last l bytes
        do
            q++;
        while (common[q] >= l);
        return q;
    }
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
    u64 rows(u64 r) const { return at[last_phrase(r)] - at[Ref::phrase(r)]; }
    u64 mixed(u64 r, Mixed& x) const {
        const u64 q = Ref::phrase(r), e = last_phrase(r), a = at[q], k = at[e] - a;
        const u32 l = Ref::length(r);
        x.room(k);
        x.from.clear();
        const auto text = [&](const Occurrence& o) {
            return o.end() - l - 1;
        };
        bool all = true;  // the same byte before all
        for (u64 p = q + 1; p < e && all; p++)
            all = common[p] > l;
        for (u64 p = q, j = 0; p < e; p++) {
            x.from.push_back((u32)j);
            const u8 c = length[p] == l ? Ref::WHOLE : all ? Ref::before(r) : T[text(occ[a + j])];
            for (const u64 z = at[p + 1] - a; j < z; j++) {
                x.k[j] = (u64)occ[a + j].rank << 32 | j;
                x.before[j] = c;
            }
        }
        merge(x, k);
        for (u64 i = 0; i < k; i++) {
            const u32 j = (u32)x.k[i];
            const Occurrence& o = occ[a + j];
            x.ends[i] = o.end();
            x.t[i] = x.before[j] == Ref::WHOLE ? o.before() : x.before[j];
        }
        for (u64 i = 0; i < k; i++)
            x.before[i] = (u8)x.t[i];
        return k;
    }

    static constexpr u64 STEP = 1 << 14;  // phrase suffixes that one thread reads at a time
    u64 steps() const { return first_step.back(); }
    void ahead(u64 i, u64 e) const {
        if (i + 32 < e) {
            __builtin_prefetch(at + Ref::phrase(refs[i + 32]));
            if (!Ref::one(refs[i + 32]))
                __builtin_prefetch(common + Ref::phrase(refs[i + 32]) + 1);
        }
        if (i + 16 < e) {
            const u32 a = at[Ref::phrase(refs[i + 16])];
            __builtin_prefetch(occ + a);
            __builtin_prefetch(occ + a + 4);
        }
        if (i + 8 < e && share[i + 8] < 8)
            __builtin_prefetch(T + occ[at[Ref::phrase(refs[i + 8])]].end() - Ref::length(refs[i + 8]));
    }
    // The first rows of the steps of range g, which starts with row `row`; then the row after it
    std::vector<u64> first_rows(u64 g, u64 row) {
        std::vector<u64> to(first_step[g + 1] - first_step[g] + 1, 0);
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads)
        for (u64 s = 0; s < to.size() - 1; s++)
            for (u64 i = s * STEP, e = std::min(nr, i + STEP); i < e; i++) {
                if (i + 24 < e) {
                    __builtin_prefetch(at + Ref::phrase(refs[i + 24]));
                    if (!Ref::one(refs[i + 24]))
                        __builtin_prefetch(common + Ref::phrase(refs[i + 24]) + 1);
                }
                to[s + 1] += rows(refs[i]);
                if (i + 1 == e)
                    last[first_step[g] + s] = last_place(refs[i]);
            }
        to[0] = row;
        for (u64 s = 0; s + 1 < to.size(); s++)
            to[s + 1] += to[s];
        return to;
    }
    // f(range, step, first row, room of the thread) for all steps, by many threads; it calls read(). keep: events()
    // will be asked for
    template <class F> void walk(bool keep, F f) {
        u64 row = 0;
        if (keep) {
            kept.make(steps() * STEP);
            kept_lengths.resize(steps());
        }
        first_row.clear();
        for (u64 g = 0; g + 1 < range.size(); g++) {
            Timer tm;
            suffixes(g);
            tm.step("suffixes of the phrases");
            const std::vector<u64> to = first_rows(g, row);
            row = to.back();
            first_row.insert(first_row.end(), to.begin(), to.end() - 1);
            if (row > n / unit)
                break;
#pragma omp parallel num_threads(threads)
            {
                Mixed room;
#pragma omp for schedule(dynamic, 1)
                for (u64 s = 0; s < to.size() - 1; s++)
                    f(g, first_step[g] + s, to[s], room);
            }
            tm.step("their rows");
        }
        if (row != n / unit)
            throw std::runtime_error("phrases: rows lost");
        first_row.push_back(row);
        refs.drop();
        share.drop();
        end.drop();
        length.drop();
    }
    void drop_rows() {
        kept.drop();
        occ.drop();
        at.drop();
        common.drop();
        kept_lengths.clear();
    }
    // After walk(true): f(events, how many) for the rows of step s, in order
    template <class F> void events(u64 s, Mixed& x, F f) const {
        const u32 *const k = kept + s * STEP, *l = kept_lengths[s].data();
        for (u64 i = 0, row = first_row[s]; row < first_row[s + 1]; i++) {
            if (i + 32 < STEP)
                __builtin_prefetch(at + (k[i + 32] >> 1));
            if (i + 16 < STEP)
                __builtin_prefetch(occ + at[k[i + 16] >> 1]);
            const u64 q = k[i] >> 1, e = k[i] & 1 ? q + 1 : past(q, *l++), a = at[q], m = at[e] - a;
            x.room(m);
            if (e == q + 1)
                for (u64 j = 0; j < m; j++)
                    x.event[j] = occ[a + j].event;
            else {
                x.from.clear();
                for (u64 p = q; p < e; p++) {
                    x.from.push_back((u32)(at[p] - a));
                    for (u64 j = at[p]; j < at[p + 1]; j++)
                        x.k[j - a] = (u64)occ[j].rank << 32 | (j - a);
                }
                merge(x, m);
                for (u64 j = 0; j < m; j++)
                    x.event[j] = occ[a + (u32)x.k[j]].event;
            }
            f(x.event.data(), m);
            row += m;
        }
    }
    // where the last row of a phrase suffix is in the text
    u64 last_place(u64 r) const {
        const u64 a = at[Ref::phrase(r)], e = at[last_phrase(r)];
        const Occurrence* o = occ + a;
        for (u64 j = a; j < e; j++)
            if (occ[j].rank >= o->rank)
                o = occ + j;
        return o->end() - Ref::length(r);
    }

    // The rows of step s (of range g), the first of which is `row`: the bytes before them to bwt[], if any,
    // place(row, place in the text) for those whose place is a multiple of S (a power of two), and the strings
    template <class F>
    void read(u64 g, u64 s, u64 row, u8* bwt, u64 S, Prefixes* strings, Mixed& x, int thread, F place) {
        const u64 from = (s - first_step[g]) * STEP, e = std::min(nr, from + STEP);
        Prefixes::Block* B = nullptr;
        std::vector<Entry>* es = nullptr;
        std::vector<HeavyNode>* ns = nullptr;
        Prefixes::Bits late;
        u64 before = 0;  // the place of the last row
        u32* const keep = kept ? kept + s * STEP : nullptr;
        if (strings) {
            B = &strings->blocks[s];
            B->clear();
            es = &strings->entries[thread];
            ns = &strings->nodes[thread];
            if (s)
                before = last[s - 1];
        }
        for (u64 i = from; i < e; i++) {
            ahead(i, e);
            const u64 r = refs[i], q = Ref::phrase(r);
            const u32 l = Ref::length(r);
            const bool one = Ref::one(r);
            const Occurrence* const o = occ + at[q];
            const u64 k = one ? at[q + 1] - at[q] : mixed(r, x);
            if (keep) {
                keep[i - from] = (u32)q << 1 | one;
                if (!one)
                    kept_lengths[s].push_back(l);
            }
            const auto at_end = [&](u64 j) {
                return one ? o[j].end() : x.ends[j];
            };
            if (one) {
                const u8 c = Ref::before(r);
                for (u64 j = 0; j < k; j++) {
                    if (bwt)
                        bwt[row + j] = c == Ref::WHOLE ? o[j].before() : c;
                    if (const u64 p = o[j].end() - l; !(p & (S - 1)))
                        place(row + j, p);
                }
            } else {
                if (bwt)
                    memcpy(bwt + row, x.before.data(), k);
                for (u64 j = 0; j < k; j++)
                    if (const u64 p = x.ends[j] - l; !(p & (S - 1)))
                        place(row + j, p);
            }
            if (strings) {
                const u64 p = at_end(0) - l;
                u32 v = row ? share[i] : 0;
                if (v == 255)
                    v = equal(before, p, 0, CAP);
                if (v < 32)
                    strings->start(*B, row, p, v, *es);
                if (v < 8 && p + 8 < n) {  // not those with the end of the text
                    u64 w;
                    memcpy(&w, T + p, 8);
                    strings->put_bytes(w, late);
                }
                if (row)
                    Prefixes::range(*B, row, before, v, *ns);
                // what the rows share beyond the suffix matters only if a string or a node can be within them
                if (k >= NODE_ROWS || (l < 32 && k >= START_ROWS)) {
                    if (!one)
                        shared(x.ends.data(), k, x.same.data());
                    for (u64 j = 1; j < k; j++) {
                        v = std::min(CAP, l + (one ? o[j].same() : x.same[j]));
                        if (v < 32)
                            strings->start(*B, row + j, at_end(j) - l, v, *es);
                        Prefixes::range(*B, row + j, at_end(j - 1) - l, v, *ns);
                    }
                } else if (k > 1)
                    Prefixes::range(*B, row + 1, p, std::min(CAP, l), *ns);
                before = at_end(k - 1) - l;
            }
            row += k;
        }
        if (strings)
            strings->finish(late);
    }
};

}  // namespace ilogs_search
