// What the frequent strings of a text are, read off its suffixes in order while ilogs_build2 has them (and the text) in
// memory: the nodes of the suffix tree with many rows, and the shallow ones with fewer (for ilogs_heavy). They follow
// from the common prefix of every row with the row before it, so that a row costs one or two reads of the text, where a
// search from string to string costs several per string.
//
// Nodes: the ranges of rows around which fewer bytes are common than within. Only ranges of NODE_ROWS rows or more
// count, and such a range holds two neighbours of the rows that are multiples of GAP = NODE_ROWS / 2. So the prefix
// that two such rows have in common bounds the depth of the nodes there: the bytes that all rows of a gap share need no
// comparison, nor do those beyond what the gap and the two around it share.
//
// Also the filter of ilogs_typos, which has a bit for every 8 bytes that occur: equal ones follow each other here, so
// each is put in once and not for every place in the text.
#pragma once
#include "builders.hpp"
#include "index/listed.hpp"
#include "index/typos.hpp"
#include <array>

namespace ilogs_search {

constexpr u64 NODE_ROWS = 256, NODE_DEPTH = HT_MAXD;  // of the nodes in ht.bin and those with a record
// a node of ilogs_heavy: its rows [lo, hi), the place of the first one, its depth d and the depth pd of its parent
struct HeavyNode {
    u64 lo, hi, pos;
    uint32_t d, pd;
};

// a node with fewer rows, FEW to MANY - 1 of listed.hpp: first row 36 | rows 8 | depth up to SHORT 6 | place 36
struct __attribute__((packed)) SmallNode {
    u64 a;
    u32 b;
    SmallNode() = default;
    SmallNode(u64 lo, u64 rows, u32 d, u64 pos) : a(lo | rows << 36 | (u64)d << 44 | pos << 50), b((u32)(pos >> 14)) {}
    u64 lo() const { return a & ((1ULL << 36) - 1); }
    u64 rows() const { return a >> 36 & 255; }
    u32 depth() const { return a >> 44 & 63; }
    u64 pos() const { return a >> 50 | (u64)b << 14; }
};
static_assert(sizeof(SmallNode) == 12);

// Lists that one builder leaves for another in memory, next to the events of the rows. ILOGS_LISTS has empty files for
// them, "NAME=FILE NAME=FILE", which add.py holds open (InMemory there)
struct ListHeader {
    u64 n, count, least, what;  // rows of the index; items; what the list was made with
};
static inline std::string list_name(const std::string& what) {  // empty: this list is not wanted
    const char* e = getenv("ILOGS_LISTS");
    const std::string all = e ? std::string(" ") + e + " " : "";
    const size_t at = all.find(" " + what + "=");
    if (at == std::string::npos)
        return "";
    const size_t from = at + what.size() + 2;
    return all.substr(from, all.find(' ', from) - from);
}
// part: the items, where they lie in memory and how many bytes
static void leave_list(const std::string& f, const ListHeader& h, const std::vector<std::pair<const void*, u64>>& part,
                       int threads) {
    if (f.empty())
        return;
    const int fd = open(f.c_str(), O_RDWR | O_TRUNC);
    if (fd < 0)
        throw std::runtime_error("write " + f);
    std::vector<u64> at(part.size() + 1, sizeof h);
    for (size_t i = 0; i < part.size(); i++)
        at[i + 1] = at[i] + part[i].second;
    std::atomic<bool> ok{ftruncate(fd, at.back()) == 0 && pwrite(fd, &h, sizeof h, 0) == sizeof h};
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (size_t i = 0; i < part.size(); i++)
        for (u64 k = 0, m = part[i].second; k < m;) {
            const ssize_t w = pwrite(fd, (const u8*)part[i].first + k, std::min<u64>(m - k, 1 << 26), at[i] + k);
            if (w <= 0) {
                ok = false;
                break;
            }
            k += w;
        }
    if (close(fd) || !ok)
        throw std::runtime_error("write " + f);
}
// whether ilogs_build2 left the list; its builder then needs no text index, and can run before that is written
static inline bool list_left(const char* what) {
    const std::string f = list_name(what);
    if (!f.empty() && (access(f.c_str(), F_OK) || !file_size(f)))
        throw std::runtime_error(std::string("a list that ilogs_build2 left in memory is gone: ") + what);
    return !f.empty();
}
// the list, whose memory is given back; empty if none was wanted
template <class X> static Items<X> take_list(const std::string& f, u64 n, u64 least, u64 what, int threads) {
    Items<X> v;
    if (f.empty())
        return v;
    const int fd = open(f.c_str(), O_RDWR);
    if (fd < 0)
        throw std::runtime_error("a list that ilogs_build2 left in memory is gone: " + f);
    ListHeader h;
    if (pread(fd, &h, sizeof h, 0) != sizeof h || h.n != n || h.least != least || h.what != what ||
        file_size(f) != sizeof h + h.count * sizeof(X))
        throw std::runtime_error("made with other options: " + f);
    v.resize(h.count);
    std::atomic<bool> ok{true};
    const u64 C = 1 << 26, m = h.count * sizeof(X);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (u64 a = 0; a < m; a += C)
        for (u64 k = a; k < std::min(m, a + C);) {
            const ssize_t r = pread(fd, (u8*)v.data() + k, std::min(m, a + C) - k, sizeof h + k);
            if (r <= 0) {
                ok = false;
                break;
            }
            k += r;
        }
    ok = ftruncate(fd, 0) == 0 && ok;
    close(fd);
    if (!ok)
        throw std::runtime_error("read " + f);
    return v;
}
// How often the strings of the typo filter with each hash of their first 4 bytes are split (Typos::split), from the
// different strings among 1 / 256 of all, chosen by their hash, which counts frequent and rare ones alike.
// text(a, m, room): the bytes [a, a + m) of the text
template <class F> static std::vector<u64> typo_splits(u64 n, int threads, F text) {
    constexpr u64 SAMPLE = 256, CHUNK = 1 << 24;
    std::vector<std::array<std::vector<u64>, 256>> by(threads);
#pragma omp parallel num_threads(threads)
    {
        std::string room;
        auto& part = by[omp_get_thread_num()];
        // Suppress only exact repeated values in this small cache. Every
        // collision just contributes another value for the global unique.
        std::vector<u64> recent(65536);
        bool saw_zero = false;
        std::array<size_t, 256> cap;
        cap.fill(4096);
#pragma omp for schedule(dynamic, 1) nowait
        for (u64 a = 0; a < n; a += CHUNK) {
            const u64 m = std::min(CHUNK + 7, n - a);
            const u8* const p = text(a, m, room);
            const __m512i K = _mm512_set1_epi64((long long)0x9E3779B97F4A7C15ULL);
            const __m512i eight =
                _mm512_set_epi64(0x0E0D0C0B0A090807, 0x0D0C0B0A09080706, 0x0C0B0A0908070605, 0x0B0A090807060504,
                                 0x0A09080706050403, 0x0908070605040302, 0x0807060504030201, 0x0706050403020100);
            for (u64 i = 0; i + 8 <= m; i += 8) {  // the strings that start at p[i .. i + 7]
                const __m128i x = _mm_maskz_loadu_epi8((__mmask16)((1u << std::min<u64>(16, m - i)) - 1), p + i);
                const __m512i w = _mm512_permutexvar_epi8(eight, _mm512_castsi128_si512(x));
                __m512i y = _mm512_mullo_epi64(w, K);
                y = _mm512_mullo_epi64(_mm512_xor_si512(y, _mm512_srli_epi64(y, 32)), K);
                u32 k = _mm512_testn_epi64_mask(y, _mm512_set1_epi64((long long)((SAMPLE - 1) << 56)));
                if (m - i < 15)
                    k &= (1u << (m - i - 7)) - 1;
                if (!k)
                    continue;
                alignas(64) u64 v[8];
                _mm512_store_si512(v, w);
                for (; k; k &= k - 1) {
                    const u64 item = v[__builtin_ctz(k)];
                    u64& slot = recent[_mm_crc32_u64(0, item) & 65535];
                    if (item == slot && (item || saw_zero))
                        continue;
                    saw_zero |= item == 0;
                    slot = item;
                    const auto bucket = Typos::group(item) >> 56;
                    auto& dst = part[bucket];
                    dst.push_back(item);
                    // Bound the temporary space even for a repeated pair
                    // of strings colliding in the cache. Re-sort only after
                    // the number of keys has doubled.
                    if (dst.size() >= cap[bucket]) {
                        std::sort(dst.begin(), dst.end());
                        dst.erase(std::unique(dst.begin(), dst.end()), dst.end());
                        cap[bucket] = std::max<size_t>(4096, 2 * dst.size());
                    }
                }
            }
        }
    }
    std::vector<u64> split(Typos::SPLIT, 0);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (size_t i = 0; i < 256; i++) {  // (each has its own words of split)
        size_t size = 0;
        for (auto& t : by)
            size += t[i].size();
        std::vector<u64> v;
        v.reserve(size);
        for (auto& t : by) {
            v.insert(v.end(), t[i].begin(), t[i].end());
            std::vector<u64>().swap(t[i]);
        }
        for (u64& w : v)
            w = w << 32 | w >> 32;  // those with the same first bytes follow each other
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        std::vector<u32> k(1 << (Typos::SPLIT_BITS - 8), 0);  // the most strings of one group
        for (size_t a = 0, e; a < v.size(); a = e) {
            for (e = a + 1; e < v.size() && v[e] >> 32 == v[a] >> 32; e++) {
            }
            u32& most = k[Typos::group(v[a] >> 32) >> (64 - Typos::SPLIT_BITS) & (k.size() - 1)];
            most = std::max(most, (u32)(e - a));
        }
        for (size_t j = 0; j < k.size(); j++) {
            u64 s = 0;
            while (s < 15 && k[j] * SAMPLE > Typos::MOST << s)
                s++;
            split[(i * k.size() + j) / 16] |= s << (4 * (j % 16));
        }
    }
    return split;
}

// The rows are read block by block by many threads; what crosses the border of a block is put together at the end.
struct Prefixes {
    // Rows that share CAP bytes or more are one node of that depth, however much more they share: a string that is only
    // in long repeated passages has rows like any other
    static constexpr u64 GAP = NODE_ROWS / 2, CAP = NODE_DEPTH;
    // a list per thread; far apart in memory, as threads that write to one line of it wait for each other
    template <class X> struct alignas(128) List {
        Chain<X> items;
        Memory::Part from;
        explicit List(Memory& m) : from(m) {}
        void push_back(const X& x) { items.push(x, from); }
    };
    // rows that share more than the rows before `lo`: v bytes; at: the place of row lo
    struct Open {
        u64 lo, at;
        u32 v;
    };
    struct Low {  // a row that shares v bytes with the row before (place at), fewer than all earlier rows of the block
        u64 row, at;
        u32 v;
    };
    struct alignas(128) Block {
        void clear() { first = lo = ~0ULL; }
        // For a block that does not know the row before its own: its first row and the place of that, and the place of
        // its last row. What the first row shares with the one before is found at the end (join)
        u64 row = ~0ULL, at_first = 0, last = 0;
        u32 v = 0;
        void begin(u64 r, u64 p) {
            row = r;
            at_first = p;
        }
        u64 first;   // the first row where a string of SHORT bytes starts; ~0: none
        u64 lo, at;  // the last such string that starts: its first row (~0: none) and the place of that
        std::vector<Low> low;
        std::vector<Open> open;
    };
    const u8* T;  // readable for 64 + 32 bytes past its end
    const u64 n;
    std::vector<std::vector<Block>> blocks;  // in order, in groups of any size
    Memory memory;
    std::vector<List<HeavyNode>> nodes;  // per thread
    std::vector<List<SmallNode>> few;    // per thread
    const u64 words;                     // of the filter
    Zeros<u64> filter;                   // of typos.bin, and then its table of splits
    struct Bit {
        u64 word, bit;
    };
    // the bits that a thread sets next: the memory of each was asked for when it was put here
    struct Bits {
        Bit b[32] = {};
        u32 i = 0;
    };

    Prefixes(const u8* T, u64 n, int threads)
        : T(T), n(n), nodes(threads, List<HeavyNode>(memory)), few(threads, List<SmallNode>(memory)),
          words(Typos::filter_words(n)) {
        const auto split = typo_splits(n, threads, [&](u64 a, u64, std::string&) { return T + a; });
        filter.make(words + split.size());
        std::copy(split.begin(), split.end(), filter + words);
    }

    void set(Bit x) {
        if (x.bit & ~__atomic_load_n(&filter[x.word], __ATOMIC_RELAXED))
            __atomic_fetch_or(&filter[x.word], x.bit, __ATOMIC_RELAXED);
    }
    void put_bytes(u64 w, Bits& late) {  // the 8 bytes w occur
        u32 x;
        const u64 at = Typos::place(w, words, &filter[words], x);
        x ^= w >> 32 & 255;
        Bit& b = late.b[late.i++ % 32];
        set(b);
        b = {at + (x >> 6), 1ULL << (x & 63)};
        __builtin_prefetch(&filter[b.word], 1);
    }

    void finish(const Bits& late) {
        for (const Bit& x : late.b)
            set(x);
    }

    // bytes that the suffixes at a and b share, if the first `from` are known to be equal; at most cap
    u32 common(u64 a, u64 b, u32 from, u32 cap) const {
        for (u32 k = from; k < cap; k += 64) {
            if (std::max(a, b) + k >= n)
                return std::min(k, cap);
            const u64 m = _mm512_cmpneq_epi8_mask(_mm512_loadu_si512(T + a + k), _mm512_loadu_si512(T + b + k));
            if (m)
                return std::min(cap, k + (u32)__builtin_ctzll(m));
        }
        return cap;
    }
    static void emit(const Open& x, u64 hi, List<SmallNode>& o) {
        static_assert(Listing::MANY == NODE_ROWS);
        if (hi - x.lo >= Listing::FEW && hi - x.lo < Listing::MANY && x.v)
            o.push_back({x.lo, hi - x.lo, x.v, x.at});
    }
    // Both posting tables use the same prefix intervals. Select their destination at close. Depth SHORT
    // is handled separately in start() and join() because a longer common prefix also qualifies there.
    void emit(const Open& x, u64 hi, int thread) {
        if (hi - x.lo >= NODE_ROWS && x.v)
            nodes[thread].push_back({x.lo, hi, x.at, x.v, 0});
        else if (x.v < Listing::SHORT && hi - x.lo >= Listing::FEW)
            emit(x, hi, few[thread]);
    }
    // row i shares v bytes with the row before it: ends the open ranges that share more. The rows from `from` to i - 1
    // share more than any range that is stored here, or are one; at: a place whose first v bytes are the shared ones
    void lower(std::vector<Open>& st, u64 from, u64 i, u64 at, u32 v, int thread) {
        Open x{from, at, v};
        while (!st.empty() && st.back().v > v) {
            emit(st.back(), i, thread);
            x.lo = st.back().lo;
            x.at = st.back().at;
            st.pop_back();
        }
        if (st.empty() || st.back().v < v)
            st.push_back(x);
    }

    // Row `row` (place at) shares fewer than SHORT bytes with the row before it: a string of SHORT bytes ends, a node
    // as deep or deeper, and another starts
    void start(Block& B, u64 row, u64 at, int thread) {
        if (B.lo == ~0ULL)
            B.first = row;
        else
            emit({B.lo, B.at, Listing::SHORT}, row, few[thread]);
        B.lo = row;
        B.at = at;
    }
    // the same for the ranges of the nodes: row `row` shares v bytes with the one before, whose place is `before`
    void range(Block& B, u64 row, u64 before, u32 v, int thread) {
        range(B.low, B.open, row - 1, row, before, v, thread);
    }
    void range(std::vector<Low>& low, std::vector<Open>& open, u64 from, u64 row, u64 at, u32 v, int thread) {
        const u32 least = low.empty() ? ~0u : low.back().v;
        if (v > least)
            return lower(open, from, row, at, v, thread);
        for (; !open.empty(); open.pop_back())
            emit(open.back(), row, thread);
        if (v < least)
            low.push_back({row, at, v});
    }

    // An LCP event that has a strictly shallower event on both sides
    // inside a 31-row window cannot delimit any node of >=32 rows.
    // Keep the strict record minima from each end. Collapsing a run
    // between two retained values passes along the leftmost possible
    // start to the next opened range.
    struct SparseStack {
        static constexpr u32 N = 32;
        static_assert(CAP < 65535 && Listing::FEW >= N);
        alignas(64) uint16_t depth[N];
        u64 row[N], place[N];
        u32 held = 0;
        u64 last = 0;
        template <int step> static inline __m512i shift(__m512i x) {
            const __m512i i = _mm512_set_epi16(31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14,
                                               13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
            const __m512i j = _mm512_add_epi16(i, _mm512_set1_epi16(step));
            if constexpr (step < 0)
                return _mm512_permutexvar_epi16(_mm512_max_epi16(j, _mm512_setzero_si512()), x);
            else
                return _mm512_permutexvar_epi16(_mm512_min_epi16(j, _mm512_set1_epi16(31)), x);
        }
        template <int step> static inline void scan(__m512i& left, __m512i& right) {
            left = _mm512_min_epu16(left, shift<-step>(left));
            right = _mm512_min_epu16(right, shift<step>(right));
        }
        inline void flush(Block& b, Prefixes& p, int thread) {
            if (!held)
                return;
            const u32 all = ~0u >> (N - held);
            u32 keep = all;
            if (held >= 12) {
                __m512i x = _mm512_mask_loadu_epi16(_mm512_set1_epi16(-1), all, depth);
                __m512i y = x;
                scan<1>(x, y);
                scan<2>(x, y);
                scan<4>(x, y);
                scan<8>(x, y);
                scan<16>(x, y);
                keep = (1u | 1u << (held - 1) | _mm512_cmplt_epu16_mask(x, shift<-1>(x)) |
                        _mm512_cmplt_epu16_mask(y, shift<1>(y))) &
                       all;
            }
            for (u32 from = 0; keep; keep &= keep - 1) {
                const u32 i = __builtin_ctz(keep);
                p.range(b.low, b.open, row[from] - 1, row[i], place[from], depth[i], thread);
                from = i + 1;
            }
            held = 0;
        }
        inline void range(Block& b, Prefixes& p, u64 r, u64 at, u32 v, int thread) {
            if (r >= last) {
                flush(b, p, thread);
                last = r + N;
            }
            row[held] = r;
            place[held] = at;
            depth[held++] = (uint16_t)v;
        }
    };

    // what crosses borders; then the lists are complete
    void join(int threads) {
        std::vector<Block*> all;
        for (auto& x : blocks)
            for (Block& B : x)
                all.push_back(&B);
#pragma omp parallel for schedule(static) num_threads(threads)
        for (size_t i = 1; i < all.size(); i++)
            if (all[i]->row != ~0ULL)
                all[i]->v = common(all[i - 1]->last, all[i]->at_first, 0, CAP);
        u64 lo = 0, at = 0;  // of the string of SHORT bytes at hand
        std::vector<Open> st;
        u64 before = 0;
        for (const Block* x : all) {
            const Block& B = *x;
            if (B.row != ~0ULL) {
                if (B.v < Listing::SHORT) {
                    if (B.row)
                        emit({lo, at, Listing::SHORT}, B.row, few[0]);
                    lo = B.row;
                    at = B.at_first;
                }
                if (B.row)
                    lower(st, B.row - 1, B.row, before, B.v, 0);
                before = B.last;
            }
            if (B.first != ~0ULL) {
                if (B.first)
                    emit({lo, at, Listing::SHORT}, B.first, few[0]);
                lo = B.lo;
                at = B.at;
            }
            for (const Low& y : B.low)
                lower(st, y.row - 1, y.row, y.at, y.v, 0);
            st.insert(st.end(), B.open.begin(), B.open.end());
        }
        emit({lo, at, Listing::SHORT}, n, few[0]);
        for (const Open& x : st)
            emit(x, n, 0);
        std::vector<std::vector<Block>>().swap(blocks);
    }

    // all items of a list in one
    template <class X> static Items<X> together(const std::vector<List<X>>& v) {
        std::vector<std::pair<const X*, u64>> part;  // the items and where they go
        u64 all = 0;
        for (auto& x : v)
            x.items.each([&](const X* p, u64 k) {
                part.push_back({p, all});
                all += k;
            });
        part.push_back({nullptr, all});
        Items<X> to(all);
        all_pages(to.data(), all * sizeof(X));
        by_few(part.size() - 1, 2 * PAGE_THREADS, [&](u64 i) {
            memcpy(&to[part[i].second], part[i].first, (part[i + 1].second - part[i].second) * sizeof(X));
        });
        return to;
    }
    void drop() {  // the memory of the lists
        nodes.clear();
        few.clear();
        memory.clear();
    }
    void leave_filter() const {
        const u64 k = filter.n;
        leave_list(list_name("filter"), {n, k, 8, k}, {{filter.p, k * 8}}, 1);
    }
    void leave(int threads) {
        const auto list = [&](const char* name, const auto& v, u64 least, u64 what) {
            std::vector<std::pair<const void*, u64>> part;
            u64 all = 0;
            for (auto& x : v)
                x.items.each([&](const auto* p, u64 k) {
                    part.push_back({p, k * sizeof *p});
                    all += k;
                });
            leave_list(list_name(name), {n, all, least, what}, part, threads);
        };
        leave_filter();
        list("nodes", nodes, NODE_ROWS, NODE_DEPTH);
        list("few", few, Listing::FEW, Listing::SHORT);
    }
};

}  // namespace ilogs_search
