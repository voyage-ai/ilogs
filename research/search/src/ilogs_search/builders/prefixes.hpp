// What the frequent strings of a text are, read off its suffixes in order while ilogs_build2 has them (and the text) in
// memory: the strings of some lengths with their rows (for ilogs_starts) and the nodes of the suffix tree with many
// rows (for ilogs_heavy). Both follow from the common prefix of every row with the row before it, so that a row costs
// one or two reads of the text, where a search from string to string costs several per string.
//
// Strings of length L: the rows between two places where fewer than L bytes are common.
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

constexpr u64 NODE_ROWS = 256, NODE_DEPTH = HT_MAXD;  // as add.py calls ilogs_heavy
constexpr u64 START_ROWS = 32;                        // as the options of ilogs_starts
constexpr u32 START_LENS[] = {4, 6, 8, 10, 12, 16, 20, 24, 32};

// a string of ilogs_starts: its hash, first row 36 | rows 28, and a place in the text
struct Entry {
    u64 hash, a, at;
    u64 lo() const { return a & Starts::M36; }
    u64 rows() const { return a >> 36; }
};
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
    u64 lo() const { return a & Starts::M36; }
    u64 rows() const { return a >> 36 & 255; }
    u32 depth() const { return a >> 44 & 63; }
    u64 pos() const { return a >> 50 | (u64)b << 14; }
};
static_assert(sizeof(SmallNode) == 12);

// Lists that one builder leaves for another in memory (ILOGS_DA_DIR), next to the events of the rows
struct ListHeader {
    u64 n, count, least, what;  // rows of the index; items; what the list was made with
};
static inline std::string list_name(const std::string& index, const char* what) {
    const char* dd = getenv("ILOGS_DA_DIR");
    return dd ? da_name(dd, index) + "." + what : "";
}
// part: the items, where they lie in memory and how many bytes
static void leave_list(const std::string& f, const ListHeader& h, const std::vector<std::pair<const void*, u64>>& part,
                       int threads) {
    const int fd = open(f.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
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
static inline bool list_left(const std::string& index, const char* name) {
    return access(list_name(index, name).c_str(), F_OK) == 0;
}
// the list and removes its file; empty if there is none
template <class X> static Items<X> take_list(const std::string& f, u64 n, u64 least, u64 what, int threads) {
    Items<X> v;
    const int fd = f.empty() ? -1 : open(f.c_str(), O_RDONLY);
    if (fd < 0)
        return v;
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
    close(fd);
    unlink(f.c_str());
    if (!ok)
        throw std::runtime_error("read " + f);
    return v;
}
static inline u64 start_lens() {
    u64 m = 0;
    for (u32 L : START_LENS)
        m |= 1ULL << L;
    return m;
}

// How often the strings of the typo filter with each hash of their first 4 bytes are split (Typos::split), from the
// different strings among 1 / 256 of all, chosen by their hash, which counts frequent and rare ones alike.
// text(a, m, room): the bytes [a, a + m) of the text
template <class F> static std::vector<u64> typo_splits(u64 n, int threads, F text) {
    constexpr u64 SAMPLE = 256, CHUNK = 1 << 24;
    std::vector<std::vector<u64>> found(256);
#pragma omp parallel num_threads(threads)
    {
        std::string room;
        std::vector<u64> own;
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
                for (; k; k &= k - 1)
                    own.push_back(v[__builtin_ctz(k)]);
            }
            std::sort(own.begin(), own.end());
            own.erase(std::unique(own.begin(), own.end()), own.end());
        }
        std::vector<std::vector<u64>> part(256);
        for (u64 w : own)
            part[Typos::group(w) >> 56].push_back(w);
#pragma omp critical
        for (size_t i = 0; i < 256; i++)
            found[i].insert(found[i].end(), part[i].begin(), part[i].end());
    }
    std::vector<u64> split(Typos::SPLIT, 0);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (size_t i = 0; i < 256; i++) {  // (each has its own words of split)
        auto& v = found[i];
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
    static constexpr u64 GAP = NODE_ROWS / 2, CAP = NODE_DEPTH + 1;
    static constexpr u32 K = sizeof START_LENS / sizeof *START_LENS, ROOM = (K + 7) / 8 * 8;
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
        void clear() {
            std::fill(first, first + K, ~0ULL);
            std::fill(lo, lo + ROOM, ~0ULL);
        }
        // For a block that does not know the row before its own: its first row and the place of that, and the place of
        // its last row. What the first row shares with the one before is found at the end (join)
        u64 row = ~0ULL, at_first = 0, last = 0;
        u32 v = 0;
        void begin(u64 r, u64 p) {
            row = r;
            at_first = p;
        }
        u64 first[K];            // per length: the first row where a string starts; ~0: none
        u64 lo[ROOM], at[ROOM];  // the last string that starts: its first row (~0: none) and the place of that
        std::vector<Low> low, low_few;
        std::vector<Open> open, open_few;  // few: of the nodes with fewer rows, from the rows that share less than
        u64 last_few = ~0ULL;              // SHORT bytes with the one before; the last of these rows
    };
    const u8* T;  // readable for 64 + 32 bytes past its end
    const u64 n;
    std::vector<std::vector<Block>> blocks;  // in order, in groups of any size
    Memory memory;
    std::vector<List<Entry>> entries;    // per thread
    std::vector<List<HeavyNode>> nodes;  // per thread
    std::vector<List<SmallNode>> few;    // per thread
    const u64 words;                     // of the filter
    std::vector<u64> filter;             // of typos.bin, and then its table of splits
    struct Bit {
        u64 word, bit;
    };
    // the bits that a thread sets next: the memory of each was asked for when it was put here
    struct Bits {
        Bit b[32] = {};
        u32 i = 0;
    };

    Prefixes(const u8* T, u64 n, int threads)
        : T(T), n(n), entries(threads, List<Entry>(memory)), nodes(threads, List<HeavyNode>(memory)),
          few(threads, List<SmallNode>(memory)), words(Typos::filter_words(n)), filter(words, 0) {
        const auto split = typo_splits(n, threads, [&](u64 a, u64, std::string&) { return T + a; });
        filter.insert(filter.end(), split.begin(), split.end());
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
    void emit(u32 k, u64 lo, u64 at, u64 hi, int thread) {
        const u64 m = hi - lo;
        if (m >= START_ROWS && m < Starts::MOST)
            entries[thread].push_back({Starts::hash(T + at, START_LENS[k]), m << 36 | lo, at});
        static_assert(START_LENS[K - 1] == Listing::SHORT);
        if (k == K - 1)
            emit({lo, at, Listing::SHORT}, hi, few[thread]);  // a node as deep or deeper
    }
    static void emit(const Open& x, u64 hi, List<SmallNode>& o) {
        static_assert(Listing::FEW >= START_ROWS && Listing::MANY == NODE_ROWS);
        if (hi - x.lo >= Listing::FEW && hi - x.lo < Listing::MANY && x.v)
            o.push_back({x.lo, hi - x.lo, x.v, x.at});
    }
    static void emit(const Open& x, u64 hi, List<HeavyNode>& o) {
        if (hi - x.lo >= NODE_ROWS && x.v && x.v < CAP)
            o.push_back({x.lo, hi, x.at, x.v, 0});
    }
    // row i shares v bytes with the row before it: ends the open ranges that share more. The rows from `from` to i - 1
    // share more than any range that is stored here, or are one; at: a place whose first v bytes are the shared ones
    template <class X> static void lower(std::vector<Open>& st, u64 from, u64 i, u64 at, u32 v, List<X>& o) {
        Open x{from, at, v};
        while (!st.empty() && st.back().v > v) {
            emit(st.back(), i, o);
            x.lo = st.back().lo;
            x.at = st.back().at;
            st.pop_back();
        }
        if (st.empty() || st.back().v < v)
            st.push_back(x);
    }

    // Row `row` (place at) shares l < 32 bytes with the row before it: the strings longer than that
    // end, and others start
    void start(Block& B, u64 row, u64 at, u32 l, int thread) {
        range_of_few(B, row, at, l, thread);
        const auto longer = [&] {  // the lengths above every l, one bit each
            std::array<u32, 32> m{};
            for (u32 x = 0; x < 32; x++)
                for (u32 k = 0; k < K; k++)
                    m[x] |= (u32)(START_LENS[k] > x) << k;
            return m;
        };
        static const std::array<u32, 32> LONGER = longer();
        const u32 which = LONGER[l];
        const __m512i r = _mm512_set1_epi64((long long)row), p = _mm512_set1_epi64((long long)at);
        for (u32 j = 0; j < ROOM; j += 8) {
            const __mmask8 w = (__mmask8)(which >> j);
            const __m512i lo = _mm512_loadu_si512(B.lo + j);
            // few strings have enough rows; ~0 is the greatest number
            u32 look = _mm512_mask_cmpge_epu64_mask(w, _mm512_sub_epi64(r, lo), _mm512_set1_epi64(START_ROWS)) |
                       _mm512_mask_cmpgt_epu64_mask(w, lo, r);
            for (; look; look &= look - 1) {
                const u32 k = j + __builtin_ctz(look);
                if (B.lo[k] == ~0ULL)
                    B.first[k] = row;
                else
                    emit(k, B.lo[k], B.at[k], row, thread);
            }
            // whole vectors: the next call reads them at once, and would wait for parts of them
            _mm512_storeu_si512(B.lo + j, _mm512_mask_mov_epi64(lo, w, r));
            _mm512_storeu_si512(B.at + j, _mm512_mask_mov_epi64(_mm512_loadu_si512(B.at + j), w, p));
        }
    }
    // the same for the ranges of the nodes: row `row` shares v bytes with the one before, whose place is `before`
    void range(Block& B, u64 row, u64 before, u32 v, int thread) {
        range(B.low, B.open, row - 1, row, before, v, nodes[thread]);
    }
    // and of those with fewer rows, where v < SHORT; at: as for lower()
    void range_of_few(Block& B, u64 row, u64 at, u32 v, int thread) {
        range(B.low_few, B.open_few, B.last_few, row, at, v, few[thread]);
        B.last_few = row;
    }
    template <class X>
    static void range(std::vector<Low>& low, std::vector<Open>& open, u64 from, u64 row, u64 at, u32 v, List<X>& o) {
        const u32 least = low.empty() ? ~0u : low.back().v;
        if (v > least)
            return lower(open, from, row, at, v, o);
        for (; !open.empty(); open.pop_back())
            emit(open.back(), row, o);
        if (v < least)
            low.push_back({row, at, v});
    }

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
        u64 lo[K], at[K];
        std::vector<Open> st, st_few;
        const auto from = [&](u32 k, u64 row, u64 p) {
            if (row)
                emit(k, lo[k], at[k], row, 0);
            lo[k] = row;
            at[k] = p;
        };
        u64 before = 0, last = 0;  // last: as last_few, of all blocks so far
        for (const Block* x : all) {
            const Block& B = *x;
            if (B.row != ~0ULL) {
                for (u32 k = 0; k < K; k++)
                    if (START_LENS[k] > B.v)
                        from(k, B.row, B.at_first);
                if (B.row)
                    lower(st, B.row - 1, B.row, before, B.v, nodes[0]);
                if (B.row && B.v < Listing::SHORT) {
                    lower(st_few, last, B.row, before, B.v, few[0]);
                    last = B.row;
                }
                before = B.last;
            }
            for (u32 k = 0; k < K; k++)
                if (B.first[k] != ~0ULL) {
                    if (B.first[k])
                        emit(k, lo[k], at[k], B.first[k], 0);
                    lo[k] = B.lo[k];
                    at[k] = B.at[k];
                }
            for (const Low& y : B.low)
                lower(st, y.row - 1, y.row, y.at, y.v, nodes[0]);
            st.insert(st.end(), B.open.begin(), B.open.end());
            for (const Low& y : B.low_few)
                lower(st_few, last, y.row, y.at, y.v, few[0]);
            st_few.insert(st_few.end(), B.open_few.begin(), B.open_few.end());
            if (B.last_few != ~0ULL)
                last = B.last_few;
        }
        for (u32 k = 0; k < K; k++)
            emit(k, lo[k], at[k], n, 0);
        for (const Open& x : st)
            emit(x, n, nodes[0]);
        for (const Open& x : st_few)
            emit(x, n, few[0]);
    }

    void leave(const std::string& index, int threads) {
        const auto list = [&](const char* name, const auto& v, u64 least, u64 what) {
            std::vector<std::pair<const void*, u64>> part;
            u64 all = 0;
            for (auto& x : v)
                x.items.each([&](const auto* p, u64 k) {
                    part.push_back({p, k * sizeof *p});
                    all += k;
                });
            leave_list(list_name(index, name), {n, all, least, what}, part, threads);
        };
        const u64 k = filter.size();
        leave_list(list_name(index, "filter"), {n, k, 8, k}, {{filter.data(), k * 8}}, 1);
        list("starts", entries, START_ROWS, start_lens());
        list("nodes", nodes, NODE_ROWS, NODE_DEPTH);
        list("few", few, Listing::FEW, Listing::SHORT);
    }
};

}  // namespace ilogs_search
