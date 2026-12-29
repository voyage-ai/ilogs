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
    static constexpr u64 GAP = NODE_ROWS / 2, CAP = NODE_DEPTH + 1, LEFT = 2 * GAP, RIGHT = GAP + 1;
    static constexpr u64 FEW = START_ROWS / 2;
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
        std::vector<Low> low;
        std::vector<Open> open;
    };
    const u8* T;  // readable for 64 + 32 bytes past its end
    const u64 n;
    std::vector<std::vector<Block>> blocks;  // in order, in groups of any size
    Memory memory;
    std::vector<List<Entry>> entries;    // per thread
    std::vector<List<HeavyNode>> nodes;  // per thread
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

    Prefixes(const u8* T, u64 n, u64 blocks, int threads)
        : T(T), n(n), blocks(blocks, std::vector<Block>(1)), entries(threads, List<Entry>(memory)),
          nodes(threads, List<HeavyNode>(memory)), words(Typos::filter_words(n)), filter(words, 0) {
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
    void emit(u32 k, u64 lo, u64 at, u64 hi, List<Entry>& o) const {
        const u64 m = hi - lo;
        if (m >= START_ROWS && m < Starts::MOST)
            o.push_back({Starts::hash(T + at, START_LENS[k]), m << 36 | lo, at});
    }
    static void emit(const Open& x, u64 hi, List<HeavyNode>& o) {
        if (hi - x.lo >= NODE_ROWS && x.v && x.v < CAP)
            o.push_back({x.lo, hi, x.at, x.v, 0});
    }
    // row i shares v bytes with the row before it, which is at `at`: ends the open ranges that share more
    static void lower(std::vector<Open>& st, u64 i, u64 at, u32 v, List<HeavyNode>& o) {
        Open x{i - 1, at, v};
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
        List<Entry>& o = entries[thread];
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
                    emit(k, B.lo[k], B.at[k], row, o);
            }
            // whole vectors: the next call reads them at once, and would wait for parts of them
            _mm512_storeu_si512(B.lo + j, _mm512_mask_mov_epi64(lo, w, r));
            _mm512_storeu_si512(B.at + j, _mm512_mask_mov_epi64(_mm512_loadu_si512(B.at + j), w, p));
        }
    }
    // the same for the ranges of the nodes: row `row` shares v bytes with the one before, whose place is `before`
    void range(Block& B, u64 row, u64 before, u32 v, int thread) {
        List<HeavyNode>& o = nodes[thread];
        const u32 least = B.low.empty() ? ~0u : B.low.back().v;
        if (v > least)
            return lower(B.open, row, before, v, o);
        for (; !B.open.empty(); B.open.pop_back())
            emit(B.open.back(), row, o);
        if (v < least)
            B.low.push_back({row, before, v});
    }

    // rows [a, a + m) = block b; o[x - a]: the place of row x, from LEFT rows before a to RIGHT rows past the end
    // (where there are such rows)
    void read(u64 b, u64 a, u64 m, const u64* o, int thread) {
        typedef long long i64;
        Block& B = blocks[b][0];
        B.clear();
        Bits late;
        const auto there = [&](i64 i) {
            return (i >= 0 || a >= (u64)-i) && (i < 0 || a + i < n) && i < (i64)(m + RIGHT);
        };
        // [g]: what rows a + GAP * (g - 2) and GAP later share, and so all rows of the gap between them
        const i64 gaps = m / GAP + 4;
        static thread_local std::vector<u32> all, some;
        all.assign(gaps + 1, 0);
        for (i64 g = 0; g < gaps; g++) {
            const i64 x = (g - 2) * (i64)GAP;
            if (there(x) && there(x + GAP))
                all[g] = common(o[x], o[x + GAP], 0, CAP);
        }
        // the most bytes that matter for the nodes in gap g
        const auto most = [&](i64 g) {
            return std::max(all[g], std::max(all[g - 1], all[g + 1]));
        };
        // the same in steps of FEW rows, which is half of the fewest rows of a string: [h]: rows a + FEW * (h - 1) and
        // FEW later, up to the bytes that matter
        const i64 fews = m / FEW + 3;
        some.assign(fews + 1, 0);
        for (i64 h = 0; h < fews; h++) {
            const i64 x = (h - 1) * (i64)FEW, g = (x + 2 * (i64)GAP) / (i64)GAP;
            if (there(x + 8 * (i64)FEW))
                __builtin_prefetch(T + o[x + 8 * (i64)FEW]);
            if (there(x) && there(x + FEW) && g < gaps)
                some[h] = common(o[x], o[x + FEW], all[g], std::max(32u, most(g)));
        }
        const auto same_strings = [&](i64 h) {  // no string of enough rows starts or ends among the rows of step h
            const u32 v = std::min(some[h], 32u);
            return (!h || std::min(some[h - 1], 32u) <= v) && std::min(some[h + 1], 32u) <= v;
        };
        // rows a + x + 1 .. a + x + FEW, for x = FEW * (h - 1), are step h; row a is the last of step 0
        for (i64 h = 0; h < fews; h++) {
            const i64 x = (h - 1) * (i64)FEW, from = std::max<i64>(0, x + 1), to = std::min<i64>(m, x + FEW + 1);
            if (from >= to)
                continue;
            const i64 g = (x + 2 * (i64)GAP) / (i64)GAP;
            const u32 cap = most(g);
            const bool one = some[h] >= std::max(cap, 8u) && h && same_strings(h);
            if (const i64 q = h + 3;
                q < fews &&
                !(some[q] >= std::max(8u, most((x + 3 * (i64)FEW + 2 * (i64)GAP) / (i64)GAP)) && same_strings(q)))
                for (i64 i = x + 3 * (i64)FEW + 1; i <= x + 4 * (i64)FEW && i < (i64)m; i++) {
                    __builtin_prefetch(T + o[i]);
                    __builtin_prefetch(T + o[i] + 31);
                    if (some[q] > 64)
                        __builtin_prefetch(T + std::min(n, o[i] + some[q]));
                }
            if (one) {  // the rows need no look at the text
                if (some[h] < 32)
                    start(B, a + from, o[from], some[h], thread);
                range(B, a + from, o[from - 1], cap, thread);
                continue;
            }
            __m256i before = _mm256_setzero_si256();
            if (there(from - 1))
                before = _mm256_loadu_si256((const __m256i*)(T + o[from - 1]));
            for (i64 i = from; i < to; i++) {
                const __m256i text = _mm256_loadu_si256((const __m256i*)(T + o[i]));
                u32 l = (u32)_tzcnt_u32(~(u32)_mm256_movemask_epi8(_mm256_cmpeq_epi8(text, before)));
                before = text;
                if (!(a + i))
                    l = 0;
                if (l < 32)
                    start(B, a + i, o[i], l, thread);
                if (l < 8 && o[i] + 8 < n)  // not those with the end of the text
                    put_bytes((u64)_mm256_extract_epi64(text, 0), late);
                if (a + i)
                    range(B, a + i, o[i - 1],
                          l < 32 || cap <= 32 ? std::min(l, cap) : common(o[i - 1], o[i], std::max(32u, some[h]), cap),
                          thread);
            }
        }
        finish(late);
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
        std::vector<Open> st;
        const auto from = [&](u32 k, u64 row, u64 p) {
            if (row)
                emit(k, lo[k], at[k], row, entries[0]);
            lo[k] = row;
            at[k] = p;
        };
        u64 before = 0;
        for (const Block* x : all) {
            const Block& B = *x;
            if (B.row != ~0ULL) {
                for (u32 k = 0; k < K; k++)
                    if (START_LENS[k] > B.v)
                        from(k, B.row, B.at_first);
                if (B.row)
                    lower(st, B.row, before, B.v, nodes[0]);
                before = B.last;
            }
            for (u32 k = 0; k < K; k++)
                if (B.first[k] != ~0ULL) {
                    if (B.first[k])
                        emit(k, lo[k], at[k], B.first[k], entries[0]);
                    lo[k] = B.lo[k];
                    at[k] = B.at[k];
                }
            for (const Low& y : B.low)
                lower(st, y.row, y.at, y.v, nodes[0]);
            st.insert(st.end(), B.open.begin(), B.open.end());
        }
        for (u32 k = 0; k < K; k++)
            emit(k, lo[k], at[k], n, entries[0]);
        for (const Open& x : st)
            emit(x, n, nodes[0]);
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
    }
};

}  // namespace ilogs_search
