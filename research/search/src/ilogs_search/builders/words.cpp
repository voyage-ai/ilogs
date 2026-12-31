// ilogs_words SHARD THREADS [MIN [ZONES]]: writes words.bin (words.hpp) and, with WD_RANKS=1, ranks.bin (ranks.hpp).
// MIN: words in fewer events are stored as rare
// (64). ZONES, for tests: events from which on a word has a record per zone.
// Options: WD_MEAN (mean length of an event; that of the first segment, so that the scores of all segments can be
// compared)
#include "index/ranks.hpp"
#include "index/shapes.hpp"
#include "index/words.hpp"
#include "builders.hpp"
#include <parallel/algorithm>
using namespace ilogs_search;

// one word (or pair of words) in one event; fac: its part of the score there
struct __attribute__((packed)) Entry {
    u64 h;
    u32 doc;
    u8 fac;
    u8 pair;
    bool operator<(const Entry& o) const { return h != o.h ? h < o.h : doc < o.doc; }
};
// whash of p[0, n) where 8 bytes after them can be read
static inline u64 whash_ahead(const u8* p, u32 n) {
    u64 h = 0x243F6A8885A308D3ULL, w;
    for (u32 i = 0; i + 8 <= n; i += 8) {
        memcpy(&w, p + i, 8);
        h = ht_mix(h, w);
    }
    memcpy(&w, p + (n & ~7u), 8);
    h = ht_mix(h, _bzhi_u64(w, 8 * (n & 7)) ^ ((u64)n << 48) ^ ((u64)n << 3));
    return (h ^ (h >> 29)) | 1;
}
// The words and pairs of an event as each_word_pair (words.hpp) finds them, 64 bytes at a time: word(hash, text, n)
// for every word, pair(hash, text, n) for every pair
struct Cutter {
    std::string text, low;      // the event, and with A-Z as a-z; both with 64 bytes more
    std::vector<u64> in, high;  // a bit per byte: part of a word, not ASCII
    template <class W, class P> void each(u64 len, W word, P pair) {
        text.append(64, '\0');
        low.resize(text.size());
        const u64 blocks = len / 64 + 1;
        if (in.size() < blocks + 1) {
            in.resize(2 * blocks + 1);
            high.resize(2 * blocks + 1);
        }
        const u8* p = (const u8*)text.data();
        const auto below = [](__m512i x, char from, char n) {
            return _mm512_cmplt_epu8_mask(_mm512_sub_epi8(x, _mm512_set1_epi8(from)), _mm512_set1_epi8(n));
        };
        // the letters of an escape are no part of a word: \\n, \\r, \\t, \\uXXXX. last: bits of the block before
        u64 slash_before = 0, u_before = 0;
        const auto hex_after = [&](u64 b) {  // bits of block b, a hex digit there; none after the text
            if (b * 64 >= len)
                return (u64)0;
            const __m512i x = _mm512_loadu_si512(p + b * 64);
            return (u64)(below(x, '0', 10) | below(_mm512_or_si512(x, _mm512_set1_epi8(32)), 'a', 6));
        };
        u64 hex = hex_after(0);
        for (u64 b = 0; b < blocks; b++) {
            const __m512i x = _mm512_loadu_si512(p + b * 64), small = _mm512_or_si512(x, _mm512_set1_epi8(32));
            const u64 all = _bzhi_u64(~0ULL, (u32)std::min<u64>(64, len - b * 64));
            const auto is = [&](char c) {
                return (u64)_mm512_cmpeq_epi8_mask(x, _mm512_set1_epi8(c));
            };
            high[b] = _mm512_movepi8_mask(x) & all;
            const u64 letter = below(small, 'a', 26) & ~_mm512_movepi8_mask(x);
            _mm512_storeu_si512(&low[b * 64], _mm512_mask_mov_epi8(x, letter, small));
            const u64 slash = is('\\'), next = hex_after(b + 1), after = slash << 1 | slash_before;
            const u64 u = after & is('u') & (hex >> 1 | next << 63) & (hex >> 2 | next << 62) &
                          (hex >> 3 | next << 61) & (hex >> 4 | next << 60);
            const u64 escape = (after & (is('n') | is('r') | is('t'))) | u | u << 1 | u << 2 | u << 3 | u << 4 |
                               u_before >> 63 | u_before >> 62 | u_before >> 61 | u_before >> 60;
            in[b] = (letter | below(x, '0', 10) | is('_') | high[b]) & ~escape & all;
            slash_before = slash >> 63;
            u_before = u;
            hex = next;
        }
        in[blocks] = high[blocks] = 0;
        const auto plain = [&](u64 o, u32 n) {  // pair_word
            if (n < 3 || n > 40 || (u8)(p[o] - '0') < 10)
                return false;
            const u64 s = o & 63, *h = &high[o >> 6];
            return !_bzhi_u64(h[0] >> s | (s ? h[1] << (64 - s) : 0), n);
        };
        const auto part = [&](u8 c) {
            return SHAPE_TAB.c[c] || c >= 128;
        };
        u64 before = 0, o = 0, a = 0;  // o: where the word began, a: the one before it, of an bytes
        u32 an = 0;
        bool have = false;
        for (u64 b = 0; b <= blocks; b++) {
            for (u64 turn = in[b] ^ (in[b] << 1 | before); turn; turn &= turn - 1) {
                const u64 at = b * 64 + _tzcnt_u64(turn);
                if (in[b] >> (at & 63) & 1) {
                    o = at;
                    continue;
                }
                if (at - o < 2 || at - o > 64)
                    continue;
                const u32 n = (u32)(at - o);
                word(whash_ahead((const u8*)low.data() + o, n), low.data() + o, n);
                const u64 gap = o - (a + an);
                const bool good = plain(o, n);
                if (have && gap <= 2 && (good || (gap == 1 && (u8)(p[o] - '0') < 10 && plain(o + 1, n - 1))) &&
                    p[a + an] != '\\' && p[o - 1] != '\\' && !part(p[a + an]) && !part(p[o - 1]))
                    pair(whash_ahead(p + a, (u32)(o + n - a)), (const char*)p + a, (u32)(o + n - a));
                have = good;
                a = o;
                an = n;
            }
            before = in[b] >> 63;
        }
    }
};
// how often each hash came, for one event after the other
struct Counter {
    struct Slot {
        u64 h;
        u32 n;
    };
    static constexpr u32 FEW = 1024;
    u32 size = FEW;  // that are used: few again for every event, so that they stay in the cache
    std::vector<Slot> slot = std::vector<Slot>(FEW, {0, 0});
    std::vector<u32> used;
    void add(u64 h) {
        for (u32 i = (u32)(h >> 8) & (size - 1);; i = (i + 1) & (size - 1)) {
            if (!slot[i].n) {
                slot[i] = {h, 1};
                used.push_back(i);
                if (2 * used.size() > size)
                    grow();
                return;
            }
            if (slot[i].h == h) {
                slot[i].n++;
                return;
            }
        }
    }
    void grow() {
        std::vector<Slot> old;
        for (const u32 u : used) {
            old.push_back(slot[u]);
            slot[u].n = 0;
        }
        size *= 4;
        if (slot.size() < size)
            slot.resize(size, {0, 0});
        for (size_t j = 0; j < old.size(); j++) {
            u32 i = (u32)(old[j].h >> 8) & (size - 1);
            while (slot[i].n)
                i = (i + 1) & (size - 1);
            slot[i] = old[j];
            used[j] = i;
        }
    }
    // f(hash, how often), then empty again
    template <class F> void take(F f) {
        for (const u32 u : used) {
            f(slot[u].h, slot[u].n);
            slot[u].n = 0;
        }
        used.clear();
        size = FEW;
    }
};
// The entries of all threads, per thread and bucket, in pieces of memory of one size, so that nothing is copied when
// a bucket grows. Pieces come in blocks; those of a block are for one group of buckets, so that the memory of a group
// goes back to the system as soon as its buckets are done
struct Piles {
    static constexpr u32 PIECE = 128, BLOCK = 1024, GROUPS = 32, LINE = 64, READY = 64;
    static_assert(PIECE * sizeof(Entry) % LINE == 0);
    const int threads, buckets, per;  // per: buckets of a group
    u8* memory;                       // reserved for the most that there can be; only what is used is real
    const u64 most;
    std::atomic<u64> used{0};  // blocks
    struct Pile {
        std::vector<std::vector<Entry*>> pieces;
        std::vector<u32> n;                              // entries per bucket
        Items<u8> line;                                  // per bucket, 2 * LINE: what is to come to a line of memory
        std::vector<u8*> next;                           // per bucket, that line
        std::array<std::pair<Entry*, u32>, GROUPS> now;  // the block of every group, and the pieces left in it
    };
    std::vector<Pile> pile;
    std::vector<std::vector<Entry*>> blocks;  // per thread and group
    std::vector<std::atomic<int>> todo;       // per group, buckets that are not done
    static constexpr u64 BYTES = (u64)BLOCK * PIECE * sizeof(Entry);

    // a word or pair has 2 bytes of text of its own at least
    Piles(int threads, int buckets, u64 text)
        : threads(threads), buckets(buckets), per((buckets + (int)GROUPS - 1) / (int)GROUPS),
          most(text / PIECE / BLOCK + (u64)threads * (buckets / BLOCK + GROUPS + 1) * 2), pile(threads),
          blocks(threads * GROUPS), todo(GROUPS) {
        void* p =
            mmap(nullptr, most * BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED)
            throw std::runtime_error("words: no room for the entries");
        memory = (u8*)p;
        for (auto& x : pile) {
            x.pieces.resize(buckets);
            x.n.assign(buckets, 0);
            x.next.resize(buckets);
            x.line.resize((buckets + 1) * 2 * LINE);
            x.now.fill({nullptr, 0});
        }
        for (int k = 0; k < buckets; k++)
            todo[k / per]++;
    }
    ~Piles() { munmap(memory, most * BYTES); }
    void add(int thread, size_t k, const Entry& e) {
        Pile& x = pile[thread];
        const u32 i = x.n[k]++ % PIECE;
        if (!i) {
            auto& [block, left] = x.now[k / per];
            if (!left) {
                const u64 b = used++;
                if (b >= most)
                    throw std::runtime_error("words: more entries than there can be");
                block = (Entry*)(memory + b * BYTES);
                left = BLOCK;
                blocks[thread * GROUPS + k / per].push_back(block);
            }
            if (left % READY == 0)
                get_pages((u8*)((u64)(block + (left - READY) * (u64)PIECE) & ~4095ULL), READY * PIECE * sizeof(Entry));
            x.pieces[k].push_back(block + --left * (u64)PIECE);
            x.next[k] = (u8*)x.pieces[k].back();
        }
        // whole lines past the cache: else each is read from memory first
        u8* const l = line(x, k);
        const u32 at = i * sizeof(Entry) % LINE;
        memcpy(l + at, &e, sizeof e);
        if (at + sizeof e >= LINE) {
            _mm512_stream_si512((__m512i*)x.next[k], _mm512_load_si512(l));
            x.next[k] += LINE;
            _mm512_store_si512(l, _mm512_load_si512(l + LINE));
        }
    }
    static u8* line(Pile& x, size_t k) { return (u8*)(((u64)x.line.data() + 63) / 64 * 64) + k * 2 * LINE; }
    void finish(int thread) {  // the lines that are not full
        Pile& x = pile[thread];
        for (int k = 0; k < buckets; k++)
            memcpy(x.next[k], line(x, k), x.n[k] % PIECE * sizeof(Entry) % LINE);
        _mm_sfence();
    }
    // f(entry) for the entries [a, e) of a thread in bucket k
    template <class F> void each(int thread, size_t k, u32 a, u32 e, F f) const {
        while (a < e) {
            const Entry* const p = pile[thread].pieces[k][a / PIECE];
            const u32 to = std::min(e, (a / PIECE + 1) * PIECE);
            for (; a < to; a++)
                f(p[a % PIECE]);
        }
    }
    void done(int k) {
        const int g = k / per;
        if (--todo[g])
            return;
        for (int t = 0; t < threads; t++)
            for (Entry* p : blocks[t * GROUPS + g])
                madvise(p, BYTES, MADV_DONTNEED);
    }
};
// a rare word: its hash and where its list starts in the bucket
struct Rare {
    u64 h, at;
};
// The words whose hashes start with the same bits, as they go to the file: every bucket is made and written by one
// thread.
struct Bucket {
    std::vector<WdWord> w;    // frequent words
    std::vector<u32> ex;      // per frequent word: a short event with it, for its text (bit 31: a pair)
    std::vector<WdBlock> b;   // blocks of the words without zone records
    std::vector<u8> d, l, z;  // lists of frequent words, lists of rare words, zone records
    std::vector<Rare> r;
    std::vector<Entry> one;                           // words in one event only
    std::string t;                                    // texts of the frequent words
    std::vector<std::array<u8, Ranks::PARTS>> parts;  // for ranks.bin: per frequent word its largest factors
    std::vector<u64> many;                            // and the pairs that are dropped
    u64 post = 0, all = 0;                            // entries stored, entries read
};
// where the parts of a bucket start, counted in all buckets before it
struct At {
    u64 w, t, b, p, l, d, o;
};

// The lists grow in half a million small arrays: keep freed memory instead of returning it page by page (129 s ->
// 28 s on 50 GB). malloc reads these at start, so the program starts itself again.
static void keep_freed_memory(char** argv) {
    if (getenv("MALLOC_ARENA_MAX"))
        return;
    setenv("MALLOC_ARENA_MAX", "512", 1);
    setenv("MALLOC_MMAP_THRESHOLD_", "17179869184", 1);
    setenv("MALLOC_TRIM_THRESHOLD_", "17179869184", 1);
    setenv("MALLOC_TOP_PAD_", "67108864", 1);
    execv("/proc/self/exe", argv);
}

struct WordsBuilder {
    const Shard& s;
    const int T;
    const u32 MIN;  // a word in fewer events is rare
    const u64 N, nz, tsize;
    const u64 zf;  // a word in at least so many events has a record per zone
    const double mean;
    const bool ranks = option("WD_RANKS", 0);
    int lb = 4;  // buckets by the high lb bits of the hash
    int B;
    // what each thread read. The events are read in blocks: which thread read each, and how many entries it had then
    // in every bucket. Taken in this order, the entries of a word are in the order of the events without sorting
    std::unique_ptr<Piles> piles;
    std::vector<int> reader;
    std::vector<u32> ends;
    std::vector<Bucket> out;
    WdHeader h;
    std::vector<At> at;
    std::vector<u32> wf, of;  // first frequent word, first word in one event, per start of the hash
    std::vector<u64> rf;      // first rare list per start of the hash
    u64 post = 0, all = 0, end = 0;

    WordsBuilder(const Shard& s, int argc, char** argv)
        : s(s), T(atoi(argv[2])), MIN(argc > 3 ? std::max(2, std::min(256, atoi(argv[3]))) : 64), N(s.h.ndocs),
          nz(Words::zones(N)), tsize(Words::top_bytes(nz)), zf(argc > 4 ? atoll(argv[4]) : nz),
          mean(getenv("WD_MEAN") && atof(getenv("WD_MEAN")) > 0 ? atof(getenv("WD_MEAN")) : (double)s.h.n / N) {
        while (lb < 12 && (2048ULL << lb) < N)
            lb++;
        B = 1 << lb;
    }

    // every event is cut into words and pairs; one entry per different word of an event
    void read_events() {
        const u64 block = std::max<u64>(64, std::min<u64>(4096, N / (16 * (u64)T)));
        const u64 blocks = (N + block - 1) / block;
        reader.resize(blocks);
        ends.resize(blocks * B);
        piles.reset(new Piles(T, B, s.h.n));
#pragma omp parallel num_threads(T)
        {
            const int me = omp_get_thread_num();
            const std::vector<u32>& have = piles->pile[me].n;
            Cutter cut;
            Counter words, pairs;
#pragma omp for schedule(dynamic, 1)
            for (u64 b = 0; b < blocks; b++) {
                for (u64 d = b * block; d < std::min(N, (b + 1) * block); d++) {
                    const u64 a = s.doc_start[d] + 1, e = d + 1 < N ? s.doc_start[d + 1] : s.h.n - 1;
                    cut.text.clear();
                    s.text.copy(a, e - a, cut.text);
                    cut.each(
                        e - a, [&](u64 h, const char*, u32) { words.add(h); },
                        [&](u64 h, const char*, u32) { pairs.add(h); });
                    u8 fac[16] = {};  // of the most frequent counts
                    for (const bool pair : {false, true})
                        (pair ? pairs : words).take([&](u64 h, u32 n) {
                            u8 f = n < 16 ? fac[n] : 0;
                            if (!f) {
                                f = wfactor(n, e - a, mean);
                                if (n < 16)
                                    fac[n] = f;
                            }
                            piles->add(me, h >> (64 - lb), {h, (u32)d, f, pair});
                        });
                }
                reader[b] = me;
                std::copy(have.begin(), have.end(), ends.begin() + b * B);
            }
            piles->finish(me);
        }
    }

    // the shortest of the first 32 events of a word: its text is read from there
    u32 short_event(const Items<Entry>& v, size_t i, size_t j) const {
        u32 e = v[i].doc;
        u64 len = ~0ULL;
        for (size_t x = i; x < std::min(j, i + 32); x++) {
            const u64 d = v[x].doc, n = (d + 1 < N ? s.doc_start[d + 1] : s.h.n) - s.doc_start[d];
            if (n < len) {
                len = n;
                e = (u32)d;
            }
        }
        return e;
    }

    // a very frequent word v[i, j): per zone its largest factor and where its events start, then the events by zone
    void put_zones(Bucket& o, const Items<Entry>& v, size_t i, size_t j) const {
        const size_t top = o.z.size(), d0 = o.d.size();
        o.z.resize(top + tsize, 0);
        u32 doc[WZ];
        u8 fac[WZ];
        for (size_t a = i; a < j;) {
            const u64 z = v[a].doc / WZ;
            u32 m = 0;
            u8 f = 0;
            for (; a < j && v[a].doc / WZ == z; a++, m++) {
                doc[m] = v[a].doc;
                f = std::max(f, fac[m] = v[a].fac);
            }
            if (o.d.size() - d0 > ~0u) {
                fprintf(stderr, "a word too large\n");
                exit(1);
            }
            o.z[top + z] = f;
            const u32 at = (u32)(o.d.size() - d0);
            memcpy(&o.z[top + (nz + 63) / 64 * 64 + 4 * z], &at, 4);
            Words::write_zone(o.d, doc, fac, m, z * WZ);
        }
    }

    // a frequent word v[i, j) in blocks of WBLK events: the gaps between events with the bits of the largest gap,
    // then a factor per event
    void put_blocks(Bucket& o, const Items<Entry>& v, size_t i, size_t j) const {
        for (size_t a = i; a < j; a += WBLK) {
            const u32 n = (u32)std::min<size_t>(WBLK, j - a);
            u32 m = 0, f = 0;
            for (u32 x = 1; x < n; x++)
                m = std::max(m, v[a + x].doc - v[a + x - 1].doc - 1);
            for (u32 x = 0; x < n; x++)
                f = std::max<u32>(f, v[a + x].fac);
            const u32 z = m ? 32 - __builtin_clz(m) : 0;
            WdBlock b{};  // the 8 bits that no field uses are written too
            b.first = v[a].doc;
            b.last = v[a + n - 1].doc;
            b.at = o.d.size();
            b.bits = z;
            b.most = f;
            o.b.push_back(b);
            const size_t at = o.d.size(), nb = ((u64)(n - 1) * z + 7) / 8;
            o.d.resize(at + nb + n + 8, 0);
            for (u32 x = 1; x < n; x++) {
                const u64 bit = (u64)(x - 1) * z;
                u64 y;
                memcpy(&y, &o.d[at + (bit >> 3)], 8);
                y |= (u64)(v[a + x].doc - v[a + x - 1].doc - 1) << (bit & 7);
                memcpy(&o.d[at + (bit >> 3)], &y, 8);
            }
            std::fill(o.d.begin() + at + nb, o.d.end(), 0);
            for (u32 x = 0; x < n; x++)
                o.d[at + nb + x] = v[a + x].fac;
            o.d.resize(at + nb + n);
        }
    }

    // sorts v[0, n) by the hash, equal ones in their order; many entries are mostly those of one word
    static void by_hash(Entry* v, Entry* other, size_t n) {
        for (;;) {
            size_t j = 1;  // the first that is out of order
            while (j < n && v[j - 1].h <= v[j].h)
                j++;
            if (n <= 48) {
                for (; j < n; j++) {
                    const Entry x = v[j];
                    size_t k = j;
                    for (; k && x.h < v[k - 1].h; k--)
                        v[k] = v[k - 1];
                    v[k] = x;
                }
                return;
            }
            if (j == n)
                return;
            const u64 h = v[n / 2].h;
            size_t to[3] = {0, 0, 0};
            for (size_t i = 0; i < n; i++)
                to[1 + (v[i].h >= h)] += v[i].h <= h;
            const size_t a = to[1], e = a + to[2];
            to[2] = e;
            for (size_t i = 0; i < n; i++)
                other[to[(v[i].h >= h) + (v[i].h > h)]++] = v[i];
            std::copy(other, other + n, v);
            by_hash(v, other, a);
            v += e;
            other += e;
            n -= e;
        }
    }

    // bucket k: its entries of all threads sorted by word, then every word by its number of events: in one event,
    // rare, in blocks, or in zones. Pairs in very many events are dropped.
    void fill_bucket(int k) {
        size_t n = 0;
        for (auto& p : piles->pile)
            n += p.n[k];
        // by the next bits of the hash into groups of few words, first by some of these bits, so that the rest is
        // done in the cache; then each group by the hash
        int g = 1;
        while (g < 17 && n >> g > 8)
            g++;
        const int g0 = g / 2, g1 = g - g0;
        const auto some = [&](const Entry& e) {
            return e.h << lb >> 1 >> (63 - g0);
        };
        const auto rest = [&](const Entry& e) {
            return e.h << (lb + g0) >> (64 - g1);
        };
        thread_local Items<Entry> half, v;
        half.resize(n);
        v.resize(n);
        std::vector<u32> big((1ULL << g0) + 1, 0), at((1ULL << g1) + 1);
        for (int t = 0; t < T; t++)
            piles->each(t, k, 0, piles->pile[t].n[k], [&](const Entry& e) { big[some(e) + 1]++; });
        for (size_t i = 1; i < big.size(); i++)
            big[i] += big[i - 1];
        std::vector<u32> from(T, 0);
        for (size_t b = 0; b < reader.size(); b++) {
            const int t = reader[b];
            const u32 e = ends[b * B + k];
            piles->each(t, k, from[t], e, [&](const Entry& e) { half[big[some(e)]++] = e; });
            from[t] = e;
        }
        piles->done(k);
        for (size_t i = 0, a = 0; i + 1 < big.size(); a = big[i++]) {  // big: now where each ends
            const size_t e = big[i];
            std::fill(at.begin(), at.end(), 0);
            for (size_t j = a; j < e; j++)
                at[rest(half[j]) + 1]++;
            for (size_t j = 1; j < at.size(); j++)
                at[j] += at[j - 1];
            for (size_t j = a; j < e; j++)
                v[a + at[rest(half[j])]++] = half[j];
            for (size_t j = 0, x = a; j + 1 < at.size(); x = a + at[j++])
                by_hash(&v[0] + x, &half[0] + x, a + at[j] - x);
        }
        Bucket& o = out[k];
        o.all = v.size();
        for (size_t i = 0, j; i < v.size(); i = j) {
            j = i;
            while (j < v.size() && v[j].h == v[i].h)
                j++;
            const size_t n = j - i;
            if (n < 2)
                o.one.push_back(v[i]);
            if (n < 2)
                continue;
            if (v[i].pair && n >= MAXP) {
                if (ranks)
                    o.many.push_back(v[i].h);
                continue;
            }
            o.post += n;
            if (n < MIN) {
                o.r.push_back({v[i].h, o.l.size()});
                Words::write_rare(
                    o.l, v[i].h, n, [&](size_t x) { return v[i + x].doc; }, [&](size_t x) { return v[i + x].fac; });
                continue;
            }
            o.w.push_back(
                {v[i].h, n >= zf ? o.d.size() : o.b.size(), (u32)n, 0, n >= zf ? (u32)(o.z.size() / tsize + 1) : 0, 0});
            o.ex.push_back(short_event(v, i, j) | (v[i].pair ? 1u << 31 : 0));
            if (ranks) {
                o.parts.push_back({});
                for (size_t x = i; x < j; x++) {
                    u8& f = o.parts.back()[Ranks::part(v[x].doc, N)];
                    f = std::max(f, v[x].fac);
                }
            }
            if (n >= zf)
                put_zones(o, v, i, j);
            else
                put_blocks(o, v, i, j);
        }
    }

    void fill() {
        out.resize(B);
        std::vector<std::pair<u64, int>> size(B, {0, 0});  // the largest first: one may take as long as all others
        for (int k = 0; k < B; k++) {
            size[k].second = k;
            for (auto& p : piles->pile)
                size[k].first += p.n[k];
        }
        // Finish whole groups earlier, so their postings can be returned before the remaining
        // buckets are sorted. Start with the group of the largest bucket.
        std::array<u64, Piles::GROUPS> largest{};
        for (auto [n, k] : size)
            largest[k / piles->per] = std::max(largest[k / piles->per], n);
        std::sort(size.begin(), size.end(), [&](const auto& a, const auto& b) {
            return std::tie(largest[a.second / piles->per], a) > std::tie(largest[b.second / piles->per], b);
        });
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
        for (int i = 0; i < B; i++)
            fill_bucket(size[i].second);
    }

    // the text of each frequent word of a bucket, from one of its events
    void read_texts(Bucket& o) const {
        Cutter cut;
        std::string x;
        for (size_t i = 0; i < o.w.size(); i++) {
            const bool two = o.ex[i] >> 31;
            const u64 d = o.ex[i] & 0x7FFFFFFF, a = s.doc_start[d] + 1, e = d + 1 < N ? s.doc_start[d + 1] : s.h.n - 1;
            cut.text.clear();
            x.clear();
            s.text.copy(a, e - a, cut.text);
            const auto seen = [&](u64 h, const char* p, u32 n) {
                if (h == o.w[i].h)
                    x.assign(p, n);
            };
            const auto no = [](u64, const char*, u32) {
            };
            if (two)
                cut.each(e - a, no, seen);
            else
                cut.each(e - a, seen, no);
            if (x.empty()) {
                fprintf(stderr, "a word without its text\n");
                exit(1);
            }
            o.w[i].text = (u32)o.t.size();
            o.t += (char)x.size();
            o.t += x;
        }
    }

    // the sizes of all parts and where each bucket starts in them; then, per start of a hash, the first frequent word,
    // rare list and word in one event with it (the buckets are in the order of the hashes)
    void lay_out() {
        h.mean = mean;
        h.min = MIN;
        h.ndocs = N;
        at.resize(B + 1);
        for (int k = 0; k <= B; k++) {
            at[k] = {h.nwords, h.texts, h.nblocks, h.ntops, h.lists, h.data, h.nones};
            if (k == B)
                break;
            Bucket& o = out[k];
            h.ntops += o.z.size() / tsize;
            h.nwords += o.w.size();
            h.texts += o.t.size();
            h.nblocks += o.b.size();
            h.lists += o.l.size();
            h.data += o.d.size();
            h.nrare += o.r.size();
            h.nones += o.one.size();
            post += o.post;
            all += o.all;
        }
        const auto bits = [](u64 n, u64 per) {
            u64 b = 1;
            while (b < 32 && (per << b) < n)
                b++;
            return b;
        };
        h.wbits = bits(h.nwords, 4);
        h.rbits = bits(h.nrare, 6);
        h.obits = bits(h.nones, 12);
        wf.assign((1ULL << h.wbits) + 1, 0);
        of.assign((1ULL << h.obits) + 1, 0);
        rf.assign((1ULL << h.rbits) + 1, 0);
        for (auto& o : out)
            for (auto& x : o.w)
                wf[(x.h >> (64 - h.wbits)) + 1]++;
        for (size_t i = 1; i < wf.size(); i++)
            wf[i] += wf[i - 1];
        u64 g = 0;
        for (int k = 0; k < B; k++)
            for (auto& x : out[k].r) {
                const u64 y = x.h >> (64 - h.rbits);
                while (g <= y)
                    rf[g++] = at[k].l + x.at;
            }
        while (g < rf.size())
            rf[g++] = h.lists;
        g = 0;
        for (int k = 0; k < B; k++)
            for (size_t i = 0; i < out[k].one.size(); i++) {
                const u64 y = out[k].one[i].h >> (64 - h.obits);
                while (g <= y)
                    of[g++] = (u32)(at[k].o + i);
            }
        while (g < of.size())
            of[g++] = (u32)h.nones;
    }

    // ranks.bin: all words and pairs, in the order of their hashes
    void write_ranks(const std::string& fn) const {
        RanksHeader r;
        for (auto& o : out)
            r.keys += o.w.size() + o.r.size() + o.one.size() + o.many.size();
        r.bits = Ranks::bits_for(r.keys);
        r.rest = (64 - r.bits + 7) / 8;
        const u64 per = 1ULL << (r.bits - lb);  // starts of a bucket
        std::vector<std::vector<u8>> made(B);
        std::vector<u64> starts((1ULL << r.bits) + 1);
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
        for (int k = 0; k < B; k++) {
            const Bucket& o = out[k];
            std::vector<u8>& to = made[k];
            to.reserve((r.rest + 3) * (o.one.size() + 2 * o.r.size()));
            u64 s = k * per;
            const auto start = [&](u64 h) {  // true once the words of all starts before that of h are written
                for (; s <= h >> (64 - r.bits); s++)
                    starts[s] = to.size();
                to.insert(to.end(), (const u8*)&h, (const u8*)&h + r.rest);
            };
            size_t w = 0, x = 0, y = 0, z = 0;  // the next frequent word, rare one, one in one event, dropped pair
            for (;;) {
                const u64 a = w < o.w.size() ? o.w[w].h : ~0ULL, b = x < o.r.size() ? o.r[x].h : ~0ULL,
                          c = y < o.one.size() ? o.one[y].h : ~0ULL, d = z < o.many.size() ? o.many[z] : ~0ULL,
                          h = std::min({a, b, c, d});
                if (w == o.w.size() && x == o.r.size() && y == o.one.size() && z == o.many.size())
                    break;
                start(h);
                if (y < o.one.size() && h == c)
                    Ranks::put(to, 1, o.one[y++].fac, nullptr);
                else if (z < o.many.size() && h == d) {
                    Ranks::put(to, 0, 255, nullptr);
                    z++;
                } else if (w < o.w.size() && h == a) {
                    const auto& p = o.parts[w];
                    Ranks::put(to, o.w[w++].df, *std::max_element(p.begin(), p.end()), p.data());
                } else {
                    u32 doc[256];
                    u8 fac[256], p[Ranks::PARTS] = {};
                    const u8* l = &o.l[o.r[x++].at + 5];
                    const u32 n = *l;
                    Words::read_rare(l, doc, fac);
                    for (u32 i = 0; i < n; i++) {
                        u8& f = p[Ranks::part(doc[i], N)];
                        f = std::max(f, fac[i]);
                    }
                    Ranks::put(to, n, *std::max_element(p, p + Ranks::PARTS), p);
                }
            }
            for (; s < (k + 1) * per; s++)
                starts[s] = to.size();
        }
        u64 size = 0;
        std::vector<u64> from(B);
        for (int k = 0; k < B; k++) {
            from[k] = size;
            for (u64 s = k * per; s < (k + 1) * per; s++)
                starts[s] += size;
            size += made[k].size();
        }
        starts.back() = size;
        RankedSegment seg{s.h.n, N, whash((const u8*)&h, sizeof h) ^ size};
        r.starts = sizeof r + sizeof seg;
        r.words = r.starts + starts.size() * 8;
        r.lists = r.words + size + 8;  // 8 bytes are read at a time
        r.bytes = r.lists + 64;
        const FilePieces file(fn, r.bytes);
        file.put(&r, sizeof r, 0);
        file.put(&seg, sizeof seg, sizeof r);
        file.put(starts.data(), starts.size() * 8, r.starts);
        for (int k = 0; k < B; k++)
            file.put(made[k].data(), made[k].size(), r.words + from[k]);
        file.close();
    }

    // words.bin: every bucket has its place in each part of the file, so the buckets are written at the same time;
    // what a bucket counted from its own start now counts from the start of the part
    void write(const std::string& fn) {
        end = sizeof(WdHeader);
        const auto place = [&](u64 n) {
            const u64 a = end;
            end += (n + 63) / 64 * 64;
            return a;
        };
        const u64 aw = place(h.nwords * sizeof(WdWord)), af = place(wf.size() * 4), ax = place(h.texts),
                  ab = place(h.nblocks * sizeof(WdBlock)), ap = place(h.ntops * tsize), ar = place(rf.size() * 8),
                  al = place(h.lists + 8), aof = place(of.size() * 4), ao = place(h.nones * sizeof(WdOne)),
                  ad = place(h.data + 64);
        const u64 size16 = (nz + 1023) / 1024 * 64;
        std::vector<u8> maximum(h.stored_max ? size16 * h.ntops : 0);
        const u64 tail = place(maximum.size());
        const FilePieces file(fn, end);
        const auto put = [&](const void* p, u64 n, u64 to) {
            file.put(p, n, to);
        };
        put(&h, sizeof h, 0);
        put(wf.data(), wf.size() * 4, af);
        put(rf.data(), rf.size() * 8, ar);
        put(of.data(), of.size() * 4, aof);
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
        for (int k = 0; k < B; k++) {
            Bucket& o = out[k];
            const At& a = at[k];
            put(o.t.data(), o.t.size(), ax + a.t);
            for (auto& x : o.r) {
                const u64 f = (x.h << h.rbits) >> 24;
                memcpy(&o.l[x.at], &f, 5);
            }
            put(o.l.data(), o.l.size(), al + a.l);
            {
                std::vector<WdOne> x;
                x.reserve(o.one.size());
                for (auto& y : o.one)
                    x.push_back({(u8)((y.h << h.obits) >> 56), y.doc});
                put(x.data(), x.size() * sizeof(WdOne), ao + a.o * sizeof(WdOne));
            }
            put(o.d.data(), o.d.size(), ad + a.d);
            o.d.resize(o.d.size() + 64);
            put(o.z.data(), o.z.size(), ap + a.p * tsize);
            if (h.stored_max) {
                for (u64 i = 0; i < o.z.size() / tsize; i++) {
                    const u8* x = o.z.data() + i * tsize;
                    u8* y = maximum.data() + (a.p + i) * size16;
                    for (u64 z = 0; z < nz; z += 16)
                        y[z / 16] = *std::max_element(x + z, x + std::min(z + 16, nz));
                }
            }
            for (auto& b : o.b)
                b.at += a.d;
            put(o.b.data(), o.b.size() * sizeof(WdBlock), ab + a.b * sizeof(WdBlock));
            for (auto& x : o.w) {
                if (x.top)
                    x.top += (u32)a.p;
                x.block += x.top ? a.d : a.b;
                x.text += (u32)a.t;
            }
            put(o.w.data(), o.w.size() * sizeof(WdWord), aw + a.w * sizeof(WdWord));
        }
        if (h.stored_max)
            put(maximum.data(), maximum.size(), tail);
        file.close();
    }
};

int main(int argc, char** argv) {
    if (argc < 3)
        return 1;
    keep_freed_memory(argv);
    const std::string dir = argv[1];
    omp_set_num_threads(atoi(argv[2]));
    const double t0 = now();
    Shard s;
    s.open(dir, false);
    WordsBuilder b(s, argc, argv);
    b.read_events();
    const double t1 = now();
    b.fill();
    b.piles.reset();
    const double t2 = now();
#pragma omp parallel for schedule(dynamic, 1) num_threads(b.T)
    for (int k = 0; k < b.B; k++)
        b.read_texts(b.out[k]);
    text_read(s);
    const double t3 = now();
    b.lay_out();
    // Set this before write_ranks derives the identifier of the segment from the finalized header.
    b.h.stored_max = b.nz >= 128 && b.h.ntops * b.tsize >= (4 << 20);
    if (b.ranks)
        b.write_ranks(dir + "/ranks.bin");
    b.write(dir + "/words.bin");
    const WdHeader& h = b.h;
    const auto U = [](u64 x) {
        return (unsigned long long)x;
    };
    printf(
        "{\"words\": %llu, \"rare\": %llu, \"in_one\": %llu, \"events_of_words\": %llu, \"events_of_all_words\": %llu, \"bytes\": %llu, \"bytes_blocks\": %llu, \"bytes_rare\": %llu, \"bytes_data\": %llu, \"bytes_zones\": %llu, \"read_s\": %.1f, \"lists_s\": %.1f, \"texts_s\": %.1f, \"seconds\": %.1f}\n",
        U(h.nwords), U(h.nrare), U(h.nones), U(b.post), U(b.all), U(b.end), U(h.nblocks * sizeof(WdBlock)), U(h.lists),
        U(h.data), U(h.ntops * b.tsize), t1 - t0, t2 - t1, t3 - t2, now() - t0);
}
