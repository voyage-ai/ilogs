// ilogs_route SHARD THREADS: writes route.bin (index/catalog.hpp) of a segment, from its text, fields and scores.
// ilogs_route merge OUT THREADS FILE..: puts the bits of segments that follow each other (their route.bin, or files of
// an earlier merge) into one file, where one read answers for all of them.
#include "builders.hpp"
#include "index/catalog.hpp"
#include "index/fields.hpp"
#include <cmath>
using namespace ilogs_search;

static u64 power(double x, u64 least) {
    u64 n = least;
    while ((double)n < x)
        n *= 2;
    return n;
}

// a table of one bit per row
struct Bits {
    u64 rows, *w;
    explicit Bits(u64 n) : rows(n), w((u64*)big_alloc(n / 8)) {}
    ~Bits() { big_free((u8*)w, rows / 8); }
    void set(u64 x) { w[(x & (rows - 1)) >> 6] |= 1ULL << (x & 63); }
    void fetch(u64 x) const { __builtin_prefetch(&w[(x & (rows - 1)) >> 6]); }
    void set_shared(u64 x) {  // while other threads set bits too
        u64& y = w[(x & (rows - 1)) >> 6];
        const u64 bit = 1ULL << (x & 63);
        if (!(__atomic_load_n(&y, __ATOMIC_RELAXED) & bit))
            __atomic_fetch_or(&y, bit, __ATOMIC_RELAXED);
    }
    u64 count(u64 n, int T) const {
        u64 c = 0;
#pragma omp parallel for schedule(static) num_threads(T) reduction(+ : c)
        for (u64 i = 0; i < n / 64; i++)
            c += __builtin_popcountll(w[i]);
        return c;
    }
};

// Sets the bits of many hashes from many threads. The table is far larger than the caches, and a bit at a time would
// move a line of memory to and fro for each. So the table is cut into regions that a cache holds, the hashes are sorted
// by them into lists, and the thread that makes a list long sets all its bits at once.
// All bits of a piece, also those with the values of the event, lie in one line of 512 (Pieces::more, Pieces::with): up
// to four go as one record, so that the line is fetched once. A record: the place in the region and a bit that says
// whether a second word follows, with three more places in the line
struct Setter {
    static constexpr u32 LINE = 16, BLOCK = 2048, MANY = 640;  // hashes per line and block, blocks of a long list
    static constexpr u32 AHEAD = 32;                           // words of a list whose lines are fetched early
    static constexpr int REGIONS = 9;                          // up to 512 regions of 16 MB for a text of 34 to 69 GB
    struct Block {
        u32 x[BLOCK];
    };
    struct alignas(64) Region {
        std::mutex adding, setting;
        std::vector<std::pair<Block*, u32>> full;  // blocks, and how many hashes are in each
    };
    Bits& table;
    int bits = 0;  // of a place in a region: at most 27, as a text has less than 2^36 bytes
    std::vector<Region> regions;
    Memory memory;

    explicit Setter(Bits& t) : table(t), regions(std::min<u64>(1 << REGIONS, t.rows >> 9)) {  // whole lines
        while (regions.size() << bits < t.rows)
            bits++;
        if (bits > 31)
            throw std::runtime_error("route: too much text for one segment");
    }
    struct Thread {
        Setter& s;
        Memory::Part part;
        struct alignas(64) Line {
            u32 x[LINE];
        };
        std::vector<Line> lines;  // the last hashes of every region: written on in whole lines
        std::vector<Block*> block;
        std::vector<u32> n;  // hashes in the block and the line
        std::vector<Block*> spare;
        explicit Thread(Setter& s)
            : s(s), part(s.memory), lines(s.regions.size()), block(s.regions.size()), n(s.regions.size(), 0) {}
        void add(u64 x) {
            x &= s.table.rows - 1;
            put(x >> s.bits, (u32)(x & ((1ULL << s.bits) - 1)) << 1);
        }
        // the bit of x and those at three places in its line, 9 bits each
        void add(u64 x, u32 more) {
            x &= s.table.rows - 1;
            const u64 r = x >> s.bits;
            const u32 at = (u32)(x & ((1ULL << s.bits) - 1)) << 1;
            if (n[r] == BLOCK - 1)  // no room for both words: one bit alone is set twice
                put(r, at);
            put(r, at | 1);
            put(r, more);
        }
        void put(u64 r, u32 x) {
            const u32 i = n[r]++;
            lines[r].x[i % LINE] = x;
            if (i % LINE == LINE - 1)
                line_full(r, i);
        }
        [[gnu::noinline]] void line_full(u64 r, u32 i) {
            if (i < LINE)
                block[r] = get();
            _mm512_stream_si512((__m512i*)&block[r]->x[i - (LINE - 1)], _mm512_load_si512(&lines[r]));
            if (i == BLOCK - 1) {
                give(r, BLOCK);
                n[r] = 0;
            }
        }
        Block* get() {
            if (spare.empty())
                return (Block*)part.get(sizeof(Block));
            Block* const b = spare.back();
            spare.pop_back();
            return b;
        }
        void give(u64 r, u32 k) {
            _mm_sfence();
            Region& g = s.regions[r];
            std::vector<std::pair<Block*, u32>> todo;
            {
                std::lock_guard<std::mutex> l(g.adding);
                g.full.push_back({block[r], k});
                if (g.full.size() < MANY)
                    return;
                todo.swap(g.full);
            }
            set(r, todo);
        }
        void set(u64 r, const std::vector<std::pair<Block*, u32>>& todo) {
            std::lock_guard<std::mutex> l(s.regions[r].setting);
            u64* const w = s.table.w + ((r << s.bits) >> 6);
            const auto one = [](u64* line, u32 at) {
                line[at >> 6 & 7] |= 1ULL << (at & 63);
            };
            for (auto& [b, k] : todo) {
                for (u32 i = 0; i < k; i++) {
                    __builtin_prefetch(&w[b->x[std::min(i + AHEAD, k - 1)] >> 10 << 3], 1);
                    const u32 x = b->x[i], at = x >> 1;
                    u64* const line = w + (at >> 9 << 3);
                    one(line, at);
                    if (x & 1) {
                        const u32 more = b->x[++i];
                        one(line, more);
                        one(line, more >> 9);
                        one(line, more >> 18);
                    }
                }
                spare.push_back(b);
            }
        }
        // what is in no full line or block yet
        void finish() {
            for (u64 r = 0; r < n.size(); r++)
                if (const u32 k = n[r]) {
                    if (k < LINE)
                        block[r] = get();
                    memcpy(&block[r]->x[k / LINE * LINE], &lines[r], k % LINE * 4);
                    give(r, k);
                    n[r] = 0;
                }
        }
    };
    // the lists that did not get long, once all threads have finished
    void rest(int threads) {
#pragma omp parallel num_threads(threads)
        {
            Thread t(*this);
#pragma omp for schedule(dynamic, 16)
            for (u64 r = 0; r < regions.size(); r++)
                t.set(r, regions[r].full);
        }
    }
};

// The stretches of text that came before. Logs repeat themselves: 40% of the bytes are in stretches of about 128 bytes
// that some event had already, whose bits another thread or this one sets. A stretch is known by 128 bits of a hash;
// one that is forgotten, because four others took its place, is only read again
struct Repeats {
    struct Slot {
        u64 a, b;  // both parts of the hash, a as a ^ b: what two threads wrote at once does not look like either
    };
    static constexpr u64 WAYS = 4;
    BigArray<Slot> slots;
    const u64 buckets;
    explicit Repeats(u64 text) : slots(power((double)text / 100, 1 << 12)), buckets(slots.size() / WAYS) {}
    void fetch(u64 a) const { __builtin_prefetch(&slots[(a & (buckets - 1)) * WAYS]); }
    bool known(u64 a, u64 b) {
        Slot* const s = &slots[(a & (buckets - 1)) * WAYS];
        size_t to = b >> 62;
        for (size_t i = 0; i < WAYS; i++) {
            const u64 y = __atomic_load_n(&s[i].b, __ATOMIC_RELAXED),
                      x = __atomic_load_n(&s[i].a, __ATOMIC_RELAXED) ^ y;
            if (x == a && y == b)
                return true;
            if (!(x | y)) {
                to = i;
                break;
            }
        }
        __atomic_store_n(&s[to].a, a ^ b, __ATOMIC_RELAXED);
        __atomic_store_n(&s[to].b, b, __ATOMIC_RELAXED);
        return false;
    }
};

// The pieces of 5 bytes that some thread did not long ago, with the values of their events: far fewer different ones
// than places. The hash is kept whole, and whoever puts it in sets all its bits
struct Fives {
    BigArray<u64> last;
    explicit Fives(u64 text) : last(power((double)text / 1000, 1 << 10)) {}
    u64& at(u64 x) { return last[(x >> 24) & (last.size() - 1)]; }
    void fetch(u64 x) { __builtin_prefetch(&at(x)); }
    bool known(u64 x) {
        u64& y = at(x);
        if (__atomic_load_n(&y, __ATOMIC_RELAXED) == x && x)
            return true;
        __atomic_store_n(&y, x, __ATOMIC_RELAXED);
        return false;
    }
};

// The hashes of Pieces::of for whole events, 8 at a time, without most of those that came shortly before: logs repeat
// themselves, so four of five need no look at the table, which is far larger than the caches
struct PieceReader {
    struct Shared {  // by all threads
        Repeats repeats;
        Fives fives;
        Bits fours;  // the 4 bytes that occur; for a small text it is less work to do without
        explicit Shared(u64 text) : repeats(text), fives(text), fours(text < 1 << 28 ? 64 : 1ULL << 32) {}
    };
    static constexpr u64 BLOCK = 1024;
    static constexpr int BITS = 14;
    std::string text;
    // The last hash with these bits in the middle. All of it: 32 bits would be equal by chance some times in 50 GB, and
    // a piece that is left out makes a search miss events
    std::vector<u64> seen = std::vector<u64>(1 << BITS, 0);
    static __m512i mix(__m512i x) {
        x = _mm512_xor_si512(x, _mm512_srli_epi64(x, 33));
        x = _mm512_mullo_epi64(x, _mm512_set1_epi64((long long)0xFF51AFD7ED558CCDULL));
        x = _mm512_xor_si512(x, _mm512_srli_epi64(x, 33));
        x = _mm512_mullo_epi64(x, _mm512_set1_epi64((long long)0xC4CEB9FE1A85EC53ULL));
        return _mm512_xor_si512(x, _mm512_srli_epi64(x, 33));
    }
    // the 8 strings of 8 bytes at p[0..7], the first byte highest
    static __m512i eight(const u8* p) {
        const __m512i at =
            _mm512_set_epi64(0x0708090A0B0C0D0E, 0x060708090A0B0C0D, 0x05060708090A0B0C, 0x0405060708090A0B,
                             0x030405060708090A, 0x0203040506070809, 0x0102030405060708, 0x0001020304050607);
        return _mm512_permutexvar_epi8(at, _mm512_castsi128_si512(_mm_loadu_si128((const __m128i*)p)));
    }
    template <class F> void fresh(const u64* h, u64 n, F f) {
        u64 out[BLOCK + 1], m = 0;
        for (u64 i = 0; i < n; i++) {
            const u64 x = h[i];
            u64& was = seen[x >> 32 & ((1 << BITS) - 1)];
            out[m] = x;
            m += was != x || !x;
            was = x;
        }
        for (u64 i = 0; i < m; i++)
            f(out[i]);
    }
    // the places at[0, n) in the line of x
    template <class F> static void line(u64 x, const u32* at, size_t n, F f) {
        for (size_t i = 0; i < n; i += 4) {
            const auto place = [&](size_t j) {
                return at[std::min(i + j, n - 1)];
            };
            const u64 y = (x & ~511ULL) | at[i];
            n - i == 1 ? f(y) : f(y, place(1) | place(2) << 9 | place(3) << 18);
        }
    }
    // The pieces of up to 5 bytes that start at p, with `left` bytes to the end.
    // Those of up to 4 are only noted in fours: they come again and again, and few are different (see all_fours)
    template <class F> void starts(const u8* p, u64 left, const std::vector<u64>& values, Shared& shared, F f) {
        const u64 v = first(p);
        const bool note = left >= 5 && shared.fours.rows > 64;
        for (int n = Pieces::SMALL; !note && n <= (int)std::min<u64>(4, left); n++)
            small(v, n, f);
        if (left < 5)
            return;
        if (note)
            shared.fours.set_shared(v >> 32);
        small(v, 5, f, values.data(), values.size());
    }
    static u64 first(const u8* p) {
        u64 v;
        memcpy(&v, p, 8);
        return __builtin_bswap64(v);
    }
    // the first n bytes of v, also with these values
    template <class F> static void small(u64 v, int n, F f, const u64* values = nullptr, size_t nv = 0) {
        const u64 x = Pieces::small(v >> (64 - 8 * n), n);
        u32 at[16];
        size_t k = 0;
        for (int b = 0; b < Pieces::BITS[n - Pieces::SMALL]; b++)
            at[k++] = Pieces::more(x, b) & 511;
        for (size_t i = 0; i < nv; i++) {
            if (k == 16) {
                line(x, at, k, f);
                k = 0;
            }
            at[k++] = Pieces::with(x, values[i]) & 511;
        }
        line(x, at, k, f);
    }
    template <class F> static void all_fours(const Bits& fours, F f) {
        static_assert(Pieces::SMALL == 2);
        // Fours groups all strings sharing the first three bytes in four
        // consecutive 64-bit words. The first two span 1024 such words.
#pragma omp for schedule(dynamic, 1)
        for (u64 a = 0; a < fours.rows / 64; a += 1024) {
            bool any = false;
            const u64 e = std::min(fours.rows / 64, a + 1024);
            for (u64 i = a; i < e; i += 4) {
                const u64 limit = std::min(i + 4, e);
                u64 q = 0;
                for (u64 j = i; j < limit; j++)
                    q |= fours.w[j];
                if (!q)
                    continue;
                any = true;
                small(i << 38, 3, f);
                for (u64 j = i; j < limit; j++)
                    for (u64 w = fours.w[j]; w; w &= w - 1)
                        small(((j << 6) | (u64)__builtin_ctzll(w)) << 32, 4, f);
            }
            if (any)
                small(a << 38, 2, f);
        }
    }
    // f(hash) for the pieces of text, which is without the separators of events, also of those with one of the values
    // of the event; text grows by 64 bytes. A stretch that came before is skipped: with the same values altogether,
    // else only its pieces with a value are left to do
    template <class F> void of(Shared& shared, const std::vector<u64>& values, F f) {
        u64 all = 0;  // the values as one
        for (u64 v : values)
            all = Pieces::mix(all + v);
        const u64 other = Pieces::mix(all ^ 0x2D358DCCAA6C78A5ULL);
        const u64 m = text.size();
        text.append(64, '\0');
        u8* p = (u8*)text.data();
        for (u64 i = 0; i < m; i += 64) {  // A-Z as a-z
            const __m512i x = _mm512_loadu_si512(p + i);
            const __m512i from_a = _mm512_sub_epi8(x, _mm512_set1_epi8('A'));
            const __mmask64 big = _mm512_cmplt_epu8_mask(from_a, _mm512_set1_epi8(26));
            _mm512_storeu_si512(p + i, _mm512_mask_add_epi8(x, big, x, _mm512_set1_epi8(32)));
        }
        cut(p, m);
        Repeats& repeats = shared.repeats;
        for (const Stretch& x : stretches) {
            repeats.fetch(x.a);
            if (all)
                repeats.fetch(x.a ^ all);
        }
        enum { NOTHING, VALUES, EVERYTHING };
        u64 from = 0, to = 0;  // the range to read next: neighbours with the same to do
        int todo = NOTHING;
        for (const Stretch& x : stretches) {
            int now = repeats.known(x.a, x.b) ? NOTHING : EVERYTHING;
            if (all && !repeats.known(x.a ^ all, x.b ^ other) && now == NOTHING)
                now = VALUES;
            if (now != todo) {
                if (todo != NOTHING)
                    range(p, m, from, to, todo == EVERYTHING, all, values, shared, f);
                from = to;
                todo = now;
            }
            to = x.end;
        }
        if (todo != NOTHING)
            range(p, m, from, to, todo == EVERYTHING, all, values, shared, f);
    }

private:
    static constexpr u64 REACH = Pieces::LONG + Pieces::RUN - 2;  // bytes after its first that a piece can have
    struct Stretch {
        u64 end, a, b;  // the hash is that of all pieces that start in it: with REACH bytes more
    };
    std::vector<Stretch> stretches;
    static u64 fold(u64 a, u64 b) {
        const unsigned __int128 m = (unsigned __int128)a * b;
        return (u64)m ^ (u64)(m >> 64);
    }
    // cuts p[0, m) where the 4 bytes at a place have a hash that one of 128 has: the same text has the same cuts
    void cut(const u8* p, u64 m) {
        stretches.clear();
        constexpr u64 LEAST = 32, MOST = 1024;
        const __m128i step = _mm_set_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        const __m512i at =
            _mm512_add_epi32(_mm512_mullo_epi32(_mm512_cvtepu8_epi32(step), _mm512_set1_epi32(0x01010101)),
                             _mm512_set1_epi32(0x03020100));
        u64 from = 0;
        const auto end = [&](u64 to) {
            const u64 n = std::min(m, to + REACH) - from;
            const u8* x = p + from;
            u64 a = n ^ 0xA0761D6478BD642FULL, b = n * 0x9E3779B97F4A7C15ULL;
            for (u64 i = 0; i < n; i += 16) {
                u64 w[2];
                _mm_storeu_si128((__m128i*)w, _mm_maskz_loadu_epi8(
                                                  (__mmask16)_bzhi_u32(0xFFFF, (u32)std::min<u64>(16, n - i)), x + i));
                a = fold(a ^ w[0], w[1] ^ 0xE7037ED1A0B428DBULL);
                b = fold(b ^ w[1], w[0] ^ 0x8EBC6AF09C88C6E3ULL);
            }
            stretches.push_back({to, fold(a, 0x589965CC75374CC3ULL) | 1, fold(b, 0x1D8E4E27C47D124FULL)});
            from = to;
        };
        for (u64 i = 0; i < m; i += 16) {
            const __m512i x =
                _mm512_permutexvar_epi8(at, _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(p + i))));
            u32 here = _mm512_cmplt_epu32_mask(_mm512_mullo_epi32(x, _mm512_set1_epi32((int)0x9E3779B1)),
                                               _mm512_set1_epi32(1 << 25));
            for (; here; here &= here - 1) {
                const u64 to = i + (u32)__builtin_ctz(here);
                if (to >= from + LEAST && to < m)
                    end(to);
            }
            if (i + 16 >= from + MOST && i + 16 < m)
                end(i + 16);
        }
        if (from < m)
            end(m);
    }
    // f(hash) for the pieces of p[0, m) that start in [from, to). plain: not only those with a value
    template <class F>
    void range(const u8* p, u64 m, u64 from, u64 to, bool plain, u64 all, const std::vector<u64>& values,
               Shared& shared, F f) {
        u64 h[BLOCK + 16], l[BLOCK + 16];
        // The pieces that start at a place follow from the 8 bytes there and the values: when these came before, there
        // is nothing new. At the end of the text, zeros follow, and how many counts too
        for (u64 a = from; a < to; a += BLOCK) {
            const u64 n = std::min(BLOCK, to - a);
            for (u64 i = 0; i < n; i += 8)
                _mm512_storeu_si512(h + i, mix(eight(p + a + i)));
            u32 at[BLOCK + 1], more[BLOCK + 8];
            u64 k = 0;
            for (u64 i = 0; i < n; i++) {
                const u64 left = m - a - i, x = h[i] ^ all ^ (left < 8 ? left * 0x9E3779B97F4A7C15ULL : 0);
                u64& was = seen[x >> 32 & ((1 << BITS) - 1)];
                at[k] = (u32)i;
                k += was != x || !x;
                was = x;
            }
            u64 eights = 0, five[BLOCK];
            for (u64 i = 0; i < k; i++) {
                five[i] = Pieces::small(first(p + a + at[i]) >> 24, 5) ^ all;
                shared.fives.fetch(five[i]);
                l[eights] = h[at[i]];
                eights += m - a - at[i] >= Pieces::SHORT;
            }
            // the hash itself and that with each value (Pieces::with), four of these in a record
            const size_t all_of = plain + values.size();
            for (size_t j = 0; j < all_of; j += 4) {
                const size_t with = std::min<size_t>(4, all_of - j);
                const __m512i low = _mm512_set1_epi64(511);
                for (u64 i = 0; i < eights; i += 8) {
                    const __m512i x = _mm512_loadu_si512(l + i);
                    const auto place = [&](size_t j) {
                        const __m512i y =
                            plain && !j ? x
                                        : mix(_mm512_xor_si512(x, _mm512_set1_epi64((long long)values[j - plain])));
                        return _mm512_and_si512(y, low);
                    };
                    const __m512i one = place(j), two = with > 1 ? place(j + 1) : one,
                                  three = with > 2 ? place(j + 2) : two, four = with > 3 ? place(j + 3) : three;
                    _mm512_storeu_si512(h + i, _mm512_or_si512(_mm512_andnot_si512(low, x), one));
                    const __m512i rest = _mm512_or_si512(two, _mm512_slli_epi64(three, 9));
                    _mm256_storeu_si256((__m256i*)(more + i), _mm512_cvtepi64_epi32(_mm512_or_si512(
                                                                  rest, _mm512_slli_epi64(four, 18))));
                }
                if (with == 1)
                    for (u64 i = 0; i < eights; i++)
                        f(h[i]);
                else
                    for (u64 i = 0; i < eights; i++)
                        f(h[i], more[i]);
            }
            u64 fresh = 0;  // those whose pieces of 5 bytes did not come before
            for (u64 i = 0; i < k; i++)
                if (m - a - at[i] < 5 || !shared.fives.known(five[i])) {
                    shared.fours.fetch(first(p + a + at[i]) >> 32);
                    at[fresh++] = at[i];
                }
            for (u64 i = 0; i < fresh; i++)
                starts(p + a + at[i], m - a - at[i], values, shared, f);
        }
        if (!plain)
            return;
        static_assert(Pieces::SMALL + Pieces::SMALLS == 6 && Pieces::LONG == 12 && Pieces::RUN == 4);
        const u64 runs = std::min(to, m < Pieces::LONG + 3 ? 0 : m - Pieces::LONG - 2);
        u64 last = ~0ULL;  // the lowest hash of the run before
        for (u64 a = from; a < runs; a += BLOCK) {
            const u64 n = std::min(BLOCK, runs - a);
            for (u64 i = 0; i < n + 3; i += 8) {
                const __m512i add = _mm512_set1_epi64((long long)0x9E3779B97F4A7C15ULL);
                const __m512i before = _mm512_add_epi64(eight(p + a + i), add);
                _mm512_storeu_si512(h + i, mix(_mm512_xor_si512(eight(p + a + i + 4), mix(before))));
            }
            u64 k = 0;
            __m512i prev = _mm512_set1_epi64((long long)last);
            for (u64 i = 0; i < n; i += 8) {
                __m512i x = _mm512_min_epu64(_mm512_loadu_si512(h + i), _mm512_loadu_si512(h + i + 1));
                const __m512i y = _mm512_min_epu64(_mm512_loadu_si512(h + i + 2), _mm512_loadu_si512(h + i + 3));
                x = _mm512_min_epu64(x, y);
                const __mmask8 in = n - i >= 8 ? 0xFF : (1u << (n - i)) - 1;
                const __mmask8 turn = _mm512_mask_cmpneq_epu64_mask(in, x, _mm512_alignr_epi64(x, prev, 7));
                prev = x;
                const __m512i no = _mm512_xor_si512(x, _mm512_set1_epi64(-1));
                _mm512_storeu_si512(l + k, mix(_mm512_maskz_compress_epi64(turn, no)));
                k += (u32)__builtin_popcount(turn);
            }
            last = *std::min_element(h + n - 1, h + n + 3);
            fresh(l, k, f);
        }
    }
};

static void write_file(const std::string& path, CatalogHeader h, const std::vector<Facts>& facts,
                       const std::string& names, const std::function<void(int fd, const CatalogHeader&)>& tables) {
    h.names = sizeof h + facts.size() * sizeof(Facts);
    h.names_bytes = names.size();
    h.keys = (h.names + names.size() + 4095) / 4096 * 4096;
    h.text = (h.keys + h.key_rows / 8 * h.width + 4095) / 4096 * 4096;
    const std::string tmp = path + ".tmp";
    const int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0 || ftruncate(fd, h.text + h.text_rows / 8 * h.width))
        throw std::runtime_error("open w " + tmp);
    std::string head((const char*)&h, sizeof h);
    head.append((const char*)facts.data(), facts.size() * sizeof(Facts));
    head += names;
    if (pwrite(fd, head.data(), head.size(), 0) != (ssize_t)head.size())
        throw std::runtime_error("write " + tmp);
    tables(fd, h);
    if (close(fd) || rename(tmp.c_str(), path.c_str()))
        throw std::runtime_error("write " + path);
}
static void write_at(int fd, const void* p, u64 n, u64 at) {
    for (u64 a = 0; a < n;) {
        const ssize_t r = pwrite(fd, (const u8*)p + a, std::min<u64>(n - a, 64 << 20), at + a);
        if (r <= 0)
            throw std::runtime_error("write");
        a += r;
    }
}

// The values of an event that its pieces are kept with
struct Paired {
    static constexpr u64 SHARE = 4;  // values with more than 1 / SHARE of the text are left out
    struct Field {
        const Col* col;
        std::vector<u64> key;  // per code; 0: none
    };
    std::vector<Field> fields;
    std::unordered_map<u32, std::vector<u64>> further;  // of the events that call several tools
    void of(u64 d, std::vector<u64>& o) const {
        o.clear();
        for (auto& f : fields)
            if (const u64 x = f.key[f.col->at(d)])
                o.push_back(x);
        if (const auto x = further.find((u32)d); x != further.end())
            o.insert(o.end(), x->second.begin(), x->second.end());
    }
    // keys gets the values that are left out
    Paired(const Cols& c, const Shard& s, std::vector<u64>& keys) {
        const u64 nd = s.h.ndocs;
        for (auto& [name, col] : c.c) {
            if (!Key::paired(name) || col.values.empty())
                continue;
            std::vector<u64> bytes(col.values.size());
            const auto size = [&](u64 d) {
                return (d + 1 < nd ? s.doc_start[d + 1] : s.h.n - 1) - s.doc_start[d];
            };
#pragma omp parallel
            {
                std::vector<u64> own(bytes.size());
#pragma omp for schedule(static)
                for (u64 d = 0; d < nd; d++)
                    own[col.at(d)] += size(d);
#pragma omp critical
                for (size_t v = 0; v < own.size(); v++)
                    bytes[v] += own[v];
            }
            if (name == "tool")
                for (auto& [code, events] : c.extra)
                    for (u32 d : events)
                        bytes[code] += size(d);
            Field f{&col, std::vector<u64>(col.values.size())};
            for (size_t v = 0; v < col.values.size(); v++) {
                const u64 key = Key::value(name, col.values[v]);
                if (!col.values[v].empty() && bytes[v] <= s.h.n / SHARE)
                    f.key[v] = key;
                else
                    keys.push_back(Key::left_out(key));
            }
            if (name == "tool")
                for (auto& [code, events] : c.extra)
                    for (u32 d : events)
                        if (f.key[code])
                            further[d].push_back(f.key[code]);
            fields.push_back(std::move(f));
        }
    }
};

// the keys of the fields, and the facts of the segment
static void read_fields(const Cols& c, u64 nd, Facts& f, std::string& names, std::vector<u64>& keys) {
    for (size_t j = 0; j < c.scored.size(); j++) {
        const Col& s = c.c.at(c.scored[j]);
        u16 best = f.best[j];
#pragma omp parallel for schedule(static) reduction(max : best)
        for (u64 d = 0; d < nd; d++)
            best = std::max<u16>(best, (u16)(s.at(d) + 1));
        f.best[j] = best;
        names += c.scored[j] + '\0';
    }
    names += '\0';
    for (auto& [name, col] : c.c)
        names += name + '\0';
    if (c.c.count("time")) {
        const Col& t = c.c.at("time");
        u32 first = ~0u, last = 0;
        std::vector<u8> hours((~0u) / 3600 + 1);  // which there are
#pragma omp parallel for schedule(static) reduction(min : first) reduction(max : last)
        for (u64 d = 0; d < nd; d++) {
            const u32 x = t.at(d);
            first = std::min(first, x);
            last = std::max(last, x);
            if (u8& y = hours[x / 3600]; !__atomic_load_n(&y, __ATOMIC_RELAXED))
                __atomic_store_n(&y, 1, __ATOMIC_RELAXED);
        }
        f.first = nd ? first : 0;
        f.last = last;
        for (u32 x = 0; x < hours.size(); x++) {
            if (!hours[x])
                continue;
            keys.push_back(Key::hour(x * 3600ULL));
            keys.push_back(Key::day(x * 3600ULL));
        }
    }
    // Visit each event's classifier tuple once per group of fields. Each
    // thread reduces up to 16 byte scores at a time and publishes only the
    // tuple of maxima per value. A group uses at most one MiB per worker.
    struct Target {
        const std::string* name;
        const Col* field;
        size_t start;
    };
    struct alignas(16) Tuple {
        __m128i x;
    };
    static_assert(CatalogHeader::SCORES == 16);
    std::vector<const u8*> scores;
    for (const auto& nm : c.scored)
        scores.push_back(c.c.at(nm).p);
    std::vector<Target> targets;
    size_t nr = 0;
    const auto emit = [&] {
        if (!nr)
            return;
        std::vector<Tuple> top(nr);
#pragma omp parallel
        {
            std::vector<Tuple> local(nr);
            alignas(16) u8 rows[512][16] = {};
#pragma omp for schedule(static)
            for (u64 d = 0; d < nd; d += 512) {
                const size_t m = std::min<u64>(512, nd - d);
                for (size_t j = 0; j < scores.size(); j++)
                    for (size_t i = 0; i < m; i++)
                        rows[i][j] = scores[j][d + i];
                for (const Target& item : targets) {
                    const Col& col = *item.field;
                    Tuple* const a = local.data() + item.start;
                    for (size_t i = 0; i < m; i++) {
                        auto& v = a[col.at(d + i)].x;
                        v = _mm_max_epu8(v, _mm_load_si128((const __m128i*)rows[i]));
                    }
                }
            }
#pragma omp critical
            for (size_t i = 0; i < nr; i++)
                top[i].x = _mm_max_epu8(top[i].x, local[i].x);
        }
        for (const auto& item : targets) {
            const std::string& name = *item.name;
            const Col& col = *item.field;
            u8* const t = (u8*)(top.data() + item.start);
            if (name == "tool")
                for (auto& [code, events] : c.extra)
                    for (u32 d : events)
                        for (size_t j = 0; j < scores.size(); j++)
                            t[16 * code + j] = std::max(t[16 * code + j], scores[j][d]);
            for (size_t v = 0; v < col.values.size(); v++) {
                const u64 key = Key::value(name, col.values[v]);
                for (size_t j = 0; j < scores.size(); j++)
                    for (int l = 0; l < Key::LEVELS && t[16 * v + j] >= Key::level(l); l++)
                        keys.push_back(Key::scored(key, c.scored[j], l));
            }
        }
        targets.clear();
        nr = 0;
    };
    for (auto& [name, col] : c.c) {
        const size_t n = col.values.size();
        for (const std::string_view v : col.values)
            keys.push_back(Key::value(name, v));
        if (!n || n > 65536 || name == "session")
            continue;
        keys.push_back(Key::levels(name));
        if (scores.empty())
            continue;
        if (nr + n > 65536)
            emit();
        targets.push_back({&name, &col, nr});
        nr += n;
    }
    emit();
}

static void segment(const std::string& dir, int T) {
    Timer timer;
    Shard s;
    s.open(dir, false);
    const u64 nd = s.h.ndocs;
    std::vector<Facts> facts(1);
    Facts& f = facts[0];
    f.events = nd;
    f.text = s.h.n;
    std::string names;
    std::vector<u64> keys;
    Cols c;
    c.read(dir, false, nd, true);
    if (c.scored.size() > CatalogHeader::SCORES)
        c.scored.resize(CatalogHeader::SCORES);
    read_fields(c, nd, f, names, keys);
    const Paired paired(c, s, keys);
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    timer.step("fields");

    // A bit per piece in a table with more rows than the text has bytes. Halves are laid over each other until a table
    // of half the size would have fewer rows than there are different pieces: then 40 to 63% of its bits are set
    Bits text(power((double)s.h.n, 1 << 12));
    {
        Setter setter(text);
        PieceReader::Shared shared(s.h.n);
#pragma omp parallel num_threads(T)
        {
            PieceReader r;
            Setter::Thread to(setter);
            std::vector<u64> values;
            const auto add = [&](auto... x) {
                to.add(x...);
            };
#pragma omp for schedule(dynamic, 64)
            for (u64 d = 0; d < nd; d++) {
                const u64 a = s.doc_start[d] + 1, len = (d + 1 < nd ? s.doc_start[d + 1] : s.h.n - 1) - a;
                r.text.assign(1, (char)0xFF);  // where it starts and ends: for ^ and $
                s.text.copy(a, len, r.text);
                r.text += (char)0xFF;
                paired.of(d, values);
                r.of(shared, values, add);
            }
            PieceReader::all_fours(shared.fours, add);
            to.finish();
        }
        setter.rest(T);
    }
    timer.step("pieces");
    u64 rows = text.rows;
    const double pieces = -std::log1p(-std::min(0.999999, (double)text.count(rows, T) / rows)) * rows;
    while (rows > 1 << 12 && pieces <= rows / 2.0) {
        rows /= 2;
#pragma omp parallel for schedule(static) num_threads(T)
        for (u64 i = 0; i < rows / 64; i++)
            text.w[i] |= text.w[i + rows / 64];
    }
    Bits key(power(2.0 * Key::ROWS * keys.size(), 1 << 12));
    for (u64 k : keys)
        for (int i = 0; i < Key::ROWS; i++)
            key.set(Key::row(k, i));
    u64 id = Pieces::mix(nd ^ s.h.n << 32);
    for (u64 i = 0; i < key.rows / 64; i++)
        id = Pieces::mix(id ^ key.w[i]);
    for (u64 i = 0; i < rows / 64; i++)  // all: a file of many segments is put in the place of those with its ids
        id = Pieces::mix(id ^ text.w[i]);
    f.id = id;
    CatalogHeader h;
    h.segments = h.width = 1;
    h.key_rows = key.rows;
    h.text_rows = rows;
    write_file(dir + "/route.bin", h, facts, names, [&](int fd, const CatalogHeader& h) {
        write_at(fd, key.w, key.rows / 8, h.keys);
        write_at(fd, text.w, rows / 8, h.text);
    });
    timer.step("route.bin");
    printf("route.bin: %.1f MB, of these %.2f MB for %zu keys; %.0f different pieces, %.0f%% of the bits set\n",
           (key.rows + rows) / 8e6, key.rows / 8e6, keys.size(), pieces, 100.0 * text.count(rows, T) / rows);
}

// 64 rows of 64 columns to 64 columns of 64 rows (Hacker's Delight, for bit 0 first)
static void turn(u64* a) {
    u64 m = 0x00000000FFFFFFFFULL;
    for (int j = 32; j; j >>= 1, m ^= m << j)
        for (int k = 0; k < 64; k = (k + j + 1) & ~j) {
            const u64 t = (a[k] >> j ^ a[k + j]) & m;
            a[k] ^= t << j;
            a[k + j] ^= t;
        }
}

static void merge(const std::string& out, int T, const std::vector<std::string>& in) {
    Timer timer;
    std::vector<Catalog> v(in.size());
    CatalogHeader h;
    std::vector<Facts> facts;
    std::vector<u64> first;  // the column of the first segment of every file
    for (size_t i = 0; i < in.size(); i++) {
        if (!v[i].open(in[i], false))
            throw std::runtime_error("no bits of segments in " + in[i]);
        if (v[i].scores != v[0].scores && !v[i].scores.empty() && !v[0].scores.empty())
            throw std::runtime_error("other classifiers in " + in[i]);
        first.push_back(h.segments);
        h.segments += v[i].h->segments;
        h.key_rows = std::max(h.key_rows, v[i].h->key_rows);
        h.text_rows = std::max(h.text_rows, v[i].h->text_rows);
        facts.insert(facts.end(), v[i].facts, v[i].facts + v[i].h->segments);
    }
    h.width = power((double)h.segments, 64);
    std::map<std::string, int> all;
    std::string names;
    for (auto& c : v)
        if (!c.scores.empty()) {
            for (auto& x : c.scores)
                names += x + '\0';
            break;
        }
    names += '\0';
    for (auto& c : v)
        for (auto& x : c.fields)
            if (!all[x]++)
                names += x + '\0';
    const u64 W = h.width / 64;
    write_file(out, h, facts, names, [&](int fd, const CatalogHeader& h) {
        for (const bool text : {false, true}) {
            const u64 rows = text ? h.text_rows : h.key_rows, at = text ? h.text : h.keys;
            const u64 STEP = std::max<u64>(64, std::min<u64>(rows, (4 << 20) / (W * 8) / 64 * 64));
#pragma omp parallel num_threads(T)
            {
                std::vector<u64> o(STEP * W);
#pragma omp for schedule(dynamic, 1)
                for (u64 a = 0; a < rows; a += STEP) {
                    std::fill(o.begin(), o.end(), 0);
                    for (size_t i = 0; i < v.size(); i++) {
                        const Catalog& c = v[i];
                        if (c.h->width > 1) {  // rows of words: shifted to their columns
                            const u64 w = first[i] / 64, shift = first[i] & 63;
                            for (u64 r = 0; r < STEP; r++) {
                                const u64* p = (const u64*)c.at(text, a + r);
                                u64* q = &o[r * W + w];
                                for (size_t x = 0; x < c.words && w + x < W; x++) {  // the rest is 0
                                    q[x] |= p[x] << shift;
                                    if (shift && w + x + 1 < W)
                                        q[x + 1] |= p[x] >> (64 - shift);
                                }
                            }
                            continue;
                        }
                        // single segments: up to 64 of them, whose columns share a word
                        size_t e = i + 1;
                        while (e < v.size() && v[e].h->width == 1 && first[e] / 64 == first[i] / 64)
                            e++;
                        for (u64 r = 0; r < STEP; r += 64) {
                            u64 b[64] = {};
                            for (size_t x = i; x < e; x++)
                                b[first[x] & 63] = *(const u64*)v[x].at(text, a + r);
                            turn(b);
                            for (int x = 0; x < 64; x++)
                                o[(r + x) * W + first[i] / 64] |= b[x];
                        }
                        i = e - 1;
                    }
                    write_at(fd, o.data(), STEP * W * 8, at + a * W * 8);
                }
            }
        }
    });
    timer.step("merged");
    printf("%s: %lu segments, %.1f MB for each\n", out.c_str(), (unsigned long)h.segments,
           (h.key_rows + h.text_rows) / 8e6 * h.width / h.segments);
}

int main(int argc, char** argv) {
    try {
        if (argc > 4 && !strcmp(argv[1], "merge")) {
            merge(argv[2], std::max(1, atoi(argv[3])), std::vector<std::string>(argv + 4, argv + argc));
            return 0;
        }
        if (argc == 3) {
            omp_set_num_threads(std::max(1, atoi(argv[2])));
            segment(argv[1], std::max(1, atoi(argv[2])));
            return 0;
        }
        fprintf(stderr, "ilogs_route SHARD THREADS | ilogs_route merge OUT THREADS FILE..\n");
    } catch (const std::exception& e) {
        fprintf(stderr, "ilogs_route: %s\n", e.what());
    }
    return 1;
}
