// ilogs_scores.so, called by scores.py: the scores of many events for several classifiers of ilogs.classify in one
// pass. The classifiers are dictionaries of n-grams that share most of their keys, so they are joined into one table
// with the values of all of them side by side: an n-gram is looked up once, not once per classifier. Every score has
// the bits that ilogs/native/ngram.c gives; its words, windows, keys and sums are described there.
#include "core/files.hpp"
#include "again.hpp"
#include <cmath>
using namespace ilogs_search;

namespace {
enum { WORD = 1, SPACE = 2 };
constexpr u64 FNV0 = 0xCBF29CE484222325ULL, FNVP = 0x100000001B3ULL, KEY48 = 0xFFFFFFFFFFFFULL;

inline u64 mix(u64 h) {
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
    return h ^ (h >> 31);
}
inline u32 tag_of(u64 k) {
    const u32 t = (u32)(k >> 16);
    return t ? t : 1;
}

// one classifier as ngram.c has it: slots of a tag and two values (score, weight)
struct Model {
    const u8* table;
    u64 mask;
    const u8* keys;  // 6 bytes each
    const int16_t* values;
    u64 n;
    const int16_t* find(u64 k) const {
        const u32 tag = tag_of(k);
        for (u64 s = k & mask;; s = (s + 1) & mask) {
            u32 t;
            memcpy(&t, table + 8 * s, 4);
            if (t == tag)
                return (const int16_t*)(table + 8 * s + 4);
            if (!t)
                return nullptr;
        }
    }
};

// All classifiers: buckets of 8 tags and the rows of these. A row: its key, then a score and a weight per classifier
// (first all scores). A bucket that is full goes on in the next one of its region
struct Joint {
    struct Bucket {
        u32 tag[8], row[8];
    };
    static constexpr int REGIONS = 256;
    const std::vector<Model>& models;
    const size_t M, stride;
    int bits;  // of the number of buckets
    Bucket* buckets = nullptr;
    u8* rows = nullptr;
    u64 nrows = 0;

    explicit Joint(const std::vector<Model>& models, int threads)
        : models(models), M(models.size()), stride((8 + 4 * M + 7) / 8 * 8), bits(8) {
        // the entries of all classifiers by region, in the order of the classifiers: a region fits a cache
        struct __attribute__((packed)) Entry {
            u64 key;
            u32 values;
        };
        constexpr u64 PIECES = 8;  // of a classifier, read side by side
        std::vector<std::vector<Entry>> in(M * PIECES * REGIONS);
        u64 most = 0;
        for (auto& m : models)
            most = std::max(most, m.n);
        while (bits < 28 && (4ULL << bits) < most)
            bits++;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (size_t t = 0; t < M * PIECES; t++) {
            const Model& m = models[t / PIECES];
            const u64 a = m.n * (t % PIECES) / PIECES, e = m.n * (t % PIECES + 1) / PIECES;
            auto* to = &in[t * REGIONS];
            for (int r = 0; r < REGIONS; r++)
                to[r].reserve((e - a) / REGIONS * 9 / 8 + 16);
            for (u64 i = a; i < e; i++) {
                Entry x{0, 0};
                memcpy(&x.key, m.keys + 6 * i, 6);
                memcpy(&x.values, m.values + 2 * i, 4);
                to[tag_of(x.key) >> 24].push_back(x);
            }
        }
        for (;; bits++) {
            const u32 room = (6u << bits) / REGIONS;  // rows of a region
            buckets = (Bucket*)big_alloc(sizeof(Bucket) << bits);
            rows = big_alloc((u64)room * REGIONS * stride + 64);
            std::atomic<bool> full{false};
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
            for (int r = 0; r < REGIONS; r++) {
                std::vector<u8> last(room);  // the last classifier that had the key of a row, + 1
                std::vector<u32> shared;     // rows whose tag another row has too
                u32 n = 0;
                for (size_t t = 0; t < M * PIECES && !full; t++)
                    for (const Entry& x : in[t * REGIONS + r])
                        if (!insert(x.key, x.values, t / PIECES, (u32)r * room, n, room, last, shared)) {
                            full = true;
                            break;
                        }
                // ngram.c compares tags only: keys that share one can get each other's values there
                for (const u32 id : shared) {
                    u64 key;
                    memcpy(&key, rows + id * (u64)stride, 8);
                    look_up(key, (int16_t*)(rows + id * (u64)stride + 8));
                }
            }
            nrows = (u64)room * REGIONS;
            if (!full)
                break;
            free_all();
        }
    }
    // the values of a key for classifier m; first, n: the rows of the region. false: no room
    bool insert(u64 key, u32 values, size_t m, u32 first, u32& n, u32 room, std::vector<u8>& last,
                std::vector<u32>& shared) {
        const u32 tag = tag_of(key);
        size_t twin = shared.size();
        for (u32 b = tag >> (32 - bits);; b = next(b))
            for (u32 k = 0; k < 8; k++) {
                u32& id = buckets[b].row[k];
                u32& at = buckets[b].tag[k];
                if (!at) {
                    if (n == room)
                        return false;
                    at = tag;
                    id = first + n++;
                    memcpy(rows + id * (u64)stride, &key, 8);
                    if (shared.size() > twin)
                        shared.push_back(id);
                } else if (at != tag)
                    continue;
                u8* row = rows + id * (u64)stride;
                if (memcmp(row, &key, 8)) {
                    shared.push_back(id);
                    continue;
                }
                if (last[id - first] <= m) {  // else twice in one file, where the first counts
                    last[id - first] = (u8)(m + 1);
                    memcpy(row + 8 + 2 * m, &values, 2);
                    memcpy(row + 8 + 2 * (M + m), (const u8*)&values + 2, 2);
                }
                return true;
            }
    }
    ~Joint() { free_all(); }
    void free_all() {
        big_free((u8*)buckets, sizeof(Bucket) << bits);
        big_free(rows, nrows * stride + 64);
    }
    u32 next(u32 b) const {
        const u32 in = (1u << bits) / REGIONS - 1;
        return (b & ~in) | ((b + 1) & in);
    }
    // the values of a key as ngram.c finds them
    void look_up(u64 key, int16_t* x) const {
        for (size_t m = 0; m < M; m++) {
            const int16_t* v = models[m].find(key);
            x[m] = v ? v[0] : 0;
            x[M + m] = v ? v[1] : 0;
        }
    }
};

struct Scorer {
    const Joint& t;
    const u8* cls;
    const u64 window;
    const size_t M;
    const float *scale, *konst;
    const size_t vecs;  // of 16 values in a row
    std::vector<u64> h, m, keys;
    std::vector<u32> hit;
    std::vector<int32_t> sum;
    std::vector<int16_t> own;
    std::vector<float> best;
    size_t n = 0;  // tokens
    // the rows of the keys that came last, next to each other: most keys are some frequent ones
    struct alignas(64) Recent {
        u64 key = ~0ULL;
        int16_t x[28];
    };
    static constexpr int RECENT = 13;  // bits: 512 KB
    std::vector<Recent> recent;

    Scorer(const Joint& t, const u8* cls, u64 window, const float* scale, const float* konst)
        : t(t), cls(cls), window(window), M(t.M), scale(scale), konst(konst), vecs((2 * t.M + 15) / 16),
          h(8 * window + 16), m(8 * window + 16), keys(16 * window + 32), hit(16 * window + 64), sum(16 * vecs),
          own(2 * t.M), best(t.M), recent(1 << RECENT) {}

    // the code point at p[i], and i after it; what is no UTF-8 is U+FFFD, as Python's "replace" makes it
    static u32 decode(const u8* p, u64 len, u64& i) {
        const u8 c = p[i++];
        u32 more, x, low = 0x80, high = 0xBF;
        if (c < 0x80)
            return c;
        if (c >= 0xC2 && c <= 0xDF) {
            more = 1;
            x = c & 31;
        } else if (c >= 0xE0 && c <= 0xEF) {
            more = 2;
            x = c & 15;
            low = c == 0xE0 ? 0xA0 : 0x80;
            high = c == 0xED ? 0x9F : 0xBF;
        } else if (c >= 0xF0 && c <= 0xF4) {
            more = 3;
            x = c & 7;
            low = c == 0xF0 ? 0x90 : 0x80;
            high = c == 0xF4 ? 0x8F : 0xBF;
        } else
            return 0xFFFD;
        for (; more; more--, i++) {
            if (i >= len || p[i] < low || p[i] > high)
                return 0xFFFD;
            x = x << 6 | (p[i] & 63);
            low = 0x80;
            high = 0xBF;
        }
        return x;
    }

    // the hashes of the tokens of the next window from i on
    void next_window(const u8* p, u64 len, u64& at) {
        const size_t most = 8 * window;
        u64 i = at, words = 0;
        n = 0;
        u32 c = 0, k = SPACE;
        u64 j = i;  // after the character at i
        const auto read = [&] {
            j = i;
            if (i < len) {
                c = p[i] < 0x80 ? p[j++] : decode(p, len, j);
                k = cls[c];
            }
        };
        read();
        while (i < len) {
            while (i < len && k == SPACE) {
                i = j;
                read();
            }
            if (i == len || words == window || n >= most)
                break;
            words++;
            while (i < len && k != SPACE && n < most) {
                u64 x = (FNV0 ^ c) * FNVP;
                const bool word = k == WORD;
                i = j;
                read();
                if (word)
                    while (i < len && k == WORD) {
                        x = (x ^ c) * FNVP;
                        i = j;
                        read();
                    }
                h[n++] = x;
            }
        }
        at = i;
    }

    // the sums of a window while it is added up: V vectors, held in registers
    template <size_t V> struct Sums {
        __m512i x[V];
        const __mmask16 last;
        explicit Sums(size_t M) : last(M % 8 == 0 ? 0xFFFF : (1u << (2 * M % 16)) - 1) {
            for (auto& y : x)
                y = _mm512_setzero_si512();
        }
        void add(const int16_t* row) {
            for (size_t v = 0; v < V; v++)
                x[v] = _mm512_add_epi32(x[v], _mm512_cvtepi16_epi32(_mm256_maskz_loadu_epi16(
                                                  v + 1 < V ? (__mmask16)0xFFFF : last, row + 16 * v)));
        }
    };

    // sums the values of all n-grams of the window
    void add_window() {
        vecs == 1 ? add_window<1>() : vecs == 2 ? add_window<2>() : vecs == 3 ? add_window<3>() : add_window<26>();
    }
    template <size_t V> void add_window() {
        static_assert(16 * 26 >= 2 * 200);  // as many as scores.py allows
        for (size_t i = 0; i < n; i++)
            m[i] = mix(h[i]);
        for (size_t i = 0; i < n; i++)
            keys[i] = mix(h[i] ^ 0x5BD1E995ULL) & KEY48;
        for (size_t i = 0; i + 1 < n; i++)
            keys[n + i] = mix(m[i] ^ (h[i + 1] + 0x9E3779B97F4A7C15ULL)) & KEY48;
        const size_t nk = n ? 2 * n - 1 : 0;
        constexpr size_t AHEAD = 24;
        const int down = 32 - t.bits;
        Sums<V> sums(M);
        const bool keep = 2 * M <= std::size(Recent().x);
        const auto fetch = [&](size_t q) {
            __builtin_prefetch(&t.buckets[tag_of(keys[q]) >> down]);
        };
        for (size_t q = 0; q < std::min(nk, AHEAD); q++)
            fetch(q);
        size_t hits = 0;  // rows with the tag of a key: hit[2i] is the row, hit[2i + 1] the key
        const auto flush = [&] {
            for (size_t i = 0; i < hits; i++) {
                const u8* row = t.rows + hit[2 * i] * (u64)t.stride;
                u64 key;
                memcpy(&key, row, 8);
                const u32 q = hit[2 * i + 1];
                if (key != keys[q]) {
                    sums.add(other(q));
                    continue;
                }
                sums.add((const int16_t*)(row + 8));
                if (keep) {
                    Recent& r = recent[key >> (48 - RECENT)];
                    r.key = key;
                    memcpy(r.x, row + 8, 4 * M);
                }
            }
            hits = 0;
        };
        for (size_t q = 0; q < nk; q++) {
            if (q + AHEAD < nk)
                fetch(q + AHEAD);
            if (const Recent& r = recent[keys[q] >> (48 - RECENT)]; r.key == keys[q]) {
                sums.add(r.x);
                continue;
            }
            const u32 tag = tag_of(keys[q]);
            u32 b = tag >> down;
            const __m256i want = _mm256_set1_epi32((int)tag);
            for (;; b = t.next(b)) {
                const __m256i have = _mm256_loadu_si256((const __m256i*)t.buckets[b].tag);
                const u32 eq = _mm256_cmpeq_epi32_mask(have, want);
                if (eq) {
                    if (eq & (eq - 1)) {
                        sums.add(other((u32)q));
                        break;
                    }
                    const u32 row = t.buckets[b].row[__builtin_ctz(eq)];
                    __builtin_prefetch(t.rows + row * (u64)t.stride);
                    hit[2 * hits] = row;
                    hit[2 * hits + 1] = (u32)q;
                    if (++hits == 16)
                        flush();
                    break;
                }
                if (!t.buckets[b].tag[7])  // not full
                    break;
            }
        }
        flush();
        for (size_t v = 0; v < vecs; v++)
            _mm512_storeu_si512(&sum[16 * v], sums.x[v]);
    }
    // a key whose tag another key has: rare (1 of 500 keys that no classifier has)
    const int16_t* other(u32 q) {
        t.look_up(keys[q], own.data());
        return own.data();
    }

    // the raw score of every classifier for the text p[0, len) into best: that of its highest window
    void score(const u8* p, u64 len) {
        u64 at = 0;
        bool first = true;
        do {
            next_window(p, len, at);
            if (!first && !n)
                break;  // space at the end
            add_window();
            for (size_t c = 0; c < M; c++) {
                const double A = (double)sum[M + c] * scale[2 * c + 1];
                double s = konst[c];
                if (A > 0)
                    s += (double)sum[c] * scale[2 * c] / sqrt(A);
                if (first || (float)s > best[c])
                    best[c] = (float)s;
            }
            first = false;
        } while (at < len);
    }
};
}  // namespace

// All classifiers as one table, for any number of calls of ilogs_scores. Per classifier: table and slots as ngram.c
// built it, keys, values and their number, which have to stay in memory
struct Table {
    std::vector<Model> models;
    std::unique_ptr<Joint> joint;
};
extern "C" Table* ilogs_scores_table(int threads, int M, const u8** tables, const u64* slots, const u8** keys,
                                     const int16_t** values, const u64* nkeys) {
    auto* t = new Table;
    for (int m = 0; m < M; m++)
        t->models.push_back({tables[m], slots[m] - 1, keys[m], values[m], nkeys[m]});
    t->joint.reset(new Joint(t->models, threads));
    return t;
}

// texts, starts, counts: per part its text, where each event starts (at its separator), the number of events; sizes:
// bytes of text. Per classifier: two scales and a constant. cls: the class of every code point. out: a byte per
// classifier and event
extern "C" void ilogs_scores(const Table* table, int threads, int parts, const u8** texts, const u64** starts,
                             const u64* counts, const u64* sizes, const float* scale, const float* konst, u64 window,
                             const u8* cls, u8* out) {
    const Joint& joint = *table->joint;
    const int M = (int)joint.M;
    struct Stretch {
        int part;
        u64 from, to, before;  // events of the part; events in the parts before it
    };
    std::vector<Stretch> todo;
    u64 events = 0;
    for (int p = 0; p < parts; events += counts[p++])
        for (u64 a = 0, e; a < counts[p]; a = e) {
            for (e = a + 1; e < counts[p] && starts[p][e] - starts[p][a] < 1 << 20;)
                e++;
            todo.push_back({p, a, e, events});
        }
#pragma omp parallel num_threads(threads)
    {
        Scorer s(joint, cls, window, scale, konst);
        std::vector<u8> one(M);
        Again<std::array<u8, 16>> again;
#pragma omp for schedule(dynamic, 1)
        for (size_t i = 0; i < todo.size(); i++) {
            const Stretch& x = todo[i];
            for (u64 d = x.from; d < x.to; d++) {
                const u64 a = starts[x.part][d] + 1, e = d + 1 < counts[x.part] ? starts[x.part][d + 1] : sizes[x.part];
                u8* to = one.data();
                bool known = false;
                if (e - a <= again.MOST && M <= 16)
                    to = again.of(texts[x.part] + a, e - a, known).found.data();
                if (!known) {
                    s.score(texts[x.part] + a, e - a);
                    for (int m = 0; m < M; m++) {
                        const float y = (std::min(8.0f, std::max(-8.0f, s.best[m])) + 8.0f) * 255.0f / 16.0f;
                        to[m] = (u8)std::min(255.0f, std::max(0.0f, std::nearbyintf(y)));
                    }
                }
                for (int m = 0; m < M; m++)
                    out[m * events + x.before + d] = to[m];
            }
        }
    }
}
