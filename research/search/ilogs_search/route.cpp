// ilogs_route SHARD THREADS: writes route.bin (index/catalog.hpp) of a segment, from its text, fields and scores.
// ilogs_route merge OUT THREADS FILE..: puts the bits of segments that follow each other (their route.bin, or files of
// an earlier merge) into one file, where one read answers for all of them.
#include "builders.hpp"
#include "index/catalog.hpp"
#include "index/fields.hpp"
#include <cmath>
using namespace ilogs_search;

// a table of one bit per row, filled by many threads
struct Bits {
    u64 rows, *w;
    explicit Bits(u64 n) : rows(n), w((u64*)big_alloc(n / 8)) {}
    ~Bits() { big_free((u8*)w, rows / 8); }
    void set(u64 x) {
        u64& y = w[(x & (rows - 1)) >> 6];
        const u64 bit = 1ULL << (x & 63);
        if (!(__atomic_load_n(&y, __ATOMIC_RELAXED) & bit))
            __atomic_fetch_or(&y, bit, __ATOMIC_RELAXED);
    }
    void fetch(u64 x) const { __builtin_prefetch(&w[(x & (rows - 1)) >> 6], 1); }
    u64 count(u64 n, int T) const {
        u64 c = 0;
#pragma omp parallel for schedule(static) num_threads(T) reduction(+ : c)
        for (u64 i = 0; i < n / 64; i++)
            c += __builtin_popcountll(w[i]);
        return c;
    }
};

// The hashes of Pieces::of for whole events, 8 at a time, without most of those that came shortly before: logs repeat
// themselves, so four of five need no look at the table, which is far larger than the caches
struct PieceReader {
    static constexpr u64 BLOCK = 1024;
    static constexpr int BITS = 18;
    std::string text;
    std::vector<u32> seen = std::vector<u32>(1 << BITS, 0);  // the low half of the last hash with these bits above it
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
            u32& was = seen[x >> 32 & ((1 << BITS) - 1)];
            out[m] = x;
            m += was != (u32)x || !(u32)x;
            was = (u32)x;
        }
        for (u64 i = 0; i < m; i++)
            f(out[i]);
    }
    // f(hash) for the pieces of text, which is without the separators of events; text grows by 64 bytes
    template <class F> void of(F f) {
        const u64 m = text.size();
        text.append(64, '\0');
        u8* p = (u8*)text.data();
        for (u64 i = 0; i < m; i += 64) {  // A-Z as a-z
            const __m512i x = _mm512_loadu_si512(p + i);
            const __m512i from_a = _mm512_sub_epi8(x, _mm512_set1_epi8('A'));
            const __mmask64 big = _mm512_cmplt_epu8_mask(from_a, _mm512_set1_epi8(26));
            _mm512_storeu_si512(p + i, _mm512_mask_add_epi8(x, big, x, _mm512_set1_epi8(32)));
        }
        u64 h[BLOCK + 16], g[BLOCK + 16];
        const u64 shorts = m < Pieces::SHORT ? 0 : m - Pieces::SHORT + 1;
        for (u64 a = 0; a < shorts; a += BLOCK) {
            const u64 n = std::min(BLOCK, shorts - a);
            for (u64 i = 0; i < n; i += 8)
                _mm512_storeu_si512(h + i, mix(eight(p + a + i)));
            fresh(h, n, f);
        }
        static_assert(Pieces::LONG == 12 && Pieces::RUN == 4);
        const u64 runs = m < Pieces::LONG + 3 ? 0 : m - Pieces::LONG - 2;
        u64 last = ~0ULL;  // the lowest hash of the run before
        for (u64 a = 0; a < runs; a += BLOCK) {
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
                _mm512_storeu_si512(g + k, mix(_mm512_maskz_compress_epi64(turn, no)));
                k += (u32)__builtin_popcount(turn);
            }
            last = *std::min_element(h + n - 1, h + n + 3);
            fresh(g, k, f);
        }
    }
};

static u64 power(double x, u64 least) {
    u64 n = least;
    while ((double)n < x)
        n *= 2;
    return n;
}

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

// the keys of the fields, and the facts of the segment
static void read_fields(const std::string& dir, u64 nd, Facts& f, std::string& names, std::vector<u64>& keys) {
    Cols c;
    c.read(dir, false, nd);
    if (c.scored.size() > CatalogHeader::SCORES)
        c.scored.resize(CatalogHeader::SCORES);
    for (size_t j = 0; j < c.scored.size(); j++) {
        const Col& s = c.c.at(c.scored[j]);
        for (u64 d = 0; d < nd; d++)
            f.best[j] = std::max<u16>(f.best[j], (u16)(s.at(d) + 1));
        names += c.scored[j] + '\0';
    }
    names += '\0';
    for (auto& [name, col] : c.c)
        names += name + '\0';
    if (c.c.count("time")) {
        const Col& t = c.c.at("time");
        std::vector<u32> v(nd);
        for (u64 d = 0; d < nd; d++)
            v[d] = t.at(d);
        f.first = nd ? *std::min_element(v.begin(), v.end()) : 0;
        f.last = nd ? *std::max_element(v.begin(), v.end()) : 0;
        for (u32& x : v)
            x /= 3600;
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        for (u32 x : v) {
            keys.push_back(Key::hour(x * 3600ULL));
            keys.push_back(Key::day(x * 3600ULL));
        }
    }
    for (auto& [name, col] : c.c) {
        const size_t n = col.values.size();
        for (auto& v : col.values)
            keys.push_back(Key::value(name, v));
        if (!n || n > 65536 || name == "session")
            continue;
        keys.push_back(Key::levels(name));
        std::vector<std::vector<u8>> top(c.scored.size(), std::vector<u8>(n));
        std::vector<u8> used(n);
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t j = 0; j < c.scored.size(); j++) {
            const Col& s = c.c.at(c.scored[j]);
            for (u64 d = 0; d < nd; d++) {
                u8& t = top[j][col.at(d)];
                t = std::max(t, (u8)s.at(d));
            }
            if (name == "tool")
                for (auto& [code, events] : c.extra)
                    for (u32 d : events)
                        top[j][code] = std::max(top[j][code], (u8)s.at(d));
        }
        for (size_t j = 0; j < c.scored.size(); j++)
            for (size_t v = 0; v < n; v++)
                for (int l = 0; l < Key::LEVELS && top[j][v] >= Key::level(l); l++)
                    keys.push_back(Key::scored(Key::value(name, col.values[v]), c.scored[j], l));
    }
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
    read_fields(dir, nd, f, names, keys);
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    timer.step("fields");

    // A bit per piece in a table with more rows than the text has bytes. Halves are laid over each other until a table
    // of half the size would have fewer rows than there are different pieces: then 40 to 63% of its bits are set
    Bits text(power((double)s.h.n, 1 << 12));
#pragma omp parallel num_threads(T)
    {
        PieceReader r;
        constexpr int AHEAD = 32;  // hashes whose rows are on their way from memory
        u64 wait[AHEAD] = {};
        u64 n = 0;
        const auto add = [&](u64 x) {
            text.fetch(x);
            if (n >= AHEAD)
                text.set(wait[n % AHEAD]);
            wait[n++ % AHEAD] = x;
        };
#pragma omp for schedule(dynamic, 64)
        for (u64 d = 0; d < nd; d++) {
            const u64 a = s.doc_start[d] + 1, len = (d + 1 < nd ? s.doc_start[d + 1] : s.h.n - 1) - a;
            r.text.clear();
            s.text.copy(a, len, r.text);
            r.of(add);
        }
        for (u64 i = 0; i < std::min<u64>(n, AHEAD); i++)
            text.set(wait[i]);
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
    for (u64 i = 0; i < rows / 64; i += rows / 64 / 1024 + 1)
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
                                for (size_t x = 0; x < c.words; x++) {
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
