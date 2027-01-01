// ilogs_grams SHARD THREADS [check | best | best check]: writes grams.bin (grams.hpp); check: compares some zones of it
// with the text; best: writes best.bin, the same lists over the best events of every classifier, in the order of
// their scores (struct Best in gate.hpp).
// Options: PART (bytes per part of an event, 4096), GRAMS_FROM (bytes of text from which on a segment gets grams.bin,
// 100 KB), GRAMS_ALL_KEYS (bytes of text from which on its table has all keys, GrKeys)
#include "query.hpp"
#include "builders.hpp"
#include <fcntl.h>
using namespace ilogs_search;

#include "gram_pack.hpp"
struct Options {
    u64 part = option("PART", 4096);
    u64 from = option("GRAMS_FROM", 100 << 10);
    u64 all_keys = option("GRAMS_ALL_KEYS", 16 << 20);
};

// gkey of the 3 bytes at every place of p[0, n), 64 at a time; allow padding for the last vector of keys
static void all_keys(const u8* p, u64 n, u8* cls, u32* k) {
    const __m512i low = _mm512_loadu_si512(GMAP.c), high = _mm512_loadu_si512(GMAP.c + 64), rare = _mm512_set1_epi8(63);
    static_assert(GMAP.c[128] == 63 && GMAP.c[255] == 63);
    for (u64 i = 0; i < n + 2; i += 64) {
        const __m512i x = i + 64 <= n + 2 ? _mm512_loadu_si512(p + i)
                                          : _mm512_maskz_loadu_epi8(_bzhi_u64(~0ULL, (unsigned)(n + 2 - i)), p + i);
        _mm512_storeu_si512(cls + i,
                            _mm512_mask_mov_epi8(_mm512_permutex2var_epi8(low, x, high), _mm512_movepi8_mask(x), rare));
    }
    const auto wide = [&](u64 i) {
        return _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(cls + i)));
    };
    for (u64 i = 0; i < n; i += 16)
        _mm512_storeu_si512(
            k + i, _mm512_or_si512(_mm512_or_si512(_mm512_slli_epi32(wide(i), 12), _mm512_slli_epi32(wide(i + 1), 6)),
                                   wide(i + 2)));
}

// the distinct keys of every part of event d: f(part, keys, how many)
struct Reader {
    const Shard& s;
    const std::vector<u32>& ev;
    const u64 part, each;  // each: events per classifier of GR_RANKED, 0 for uniform parts
    bool split(u64 d) const { return each && (d % each == GR_FINE_RANKS || d % each == GR_MID_RANKS); }
    u64 width(u64 d) const { return each ? ranked_part(d % each, part) : part; }
    std::string own, cls;
    std::vector<u8> seen;  // per key the last part that had it, as a number from 1 to 255
    std::vector<u32> all, keys;
    u8 turn = 0;
    Reader(const Shard& s, const std::vector<u32>& ev, u64 part, u64 each = 0)
        : s(s), ev(ev), part(part), each(each), seen(GKEYS) {}
    u64 len(u64 d) const { return (d + 1 < s.h.ndocs ? s.doc_start[d + 1] : s.h.n - 1) - s.doc_start[d] - 1; }
    template <bool raw = false, class F> void of(u64 d, F f) {
        const u64 w = width(d);
        if (!ev.empty())
            d = ev[d];
        const u64 L = len(d);
        u32 n;
        u64 step;
        gparts(L, w, n, step);
        const u64 pos = s.doc_start[d] + 1;
        const u8* src = nullptr;
        if (!s.text.z && pos + L <= s.text.base[s.text.part_of(pos) + 1])
            src = s.text.addr(pos);
        else {
            own.clear();
            s.text.copy(pos, L, own);
            src = (const u8*)own.data();
        }
        const u64 places = L < 3 ? 0 : L - 2;
        for (u32 i = 0; i < n; i++) {
            const u64 e = std::min(places, i + 1 == n ? L : i * step + step + OVER - 2), a = std::min(i * step, e);
            // the keys of one part at a time: those of a whole event of 100 MB took 1 GB, for each thread
            if (keys.size() < e - a + 1) {
                keys.resize(2 * (e - a) + 1);
                all.resize(2 * (e - a) + 64);
                cls.resize(2 * (e - a) + 256);
            }
            if (a < e)
                all_keys(src + a, e - a, (u8*)cls.data(), all.data());
            if constexpr (raw) {
                f(i, all.data(), e - a);
                continue;
            }
            if (!++turn) {
                std::fill(seen.begin(), seen.end(), 0);
                turn = 1;
            }
            u32 m = 0;
            for (u64 j = a; j < e; j++) {
                const u32 k = all[j - a];
                keys[m] = k;
                m += seen[k] != turn;
                seen[k] = turn;
            }
            f(i, keys.data(), m);
        }
    }
};

// the lists of one zone: its keys in order, where the list of each starts in d (units of 2 bytes, and in the bits
// from FORM on the form), and the lists
struct ZoneLists {
    static constexpr u32 FORM = 28, AT = (1u << FORM) - 1;
    std::vector<u32> key, off;
    std::vector<u8> d;
};

// the n parts q of a zone that have a key, in the smallest form (grams.hpp); of two forms of the same size the one that
// is read faster
static Grams::Form put_list(const u16* q, u32 n, std::vector<u8>& d, const u64* m) {
    const size_t at = d.size();
    if (n <= 16) {
        d.resize(at + (3 * n + 3) / 4 * 2, 0);
        u32 i = 0;
        for (; i + 4 <= n; i += 4) {
            const u64 a = (u64)q[i] | (u64)q[i + 1] << 12 | (u64)q[i + 2] << 24 | (u64)q[i + 3] << 36;
            memcpy(d.data() + at + i * 3 / 2, &a, 6);
        }
        if (i < n) {
            u64 tail = 0;
            for (u32 j = i; j < (d.size() - at) * 2 / 3; ++j)
                tail |= (u64)q[std::min(j, n - 1)] << (12 * (j - i));
            memcpy(d.data() + at + i * 3 / 2, &tail, d.size() - at - i * 3 / 2);
        }
        return Grams::FEW;
    }
    u64 k[8];
    for (u32 i = 0; i < 8; i++) {
        auto x = _mm512_loadu_si512(m + 8 * i);
        k[i] = _mm512_test_epi8_mask(x, x);
    }
    u32 some = 0;
    for (u64 x : k)
        some += __builtin_popcountll(x);
    const __m512i which = _mm512_loadu_si512(k);
    const u64 top = _mm512_test_epi8_mask(which, which);
    const u32 tops = 8 + (u32)__builtin_popcountll(top);
    // forms of the same size: the first of these
    const std::pair<Grams::Form, u32> all[] = {{Grams::ALL, 512},
                                               {Grams::BYTES, tops + some},
                                               {Grams::WORDS, 8 + WordPlaces::bytes(n)},
                                               {Grams::PLACES, tops + BytePlaces::bytes(n)}};
    auto best = all[0];
    for (auto& x : all)
        if ((x.second + 1) / 2 < (best.second + 1) / 2)
            best = x;
    d.resize(at + (best.second + 1) / 2 * 2 + 64, 0);
    u8* o = &d[at];
    const auto put = [&](const void* from) {  // the bytes that are not 0 of 64
        const __m512i x = _mm512_loadu_si512(from);
        const __mmask64 some = _mm512_test_epi8_mask(x, x);
        const u32 n = (u32)__builtin_popcountll(some);
        _mm512_mask_storeu_epi8(o, _bzhi_u64(~0ULL, n), _mm512_maskz_compress_epi8(some, x));
        o += n;
    };
    if (best.first == Grams::ALL)
        memcpy(o, m, 512);
    else if (best.first == Grams::WORDS) {
        const u64 w = WordPlaces::which(m);
        memcpy(o, &w, 8);
        fast_word_places(m, w, o + 8);
    } else {
        memcpy(o, &top, 8);
        o += 8;
        put(k);
        if (best.first == Grams::PLACES)
            fast_byte_places(m, n, o);
        else
            for (u32 i = 0; i < GW; i += 8)
                put(m + i);
    }
    d.resize(at + (best.second + 1) / 2 * 2);
    return best.first;
}

struct GramsBuilder {
    const Shard& s;
    const int T;
    u64 PART;
    bool ranked = false;
    const bool best, few_keys;
    std::vector<u32> ev;      // best: the events in the order of the file, else empty (all events in their order)
    std::vector<BestOf> of;   // best: the classifiers with their ranges of events and zones
    u64 N = 0;                // events in the file
    std::vector<u32> first;   // first event of every zone
    std::vector<u64> starts;  // per zone: a bit for the first part of every event
    u64 nz = 0;
    std::vector<ZoneLists> zs;
    struct Total {
        u32 parts, zones;
        u64 bytes;
    };
    std::vector<std::vector<Total>> df;  // per thread, per key: its parts
    std::vector<GrKey> K;
    std::vector<GrKeys::Line> lines;  // few_keys
    u64 at_first = 0, at_start = 0, at_of = 0, bytes = 0;

    GramsBuilder(const Shard& s, int threads, const Options& opt, bool best)
        : s(s), T(threads), PART(opt.part), best(best), few_keys(s.h.n < opt.all_keys) {}

    // The score order may interleave many copies of one event. Equal
    // bytes and equal part width imply equal lists at every part offset.
    // A proposal is accepted only after comparing the entire text.
    std::vector<u16> slot;
    std::vector<u32> aliases() {
        if (!ranked)
            return {};
        slot.resize(N);
        std::vector<u32> prev(N, 0);
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
        for (u64 c = 0; c < of.size(); c++) {
            Reader r(s, ev, PART, N / of.size());
            std::string a, b;
            const auto data = [&](u32 d, u64 n, std::string& own) -> const u8* {
                const u64 pos = s.doc_start[d] + 1;
                if (!s.text.z && pos + n <= s.text.base[s.text.part_of(pos) + 1])
                    return s.text.addr(pos);
                own.clear();
                s.text.copy(pos, n, own);
                return (const u8*)own.data();
            };
            std::vector<u32> seen(1 << 16, 0);
            for (u64 d = of[c].o0 + GR_FINE_RANKS; d < of[c].o1; d++) {
                const u64 n = r.len(ev[d]);
                const u8* p = data(ev[d], n, a);
                const u32 k = (u32)std::min<u64>(n, 48);
                const u64 h = ht_mix(n, ht_hash(p, k) ^ (ht_hash(p + n - k, k) << 1));
                u32& i = seen[h & 65535];
                if (i && r.width(d) == r.width(i - 1) && r.len(ev[i - 1]) == n &&
                    (!n || !memcmp(p, data(ev[i - 1], n, b), n)))
                    prev[d] = i;
                i = (u32)d + 1;
            }
        }
        return prev;
    }

    // zones: events in order, as many as have GZ parts together; a classifier starts a new zone
    void cut_zones() {
        const auto prev = aliases();
        Reader r(s, ev, PART, ranked ? N / of.size() : 0);
        u32 at = GZ;
        size_t c = 0;
        // the parts of the next events are looked up by all threads, as their places in memory lie far apart (best)
        constexpr u64 SOME = 1 << 20;
        std::vector<std::pair<u32, u64>> parts(std::min(N, SOME));
        for (u64 d = 0; d < N; d++) {
            if (d % SOME == 0) {
                const u64 m = std::min(SOME, N - d);
#pragma omp parallel for schedule(static)
                for (u64 i = 0; i < m; i++)
                    gparts(r.len(best ? ev[d + i] : d + i), r.width(d + i), parts[i].first, parts[i].second);
            }
            const auto [n, st] = parts[d % SOME];
            const bool turn = c < of.size() && of[c].o0 == d;
            if (turn) {
                of[c].z0 = first.size();
                if (c)
                    of[c - 1].z1 = first.size();
                c++;
            }
            if (ranked && prev[d] && !turn && !r.split(d) && !first.empty() && prev[d] > first.back()) {
                slot[d] = slot[prev[d] - 1];
                continue;
            }
            if (at + n > GZ || turn || r.split(d)) {
                first.push_back((u32)d);
                starts.resize(starts.size() + GW, 0);
                at = 0;
            }
            starts[starts.size() - GW + (at >> 6)] |= 1ULL << (at & 63);
            if (ranked)
                slot[d] = (u16)at;
            at += n;
        }
        nz = first.size();
        if (best)
            of.back().z1 = nz;
        first.push_back((u32)N);
    }

    // 128 zones of the file `name` against the text; returns how many entries are wrong
    u64 check(const std::string& dir, const char* name) const {
        Grams g;
        g.open(dir, false, N, name);
        if (g.h->nz != nz || (ranked && memcmp(slot.data(), g.r.p + g.h->x + 16 + of.size() * sizeof(BestOf),
                                               slot.size() * sizeof(u16))))
            throw std::runtime_error("bad zone map");
        u64 bad = 0, n = 0;
        const int S = (int)std::min<u64>(nz, 128);
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : bad, n)
        for (int i = 0; i < S; i++) {
            const u64 z = i == S - 1 ? nz - 1 : nz * i / S;
            Reader r(s, ev, g.h->part, ranked ? N / of.size() : 0);
            std::vector<std::vector<u32>> want(GKEYS);
            bad += g.h->part == PART && (first[z] != g.first[z] || memcmp(&starts[z * GW], g.starts + z * GW, GW * 8));
            u32 at = 0, last = 0;
            for (u64 d = first[z]; d < first[z + 1]; d++) {
                if (ranked && slot[d] < at)
                    continue;
                r.of(d, [&](u32 i, const u32* keys, u32 m) {
                    last = i;
                    for (u32 j = 0; j < m; j++)
                        want[keys[j]].push_back(at + i);
                });
                at += last + 1;
            }
            for (u32 k = 0; k < GKEYS; k++) {
                u64 m[GW] = {};
                if (g.k[k].df) {
                    auto c = g.cur(k);
                    u32 b;
                    const u8* p = Grams::at(c, z, b);
                    if (b)
                        Grams::set(p, b, m);
                }
                if (g.alias && !want[k].empty()) {
                    u64 phys[GW];
                    memcpy(phys, m, sizeof m);
                    memset(m, 255, sizeof m);
                    g.logical(z, phys, m);
                }
                u64 c = 0;
                for (u64 x : m)
                    c += __builtin_popcountll(x);
                bad += c != want[k].size();
                for (u32 d : want[k])
                    bad += !(m[d >> 6] >> (d & 63) & 1);
                n += c;
            }
        }
        printf("%d zones, %lu entries checked, %lu wrong\n", S, n, bad);
        return bad;
    }

    // A word per key for the current 64 text parts. Buffer just its nonzero
    // words in bins of 1024 keys. Transpose each bin into consecutive 4096-bit
    // lists and encode immediately. No pass over a list of (key, part) pairs.
    // The score order tends to have longer events, so scanning all words
    // there is cheaper than tracking a separate bitmap of occupied keys.
    // For each zone, intern events with equal bytes. Sorting representatives
    // by length clusters large records, which tend to contain many more keys.
    // The original zone cuts stay fixed. A query only restores logical order
    // after intersecting all of a literal's posting masks.
    std::vector<GrAlias> alias;
    void intern(u64 z, Reader& r, std::vector<u32>& order, u16* weight) {
        const u32 start = first[z], n = first[z + 1] - start;
        u16 found[8192] = {}, owner[GZ], parts[GZ], physical[GZ];
        u64 len[GZ];
        std::string a, b;
        const auto data = [&](u32 d, u64 n, std::string& own) -> const u8* {
            const u64 pos = s.doc_start[d] + 1;
            if (!s.text.z && pos + n <= s.text.base[s.text.part_of(pos) + 1])
                return s.text.addr(pos);
            own.clear();
            s.text.copy(pos, n, own);
            return (const u8*)own.data();
        };
        order.clear();
        for (u32 i = 0; i < n; ++i) {
            const u32 d = start + i;
            const u64 l = len[i] = r.len(d);
            u32 k;
            u64 step;
            gparts(l, PART, k, step);
            parts[i] = k;
            const u8* p = data(d, l, a);
            const u32 edge = std::min<u64>(l, 32);
            const u64 h = ht_mix(l, ht_hash(p, edge) ^ (ht_hash(p + l - edge, edge) << 1));
            auto& hit = found[h & 8191];
            if (hit && len[hit - 1] == l && (!l || !memcmp(p, data(start + hit - 1, l, b), l))) {
                owner[i] = hit - 1;
                continue;
            }
            hit = i + 1;
            owner[i] = i;
            order.push_back(d);
        }
        std::sort(order.begin(), order.end(), [&](u32 a, u32 b) {
            auto la = len[a - start], lb = len[b - start];
            return la == lb ? a < b : la < lb;
        });
        u32 next = 0;
        for (u32 d : order) {
            physical[d - start] = next;
            next += parts[d - start];
        }
        alias[z].head.parts = next;
        // Each physical posting contributes its logical multiplicity to
        // df so the planner sees exactly the same counts as before.
        std::fill(weight, weight + next, 0);
        u32 logical = 0;
        for (u32 i = 0; i < n; i++) {
            const u32 begin = physical[owner[i]];
            for (u32 j = 0; j < parts[i]; j++) {
                alias[z].set(logical++, begin + j);
                weight[begin + j]++;
            }
        }
    }
    void read_zones() {
        if (nz >= GrRanks::FLAG)
            throw std::runtime_error("grams: too many zones");
        const bool fold = !best && !few_keys;
        if (fold)
            alias.resize(nz);
        constexpr u32 W = 1024;
        static_assert(GW == 64 && W * GW <= 65536 && GKEYS % W == 0, "bin offsets must fit in u16");

        struct Pack {
            u16* place = nullptr;
            u64* words = nullptr;
            u32 size = 0;
        };
        struct Hist {
            static constexpr size_t room() { return (size_t)GKEYS * GW * (sizeof(u64) + sizeof(u16)); }
            u8* pool;
            Pack bins[GKEYS / W];
            Hist() {
                pool = (u8*)mmap(nullptr, room(), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                                 -1, 0);
                if (pool == MAP_FAILED)
                    throw std::runtime_error("grams temporary memory unavailable");
                for (u32 i = 0; i < GKEYS / W; ++i) {
                    bins[i].words = (u64*)pool + (size_t)i * GW * W;
                    bins[i].place = (u16*)((u64*)pool + (size_t)GKEYS * GW) + (size_t)i * GW * W;
                }
            }
            ~Hist() { munmap(pool, room()); }
            Pack& operator[](size_t i) { return bins[i]; }
            constexpr u32 size() const { return GKEYS / W; }
        };

        zs.resize(nz);
        df.resize(T);
#pragma omp parallel num_threads(T)
        {
            Reader r(s, ev, PART, ranked ? N / of.size() : 0);
            auto& my = df[omp_get_thread_num()];
            my.assign(GKEYS, Total{});
            std::vector<u64> current(GKEYS);
            std::vector<u32> order;
            u16 weight[GZ];
            alignas(64) u64 active[GKEYS / 64] = {};
            Hist hist;
            std::vector<u8> bytes;
            struct alignas(64) Row {
                u64 words[GW];
            };
            std::vector<Row> rows(W);
            auto tile = [&](size_t k) {
                return rows[k].words;
            };
#pragma omp for schedule(dynamic, 1)
            for (u64 z = 0; z < nz; z++) {
                u32 base = 0, last = 0, block = 0;
                auto flush = [&] {
                    if (best) {
                        for (u32 b = 0; b < GKEYS; b += W) {
                            auto& h = hist[b / W];
                            const auto idx = _mm512_setr_epi64(0, 64, 128, 192, 256, 320, 384, 448);
                            auto z = _mm512_add_epi64(idx, _mm512_set1_epi64(block));
                            for (u32 i = 0; i < W; i += 8) {
                                const auto words = _mm512_loadu_si512(current.data() + b + i);
                                const auto mask = _mm512_test_epi64_mask(words, words);
                                if (mask) {
                                    _mm512_storeu_si512(current.data() + b + i, _mm512_setzero_si512());
                                    _mm512_mask_compressstoreu_epi64(h.words + h.size, mask, words);
                                    _mm_mask_compressstoreu_epi16(h.place + h.size, mask, _mm512_cvtepi64_epi16(z));
                                    h.size += __builtin_popcount(mask);
                                }
                                z = _mm512_add_epi64(z, _mm512_set1_epi64(512));
                            }
                        }

                    } else {
                        for (u32 i = 0; i < GKEYS / 64; i++) {
                            for (u64 x = active[i]; x; x &= x - 1) {
                                const u32 k = i * 64 + __builtin_ctzll(x);
                                auto& h = hist[k / W];
                                h.place[h.size] = (k % W) * GW + block;
                                h.words[h.size++] = current[k];
                                current[k] = 0;
                            }
                        }
                        memset(active, 0, sizeof(active));
                    }
                };
                if (fold)
                    intern(z, r, order, weight);
                const u32 nd = fold ? order.size() : first[z + 1] - first[z];
                for (u32 t = 0; t < nd; ++t) {
                    const u64 d = fold ? order[t] : first[z] + t;
                    if (ranked && slot[d] < base)
                        continue;
                    r.of<true>(d, [&](u32 i, const u32* keys, u32 m) {
                        last = i;
                        if ((base + i) / 64 != block) {
                            flush();
                            block = (base + i) / 64;
                        }
                        const u64 mask = 1ULL << ((base + i) % 64);
                        if (best) {
                            for (u32 j = 0; j < m; j++)
                                current[keys[j]] |= mask;
                        } else {
                            for (u32 j = 0; j < m; j++) {
                                const auto k = keys[j];
                                active[k / 64] |= 1ull << (k % 64);
                                current[k] |= mask;
                            }
                        }
                    });
                    base += last + 1;
                }
                flush();
                ZoneLists& o = zs[z];
                bytes.clear();
                for (u32 b = 0; b < hist.size(); ++b) {
                    auto& h = hist[b];
                    if (!h.size)
                        continue;
                    u64 touched_words[W] = {};
                    for (size_t i = 0; i < h.size; ++i) {
                        const u32 k = h.place[i] / GW, j = h.place[i] % GW;
                        tile(k)[j] = h.words[i];
                        touched_words[k] |= 1ULL << j;
                    }
                    for (u32 i = 0; i < W; i++)
                        if (touched_words[i]) {
                            const u32 k = b * W + i;
                            u32 count = 0;
                            for (u64 x = touched_words[i]; x; x &= x - 1)
                                count += __builtin_popcountll(tile(i)[__builtin_ctzll(x)]);
                            u16 docs[16];
                            if (count <= 16) {
                                u32 at = 0;
                                for (u64 x = touched_words[i]; x; x &= x - 1) {
                                    const u32 j = __builtin_ctzll(x);
                                    for (u64 y = tile(i)[j]; y; y &= y - 1)
                                        docs[at++] = j * 64 + __builtin_ctzll(y);
                                }
                            }
                            if (fold) {
                                u32 logical = 0;
                                for (u64 x = touched_words[i]; x; x &= x - 1) {
                                    const u32 j = __builtin_ctzll(x);
                                    for (u64 y = tile(i)[j]; y; y &= y - 1)
                                        logical += weight[j * 64 + __builtin_ctzll(y)];
                                }
                                my[k].parts += logical;
                            } else
                                my[k].parts += count;
                            my[k].zones++;
                            o.key.push_back(k);
                            const u32 at = bytes.size() / 2;
                            o.off.push_back(at | (u32)put_list(docs, count, bytes, tile(i)) << ZoneLists::FORM);
                            if (best || few_keys || count != 1)
                                my[k].bytes += bytes.size() - 2 * at;
                            for (u64 x = touched_words[i]; x; x &= x - 1)
                                tile(i)[__builtin_ctzll(x)] = 0;
                        }
                    h.size = 0;
                }
                o.off.push_back(bytes.size() / 2);
                o.key.shrink_to_fit();
                o.off.shrink_to_fit();
                o.d.assign(bytes.begin(), bytes.end());
            }
        }
    }

    // bytes of the directory of key k: the places of its lists in all zones (a key in most zones), or in those that
    // have one, with their numbers
    u64 dir_bytes(u32 k) const {
        const u32 z = K[k].zones;
        if (z == DENSE)
            return sizeof(GrPlaces) * GrPlaces::lines(nz);
        const u32 n = z & ~GrRanks::FLAG;
        return sizeof(GrPlaces) * GrPlaces::lines(n) +
               ((z & GrRanks::FLAG) ? GrRanks::bytes(nz) : Grams::Numbers::bytes(n, Grams::wide(nz)));
    }

    // where every key and every other part of the file starts
    void lay_out() {
        K.resize(GKEYS);
        std::vector<u32> nzk(GKEYS, 0);  // zones per key
        std::vector<u64> by(GKEYS, 0);   // bytes of its lists

        std::vector<u32> occ(GKEYS, 0);
#pragma omp parallel for num_threads(T) schedule(dynamic, 1)
        for (u32 start = 0; start < GKEYS; start += 1024) {
            const u32 stop = start + 1024;
            for (const auto& x : df)
                if (!x.empty()) {
                    for (u32 k = start; k < stop; k++) {
                        nzk[k] += x[k].zones;
                        by[k] += x[k].bytes;
                        occ[k] += x[k].parts;
                    }
                }
        }
        u64 at = sizeof(GrHeader);
        if (few_keys) {
            lines.resize(GrKeys::Line::LINES);
            u32 n = 0;
            for (u32 k = 0; k < GKEYS; k++) {
                GrKeys::Line& l = lines[k / GrKeys::Line::PER];
                const u32 i = k % GrKeys::Line::PER;
                if (!i)
                    l.before = n;
                l.has[i / 32] |= (u32)(nzk[k] > 0) << i % 32;
                n += nzk[k] > 0;
            }
            at += lines.size() * sizeof lines[0] + (n * sizeof(GrKey) + 63) / 64 * 64;
        } else
            at += GKEYS * sizeof(GrKey);
        at_first = at;
        at += (first.size() * 4 + 63) / 64 * 64;
        at_start = at;
        at += starts.size() * 8;
        for (u32 k = 0; k < GKEYS; k++) {
            u32 c = occ[k];
            const bool dense = (u64)nzk[k] * 3 > nz * 2;
            K[k] = {at, c, dense ? DENSE : nzk[k]};
            if (!best && !few_keys && c) {
                const u64 compact = sizeof(GrPlaces) * GrPlaces::lines(nzk[k]) + GrRanks::bytes(nz);
                if (compact < dir_bytes(k))
                    K[k].zones = nzk[k] | GrRanks::FLAG;
            }
            if (by[k] / 2 >> 32)
                throw std::runtime_error("grams: too many zones");
            if (!c)
                continue;
            at += dir_bytes(k) + (by[k] + 3) / 4 * 4;
        }
        if (!alias.empty())
            at = (at + 63) & ~63ULL;
        at_of = at;
        at += alias.size() * sizeof(GrAlias);
        at += best ? 16 + of.size() * sizeof(BestOf) : 0;
        at += slot.size() * sizeof(u16);
        bytes = at + 64;  // Grams::spread may read past the last list
    }

    // keys [a, b) as they are in the file: per key its directory, then its lists of all zones in order
    void key_range(u32 a, u32 b, std::vector<u8>& o) const {
        const u64 base = K[a].at, end = b < GKEYS ? K[b].at : at_of;
        o.assign(end - base, 0);
        if (end == base)
            return;
        std::vector<u32> n(b - a, 0),
            pos(b - a, 0);  // per key: its zones so far (dense: all zones), where their lists end
        // The next zone. A missing list has zero units and form zero.
        const auto list = [&](u32 k, u32 units, u32 form, u32 singleton = 0) {
            GrPlaces& l = ((GrPlaces*)&o[K[k].at - base])[n[k - a] / GrPlaces::PER];
            const u32 i = n[k - a]++ % GrPlaces::PER;
            if (!i)
                l.base = pos[k - a];
            const u32 field = form == Grams::INLINE ? singleton : pos[k - a] - l.base;
            l.at[i] = (u16)field | (u16)(form << GrPlaces::FORM);
            pos[k - a] += units;
            l.at[i + 1] = (u16)(pos[k - a] - l.base);
        };
        for (u64 z = 0; z < nz; z++) {
            const ZoneLists& x = zs[z];
            for (size_t i = std::lower_bound(x.key.begin(), x.key.end(), a) - x.key.begin();
                 i < x.key.size() && x.key[i] < b; i++) {
                const u32 k = x.key[i], j = k - a, from = x.off[i] & ZoneLists::AT,
                          units = (x.off[i + 1] & ZoneLists::AT) - from;
                u8* q = &o[K[k].at - base];
                if (K[k].zones == DENSE) {
                    while (n[j] < z)
                        list(k, 0, 0);
                } else {
                    u8* const numbers = q + sizeof(GrPlaces) * GrPlaces::lines(K[k].zones & ~GrRanks::FLAG);
                    if (K[k].zones & GrRanks::FLAG)
                        ((GrRanks*)numbers)[z / GrRanks::PER].set((u32)z, n[j]);
                    else if (Grams::wide(nz))
                        ((u32*)numbers)[n[j]] = (u32)z;
                    else
                        ((u16*)numbers)[n[j]] = (u16)z;
                }
                const u32 form = x.off[i] >> ZoneLists::FORM;
                if (!best && !few_keys && form == Grams::FEW && units == 1) {
                    u16 one;
                    memcpy(&one, &x.d[2 * (u64)from], 2);
                    list(k, 0, Grams::INLINE, one & 4095);
                } else {
                    memcpy(q + dir_bytes(k) + 2 * (u64)pos[j], &x.d[2 * (u64)from], 2 * units);
                    list(k, units, form);
                }
            }
        }
        for (u32 k = a; k < b; k++)
            while (K[k].df && K[k].zones == DENSE && n[k - a] < nz)
                list(k, 0, 0);
    }

    void write(const std::string& out) const {
        const FilePieces file(out, bytes);
        const auto put = [&](const void* p, u64 n, u64 o) {
            file.put(p, n, o);
        };
        const GrHeader h{ranked     ? GR_RANKED
                         : few_keys ? GR_FEW_KEYS
                                    : GR_MAGIC,
                         N,
                         nz,
                         bytes,
                         PART,
                         at_first,
                         at_start,
                         best || !alias.empty() ? at_of : 0};
        if (best) {
            const u64 x[2] = {s.h.ndocs, of.size()};
            put(x, 16, at_of);
            put(of.data(), of.size() * sizeof(BestOf), at_of + 16);
            if (ranked)
                put(slot.data(), slot.size() * sizeof(u16), at_of + 16 + of.size() * sizeof(BestOf));
        }
        if (!alias.empty())
            put(alias.data(), alias.size() * sizeof(GrAlias), at_of);
        put(first.data(), first.size() * 4, at_first);
        put(starts.data(), starts.size() * 8, at_start);
        put(&h, sizeof h, 0);
        if (few_keys) {
            std::vector<GrKey> k;
            for (auto& x : K)
                if (x.df)
                    k.push_back(x);
            put(lines.data(), lines.size() * sizeof lines[0], sizeof h);
            put(k.data(), k.size() * sizeof(GrKey), sizeof h + lines.size() * sizeof lines[0]);
        } else
            put(K.data(), GKEYS * sizeof(GrKey), sizeof h);
        // ranges of keys with about 8 MB each, written one by one
        std::vector<u32> cut{0};
        for (u32 k = 0; k < GKEYS; k++)
            if (K[k].at - K[cut.back()].at > (8u << 20))
                cut.push_back(k);
        cut.push_back(GKEYS);

#pragma omp parallel num_threads(T)
        {
            std::vector<u8> o;
#pragma omp for schedule(dynamic, 1)
            for (size_t c = 0; c < cut.size() - 1; c++) {
                key_range(cut[c], cut[c + 1], o);
                if (!o.empty())
                    put(o.data(), o.size(), K[cut[c]].at);
            }
        }
        file.close();
    }
};

int main(int argc, char** argv) {
    if (argc < 3)
        return 1;
    const std::string dir = argv[1];
    const int T = atoi(argv[2]);
    const Options opt;
    omp_set_num_threads(T);
    Shard s;
    s.open(dir, false);
    const bool best = argc > 3 && !strcmp(argv[3], "best"), check = argc > 3 && !strcmp(argv[argc - 1], "check");
    if (!best && s.h.n < opt.from) {
        unlink((dir + "/grams.bin").c_str());
        printf("no grams.bin, as the text is small\n");
        return 0;
    }
    GramsBuilder b(s, T, opt, best);
    if (best) {
        Cols c;
        c.open(dir, false, s.h.ndocs, true);
        b.ev = Best::events(c, b.of);
        if (b.ev.empty()) {
            printf("no scores\n");
            return 0;
        }
    }
    b.N = best ? b.ev.size() : s.h.ndocs;
    const char* name = best ? "/best.bin" : "/grams.bin";
    if (check) {
        Grams prior;
        prior.open(dir, false, b.N, name);
        if (!prior.h)
            return 1;
        b.PART = prior.h->part;
        b.ranked = prior.h->magic == GR_RANKED;
    } else if (best && !b.few_keys && opt.part == GR_FINE_BYTES && b.N / b.of.size() > GR_FINE_RANKS) {
        b.ranked = true;
        b.PART = 131072;
    }
    const double t0 = now();
    b.cut_zones();
    if (check)
        return b.check(dir, name) != 0;
    b.read_zones();
    const double t1 = now();
    b.lay_out();
    b.write(dir + name);
    printf("parts of %lu bytes, %lu zones, ", b.PART, b.nz);
    printf("grams %.2f GB, %.3fx, %.1f s (read %.1f)\n", b.bytes / 1e9, (double)b.bytes / s.h.n, now() - t0, t1 - t0);
}
