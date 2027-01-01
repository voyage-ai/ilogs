// ilogs_anchor SHARD THREADS K W
// Writes an.bin (anchors.hpp). Each K + W - 1 byte window selects one K-byte key by content. By default, take the
// 4-byte seed with the smallest tag and extend toward the center (see an_each). Every occurrence of a pattern
// with a complete window contains its anchor regardless of alignment.
// Strings whose positions differ by the same amounts share one list of them (anchors.hpp).
// Options: ILOGS_AN_LIM (1024): strings with more positions are only marked as too common. ILOGS_AN_BITS: 2^bits
// buckets (otherwise about 8 to 16 strings in each).
#include "builders.hpp"
#include <parallel/algorithm>
#include <unordered_map>
using namespace ilogs_search;

// n things of T, all 0 at first, in memory that the system gets back when they go
template <class T> struct Large {
    T* p = nullptr;
    u64 n = 0;
    Large() {}
    explicit Large(u64 n) { get(n); }
    void get(u64 many) {
        n = many;
        p = (T*)big_alloc(n * sizeof(T));
    }
    ~Large() { big_drop(p, n * sizeof(T)); }
    Large(const Large&) = delete;
    T& operator[](u64 i) { return p[i]; }
};

// The anchors by key, in parts by the highest bits of it. The text is read in chunks, each by one thread, which puts
// its anchors in the order of the parts; a part then takes its anchors from all chunks, and has them in the order of
// the text without sorting. Of a string that comes more than limit + 1 times in a chunk, only the first ones are taken
struct Parts {
    // At most 31 bucket and 8 fingerprint bits can enter the table.
    // The remaining 25 bits cover a 2^24-byte input chunk, including
    // the extra leading window and the K+W-2 trailing bytes.
    struct Record {
        u64 v;
        static constexpr u64 MASK = (1ULL << 25) - 1;
        static Record of(u64 key, u32 at) { return {(key & ~MASK) | at}; }
        u64 key() const { return v & ~MASK; }
        u32 at() const { return v & MASK; }
    };
    u64 chunk = 1 << 24, chunks;
    int bits = 0;  // 2^bits parts
    Memory memory;
    std::vector<const Record*> records;  // per chunk
    Large<u32> starts_;                  // per chunk, where each part starts
    std::vector<u64> before;             // per part, the anchors of those before it
    u64 all = 0;                         // also those that were not taken

    Parts(const Shard& s, uint32_t K, uint32_t W, u64 limit, int threads) {
        const u64 windows = s.text.end() - K - W + 2;  // windows start at 0 .. windows - 1
        while (chunk > 1 << 20 && windows / chunk < 4 * (u64)threads)
            chunk /= 2;
        chunks = (windows + chunk - 1) / chunk;
        while (bits < 16 && (2 * windows / (W + 1)) >> bits > 1 << 17)
            bits++;
        records.resize(chunks);
        starts_.get(chunks * (count() + 1));
        const int few = std::min(bits, 8), more = bits - few;  // first by few bits: 2^bits places at once are slow
#pragma omp parallel num_threads(threads) reduction(+ : all)
        {
            std::string t;
            std::vector<u32> start(count() + 1);
            std::unordered_map<u64, u32> times;
            Memory::Part part_of(memory);
            // first by few bits, as many places at once are slow. Each has room for all anchors of a chunk: addresses,
            // of which only what is used takes memory
            const u64 room = chunk * sizeof(Record), rooms = room << few;
            Record* const found = (Record*)mmap(nullptr, rooms, PROT_READ | PROT_WRITE,
                                                MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (found == MAP_FAILED)
                throw std::runtime_error("anchors: no memory");
            const u64 mask = (1ULL << more) - 1;
#pragma omp for schedule(dynamic, 1)
            for (u64 c = 0; c < chunks; c++) {
                // from one window earlier: its anchor, the first, belongs to the chunk before and is left out here
                const u64 a = c * chunk, e = std::min(windows, a + chunk), a0 = a ? a - 1 : 0;
                const u64 len = e - a0 + K + W - 2;
                const u8* ptr = nullptr;
                if (!s.text.z) {
                    const auto& starts = s.text.base;
                    auto upper = std::upper_bound(starts.begin(), starts.end(), a0);
                    if (upper != starts.end() && a0 + len <= *upper)
                        ptr = s.text.addr(a0);
                }
                if (!ptr) {
                    t.clear();
                    s.text.copy(a0, len, t);
                    ptr = (const u8*)t.data();
                }
                u32 n[256] = {};
                bool skip = a > 0;
                an_each(ptr, len, K, W, [&](u64 x, u64 hash) {
                    const u64 key = an_key(hash), g = part(key) >> more;
                    found[g * chunk + n[g]] = Record::of(key, (u32)x);
                    n[g] += !skip;
                    skip = false;
                });
                u64 most = 0;
                for (u64 g = 0; g < 1ULL << few; g++)
                    most += n[g];
                all += most;
                Record* o = (Record*)part_of.get(most * sizeof(Record));
                records[c] = o;
                u32 before = 0;
                for (u64 g = 0; g < 1ULL << few; g++) {
                    Record* const r = found + g * chunk;
                    u32 at[(1 << 8) + 1] = {};  // first: where each part starts, one place further
                    for (u32 i = 0; i < n[g]; i++)
                        at[(part(r[i].key()) & mask) + 1]++;
                    if (*std::max_element(at, at + mask + 2) > limit + 1) {
                        times.clear();
                        u32 had[(1 << 8) + 1], k = 0;
                        std::copy(at, at + mask + 2, had);
                        for (u32 i = 0; i < n[g]; i++) {
                            const u64 p = (part(r[i].key()) & mask) + 1;
                            if (had[p] > limit + 1 && ++times[r[i].key()] > limit + 1)
                                at[p]--;
                            else
                                r[k++] = r[i];
                        }
                        n[g] = k;
                    }
                    for (u64 p = 0; p <= mask; p++) {
                        at[p + 1] += at[p];
                        start[(g << more) + p] = before + at[p];
                    }
                    for (u32 i = 0; i < n[g]; i++)
                        o[at[part(r[i].key()) & mask]++] = r[i];
                    o += n[g];
                    before += n[g];
                }
                start[count()] = before;
                std::copy(start.begin(), start.end(), &starts_[c * start.size()]);
            }
            munmap(found, rooms);
        }
        before.assign(count() + 1, 0);
#pragma omp parallel for num_threads(threads)
        for (u64 p = 0; p < count(); p++)
            for (u64 c = 0; c < chunks; c++)
                before[p + 1] += starts(c)[p + 1] - starts(c)[p];
        for (u64 p = 0; p < count(); p++)
            before[p + 1] += before[p];
    }
    const u32* starts(u64 c) const { return starts_.p + c * (count() + 1); }
    u64 part(u64 key) const { return bits ? key >> (64 - bits) : 0; }
    u64 count() const { return 1ULL << bits; }
    // f(key, position) for the anchors of part p, in the order of the text
    template <class F> void each(u64 p, F f) const {
        for (u64 c = 0; c < chunks; c++) {
            if (c + 8 < chunks) {
                __builtin_prefetch(starts(c + 8) + p);
                __builtin_prefetch(records[c + 4] + starts(c + 4)[p]);
            }
            const u64 a0 = c ? c * chunk - 1 : 0;
            const Record* const r = records[c];
            for (u32 i = starts(c)[p], e = starts(c)[p + 1]; i < e; i++)
                f(r[i].key(), a0 + r[i].at());
        }
    }
};

// what stays of a part: its strings in order, each with its number of positions, at most limit + 1, and the positions;
// of a string with more than limit only the first
struct Kept {
    struct __attribute__((packed)) String {
        u64 key;
        u32 n;
    };
    String* strings;
    u64 n = 0, entries = 0;  // strings, positions counted
    u64* pos;

    static u64 stored(u64 n, u64 limit) { return n > limit ? 1 : n; }
    void take(const Parts& parts, u64 p, u64 limit, u64* to, Memory::Part& memory) {
        struct Anchor {
            u64 key, pos;
        };
        thread_local Items<Anchor> v;
        thread_local std::vector<String> o;
        pos = to;
        const u64 all = parts.before[p + 1] - parts.before[p];
        // by the next bits of the key into groups of few keys, then each group
        int g = 1;
        while (g < 15 && all >> g > 8)
            g++;
        const auto group = [&](u64 key) {
            return key << parts.bits >> (64 - g);
        };
        std::vector<u32> at((1ULL << g) + 1, 0);
        parts.each(p, [&](u64 key, u64) { at[group(key) + 1]++; });
        for (size_t i = 1; i < at.size(); i++)
            at[i] += at[i - 1];
        v.resize(all);
        parts.each(p, [&](u64 key, u64 x) { v[at[group(key)]++] = {key, x}; });  // at: now the end of each group
        o.clear();
        for (size_t i = 0, a = 0; i + 1 < at.size(); a = at[i++]) {
            const size_t e = at[i];
            if (e - a <= 32) {
                for (size_t j = a + 1; j < e; j++)
                    if (v[j].key < v[j - 1].key) {
                        const Anchor x = v[j];
                        size_t k = j;
                        for (; k > a && x.key < v[k - 1].key; k--)
                            v[k] = v[k - 1];
                        v[k] = x;
                    }
            } else
                std::stable_sort(v.begin() + a, v.begin() + e,
                                 [](const Anchor& x, const Anchor& y) { return x.key < y.key; });
            for (size_t j = a; j < e;) {
                size_t k = j;
                while (k < e && v[k].key == v[j].key)
                    k++;
                const size_t m = std::min<size_t>(k - j, limit + 1);
                o.push_back({v[j].key, (u32)m});
                entries += m;
                for (size_t x = j; x < j + stored(m, limit); x++)
                    *to++ = v[x].pos;
                j = k;
            }
        }
        n = o.size();
        strings = (String*)memory.get(n * sizeof(String));
        std::copy(o.begin(), o.end(), strings);
    }
    // Tally final (bucket, fingerprint) directly. Each part has its own
    // contiguous range of final keys, normally about half a million.
    // Enumerating occupied bits emits keys in the same order as sorting.
    // The second pass keeps text order, including fingerprint collisions.
    void direct(const Parts& parts, u64 p, u64 limit, u64* to, Memory::Part& memory, u32 b) {
        // parts.bits <= 16, while b + FP_BITS >= 16. Even the
        // smallest forced directory keeps every key in just one part.
        const u32 use = b + Anchors::FP_BITS - parts.bits;
        const u64 len = parts.before[p + 1] - parts.before[p];
        if (use > 21 || len >= 0x7fffffffULL) {
            take(parts, p, limit, to, memory);
            join(64 - b - Anchors::FP_BITS, limit);
            entries = 0;
            for (u64 i = 0; i < n; i++)
                entries += strings[i].n;
            return;
        }
        const u32 cap = 1u << use, mask = cap - 1;
        const u32 drop = 64 - b - Anchors::FP_BITS;
        static thread_local std::vector<u32> cursors;
        static thread_local std::vector<u16> present;
        cursors.resize(std::max<u32>(16, cap), 0);
        present.resize((cap + 15) / 16);
        parts.each(p, [&](u64 key, u64) {
            const u32 x = (key >> drop) & mask;
            cursors[x]++;
        });
        for (u32 i = 0; i < cap; i += 16) {
            const u32 mask = _mm512_cmpneq_epu32_mask(_mm512_loadu_si512(&cursors[i]), _mm512_setzero_si512());
            present[i / 16] = mask;
            n += __builtin_popcount(mask);
        }
        strings = (String*)memory.get(n * sizeof(String));
        pos = to;
        // For a capped key retain just its first position. This high
        // bit marks its cursor until the first visit, then ~0 skips it.
        static constexpr u32 LARGE = 1U << 31;
        u32 length = 0;
        u64 next = 0;
        for (u64 j = 0; j < present.size(); j++) {
            for (u64 v = present[j]; v; v &= v - 1) {
                const u32 x = 16 * j + __builtin_ctzll(v);
                const u32 m = std::min<u64>(cursors[x], limit + 1);
                strings[next++] = {(p << use) | x, m};
                entries += m;
                cursors[x] = length | (m > limit ? LARGE : 0);
                length += stored(m, limit);
            }
        }
        parts.each(p, [&](u64 key, u64 at) {
            u32& k = cursors[(key >> drop) & mask];
            if (k < LARGE)
                to[k++] = at;
            else if (k != ~0u) {
                to[k & ~LARGE] = at;
                k = ~0u;
            }
        });
        for (u64 i = 0; i < n; i++)
            cursors[strings[i].key & mask] = 0;
    }
    // keys that agree above the lowest `cut` bits become one string, whose positions are sorted again; key: without
    // those bits
    void join(int cut, u64 limit) {
        const u64* from = pos;
        u64* to = pos;
        size_t m = 0;
        for (size_t i = 0, j; i < n; i = j) {
            const u64 key = strings[i].key >> cut;
            u64 sum = 0, first = ~0ULL;
            u64* const a = to;
            for (j = i; j < n && strings[j].key >> cut == key; j++) {
                const u64 k = stored(strings[j].n, limit);
                sum += strings[j].n;
                first = std::min(first, *from);
                std::copy(from, from + k, to);
                from += k;
                to += k;
            }
            if (sum > limit) {
                *a = first;
                to = a + 1;
            } else if (j > i + 1)
                std::sort(a, to);
            strings[m++] = {key, (u32)std::min(sum, limit + 1)};
        }
        n = m;
    }
};

int main(int argc, char** argv) {
    if (argc < 5)
        return 1;
    const std::string dir = argv[1];
    const int threads = atoi(argv[2]);
    const uint32_t K = atoi(argv[3]), W = atoi(argv[4]);
    const u64 limit = option("ILOGS_AN_LIM", 1024);
    if (K < 8 || K > 32 || W < 2 || W > 512 || limit > AN_MOST) {
        fprintf(stderr, "K 8 to 32, W 2 to 512, ILOGS_AN_LIM at most 65534\n");
        return 1;
    }
    omp_set_num_threads(threads);
    unlink((dir + "/an.bin").c_str());
    Shard s;
    s.open(dir, false);
    const double t0 = now();
    if (s.text.end() < K + W)
        return 0;  // a text too short for one window has no anchors: no an.bin, which a search does without
    in_memory({s.text.parts.begin(), s.text.parts.end()}, threads);

    std::unique_ptr<Parts> parts(new Parts(s, K, W, limit, threads));
    const double t1 = now();
    const u64 P = parts->count(), all = parts->all;
    // Only the bucket count depends on the number of distinct
    // keys before merging tags. Estimate it on a fixed subset of hash partitions. Every
    // position still participates in direct() or its fallback.
    const u64 sample = std::min<u64>(16, P);
    u64 distinct = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : distinct)
    for (u64 i = 0; i < sample; i++) {
        const u64 p = i * P / sample + (P / sample) / 2;
        std::vector<u64> keys;
        keys.reserve(parts->before[p + 1] - parts->before[p]);
        parts->each(p, [&](u64 key, u64) { keys.push_back(key); });
        std::sort(keys.begin(), keys.end());
        distinct += std::unique(keys.begin(), keys.end()) - keys.begin();
    }
    uint32_t b = 8;
    while ((1ULL << b) * 16 < distinct * (P / sample) && b < 31)
        b++;
    b = (u32)std::min<u64>(31, std::max<u64>(8, option("ILOGS_AN_BITS", b)));
    constexpr int FP = Anchors::FP_BITS;
    std::vector<Kept> kept(P);
    Memory memory;
    Large<u64> pos(parts->before[P]);  // those of a part from as many as all parts before it have
    u64 m = 0, keys = 0;
#pragma omp parallel reduction(+ : m, keys)
    {
        Memory::Part mine(memory);
#pragma omp for schedule(dynamic, 1)
        for (u64 p = 0; p < P; p++) {
            kept[p].direct(*parts, p, limit, &pos[parts->before[p]], mine, b);
            m += kept[p].entries;
            keys += kept[p].n;
        }
    }
    const int part_bits = parts->bits;
    parts.reset();
    text_read(s);      // (and half the memory is free again)
    if (keys >> 32) {  // the buckets count strings in 32 bits; their positions may be more
        fprintf(stderr, "over 2^32 different strings of %u bytes: too much text for one segment, split the logs\n", K);
        return 1;
    }

    // per part of the table: its first string with several positions, string with one, and list
    struct First {
        u64 multi = 0, single = 0, list = 0, pairs = 0;
    };
    // Pairs with a step below 2^24 need no count or list reference.
    const auto brief = [&](const u64* p, u64 n) {
        return n == 2 && limit >= 2 && p[1] - p[0] < (1ULL << 24);
    };
    std::vector<First> first(P + 1);
#pragma omp parallel for schedule(dynamic, 1)
    for (u64 t = 0; t < P; t++) {
        First& f = first[t + 1];
        const u64* at = kept[t].pos;
        for (u64 i = 0; i < kept[t].n; i++) {
            const u32 n = kept[t].strings[i].n;
            (n > 1 ? f.multi : f.single)++;
            f.list += n > 2 && n <= limit;
            f.pairs += brief(at, n);
            at += Kept::stored(n, limit);
        }
    }
    for (u64 t = 0; t < P; t++) {
        First &f = first[t + 1], &e = first[t];
        f = {f.multi + e.multi, f.single + e.single, f.list + e.list, f.pairs + e.pairs};
    }
    AnHeader h;
    h.multi = first[P].multi;
    h.single = first[P].single;
    Large<AnBucket> buckets((1ULL << b) + 1);
    struct List {
        u64 hash;
        u64 at : 48, n : 16;  // its positions
    };
    Large<List> lists(first[P].list);
    std::vector<u64> from(P + 1, 0);  // the bucket after that of the last string before each part
    for (u64 t = 0; t < P; t++)
        from[t + 1] = kept[t].n ? (kept[t].strings[kept[t].n - 1].key >> FP) + 1 : from[t];
#pragma omp parallel for schedule(dynamic, 1)
    for (u64 t = 0; t < P; t++) {
        First f = first[t];
        u64 x = from[t];
        const u64* p = kept[t].pos;
        for (u64 i = 0; i < kept[t].n; i++) {
            const Kept::String k = kept[t].strings[i];
            for (; x <= k.key >> FP; x++)
                buckets[x] = {(u32)f.multi, (u32)f.single, (u32)f.pairs};
            (k.n > 1 ? f.multi : f.single)++;
            f.pairs += brief(p, k.n);
            if (k.n > 2 && k.n <= limit) {
                u64 hh = k.n * 0x9E3779B97F4A7C15ULL;
                for (u64 j = 1; j < k.n; j++) {
                    const unsigned __int128 z =
                        (unsigned __int128)(hh ^ 0xD6E8FEB86659FD93ULL) * ((p[j] - p[0]) ^ 0xC2B2AE3D27D4EB4FULL);
                    hh = (u64)z ^ (u64)(z >> 64);
                }
                lists[f.list++] = {hh, (u64)(p - pos.p), k.n};
            }
            p += Kept::stored(k.n, limit);
        }
    }
    for (u64 x = from[P]; x <= 1ULL << b; x++)
        buckets[x] = {(u32)h.multi, (u32)h.single, (u32)first[P].pairs};
    const u64 nl = lists.n;
    const auto same = [&](const List& g, const List& f) {  // the positions of two strings differ by the same amounts
        if (g.n != f.n)
            return false;
        const u64 *x = &pos[g.at], *y = &pos[f.at];
        for (u64 i = 1; i < g.n; i++)
            if (x[i] - x[0] != y[i] - y[0])
                return false;
        return true;
    };
    __gnu_parallel::sort(lists.p, lists.p + nl,
                         [](const List& x, const List& y) { return x.hash != y.hash ? x.hash < y.hash : x.at < y.at; });
    // a list is written for the first string of each hash, and for those that differ from it in spite of the hash; then
    // place[i]: where the list of lists[i] starts
    Large<u64> place(nl);
    const u64 LP = std::max<u64>(1, std::min<u64>(nl >> 12, 4096));
    std::vector<u64> lpart(LP + 1, nl), lbase(LP + 1, 0);
    for (u64 t = 0; t < LP; t++) {
        u64 i = nl / LP * t;
        while (i && i < nl && lists[i].hash == lists[i - 1].hash)
            i++;
        lpart[t] = i;
    }
    const u64 OWN = 1ULL << 63;
#pragma omp parallel for schedule(dynamic, 1)
    for (u64 t = 0; t < LP; t++) {
        u64 u = 0, head = 0, head_at = 0;
        for (u64 i = lpart[t]; i < lpart[t + 1]; i++) {
            const bool start = i == lpart[t] || lists[i].hash != lists[i - 1].hash;
            if (start || !same(lists[i], lists[head])) {
                if (start) {
                    head = i;
                    head_at = u;
                }
                place[i] = u | OWN;
                u += Anchors::Run::bytes(&pos[lists[i].at], lists[i].n);
            } else
                place[i] = head_at;
        }
        lbase[t + 1] = u;
    }
    for (u64 t = 0; t < LP; t++)
        lbase[t + 1] += lbase[t];
    h.units = lbase[LP];
    if (h.units >= AN_M36 || s.text.end() > AN_M36) {
        fprintf(stderr, "text or lists over 2^36\n");
        return 1;
    }
    h.k = K;
    h.w = W;
    h.b = b;
    h.nent = m;
    h.lim = limit;
    h.all = all;
    // Prefix-scan independent ranges of buckets. A grouped directory
    // uses eight counts in each word. A wide directory covers any
    // deliberately underprovisioned table as well.
    constexpr u64 G = AnGroup::COUNT;
    const u64 bound = 1ULL << b, ng = bound / G;
    const u64 blocks = std::min<u64>(ng, threads * 16);
    Large<AnGroup> group(ng);
    std::vector<u64> prefix(blocks + 1, 0);
    bool narrow = true;
#pragma omp parallel for schedule(static) reduction(&& : narrow)
    for (u64 j = 0; j < blocks; j++) {
        u64 pos = 0;
        for (u64 i = ng * j / blocks; i < ng * (j + 1) / blocks; i++) {
            const AnBucket* base = &buckets[G * i];
            AnGroup out{pos, 0, 0};
            narrow &= (base[G].multi - base[0].multi <= 255 && base[G].single - base[0].single <= 255);
            for (u32 l = 0; l < G; l++) {
                const u32 nm = base[l + 1].multi - base[l].multi;
                const u32 ns = base[l + 1].single - base[l].single;
                const u32 np = base[l + 1].pairs - base[l].pairs;
                narrow &= nm <= 31 && ns <= 63;
                pos += Anchors::place(nm, ns, np);
                out.multi |= (u64)(nm | ((np & 7) << 5)) << (8 * l);
                out.single |= (u64)(ns | ((np & 24) << 3)) << (8 * l);
            }
            group[i] = out;
        }
        prefix[j + 1] = pos;
    }
    for (u64 j = 0; j < blocks; j++)
        prefix[j + 1] += prefix[j];
    std::vector<AnWide> wide;
    if (!narrow) {
        h.magic = AN_MAGIC_WIDE;
        wide.resize(bound);
    }
#pragma omp parallel for schedule(static)
    for (u64 j = 0; j < blocks; j++) {
        u64 pos = prefix[j];
        for (u64 i = ng * j / blocks; i < ng * (j + 1) / blocks; i++) {
            if (narrow) {
                group[i].base += prefix[j];
                continue;
            }
            for (u64 x = G * i; x < G * (i + 1); x++) {
                const u32 nm = buckets[x + 1].multi - buckets[x].multi, ns = buckets[x + 1].single - buckets[x].single;
                const u32 np = buckets[x + 1].pairs - buckets[x].pairs;
                wide[x] = {pos, (u16)nm, (u16)ns, (u16)np, 0};
                pos += Anchors::place(nm, ns, np);
            }
        }
    }
    const auto start = [&](u64 i) {
        if (i == bound)
            return prefix.back();
        return narrow ? group[i / G].offset((i % G) * 8) : wide[i].offset;
    };
    const u64 indexed = prefix.back();
    const u64 directory = narrow ? ng * sizeof(AnGroup) : bound * sizeof(AnWide);
    const u64 table_at = sizeof h + directory, pool_at = table_at + ((indexed + 7) & ~7ULL),
              bytes = pool_at + h.units + 8;
    const FilePieces file(dir + "/an.bin", bytes);
    file.put(&h, sizeof h, 0);
    if (narrow)
        file.put(group.p, directory, sizeof h);
    else
        file.put(wide.data(), directory, sizeof h);
#pragma omp parallel
    {
        std::string o;
#pragma omp for schedule(dynamic, 1)
        for (u64 t = 0; t < LP; t++) {
            o.clear();
            for (u64 i = lpart[t]; i < lpart[t + 1]; i++) {
                u64* const x = &pos[lists[i].at];
                if (place[i] & OWN)
                    Anchors::Run::put(x, lists[i].n, o);
                x[1] = (place[i] & ~OWN) + lbase[t];  // for the table, which needs no more of it than this
            }
            file.put(o.data(), o.size(), pool_at + lbase[t]);
        }
        // the table in runs of parts that share no bucket
        const u64 run = std::min(P, std::max<u64>(16, 1ULL << std::max(0, part_bits - (int)b)));
#pragma omp for schedule(dynamic, 1)
        for (u64 r = 0; r < P; r += run) {
            const u64 first_byte = start(from[r]);
            o.assign(start(from[r + run]) - first_byte, 0);
            for (u64 t = r; t < r + run; t++) {
                u64 multi = first[t].multi - first[t].pairs, single = first[t].single, pairs = first[t].pairs;
                const u64* p = kept[t].pos;
                for (u64 i = 0; i < kept[t].n; i++) {
                    const u64 n = kept[t].strings[i].n, key = kept[t].strings[i].key, bucket = key >> FP, p0 = *p;
                    const AnBucket a = buckets[bucket], e = buckets[bucket + 1];
                    const u64 nm = e.multi - a.multi, nb = nm + e.single - a.single;
                    const u64 np = e.pairs - a.pairs;
                    const bool short_step = brief(p, n);
                    const u64 slot = n == 1       ? nm + single++ - a.single
                                     : short_step ? pairs++ - a.pairs
                                                  : np + multi++ - a.multi + a.pairs;
                    char* q = &o[start(bucket) - first_byte];
                    q[slot] = (char)key;
                    q[nb + slot / 2] |= (char)((p0 >> 32) << (4 * (slot % 2)));
                    char* data = q + nb + (nb + 1) / 2;
                    memcpy(data + 4 * slot, &p0, 4);
                    char* payload = data + 4 * nb;
                    if (short_step) {
                        const u64 gap = p[1] - p[0];
                        memcpy(payload + 3 * slot, &gap, 3);
                    } else if (n != 1) {
                        const u64 w =
                            n > limit ? 0 : ((n == 2 ? p[1] - p[0] : p[1]) | ((u64)Anchors::count_code(n) << 36));
                        memcpy(payload + 5 * slot - 2 * np, &w, 5);
                    }
                    p += Kept::stored(n, limit);
                }
            }
            file.put(o.data(), o.size(), table_at + first_byte);
        }
    }
    file.close();
    printf(
        "{\"k\": %u, \"w\": %u, \"anchors\": %llu, \"entries\": %llu, \"strings\": %llu, \"several\": %llu, \"lists\": %llu, "
        "\"list_units\": %llu, \"bytes\": %llu, \"select_s\": %.1f, \"seconds\": %.1f}\n",
        K, W, (unsigned long long)all, (unsigned long long)m, (unsigned long long)(h.multi + h.single),
        (unsigned long long)h.multi, (unsigned long long)nl, (unsigned long long)h.units, (unsigned long long)bytes,
        t1 - t0, now() - t0);
}
