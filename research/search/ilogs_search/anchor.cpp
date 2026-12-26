// ilogs_anchor SHARD THREADS K W
// Writes an.bin (anchors.hpp): positions chosen by content. In every window of W consecutive K-byte strings the one
// with the smallest hash (the leftmost on ties) is an anchor (a minimizer); its position is stored under its content. A
// pattern of at least K + W - 1 bytes contains a whole window, whose anchor is stored for every occurrence of the
// pattern: one lookup finds them all, whatever the alignment. About 2 / (W + 1) of all positions.
// Strings whose positions differ by the same amounts share one list of them (anchors.hpp).
// Options: ILOGS_AN_LIM (1024): strings with more positions are only marked as too common. ILOGS_AN_BITS: 2^bits
// buckets (otherwise about 8 to 16 strings in each).
#include "builders.hpp"
#include <parallel/algorithm>
using namespace ilogs_search;

// n things of T, all 0 at first, in memory that the system gets back when they go
template <class T> struct Large {
    T* p = nullptr;
    u64 n = 0;
    Large() {}
    explicit Large(u64 n) : p((T*)big_alloc(n * sizeof(T))), n(n) {}
    Large(Large&& o) : p(o.p), n(o.n) { o.p = nullptr; }
    ~Large() { free(); }
    void free() {
        big_drop(p, n * sizeof(T));
        p = nullptr;
    }
    Large(const Large&) = delete;
    T& operator[](u64 i) { return p[i]; }
};

// The anchors by key, in parts by the highest bits of it. The text is read in chunks, each by one thread, which puts
// its anchors in the order of the parts; a part then takes its anchors from all chunks, and has them in the order of
// the text without sorting
struct Parts {
    struct __attribute__((packed)) Record {
        u64 key;
        u32 at;  // from the start of the chunk
    };
    u64 chunk = 1 << 24, chunks, all = 0;
    int bits = 0;                        // 2^bits parts
    std::vector<Large<Record>> records;  // per chunk
    std::vector<std::vector<u32>> ends;  // per chunk, where each part ends

    Parts(const Shard& s, uint32_t K, uint32_t W, int threads) {
        const u64 windows = s.text.end() - K - W + 2;  // windows start at 0 .. windows - 1
        while (chunk > 1 << 20 && windows / chunk < 4 * (u64)threads)
            chunk /= 2;
        chunks = (windows + chunk - 1) / chunk;
        while (bits < 16 && (2 * windows / (W + 1)) >> bits > 1 << 17)
            bits++;
        records.resize(chunks);
        ends.resize(chunks);
#pragma omp parallel num_threads(threads) reduction(+ : all)
        {
            std::string t;
            std::vector<Record> found;
#pragma omp for schedule(dynamic, 1)
            for (u64 c = 0; c < chunks; c++) {
                // from one window earlier: its anchor, the first, belongs to the chunk before and is left out here
                const u64 a = c * chunk, e = std::min(windows, a + chunk), a0 = a ? a - 1 : 0;
                t.clear();
                s.text.copy(a0, e - a0 + K + W - 2, t);
                found.clear();
                an_each((const u8*)t.data(), t.size(), K, W,
                        [&](u64 x, u64 hash) { found.push_back({an_key(hash), (u32)x}); });
                const size_t skip = a > 0;
                auto& end = ends[c];
                end.assign((1ULL << bits) + 1, 0);  // first: where each part starts, one place further
                for (size_t i = skip; i < found.size(); i++)
                    end[part(found[i].key) + 1]++;
                for (size_t p = 1; p < end.size(); p++)
                    end[p] += end[p - 1];
                Large<Record> o(found.size() - skip);
                for (size_t i = skip; i < found.size(); i++)
                    o[end[part(found[i].key)]++] = found[i];
                all += o.n;
                std::swap(o.p, records[c].p);
                records[c].n = o.n;
            }
        }
    }
    u64 part(u64 key) const { return bits ? key >> (64 - bits) : 0; }
    u64 count() const { return 1ULL << bits; }
    // f(key, position) for the anchors of part p, in the order of the text
    template <class F> void each(u64 p, F f) {
        for (u64 c = 0; c < chunks; c++) {
            const u64 a0 = c ? c * chunk - 1 : 0;
            for (u32 i = p ? ends[c][p - 1] : 0; i < ends[c][p]; i++)
                f(records[c][i].key, a0 + records[c][i].at);
        }
    }
};

// what stays of a part: its keys in order with the number of positions of each, at most limit + 1, and the positions
struct Kept {
    struct Key {
        u64 key;
        u32 n;
    };
    std::vector<Key> keys;
    std::vector<u64> pos;

    struct Anchor {
        u64 key, pos;
    };
    void take(Parts& parts, u64 p, u64 limit) {
        thread_local std::vector<Anchor> in, v;
        in.clear();
        parts.each(p, [&](u64 key, u64 pos) { in.push_back({key, pos}); });
        // by the next bits of the key into groups of few keys, then each group
        int g = 1;
        while (g < 15 && in.size() >> g > 8)
            g++;
        const auto group = [&](u64 key) {
            return key << parts.bits >> (64 - g);
        };
        std::vector<u32> at((1ULL << g) + 1, 0);
        for (auto& x : in)
            at[group(x.key) + 1]++;
        for (size_t i = 1; i < at.size(); i++)
            at[i] += at[i - 1];
        v.resize(in.size());
        for (auto& x : in)
            v[at[group(x.key)]++] = x;  // at: now the end of each group
        pos.reserve(in.size());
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
                const size_t n = std::min<size_t>(k - j, limit + 1);
                keys.push_back({v[j].key, (u32)n});
                for (size_t x = j; x < j + n; x++)
                    pos.push_back(v[x].pos);
                j = k;
            }
        }
        pos.shrink_to_fit();
    }
    // keys that agree above the lowest `cut` bits become one string, whose positions are sorted again
    void join(int cut) {
        size_t m = 0;
        for (size_t i = 0, at = 0, from = 0; i < keys.size(); at += keys[i++].n) {
            if (m && keys[m - 1].key >> cut == keys[i].key >> cut) {
                keys[m - 1].n += keys[i].n;
                std::sort(pos.begin() + from, pos.begin() + at + keys[i].n);
            } else {
                from = at;
                keys[m++] = keys[i];
            }
        }
        keys.resize(m);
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

    std::vector<Kept> kept;
    u64 all, m = 0, keys = 0;
    double t1;
    {
        Parts parts(s, K, W, threads);
        all = parts.all;
        t1 = now();
        kept.resize(parts.count());
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : m, keys)
        for (u64 p = 0; p < kept.size(); p++) {
            kept[p].take(parts, p, limit);
            m += kept[p].pos.size();
            keys += kept[p].keys.size();
        }
#pragma omp parallel for schedule(dynamic, 1)
        for (u64 c = 0; c < parts.chunks; c++)
            parts.records[c].free();
    }
    if (m >> 32) {
        fprintf(stderr, "over 2^32 anchors\n");
        return 1;
    }

    // buckets by the highest b bits of the key (about 8 to 16 strings each); the next 16 bits are stored as the
    // fingerprint. A string is all anchors with the same bucket and fingerprint
    uint32_t b = 8;
    while ((1ULL << b) * 16 < keys && b < 31)
        b++;
    b = (uint32_t)std::min<u64>(31, std::max<u64>(8, option("ILOGS_AN_BITS", b)));
    // per part of the table: its first string, position, string with several positions, string with one, and list
    struct First {
        u64 string = 0, pos = 0, multi = 0, single = 0, list = 0;
    };
    const u64 P = kept.size();
    std::vector<First> first(P + 1);
#pragma omp parallel for schedule(dynamic, 1)
    for (u64 t = 0; t < P; t++) {
        kept[t].join(48 - b);
        First& f = first[t + 1];
        f.string = kept[t].keys.size();
        f.pos = kept[t].pos.size();
        for (auto& x : kept[t].keys) {
            (x.n > 1 ? f.multi : f.single)++;
            f.list += x.n > 2 && x.n <= limit;
        }
    }
    for (u64 t = 0; t < P; t++) {
        First &f = first[t + 1], &e = first[t];
        f = {f.string + e.string, f.pos + e.pos, f.multi + e.multi, f.single + e.single, f.list + e.list};
    }
    const u64 strings = first[P].string;
    AnHeader h;
    h.multi = first[P].multi;
    h.single = first[P].single;
    // the positions of all strings, where those of each string start, its key, and the strings with a list
    Large<u64> pos(m), at(strings + 1), name(strings);
    std::vector<AnBucket> buckets((1ULL << b) + 1);
    struct List {
        u64 hash;
        u64 string;
    };
    std::vector<List> lists(first[P].list);
    at[strings] = m;
    std::vector<u64> from(P + 1, 0);  // the bucket after that of the last string before each part
    for (u64 t = 0; t < P; t++)
        from[t + 1] = kept[t].keys.empty() ? from[t] : (kept[t].keys.back().key >> (64 - b)) + 1;
#pragma omp parallel for schedule(dynamic, 1)
    for (u64 t = 0; t < P; t++) {
        First f = first[t];
        u64 x = from[t];
        memcpy(&pos[f.pos], kept[t].pos.data(), kept[t].pos.size() * 8);
        std::vector<u64>().swap(kept[t].pos);
        for (auto& k : kept[t].keys) {
            for (; x <= k.key >> (64 - b); x++)
                buckets[x] = {(u32)f.multi, (u32)f.single};
            at[f.string] = f.pos;
            name[f.string] = k.key >> (48 - b);
            (k.n > 1 ? f.multi : f.single)++;
            if (k.n > 2 && k.n <= limit)
                lists[f.list++] = {0, f.string};
            f.pos += k.n;
            f.string++;
        }
        std::vector<Kept::Key>().swap(kept[t].keys);
    }
    for (u64 x = from[P]; x <= 1ULL << b; x++)
        buckets[x] = {(u32)h.multi, (u32)h.single};
    const u64 nl = lists.size();
    const auto same = [&](u64 g, u64 f) {  // the positions of two strings differ by the same amounts
        const u64 n = at[g + 1] - at[g];
        if (n != at[f + 1] - at[f])
            return false;
        const u64 *x = &pos[at[g]], *y = &pos[at[f]];
        for (u64 i = 1; i < n; i++)
            if (x[i] - x[0] != y[i] - y[0])
                return false;
        return true;
    };
#pragma omp parallel for schedule(dynamic, 4096)
    for (u64 i = 0; i < nl; i++) {
        const u64 g = lists[i].string, n = at[g + 1] - at[g];
        const u64* x = &pos[at[g]];
        u64 hh = n * 0x9E3779B97F4A7C15ULL;
        for (u64 j = 1; j < n; j++) {
            const unsigned __int128 z =
                (unsigned __int128)(hh ^ 0xD6E8FEB86659FD93ULL) * ((x[j] - x[0]) ^ 0xC2B2AE3D27D4EB4FULL);
            hh = (u64)z ^ (u64)(z >> 64);
        }
        lists[i].hash = hh;
    }
    __gnu_parallel::sort(lists.begin(), lists.end(), [](const List& x, const List& y) {
        return x.hash != y.hash ? x.hash < y.hash : x.string < y.string;
    });
    // a list is written for the first string of each hash, and for those that differ from it in spite of the hash; then
    // place[i]: where the list of lists[i] starts, in units of 5 bytes
    std::vector<u64> place(nl);
    const u64 LP = std::max<u64>(1, std::min<u64>(nl >> 12, 4096));
    std::vector<u64> lpart(LP + 1, nl), lbase(LP + 1, 0);
    for (u64 t = 0; t < LP; t++) {
        u64 i = nl / LP * t;
        while (i && i < nl && lists[i].hash == lists[i - 1].hash)
            i++;
        lpart[t] = i;
    }
    const u64 OWN = 1ULL << 63;
    const auto units = [&](u64 g) {
        return at[g + 1] - at[g] - 1;
    };
#pragma omp parallel for schedule(dynamic, 1)
    for (u64 t = 0; t < LP; t++) {
        u64 u = 0, head = 0, head_at = 0;
        for (u64 i = lpart[t]; i < lpart[t + 1]; i++) {
            const bool start = i == lpart[t] || lists[i].hash != lists[i - 1].hash;
            if (start || !same(lists[i].string, lists[head].string)) {
                if (start) {
                    head = i;
                    head_at = u;
                }
                place[i] = u | OWN;
                u += units(lists[i].string);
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
    const u64 nt = (13 * h.multi + 7 * h.single + 7) / 8 * 8;
    Large<u8> table(nt), pool(h.units * 5 + 8);
    Large<u64> where(strings);  // of the list of a string
#pragma omp parallel for schedule(dynamic, 1)
    for (u64 t = 0; t < LP; t++)
        for (u64 i = lpart[t]; i < lpart[t + 1]; i++) {
            const u64 g = lists[i].string, n = at[g + 1] - at[g], u = (place[i] & ~OWN) + lbase[t];
            where[g] = u;
            if (!(place[i] & OWN))
                continue;
            u8* o = &pool[u * 5];
            const u64* x = &pos[at[g]];
            for (u64 j = 1; j < n; j++, o += 5) {
                const u64 d = x[j] - x[0];
                memcpy(o, &d, 5);
            }
        }
#pragma omp parallel for schedule(dynamic, 1)
    for (u64 t = 0; t < P; t++)
        for (u64 g = first[t].string, multi = first[t].multi, single = first[t].single; g < first[t + 1].string; g++) {
            const u64 n = at[g + 1] - at[g], key = name[g], bucket = key >> 16, p0 = pos[at[g]];
            const AnBucket a = buckets[bucket], e = buckets[bucket + 1];
            const u64 nm = e.multi - a.multi, nb = nm + e.single - a.single;
            const u64 y = n == 1 ? single++ - a.single : multi++ - a.multi;
            u8* o = &table[13 * (u64)a.multi + 7 * (u64)a.single];
            const uint16_t f = (uint16_t)key;
            if (n == 1) {
                memcpy(o + 2 * (nm + y), &f, 2);
                memcpy(o + 2 * nb + 11 * nm + 5 * y, &p0, 5);
                continue;
            }
            memcpy(o + 2 * y, &f, 2);
            o += 2 * nb;
            const uint16_t c = n > limit ? 0 : (uint16_t)n;
            memcpy(o + 2 * y, &c, 2);
            const u64 w = n == 2 ? pos[at[g] + 1] - p0 : n > limit ? 0 : where[g];
            const u64 lo = p0 | w << 36;
            memcpy(o + 2 * nm + 9 * y, &lo, 8);
            o[2 * nm + 9 * y + 8] = (u8)(w >> 28);
        }

    const std::string fn = dir + "/an.bin";
    FILE* f = fopen((fn + ".tmp").c_str(), "wb");
    bool ok = f;
    ok = ok && fwrite(&h, sizeof(h), 1, f) == 1 &&
         fwrite(buckets.data(), sizeof(AnBucket), buckets.size(), f) == buckets.size() &&
         fwrite(table.p, 1, nt, f) == nt && fwrite(pool.p, 1, pool.n, f) == pool.n;
    const u64 bytes = f ? ftell(f) : 0;
    if (!f || fclose(f) || !ok) {
        fprintf(stderr, "write failed\n");
        return 1;
    }
    rename((fn + ".tmp").c_str(), fn.c_str());
    printf(
        "{\"k\": %u, \"w\": %u, \"anchors\": %llu, \"entries\": %llu, \"strings\": %llu, \"several\": %llu, \"lists\": %llu, "
        "\"list_units\": %llu, \"bytes\": %llu, \"select_s\": %.1f, \"seconds\": %.1f}\n",
        K, W, (unsigned long long)all, (unsigned long long)m, (unsigned long long)strings, (unsigned long long)h.multi,
        (unsigned long long)nl, (unsigned long long)h.units, (unsigned long long)bytes, t1 - t0, now() - t0);
}
