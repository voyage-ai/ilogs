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

// an anchor: the key of its K bytes and its position in the text
struct Anchor {
    u64 key, pos;
};

// all anchors of the text, in the order of the text; the text is read in chunks, each by one thread
static std::vector<Anchor> select_anchors(const Shard& s, uint32_t K, uint32_t W) {
    const u64 n = s.text.end(), CHUNK = 1 << 22;
    const u64 windows = n - K - W + 2, chunks = (windows + CHUNK - 1) / CHUNK;  // windows start at 0 .. windows - 1
    std::vector<std::vector<Anchor>> per(chunks);
#pragma omp parallel for schedule(dynamic, 1)
    for (u64 c = 0; c < chunks; c++) {
        // from one window earlier: its anchor belongs to the chunk before and is left out here
        const u64 a = c * CHUNK, e = std::min(windows, a + CHUNK), a0 = a ? a - 1 : 0;
        std::string t;
        s.text.copy(a0, e - a0 + K + W - 2, t);
        std::vector<u32> chosen;
        an_select((const u8*)t.data(), t.size(), K, W, chosen);
        u64 skip = ~0ULL;
        if (a) {
            std::vector<u32> before;
            an_select((const u8*)t.data(), K + W - 1, K, W, before);
            skip = before[0];
        }
        auto& o = per[c];
        o.reserve(chosen.size());
        for (u32 x : chosen)
            if (x != skip)
                o.push_back({an_key((const u8*)t.data() + x, K), a0 + x});
    }
    std::vector<Anchor> all;
    u64 total = 0;
    std::vector<u64> first;
    for (auto& x : per) {
        first.push_back(total);
        total += x.size();
    }
    all.resize(total);
#pragma omp parallel for schedule(dynamic, 1)
    for (u64 c = 0; c < chunks; c++) {
        std::copy(per[c].begin(), per[c].end(), all.begin() + first[c]);
        std::vector<Anchor>().swap(per[c]);
    }
    return all;
}

// sorted by key and position, with at most limit + 1 anchors of a key
static void drop_common(std::vector<Anchor>& v, u64 limit) {
    __gnu_parallel::sort(v.begin(), v.end(), [](const Anchor& x, const Anchor& y) {
        return x.key != y.key ? x.key < y.key : x.pos < y.pos;
    });
    u64 kept = 0, start = 0, key = 0;
    for (u64 i = 0; i < v.size(); i++) {
        const Anchor x = v[i];
        if (!i || x.key != key) {
            start = i;
            key = x.key;
        }
        if (i - start <= limit)
            v[kept++] = x;
    }
    v.resize(kept);
}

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

    std::vector<Anchor> v = select_anchors(s, K, W);
    const u64 all = v.size();
    const double t1 = now();
    drop_common(v, limit);
    const u64 m = v.size();
    if (m >> 32) {
        fprintf(stderr, "over 2^32 anchors\n");
        return 1;
    }

    // buckets by the highest b bits of the key (about 8 to 16 strings each); the next 16 bits are stored as the
    // fingerprint. A string is all anchors with the same bucket and fingerprint
    u64 keys = 0;
#pragma omp parallel for schedule(static) reduction(+ : keys)
    for (u64 i = 0; i < m; i++)
        keys += !i || v[i].key != v[i - 1].key;
    uint32_t b = 8;
    while ((1ULL << b) * 16 < keys && b < 31)
        b++;
    b = (uint32_t)std::min<u64>(31, std::max<u64>(8, option("ILOGS_AN_BITS", b)));
    const auto name = [&](u64 i) {
        return v[i].key >> (48 - b);
    };
    __gnu_parallel::sort(v.begin(), v.end(), [&](const Anchor& x, const Anchor& y) {
        const u64 p = x.key >> (48 - b), q = y.key >> (48 - b);
        return p != q ? p < q : x.pos < y.pos;
    });
    // start of every string, in parts of the table that each thread fills in order
    const u64 P = std::max<u64>(1, std::min<u64>(m >> 16, 4096));
    std::vector<u64> part(P + 1, m), first(P + 1, 0);
    for (u64 t = 0; t < P; t++) {
        u64 i = m / P * t;
        while (i && i < m && name(i) == name(i - 1))
            i++;
        part[t] = i;
    }
#pragma omp parallel for schedule(dynamic, 1)
    for (u64 t = 0; t < P; t++) {
        u64 c = 0;
        for (u64 i = part[t]; i < part[t + 1]; i++)
            c += i == part[t] || name(i) != name(i - 1);
        first[t + 1] = c;
    }
    for (u64 t = 0; t < P; t++)
        first[t + 1] += first[t];
    const u64 strings = first[P];
    std::vector<u64> at(strings + 1, m);
#pragma omp parallel for schedule(dynamic, 1)
    for (u64 t = 0; t < P; t++) {
        u64 g = first[t];
        for (u64 i = part[t]; i < part[t + 1]; i++)
            if (i == part[t] || name(i) != name(i - 1))
                at[g++] = i;
    }
    // number of every string among those with several positions or among those with one, and of its list
    std::vector<u32> rank(strings);
    std::vector<AnBucket> buckets((1ULL << b) + 1);
    struct List {
        u64 hash;
        u64 string;
    };
    std::vector<List> lists;
    AnHeader h;
    {
        u64 x = 0;
        for (u64 g = 0; g < strings; g++) {
            const u64 n = at[g + 1] - at[g], bucket = name(at[g]) >> 16;
            for (; x <= bucket; x++)
                buckets[x] = {(u32)h.multi, (u32)h.single};
            rank[g] = (u32)(n > 1 ? h.multi++ : h.single++);
            if (n > 2 && n <= limit)
                lists.push_back({0, g});
        }
        for (; x <= 1ULL << b; x++)
            buckets[x] = {(u32)h.multi, (u32)h.single};
    }
    const u64 nl = lists.size();
    const auto same = [&](u64 g, u64 f) {  // the positions of two strings differ by the same amounts
        const u64 n = at[g + 1] - at[g];
        if (n != at[f + 1] - at[f])
            return false;
        const Anchor *x = &v[at[g]], *y = &v[at[f]];
        for (u64 i = 1; i < n; i++)
            if (x[i].pos - x[0].pos != y[i].pos - y[0].pos)
                return false;
        return true;
    };
#pragma omp parallel for schedule(dynamic, 4096)
    for (u64 i = 0; i < nl; i++) {
        const u64 g = lists[i].string, n = at[g + 1] - at[g];
        const Anchor* x = &v[at[g]];
        u64 hh = n * 0x9E3779B97F4A7C15ULL;
        for (u64 j = 1; j < n; j++) {
            const unsigned __int128 z =
                (unsigned __int128)(hh ^ 0xD6E8FEB86659FD93ULL) * ((x[j].pos - x[0].pos) ^ 0xC2B2AE3D27D4EB4FULL);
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
    std::vector<u8> table(nt, 0), pool(h.units * 5 + 8, 0);
    std::vector<u64> where(strings, 0);  // of the list of a string
#pragma omp parallel for schedule(dynamic, 1)
    for (u64 t = 0; t < LP; t++)
        for (u64 i = lpart[t]; i < lpart[t + 1]; i++) {
            const u64 g = lists[i].string, n = at[g + 1] - at[g], u = (place[i] & ~OWN) + lbase[t];
            where[g] = u;
            if (!(place[i] & OWN))
                continue;
            u8* o = &pool[u * 5];
            const Anchor* x = &v[at[g]];
            for (u64 j = 1; j < n; j++, o += 5) {
                const u64 d = x[j].pos - x[0].pos;
                memcpy(o, &d, 5);
            }
        }
#pragma omp parallel for schedule(dynamic, 65536)
    for (u64 g = 0; g < strings; g++) {
        const u64 n = at[g + 1] - at[g], key = name(at[g]), bucket = key >> 16, p0 = v[at[g]].pos;
        const AnBucket a = buckets[bucket], e = buckets[bucket + 1];
        const u64 nm = e.multi - a.multi, nb = nm + e.single - a.single, y = rank[g] - (n == 1 ? a.single : a.multi);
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
        const u64 w = n == 2 ? v[at[g] + 1].pos - p0 : n > limit ? 0 : where[g];
        const u64 lo = p0 | w << 36;
        memcpy(o + 2 * nm + 9 * y, &lo, 8);
        o[2 * nm + 9 * y + 8] = (u8)(w >> 28);
    }

    const std::string fn = dir + "/an.bin";
    FILE* f = fopen((fn + ".tmp").c_str(), "wb");
    bool ok = f;
    ok = ok && fwrite(&h, sizeof(h), 1, f) == 1 &&
         fwrite(buckets.data(), sizeof(AnBucket), buckets.size(), f) == buckets.size() &&
         fwrite(table.data(), 1, nt, f) == nt && fwrite(pool.data(), 1, pool.size(), f) == pool.size();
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
