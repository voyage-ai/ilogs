// ilogs_anchor SHARD THREADS K W
// Writes an.bin (anchors.hpp): positions chosen by content. In every window of W consecutive K-byte strings the one
// with the smallest hash (the leftmost on ties) is an anchor (a minimizer); its position is stored under its content. A
// pattern of at least K + W - 1 bytes contains a whole window, whose anchor is stored for every occurrence of the
// pattern: one lookup finds them all, whatever the alignment. About 2 / (W + 1) of all positions.
// Option: ILOGS_AN_LIM (1024): strings with more entries keep that many + 1 (recognised as too common, never used).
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
    if (K < 8 || K > 32 || W < 2 || W > 512) {
        fprintf(stderr, "K 8 to 32, W 2 to 512\n");
        return 1;
    }
    omp_set_num_threads(threads);
    unlink((dir + "/an.bin").c_str());
    Shard s;
    s.open(dir, false);
    const double t0 = now();
    if (s.text.end() < K + W)
        return 1;

    std::vector<Anchor> v = select_anchors(s, K, W);
    const u64 all = v.size();
    const double t1 = now();
    drop_common(v, limit);
    const u64 m = v.size();
    if (m >> 32) {
        fprintf(stderr, "over 2^32 anchors\n");
        return 1;
    }

    // buckets by the highest b bits of the key (about 64 anchors each); inside a bucket by the next 16 bits, which are
    // stored as the fingerprint, then by position
    uint32_t b = 8;
    while ((1ULL << b) * 64 < m && b < 31)
        b++;
    __gnu_parallel::sort(v.begin(), v.end(), [&](const Anchor& x, const Anchor& y) {
        const u64 p = x.key >> (48 - b), q = y.key >> (48 - b);
        return p != q ? p < q : x.pos < y.pos;
    });
    AnHeader h;
    h.k = K;
    h.w = W;
    h.b = b;
    h.nent = m;
    h.lim = limit;
    h.all = all;
    std::vector<uint32_t> buckets((1ULL << b) + 2, 0);
    u64 y = 0;
    for (u64 x = 0; x < 1ULL << b; x++) {
        buckets[x] = (uint32_t)y;
        while (y < m && v[y].key >> (64 - b) == x)
            y++;
    }
    buckets[1ULL << b] = (uint32_t)m;
    const u64 nf = (m + 3) / 4 * 4;
    std::vector<uint16_t> fingerprints(nf, 0);
    std::vector<u8> positions(m * 5 + 8, 0);
#pragma omp parallel for schedule(static)
    for (u64 i = 0; i < m; i++)
        fingerprints[i] = (uint16_t)(v[i].key >> (48 - b));
#pragma omp parallel for schedule(static)
    for (u64 i = 0; i < m; i++)
        memcpy(&positions[i * 5], &v[i].pos, 5);  // the low 5 bytes

    const std::string fn = dir + "/an.bin";
    FILE* f = fopen((fn + ".tmp").c_str(), "wb");
    bool ok = f;
    ok = ok && fwrite(&h, sizeof(h), 1, f) == 1 && fwrite(buckets.data(), 4, buckets.size(), f) == buckets.size() &&
         fwrite(fingerprints.data(), 2, nf, f) == nf &&
         fwrite(positions.data(), 1, positions.size(), f) == positions.size();
    const u64 bytes = f ? ftell(f) : 0;
    if (!f || fclose(f) || !ok) {
        fprintf(stderr, "write failed\n");
        return 1;
    }
    rename((fn + ".tmp").c_str(), fn.c_str());
    printf(
        "{\"k\": %u, \"w\": %u, \"anchors\": %llu, \"entries\": %llu, \"bytes\": %llu, \"select_s\": %.1f, \"seconds\": %.1f}\n",
        K, W, (unsigned long long)all, (unsigned long long)m, (unsigned long long)bytes, t1 - t0, now() - t0);
}
