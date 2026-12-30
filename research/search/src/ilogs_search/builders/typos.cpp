// ilogs_typos SHARD THREADS [OUT]: writes typos.bin (typos.hpp) from the index and its text; the filter is there
// already if ilogs_build2 left it (prefixes.hpp)
#include "prefixes.hpp"
#include <omp.h>
#include <random>
using namespace ilogs_search;

// the bytes that occur in events, numbered in their order (num: 255 for the others)
struct Bytes {
    std::vector<u8> num = std::vector<u8>(256, 255), byte;
    explicit Bytes(const Shard& s) {
        for (int c = 0; c < 0xFA; c++)
            if (s.h.C[c + 1] > s.h.C[c] && s.h.code_len[c]) {
                num[c] = (u8)byte.size();
                byte.push_back((u8)c);
            }
    }
};

// The filter: one bit for every 8 bytes that follow each other in the text. The bit of a place is set 32 places
// later, when the line that was fetched for it has arrived
static Items<u64> text_filter(const Shard& s, const TyHeader& h, int threads) {
    const u64 n = s.h.n, CHUNK = 1 << 22;
    const auto text_at = [&](u64 a, u64 m, std::string& to) {
        to.clear();
        s.text.copy(a, m, to);
        return (const u8*)to.data();
    };
    Items<u64> filter(h.words, 0);
    const std::vector<u64> split = typo_splits(n, threads, text_at);
    filter.insert(filter.end(), split.begin(), split.end());
#pragma omp parallel num_threads(threads)
    {
        std::string text;
        u64 word[32], bit[32];
#pragma omp for schedule(dynamic, 1)
        for (u64 z = 0; z <= n / CHUNK; z++) {
            const u64 a = z * CHUNK;
            if (a + 1 >= n)
                continue;
            text.clear();
            s.text.copy(a, std::min(CHUNK + 7, n - 1 - a), text);
            if (text.size() < 8)
                continue;
            const u64 m = text.size() - 7;
            const auto put = [&](u64 i) {
                if (!(__atomic_load_n(&filter[word[i]], __ATOMIC_RELAXED) & bit[i]))
                    __atomic_fetch_or(&filter[word[i]], bit[i], __ATOMIC_RELAXED);
            };
            for (u64 i = 0; i < m; i++) {
                u64 w;
                memcpy(&w, &text[i], 8);
                if (i >= 32)
                    put(i & 31);
                u32 x;
                word[i & 31] = Typos::place(w, h.words, &filter[h.words], x);
                x ^= w >> 32 & 255;
                word[i & 31] += x >> 6;
                bit[i & 31] = 1ULL << (x & 63);
                __builtin_prefetch(&filter[word[i & 31]], 1);
            }
            for (u64 i = 0; i < std::min<u64>(m, 32); i++)
                put(i);
        }
    }
    return filter;
}

// The strings of 1, 2 and 3 bytes and the bytes before each, in the order of their numbers (the number of c + x is
// that of c + S * the number of x): entries, and first[i] = the first entry of string i
static void short_strings(const Shard& s, const Bytes& bytes, int threads, std::vector<uint32_t>& first,
                          std::vector<TyNext>& entries) {
    const u64 S = bytes.byte.size();
    first.assign(1, 0);
    std::vector<std::pair<u64, u64>> level, next;  // rows of all strings of len bytes, those that do not occur too
    for (u8 c : bytes.byte)
        level.push_back({s.h.C[c], s.h.C[c + 1]});
    for (int len = 1; len <= 3; len++) {
        next.assign(len < 3 ? S * level.size() : 0, {0, 0});
        std::vector<std::vector<TyNext>> found(256);
        std::vector<std::vector<uint32_t>> counts(256);
        const u64 K = level.size();
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (int p = 0; p < 256; p++)
            for (u64 x = K * p / 256; x < K * (p + 1) / 256; x++) {
                uint32_t k = 0;
                if (level[x].first < level[x].second)
                    for (u64 c = 0; c < S; c++) {
                        u64 lo = level[x].first, hi = level[x].second;
                        s.bstep(bytes.byte[c], lo, hi);
                        if (lo >= hi)
                            continue;
                        k++;
                        const u64 m = hi - lo;
                        found[p].push_back(
                            {(uint32_t)lo, (uint32_t)m,
                             (uint32_t)bytes.byte[c] << 24 | (uint32_t)(lo >> 32) << 12 | (uint32_t)(m >> 32)});
                        if (len < 3)
                            next[x * S + c] = {lo, hi};
                    }
                counts[p].push_back(k);
            }
        for (int p = 0; p < 256; p++) {
            entries.insert(entries.end(), found[p].begin(), found[p].end());
            for (uint32_t k : counts[p])
                first.push_back(first.back() + k);
        }
        level.swap(next);
    }
}

// a sample of places of the text is looked up in the finished table; returns how many are missing or wrong
static u64 missing(const Shard& s, const Typos& table, const Bytes& bytes) {
    const u64 n = s.h.n;
    u64 bad = 0;
    std::mt19937_64 rnd(7);
    std::string y;
    for (int i = 0; i < 1000000 && n > 20; i++) {
        const u64 p = rnd() % (n - 9);
        y.clear();
        s.text.copy(p, 8, y);
        u64 v;
        u32 x;
        memcpy(&v, y.data(), 8);
        const u64 q = table.place(v, x);
        bad += !table.has(q, x, (u8)y[4]);
        const int l = 1 + i % 3;
        bool ok = true;
        for (int j = 0; j <= l; j++)
            ok &= bytes.num[(u8)y[j]] != 255;
        if (!ok || i >= 30000)
            continue;
        u64 lo = 0, hi = n;
        for (int j = l; j >= 0; j--)
            s.bstep((u8)y[j], lo, hi);
        const u64 z = table.id(v >> 8, l);
        bool got = false;
        for (u64 e = table.at[z]; e < table.at[z + 1]; e++) {
            const TyNext& t = table.e[e];
            if (t.hi >> 24 == (u8)y[0])
                got = ((u64)(t.hi >> 12 & 4095) << 32 | t.lo) == lo && ((u64)(t.hi & 4095) << 32 | t.n) == hi - lo;
        }
        bad += !got;
    }
    return bad;
}

int main(int argc, char** argv) {
    if (argc < 3)
        return 1;
    const std::string dir = argv[1], out = argc > 3 ? argv[3] : dir;
    const int threads = atoi(argv[2]);
    Shard s;
    s.open(dir, false);
    if (s.h.n >> 44)
        throw std::runtime_error("typos: needs a text of fewer than 2^44 bytes");
    const double t0 = now();
    TyHeader h;
    h.n = s.h.n;
    h.words = Typos::filter_words(s.h.n);
    const Bytes bytes(s);
    h.syms = bytes.byte.size();

    Items<u64> filter = take_list<u64>(list_name("filter"), h.n, 8, h.words + Typos::SPLIT, threads);
    if (filter.empty())
        filter = text_filter(s, h, threads);
    const double t1 = now();
    u64 bits_set = 0;
    for (u64 i = 0; i < h.words; i++)
        bits_set += __builtin_popcountll(filter[i]);

    std::vector<uint32_t> first;
    std::vector<TyNext> entries;
    short_strings(s, bytes, threads, first, entries);
    h.ent = entries.size();
    if (first.size() != Typos::firsts(h.syms) || entries.size() >> 32)
        throw std::runtime_error("typos: too many strings");
    if (first.size() & 1)
        first.push_back(first.back());
    const double t2 = now();

    const u64 size = Typos::bytes(h);
    u8* file = big_alloc(size);
    memcpy(file, &h, 64);
    u8* w = file + Typos::PAGE;
    const auto add = [&](const void* p, u64 b) {
        memcpy(w, p, b);
        w += b;
    };
    add(filter.data(), 8 * filter.size());
    add(bytes.num.data(), 256);
    add(first.data(), 4 * first.size());
    add(entries.data(), entries.size() * sizeof(TyNext));
    if (w != file + size)
        throw std::runtime_error("typos: size");
    Typos table;
    table.set(file);
    if (missing(s, table, bytes))
        throw std::runtime_error("typos: entries missing");

    const std::string f = out + "/typos.bin";
    pwrite_all(f + ".tmp", file, size, std::min(threads, 32));
    if (rename((f + ".tmp").c_str(), f.c_str()))
        throw std::runtime_error("cannot write " + f);
    printf(
        "typos.bin %.2f GB: filter %.2f GB, %.0f%% of its bits set, in %.1f s; %.1fM short strings in %.1f s; written in %.1f s\n",
        size / 1e9, h.words * 8 / 1e9, 100. * bits_set / (64. * h.words), t1 - t0, entries.size() / 1e6, t2 - t1,
        now() - t2);
}
