// Differential check every emitted position, BWT byte, event and 4-byte lookup key.
#include "phrases.hpp"
#include <random>
#include <cassert>
using namespace ilogs_search;
using Interval = std::tuple<u64, u64, u32>;
static void oracle(const std::vector<u8>& t, const std::vector<int32_t>& sa, Prefixes& data) {
    const u64 n = sa.size();
    std::vector<u32> inv(n), lcp(n + 1, 0);
    for (u64 i = 0; i < n; i++)
        inv[sa[i]] = i;
    // Kasai adjacent LCPs from the independently sorted suffix array.
    u64 match = 0;
    for (u64 i = 0; i < n; i++) {
        const u64 a = inv[i];
        if (!a) {
            match = 0;
            continue;
        }
        u64 j = sa[a - 1];
        while (i + match < n && j + match < n && t[i + match] == t[j + match])
            ++match;
        lcp[a] = match;
        if (match)
            --match;
    }
    std::vector<Interval> expected, observed;
    for (u32 cap : {Listing::SHORT, (u32)NODE_DEPTH}) {
        std::vector<std::pair<u64, u32>> open{{0, 0}};
        for (u64 row = 1; row <= n; ++row) {
            const u32 d = std::min(cap, lcp[row]);
            u64 lo = row - 1;
            while (open.back().second > d) {
                auto [start, v] = open.back();
                open.pop_back();
                lo = start;
                if (cap == Listing::SHORT ? (row - start >= Listing::FEW && row - start < Listing::MANY)
                                          : row - start >= NODE_ROWS)
                    expected.emplace_back(start, row, v);
            }
            if (open.back().second < d)
                open.emplace_back(lo, d);
        }
    }
    data.join(4);
    for (auto& x : Prefixes::together(data.few)) {
        assert(x.pos() < n);
        assert(!memcmp(&t[sa[x.lo()]], &t[x.pos()], x.depth()));
        observed.emplace_back(x.lo(), x.lo() + x.rows(), x.depth());
    }
    for (auto& x : Prefixes::together(data.nodes)) {
        assert(x.pos < n);
        assert(!memcmp(&t[sa[x.lo]], &t[x.pos], x.d));
        observed.emplace_back(x.lo, x.hi, x.d);
    }
    std::sort(expected.begin(), expected.end());
    std::sort(observed.begin(), observed.end());
    if (expected != observed) {
        size_t z = 0;
        while (z < std::min(expected.size(), observed.size()) && expected[z] == observed[z])
            z++;
        auto show = [&](const char* s, auto& v) {
            fprintf(stderr, "%s count %zu at %zu ", s, v.size(), z);
            if (z < v.size()) {
                auto [a, b, d] = v[z];
                fprintf(stderr, "[%lu,%lu) d=%u", (unsigned long)a, (unsigned long)b, d);
            }
            fprintf(stderr, "\n");
        };
        show("expected", expected);
        show("observed", observed);
        abort();
    }
}

u64 check(std::vector<u8> t, int threads, u64 stored) {
    t.push_back((u8)0xfa);
    const u64 n = t.size();
    t.resize(n + 128, 0);
    std::vector<int32_t> sa(n);
    assert(!libsais_omp(t.data(), sa.data(), n, 0, nullptr, threads));
    std::vector<u32> events(n);
    u32 event = ~0u;
    for (u64 i = 0; i < n; i++)
        events[i] = event += (t[i] == 255);
    Phrases p(t.data(), n, threads);
    p.stored = stored;
    if (!p.sort())
        throw std::runtime_error("sort returned false");
    std::atomic<u64> rows{0};
    Prefixes data(t.data(), n, threads);
    p.walk(&data, [&](u64) {
        return [&](u64 row, u64 k, const Phrases::Occurrence* o, int before, u32 l, u64 text) {
            for (u64 j = 0; j < k; j++) {
                assert(row + j < n);
                const u64 pos = sa[row + j], got = o[j].end() - l;
                const u8 prev = before < 0 ? o[j].before() : before;
                u32 first;
                memcpy(&first, t.data() + pos, 4);
                const bool checkedPos = (stored == 1 || !(pos % stored) || !(got % stored));
                if ((checkedPos && got != pos) || prev != t[pos ? pos - 1 : n - 1] || o[j].event != events[pos] ||
                    __builtin_bswap32(first) != (text >> 32)) {
                    fprintf(stderr, "n=%lu row=%lu expected=%lu actual=%lu l=%u k=%lu event=%u/%u bwt=%u/%u\n",
                            (unsigned long)n, (unsigned long)(row + j), (unsigned long)pos, (unsigned long)got, l,
                            (unsigned long)k, o[j].event, events[pos], (unsigned)prev,
                            (unsigned)t[pos ? pos - 1 : n - 1]);
                    abort();
                }
            }
            rows.fetch_add(k, std::memory_order_relaxed);
        };
    });
    assert(rows.load() == n);
    oracle(t, sa, data);
    return n;
}
static u64 small_cases() {
    std::mt19937 rng(123891);
    u64 n = 0;
    for (int trial = 0; trial < 20; trial++) {
        int m = trial < 5 ? 1 + trial : (trial < 10 ? 8192 : 1 << 19);
        std::vector<u8> t(m, 255);
        int period = trial == 10   ? 1
                     : trial == 11 ? 3
                     : trial == 12 ? 4
                     : trial == 13 ? 8
                     : trial == 14 ? 16
                     : trial == 15 ? 192
                                   : 0;
        for (int i = 1; i < m; i++) {
            if (period)
                t[i] = 1 + i % period;
            else if (trial == 16)
                t[i] = 255;
            else if (trial == 17 && i % 41)
                t[i] = ' ';
            else if (trial == 18 && i > 33011 && i % 131)
                t[i] = t[i - 33011];
            else
                t[i] = rng() % 73 == 0 ? 255 : 32 + rng() % 91;
        }
        n += check(t, 4, 1);
        n += check(t, 4, 1024);
    }
    return n;
}
static u64 repeated_cases() {
    std::mt19937_64 gen(82048);
    u64 n = 0;
    for (int trial = 0; trial < 4; trial++) {
        const int size = 4 << 20;
        std::vector<u8> text(size, 255);
        for (int i = 1; i < size;) {
            int back = 1 + (gen() % 524288);
            if (back < i && gen() % 3) {
                int m = std::min<int>(size - i, 1 + (gen() % (trial == 0   ? 45
                                                              : trial == 1 ? 512
                                                              : trial == 2 ? 4096
                                                                           : 130000)));
                for (int x = 0; x < m; ++x) {
                    text[i] = text[i - back];
                    i++;
                }
            } else {
                int m = std::min<int>(size - i, gen() % 1600 + 1);
                for (int x = 0; x < m; x++, i++)
                    text[i] = gen() % 73 == 0 ? 255 : gen() % 92 + 32;
            }
        }
        n += check(text, 4, 1);
        n += check(text, 4, 1024);
    }
    return n;
}
// Sorting a packed key must preserve the original permutation on ties.
static void packed_keys() {
    std::mt19937_64 rng(91808);
    for (int trial = 0; trial < 600; trial++) {
        u64 n = trial < 96 ? trial : trial < 108 ? 65536 : 32 + rng() % 65505;
        std::vector<u64> k(n), w(n), scratch(n + 8);
        const u64 top = rng() & Tagged48::PREFIX;
        for (u64 j = 0; j < n; j++) {
            u64 value = trial % 5 == 0 ? 0 : trial % 5 == 1 ? 65535 : trial % 5 == 2 ? rng() % 7 : rng();
            k[j] = top | (value & ~Tagged48::PREFIX);
            w[j] = j;
        }
        if (trial == 96)
            k.back() = top | ~Tagged48::PREFIX;
        auto before = k;
        const bool used = Tagged48::run(k.data(), w.data(), n, scratch.data());
        assert(used == (n >= 32));
        std::vector<bool> seen(n);
        for (u64 i = 0; i < n; i++) {
            assert(w[i] < n && !seen[w[i]] && k[i] == before[w[i]]);
            seen[w[i]] = true;
            if (i && used)
                assert(k[i - 1] <= k[i]);
        }
        if (n >= 32) {
            k[n - 1] ^= 1ULL << 62;
            assert(!Tagged48::run(k.data(), w.data(), n, scratch.data()));
        }
    }
}
int main() {
    packed_keys();
    const u64 n = small_cases() + repeated_cases();
    printf("OK %llu suffixes and 600 packed-key cases\n", (unsigned long long)n);
}
