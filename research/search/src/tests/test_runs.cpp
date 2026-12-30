// Random fields and sets against brute force: runs.hpp (events per value, ranges of numbers and lengths) and the zones
// of sets.hpp. test_runs SEED.
// Build, from the folder above: g++ -O2 -march=native -std=c++17 -Iilogs_search -I ZSTD/lib tests/test_runs.cpp
// ZSTD/lib/libzstd.a -o test_runs
#include "../ilogs_search/query.hpp"
#include <random>
using namespace ilogs_search;
int main(int argc, char** argv) {
    std::mt19937_64 r(argc > 1 ? atoi(argv[1]) : 1);
    u64 checks = 0;
    const auto die = [](const char* w) {
        printf("WRONG %s\n", w);
        exit(1);
    };
    for (int it = 0; it < 60; it++) {
        const u64 n = 1 + r() % (it % 3 ? 30000 : 5000);
        const u32 stay = 1 + r() % 400;
        std::vector<u32> t(n), s(n);
        std::vector<u64> D(n + 1);
        u64 now_ = 1700000000 + r() % 10000, at = 0;
        u32 ses = 0;
        const bool zeros = r() % 4, wild = r() % 5 == 0;
        for (u64 d = 0; d < n; d++) {
            if (r() % stay == 0) {
                ses = r() % 50;
                now_ = 1700000000 + r() % 40000000;
            }
            s[d] = ses;
            now_ += r() % 60;
            t[d] = zeros && r() % 2 ? 0 : wild ? (u32)r() : (u32)now_;
            D[d] = at;
            at += 1 + (r() % 3 ? r() % 40 : r() % 5000000 >> r() % 20);
        }
        const u64 end = at;
        Cols C;
        C.n = n;
        Col a;
        a.p = (const u8*)t.data();
        a.w = 4;
        C.c.emplace("time", a);
        Col b;
        b.p = (const u8*)s.data();
        b.w = 4;
        static const u8 empty[50 * 4] = {};  // 50 names without a letter: only their lengths
        b.values.read(empty, sizeof(empty), 0, 50);
        C.c.emplace("session", b);
        for (const char* f : {"time", "session"}) {  // per 4096 events, as Cols::make: least and greatest, or bits
            std::vector<std::pair<u64, u64>> z((n + 4095) / 4096, {*f == 't' ? ~0ULL : 0, 0});
            for (u64 d = 0; d < n; d++) {
                auto& [lo, hi] = z[d / 4096];
                const u64 x = *f == 't' ? t[d] : s[d];
                lo = *f == 't' ? std::min(lo, x) : lo | 1ULL << (x & 63);
                hi = *f == 't' ? std::max(hi, x) : 0;
            }
            C.zone[f] = std::move(z);
        }
        Runs R;
        R.open(C, D.data(), end);
        const auto len = [&](u64 d) {
            return (d + 1 < n ? D[d + 1] : end) - D[d] - 1;
        };
        for (u64 z = 0; z < (n + 4095) / 4096; z++)
            for (int k = 0; k < 12; k++) {
                u64 m[64] = {};
                const u32 one = 1 + r() % (k % 2 ? 3 : 300);
                for (u64 d = z * 4096; d < std::min(n, z * 4096 + 4096); d++)
                    if (r() % one == 0)
                        m[(d & 4095) >> 6] |= 1ULL << (d & 63);
                const auto in = [&](const u64* x, u64 d) {
                    return x[(d & 4095) >> 6] >> (d & 63) & 1;
                };
                for (const char* f : {"time", "session"})
                    if (const Runs::List* l = R.list(C.c.at(f))) {
                        std::map<u32, u64> g, w;
                        u64 mm[64];
                        memcpy(mm, m, 512);
                        if (*f == 't')
                            for (int i = 0; i < 64; i++)
                                mm[i] &= z * 64 + i < l->some.size() ? l->some[z * 64 + i] : 0;
                        Runs::each(*l, z, mm, [&](u32 v, u64 e) { g[v] += e; });
                        for (u64 d = z * 4096; d < std::min(n, z * 4096 + 4096); d++)
                            if (in(m, d) && (*f == 's' || t[d]))
                                w[*f == 's' ? s[d] : t[d] / 3600]++;
                        if (g != w)
                            die(f);
                        checks++;
                    }
                if (const Runs::List* l = R.list(C.c.at("time"))) {
                    u64 lo = k % 4 == 0 ? 0 : t[r() % n], hi = k % 3 == 0 ? ~0ULL : t[r() % n];
                    if (k % 5) {
                        if (lo > hi)
                            std::swap(lo, hi);
                    } else if (lo > hi)
                        continue;
                    u64 x[64];
                    memcpy(x, m, 512);
                    Runs::range(*l, z, x, lo, hi, t.data());
                    for (u64 d = z * 4096; d < std::min(n, z * 4096 + 4096); d++)
                        if (in(x, d) != (in(m, d) && t[d] >= lo && t[d] <= hi))
                            die("range");
                    checks++;
                }
                {
                    const u64 p = len(r() % n), q = len(r() % n), lo = std::min(p, q) + (k % 3 == 1),
                              hi = k % 4 == 3 ? ~0ULL : std::max(p, q);
                    bool any = false, all = true;
                    const Runs::Range y(R, lo, hi);
                    for (u64 d = z * 4096; d < std::min(n, z * 4096 + 4096); d += 64) {
                        const __m512i v = _mm512_loadu_si512(&R.len[d]);
                        const u64 yes = y.yes(v), may = y.may(v);
                        for (u64 e = d; e < std::min(n, d + 64); e++) {
                            const bool ok = len(e) >= lo && len(e) <= hi;
                            any |= ok;
                            all &= ok;
                            if ((yes >> (e & 63) & 1 && !ok) || (ok && !(may >> (e & 63) & 1)))
                                die("length");
                        }
                    }
                    if (any && !R.may(z, lo, hi))
                        die("may");
                    if (!all && R.all(z, lo, hi))
                        die("all");
                    checks++;
                }
            }
    }
    for (int it = 0; it < 3000; it++) {
        const u32 k = r() % 342;
        std::vector<u32> x;
        while (x.size() < k) {
            x.push_back(it % 2 ? r() % 4096 : r() % 400);
            std::sort(x.begin(), x.end());
            x.erase(std::unique(x.begin(), x.end()), x.end());
        }
        u8 p[600] = {};
        for (u32 i = 0; i < k; i++) {
            u32 v;
            memcpy(&v, p + i * 12 / 8, 4);
            v |= x[i] << (i % 2 * 4);
            memcpy(p + i * 12 / 8, &v, 4);
        }
        u64 m[64], w[64] = {};
        for (u32 y : x)
            w[y >> 6] |= 1ULL << (y & 63);
        mark(p, k, m);
        if (memcmp(m, w, 512))
            die("places");
        checks++;
    }
    printf("ok %lu checks\n", checks);
    return 0;
}
