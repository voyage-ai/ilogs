// ilogs_sets SHARD THREADS check: compares sets.bin (sets.hpp) with the index, some strings of it (check: how many, 600
// if 1 or no number). ilogs_sets test: the zones of a set, written and read back. ilogs_heavy writes the file.
#include "index/zone_sets.hpp"
#include "sets_file.hpp"
using namespace ilogs_search;

typedef std::vector<std::pair<u64, u64>> Rows;

// the events of rows R as bits of w
static void mark_events(const Shard& s, const Rows& R, u64* w) {
    std::vector<u32> d;
    for (auto& x : R)
        for (u64 a = x.first; a < x.second; a += 16384) {
            s.docs_of(a, std::min(x.second, a + 16384), d);
            for (u32 e : d)
                w[e >> 6] |= 1ULL << (e & 63);
        }
}

// `sample` strings of sets.bin against the events of their rows; returns how many differ
static u64 check_sets(const Shard& s, const std::string& dir, int sample) {
    const u64 nz = (s.h.ndocs + 4095) / 4096;
    Sets S;
    S.open(dir, false, s);
    u64 bad = 0;
    const u64 K = std::min<u64>(S.h->ntop, sample > 1 ? sample : 600);
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : bad)
    for (u64 i = 0; i < K; i++) {
        const StTop& x = S.top[i * S.h->ntop / K];
        std::vector<u64> w(nz * 64, 0);
        mark_events(s, {{x.lo, x.hi}}, w.data());
        const Sets::View v = S.view(x.set);
        u64 c = 0, wrong = 0, m[64];
        for (u64 z = 0; z < nz; z++) {
            Sets::View::At a;
            v.find(z, a);
            v.get(a, z, m);
            wrong += memcmp(m, &w[z * 64], 512) != 0 || ones(m) != v.count(z);
            c += v.count(z);
        }
        bad += wrong || c != x.docs || c != v.docs;
    }
    printf("%lu of %lu frequent strings checked, %lu wrong\n", K, S.h->ntop, bad);
    return bad;
}

// ilogs_sets test: zones of every kind of number of events are written and read back; returns how many differ
static u64 test_zones() {
    u64 bad = 0, n = 0, seed = 88172645463325252ULL;
    const auto rnd = [&] {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return seed;
    };
    for (u32 all : {4096u, 4095u, 3000u, 257u, 64u, 1u})
        for (u32 round = 0; round < 3000; round++) {
            u64 m[64] = {}, back[64];
            const u32 want = round < 600 ? round : (u32)(rnd() % (all + 1)), kind = round % 5;
            for (u32 i = 0; i < want; i++)
                if (const u64 x = rnd() % all; kind < 3 || x >> 8 != 2)
                    m[x >> 6] |= 1ULL << (x & 63);
            if (kind >= 3 && all > 1024)  // all events of one stretch of 256
                for (int i = 8; i < 12; i++)
                    m[i] = ~0ULL;
            if (kind == 2 || kind == 4)  // the other events instead
                for (u32 i = 0; i < all; i++)
                    m[i >> 6] ^= 1ULL << (i & 63);
            const u32 c = ones(m);
            std::vector<u8> o(512 + 128, 0xA5);
            bad += put_raw(m, c, all, o.data()) != &o[Sets::raw_bytes(c, all)];
            Sets::raw(o.data(), c, all, back);
            bad += memcmp(m, back, 512) != 0;
            Sets::View::At a;  // and as a list
            a.n = 1;
            a.p[0] = o.data();
            a.e[0] = c;
            Places p;
            if (ZoneSets::is_list(a, all)) {
                u32 k = ZoneSets::places(a, p) && p.n == c ? 0 : ~0u;
                for (u32 x = 0; x < all && k < c; x++)
                    if (m[x >> 6] >> (x & 63) & 1 && p.p[k++] != x)
                        k = ~0u;
                bad += k != c;
            }
            n++;
        }
    printf("%lu zones written and read back, %lu wrong\n", n, bad);
    return bad;
}

int main(int argc, char** argv) {
    if (argc == 2 && !strcmp(argv[1], "test"))
        return test_zones() != 0;
    if (argc < 4)
        return 1;
    omp_set_num_threads(atoi(argv[2]));
    Shard s;
    s.open(argv[1], false);
    return check_sets(s, argv[1], atoi(argv[3])) != 0;
}
