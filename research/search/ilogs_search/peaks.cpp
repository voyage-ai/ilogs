// ilogs_peaks SEGMENT THREADS: writes peaks.bin (index/peaks.hpp) from cols.bin and scores.bin
#include "query.hpp"
using namespace ilogs_search;
int main(int argc, char** argv) {
    if (argc < 3)
        return 1;
    const std::string dir = argv[1];
    const int T = atoi(argv[2]);
    omp_set_num_threads(T);
    const double t0 = now();
    Shard s;
    s.open(dir, false);
    Cols C;
    C.read(dir, false, s.h.ndocs);
    if (!C.n) {
        fprintf(stderr, "peaks: needs cols.bin\n");
        return 1;
    }
    const u64 n = C.n, K = Peaks::KEEP;
    PeaksHeader h;
    h.ndocs = n;
    h.keep = K;
    std::vector<PeaksName> names;
    std::vector<const Col*> ranks, fields;
    const auto name = [&](const std::string& nm, u64 first, u64 values) {
        PeaksName x = {};
        if (nm.size() >= sizeof x.name)
            throw std::runtime_error("name too long: " + nm);
        memcpy(x.name, nm.data(), nm.size());
        x.first = first;
        x.values = values;
        names.push_back(x);
    };
    for (auto& [nm, k] : C.c)
        if (k.values.empty()) {
            ranks.push_back(&k);
            name(nm, ranks.size(), 0);
        }
    for (auto& [nm, k] : C.c)
        if (Peaks::of(C, nm, k)) {
            fields.push_back(&k);
            name(nm, h.rows, k.values.size());
            h.rows += k.values.size();
        }
    h.ranks = ranks.size();
    h.fields = fields.size();
    // f(event) for the events of a value of a field, as the filter of a query finds them
    const auto each = [&](const Col& c, u64 v, const auto& f) {
        if (c.bm[v].empty())
            for (u32 d : c.ls[v])
                f(d);
        else
            for (u64 w = 0; w < (n + 63) / 64; w++)
                for (u64 x = c.bm[v][w]; x; x &= x - 1)
                    f((u32)(64 * w + __builtin_ctzll(x)));
    };
    std::vector<std::vector<u64>> best(h.rows * h.ranks);
#pragma omp parallel for schedule(dynamic, 1)
    for (u64 row = 0; row < h.rows; row++) {
        std::vector<u32> bar(h.ranks, 0);  // what a new event has to reach, as it is newer than those before it
        const auto add = [&](u32 d) {
            for (u64 r = 0; r < h.ranks; r++) {
                const u32 x = ranks[r]->at(d);
                if (x < bar[r])
                    continue;
                auto& b = best[row * h.ranks + r];
                b.push_back((u64)x << 32 | d);
                if (b.size() == 8 * K) {
                    std::nth_element(b.begin(), b.begin() + K - 1, b.end(), std::greater<u64>());
                    b.resize(K);
                    bar[r] = (u32)(b[K - 1] >> 32);
                }
            }
        };
        if (!row)
            for (u64 d = 0; d < n; d++)
                add((u32)d);
        else {
            size_t f = fields.size() - 1;
            while (names[h.ranks + f].first > row)
                f--;
            each(*fields[f], row - names[h.ranks + f].first, add);
        }
        for (u64 r = 0; r < h.ranks; r++) {
            auto& b = best[row * h.ranks + r];
            std::sort(b.begin(), b.end(), std::greater<u64>());
            b.resize(std::min<u64>(b.size(), K));
            b.shrink_to_fit();
        }
    }
    std::vector<u32> at((h.rows * h.ranks + 2) / 2 * 2, 0);
    for (size_t i = 0; i < best.size(); i++)
        at[i + 1] = at[i] + (u32)best[i].size();
    std::string o((const char*)&h, sizeof h);
    o.append((const char*)names.data(), names.size() * sizeof(PeaksName));
    o.append((const char*)at.data(), at.size() * 4);
    for (auto& b : best)
        o.append((const char*)b.data(), b.size() * 8);
    const std::string f = dir + "/peaks.bin";
    pwrite_all(f + ".tmp", o.data(), o.size(), 1);
    if (rename((f + ".tmp").c_str(), f.c_str())) {
        perror("peaks.bin");
        return 1;
    }
    printf("peaks.bin: %.2f MB, %lu values, %lu ranks, %.1f s\n", o.size() / 1e6, (unsigned long)h.rows,
           (unsigned long)h.ranks, now() - t0);
}
