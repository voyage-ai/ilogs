// ilogs_near SHARD THREADS: writes near.bin (near.hpp) from rows.bin and cols.bin
#include "query.hpp"
using namespace ilogs_search;
int main(int argc, char** argv) {
    if (argc < 3)
        return 1;
    const std::string dir = argv[1];
    const int T = atoi(argv[2]);
    omp_set_num_threads(T);
    double t0 = now();
    Shard s;
    s.open(dir, false);
    Cols C;
    C.read(dir, false, s.h.ndocs);
    if (!s.row_events || !C.n) {
        fprintf(stderr, "near: needs rows.bin and cols.bin\n");
        return 1;
    }
    const u64 n = s.h.n, nd = s.h.ndocs;
    std::vector<NearValue> v;
    std::vector<u64> has(nd, 0);
    // the 64 most frequent values; not of session: events of one session are found by its range, and in a small segment
    // sessions would take the places of the others
    {
        std::vector<std::pair<u64, std::pair<const std::string*, u32>>> o;
        for (auto& [nm, k] : C.c)
            for (u32 i = 0; i < k.bm.size(); i++)
                if (nm != "session" && nm.size() < 24 && !k.bm[i].empty() && Near::common(k.count[i], nd, k.bm.size()))
                    o.push_back({k.count[i], {&nm, i}});
        std::sort(o.begin(), o.end(), [](auto& a, auto& b) { return a.first > b.first; });
        if (o.size() > 64)
            o.resize(64);
        for (auto& x : o) {
            NearValue y = {};
            memcpy(y.field, x.second.first->data(), x.second.first->size());
            y.code = x.second.second;
            const auto& b = C.c.at(*x.second.first).bm[y.code];
            y.hash = Near::hash(b, nd);
            const int j = (int)v.size();
            v.push_back(y);
#pragma omp parallel for schedule(static)
            for (u64 w = 0; w < (nd + 63) / 64; w++)
                for (u64 z = b[w]; z; z &= z - 1)
                    has[64 * w + __builtin_ctzll(z)] |= 1ULL << j;
        }
    }
    NearHeader h;
    h.n = n;
    h.ndocs = nd;
    h.m = v.size();
    h.n1 = (n + Near::BL - 1) / Near::BL;
    h.n2 = (h.n1 + Near::L2 - 1) / Near::L2;
    // the newest event of every block and group of every value; then only the blocks that have one are written
    std::vector<std::vector<u32>> P(h.m);
    for (auto& x : P)
        x.assign(h.n1 + h.n2, 0);
#pragma omp parallel
    {
        std::vector<u32> o(Near::BL * Near::L2 + 8);
#pragma omp for schedule(dynamic, 16)
        for (u64 g = 0; g < h.n2; g++) {
            const u64 a = g * Near::BL * Near::L2, e = std::min(n, a + Near::BL * Near::L2);
            s.row_events.docs(a, e, o.data());
            u32 up[64] = {};
            for (u64 b = a; b < e; b += Near::BL) {
                u32 mx[64] = {}, last = ~0u;
                for (u64 i = b; i < std::min(e, b + Near::BL); i++) {
                    const u32 d = o[i - a];
                    if (d == last)
                        continue;
                    last = d;
                    for (u64 z = has[d]; z; z &= z - 1) {
                        u32& x = mx[__builtin_ctzll(z)];
                        x = std::max(x, d + 1);
                    }
                }
                for (u64 j = 0; j < h.m; j++)
                    P[j][b / Near::BL] = mx[j], up[j] = std::max(up[j], mx[j]);
            }
            for (u64 j = 0; j < h.m; j++)
                P[j][h.n1 + g] = up[j];
        }
    }
    std::vector<u64> st(h.m + 1, 0);
#pragma omp parallel for schedule(dynamic, 1)
    for (u64 j = 0; j < h.m; j++)
        st[j + 1] = h.n1 - std::count(P[j].begin(), P[j].begin() + h.n1, 0u);
    for (u64 j = 0; j < h.m; j++)
        st[j + 1] += st[j];
    const u64 B = Near::bytes(h, st[h.m]);
    u8* m = big_alloc(B);
    memset(m, 0, Near::at_tops(h));
    memcpy(m, &h, sizeof h);
    memcpy(m + sizeof h, v.data(), v.size() * sizeof(NearValue));
    memcpy(m + sizeof h + v.size() * sizeof(NearValue), st.data(), st.size() * 8);
    memset(m + Near::at_tops(h) + h.m * h.n2 * 4, 0, Near::at_groups(h) - (Near::at_tops(h) + h.m * h.n2 * 4));
#pragma omp parallel for schedule(dynamic, 1)
    for (u64 j = 0; j < h.m; j++) {
        u32* top = (u32*)(m + Near::at_tops(h)) + j * h.n2;
        NearGroup* gr = (NearGroup*)(m + Near::at_groups(h)) + j * h.n2;
        u32* e = (u32*)(m + Near::at_numbers(h)) + st[j];
        u32 k = 0;
        for (u64 g = 0; g < h.n2; g++) {
            top[g] = P[j][h.n1 + g];
            gr[g] = {0, k, top[g]};
            for (u64 b = g * Near::L2; b < std::min(h.n1, (g + 1) * Near::L2); b++)
                if (P[j][b]) {
                    gr[g].has |= 1ULL << (b - g * Near::L2);
                    e[k++] = P[j][b];
                }
        }
        if (k != st[j + 1] - st[j])
            abort();
    }
    const std::string f = dir + "/near.bin";
    const int fd = ::open((f + ".tmp").c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0 || ftruncate(fd, B)) {
        fprintf(stderr, "cannot write %s\n", f.c_str());
        return 1;
    }
    ::close(fd);
    pwrite_all(f + ".tmp", m, B, std::min(T, 32));
    if (rename((f + ".tmp").c_str(), f.c_str()))
        return 1;
    printf("near.bin %.2f GB: %d values, %.1f s\n", B / 1e9, (int)h.m, now() - t0);
}
