// fsx_qtab INDEX THREADS
// Writes q3.bin into every shard of an fsx index (INDEX = a shard dir or a dir of shard_*): the [lo, hi) row range of every
// 2-byte and 3-byte prefix (u64 pairs: 65536 for 2 bytes, then 2^24 for 3 bytes, index = bytes in text order), computed
// with one backward-search step per present 2-byte suffix and one per 3-byte extension. A query then starts 3 bytes in
// (the widest, most expensive steps). 268 MB per shard. Prints one JSON line per shard: seconds and nonempty entries.
#include "fsx.hpp"
#include <dirent.h>

using namespace fsx;

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: fsx_qtab INDEX THREADS\n"); return 1; }
    std::string idx = argv[1];
    int threads = atoi(argv[2]);
    std::vector<std::string> dirs;
    if (access((idx + "/hdr.bin").c_str(), F_OK) == 0) dirs.push_back(idx);
    else {
        DIR* d = opendir(idx.c_str());
        for (dirent* e; (e = readdir(d));) if (!strncmp(e->d_name, "shard_", 6)) dirs.push_back(idx + "/" + e->d_name);
        closedir(d);
        std::sort(dirs.begin(), dirs.end());
    }
    for (auto& dir : dirs) {
        unlink((dir + "/q3.bin").c_str());  // the shard must open without them
        unlink((dir + "/q8.bin").c_str());
        double t0 = now();
        Shard s;
        s.open(dir, false);
        const u64 N2 = 65536, N3 = 1ull << 24;
        std::vector<u64> T((N2 + N3) * 2, 0);
        u64* Q2 = T.data();
        u64* Q3 = Q2 + 2 * N2;
        u64 nz = 0;
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads) reduction(+ : nz)
        for (u64 g = 0; g < N2; g++) {  // g = (y << 8) | z: suffix y z
            const u8 y = g >> 8, z = g & 255;
            u64 lo = s.h.C[z], hi = s.h.C[z + 1];
            if (lo >= hi) continue;
            s.bstep(y, lo, hi);
            if (lo >= hi) continue;
            Q2[2 * g] = lo; Q2[2 * g + 1] = hi;
            for (int x = 0; x < 256; x++) {
                u64 a = lo, b = hi;
                s.bstep((u8)x, a, b);
                if (a < b) { const u64 g3 = ((u64)x << 16) | g; Q3[2 * g3] = a; Q3[2 * g3 + 1] = b; nz++; }
            }
        }
        std::string tmp = dir + "/q3.bin.tmp";
        FILE* f = fopen(tmp.c_str(), "wb");
        fwrite(T.data(), 8, T.size(), f);
        fclose(f);
        rename(tmp.c_str(), (dir + "/q3.bin").c_str());
        // q8.bin: strings of 4..8 bytes with at least T rows, found by extending every such 3-byte string to the left
        const u64 T8 = getenv("FSX_Q8_T") ? strtoull(getenv("FSX_Q8_T"), nullptr, 10) : 65536;
        u64 n8 = 0;
        double t8 = now();
        if (T8) {
            struct Ent { u64 kb; uint32_t len; u64 lo, hi; };
            std::vector<std::vector<Ent>> per(threads);
#pragma omp parallel for schedule(dynamic, 64) num_threads(threads)
            for (u64 g3 = 0; g3 < N3; g3++) {
                if (Q3[2 * g3 + 1] - Q3[2 * g3] < T8) continue;
                auto& out = per[omp_get_thread_num()];
                struct St { u8 b[8]; uint32_t len; u64 lo, hi; };
                std::vector<St> stk;
                St s0{}; s0.b[5] = (u8)(g3 >> 16); s0.b[6] = (u8)(g3 >> 8); s0.b[7] = (u8)g3; s0.len = 3;  // right-aligned
                s0.lo = Q3[2 * g3]; s0.hi = Q3[2 * g3 + 1];
                stk.push_back(s0);
                while (!stk.empty()) {
                    St c = stk.back(); stk.pop_back();
                    if (c.len == 8) continue;
                    for (int x = 0; x < 256; x++) {
                        u64 a = c.lo, b = c.hi;
                        s.bstep((u8)x, a, b);
                        if (b - a < T8) continue;
                        St d = c; d.len++; d.b[8 - d.len] = (u8)x; d.lo = a; d.hi = b;
                        out.push_back({q8_key(d.b + 8 - d.len, d.len), d.len, a, b});
                        stk.push_back(d);
                    }
                }
            }
            for (auto& v : per) n8 += v.size();
            u64 ns = 1024;
            ns = std::max<u64>(ns, n8 + n8 / 3);  // load 0.75
            std::vector<u8> buf(sizeof(Q8Header) + ns * sizeof(Q8Slot), 0);
            Q8Header* H = (Q8Header*)buf.data();
            *H = Q8Header{}; H->magic = Q8_MAGIC2; H->nslots = ns; H->nent = n8; H->thresh = T8;
            Q8Slot* S = (Q8Slot*)(buf.data() + sizeof(Q8Header));
            for (auto& v : per)
                for (auto& e : v) {
                    u64 x = reduce(q8_hash(e.kb, e.len), ns);
                    while (S[x].len) x = x + 1 == ns ? 0 : x + 1;
                    S[x] = Q8Slot{e.kb, e.len, 0, e.lo, e.hi};
                }
            std::string t2 = dir + "/q8.bin.tmp";
            FILE* g = fopen(t2.c_str(), "wb");
            fwrite(buf.data(), 1, buf.size(), g);
            fclose(g);
            rename(t2.c_str(), (dir + "/q8.bin").c_str());
        }
        printf("{\"shard\": \"%s\", \"seconds\": %.2f, \"nonempty3\": %llu, \"q8_entries\": %llu, \"q8_s\": %.2f}\n", dir.c_str(),
               now() - t0, (unsigned long long)nz, (unsigned long long)n8, now() - t8);
        fflush(stdout);
    }
    return 0;
}
