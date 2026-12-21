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
        unlink((dir + "/q3.bin").c_str());  // the shard must open without it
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
        printf("{\"shard\": \"%s\", \"seconds\": %.2f, \"nonempty3\": %llu}\n", dir.c_str(), now() - t0, (unsigned long long)nz);
        fflush(stdout);
    }
    return 0;
}
