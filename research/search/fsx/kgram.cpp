// fsx_kgram INDEX THREADS [K]
// Writes kg.bin into every shard of an fsx index (INDEX = a shard dir or a dir of shard_*): the sampled k-gram table of
// Shard::kg_search. For every block j (text bytes [jK, jK + K), K = 32 by default) the 64-bit kg_hash; entries sorted by
// hash, (the 32 hash bits below the top b << 32) | j, and a directory of 2^b buckets (top b bits of the hash, about 128
// entries per bucket) with u32 starts. 8 bytes per K text bytes (0.33x the text at K = 24) plus a small directory.
// Prints one JSON line per shard: seconds, blocks, bucket bits, bytes.
#include "fsx.hpp"
#include <dirent.h>
#include <parallel/algorithm>

using namespace fsx;

int main(int argc, char** argv) {
    setenv("FSX_RAW_TEXT", "1", 1);  // build from the raw text even when a coded copy exists
    if (argc < 3) { fprintf(stderr, "usage: fsx_kgram INDEX THREADS [K]\n"); return 1; }
    std::string idx = argv[1];
    int threads = atoi(argv[2]);
    const uint32_t K = argc > 3 ? (uint32_t)atoi(argv[3]) : 32;
    if (K % 8 || K == 0 || K > 64) { fprintf(stderr, "K must be a multiple of 8 up to 64\n"); return 1; }
    omp_set_num_threads(threads);
    std::vector<std::string> dirs;
    if (access((idx + "/hdr.bin").c_str(), F_OK) == 0) dirs.push_back(idx);
    else {
        DIR* d = opendir(idx.c_str());
        for (dirent* e; (e = readdir(d));) if (!strncmp(e->d_name, "shard_", 6)) dirs.push_back(idx + "/" + e->d_name);
        closedir(d);
        std::sort(dirs.begin(), dirs.end());
    }
    for (auto& dir : dirs) {
        unlink((dir + "/kg.bin").c_str());
        double t0 = now();
        Shard s;
        s.open(dir, false);
        if (s.text.z) { fprintf(stderr, "%s: zstd text not supported\n", dir.c_str()); return 1; }
        u64 nb = s.text.end() / K;
        if (nb >= (1ULL << 32)) { fprintf(stderr, "too many blocks\n"); return 1; }
        struct E { u64 h; uint32_t j; };
        std::vector<E> v(nb);
#pragma omp parallel for schedule(static, 1 << 16) num_threads(threads)
        for (u64 j = 0; j < nb; j++) {
            const u64 p = j * K;
            u8 buf[64];
            const auto& B = s.text.base;  // the block lies in one prepare part, or is copied across two
            const size_t pi = std::upper_bound(B.begin(), B.end(), p) - B.begin() - 1;
            const u8* a;
            if (p + K <= B[pi + 1]) a = s.text.parts[pi]->p + (p - B[pi]);
            else { std::string t; s.text.copy(p, K, t); memcpy(buf, t.data(), K); a = buf; }
            v[j] = E{kg_hash(a, K), (uint32_t)j};
        }
        const double t1 = now();
        __gnu_parallel::sort(v.begin(), v.end(), [](const E& x, const E& y) { return x.h < y.h; });
        const double t2 = now();
        u64 distinct = nb ? 1 : 0;
#pragma omp parallel for schedule(static) num_threads(threads) reduction(+ : distinct)
        for (u64 i = 1; i < nb; i++) distinct += v[i].h != v[i - 1].h;
        // a block that occurs more than LIM times is never used for candidates (the cap): LIM + 1 entries are enough to recognise it
        const u64 LIM = getenv("FSX_KG_LIM") ? strtoull(getenv("FSX_KG_LIM"), nullptr, 10) : 1024, nall = nb;
        if (LIM) {
            u64 w = 0;
            for (u64 i = 0, st = 0; i < v.size(); i++) { if (v[i].h != v[st].h) st = i; if (i - st <= LIM) v[w++] = v[i]; }
            v.resize(w); nb = w;
        }
        uint32_t b = 8;  // about 128 entries per bucket: the directory stays small (64 MB at 2e9 blocks)
        while ((1ULL << b) * 128 < nb && b < 31) b++;
        __gnu_parallel::sort(v.begin(), v.end(), [&](const E& x, const E& y) { const u64 p = x.h >> (48 - b), q = y.h >> (48 - b); return p != q ? p < q : x.j < y.j; });
        const u64 NB = 1ULL << b, sh = 64 - b;
        std::vector<uint32_t> D(NB + 1, 0);
        const u64 nf = (nb + 3) / 4 * 4;  // layout 3: u16 fingerprints (padded to 8 bytes), then u32 block numbers
        std::vector<uint16_t> fp(nf, 0);
        std::vector<uint32_t> bl(nb);
        u64 y = 0;
        for (u64 x = 0; x < NB; x++) {
            D[x] = (uint32_t)y;
            while (y < nb && (v[y].h >> sh) == x) y++;
        }
        D[NB] = (uint32_t)nb;
#pragma omp parallel for schedule(static) num_threads(threads)
        for (u64 i = 0; i < nb; i++) { fp[i] = (uint16_t)(v[i].h >> (48 - b)); bl[i] = v[i].j; }
        std::vector<E>().swap(v);
        KgHeader hd;
        hd.magic = KG_MAGIC4; hd.K = K; hd.b = b; hd.K |= LIM << 32; hd.nent = nb; hd.nblocks = nall;
        std::string tmp = dir + "/kg.bin.tmp";
        FILE* f = fopen(tmp.c_str(), "wb");
        fwrite(&hd, sizeof(hd), 1, f);
        fwrite(D.data(), 4, D.size(), f);
        const u64 pad = (8 - (D.size() * 4) % 8) % 8, z = 0;
        fwrite(&z, 1, pad, f);
        fwrite(fp.data(), 2, nf, f);
        fwrite(bl.data(), 4, nb, f);
        fclose(f);
        rename(tmp.c_str(), (dir + "/kg.bin").c_str());
        printf("{\"shard\": \"%s\", \"seconds\": %.2f, \"hash_s\": %.2f, \"sort_s\": %.2f, \"blocks\": %llu, \"distinct\": %llu, \"entries\": %llu, \"bits\": %u, \"bytes\": %llu}\n",
               dir.c_str(), now() - t0, t1 - t0, t2 - t1, (unsigned long long)nall, (unsigned long long)distinct, (unsigned long long)nb, b,
               (unsigned long long)(sizeof(hd) + D.size() * 4 + pad + nf * 2 + nb * 4));
        fflush(stdout);
    }
    return 0;
}
