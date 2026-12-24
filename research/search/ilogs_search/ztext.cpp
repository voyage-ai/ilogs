// ilogs_ztext INDEX LEVEL BLOCK DICT_KB THREADS [text|meta|both]
// Re-stores the text and/or metadata of every shard of an ilogs index (INDEX = a shard dir or a dir of shard_*) as
// independent zstd blocks of BLOCK raw bytes (NAME.zst + NAME.zix, see ZBlocks in ilogs_search.hpp), optionally with a
// zstd dictionary of DICT_KB KiB trained on blocks of the shard (NAME.zdict). The index then reads them instead of
// text.bin / meta.bin / the prepare parts (those are left in place; delete them to save the space). Prints one JSON
// line per shard and kind: raw and stored bytes, compress and dictionary-training seconds.
#include "builders.hpp"
#include "zdict.h"
#include <dirent.h>
#include <random>

using namespace ilogs_search;

static void store(const std::string& dir, const char* kind, const TextStore& src, int level, u64 B, u64 dict_kb,
                  int threads) {
    const u64 n = src.end(), nb = (n + B - 1) / B;
    std::string raw;
    raw.reserve(n);
    src.copy(0, n, raw);
    double t0 = now();
    std::string dict;
    if (dict_kb) {  // train on up to 4000 blocks spread over the shard (zstd caps a sample at 128 KiB)
        std::mt19937_64 rng(1);
        std::string samples;
        std::vector<size_t> sizes;
        u64 take = std::min<u64>(nb, 4000), sb = std::min<u64>(B, 128 << 10);
        for (u64 i = 0; i < take; i++) {
            u64 b = nb <= take ? i : rng() % nb, a = b * B, len = std::min(sb, n - a);
            samples.append(raw, a, len);
            sizes.push_back(len);
        }
        dict.resize(dict_kb << 10);
        size_t r =
            ZDICT_trainFromBuffer(dict.data(), dict.size(), samples.data(), sizes.data(), (unsigned)sizes.size());
        if (ZDICT_isError(r)) {
            fprintf(stderr, "dict: %s\n", ZDICT_getErrorName(r));
            dict.clear();
        } else
            dict.resize(r);
    }
    double t1 = now();
    ZSTD_CDict* cd = dict.empty() ? nullptr : ZSTD_createCDict(dict.data(), dict.size(), level);
    std::vector<std::string> out(nb);
#pragma omp parallel num_threads(threads)
    {
        ZSTD_CCtx* cc = ZSTD_createCCtx();
#pragma omp for schedule(dynamic, 64)
        for (u64 b = 0; b < nb; b++) {
            u64 a = b * B, len = std::min(B, n - a);
            out[b].resize(ZSTD_compressBound(len));
            size_t r = cd ? ZSTD_compress_usingCDict(cc, out[b].data(), out[b].size(), raw.data() + a, len, cd)
                          : ZSTD_compressCCtx(cc, out[b].data(), out[b].size(), raw.data() + a, len, level);
            if (ZSTD_isError(r))
                abort();
            out[b].resize(r);
        }
        ZSTD_freeCCtx(cc);
    }
    if (cd)
        ZSTD_freeCDict(cd);
    double t2 = now();
    std::string base = dir + "/" + kind;
    std::vector<u64> ix = {B, n, nb, (u64)dict.size()};
    u64 o = 0;
    for (u64 b = 0; b < nb; b++) {
        ix.push_back(o);
        o += out[b].size();
    }
    ix.push_back(o);
    FILE* f = fopen((base + ".zst").c_str(), "wb");
    for (auto& x : out)
        fwrite(x.data(), 1, x.size(), f);
    fclose(f);
    if (!dict.empty()) {
        f = fopen((base + ".zdict").c_str(), "wb");
        fwrite(dict.data(), 1, dict.size(), f);
        fclose(f);
    }
    // written last: its presence switches the index to the blocks. It appears whole: other builders open the segment
    // meanwhile
    f = fopen((base + ".zix.tmp").c_str(), "wb");
    fwrite(ix.data(), 8, ix.size(), f);
    fclose(f);
    rename((base + ".zix.tmp").c_str(), (base + ".zix").c_str());
    printf("{\"shard\": \"%s\", \"kind\": \"%s\", \"raw\": %llu, \"stored\": %llu, \"blocks\": %llu, \"dict\": %zu, "
           "\"train_s\": %.3f, \"compress_s\": %.3f}\n",
           dir.c_str(), kind, (unsigned long long)n, (unsigned long long)(o + ix.size() * 8 + dict.size()),
           (unsigned long long)nb, dict.size(), t1 - t0, t2 - t1);
    fflush(stdout);
}

int main(int argc, char** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: ilogs_ztext INDEX LEVEL BLOCK DICT_KB THREADS [text|meta|both]\n");
        return 1;
    }
    std::string idx = argv[1], what = argc > 6 ? argv[6] : "both";
    int level = atoi(argv[2]), threads = atoi(argv[5]);
    u64 B = strtoull(argv[3], nullptr, 10), dict_kb = strtoull(argv[4], nullptr, 10);
    std::vector<std::string> dirs;
    if (access((idx + "/hdr.bin").c_str(), F_OK) == 0)
        dirs.push_back(idx);
    else {
        DIR* d = opendir(idx.c_str());
        for (dirent* e; (e = readdir(d));)
            if (!strncmp(e->d_name, "shard_", 6))
                dirs.push_back(idx + "/" + e->d_name);
        closedir(d);
        std::sort(dirs.begin(), dirs.end());
    }
    // shards in parallel (reading and writing a shard is serial), blocks of a shard over the remaining threads
    const int outer = std::max(1, std::min<int>(threads, (int)dirs.size())), inner = std::max(1, threads / outer);
    omp_set_max_active_levels(2);
#pragma omp parallel for schedule(dynamic, 1) num_threads(outer)
    for (size_t di = 0; di < dirs.size(); di++) {
        const std::string& dir = dirs[di];
        for (const char* k : {"text", "meta"}) {  // remove earlier blocks so the shard opens its uncompressed source
            if (what != "both" && what != k)
                continue;
            for (const char* ext : {".zix", ".zst", ".zdict"})
                unlink((dir + "/" + k + ext).c_str());
        }
        Shard s;
        s.open(dir, false);
        if (what == "both" || what == "text")
            store(dir, "text", s.text, level, B, dict_kb, inner);
        if (what == "both" || what == "meta")
            store(dir, "meta", s.meta, level, B, dict_kb, inner);
    }
    return 0;
}
