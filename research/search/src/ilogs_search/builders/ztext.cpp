// ilogs_ztext INDEX LEVEL BLOCK DICT_KB THREADS [text|meta|both]
// Re-stores the text and/or metadata of every shard of an ilogs index (INDEX = a shard dir or a dir of shard_*) as
// independent zstd blocks of BLOCK raw bytes (NAME.zst + NAME.zix, see ZBlocks in ilogs_search.hpp), optionally with a
// zstd dictionary of DICT_KB KiB trained on blocks of the shard (NAME.zdict). The index then reads them instead of
// text.bin / meta.bin / the prepare parts (those are left in place; delete them to save the space, then `ilogs_check
// write SEGMENT`: sums.bin names them). Prints one JSON line per shard and kind: raw and stored bytes, compress and
// dictionary-training seconds.
#include "builders.hpp"
#include "zdict.h"
#include <dirent.h>
#include <random>

using namespace ilogs_search;

static void store(const std::string& dir, const char* kind, const TextStore& src, int level, u64 B, u64 dict_kb,
                  int threads) {
    const u64 n = src.end(), nb = (n + B - 1) / B;
    double t0 = now();
    std::string dict;
    if (dict_kb) {  // train on up to 4000 blocks spread over the shard (zstd caps a sample at 128 KiB)
        std::mt19937_64 rng(1);
        std::string samples;
        std::vector<size_t> sizes;
        u64 take = std::min<u64>(nb, 4000), sb = std::min<u64>(B, 128 << 10);
        for (u64 i = 0; i < take; i++) {
            u64 b = nb <= take ? i : rng() % nb, a = b * B, len = std::min(sb, n - a);
            src.copy(a, len, samples);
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
    // RUN blocks at a time are read and compressed: with short events the metadata are longer than the text, and all
    // of them at once took twice their size in memory
    constexpr u64 RUN = 256;
    std::vector<std::string> out((nb + RUN - 1) / RUN);
    std::vector<uint32_t> size(nb);
#pragma omp parallel num_threads(threads)
    {
        ZSTD_CCtx* cc = ZSTD_createCCtx();
        std::string raw, all;
#pragma omp for schedule(dynamic, 1)
        for (u64 r = 0; r < out.size(); r++) {
            const u64 first = r * RUN * B;
            raw.clear();
            all.clear();
            src.copy(first, std::min(RUN * B, n - first), raw);
            for (u64 b = r * RUN; b < std::min(nb, (r + 1) * RUN); b++) {
                const u64 a = b * B - first, len = std::min<u64>(B, raw.size() - a), at = all.size();
                all.resize(at + ZSTD_compressBound(len));
                const size_t z =
                    cd ? ZSTD_compress_usingCDict(cc, all.data() + at, all.size() - at, raw.data() + a, len, cd)
                       : ZSTD_compressCCtx(cc, all.data() + at, all.size() - at, raw.data() + a, len, level);
                if (ZSTD_isError(z))
                    abort();
                size[b] = (uint32_t)z;
                all.resize(at + z);
            }
            out[r].assign(all.data(), all.size());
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
        o += size[b];
    }
    ix.push_back(o);
    const FilePieces blocks(base + ".zst", 0);
    u64 at = 0;
    for (auto& x : out) {
        blocks.put(x.data(), x.size(), at);
        at += x.size();
    }
    blocks.close();
    if (!dict.empty())
        write_whole(base + ".zdict", dict.data(), dict.size(), 1);
    // written last: its presence switches the index to the blocks. It appears whole: other builders open the segment
    // meanwhile
    write_whole(base + ".zix", ix.data(), ix.size() * 8, 1);
    printf("{\"shard\": \"%s\", \"kind\": \"%s\", \"raw\": %llu, \"stored\": %llu, \"blocks\": %llu, \"dict\": %zu, "
           "\"train_s\": %.3f, \"compress_s\": %.3f}\n",
           dir.c_str(), kind, (unsigned long long)n, (unsigned long long)(o + ix.size() * 8 + dict.size()),
           (unsigned long long)nb, dict.size(), t1 - t0, t2 - t1);
    fflush(stdout);
}

#include "archive.hpp"
#include "meta_runs.hpp"

// meta.zix is written last: those who open the segment before read the prepared metadata
static void store_meta(const std::string& dir, const Shard& s, int level, u64 B, u64 dict_kb, int threads) {
    const double t = now();
    TextStore runs;
    std::string lines;
    const bool less = meta_runs(dir, s, lines, threads);
    if (less) {
        auto* r = new Region();
        r->p = (u8*)lines.data();
        r->n = lines.size();
        runs.parts = {r};
        runs.base = {0, r->n};
    }
    printf("metadata runs %d secs %.3f\n", less, now() - t);
    store(dir, "meta", less ? runs : s.meta, level, B, dict_kb, threads);
    if (less)  // the bytes are of `lines`
        runs.parts[0]->p = nullptr, runs.parts[0]->n = 0;
}

int main(int argc, char** argv) {
    if (argc == 4 && !strcmp(argv[1], "unpack")) {
        const std::string dir = argv[2];
        if (access((dir + "/text.eix").c_str(), F_OK) || !access(argv[3], F_OK))
            throw std::runtime_error("expected an archive and a new output file");
        Shard s;
        s.dir = dir;
        s.read_header(dir);
        s.read_docs(true);
        s.open_text(true);
        if (s.text.parts.size() != 1 || s.text.end() != s.h.n - 1)
            throw std::runtime_error("missing event text");
        const int fd = open(argv[3], O_CREAT | O_EXCL | O_WRONLY, 0600);
        if (fd < 0)
            throw std::runtime_error("cannot create event text output");
        for (u64 done = 0; done < s.text.end();) {
            const ssize_t wrote = write(fd, s.text.addr(done), std::min<u64>(64 << 20, s.text.end() - done));
            if (wrote <= 0) {
                close(fd);
                unlink(argv[3]);
                throw std::runtime_error("failed event text write");
            }
            done += wrote;
        }
        if (close(fd)) {
            unlink(argv[3]);
            throw std::runtime_error("failed event text close");
        }
        return 0;
    }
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
    if (what != "meta")
        for (const auto& dir : dirs)
            if (!access((dir + "/text.eix").c_str(), F_OK) || !access((dir + "/text.ev").c_str(), F_OK))
                throw std::runtime_error("there is already an event archive in " + dir);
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
            if (!strcmp(k, "meta"))
                unlink((dir + MetaRuns::name()).c_str());
        }
        Shard s;
        s.open(dir, false);
        if (what == "archive")
            archive_events(dir, s, inner);
        else if (what == "both" || what == "text")
            store(dir, "text", s.text, level, B, dict_kb, inner);
        if (what == "both" || what == "meta")
            store_meta(dir, s, level, B, dict_kb, inner);
    }
    return 0;
}
