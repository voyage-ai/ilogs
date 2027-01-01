// Fields needed in full on every open. Store as concatenated independent zstd
// frames, leaving uncompressed files alone when this would save little space.
#pragma once
#include "core/files.hpp"
#include <fstream>
#include <zstd.h>

namespace ilogs_search {

struct ColumnFile {
    static constexpr u64 BLOCK = 1 << 20;
    static bool packed(const std::string& base) { return !access((base + ".zcol").c_str(), F_OK); }
    static void read(const std::string& base, Region& output, bool ram) {
        if (!packed(base)) {
            output.open_whole(base + ".bin", ram);
            return;
        }
        if (!access((base + ".bin").c_str(), F_OK))
            throw std::runtime_error("ambiguous columns " + base);
        Region source;
        source.open_whole(base + ".zcol", ram);
        const auto bad = [&] {
            return std::runtime_error("invalid column frames " + base);
        };
        std::ifstream spec(base + ".txt");
        std::string key, type;
        u64 pos, count, values, size = 0;
        while (spec >> key >> type >> pos >> count >> values) {
            const u64 w = type == "uint8" ? 1 : type == "uint16" ? 2 : 4;
            if (pos >= (1ULL << 40) || count >= (1ULL << 38))
                throw bad();
            size = std::max(size, pos + w * count);
        }
        if (!size || size <= source.n || !spec.eof())
            throw bad();
        std::vector<u64> at{0};
        for (u64 start = 0; start < size; start += BLOCK) {
            const u64 left = source.n - at.back();
            if (!left)
                throw bad();
            const u8* p = source.p + at.back();
            const size_t z = ZSTD_findFrameCompressedSize(p, left);
            if (ZSTD_isError(z) || !z || z > left || ZSTD_getFrameContentSize(p, z) != std::min(BLOCK, size - start))
                throw bad();
            at.push_back(at.back() + z);
        }
        if (at.back() != source.n)
            throw bad();
        output.p = big_alloc(output.n = size);
        u64 errors = 0;
        const int threads = (int)std::min<u64>(16, at.size() - 1);
#pragma omp parallel num_threads(threads) reduction(+ : errors)
        {
            auto* ctx = ZSTD_createDCtx();
#pragma omp for schedule(dynamic, 2)
            for (u64 j = 0; j < at.size() - 1; ++j) {
                const u64 start = j * BLOCK, n = std::min(BLOCK, size - start);
                errors +=
                    !ctx || ZSTD_decompressDCtx(ctx, output.p + start, n, source.p + at[j], at[j + 1] - at[j]) != n;
            }
            ZSTD_freeDCtx(ctx);
        }
        if (errors)
            throw bad();
    }
};

}  // namespace ilogs_search
