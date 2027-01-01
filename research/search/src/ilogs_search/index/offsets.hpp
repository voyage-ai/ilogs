// Starts of the events in text and metadata. A group stores the low
// 16 bits directly. Bit j marks a carry into the upper bits between
// entries j and j+1. Very large gaps use a full-width group instead.
#pragma once
#include "core/files.hpp"
namespace ilogs_search {

struct OffsetView {
    static constexpr u64 MAGIC = 0x314166666f786469ULL;
    static constexpr u64 WIDE = 1ULL << 63, GROUP = 64;
    struct Head {
        u64 magic = MAGIC, count = 0, wide = 0, maximum = 0, raw_sum = 0, zero[3] = {};
    };
    struct Block {
        u64 base, carries;
        u16 low[GROUP];
    };
    static_assert(sizeof(Head) == 64 && sizeof(Block) == 144);
    const u64* plain = nullptr;
    const Block* blocks = nullptr;
    const u64* extra = nullptr;
    u64 count = 0, wide = 0, maximum = 0;

    SumsFile logical{};
    static u32 checksum(const u64* p, u64 n) {
        const u64 bytes = n * sizeof(u64);
        std::vector<u32> crc(Sums::pages(bytes));
        const int threads = (int)std::min<u64>(16, 1 + n / (1 << 19));
#pragma omp parallel for schedule(static) num_threads(threads)
        for (u64 i = 0; i < crc.size(); i++)
            crc[i] = page_sum((const u8*)p + i * SUM_PAGE, std::min(SUM_PAGE, bytes - i * SUM_PAGE));
        return Sums::of_many(crc.data(), 4 * crc.size());
    }

    static u64 groups(u64 n) { return (n + GROUP - 1) / GROUP; }
    static u64 length(u64 n, u64 w) { return sizeof(Head) + groups(n) * sizeof(Block) + w * GROUP * sizeof(u64); }
    void operator=(const u64* p) { plain = p; }
    void bind(const Region& file, u64 n, u64 limit) {
        if (file.n < sizeof(Head) || n > (1ULL << 40))
            throw std::runtime_error("short event offsets");
        also_read(file.p);
        const auto& h = *(const Head*)file.p;
        if (h.magic != MAGIC || !n || h.count != n || h.wide > groups(n) || h.maximum > limit ||
            h.raw_sum > UINT32_MAX || file.n != length(n, h.wide))
            throw std::runtime_error("invalid event offset table");
        plain = nullptr;
        count = n;
        wide = h.wide;
        maximum = h.maximum;
        logical.size = n * sizeof(u64);
        logical.all = (u32)h.raw_sum;
        blocks = (const Block*)(file.p + sizeof(Head));
        extra = (const u64*)(blocks + groups(n));
    }
    const void* address(u64 i) const { return plain ? (const void*)(plain + i) : (const void*)(blocks + i / GROUP); }
    u64 operator[](u64 i) const {
        if (plain) {
            also_read(plain + i);
            return plain[i];
        }
        if (i >= count)
            throw std::runtime_error("event offset outside table");
        const auto& b = blocks[i / GROUP];
        const u32 j = i % GROUP;
        also_read(&b);
        u64 value;
        if (b.base & WIDE) {
            const u64 k = b.base & ~WIDE;
            if (k >= wide)
                throw std::runtime_error("invalid wide event offset");
            const u64* p = extra + k * GROUP + j;
            also_read(p);
            value = *p;
        } else {
            also_read(b.low + j);
            value = b.base + ((u64)__builtin_popcountll(_bzhi_u64(b.carries, j)) << 16) + b.low[j];
        }
        if (value > maximum)
            throw std::runtime_error("invalid event offset");
        return value;
    }
    void expand(Region& out, bool strict = false) const {
        out.n = count * sizeof(u64);
        out.p = big_alloc(out.n);
        u64* to = (u64*)out.p;
        u64 bad = 0;
        const int threads = (int)std::min<u64>(16, 1 + count / (1 << 19));
#pragma omp parallel for schedule(static) num_threads(threads) reduction(+ : bad)
        for (u64 k = 0; k < groups(count); k++) {
            const Block& b = blocks[k];
            const u64 from = k * GROUP, n = std::min<u64>(GROUP, count - from);
            if (b.base & WIDE) {
                const u64 where = b.base & ~WIDE;
                if (where >= wide) {
                    bad++;
                    continue;
                }
                memcpy(to + from, extra + where * GROUP, n * sizeof(u64));
            } else {
                bad += (b.base & 65535) != 0;
                for (u32 j = 0; j < n; j++)
                    to[from + j] = b.base + ((u64)__builtin_popcountll(_bzhi_u64(b.carries, j)) << 16) + b.low[j];
            }
            for (u32 j = 1; j < n; j++)
                bad += strict ? to[from + j] <= to[from + j - 1] : to[from + j] < to[from + j - 1];
        }
        for (u64 i = GROUP; i < count; i += GROUP)
            bad += strict ? to[i] <= to[i - 1] : to[i] < to[i - 1];
        if (bad || to[0] || to[count - 1] != maximum || checksum(to, count) != logical.all)
            throw std::runtime_error("invalid decoded offsets");
    }
    // Builders and tiny segments still have ordinary u64 arrays.
    // Metadata uses the packed form. Text always needs an array.
    static SumsFile read(const std::string& path, Region& file, u64 n, u64 limit, bool ram, bool whole,
                         OffsetView* metadata = nullptr, bool strict = false) {
        if (n > (1ULL << 40))
            throw std::runtime_error("too many event offsets");
        SumsFile logical{};
        const u64 bytes = file_size(path);
        if (bytes > n * sizeof(u64))
            throw std::runtime_error("long event offsets");
        if (bytes == n * sizeof(u64)) {
            if (whole)
                file.open_whole(path, ram);
            else
                file.open_file(path, ram);
            if (n && *(const u64*)file.p)
                throw std::runtime_error("invalid initial event offset");
        } else if (metadata) {
            file.open_file(path, ram);
            metadata->bind(file, n, limit);
            return metadata->logical;
        } else {
            Region encoded;
            encoded.open_whole(path, ram);
            OffsetView view;
            view.bind(encoded, n, limit);
            view.expand(file, strict);
            logical = view.logical;
        }
        if (metadata)
            *metadata = (const u64*)file.p;
        return logical;
    }
};

}  // namespace ilogs_search
