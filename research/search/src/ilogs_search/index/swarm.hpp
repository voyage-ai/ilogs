// The columns run, agent, .. of a segment (LAYOUT.md, made by sessions.py), absent if the logs name none. Few events
// have values, and neighbors mostly share them. So the file keeps blocks of 256 events: a code for a block that has one
// code throughout, all codes otherwise. In memory a column is a plain array like those of cols.bin, so filters and
// groups run the same code at the same speed. Pages without any value are never written and take no memory.
#pragma once
#include "index/strings.hpp"
#include <sys/mman.h>
namespace ilogs_search {
struct SwarmColumn {
    static constexpr u64 BLOCK = 256;   // events
    static constexpr u32 STORED = ~0u;  // in place of a code: the block has several and is stored
    u8* p = nullptr;
    u64 bytes = 0;  // 0: of open.bin
    explicit SwarmColumn(const u8* p) : p((u8*)p) {}

    // file: a u32 per block, then the stored blocks one after another
    SwarmColumn(const u8* file, const u8* end, u64 ndocs, int width) : bytes(blocks_of(ndocs) * BLOCK * width + 64) {
        const u64 blocks = blocks_of(ndocs);
        const u32* code = (const u32*)file;
        const u8* stored = file + 4 * blocks;
        if (stored > end)
            throw std::runtime_error("swarm.bin is too short");
        if (stored + std::count(code, code + blocks, STORED) * BLOCK * width > end)
            throw std::runtime_error("swarm.bin is too short");
        void* m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (m == MAP_FAILED)
            throw std::runtime_error("no memory for swarm.bin");
        madvise(m, bytes, MADV_NOHUGEPAGE);  // a huge page would take memory for blocks without values
        p = (u8*)m;
        for (u64 b = 0; b < blocks; b++) {
            u8* to = p + b * BLOCK * width;
            if (code[b] == STORED) {
                memcpy(to, stored, BLOCK * width);
                stored += BLOCK * width;
            } else if (code[b]) {
                fill(to, code[b], width);
            }
        }
    }
    ~SwarmColumn() {
        if (bytes)
            munmap(p, bytes);
    }
    SwarmColumn(const SwarmColumn&) = delete;
    SwarmColumn& operator=(const SwarmColumn&) = delete;

private:
    static u64 blocks_of(u64 ndocs) { return (ndocs + BLOCK - 1) / BLOCK; }
    static void fill(u8* to, u32 code, int width) {
        if (width == 1)
            std::fill_n(to, BLOCK, (u8)code);
        else if (width == 2)
            std::fill_n((uint16_t*)to, BLOCK, (uint16_t)code);
        else
            std::fill_n((u32*)to, BLOCK, code);
    }
};
}  // namespace ilogs_search
