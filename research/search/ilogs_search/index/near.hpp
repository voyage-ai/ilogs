// near.bin (optional, ilogs_heavy): for every common value of a field the newest event with it in every 1024 rows of
// the text index. The newest events of a string with that value are then in the few blocks whose number is highest; the
// events of their rows (rows.hpp) are all that is read. Many blocks have no event with the value, and they lie together
// (strings of logs that never have it), so only the numbers of the other blocks are stored: per 64 blocks a bitmap of
// the blocks that have a number and where its numbers start. Included by query.hpp
// File: header, the values, the numbers stored before every value (u64, m + 1); then for every value the newest event
// of every 64 blocks (u32), for every value its groups, and the numbers of all values.
#pragma once
#include "core/types.hpp"
namespace ilogs_search {
struct NearHeader {
    u64 magic = MAGIC, n = 0, ndocs = 0, m = 0, n1 = 0, n2 = 0, pad[2] = {};
    static constexpr u64 MAGIC = 0x324E5241454E5146ULL;
};
struct NearValue {
    char field[24];
    u64 code, hash;
};  // hash: of the events with the value, so that a table that belongs to other fields is not used
struct NearGroup {
    u64 has;  // the blocks of the group with a number
    u32 at;   // its first number, among those of the value
    u32 top;  // the highest of them
};
// the table of one value
struct NearCol {
    const u32* top = nullptr;  // per group
    const NearGroup* g = nullptr;
    const u32* e = nullptr;  // the numbers
    explicit operator bool() const { return top; }
    u32 at(u64 block) const {
        const NearGroup& y = g[block / 64];
        const u64 bit = 1ULL << (block & 63);
        return y.has & bit ? e[y.at + __builtin_popcountll(y.has & (bit - 1))] : 0;
    }
};
struct Near {
    static constexpr u64 BL = 1024, L2 = 64;  // rows of a block; blocks of a group. A number: event + 1, 0: none
    static const u64* starts(const NearHeader& h) { return (const u64*)((const NearValue*)(&h + 1) + h.m); }
    static u64 at_tops(const NearHeader& h) {
        return (sizeof(NearHeader) + h.m * sizeof(NearValue) + (h.m + 1) * 8 + 63) / 64 * 64;
    }
    static u64 at_groups(const NearHeader& h) { return (at_tops(h) + h.m * h.n2 * 4 + 63) / 64 * 64; }
    static u64 at_numbers(const NearHeader& h) { return at_groups(h) + h.m * h.n2 * sizeof(NearGroup); }
    static u64 bytes(const NearHeader& h, u64 numbers) { return at_numbers(h) + 4 * numbers; }
    static NearCol col(const NearHeader& h, u64 i) {
        const u8* p = (const u8*)&h;
        return {(const u32*)(p + at_tops(h)) + i * h.n2, (const NearGroup*)(p + at_groups(h)) + i * h.n2,
                (const u32*)(p + at_numbers(h)) + starts(h)[i]};
    }
    static u64 hash(const std::vector<u64>& b, u64 n) {
        u64 x = n;
        for (u64 i = 0; i < (n + 63) / 64; i++)
            x = (x ^ b[i]) * 0x9E3779B97F4A7C15ULL, x ^= x >> 29;
        return x;
    }
    static bool common(u64 count, u64 n, size_t values) {
        return count && count <= n / 2 && (count >= n / 256 + 1 || values <= 32);
    }  // rarer: the list of its events; more frequent: the newest event of 64 rows mostly has it
};
}  // namespace ilogs_search
