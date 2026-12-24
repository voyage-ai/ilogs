// near.bin (optional, ilogs_near): for every common value of a field the newest event with it in every 1024 rows of the
// text index. The newest events of a string with that value are then in the few blocks whose number is highest; the
// events of their rows (rows.hpp) are all that is read. Included by query.hpp
#pragma once
#include "core/types.hpp"
namespace ilogs_search {
struct NearHeader {
    u64 magic = MAGIC, n = 0, ndocs = 0, m = 0, n1 = 0, n2 = 0;
    static constexpr u64 MAGIC = 0x314E5241454E5146ULL;
};
struct NearValue {
    char field[24];
    u64 code, hash;
};  // hash: of the events with the value, so that a table that belongs to other fields is not used
struct Near {
    static constexpr u64 BL = 1024, L2 = 64;  // rows of a block; blocks of an upper one. A number: event + 1, 0: none
    static u64 at(const NearHeader& h, u64 i) {
        return (sizeof(NearHeader) + h.m * sizeof(NearValue) + 63) / 64 * 64 + i * 4 * (h.n1 + h.n2);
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
