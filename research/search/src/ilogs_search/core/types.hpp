// Integer names, the clock and other small things that every file uses.
#pragma once
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>

namespace ilogs_search {

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

// several strings: the alternatives of one clause of a query
typedef std::vector<std::string> Strs;

// seconds on a clock that only goes forward
static inline double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// h in [0, 2^64) to [0, n): the slot of a hash in a table of any size
static inline u64 reduce(u64 h, u64 n) {
    return (u64)(((unsigned __int128)h * n) >> 64);
}

}  // namespace ilogs_search
