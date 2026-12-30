// Rows of short strings, so that a backward search starts with its last bytes done (ilogs_qtab):
//   q3.bin  [lo, hi) of every 2-byte string (65536 pairs), then of every 3-byte string (2^24 pairs); the index of a
//           string is its bytes in text order
//   q8.bin  [lo, hi) of every 4- to 8-byte string with at least T rows (ILOGS_Q8_T), open addressing by the hash of
//           (bytes, length)
#pragma once
#include "core/files.hpp"

namespace ilogs_search {

constexpr u64 Q8_MAGIC = 0x3138717874737866ULL;   // slot = hash & (nslots - 1)
constexpr u64 Q8_MAGIC2 = 0x3238717874737866ULL;  // slot = reduce(hash, nslots): a table of any size
struct Q8Slot {
    u64 kb;
    uint32_t len, pad;  // len 0: empty slot
    u64 lo, hi;
};
struct Q8Header {
    u64 magic = Q8_MAGIC, nslots = 0, nent = 0, thresh = 0;
};
static inline u64 q8_key(const u8* p, uint32_t len) {
    u64 k = 0;
    memcpy(&k, p, len);
    return k;
}
static inline u64 q8_hash(u64 kb, uint32_t len) {
    u64 h = (kb ^ ((u64)len << 59)) * 0x9E3779B97F4A7C15ULL;
    return h ^ (h >> 31);
}

struct PrefixTables {
    Region q3_file, q8_file;
    const u64* two = nullptr;
    const u64* three = nullptr;
    const Q8Header* q8 = nullptr;
    const Q8Slot* q8_slots = nullptr;

    void open(const std::string& dir, bool ram) {
        if (access((dir + "/q8.bin").c_str(), F_OK) == 0) {
            q8_file.open_file(dir + "/q8.bin", ram);
            q8 = (const Q8Header*)q8_file.held(0, sizeof(Q8Header));
            if (q8->magic != Q8_MAGIC && q8->magic != Q8_MAGIC2)
                throw std::runtime_error(Region::unfit(dir + "/q8.bin"));
            q8_slots = (const Q8Slot*)(q8_file.p + sizeof(Q8Header));
        }
        if (access((dir + "/q3.bin").c_str(), F_OK) == 0) {
            q3_file.open_file(dir + "/q3.bin", ram);
            two = (const u64*)q3_file.p;
            three = two + 2 * 65536;
        }
    }

    // rows of the last 3 bytes of q[0, m), at most
    u64 last3(const u8* q, size_t m) const {
        const u64 g = ((u64)q[m - 3] << 16) | ((u64)q[m - 2] << 8) | q[m - 1];
        return three ? three[2 * g + 1] - three[2 * g] : ~0ULL;
    }
    // the rows of q[0, m) itself, 2 or 3 bytes; false: no table
    bool rows(const u8* q, size_t m, u64& n) const {
        if (m == 2 && two) {
            const u64* const p = two + 2 * ((u64)q[0] << 8 | q[1]);
            n = p[1] - p[0];
            return true;
        }
        if (m == 3 && three) {
            n = last3(q, 3);
            return true;
        }
        return false;
    }
    // The longest end of q[0, m) that a table lists: its rows [lo, hi) and its length; 0: none (m < 2 or no tables).
    inline size_t find(const u8* q, size_t m, u64& lo, u64& hi) const {
        if (q8 && g_params.q8 && m >= 4) {  // ends of 8 to 4 bytes, all slots fetched at once
            const uint32_t longest = (uint32_t)std::min<size_t>(m, 8);
            u64 kb[9], sl[9];
            const u64 ns = q8->nslots;
            const bool any = q8->magic == Q8_MAGIC2;
            for (uint32_t L = longest; L >= 4; L--) {
                kb[L] = q8_key(q + m - L, L);
                sl[L] = any ? reduce(q8_hash(kb[L], L), ns) : q8_hash(kb[L], L) & (ns - 1);
                hint(q8_slots + sl[L]);
            }
            for (uint32_t L = longest; L >= 4; L--) {
                for (u64 x = sl[L];; x = x + 1 == ns ? 0 : x + 1) {
                    const Q8Slot& z = q8_slots[x];
                    if (!z.len)
                        break;
                    if (z.len == L && z.kb == kb[L]) {
                        lo = z.lo;
                        hi = z.hi;
                        return L;
                    }
                }
            }
        }
        if (three && m >= 3) {
            const u64 g = ((u64)q[m - 3] << 16) | ((u64)q[m - 2] << 8) | q[m - 1];
            lo = three[2 * g];
            hi = three[2 * g + 1];
            return 3;
        }
        if (two && m >= 2) {
            const u64 g = ((u64)q[m - 2] << 8) | q[m - 1];
            lo = two[2 * g];
            hi = two[2 * g + 1];
            return 2;
        }
        return 0;
    }
};

}  // namespace ilogs_search
