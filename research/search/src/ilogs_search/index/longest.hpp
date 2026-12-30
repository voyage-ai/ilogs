// The longest run of bytes of one kind in every event (longest.bin, optional; written with shapes.bin): one byte per
// kind and event. Answers expressions like [A-Za-z0-9_-]{40,} from it alone, and leaves few candidates for longer ones
// that hold such a run.
#pragma once
#include <array>
#include "index/shard.hpp"
namespace ilogs_search {
constexpr u64 LO_MAGIC = 0x316e7572736c69ULL;  // "ilsrun1"
// after the header: the kinds, 32 bytes with a bit per byte value each; from at_data on, for each kind, a byte per
// event, filled up to whole zones
struct LoHeader {
    u64 magic, n, ndocs, kinds, at_data, step;
};
struct Longest {
    typedef std::array<u64, 4> Kind;
    static constexpr u64 ZONE = 4096;
    static constexpr u32 MOST = 255;  // so long or longer
    Region r;
    const LoHeader* h = nullptr;
    const Kind* kind = nullptr;

    void open(const std::string& f, bool ram, const Shard& s) {
        if (access((f + "/longest.bin").c_str(), F_OK))
            return;
        r.open_file(f + "/longest.bin", ram);
        h = (const LoHeader*)r.p;
        if (r.n < sizeof(LoHeader) || h->magic != LO_MAGIC || h->n != s.h.n || h->ndocs != s.h.ndocs ||
            h->at_data + h->kinds * h->step != r.n)
            throw std::runtime_error("bad longest.bin " + f);
        kind = (const Kind*)(h + 1);
    }
    // of all events
    const u8* of(size_t k) const { return r.p + h->at_data + k * h->step; }

    // What ids, keys, names and encoded data are made of. A run of other bytes ([0-9]) is looked for in the smallest of
    // these that holds them. Each takes a byte per event: 4 are 0.6% of an index of very short events
    static std::vector<Kind> usual() {
        std::vector<Kind> o;
        for (const char* x : {"09af", "09azAZ", "09azAZ__--", "09azAZ++//=="}) {
            Kind k = {};
            for (; *x; x += 2)
                for (int c = (u8)x[0]; c <= (u8)x[1]; c++)
                    k[c >> 6] |= 1ULL << (c & 63);
            o.push_back(k);
        }
        return o;
    }
    // up to 16 kinds at once
    struct Counter {
        alignas(16) u8 in[256][16] = {};  // 255: the byte is of the kind
        Counter(const std::vector<Kind>& v) {
            for (size_t k = 0; k < v.size(); k++)
                for (int c = 0; c < 256; c++)
                    in[c][k] = v[k][c >> 6] >> (c & 63) & 1 ? 255 : 0;
        }
        __m128i longest(const u8* p, u64 n) const {
            const __m128i one = _mm_set1_epi8(1);
            __m128i run = _mm_setzero_si128(), most = run;
            for (u64 i = 0; i < n; i++) {
                run = _mm_and_si128(_mm_adds_epu8(run, one), _mm_load_si128((const __m128i*)in[p[i]]));
                most = _mm_max_epu8(most, run);
            }
            return most;
        }
    };
};
}  // namespace ilogs_search
