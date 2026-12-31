// Backward searches side by side, and the bytes before a range of rows
#pragma once
#include "index/shard.hpp"

namespace ilogs_search {

// Backward searches side by side: each step is done for all of them, so that their waits for memory overlap
struct BackWalk {
    u64 lo, hi;
    const u8* q;
    u32 k;  // bytes of q still to step over
    u32 id;
};
// each(walk) after a step that left rows: false: this walk is not needed any more. done(walk) at the end: with its
// rows, or none (lo = hi) when q[k - 1 ..] does not occur. After `steps` steps those that are not at the end are left
// in w
template <class E, class F>
static inline void walk_all(const Shard& s, std::vector<BackWalk>& w, E each, F done, u32 steps = ~0u) {
    for (; steps && !w.empty(); steps--) {
        size_t n = 0;
        for (BackWalk& x : w) {
            if (x.k && !s.occurs(x.q[x.k - 1]))
                x.lo = x.hi = 0;
            if (!x.k || x.lo >= x.hi) {
                done(x);
                continue;
            }
            s.bwt.fetch_counts(x.q[x.k - 1], x.lo);
            s.bwt.fetch_counts(x.q[x.k - 1], x.hi);
            w[n++] = x;
        }
        w.resize(n);
        for (BackWalk& x : w)
            s.fetch_step(x.q[x.k - 1], x.lo, x.hi);
        n = 0;
        for (BackWalk& x : w) {
            const u8 c = x.q[x.k - 1];
            s.count_step(c, x.lo, x.hi);
            x.lo += s.h.C[c];
            x.hi += s.h.C[c];
            if (x.lo >= x.hi) {
                x.lo = x.hi = 0;
                done(x);
                continue;
            }
            x.k--;
            if (each(x))
                w[n++] = x;
        }
        w.resize(n);
    }
}

// Where walks for the whole q[0, k) start: at the rows of the longest end that starts.bin lists
struct Begin {
    u32 walk, length;  // length: its number in Starts::len
    u32 at;
    u64 hash;
    const u8* line;
};
static inline void begin_walks(const Shard& s, std::vector<BackWalk>& walks) {
    static thread_local std::vector<Begin> begins;
    const Starts& S = s.starts;
    if (!S) {
        for (BackWalk& w : walks)
            w.k = (u32)s.start(w.q, w.k, w.lo, w.hi);
        return;
    }
    // Every other length first, and then the one between the longest that is there and the next longer one: an end of a
    // listed string is listed, too
    begins.clear();
    const auto ask = [&](u32 i, u32 j) {
        const u32 len = S.len[j];
        const u64 g = Starts::hash(walks[i].q + walks[i].k - len, len);
        begins.push_back({i, j, 0, g, S.line(g)});
        hint(begins.back().line);
    };
    for (u32 i = 0; i < walks.size(); i++)
        for (u32 j = 0; j < S.nlen; j += 2)
            if (S.len[j] <= walks[i].k)
                ask(i, j);
    const size_t half = begins.size();
    static thread_local std::vector<Begin> best;
    best.assign(walks.size(), {0, S.nlen, Starts::NONE, 0, nullptr});
    const auto take = [&](const Begin& b) {
        if (b.length >= best[b.walk].length)
            return;
        if (const u32 at = S.place(b.hash, b.line); at != Starts::NONE) {
            best[b.walk] = b;
            best[b.walk].at = at;
        }
    };
    for (size_t i = 0; i < half; i++)
        take(begins[i]);
    for (u32 i = 0; i < walks.size(); i++)
        if (const u32 j = best[i].length; j && S.len[j - 1] <= walks[i].k)
            ask(i, j - 1);
    for (size_t i = half; i < begins.size(); i++)
        take(begins[i]);
    for (const Begin& b : best)
        if (b.at != Starts::NONE)
            s.listed.fetch_at(b.at, 128);
    for (u32 i = 0; i < walks.size(); i++) {
        BackWalk& w = walks[i];
        const Begin& b = best[i];
        const u32 len = b.at == Starts::NONE ? 0 : S.len[b.length];
        if (Listing::Hit y; len && s.listed.find_at(b.at, w.q + w.k - len, len, y)) {
            w.lo = y.lo;
            w.hi = y.hi;
            w.k -= len;
        } else
            w.k = (u32)(len ? s.start(w.q, w.k, w.lo, w.hi) : s.start_unlisted(w.q, w.k, w.lo, w.hi));
    }
}

// What stands before the rows [lo, hi) of a string, of the bytes `may`: how often each comes in the block of lo before
// lo, and in the block of hi before hi. ranks() makes rows of these, with what the super table has of a byte: one more
// wait for memory, which only the bytes need that are still wanted then
struct Before {
    u32 x[256], y[256];
    u64 found[4];  // the bytes that may stand there; for rows in one block those that do
    // which of 64 bytes are in a set of bytes
    static u64 in_set(__m512i v, __m512i set) {
        const __m512i bit = _mm512_shuffle_epi8(_mm512_set1_epi64((long long)0x8040201008040201ULL),
                                                _mm512_and_si512(v, _mm512_set1_epi8(7))),
                      at = _mm512_and_si512(_mm512_srli_epi16(v, 3), _mm512_set1_epi8(31));
        return _mm512_test_epi8_mask(_mm512_permutexvar_epi8(at, set), bit);
    }
    // adds the first rows of a block, by byte, for the bytes of `may`
    static void count(const u8* b, u32 to, const u64* may, u32* n) {
        const u32 nr = RunLengthBwt::runs_of(b);
        const u8* h = b + 4 + 2 * ((const uint16_t*)b)[1];
        const __m512i set = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)may));
        const bool raw = nr == 0xFFFF;
        RunLengthBwt::Lengths tmp;
        const u8* const l = tmp.get(b, h, nr);
        u32 at = to, k = to;
        if (!raw)
            k = RunLengthBwt::find_run(l, nr, to, at);
        for (u32 i = 0; i < k; i += 64) {
            const u64 in = k - i >= 64 ? ~0ULL : (1ULL << (k - i)) - 1;
            for (u64 v = in & in_set(_mm512_maskz_loadu_epi8(in, h + i), set); v; v &= v - 1) {
                const u32 x = i + __builtin_ctzll(v);
                n[h[x]] += raw ? 1 : l[x] + 1;
            }
        }
        if (to > at)
            n[h[k]] += to - at;
    }
    void read(const RunLengthBwt& V, u64 lo, u64 hi, const u64* may) {
        const u8 *const b = V.block_runs(lo), *const b2 = V.block_runs(hi);
        const u32 mask = (u32)V.block_rows - 1;
        memset(x, 0, sizeof x);
        memset(y, 0, sizeof y);
        count(b, (u32)lo & mask, may, x);
        count(b2, (u32)hi & mask, may, y);
        memcpy(found, may, sizeof found);
        if (b == b2) {
            u64 more[4] = {};
            for (int i = 0; i < 256; i += 16)
                more[i / 64] |= (u64)_mm512_cmpneq_epu32_mask(_mm512_loadu_si512(x + i), _mm512_loadu_si512(y + i))
                                << i % 64;
            for (int i = 0; i < 4; i++)
                found[i] &= more[i];
        }
    }
    static u64 rank(const Shard& s, u64 row, u8 c, u32 n) {
        also_read(&s.bwt.supers[row / RSB * 256 + c]);
        const u64 e = s.bwt.supers[row / RSB * 256 + c];
        return s.h.C[c] + (e >> 24) + ((e & 255) == 255 ? 0 : RunLengthBwt::local(s.bwt.block_runs(row), e) + n);
    }
};

}  // namespace ilogs_search
