// Makes rows.bin (rows.hpp) and mx.bin (tree.hpp) from the text index and the event of every row. ilogs_build2 has the
// events of the rows while it goes through the suffixes in order, before there is a text index. So it keeps the events
// of all rows that may need an own entry (KeptEvents), which it knows without the index; all others lead to these.
// ilogs_rows computes the events from an index that is there. Options: ROWS_SHORT (runs of the BWT shorter than this
// have own entries, 14), ROWS_EVERY (one 4-byte string in so many has own entries, 64)
#pragma once
#include "builders.hpp"
#include <array>
#include <atomic>
#include <mutex>
#include <thread>

namespace ilogs_search {

struct RowOptions {
    u64 short_run = option("ROWS_SHORT", 14);
    u64 every = option("ROWS_EVERY", 64);
    u64 least = 3;   // a piece has at least so many rows
    u64 far = 4000;  // most steps back before a row gets an own entry after all
    // whether the rows of a string of 4 bytes have own entries (if they are not too many); the first byte is the lowest
    bool chosen(u32 string) const { return (string * 0x9E3779B97F4A7C15ULL >> 32) % every == 0; }
};

// Numbers of w bits one after the other, from bit `at` of `to` on. Other threads may write the bits before and after:
// only the first and the last byte are shared with them
struct BitWriter {
    u8* p;
    u64 have = 0;  // bits that are not written yet, from the lowest
    u32 k;         // how many
    bool shared;   // the first byte holds bits of another thread
    BitWriter(u8* to, u64 at) : p(to + (at >> 3)), k(at & 7), shared(k) {}
    void put(u64 v, u32 w) {  // w <= 40
        have |= v << k;
        k += w;
        if (k <= 24)
            return;
        flush();
    }
    void flush() {  // the whole bytes
        if (shared && k >= 8) {
            __atomic_fetch_or(p++, (u8)have, __ATOMIC_RELAXED);
            have >>= 8;
            k -= 8;
            shared = false;
        }
        for (; k >= 8; k -= 8, have >>= 8)
            *p++ = (u8)have;
    }

    // Copy a bit slice of a KeptEvents block. The input has at least eight padding bytes.
    // Consume all whole destination words with memcpy, never touching the neighboring writer.
    void copy_bits(const u8* src, u64 first, u64 len) {
        if (!len)
            return;
        const auto take = [&](u64 n) {
            // n <= 56, so the input bits fit in one unaligned load.
            u64 x;
            memcpy(&x, src + (first >> 3), 8);
            have |= ((x >> (first & 7)) & ((1ULL << n) - 1)) << k;
            k += n;
            first += n;
            len -= n;
        };
        if (k) {
            // A preceding put() can have 1 to 24 bits waiting.
            take(std::min<u64>(len, 8 - (k & 7)));
            flush();
        }
        if (len >= 64) {
            const u8* from = src + (first >> 3);
            const u32 shift = first & 7;
            const u64 bytes = len / 64 * 8;
            if (!shift)
                memcpy(p, from, bytes);
            else {
                u64 prev;
                memcpy(&prev, from, 8);
                for (u64 j = 0; j < bytes; j += 8) {
                    u64 next;
                    memcpy(&next, from + j + 8, 8);
                    const u64 x = (prev >> shift) | (next << (64 - shift));
                    memcpy(p + j, &x, 8);
                    prev = next;
                }
            }
            p += bytes;
            first += 8 * bytes;
            len -= 8 * bytes;
        }
        if (len > 32) {
            take(32);
            flush();
        }
        if (len)
            take(len);
        flush();
    }

    void end() {
        flush();
        if (k)
            __atomic_fetch_or(p, (u8)have, __ATOMIC_RELAXED);
    }
};

// The events of some rows, and of all rows a checksum per BLOCK and the newest ones (mx.bin). The blocks come in any
// order from many threads
struct KeptEvents {
    static constexpr u64 BLOCK = RSB;
    struct Block {
        const u64* on;           // a bit per row: kept
        const uint16_t* before;  // kept rows before every 64 rows
        const u8* e;             // their events, w bits each
    };
    const u64 n;
    const u32 w;
    std::vector<Block> blocks;
    std::vector<u64> check;
    Zeros<u32> newest;  // mx.bin (tree.hpp) without its header: the newest event per 64 rows, then per 4096
    Memory memory;

    KeptEvents(u64 n, u64 events)
        : n(n), w(64 - __builtin_clzll(std::max<u64>(events, 2) - 1)), blocks((n + BLOCK - 1) / BLOCK),
          check(blocks.size(), 0) {
        newest.make((n + 63) / 64 + (n + 4095) / 4096);
    }

    static u64 checksum(const u32* d, u64 m) {
        u64 a = m, b = ~m, i = 0, x;
        for (; i + 4 <= m; i += 4) {
            memcpy(&x, d + i, 8);
            a = _mm_crc32_u64(a, x);
            memcpy(&x, d + i + 2, 8);
            b = _mm_crc32_u64(b, x);
        }
        for (; i < m; i++)
            a = _mm_crc32_u32((u32)a, d[i]);
        return a << 32 | (u32)b;
    }
    // the rows [b * BLOCK, b * BLOCK + m) and their events (16 more can be read); those with a bit in `on` are kept
    void add(u64 b, u64 m, const u32* d, const u64* on, Memory::Part& mem) {
        check[b] = checksum(d, m);
        const u64 words = (m + 63) / 64;
        u64* const o = (u64*)mem.get(words * 8);
        uint16_t* const c = (uint16_t*)mem.get((words + 3) / 4 * 8);
        u32 k = 0;
        for (u64 i = 0; i < words; i++) {
            const u64 left = m - i * 64;
            o[i] = left < 64 ? on[i] & ((1ULL << left) - 1) : on[i];
            c[i] = (uint16_t)k;
            k += __builtin_popcountll(o[i]);
            __m512i x = _mm512_setzero_si512();
            for (u64 j = 0; j < std::min<u64>(left, 64); j += 16)
                x = _mm512_max_epu32(
                    x, _mm512_maskz_loadu_epi32(left - j < 16 ? (__mmask16)((1u << (left - j)) - 1) : (__mmask16)0xFFFF,
                                                d + i * 64 + j));
            newest[b * (BLOCK / 64) + i] = _mm512_reduce_max_epu32(x);
        }
        u8* const e = mem.get(((u64)k * w + 7) / 8 / 8 * 8 + 16);

        // The input mask can be sparse. First compact 64 rows to the stack with four SIMD instructions.
        // Then write two IDs per step. Only this block owns e, including its eight spare bytes.
        const u64 mask = ((1ULL << w) - 1) * 0x100000001ULL;
        u64 cursor = 0;
        u32 carry = 0;
        alignas(64) u32 ids[64];
        for (u64 i = 0; i < words; i++) {
            if (!o[i])
                continue;
            u32 nids = 0;
            for (u32 j = 0; j < 64; j += 16) {
                const __mmask16 sel = (__mmask16)(o[i] >> j);
                if (sel) {
                    const __m512i x = _mm512_maskz_loadu_epi32(sel, d + i * 64 + j);
                    _mm512_mask_compressstoreu_epi32(ids + nids, sel, x);
                    nids += __builtin_popcount(sel);
                }
            }
            for (u32 j = 0; j < nids; j += 2) {
                u64 x;
                if (j + 1 < nids)
                    memcpy(&x, ids + j, 8);
                else
                    x = ids[j];
                const u64 bits = _pext_u64(x, mask);
                const u32 len = (j + 1 < nids ? 2 : 1) * w;
                const u32 shift = cursor & 7;
                const u64 lo = (bits << shift) | carry;
                memcpy(e + (cursor >> 3), &lo, 8);
                cursor += len;
                carry = shift + len < 8 ? (u32)lo : (cursor & 7) ? (u32)(bits >> (len - (cursor & 7))) : 0;
            }
        }
        if (cursor & 7)
            e[cursor >> 3] = (u8)carry;
        blocks[b] = {o, c, e};
    }
    bool has(u64 row) const { return blocks[row / BLOCK].on[row % BLOCK >> 6] >> (row & 63) & 1; }
    void fetch(u64 row) const { __builtin_prefetch(blocks[row / BLOCK].on + (row % BLOCK >> 6)); }
    u32 entry(u64 b, u64 k) const {  // the k-th that is kept in block b
        u64 v;
        memcpy(&v, blocks[b].e + (k * w >> 3), 8);
        return (u32)(v >> (k * w & 7) & ((1ULL << w) - 1));
    }
    u32 at(u64 row) const {  // of a row that is kept
        const Block& b = blocks[row / BLOCK];
        const u64 i = row % BLOCK >> 6;
        return entry(row / BLOCK, b.before[i] + __builtin_popcountll(b.on[i] & ((1ULL << (row & 63)) - 1)));
    }
};

// the BWT as runs of equal bytes
struct Bwt {
    const Shard& s;
    // f(c, a, e) for every run of rows [a, e) with byte c that starts in rows [lo, hi), in order and whole: the last
    // one may end after hi. skipped(c, k): the first k rows belong to a run that starts before lo
    template <class F, class G> void runs(u64 lo, u64 hi, G skipped, F f) const {
        const u64 n = s.h.n, Z = s.bwt.block_rows;
        int c = lo ? s.bwt.sym(lo - 1) : -1;
        bool before = lo > 0;  // the open run started before lo
        u64 from = lo;
        const auto end = [&](u64 at) {
            if (!before)
                f((u8)c, from, at);
            else if (at > lo)
                skipped((u8)c, std::min(at, hi) - lo);
        };
        for (u64 B = lo / Z * Z; B < n; B += Z) {  // lo is the first row of a block
            const u8* b = s.bwt.block_runs(B);
            const u32 nr = RunLengthBwt::runs_of(b), m = (u32)std::min(Z, n - B);
            const u8* H = b + 4 + 2 * ((const uint16_t*)b)[1];
            RunLengthBwt::Lengths tmp;
            const u8* L = tmp.get(b, H, nr);
            u32 at = 0;
            for (u32 k = 0; at < m; k++) {
                const u8 x = H[nr == 0xFFFF ? at : k];
                if (x != c) {
                    if (from < B + at || before)
                        end(B + at);
                    if (B + at >= hi)
                        return;
                    c = x;
                    from = B + at;
                    before = false;
                }
                at += nr == 0xFFFF ? 1 : L[k] + 1;
            }
        }
        end(n);
    }
};
// f(a, e, on) for the stretches of equal bits of m in [a, e)
template <class F> static inline void stretches(const u64* m, u64 a, u64 e, F f) {
    while (a < e) {
        // A run may extend into the next chunk. Its neighbor can set
        // unrelated bits in this same word with fill() concurrently.
        const bool on = __atomic_load_n(m + (a >> 6), __ATOMIC_RELAXED) >> (a & 63) & 1;
        u64 z = a;
        for (;;) {  // the first bit after z that differs
            const u64 x = (__atomic_load_n(m + (z >> 6), __ATOMIC_RELAXED) ^ (on ? ~0ULL : 0)) >> (z & 63);
            if (x) {
                z += __builtin_ctzll(x);
                break;
            }
            z = (z | 63) + 1;
            if (z >= e)
                break;
        }
        z = std::min(z, e);
        f(a, z, on);
        a = z;
    }
}
// sets bits [a, e) of m; other threads may set bits of the same word
static inline void fill(u64* m, u64 a, u64 e) {
    while (a < e) {
        const u64 z = std::min(e, (a | 63) + 1);
        __atomic_fetch_or(&m[a >> 6], (z - a == 64 ? ~0ULL : ((1ULL << (z - a)) - 1) << (a & 63)), __ATOMIC_RELAXED);
        a = z;
    }
}
// a line (RowTab::LR rows) while it is built: rows with own entries, rows where a piece starts, and the numbers of
// entries and pieces before the line
struct RowLine {
    u64 own[RT_LW], st[RT_LW], e, p;
};

constexpr u64 CH = 2048;  // lines per chunk; a chunk is built and written by one thread

// Rows with the same byte before them in a row keep their order one step back, so a run of rows has the events of the
// rows it leads to. A row either has an own entry (its event is stored) or is part of a piece: a stretch of rows that,
// some steps back, lands on rows with own entries; then only the place it lands on is stored.
//
// The pieces are found from their ends. A step back maps the rows without own entries, in the stretches that the runs
// of the BWT make of them (Off), one to one to other rows. So the rows that lead to a given stretch of rows are found
// by a look at the stretches sorted by where they lead: first those that lead to rows with own entries, then those that
// lead to these, and so on. Every stretch is met once, where walking from every row would take all its steps again for
// every row that comes by. Stretches that are too short for a piece are met too: their rows get own entries, and where
// they lead gives the events.
struct RowsBuilder {
    // rows [row, row + n) of one run without own entries: one step back they are rows [to, to + n)
    struct Off {
        u32 row_low, to_low, n : 24, row_high : 4, to_high : 4;
        static constexpr u32 LONG = (1 << 24) - 1;  // n: see `longer`
        Off() = default;
        Off(u64 row, u64 to, u64 n)
            : row_low((u32)row), to_low((u32)to), n((u32)std::min<u64>(n, LONG)), row_high((u32)(row >> 32)),
              to_high((u32)(to >> 32)) {}
        u64 row() const { return (u64)row_high << 32 | row_low; }
        u64 to() const { return (u64)to_high << 32 | to_low; }
    };
    static_assert(sizeof(Off) == 12);
    // rows [row, row + n) lead to rows [at, at + n), which have own entries, in k steps
    struct Piece {
        u64 row : 36, n : 28, at : 36, k : 28;
    };
    static_assert(sizeof(Piece) == 16);
    static constexpr u64 ROWS = CH * RowTab::LR;  // rows per chunk
    static_assert(ROWS % RSB == 0);

    const Shard& s;
    KeptEvents& kept;
    const RowOptions opt;
    const Bwt W;
    const u64 n, chunks;
    Zeros<u64> X;        // a bit per row: rows with own entries that pieces may point at
    Off* off = nullptr;  // sorted by `to`
    u64 noff = 0;
    Line* first = nullptr;                    // which rows are the first `to` of a stretch, with counts
    std::vector<std::pair<u64, u64>> longer;  // (row, n) of the stretches with LONG rows or more, by row
    u64 per = 1;                              // chunks per group: the pieces are sorted group by group
    struct Pieces {
        Piece* p = nullptr;
        u64 n = 0;
    };
    std::vector<std::vector<Pieces>> found;  // per group of `per` chunks, as threads found them
    Memory of_found;
    RtHeader h;
    Zeros<RowLine> L;
    // items that stay as they are, in a Memory: as vectors of many threads they would wait for each other to get it
    template <class X> struct Fixed {
        X* p = nullptr;
        u64 n = 0;
        size_t size() const { return n; }
        const X& operator[](u64 i) const { return p[i]; }
        const X* begin() const { return p; }
        const X* end() const { return p + n; }
        void take(std::vector<X>& v, Memory::Part& mem) {  // and leaves v empty
            n = v.size();
            p = n ? (X*)mem.get((n * sizeof(X) + 63) / 64 * 64) : nullptr;
            std::copy(v.begin(), v.end(), p);
            v.clear();
        }
    };
    std::vector<Fixed<u64>> pc;  // per chunk: the row every piece points at
    struct Led {
        u64 row, n, at;
    };
    std::vector<Fixed<Led>> led;  // per chunk, in order: rows with own entries that lead to rows [at, at + n)
    Memory of_chunks;
    std::vector<u64> pb;                  // pieces before every chunk
    Zeros<RtLine> Z;                      // the lines as stored
    std::vector<std::vector<RtBits>> ov;  // per chunk: the bitmaps of lines with too many borders
    std::vector<u64> ob;                  // such lines before every chunk
    std::atomic<u64> steps{0};
    u8* file = nullptr;  // rows.bin

    RowsBuilder(const Shard& s, KeptEvents& kept)
        : s(s), kept(kept), W{s}, n(s.h.n), chunks((s.h.n + ROWS - 1) / ROWS) {
        if (n >> 36)
            throw std::runtime_error("rows: needs a text of fewer than 2^36 bytes");
        X.make(n / 64 + 5);
    }

    enum State : u8 { STORED, BACKWARD, PAIR, TRIPLE, ALIAS, RETAINED, WHOLE };
    std::vector<u8> skipped;
    Zeros<u64> handles;

    // LF maps rows [row,end) in one BWT run onto consecutive rows starting at 'to'.
    // The inverse map (psi) preserves their event IDs in order, except at event boundaries.
    // Sample it at both ends of every line while visiting these disjoint runs.
    struct Sample {
        u64 row : 36, before : 9, after : 9, byte : 8;
    };
    static_assert(sizeof(Sample) == 8 && RT_LR < 512);
    Zeros<Sample> psi, tail_psi;
    void record_psi(u8 c, u64 row, u64 end, u64 to) {
        if (c >= 0xFA)
            return;
        end = std::min(end, s.h.C[0xFA]);
        if (end <= row)
            return;
        constexpr u64 LR = RowTab::LR;
        const u64 last = to + (end - row);
        for (u64 x = (to + LR - 1) / LR * LR; x < last; x += LR)
            psi[x / LR] = {row + (x - to), std::min(x - to, LR - 1), std::min(last - x, LR), c};
        for (u64 x = (to + LR) / LR * LR - 1; x < last; x += LR)
            tail_psi[x / LR] = {row + (x - to), std::min(x - to + 1, LR), 0, c};
    }

    // Every interval of LR rows contains exactly one aligned sample. If the same run
    // covers the whole interval, one translation gives its next interval, even unaligned.
    // Follow at most 32 such steps at build time. The reader goes straight to the target.
    template <class F> void successors(u64 i, F visit) const {
        constexpr u64 LR = RowTab::LR;
        u64 p = i * LR;
        for (u32 step = 0; step < 32; step++) {
            const u64 j = (p + LR - 1) / LR, back = j * LR - p;
            const Sample x = psi[j];
            if (x.before < back || x.after < LR - back)
                break;
            p = x.row - back;
            const u64 a = p / LR, z = (p + LR - 1) / LR;
            if (i != a && i != z && !visit(p, a, z))
                break;
        }
    }
    bool available(u64 i) const { return skipped[i] == STORED || skipped[i] == RETAINED; }
    void choose_aliases() {
        constexpr u64 LR = RowTab::LR;
        const u64 full = n / LR;
        handles.make(skipped.size());
#pragma omp parallel for schedule(dynamic, 4096)
        for (u64 i = 0; i < full; i++) {
            if (skipped[i])
                continue;
            successors(i, [&](u64 p, u64 a, u64 z) {
                if (!skipped[a] && !skipped[z])
                    handles[i] = RowTab::alias_handle(p);
                return true;
            });
            if (handles[i])
                continue;
            // Across multiple runs, select just the LR positions containing this byte.
            // When there are only two runs their lengths suffice, avoiding a BWT read.
            const Sample x = psi[i], y = tail_psi[i];
            if (x.after && y.before && x.byte == y.byte && y.row >= x.row + LR && y.row - x.row < RowTab::MAX_SPAN) {
                const u64 gap = y.row - x.row + 1 - LR;
                const u64 info = x.after + y.before == LR ? RowTab::BREAK + x.after : x.byte;
                handles[i] = RowTab::alias_handle(x.row, gap, info);
            }
        }
        tail_psi.drop();

        // Greedily reserve the target lines, contiguous ranges first. Targets may be
        // shared. No target can itself be omitted or turn into another alias.
        for (bool gapped : {false, true})
            for (u64 i = 0; i < full; i++) {
                const u64 v = handles[i];
                if (!v || skipped[i] || !!RowTab::gap(v) != gapped)
                    continue;
                const u64 p = v & RowTab::ROW_MASK, a = p / LR, z = (p + LR + RowTab::gap(v) - 1) / LR;
                if (a <= i && i <= z)
                    continue;
                u64 j = a;
                while (j <= z && available(j))
                    j++;
                if (j <= z)
                    continue;
                skipped[i] = ALIAS;
                std::fill(skipped.begin() + a, skipped.begin() + z + 1, RETAINED);
            }

        // Some far targets now conflict. Try a closer one, preferring lines already reserved.
        for (u64 i = 0; i < full; i++) {
            if (skipped[i] || !psi[i].after)
                continue;
            u32 least = 3;
            successors(i, [&](u64 p, u64 a, u64 z) {
                if (available(a) && available(z)) {
                    const u32 cost = (skipped[a] == STORED) + (a != z && skipped[z] == STORED);
                    if (cost < least) {
                        least = cost;
                        handles[i] = RowTab::alias_handle(p);
                    }
                }
                return least != 0;
            });
            if (least < 3) {
                const u64 p = handles[i] & RowTab::ROW_MASK;
                skipped[i] = ALIAS;
                skipped[p / LR] = skipped[(p + LR - 1) / LR] = RETAINED;
            }
        }
        psi.drop();
        for (auto& x : skipped)
            if (x == RETAINED)
                x = STORED;
    }

    Zeros<u64> target;
    // Extra omissions start with two different nonlowercase bytes.
    // An original omission has a lowercase first byte, so a backward
    // step cannot take it to any of these lines. To forbid the other
    // direction, reject a candidate on any lowercase BWT symbol.
    struct Edge {
        u32 x, y;
        u64 first, last, weight;
    };
    std::vector<Edge> edges;
    void select_extra() {
        // Pair and triple candidates are still eligible. For a directed cut from
        // selected first bytes to unselected second bytes, a backward
        // step must leave the cut because its second byte is selected.
        // Improve line coverage by changing one byte at a time.
        using Neighbors = std::vector<std::pair<u32, u64>>;
        std::array<Neighbors, 250> outgoing, incoming;
        for (auto& e : edges) {
            for (u64 l = e.first; l < e.last; l++)
                e.weight += skipped[l] == PAIR || skipped[l] == TRIPLE;
            if (e.weight) {
                outgoing[e.x].emplace_back(e.y, e.weight);
                incoming[e.y].emplace_back(e.x, e.weight);
            }
        }
        std::array<bool, 250> chosen = {};
        u64 best = 0;
        for (u32 pass = 0; pass < 8; pass++) {
            std::array<bool, 250> side = {};
            for (u32 x = 0; x < 250; x++) {
                const bool word = (x >= 'A' && x <= 'Z') || (x >= '0' && x <= '9') || x == '_';
                side[x] = pass == 0 ? word : ((x + 1) * (2 * pass + 1) * 0x9e3779b9u >> 31);
            }
            for (u32 r = 0; r < 8; r++) {
                bool change = false;
                for (u32 x = 0; x < 250; x++) {
                    u64 out = 0, in = 0;
                    for (const auto& [y, w] : outgoing[x])
                        if (!side[y])
                            out += w;
                    for (const auto& [y, w] : incoming[x])
                        if (side[y])
                            in += w;
                    if (in != out && side[x] != (out > in)) {
                        change = true;
                        side[x] = out > in;
                    }
                }
                if (!change)
                    break;
            }
            u64 score = 0;
            for (const auto& e : edges)
                if (side[e.x] && !side[e.y])
                    score += e.weight;
            if (score > best) {
                best = score;
                chosen = side;
            }
        }
        for (const auto& e : edges)
            if (!chosen[e.x] || chosen[e.y])
                std::fill(skipped.begin() + e.first, skipped.begin() + e.last, STORED);
        for (u64 l = 0; l < skipped.size(); l++) {
            if (skipped[l] == PAIR)
                skipped[l] = BACKWARD;
            else if (skipped[l] == TRIPLE) {
                // Reserve the extra LF work for lines with at least a quarter of the rows stored.
                u32 own = 0;
                for (u32 j = 0; j < RT_LW; j++)
                    own += __builtin_popcountll(X[l * RT_LW + j]);
                skipped[l] = own >= RT_LR / 4 ? BACKWARD : STORED;
            }
        }
    }
    void choose_lines() {
        constexpr u64 LR = RowTab::LR;
        skipped.assign((n + LR - 1) / LR, STORED);
        // A row beginning with a lower-case ASCII letter and followed by anything else cannot
        // meet this condition after a backward step. Its new second byte is a lower-case letter.
        const auto lower = [](u32 c) {
            return c >= 'a' && c <= 'z';
        };
        // Also cut between selected and unselected letters when all three leading bytes
        // are lowercase. LF from an original lowercase omission has a nonlowercase third
        // byte. LF from a triple has a selected second byte. Neither can enter this cut.
        for (u32 b = 'a'; b <= 'z'; b++) {
            u64 lo = s.h.C['a'], hi = s.h.C['z' + 1];
            s.bstep((u8)b, lo, hi);
            for (u32 a = 'a'; a <= 'z'; a++) {
                if (a == b)
                    continue;
                u64 x = lo, y = hi;
                s.bstep((u8)a, x, y);
                const u64 first = (x + LR - 1) / LR, last = y / LR;
                if (first >= last)
                    continue;
                edges.push_back({a, b, first, last, 0});
                std::fill(skipped.begin() + first, skipped.begin() + last, TRIPLE);
            }
        }
        for (u32 a = 'a'; a <= 'z'; a++)
            for (u32 b = 0; b < 0xFA; b++)
                if (!lower(b) && s.h.C[b + 1] > s.h.C[b]) {
                    u64 lo = s.h.C[b], hi = s.h.C[b + 1];
                    s.bstep((u8)a, lo, hi);
                    const u64 start = (lo + LR - 1) / LR, end = hi / LR;
                    if (end > start)
                        std::fill(skipped.begin() + start, skipped.begin() + end, BACKWARD);
                }
        for (u32 a = 0; a < 0xFA; a++) {
            if (lower(a) || s.h.C[a + 1] - s.h.C[a] < LR)
                continue;
            for (u32 b = 0; b < 0xFA; b++) {
                if (a == b || lower(b) || s.h.C[b + 1] - s.h.C[b] < LR)
                    continue;
                u64 lo = s.h.C[b], hi = s.h.C[b + 1];
                s.bstep((u8)a, lo, hi);
                const u64 first = (lo + LR - 1) / LR, last = hi / LR;
                if (first >= last)
                    continue;
                edges.push_back({a, b, first, last, 0});
                std::fill(skipped.begin() + first, skipped.begin() + last, PAIR);
            }
        }
    }
    // Keep a raw copy of every piece target. A piece remains one contiguous
    // range even if it crosses several inline or omitted lines.
    void save_targets() {
        target.make(skipped.size() * RT_LW);
        constexpr u64 LR = RowTab::LR;
#pragma omp parallel for schedule(dynamic, 1)
        for (u64 j = 0; j < found.size(); j++)
            for (const Pieces& xs : found[j])
                for (u64 i = 0; i < xs.n; i++) {
                    const Piece y = xs.p[i];
                    if (y.k > opt.far || y.n < opt.least)
                        continue;
                    // A retained piece may still point into an omitted line. Its events must survive.
                    for (u64 row = y.row, at = y.at, e = row + y.n; row < e;) {
                        const u64 end = std::min(e, (row / LR + 1) * LR);
                        if (!skipped[row / LR] && end - row >= opt.least)
                            fill(target, at, at + end - row);
                        at += end - row;
                        row = end;
                    }
                }
    }
    // Own entries for short runs of the BWT, as a step back would scatter their rows, and for the first two bytes of
    // the events, where it leads to the event before; then the stretches of all other rows. After mark_chosen_strings
    void find_stretches() {
        choose_lines();
        psi.make(skipped.size());
        tail_psi.make(skipped.size());
        fill(X, s.h.C[0xFA], n);
        struct Found {
            Off x;
            u8 c;
        };
        std::vector<Fixed<Found>> part(chunks);
        Memory memory;
        std::vector<std::array<u64, 256>> at(chunks + 1);
#pragma omp parallel
        {
            std::vector<Found> some;
            Memory::Part mem(memory);
#pragma omp for schedule(dynamic, 1)
            for (u64 b = 0; b < chunks; b++) {
                const u64 a = b * ROWS;
                u64 to[256], own = a, own_end = a;  // to: where the next row with byte c leads
                for (int c = 0; c < 256; c++)
                    to[c] = s.h.C[c] + (s.bwt.descriptor(a, c) >> 24);
                at[b].fill(0);
                W.runs(
                    a, std::min(n, a + ROWS), [&](u8 c, u64 k) { to[c] += k; },
                    [&](u8 c, u64 x, u64 e) {
                        const u64 t = to[c];
                        to[c] += e - x;
                        record_psi(c, x, e, t);
                        if (c >= 0xFA)
                            for (u64 l = x / RowTab::LR; l <= (e - 1) / RowTab::LR; l++)
                                __atomic_store_n(&skipped[l], STORED, __ATOMIC_RELAXED);
                        if (c >= 'a' && c <= 'z')
                            for (u64 l = x / RowTab::LR; l <= (e - 1) / RowTab::LR; l++)
                                if (__atomic_load_n(&skipped[l], __ATOMIC_RELAXED) == PAIR)
                                    __atomic_store_n(&skipped[l], STORED, __ATOMIC_RELAXED);
                        if (e - x < opt.short_run || c >= 0xFA) {
                            if (x != own_end) {
                                fill(X, own, own_end);
                                own = x;
                            }
                            own_end = e;
                        } else
                            stretches(X, x, e, [&](u64 y, u64 z, bool on) {
                                if (on)
                                    return;
                                some.push_back({{y, t + (y - x), z - y}, c});
                                at[b][c]++;
                                if (z - y >= Off::LONG) {
#pragma omp critical
                                    longer.push_back({y, z - y});
                                }
                            });
                    });
                fill(X, own, own_end);
                part[b].take(some, mem);
            }
        }
        select_extra();
        choose_aliases();
        std::sort(longer.begin(), longer.end());
        for (int c = 0; c < 256; c++)  // runs with the same byte lead to rows in the same order
            for (u64 b = 0; b < chunks; b++) {
                const u64 k = at[b][c];
                at[b][c] = noff;
                noff += k;
            }
        off = (Off*)all_pages(big_alloc(noff * sizeof(Off)), noff * sizeof(Off));
        const u64 lines = n / LB + 1;
        first = (Line*)all_pages(big_alloc(lines * sizeof(Line)), lines * sizeof(Line));
#pragma omp parallel for schedule(dynamic, 1)
        for (u64 b = 0; b < chunks; b++) {
            for (const Found& x : part[b]) {
                off[at[b][x.c]++] = x.x;
                const u64 t = x.x.to();
                __atomic_fetch_or(&first[t / LB].w[t % LB >> 6], 1ULL << (t % LB & 63), __ATOMIC_RELAXED);
            }
        }
        line_counts(first, lines, omp_get_max_threads());
    }
    u64 rows_of(const Off& x) const {
        if (x.n < Off::LONG)
            return x.n;
        return std::lower_bound(longer.begin(), longer.end(), std::make_pair(x.row(), (u64)0))->second;
    }

    // strings of 4 bytes with short_run to n / 4096 rows, one in `every`: their rows get own entries, so that every
    // walk back ends after a few steps
    void mark_chosen_strings() {
        struct St {
            u64 lo, hi;
            u32 g, k;
        };
        std::vector<St> top;
        const auto down = [&](St x, std::vector<St>& o) {
            for (int c = 0; c < 0xFA; c++) {
                u64 lo = x.lo, hi = x.hi;
                s.bstep((u8)c, lo, hi);
                if (hi - lo >= opt.short_run)
                    o.push_back({lo, hi, x.g << 8 | (u32)c, x.k + 1});
            }
        };
        {
            std::vector<St> one;
            down({0, n, 0, 0}, one);
            for (auto& x : one)
                down(x, top);
        }

        constexpr u64 multiplier = 0x9E3779B97F4A7C15ULL;
        const bool table = opt.every && !(opt.every & (opt.every - 1)) && opt.every <= 4096;
        const u32 mask = (u32)opt.every - 1;
        std::vector<std::vector<u8>> candidates(table ? opt.every : 0);
        if (table)
            for (u32 c = 0; c < 0xFA; ++c)
                candidates[c * multiplier >> 32 & mask].push_back((u8)c);
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < top.size(); i++) {
            std::vector<St> a;
            down(top[i], a);
            for (const auto& x : a) {
                const auto visit = [&](u8 c) {
                    u64 lo = x.lo, hi = x.hi;
                    s.bstep(c, lo, hi);
                    if (hi - lo >= opt.short_run && hi - lo <= n / 4096)
                        fill(X, lo, hi);
                };
                const u32 k = x.g << 8;
                if (!table) {
                    for (u32 c = 0; c < 0xFA; ++c)
                        if (opt.chosen(k | c))
                            visit((u8)c);
                    continue;
                }
                const u64 h = k * multiplier;
                for (u32 carry = 0; carry < 2; ++carry)
                    for (u8 c : candidates[(-(u32)(h >> 32) - carry) & mask])
                        if (((u32)(c * multiplier) > ~(u32)h) == carry)
                            visit(c);
            }
        }
    }

    // All stretches with the rows they lead to: pieces, whole, as a line may cut them further, and what is too short or
    // too far for a piece
    void find_pieces() {
        per = (chunks + 255) / 256;
        found.resize((chunks + per - 1) / per);
        std::mutex mu;
        // stretches that a thread takes at a time: few, if there are few, as each may lead to many pieces (long runs)
        const u64 TAKE = std::clamp<u64>(noff / (64 * omp_get_max_threads()), 1, 65536);
#pragma omp parallel
        {
            constexpr size_t LIST = 1024, G = 48;
            std::vector<Pieces> out(found.size());
            Memory::Part mem(of_found);
            std::vector<Piece> todo;
            u64 st = 0;
            const auto put = [&](u64 row, u64 n, u64 at, u64 k) {
                st++;
                for (u64 a = 0; a < n; a += 1 << 27)  // as many as the number of rows in a Piece can say
                    todo.push_back({row + a, std::min<u64>(n - a, 1 << 27), at + a, k});
                // Hidden lines still extend the backward walk, but never consume a piece.
                if (row / RowTab::LR == (row + n - 1) / RowTab::LR && skipped[row / RowTab::LR])
                    return;
                while (n) {  // one per chunk that it has rows in
                    const u64 c = row / ROWS, m = std::min(n, (c + 1) * ROWS - row);
                    auto& o = out[c / per];
                    if (!o.p)
                        o.p = (Piece*)mem.get(LIST * sizeof(Piece));
                    o.p[o.n++] = {row, m, at, k};
                    if (o.n == LIST) {
                        std::lock_guard<std::mutex> l(mu);
                        found[c / per].push_back(o);
                        o = {};
                    }
                    row += m;
                    at += m;
                    n -= m;
                }
            };
            Piece now[G];
            u64 i[G];
#pragma omp for schedule(dynamic, 1)
            for (u64 b = 0; b < (noff + TAKE - 1) / TAKE; b++) {
                for (u64 j = b * TAKE, e = std::min(noff, j + TAKE); j < e; j++) {
                    const Off& x = off[j];
                    const u64 to = x.to();
                    stretches(X, to, to + rows_of(x), [&](u64 a, u64 e, bool on) {
                        if (on)
                            put(x.row() + (a - to), e - a, a, 1);
                    });
                    // the pieces that lead to those found: many in turns, as each look waits for memory twice
                    while (todo.size() >= G || (!todo.empty() && j + 1 == e)) {
                        const size_t m = std::min(G, todo.size());
                        for (size_t q = 0; q < m; q++) {
                            now[q] = todo[todo.size() - m + q];
                            __builtin_prefetch(&first[now[q].row / LB]);
                        }
                        todo.resize(todo.size() - m);
                        for (size_t q = 0; q < m; q++) {
                            i[q] = rank1(first, now[q].row + 1);
                            i[q] -= i[q] > 0;
                            __builtin_prefetch(&off[i[q]]);
                        }
                        for (size_t q = 0; q < m; q++) {
                            const Piece p = now[q];
                            const u64 a = p.row, e = a + p.n;
                            for (u64 y = i[q]; y < noff; y++) {
                                const Off& x = off[y];
                                const u64 to = x.to(), lo = std::max(a, to), hi = std::min(e, to + rows_of(x));
                                if (to >= e)
                                    break;
                                if (lo < hi)
                                    put(x.row() + (lo - to), hi - lo, p.at + (lo - a),
                                        std::min<u64>((u64)p.k + 1, opt.far + 1));
                            }
                        }
                    }
                }
            }
            std::lock_guard<std::mutex> l(mu);
            for (size_t g = 0; g < out.size(); g++)
                if (out[g].n)
                    found[g].push_back(out[g]);
            steps += st;
        }
        big_drop(off, noff * sizeof(Off));
        big_drop(first, (n / LB + 1) * sizeof(Line));
    }

    // Lines of chunk c from its pieces v, which are in order: every row that is in none has an own entry. The row that
    // every piece points at to `at_row`, and the rows that lead elsewhere to `leads`
    void cut_chunk(u64 c, const Piece* v, size_t m, std::vector<u64>& at_row, std::vector<Led>& leads) {
        const u64 LR = RowTab::LR;
        for (u64 l = c * CH; l < std::min(h.lines, (c + 1) * CH); l++) {
            RowLine& x = L[l] = RowLine();
            if (skipped[l]) {
                for (u32 k = 0; k < RT_LW; k++)
                    x.own[k] = target[l * RT_LW + k];
                continue;
            }
            for (u64 r = 0, k = std::min(n - l * LR, LR); r < k; r += 64)
                x.own[r / 64] = k - r >= 64 ? ~0ULL : (1ULL << (k - r)) - 1;
        }
        u64 end = ~0ULL, to = 0;
        for (size_t i = 0; i < m; i++)
            for (u64 row = v[i].row, at = v[i].at, e = row + v[i].n; row < e;) {
                const u64 l = row / LR, z = std::min(e, (l + 1) * LR), k = z - row;
                if (skipped[l]) {
                    row = z;
                    at += k;
                    continue;
                }
                // A whole-line piece can store its event ordinal directly.
                // save_targets has already retained all its destinations.
                if (k == LR && v[i].k <= opt.far && k >= opt.least) {
                    std::fill_n(L[l].own, RT_LW, 0);
                    skipped[l] = WHOLE;
                    handles[l] = at;
                } else if (k < opt.least || v[i].k > opt.far)
                    leads.push_back({row, k, at});
                else {
                    RowLine& x = L[l];
                    // a piece that goes on where the one before ends, in both places, is the same piece
                    if (row != end || at != to || row == l * LR) {
                        x.st[row % LR >> 6] |= 1ULL << (row % LR & 63);
                        at_row.push_back(at);
                    }
                    for (u64 a = row % LR, b = a + k; a < b;) {
                        const u64 y = std::min(b, (a | 63) + 1);
                        x.own[a >> 6] &= ~((y - a == 64 ? ~0ULL : (1ULL << (y - a)) - 1) << (a & 63));
                        a = y;
                    }
                    end = z;
                    to = at + k;
                }
                row = z;
                at += k;
            }
    }

    void cut_lines() {
        save_targets();
        h.n = n;
        h.ndocs = s.h.ndocs;
        h.lines = (n + RowTab::LR - 1) / RowTab::LR;
        h.w = 64 - __builtin_clzll(std::max<u64>(s.h.ndocs, 2) - 1);
        L.make(h.lines);
        pc.resize(chunks);
        led.resize(chunks);
#pragma omp parallel
        {
            Items<Piece> in, v;
            std::vector<u64> of(per + 1);  // where the pieces of every chunk of the group are in `in`
            std::vector<u64> at_row;
            std::vector<Led> leads;
            Memory::Part mem(of_chunks);
            std::vector<u64> bit(ROWS / 64);
            std::vector<u32> before(ROWS / 64);
#pragma omp for schedule(dynamic, 1)
            for (size_t g = 0; g < found.size(); g++) {
                std::fill(of.begin(), of.end(), 0);
                for (const Pieces& x : found[g])
                    for (u64 i = 0; i < x.n; i++)
                        of[x.p[i].row / ROWS - g * per + 1]++;
                for (u64 c = 0; c < per; c++)
                    of[c + 1] += of[c];
                if (in.size() < of[per]) {
                    Items<Piece>().swap(in);  // (not copied)
                    in.resize(of[per] + of[per] / 4);
                }
                for (const Pieces& x : found[g])
                    for (u64 i = 0; i < x.n; i++)
                        in[of[x.p[i].row / ROWS - g * per]++] = x.p[i];
                for (u64 c = g * per; c < std::min(chunks, (g + 1) * per); c++) {
                    // in order of their first rows, which are all different (`of` is now where they end)
                    const Piece *const u = in.data() + (c > g * per ? of[c - g * per - 1] : 0), *const u1 =
                                                                                                    in.data() +
                                                                                                    of[c - g * per];
                    std::fill(bit.begin(), bit.end(), 0);
                    for (const Piece* p = u; p < u1; p++)
                        bit[p->row % ROWS >> 6] |= 1ULL << (p->row & 63);
                    u32 k = 0;
                    for (size_t i = 0; i < bit.size(); i++) {
                        before[i] = k;
                        k += __builtin_popcountll(bit[i]);
                    }
                    if (v.size() < k)
                        v.resize(k + k / 4);
                    for (const Piece* p = u; p < u1; p++) {
                        const u64 r = p->row % ROWS;
                        v[before[r >> 6] + __builtin_popcountll(bit[r >> 6] & ((1ULL << (r & 63)) - 1))] = *p;
                    }
                    cut_chunk(c, v.data(), k, at_row, leads);
                    pc[c].take(at_row, mem);
                    led[c].take(leads, mem);
                }
            }
        }
        X.drop();
        of_found.clear();
    }

    // the entries and pieces before every line and chunk
    void number() {
        pb.assign(pc.size() + 1, 0);
        for (size_t c = 0; c < pc.size(); c++)
            pb[c + 1] = pb[c] + pc[c].size();
        // f(line, its own rows, its pieces) for the lines of chunk c
        const auto count = [&](u64 c, auto f) {
            for (u64 l = c * CH; l < std::min(h.lines, (c + 1) * CH); l++) {
                RowLine& x = L[l];
                u32 own = 0, starts = 0;
                for (u32 j = 0; j < RT_LW; j++) {
                    own += __builtin_popcountll(x.own[j]);
                    starts += __builtin_popcountll(x.st[j]);
                }
                f(x, own, starts);
            }
        };
        std::vector<u64> eb(pc.size() + 1, 0);
#pragma omp parallel for schedule(static)
        for (size_t c = 0; c < pc.size(); c++) {
            u64 k = 0;
            count(c, [&](RowLine&, u32 own, u32) { k += own; });
            eb[c + 1] = k;
        }
        for (size_t c = 0; c < pc.size(); c++)
            eb[c + 1] += eb[c];
        std::atomic<bool> ok{true};
#pragma omp parallel for schedule(static)
        for (size_t c = 0; c < pc.size(); c++) {
            u64 e = eb[c], p = pb[c];
            count(c, [&](RowLine& x, u32 own, u32 starts) {
                x.e = e;
                x.p = p;
                e += own;
                p += starts;
            });
            if (p != pb[c + 1])
                ok = false;
        }
        const u64 ne = eb.back(), np = pb.back();
        h.ne = ne;
        h.np = np;
        if (!ok)
            throw std::runtime_error("rows: pieces");
    }

    // a line as stored: the rows where own rows or pieces begin or end, if they are RT_K or fewer; else its two
    // bitmaps go to `over` and the line says where
    static void pack_line(const RowLine& x, RtLine& z, std::vector<RtBits>& over) {
        memset(&z, 0, sizeof z);
        memcpy(z.e, &x.e, 5);
        memcpy(z.p, &x.p, 5);
        u32 k = 0;
        u64 own = 0, prev = 0;
        bool low = false;
        for (u32 j = 0; j < RT_LW && k <= RT_K; j++) {
            const u64 o = x.own[j];
            for (u64 m = x.st[j] | ((o ^ (o << 1 | prev)) & o); m && k <= RT_K; m &= m - 1) {
                const u32 r = 64 * j + __builtin_ctzll(m);
                if (k == RT_K) {
                    k++;
                    break;
                }
                if (k)
                    z.at[k - 1] = (u8)r;
                if (r >= 256 && !low) {
                    z.low = (u8)k;
                    low = true;
                }
                own |= (u64)(o >> (r & 63) & 1) << k;
                k++;
            }
            prev = o >> 63;
        }
        if (!low)
            z.low = (u8)k;
        z.k = (u8)k;
        if (k > RT_K) {
            memset(z.at, 0, sizeof z.at);
            z.k = 255;
            const u64 at = over.size();
            memcpy(z.at, &at, 5);
            RtBits b;
            memcpy(b.own, x.own, sizeof b.own);
            memcpy(b.st, x.st, sizeof b.st);
            over.push_back(b);
        } else
            memcpy(z.own, &own, 6);
    }

    void pack_lines() {
        Z.make(h.lines);
        ov.resize(pc.size());
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t c = 0; c < pc.size(); c++)
            for (u64 l = c * CH; l < std::min(h.lines, (c + 1) * CH); l++)
                if (skipped[l]) {
                    memset(&Z[l], 0, sizeof Z[l]);
                    memcpy(Z[l].p, &L[l].p, 5);
                    memcpy(Z[l].e, &L[l].e, 5);
                    if (skipped[l] == ALIAS)
                        Z[l].k = RtLine::ALIAS;
                    else if (skipped[l] == WHOLE)
                        Z[l].k = RtLine::PIECE;
                } else
                    pack_line(L[l], Z[l], ov[c]);
        ob.assign(pc.size() + 1, 0);
        for (size_t c = 0; c < pc.size(); c++)
            ob[c + 1] = ob[c] + ov[c].size();
        h.over = ob.back();
    }

    // the number of the own entry of a row
    u64 entry(u64 row) const {
        const RowLine& x = L[row / RowTab::LR];
        const u32 i = row % RowTab::LR;
        u64 e = x.e;
        for (u32 j = 0; j < i / 64; j++)
            e += __builtin_popcountll(x.own[j]);
        return e + __builtin_popcountll(x.own[i / 64] & ((1ULL << (i & 63)) - 1));
    }

    // rows.bin in memory: header, lines, bitmaps, per piece the entry it points at, the events of the own rows
    // The uncompressed stream is temporary workspace. A line which saves
    // enough space overwrites its interior with a coded copy and its piece
    // targets. After the prefix sums send_events compacts both streams.
    u8* staged = nullptr;
    u64 scratch = 0;
    Items<u64> offsets, raw, original;
    using Tuple = std::array<u32, 8>;
    std::vector<Tuple> dict;
    std::array<u32, RowTab::HOT> aliases = {};
    void compress_ids() {
        // One direct-mapped code per slot. Compare the entire code
        // before using its short representation.
        const auto hash_symbol = [](u32 x) {
            return (x * 0x9e3779b9u) >> 16;
        };
        std::vector<u64> table(65536, ~0ull);
        const u32 w = (u32)h.w;
        if (w <= 14 || w > 30 || h.ne < 65536)
            return;
        // Use otherwise unassigned codes when this keeps the same width
        // and supplies at least a quarter of the desired dictionary.
        const u64 lim = std::min<u64>(h.ne / 192, 1ULL << 19);
        const u64 available = (1ull << w) - h.ndocs;
        const u32 nslots = available >= lim / 4 ? std::min(available, lim) : lim;
        const u32 cw = RowTab::bits(h.ndocs + nslots);
        if (cw > 31)
            return;
        scratch = (h.ne * w + 7) / 8 + 128;
        staged = (u8*)all_pages(big_alloc(scratch), scratch);
#pragma omp parallel for schedule(dynamic, 1)
        for (u64 c = 0; c < chunks; c++)
            own_events(c, staged);
        u8* E = staged;
        static_assert(sizeof(Tuple) == 32);
        dict.resize(nslots);
        const auto key = [&](const u32* p) {
            u64 value;
            memcpy(&value, p, 8);
            return (u32)(_mm_crc32_u64(0, value) * nslots >> 32);
        };
        {
            // Deterministic stratified sampling. One majority vote selects
            // the leading pair per hash slot, another its continuation.
            // Always check the actual IDs before emitting a match.
            constexpr u32 B = 1024, T = 32;
            std::array<std::array<u32, B>, T> freq = {}, cursor;
            const u64 step = std::max<u64>(16, (h.ne + 16 * nslots - 1) / (16 * nslots));
            const u64 m = (h.ne - 8) / step;
            std::vector<u64> samples(m);
            const auto get = [&](u64 i, Tuple& t) {
                const u64 start = i * step + ((u64)((u32)i * 0x9e3779b9u) * step >> 32);
                for (u32 j = 0; j < 8; j++) {
                    const u64 bit = (start + j) * w;
                    u64 x;
                    memcpy(&x, E + (bit >> 3), 8);
                    t[j] = _bzhi_u64(x >> (bit & 7), w);
                }
            };
#pragma omp parallel for schedule(static)
            for (u32 t = 0; t < T; t++)
                for (u64 i = t * m / T; i < (t + 1) * m / T; i++) {
                    Tuple q;
                    get(i, q);
                    ++freq[t][key(q.data()) & (B - 1)];
                }
            u32 prev[B + 1] = {};
            for (u32 g = 0; g < B; g++) {
                u32 x = prev[g];
                for (u32 t = 0; t < T; t++) {
                    cursor[t][g] = x;
                    x += freq[t][g];
                }
                prev[g + 1] = x;
            }
#pragma omp parallel for schedule(static)
            for (u32 t = 0; t < T; t++)
                for (u64 i = t * m / T; i < (t + 1) * m / T; i++) {
                    Tuple q;
                    get(i, q);
                    const u64 slot = key(q.data());
                    samples[cursor[t][slot & (B - 1)]++] = slot << 32 | i;
                }
#pragma omp parallel for schedule(static)
            for (u32 g = 0; g < B; g++) {
                std::vector<u32> pair((nslots + B - 1) / B), tail(pair.size());
                for (u32 i = prev[g]; i < prev[g + 1]; i++) {
                    const u64 sample = samples[i];
                    const u32 slot = sample >> 32, off = slot / B;
                    Tuple q;
                    get((u32)sample, q);
                    auto& v = dict[slot];
                    if (!pair[off]) {
                        v = q;
                        pair[off] = tail[off] = 1;
                    } else if (v[0] == q[0] && v[1] == q[1]) {
                        ++pair[off];
                        if (!tail[off]) {
                            v = q;
                            ++tail[off];
                        } else if (v[2] == q[2] && v[3] == q[3])
                            ++tail[off];
                        else
                            --tail[off];
                    } else
                        --pair[off];
                }
            }
            // Count representative code positions, using a deterministic
            // subsample of the tuple dictionary's training positions.
            std::vector<u32> vocabulary;
            for (u64 i = 0; i < m; i += std::max<u64>(1, m / (1 << 18))) {
                Tuple q;
                get(i, q);
                const u32 slot = key(q.data());
                const auto& ref = dict[slot];
                vocabulary.push_back(q[0] != q[1] && q[0] == ref[0] && q[1] == ref[1] ? h.ndocs + slot : q[0]);
            }
            std::sort(vocabulary.begin(), vocabulary.end());
            std::vector<std::pair<u32, u32>> popularity;
            for (u32 i = 0; i < vocabulary.size();) {
                u32 j = i + 1;
                while (j < vocabulary.size() && vocabulary[i] == vocabulary[j])
                    j++;
                popularity.push_back({j - i, vocabulary[i]});
                i = j;
            }
            std::sort(popularity.rbegin(), popularity.rend());
            u32 used = 0;
            for (const auto& item : popularity) {
                const u32 symbol = item.second, slot = hash_symbol(symbol);
                if (table[slot] != ~0ull)
                    continue;
                aliases[used] = symbol;
                table[slot] = (u64(symbol) << 32) | used;
                if (++used == RowTab::HOT)
                    break;
            }
        }
        constexpr u32 threshold = 48;
        constexpr u32 saving = 8;
        const u64 old = (h.ne * w + 7) / 8;
        original.resize(h.lines + 1);
        original[h.lines] = h.ne;
        offsets.resize(h.lines + 1);
        raw.resize(h.lines + 1);
        offsets[0] = raw[0] = 0;
// (the lines with many entries of their own lie together)
#pragma omp parallel for schedule(dynamic, 1024)
        for (u64 l = 0; l < h.lines; l++) {
            const u64 a = L[l].e, next = l + 1 < h.lines ? L[l + 1].e : h.ne, n = next - a;
            original[l] = a;
            raw[l + 1] = n;
            offsets[l + 1] = 0;
            if (skipped[l] || n < 32)
                continue;
            u32 keep = 0;
            {
                for (u64 j = 0; j < RT_LW; j++)
                    keep += __builtin_popcountll(target[l * RT_LW + j] & L[l].own[j]);
                if (keep * 3 >= n)
                    continue;
            }
            if ((u64)threshold * 8 >= (n - keep) * w)
                continue;
            alignas(64) u32 ids[400] = {}, codes[384];
            // Other workers can already be overwriting their line.
            for (u32 i = 0; i < n; i += 16) {
                const u64 bit = (a + i) * w, left = ((next * w + 7) >> 3) - (bit >> 3);
                const auto valid = left >= 64 ? ~0ull : _bzhi_u64(~0ull, left);
                _mm512_store_si512(ids + i, RowTab::unpack16(E, bit, w, valid));
            }
            for (u32 i = 0; i < n; i++) {
                codes[i] = key(ids + i);
                __builtin_prefetch(dict[codes[i]].data());
            }
            // Six offsets, six masks, 384 codes of up to 31 bits, and
            // seven trailing bytes for the unaligned store.
            static_assert(RT_LR == 384);
            u8 dst[1600] = {};
            u32 bytes = 2 * ((n + 63) / 64);
            for (u32 g = 0; g < n; g += 64) {
                u64 mask = 0, hotmask = 0;
                u32 count = 0, words[64], hotids[64];
                for (u32 j = g; j < std::min<u32>(n, g + 64);) {
                    const u32 slot = codes[j];
                    const auto x = _mm256_loadu_si256((const __m256i*)(ids + j));
                    const auto d = _mm256_loadu_si256((const __m256i*)dict[slot].data());
                    const u32 same = _mm256_cmpeq_epi32_mask(x, d);
                    const u32 match = __builtin_ctz(~same);
                    u32 rep = 1;
                    if (ids[j] == ids[j + 1]) {
                        const u32 eq = _mm512_cmpeq_epi32_mask(_mm512_loadu_si512(ids + j), _mm512_set1_epi32(ids[j]));
                        rep = (u32)__builtin_ctz(~eq);
                    }
                    const u32 k = std::min({std::max(rep, match), g + 64 - j, (u32)n - j});
                    mask |= 1ull << (j - g);
                    const u64 code = k > rep ? h.ndocs + slot : ids[j];
                    const u64 hit = table[hash_symbol(code)];
                    words[count] = code;
                    hotids[count] = (u32)hit;
                    if ((hit >> 32) == code)
                        hotmask |= 1ull << count;
                    count++;
                    j += k;
                }
                const u32 m = __builtin_popcountll(hotmask);
                const u32 maskbytes = (count + 7) / 8, hbytes = (m * RowTab::HW + 7) / 8;
                const u32 shortbytes = maskbytes + hbytes + ((count - m) * cw + 7) / 8;
                const u32 longbytes = (count * cw + 7) / 8;
                // Reject marginal savings to preserve the cheaper
                // fixed-width read on these packets.
                const bool use = shortbytes + saving < longbytes;
                const uint16_t start = bytes | (use ? 0x8000 : 0);
                memcpy(dst + 2 * (g >> 6), &start, 2);
                memcpy(dst + bytes, &mask, 8);
                bytes += 8;
                const auto send = [&](u64 selected, const u32* values, u32 width) {
                    u32 at = 0;
                    for (u64 x = selected; x; x &= x - 1) {
                        const u64 value = values[__builtin_ctzll(x)];
                        u8* p = dst + bytes + (at >> 3);
                        const u64 packed = (value << (at & 7)) | (at & 7 ? *p : 0);
                        memcpy(p, &packed, 8);
                        at += width;
                    }
                    bytes += (at + 7) / 8;
                };
                const u64 present = _bzhi_u64(~0ull, count);
                if (use) {
                    memcpy(dst + bytes, &hotmask, maskbytes);
                    bytes += maskbytes;
                    send(hotmask, hotids, RowTab::HW);
                    send(present & ~hotmask, words, cw);
                } else
                    send(present, words, cw);
            }
            if (bytes + threshold < (n - keep) * w / 8) {
                // A line saves at least 16 bytes, enough for alignment at
                // both ends and padding for the final copy_bits call.
                u8* dst2 = E + ((a * w + 7) >> 3);
                memcpy(dst2, dst, bytes);
                if (keep) {
                    dst2[bytes + ((keep * w + 7) >> 3) - 1] = 0;
                    BitWriter kept(dst2 + bytes, 0);
                    u32 cursor = 0;
                    for (u32 j = 0; j < RT_LW; j++) {
                        const u64 bits = L[l].own[j], selected = bits & target[l * RT_LW + j];
                        for (u64 x = selected; x; x &= x - 1) {
                            const u32 ordinal = cursor + __builtin_popcountll(bits & ((x & -x) - 1));
                            kept.put(ids[ordinal], w);
                        }
                        cursor += __builtin_popcountll(bits);
                    }
                    kept.end();
                }
                offsets[l + 1] = bytes;
                raw[l + 1] = keep;
            }
        }
        for (u64 i = 0; i < h.lines; i++) {
            raw[i + 1] += raw[i];
            offsets[i + 1] += offsets[i];
        }
        const u64 rawsize = (raw.back() * w + 7) / 8;
        const u64 dbytes = (dict.size() + RowTab::HOT) * sizeof(Tuple);
        const u64 newb = rawsize + offsets.back() + dbytes;
        if (newb < old && newb < RowTab::COLD) {
            h.dict_slots = nslots;
            h.event_bytes = newb;
            h.raw_ids = raw.back();
#pragma omp parallel for schedule(static)
            for (u64 l = 0; l < h.lines; l++) {
                if (offsets[l + 1] > offsets[l])
                    for (u32 j = 0; j < RT_LW; j++)
                        L[l].own[j] &= target[l * RT_LW + j];
                L[l].e = raw[l];
                const bool pack = offsets[l + 1] > offsets[l];
                const u64 addr = pack ? RowTab::COLD | (rawsize + offsets[l]) : raw[l];
                memcpy(Z[l].e, &addr, 5);
            }
        }
    }
    void send_events(u64 c) {
        const u64 first = c * CH, end = std::min(h.lines, first + CH);
        u8* E = file + RowTab::at_e(h) + RowTab::data_at(h);
        const u64 rawsize = (raw.back() * h.w + 7) / 8;
        BitWriter writer(E, raw[first] * h.w);
        u64 begin = original[first];
        for (u64 l = first; l < end; l++)
            if (offsets[l + 1] > offsets[l]) {
                writer.copy_bits(staged, begin * h.w, (original[l] - begin) * h.w);
                const u64 bytes = offsets[l + 1] - offsets[l];
                const u8* src = staged + ((original[l] * h.w + 7) >> 3);
                memcpy(E + rawsize + offsets[l], src, bytes);
                writer.copy_bits(src + bytes, 0, (raw[l + 1] - raw[l]) * h.w);
                begin = original[l + 1];
            }
        writer.copy_bits(staged, begin * h.w, (original[end] - begin) * h.w);
        writer.end();
    }
    void drop_stage() {
        if (staged) {
            big_drop(staged, scratch);
            staged = nullptr;
        }
        Items<u64>().swap(original);
        Items<u64>().swap(offsets);
        Items<u64>().swap(raw);
        std::vector<Tuple>().swap(dict);
    }
    void lay_out() {
        compress_ids();
        target.drop();
        std::vector<u8>().swap(skipped);
        std::vector<u64> lengths(pc.size() + 1);
#pragma omp parallel for schedule(static)
        for (size_t c = 0; c < pc.size(); c++) {
            u64 z = 0;
            for (u64 l = c * CH; l < std::min(h.lines, (c + 1) * CH); l++) {
                // Only direct raw IDs need a handle. Inline records retain the ordinary format.
                if (Z[l].k == 1 && (Z[l].own[0] & 1) && !(RowTab::get5(Z[l].e) & RowTab::COLD))
                    Z[l].k = RtLine::OWN;
                z += RowTab::line_size(Z[l]);
            }
            lengths[c + 1] = z;
        }
        for (size_t c = 0; c < pc.size(); c++)
            lengths[c + 1] += lengths[c];
        h.packed_size = lengths.back();
        if ((h.packed_size >> 3) > UINT32_MAX)
            throw std::runtime_error("row directory too large");
        // Release the unused representation before allocating rows.bin.
        if (h.dict_slots)
            kept.memory.clear();
        else
            drop_stage();
        const u32 pw = RowTab::bits(h.dict_slots ? h.raw_ids : h.ne);
        file = (u8*)all_pages(big_alloc(RowTab::bytes(h)), RowTab::bytes(h));
        memcpy(file, &h, sizeof h);
        if (h.dict_slots)
            memcpy(file + RowTab::at_e(h), dict.data(), dict.size() * sizeof(Tuple));
        if (h.dict_slots) {
            u32* hot = (u32*)(file + RowTab::at_e(h) + dict.size() * sizeof(Tuple));
            for (const u32 code : aliases) {
                if (code < h.ndocs)
                    std::fill(hot, hot + 8, code);
                else
                    memcpy(hot, dict[code - h.ndocs].data(), 32);
                hot += 8;
            }
        }
        u8* const P = file + RowTab::at_p(h);
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t c = 0; c < pc.size(); c++) {
            const u64 a = c * CH, e = std::min(h.lines, a + CH);
            for (u64 l = a; l < e; l++)
                if (Z[l].k == 255) {
                    const u64 y = RowTab::get5(Z[l].at) + ob[c];
                    memcpy(Z[l].at, &y, 5);
                }
            static_assert(CH % 8 == 0);
            u64* pos = (u64*)(file + sizeof h);
            u8* headers = file + RowTab::at_lines(h);
            u64 byte = lengths[c];
            for (u64 l = a; l < e; l++) {
                const RtLine& z = Z[l];
                if (!(l & 7))
                    pos[l >> 3] = byte >> 3;
                pos[l >> 3] |= (u64)(RowTab::line_size(z) >> 3) << (32 + 4 * (l & 7));
                if (!z.k)
                    continue;
                u8* dst = headers + byte;
                if (z.k == RtLine::ALIAS)
                    memcpy(dst, &handles[l], 8);
                else if (z.k == RtLine::OWN || z.k == RtLine::PIECE) {
                    const u64 base = z.k == RtLine::OWN ? RowTab::get5(z.e) : entry(handles[l]);
                    const u64 code = RowTab::direct_handle(base);
                    memcpy(dst, &code, 8);
                } else if (z.k == 255)
                    memcpy(dst, &z, 17);
                else {
                    memcpy(dst, &z, 11 + z.k);
                    memcpy(dst + 11 + z.k, z.own, (z.k + 7) >> 3);
                }
                byte += RowTab::line_size(z);
            }
            if (c + 1 == pc.size() && !(e & 7))
                pos[e >> 3] = byte >> 3;
            if (!ov[c].empty())
                memcpy(file + RowTab::at_maps(h) + ob[c] * sizeof(RtBits), ov[c].data(), ov[c].size() * sizeof(RtBits));
            BitWriter pieces(P, pb[c] * pw);
            for (size_t i = 0; i < pc[c].size(); i++) {
                if (i + 16 < pc[c].size()) {
                    const RowLine* x = &L[pc[c][i + 16] / RowTab::LR];  // may lie on two lines of memory
                    __builtin_prefetch(x);
                    __builtin_prefetch(&x->e);
                }
                pieces.put(entry(pc[c][i]), pw);
            }
            pieces.end();
            if (h.dict_slots)
                send_events(c);
            else
                own_events(c, file + RowTab::at_e(h));
        }
        if (h.dict_slots)
            drop_stage();
        std::vector<std::vector<RtBits>>().swap(ov);

        handles.drop();
        Z.drop();
        L.drop();
        of_chunks.clear();
        if (!h.dict_slots)
            kept.memory.clear();
    }
    // the events of the rows of chunk c with own entries
    void own_events(u64 c, u8* out_ids) {
        const u64 a = c * ROWS, e = std::min(n, a + ROWS);
        const auto& v = led[c];
        std::vector<std::pair<u64, u32>> other;  // rows that are not kept, with their events
        for (const Led& x : v)
            for (u64 i = 0; i < x.n; i++)
                if (!kept.has(x.row + i))
                    other.push_back({x.row + i, 0});
        size_t k = 0;
        std::vector<u64> to(other.size());
        for (const Led& x : v)
            for (u64 i = 0; i < x.n; i++)
                if (!kept.has(x.row + i))
                    to[k++] = x.at + i;
        for (size_t i = 0; i < k; i++) {
            if (i + 32 < k)
                __builtin_prefetch(&kept.blocks[to[i + 32] / KeptEvents::BLOCK]);
            if (i + 16 < k)
                kept.fetch(to[i + 16]);
            if (!kept.has(to[i]))
                throw std::runtime_error("rows: an event is not there");
            other[i].second = kept.at(to[i]);
        }
        BitWriter out(out_ids, entry(a) * h.w);

        k = 0;
        // A chunk starts at a kept-events block boundary. Copy spans of the original packed list
        // between edits. A removed run of whole words only advances the source cursor.
        static_assert(ROWS % KeptEvents::BLOCK == 0);
        for (u64 base = a; base < e; base += KeptEvents::BLOCK) {
            const KeptEvents::Block& block = kept.blocks[base / KeptEvents::BLOCK];
            u64 next = 0;
            const u64 end = std::min(e, base + KeptEvents::BLOCK);
            for (u64 row = base; row < end; row += 64) {
                const u64 i = (row - base) >> 6;
                const u64 x = L[row / RowTab::LR].own[row % RowTab::LR >> 6];
                const u64 on = block.on[i];
                if (x == on)
                    continue;
                if (!x) {
                    const u64 at = block.before[i];
                    if (at > next)
                        out.copy_bits(block.e, next * h.w, (at - next) * h.w);
                    next = at + __builtin_popcountll(on);
                    continue;
                }
                // Only the changed bits interrupt a continuous copy from this block.
                for (u64 m = x ^ on; m; m &= m - 1) {
                    const u32 bit = __builtin_ctzll(m);
                    const u64 at = block.before[i] + __builtin_popcountll(on & ((1ULL << bit) - 1));
                    out.copy_bits(block.e, next * h.w, (at - next) * h.w);
                    if ((x >> bit) & 1) {
                        if (k == other.size() || other[k].first != row + bit)
                            throw std::runtime_error("rows: missing inserted event");
                        out.put(other[k++].second, (u32)h.w);
                        next = at;
                    } else
                        next = at + 1;
                }
            }
            const u64 last = (end - base - 1) >> 6;
            const u64 all = block.before[last] + __builtin_popcountll(block.on[last]);
            out.copy_bits(block.e, next * h.w, (all - next) * h.w);
        }
        if (k != other.size())
            throw std::runtime_error("rows: unused inserted event");
        out.end();
    }

    // The code of an ID is its low bits and an index into a 16-entry
    // palette of high bits. One block always starts on a byte boundary.
    static u64 pack_palette(const u8* src, u8* output, u32 n, u32 w) {
        const u32 bytes = (n * w + 7) / 8;
        const auto literal = [&]() {
            memcpy(output, src, bytes);
            return (u64)w << 40 | bytes;
        };
        if (n != 64 || w < 18 || w > 30)
            return literal();
        u32 ids[64], tmp[64], chosen[64];
        for (u32 i = 0; i < 64; i += 16)
            _mm512_storeu_si512(ids + i, RowTab::unpack16(src, i * w, w));
        u32 size = bytes, width = w, low = 0, count = 0;
        uint16_t palette[16] = {};
        for (u32 k : {w - 16, w - 12, w - 8}) {
            if (8 * (k + 1) + 2 >= size)
                continue;
            __m512i v = _mm512_set1_epi32(-1);
            u32 used = 0;
            for (u32 i = 0; i < 64; i++) {
                const auto key = _mm512_set1_epi32(ids[i] >> k);
                const u32 at = __builtin_ctz((u32)_mm512_cmpeq_epi32_mask(v, key) | (1u << used));
                if (at == 16) {
                    ++used;
                    break;
                }
                if (at == used) {
                    v = _mm512_mask_mov_epi32(v, 1u << used, key);
                    ++used;
                }
                tmp[i] = _bzhi_u32(ids[i], k) | at << k;
            }
            if (used > 16)
                continue;
            const u32 bits = k + RowTab::bits(used), price = used * 2 + bits * 8;
            if (price >= size)
                continue;
            size = price;
            width = bits;
            count = used;
            low = k;
            _mm256_storeu_si256((__m256i*)palette, _mm512_cvtepi32_epi16(v));
            memcpy(chosen, tmp, sizeof chosen);
        }
        if (!count)
            return literal();
        memcpy(output, palette, 2 * count);
        u8* dst = output + 2 * count;
        u64 val = 0;
        u32 bits = 0;
        for (u32 i = 0; i < 64; i++) {
            val |= (u64)chosen[i] << bits;
            bits += width;
            if (bits >= 32) {
                const u32 word = (u32)val;
                memcpy(dst, &word, 4);
                val >>= 32;
                bits -= 32;
                dst += 4;
            }
        }
        return (u64)count << 56 | (u64)low << 48 | (u64)width << 40 | size;
    }
    // The worker that frees the mapping still needs its allocation size.
    u64 original_file_bytes = 0;
    void palette() {
        if (!h.dict_slots || h.raw_ids < 65536 || h.w < 18 || h.w > 30)
            return;
        const u64 n = (h.raw_ids + 63) / 64;
        std::vector<u64> offsets(n + 1);
        const u64 rawsize = (h.raw_ids * h.w + 7) / 8, table = (n + 1) * 8;
        const u64 stride = 8 * h.w;
        u8* E = file + RowTab::at_e(h) + RowTab::data_at(h);
        u8* tmp = big_alloc(rawsize + 64);
#pragma omp parallel for schedule(static)
        for (u64 i = 0; i < n; i++)
            offsets[i] =
                pack_palette(E + i * stride, tmp + i * stride, (u32)std::min<u64>(64, h.raw_ids - 64 * i), h.w);
        u64 bytes = 0;
        for (u64 i = 0; i < n; i++) {
            const u64 size = offsets[i] & RowTab::M40;
            offsets[i] = (offsets[i] & ~RowTab::M40) | bytes;
            bytes += size;
        }
        offsets[n] = bytes;
        if (bytes + table < rawsize) {
            original_file_bytes = RowTab::bytes(h);
            const u64 inline_bytes = h.event_bytes - RowTab::data_at(h) - rawsize;
            memcpy(E, offsets.data(), table);
#pragma omp parallel for schedule(static)
            for (u64 i = 0; i < n; i++) {
                const u64 a = offsets[i] & RowTab::M40, b = offsets[i + 1] & RowTab::M40;
                memcpy(E + table + a, tmp + i * stride, b - a);
            }
            memmove(E + table + bytes, E + rawsize, inline_bytes);
            h.palette_bytes = bytes;
            h.event_bytes -= rawsize - bytes - table;
            memcpy(file, &h, sizeof h);
        }
        big_drop(tmp, rawsize + 64);
    }

    void make() {
        mark_chosen_strings();
        find_stretches();
        find_pieces();
        cut_lines();
        number();
        pack_lines();
        lay_out();
        palette();
    }

    // every row is read back from the table; returns the blocks that differ
    u64 wrong_blocks() const {
        RowTab R;
        R.set(file);
        R.bind(s.bwt, s.h.C);
        u64 bad = 0;
#pragma omp parallel reduction(+ : bad)
        {
            constexpr u64 BLOCK = KeptEvents::BLOCK;
            std::vector<u32> o(BLOCK + 8);
#pragma omp for schedule(dynamic, 16)
            for (u64 b = 0; b < kept.check.size(); b++) {
                const u64 a = b * BLOCK, m = std::min(n - a, BLOCK);
                R.docs(a, a + m, o.data());
                bad += KeptEvents::checksum(o.data(), m) != kept.check[b];
            }
        }
        return bad;
    }

    void write_newest(const std::string& dir) {
        MxHeader m;
        m.n = n;
        m.n1 = (n + 63) / 64;
        m.n2 = (n + 4095) / 4096;
        Zeros<u32>& newest = kept.newest;
        m.last = s.h.ndocs ? (u32)(s.h.ndocs - 1) : 0;
        std::vector<MxCode> codes((m.second() - sizeof m) / sizeof(MxCode));
        const MxValues map{codes.data(), m.last};
        // Round both levels alike. Otherwise a parent could have a smaller
        // bound than a child, and successive time windows could skip that child.
#pragma omp parallel for schedule(static)
        for (u64 b = 0; b < m.n2; b++) {
            MxCode best = std::numeric_limits<MxCode>::max();
            for (u64 i = b * 64; i < std::min(m.n1, b * 64 + 64); i++) {
                codes[i] = map.code(newest[i]);
                best = std::min(best, codes[i]);
            }
            newest[m.n1 + b] = map.bound(best);
        }
        const FilePieces f(dir + "/mx.bin", m.second() + m.n2 * 4);
        f.put(&m, sizeof m, 0);
        f.put(codes.data(), m.second() - sizeof m, sizeof m);
        f.put(newest + m.n1, m.n2 * 4, m.second());
        f.close();
        newest.drop();
    }

    void drop() {
        big_drop(file, original_file_bytes ? original_file_bytes : RowTab::bytes(h));
        file = nullptr;
    }

    // rows.bin and mx.bin of the index in dir, once make() is done
    void write(const std::string& dir, bool checked_in_tree = false) {
        const u64 B = RowTab::bytes(h);
        const FilePieces f(dir + "/rows.bin", B);
        // The tree pass reads this buffer while the file is written. Keep its mapping stable
        // until the last reader finishes and drop the buffer in one operation.
        std::thread out([&] {
            constexpr u64 C = 1 << 26;
#pragma omp parallel for schedule(dynamic, 1) num_threads(4)
            for (u64 a = 0; a < B; a += C) {
                f.put(file + a, std::min(C, B - a), a);
            }
        });
        std::thread newest([&] { write_newest(dir); });
        const u64 bad = checked_in_tree ? 0 : wrong_blocks();
        out.join();
        newest.join();
        if (bad)
            throw std::runtime_error("rows: " + std::to_string(bad) + " wrong blocks");
        f.close();
        printf(
            "rows.bin %.2f GB (lines %.2f, bitmaps %.2f, pieces %.2f, entries %.2f): %.4f of the rows with own entries "
            "(%llu bits), %.2f pieces per 64 rows, %.1f found per 64 rows\n",
            B / 1e9, RowTab::at_maps(h) / 1e9, h.over * sizeof(RtBits) / 1e9,
            h.np * RowTab::bits(h.dict_slots ? h.raw_ids : h.ne) / 8e9,
            (h.dict_slots ? h.event_bytes : (h.ne * h.w + 7) / 8) / 1e9, (double)h.ne / n, (long long unsigned)h.w,
            h.np * 64.0 / n, (double)steps * 64 / n);
    }
};

}  // namespace ilogs_search
