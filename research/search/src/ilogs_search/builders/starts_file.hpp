// starts.bin (index/starts.hpp) from the pages of listed.bin
#pragma once
#include "builders.hpp"
#include "index/listed.hpp"
#include "index/starts.hpp"

namespace ilogs_search {

// page(i): the pages of listed.bin
template <class F> static u64 write_starts(const std::string& f, u64 n, u64 pages, F page, int threads) {
    constexpr u64 RANGES = 1024;
    constexpr double FULL = 0.9;  // so many of the entries are used
    struct __attribute__((packed)) Entry {
        u64 hash;
        u32 at;
    };
    SbHeader h;
    h.n = n;
    h.pages = pages;
    h.bits = 64 - __builtin_clzll(pages * 64 - 1);
    if (h.bits > 32)
        throw std::runtime_error("listed.bin has too many pages");
    for (u32 L : Starts::LENS)
        h.lens |= 1ULL << L;
    // A key longer than 8 bytes may use its prefix's line instead.
    // Keep all 8-byte keys and the exceptions. An older reader will see
    // just the complete lengths in lens, which still answer every query.
    constexpr u64 KEEP = ((1ULL << 9) - 1) | (1ULL << 16);
    const u64 lengths = h.lens;
    h.pad = (1ULL << 63) | (h.lens & ~KEEP);
    h.lens &= KEEP;
    // the entries by the ranges of lines that they go to, in the order of the pages whatever the threads are
    std::vector<std::vector<std::vector<Entry>>> v(threads, std::vector<std::vector<Entry>>(RANGES));
#pragma omp parallel for schedule(static, 1) num_threads(threads)
    for (int t = 0; t < threads; t++)
        for (u64 i = pages * t / threads; i < pages * (t + 1) / threads; i++) {
            const u8* const p = page(i);
            // At a page boundary, any prefix inherited from the preceding
            // page is necessarily on a different line.
            u32 recent[33];
            std::fill(recent, recent + 33, ~0u);
            Listing::each_at(p, [&](const u8* text, u32 pd, u32 d, u32 line) {
                for (u64 m = lengths & ((1ULL << (d + 1)) - (1ULL << (pd + 1))); m; m &= m - 1) {
                    const u32 L = __builtin_ctzll(m);
                    if (h.lens >> L & 1)
                        recent[L] = line;
                    else if (recent[L > 16 ? 16 : 8] == line)
                        continue;
                    const u64 g = Starts::hash(text, L);
                    v[t][reduce(g, RANGES)].push_back({g, (u32)(i * 64 + line)});
                }
            });
        }
    for (auto& x : v)
        for (auto& y : x)
            h.ent += y.size();
    h.lines = (u64)(h.ent / (FULL * Starts::PER)) / RANGES * RANGES + RANGES;  // whole ranges
    BigArray<u8> to(h.lines * 64);
    u8* const S = &to[0];
    // false: the line x is full, and keeps a bit of the hash
    const auto put = [&](u8* x, const Entry& e) {
        const u32 used = (u32)__builtin_ctz(
            _mm_cmpeq_epi8_mask(_mm_loadu_si128((const __m128i*)x), _mm_setzero_si128()) | 1u << Starts::PER);
        if (used == Starts::PER) {
            const u32 y = Starts::word(x, Starts::PER) | Starts::passed(e.hash);
            memcpy(x + 5 * Starts::PER, &y, 4);
            return false;
        }
        x[used] = Starts::first(e.hash);
        const u32 y = Starts::further(e.hash, (u32)h.bits) | e.at;
        memcpy(x + Starts::PER + 4 * used, &y, 4);
        return true;
    };
    const u64 own = h.lines / RANGES;
    std::vector<std::vector<Entry>> over(RANGES);  // those that go past the end of their range
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (u64 k = 0; k < RANGES; k++) {
        u8 *const a = S + 64 * own * k, *const e = a + 64 * own;
        memset(a, 0, e - a);
        for (auto& x : v) {
            const std::vector<Entry>& y = x[k];
            for (size_t i = 0; i < y.size(); i++) {
                if (i + 16 < y.size())
                    __builtin_prefetch(S + 64 * reduce(y[i + 16].hash, h.lines), 1);
                u8* z = S + 64 * reduce(y[i].hash, h.lines);
                while (z < e && !put(z, y[i]))
                    z += 64;
                if (z == e)
                    over[k].push_back(y[i]);
            }
            std::vector<Entry>().swap(x[k]);
        }
    }
    for (u64 k = 0; k < RANGES; k++)
        for (const Entry& y : over[k])
            for (u64 z = (k + 1) % RANGES * own; !put(S + 64 * z, y);)
                z = z + 1 == h.lines ? 0 : z + 1;
    const u64 bytes = sizeof h + h.lines * 64, C = 1 << 26;
    FilePieces file(f, bytes);
    file.put(&h, sizeof h, 0);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (u64 a = 0; a < h.lines * 64; a += C)
        file.put(S + a, std::min(C, h.lines * 64 - a), sizeof h + a);
    file.close();
    printf("{\"starts\": %lu, \"lines\": %lu, \"bytes\": %lu}\n", h.ent, h.lines, bytes);
    return bytes;
}

}  // namespace ilogs_search
