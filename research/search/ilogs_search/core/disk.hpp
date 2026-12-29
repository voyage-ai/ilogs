// Index files that stay on a disk (Region with ram = false): asking for pages before they are used.
//
// A page that is not in memory costs a wait of about 80 us when it is touched, one page after another. The searches
// already say what they will read next, to overlap their waits for memory (hint); here the same calls ask the kernel
// for the page, which returns at once (3 to 5 us), so that all pages of a round are read during one wait.
//
// A page is asked for once in about 8 seconds, and not once for all: the system takes pages back when others need the
// memory, with many segments per machine all the time, and then a page that still counted as asked for cost a wait.
// More often is not better: each call takes time, also for a page that is in memory. What was asked for when is one
// word per 32 pages of the address space, so that a hint for a page that is there costs one look.

#pragma once
#include "core/lock.hpp"
#include <mutex>
#include <sys/mman.h>
#include <sys/resource.h>
#include <time.h>
#include "core/types.hpp"

namespace ilogs_search {

inline bool g_on_disk = false;  // some file of an open index is not held in memory

struct Disk {
    static constexpr u64 PAGE = 4096;
    // per 32 pages of all addresses: the period in which some were last asked for << 32 | a bit for each that was asked
    // for in it. Period 0: no index file; 1: none was asked for yet
    u64* asked = nullptr;
    // Set by the programs that search. The builders read files that were just written and so are in memory, for longer
    // than a period: asking for their pages again and again made a build take 3.7 times the CPU time
    bool wanted = false;
    std::atomic<u64> now{2};                 // this period
    std::vector<std::pair<u64, u64>> files;  // their first page and the page after the last one
    Lock lock;

    void set(u64 a, u64 e, u64 x) {
        for (; a < e; a++)
            __atomic_store_n(asked + a, x, __ATOMIC_RELAXED);
    }
    void add(const u8* p, u64 n) {
        if (!wanted)
            return;
        std::lock_guard<Lock> g(lock);
        if (!asked) {
            void* const m = mmap(nullptr, (1ULL << 47) / PAGE / 32 * 8, PROT_READ | PROT_WRITE,
                                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (m == MAP_FAILED)
                return;  // no reading ahead
            asked = (u64*)m;
        }
        files.push_back({(u64)p / PAGE, ((u64)p + n + PAGE - 1) / PAGE});
        set(files.back().first / 32, (files.back().second + 31) / 32, 1ULL << 32);
        g_on_disk = true;
    }
    void remove(const u8* p, u64 n) {
        std::lock_guard<Lock> g(lock);
        const std::pair<u64, u64> x{(u64)p / PAGE, ((u64)p + n + PAGE - 1) / PAGE};
        const auto i = std::find(files.begin(), files.end(), x);
        if (i == files.end())
            return;
        files.erase(i);
        g_on_disk = !files.empty();
        set((x.first + 31) / 32, x.second / 32, 0);  // the words at the ends may also be of other files
    }
    void forget() {
        std::lock_guard<Lock> g(lock);
        for (auto& x : files)
            set(x.first / 32, (x.second + 31) / 32, 1ULL << 32);
    }
    // which period is it? Every search asks when it begins, and ask(), for the calls that do not
    void tick() {
        timespec t;
        if (g_on_disk && !clock_gettime(CLOCK_MONOTONIC_COARSE, &t))
            now.store((u64)t.tv_sec / 8 + 2, std::memory_order_relaxed);
    }
    [[gnu::noinline, gnu::cold]] void page(const void* p) {
        const u64 a = (u64)p / PAGE;
        if (a >> 35)
            return;
        const u64 x = __atomic_load_n(asked + a / 32, __ATOMIC_RELAXED);
        if (x >> 32 == now.load(std::memory_order_relaxed) ? !(x >> a % 32 & 1) : x >> 32 != 0)
            ask(a, a + 1);
    }
    [[gnu::noinline, gnu::cold]] void ask(u64 a, u64 e) {  // pages [a, e)
        tick();
        const u64 t = now.load(std::memory_order_relaxed);
        u64 b = a, c = a;  // [b, c): neighbors, in one read
        const auto read = [&] {
            if (b < c)
                madvise((void*)(b * PAGE), (c - b) * PAGE, MADV_WILLNEED);
        };
        while (a < e) {
            const u64 z = std::min(e, (a | 31) + 1), m = (~0ULL >> (64 - (z - a))) << a % 32;
            u64* const w = asked + a / 32;
            u64 x = __atomic_load_n(w, __ATOMIC_RELAXED), was;
            do {
                was = x >> 32 == t ? x & 0xFFFFFFFF : 0;
                if (!(x >> 32) || !(m & ~was)) {
                    was = m;
                    break;
                }
            } while (!__atomic_compare_exchange_n(w, &x, t << 32 | was | m, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
            for (u64 v = m & ~was, y; v; v &= v - 1) {
                y = a / 32 * 32 + __builtin_ctzll(v);
                if (y != c) {
                    read();
                    b = y;
                }
                c = y + 1;
            }
            a = z;
        }
        read();
    }
};
inline Disk g_disk;

// fetch the cache line of p ahead of its use; its page, if the file is on a disk
static inline void hint(const void* p) {
    __builtin_prefetch(p);
    if (__builtin_expect(g_on_disk, 0))
        g_disk.page(p);
}
// the pages of p[0, n), when the file is on a disk: what is read in one go or by a binary search
static inline void hint_pages(const void* p, u64 n) {
    if (__builtin_expect(g_on_disk, 0) && n)
        g_disk.ask((u64)p >> 12, (((u64)p + n - 1) >> 12) + 1);
}
// what this thread had read from disks so far, also ahead: unchanged by a hint for pages that are in memory
static inline long disk_reads() {
    rusage u;
    getrusage(RUSAGE_THREAD, &u);
    return u.ru_inblock;
}

}  // namespace ilogs_search
