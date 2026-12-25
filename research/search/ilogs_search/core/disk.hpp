// Index files that stay on a disk (Region with ram = false): asking for pages before they are used.
//
// A page that is not in memory costs a wait of about 80 us when it is touched, one page after another. The searches
// already say what they will read next, to overlap their waits for memory (hint); here the same calls ask the kernel
// for the page, which returns at once (3 to 5 us), so that all pages of a round are read during one wait.
//
// Which pages were asked for is a bit per page of the address space, so that a page is asked for once. The kernel may
// drop a page again: then its bit is wrong and the page costs a wait. So all bits are set back (forget) after pages
// of an eighth of the memory of the machine have been asked for.
#pragma once
#include <mutex>
#include <sys/mman.h>
#include <unistd.h>
#include "core/types.hpp"

namespace ilogs_search {

inline bool g_on_disk = false;  // some file of an open index is not held in memory

struct Disk {
    static constexpr u64 PAGE = 4096;
    u64* may = nullptr;  // a bit per page of all addresses: a page of an index file that was not asked for yet
    std::vector<std::pair<u64, u64>> files;  // their first page and the page after the last one
    std::mutex lock;
    std::atomic<u64> asked{0};
    const u64 most = std::max<u64>(1 << 16, (u64)sysconf(_SC_PHYS_PAGES) / 8);

    void set(u64 a, u64 e, bool on) {
        for (; a < e; a = (a | 63) + 1) {
            const u64 n = std::min(e, (a | 63) + 1) - a, m = (n == 64 ? ~0ULL : (1ULL << n) - 1) << (a & 63);
            if (on)
                __atomic_fetch_or(may + (a >> 6), m, __ATOMIC_RELAXED);
            else
                __atomic_fetch_and(may + (a >> 6), ~m, __ATOMIC_RELAXED);
        }
    }
    void add(const u8* p, u64 n);
    void remove(const u8* p, u64 n) {
        std::lock_guard<std::mutex> g(lock);
        const std::pair<u64, u64> x{(u64)p / PAGE, ((u64)p + n + PAGE - 1) / PAGE};
        const auto i = std::find(files.begin(), files.end(), x);
        if (i == files.end())
            return;
        files.erase(i);
        g_on_disk = !files.empty();
        set(x.first, x.second, false);
    }
    void forget() {
        std::lock_guard<std::mutex> g(lock);
        asked = 0;
        for (auto& x : files)
            set(x.first, x.second, true);
    }
    [[gnu::noinline, gnu::cold]] void page(const void* p) {
        const u64 a = (u64)p / PAGE;
        if (!(a >> 35) && __atomic_load_n(may + (a >> 6), __ATOMIC_RELAXED) >> (a & 63) & 1)
            ask(a, a + 1);
    }
    [[gnu::noinline, gnu::cold]] void ask(u64 a, u64 e) {  // pages [a, e)
        while (a < e) {
            const u64 n = std::min(e, (a | 63) + 1) - a, m = (n == 64 ? ~0ULL : (1ULL << n) - 1) << (a & 63);
            u64* const w = may + (a >> 6);
            u64 x = __atomic_load_n(w, __ATOMIC_RELAXED) & m;
            if (x)
                x &= __atomic_fetch_and(w, ~m, __ATOMIC_RELAXED);
            while (x) {  // neighbors in one read
                const u64 i = __builtin_ctzll(x), k = ~(x >> i) ? __builtin_ctzll(~(x >> i)) : 64;
                madvise((void*)(((a & ~63ULL) + i) * PAGE), k * PAGE, MADV_WILLNEED);
                asked.fetch_add(k, std::memory_order_relaxed);
                x = i + k >= 64 ? 0 : x >> (i + k) << (i + k);
            }
            a += n;
        }
        if (asked.load(std::memory_order_relaxed) > most)
            forget();
    }
};
inline Disk g_disk;
inline void Disk::add(const u8* p, u64 n) {
    std::lock_guard<std::mutex> g(lock);
    if (!may) {
        void* const m = mmap(nullptr, (1ULL << 47) / PAGE / 8, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (m == MAP_FAILED)
            return;  // no reading ahead
        may = (u64*)m;
    }
    files.push_back({(u64)p / PAGE, ((u64)p + n + PAGE - 1) / PAGE});
    set(files.back().first, files.back().second, true);
    g_on_disk = true;
}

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

}  // namespace ilogs_search
