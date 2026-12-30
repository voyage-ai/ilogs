// Index files that stay on a disk (Region with ram = false): asking for pages before they are used.
//
// A page that is not in memory costs a wait of about 80 us when it is touched, one page after another. The searches
// already say what they will read next, to overlap their waits for memory (hint); here the same calls ask the kernel
// for the page, which returns at once (3 to 5 us), so that all pages of a round are read during one wait.
//
// A page is asked for once in about 8 seconds, and not once for all: the system takes pages back when others need the
// memory, with many segments per machine all the time, and then a page that still counted as asked for cost a wait.
// More often is not better: each call takes time, also for a page that is in memory. What was asked for when is one
// word per 16 pages of the address space, so that a hint for a page that is there costs one look.
//
// The same calls say which pages came from a disk for this search. Where the segment has checksums (sums.hpp), a thread
// keeps a list of those that nobody has compared yet, or not for long, and settle(), at the end of every search, compares
// them: 0.2 us for a page. It throws if one is damaged, so no answer is made from it, and the next search that needs
// the page finds out again. A page that was asked for but is still on its way was not used, and stays to be compared.
// A page whose numbers say where to read next is compared before they are used (also_read): with others the search
// could read and write anywhere, or never end.
// The promise: every page is compared when it is first read, and again when it is used more than compare_again seconds
// (switches.hpp) after that; until then it is believed, also if it left memory meanwhile and was read once more.

#pragma once
#include "core/lock.hpp"
#include "core/sums.hpp"
#include "core/switches.hpp"
#include <algorithm>
#include <map>
#include <mutex>
#include <tuple>
#include <sys/mman.h>
#include <sys/resource.h>
#include <time.h>
#include <x86intrin.h>
#include <vector>
#include "core/types.hpp"

namespace ilogs_search {

// what this thread had read from disks so far, also ahead: unchanged by a hint for pages that are in memory
static inline long disk_reads() {
    rusage u;
    getrusage(RUSAGE_THREAD, &u);
    return u.ru_inblock;
}
inline bool g_on_disk = false;  // some file of an open index is not held in memory

struct Disk {
    static constexpr u64 PAGE = 4096;
    // Pages of one call. The system reads at most the larger of the read-ahead (128 KB unless set otherwise) and the
    // longest request of the device (often 1.25 MB) for a call, and leaves out the rest without saying so
    static constexpr u64 CALL = 32;
    static constexpr u64 PER = 16;  // pages per word
    static constexpr u64 PERIOD = 8;  // seconds
    // per 16 pages of all addresses: the period in which some were last asked for << 32 | a bit for each that was
    // compared with its checksum (or has none), in it or in one of the same `again` periods << 16 | a bit for each that
    // was asked for in it. Period 0: no index file; 1: none was asked for yet
    u64* asked = nullptr;
    // Set by the programs that search. The builders read files that were just written and so are in memory, for longer
    // than a period: asking for their pages again and again made a build take 3.7 times the CPU time
    bool wanted = false;
    std::atomic<u64> now{2};  // this period
    u64 again = 1;            // so many periods, from a multiple of it on, a page that was compared is believed
    struct File {
        u64 end;  // the page after its last one
        const u8* p;
        u64 n;
        const u32* sum;    // of its pages; null: there are none
        std::string path;  // for messages
        int open;          // how many times
    };
    std::map<u64, File> files;    // by their first page
    std::atomic<u64> changes{0};  // of `files`
    Lock lock;
    struct Stretch {   // pages [a, e) of a file
        u64 a, e, at;  // at: when they were asked for, the last ones of them (clock)
        u64 first;     // page of the file
        const File* f;
        u64 changes;  // of `files` then: if there were more the file may be closed
    };
    typedef std::vector<Stretch> Pages;
    // Ticks of the processor, 2 to 3 a ns: the clock of the system took 3% of a search whose pages are all in memory
    static u64 clock() { return __rdtsc(); }
    // A read that was asked for so many ticks (0.3 ms) ago has ended: one takes about 80 us. If it has not, compare()
    // waits for it; of younger ones it asks the system first, which took as long as comparing them
    static constexpr u64 ENDED = 750000;
    // 30 us: between two calls for pages of one round there are a few, and a wait for the disk before the next round
    static constexpr u64 WAITED = 75000;
    static constexpr size_t MEANWHILE = 128;  // pages that can be compared during one wait: about half of it
    static Pages& fresh() {                   // asked for by this thread, not compared yet
        static thread_local Pages v;
        return v;
    }

    void set(u64 a, u64 e, u64 x) {
        for (; a < e; a++)
            __atomic_store_n(asked + a, x, __ATOMIC_RELAXED);
    }
    // false: its pages are neither asked for nor compared
    bool add(const u8* p, u64 n, const u32* sum = nullptr, const std::string& path = "") {
        if (!wanted)
            return false;
        std::lock_guard<Lock> g(lock);
        if (!asked) {
            void* const m = mmap(nullptr, (1ULL << 47) / PAGE / PER * 8, PROT_READ | PROT_WRITE,
                                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (m == MAP_FAILED && sum)  // else pages that are read again later would not be compared, without a word
                throw std::runtime_error("cannot open " + path + " to stay on the disk: 16 GB of addresses (not of " +
                                         "memory) are needed to check its pages, and a limit does not allow them: " +
                                         "raise it (ulimit -v), or open the index with ram = true");
            if (m == MAP_FAILED)
                return false;
            asked = (u64*)m;
            again = std::max<u64>(1, switches().compare_again / PERIOD);
        }
        const u64 first = (u64)p / PAGE, end = ((u64)p + n + PAGE - 1) / PAGE;
        changes++;
        const auto [i, is_new] = files.try_emplace(first, File{end, p, n, sum, path, 0});
        i->second.open++;
        if (is_new)
            set(first / PER, (end + PER - 1) / PER, 1ULL << 32);
        return g_on_disk = true;
    }
    void remove(const u8* p) {
        std::lock_guard<Lock> g(lock);
        const auto i = files.find((u64)p / PAGE);
        if (i == files.end() || --i->second.open)
            return;
        changes++;
        // the words at the ends may also be of other files
        set((i->first + PER - 1) / PER, i->second.end / PER, 0);
        files.erase(i);
        g_on_disk = !files.empty();
    }
    void forget() {
        memset(recent(), 0, RECENT * 8);
        std::lock_guard<Lock> g(lock);
        for (auto& [a, x] : files)
            set(a / PER, (x.end + PER - 1) / PER, 1ULL << 32);
    }
    // the file of a page; it stays as long as its index is open. Null: none
    const File* file_of(u64 a, u64& first, u64* seen = nullptr) {
        struct Last {
            u64 first = 0, end = 0, changes = ~0ULL;
            const File* f = nullptr;
        };
        static thread_local Last l;
        if (a < l.first || a >= l.end || l.changes != changes.load(std::memory_order_acquire)) {
            std::lock_guard<Lock> g(lock);
            auto i = files.upper_bound(a);
            if (i == files.begin() || a >= (--i)->second.end)
                return nullptr;
            l = {i->first, i->second.end, changes.load(std::memory_order_relaxed), &i->second};
        }
        first = l.first;
        if (seen)
            *seen = l.changes;
        return l.f;
    }
    // which period is it? Every search asks when it begins, and ask(), for the calls that do not
    void tick() {
        timespec t;
        if (g_on_disk && !clock_gettime(CLOCK_MONOTONIC_COARSE, &t))
            now.store((u64)t.tv_sec / PERIOD + 2, std::memory_order_relaxed);
    }
    [[gnu::noinline, gnu::cold]] void page(const void* p) {
        const u64 a = (u64)p / PAGE;
        if (a >> 35 || known(a / PER, 1ULL << a % PER))
            return;
        const u64 x = __atomic_load_n(asked + a / PER, __ATOMIC_RELAXED), both = 0x10001ULL << a % PER;
        if (x >> 32 == now.load(std::memory_order_relaxed) ? (x & both) != both : x >> 32 != 0)
            ask(a, a + 1);
        else
            remember(a / PER, 1ULL << a % PER);
    }
    // was page a compared in this period, or in one that counts as the same?
    bool compared(u64 a) const {
        const u64 x = __atomic_load_n(asked + a / PER, __ATOMIC_RELAXED);
        const u64 t = now.load(std::memory_order_relaxed);
        return x >> (16 + a % PER) & 1 && (x >> 32 == t || (x >> 32) / again == t / again);  // (a division is slow)
    }
    // Page a is used now, and was asked for: compares it, unless that was done
    [[gnu::noinline, gnu::cold]] void compare_now(u64 a) {
        u64 first = 0;
        const File* const f = file_of(a, first);
        if (!f || !f->sum)
            return;
        const u64 i = a - first;
        if (page_sum((const u8*)(a * PAGE), std::min(PAGE, f->n - i * PAGE), nullptr) != f->sum[i])
            throw std::runtime_error(Sums::wrong(f->path, i));
        mark(a);
    }
    void mark(u64 a) {
        u64* const w = asked + a / PER;
        if (__atomic_load_n(w, __ATOMIC_RELAXED) >> 32 == now.load(std::memory_order_relaxed))
            __atomic_fetch_or(w, 0x10000ULL << a % PER, __ATOMIC_RELAXED);
    }
    void sure(const void* p) {
        const u64 a = (u64)p / PAGE;
        page(p);
        if (!(a >> 35) && !compared(a))
            compare_now(a);
    }
    // Pages that this thread has asked for in this search, or that need nothing, as most hints are for one of them:
    // number of 16 pages << 16 | a bit for each. Those of the last hints, by the number modulo RECENT. With 64 a search
    // that reads hundreds of pages forgets them too soon and asks again; 1024 were not faster
    static constexpr u64 RECENT = 256;
    static bool known(u64 w, u64 m) {
        const u64 x = recent()[w % RECENT];
        return x >> 16 == w && (x & m) == m;
    }
    static void remember(u64 w, u64 m) {
        u64& x = recent()[w % RECENT];
        x = (x >> 16 == w ? x : w << 16) | m;
    }
    static u64* recent() {
        static thread_local u64 v[RECENT];
        return v;
    }
    [[gnu::noinline, gnu::cold]] void ask(u64 a, u64 e) {  // pages [a, e)
        if (a / PER == (e - 1) / PER && known(a / PER, (0xFFFFULL >> (PER - (e - a))) << a % PER))
            return;
        const u64 begin = clock();
        tick();
        const u64 t = now.load(std::memory_order_relaxed);
        static thread_local u64 period = 0;
        if (period != t) {  // a long search: what it read then may have been put out of memory
            memset(recent(), 0, RECENT * 8);
            period = t;
        }
        for (u64 z, m;; a = z) {  // those at the front that need nothing
            if (a >= e)
                return;
            z = std::min(e, (a | (PER - 1)) + 1);
            m = (0x10001ULL * (0xFFFFULL >> (PER - (z - a)))) << a % PER;
            const u64 x = __atomic_load_n(asked + a / PER, __ATOMIC_RELAXED);
            if (x >> 32 == t ? (x & m) != m : x >> 32 != 0)
                break;
            remember(a / PER, m & 0xFFFF);
        }
        u64 b = a, c = a;  // [b, c): neighbors, in one read
        bool some = false;
        const auto read = [&] {
            some |= b < c;
            for (; b < c; b += CALL)
                madvise((void*)(b * PAGE), std::min(CALL, c - b) * PAGE, MADV_WILLNEED);
        };
        u64 first = 0, seen = 0;
        const File* const f = file_of(a, first, &seen);
        const bool sums = f && f->sum;
        while (a < e) {
            const u64 z = std::min(e, (a | (PER - 1)) + 1), m = (0xFFFFULL >> (PER - (z - a))) << a % PER;
            u64* const w = asked + a / PER;
            u64 x = __atomic_load_n(w, __ATOMIC_RELAXED), was, sure;
            do {
                was = x >> 32 == t ? x & 0xFFFF : 0;
                sure = (x >> 32) / again == t / again ? x >> 16 & 0xFFFF : 0;
                if (!sums)
                    sure |= m;
                if (!(x >> 32)) {
                    was = sure = m;
                    break;
                }
            } while (x != (t << 32 | sure << 16 | was | m) &&
                     !__atomic_compare_exchange_n(w, &x, t << 32 | sure << 16 | was | m, true, __ATOMIC_RELAXED,
                                                  __ATOMIC_RELAXED));
            if (m & ~sure)
                keep({a, std::min(z, f->end), begin, first, f, seen});
            remember(a / PER, m);
            for (u64 v = m & ~was, y; v; v &= v - 1) {
                y = a / PER * PER + __builtin_ctzll(v);
                if (y != c) {
                    read();
                    b = y;
                }
                c = y + 1;
            }
            a = z;
        }
        read();
        if (some) {
            static thread_local u64 last = 0;  // when this thread last asked for a read
            if (begin > last + WAITED)
                round() = begin;
            last = clock();
        }
    }
    // these pages are to be compared at the end of the search
    static void keep(const Stretch& x) {
        Pages& v = fresh();
        if (!v.empty() && v.back().f == x.f && x.a >= v.back().a && x.a <= v.back().e) {
            v.back().e = std::max(v.back().e, x.e);
            v.back().at = x.at;
            return;
        }
        if (v.size() == v.capacity())  // the same pages many times
            tidy(v);
        v.push_back(x);
    }
    static void tidy(Pages& v) {
        std::sort(v.begin(), v.end(), [](const Stretch& x, const Stretch& y) { return x.a < y.a; });
        size_t n = 0;
        for (auto& x : v)
            if (n && x.f == v[n - 1].f && x.a <= v[n - 1].e) {
                v[n - 1].e = std::max(v[n - 1].e, x.e);
                v[n - 1].at = std::max(v[n - 1].at, x.at);
            } else
                v[n++] = x;
        v.resize(n);
    }
    // At the end of every search, on each of its threads, before anyone sees the answer
    void settle() {
        if (__builtin_expect(g_on_disk, 0)) {
            memset(recent(), 0, RECENT * 8);
            if (!fresh().empty())
                compare();
        }
    }
    struct Page {
        u64 a, i;  // i: in the file
        const Stretch* of;
    };
    typedef std::vector<Page> List;
    // Adds the pages of a stretch. away: only those that are in memory now, and this gets the others. It has to stay
    // where it is as long as the list is used
    void list(const Stretch& x, List& to, Pages* away) {
        static thread_local std::vector<u8> in;
        if (x.changes != changes.load(std::memory_order_acquire)) {
            u64 first = 0;
            const File* const f = file_of(x.a, first);
            if (f != x.f || first != x.first)  // it was closed meanwhile
                return;
        }
        if (away) {
            in.assign(x.e - x.a, 1);
            if (mincore((void*)(x.a * PAGE), (x.e - x.a) * PAGE, in.data()))
                std::fill(in.begin(), in.end(), 1);
        }
        for (u64 a = x.a; a < x.e; a++)
            if (compared(a))  // by also_read, or by another search meanwhile
                continue;
            else if (!away || in[a - x.a] & 1)
                to.push_back({a, a - x.first, &x});
            else
                away->push_back({a, a + 1, x.at, x.first, x.f, x.changes});
    }
    // compares these pages: wrong(page) for each that is damaged
    template <class F> void check(const List& v, F wrong) {
        const u64 t = now.load(std::memory_order_relaxed);
        for (auto& x : v)
            __builtin_prefetch(x.of->f->sum + x.i);
        for (size_t i = 0; i < v.size(); i++) {
            const Page& x = v[i];
            const u8* const next = i + 1 < v.size() ? (const u8*)(v[i + 1].a * PAGE) : nullptr;
            const File& f = *x.of->f;
            if (page_sum((const u8*)(x.a * PAGE), std::min(PAGE, f.n - x.i * PAGE), next) != f.sum[x.i]) {
                wrong(x);
                continue;
            }
            u64* const w = asked + x.a / PER;
            if (__atomic_load_n(w, __ATOMIC_RELAXED) >> 32 == t)
                __atomic_fetch_or(w, 0x10000ULL << x.a % PER, __ATOMIC_RELAXED);
        }
    }
    static u64& round() {  // when this thread asked for the first pages of the last round
        static thread_local u64 t = 0;
        return t;
    }
    // All pages of a round have been asked for: this thread will wait for the disk, so it compares those of the rounds
    // before now and not at the end. Damaged ones stay in the list: this may be a place that must not throw
    [[gnu::noinline, gnu::cold]] void meanwhile() {
        const u64 round = this->round();
        if (fresh().empty() || fresh().front().at >= round)
            return;
        static thread_local List todo;
        static thread_local Pages now, left;
        Pages& v = fresh();
        size_t n = 0, pages = 0;
        for (; n < v.size() && v[n].at < round && pages < MEANWHILE; n++)
            pages += v[n].e - v[n].a;
        now.assign(v.begin(), v.begin() + n);
        todo.clear();
        left.clear();
        for (auto& x : now)
            list(x, todo, round < x.at + ENDED ? &left : nullptr);
        check(todo, [&](const Page& x) {
            const Stretch& y = *x.of;
            left.push_back({x.a, x.a + 1, y.at, y.first, y.f, y.changes});
        });
        // those that are left come last: here they are seen once more at the end of the search
        v.erase(v.begin(), v.begin() + n);
        v.insert(v.end(), left.begin(), left.end());
    }
    [[gnu::noinline, gnu::cold]] void compare() {
        static thread_local Pages v, away;
        static thread_local List todo;
        v.clear();
        v.swap(fresh());
        tidy(v);
        // Did this thread read from a disk since the last time? Else all of them were in memory
        static thread_local long read_before = 0;
        const long read = disk_reads();
        const bool some_away = read != read_before;
        read_before = read;
        const u64 now = clock();
        const auto young = [&](const Stretch& x) {
            return some_away && now < x.at + ENDED;
        };
        todo.clear();
        for (auto& x : v)
            if (!young(x))
                list(x, todo, nullptr);
        for (auto& x : v)
            if (young(x))
                list(x, todo, &away);
        away.clear();  // not used: they were still on their way
        std::string wrong;
        check(todo, [&](const Page& x) {
            if (wrong.empty())
                wrong = Sums::wrong(x.of->f->path, x.i);
        });
        if (!wrong.empty())
            throw std::runtime_error(wrong);
    }
    // For a signal handler: f(path) for the files of which this thread has read damaged pages in the search that ends
    // its process now, as they may be why
    template <class F> void damaged_now(F f) {
        for (auto& x : fresh())
            for (u64 a = x.a; a < x.e; a++)
                if (const u64 i = a - x.first; Sums::check((const u8*)(a * PAGE), x.f->n, x.f->sum, i, i + 1) != ~0ULL)
                    f(x.f->path.c_str());
    }
    std::vector<std::tuple<std::string, u64, u64>> pages() {
        std::vector<std::tuple<std::string, u64, u64>> v;
        std::lock_guard<Lock> g(lock);
        for (auto& [a, x] : files) {
            std::vector<u64> in(x.end - a);  // bit 63: in the page table of this process
            const int fd = ::open("/proc/self/pagemap", O_RDONLY);
            if (fd < 0 || pread(fd, in.data(), in.size() * 8, a * 8) != (ssize_t)in.size() * 8)
                in.assign(in.size(), 0);
            ::close(fd);
            u64 there = 0, compared = 0;
            for (u64 i = a; i < x.end; i++) {
                there += in[i - a] >> 63;
                compared += in[i - a] >> 63 & asked[i / PER] >> 16 >> i % PER & 1;
            }
            v.push_back({x.path, there, compared});
        }
        return v;
    }
    // For threads that may not throw (OpenMP): each has a Part, which gives its pages to the Team. The thread that made
    // the Team is one of them and goes on asking for pages meanwhile, so it gets the others' when the Team ends
    struct Team {
        Pages all;
        std::mutex m;
        Team() = default;
        Team(const Team&) = delete;
        ~Team() { move(all, fresh()); }
        static void move(Pages& from, Pages& to) {
            to.insert(to.end(), from.begin(), from.end());
            from.clear();
        }
        struct Part {
            Team& t;
            ~Part() {
                memset(recent(), 0, RECENT * 8);
                if (fresh().empty())
                    return;
                const std::lock_guard<std::mutex> g(t.m);
                move(fresh(), t.all);
            }
        };
    };
    // Why a search failed: that it read damaged pages, if it did, else what it says itself
    std::string why(const std::string& says) {
        try {
            settle();
        } catch (const std::exception& e) {
            return e.what();
        }
        return says;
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
// The pages of a round of reads that are all known before the first is needed: asked for together, in the order of the
// file, neighbors as one read (each read costs the kernel 2 to 5 us, whatever its size)
struct Round {
    std::vector<std::pair<u64, u64>> pages;  // [first, after the last)
    void add(const void* p, u64 n) {
        if (!g_on_disk || !n)
            return;
        const u64 a = (u64)p >> 12, e = (((u64)p + n - 1) >> 12) + 1;
        if (!pages.empty() && a >= pages.back().first && a <= pages.back().second)
            pages.back().second = std::max(pages.back().second, e);
        else
            pages.push_back({a, e});
    }
    void send() {
        std::sort(pages.begin(), pages.end());
        for (size_t i = 0; i < pages.size();) {
            const u64 a = pages[i].first;
            u64 e = pages[i].second;
            while (++i < pages.size() && pages[i].first <= e)
                e = std::max(e, pages[i].second);
            g_disk.ask(a, e);
        }
        pages.clear();
    }
};
// after the last hint before a read: while the disk works the pages that were read before are compared
static inline void all_asked() {
    if (__builtin_expect(g_on_disk, 0))
        g_disk.meanwhile();
}
// p is read now: if the file is on a disk its page is compared before that, and this throws if it is damaged. For what
// says where to read next, and for places that no hint named ahead
static inline void also_read(const void* p) {
    if (__builtin_expect(g_on_disk, 0))
        g_disk.sure(p);
}

}  // namespace ilogs_search
