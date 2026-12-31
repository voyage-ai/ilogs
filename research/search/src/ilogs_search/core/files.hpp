// Files: sizes, parallel reads and writes, large zeroed memory, and Region, a read-only file in memory.
#pragma once
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>
#include <memory>
#include <set>
#include "core/disk.hpp"
#include "core/sums.hpp"
#include "core/switches.hpp"

namespace ilogs_search {

static inline u64 file_size(const std::string& p) {
    struct stat st;
    if (stat(p.c_str(), &st) != 0)
        throw std::runtime_error("stat " + p);
    return st.st_size;
}

// The system lets one thread at a time write to a file: 8 that wait for each other use 6 times the CPU time of 1
constexpr int WRITERS = 2;

// read a whole file with `threads` parallel preads into dst
static inline void pread_all(const std::string& p, u8* dst, u64 n, int threads) {
    int fd = open(p.c_str(), O_RDONLY);
    if (fd < 0)
        throw std::runtime_error("open " + p);
    const u64 CH = 64ULL << 20;
    const u64 nch = (n + CH - 1) / CH;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (u64 k = 0; k < nch; k++) {
        u64 a = k * CH, b = std::min(n, a + CH);
        while (a < b) {
            ssize_t r = pread(fd, dst + a, b - a, a);
            if (r <= 0) {
                fprintf(stderr, "pread failed %s\n", p.c_str());
                abort();
            }
            a += r;
        }
    }
    close(fd);
}

static inline void pwrite_all(const std::string& p, const void* src_, u64 n, int threads) {
    const u8* src = (const u8*)src_;
    int fd = open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0)
        throw std::runtime_error("open w " + p);
    if (n && ftruncate(fd, n) != 0)
        throw std::runtime_error("ftruncate " + p);
    const u64 CH = 64ULL << 20;
    const u64 nch = (n + CH - 1) / CH;
#pragma omp parallel for schedule(dynamic, 1) num_threads(std::min(threads, WRITERS))
    for (u64 k = 0; k < nch; k++) {
        u64 a = k * CH, b = std::min(n, a + CH);
        while (a < b) {
            ssize_t r = pwrite(fd, src + a, b - a, a);
            if (r <= 0) {
                fprintf(stderr, "pwrite failed %s\n", p.c_str());
                abort();
            }
            a += r;
        }
    }
    if (close(fd) != 0)  // over a network, a full disk may only show here; the file would hold zeros
        throw std::runtime_error("close " + p);
}

static inline u8* big_alloc(u64 n) {  // zeroed, page aligned, huge pages if possible
    void* p = mmap(nullptr, std::max<u64>(n, 1), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED)
        throw std::runtime_error("mmap anon");
    madvise(p, n, MADV_HUGEPAGE);
    return (u8*)p;
}
static inline void big_free(void* p, u64 n) {
    if (p)
        munmap(p, std::max<u64>(n, 1));
}

// A read-only region. ram: the whole file is in memory when open_file returns. It is mapped, not copied: its pages are
// those that the system keeps of files, which several processes share. Copied: where they cannot be mapped at once
// (file systems over a network, old kernels), and all if there are huge pages. ram = false: only mapped, read when used
struct Region {
    u8* p = nullptr;
    u64 n = 0;
    // Addresses behind the end of a mapped file that no other file gets. Hints and also_read() may name a place there;
    // if it were the first page of a file of another segment, its damage would be an error of searches in this one
    static constexpr u64 BEHIND = 1 << 20;
    bool mapped = false, on_disk = false, small = false;
    std::vector<std::vector<u8>> copies;
    std::shared_ptr<Sums> sums;  // null: there are none
    std::string name;            // of a file on a disk that is not read as a whole when it is opened
    static bool remote(int fd) {
        struct statfs s;
        return fstatfs(fd, &s) || s.f_type == 0x6969 || s.f_type == 0x65735546 || (u32)s.f_type == 0xFF534D42u ||
               s.f_type == 0x0BD00BD0;
    }  // NFS, FUSE, CIFS, Lustre: their pages can vanish when the file changes elsewhere
    // memory of this process may have huge pages (random reads take half the time), those of files may not: then
    // copying pays
    static bool huge() {
        char b[64] = {};
        const int fd = ::open("/sys/kernel/mm/transparent_hugepage/enabled", O_RDONLY);
        if (fd < 0)
            return false;
        const bool r = read(fd, b, 63) > 0 && !strstr(b, "[never]");
        ::close(fd);
        return r;
    }
    // all pages of a mapped file into memory and into the page table; false: not possible here
    static bool fill(int fd, u8* p, u64 n, int threads) {
        constexpr u64 C = 16 << 20;
        std::atomic<bool> bad{false};
#pragma omp parallel for schedule(dynamic, 1) num_threads((int)std::min<u64>(threads, (n + C - 1) / C))
        for (u64 a = 0; a < n; a += C) {
            const u64 m = std::min(C, n - a);
            if (bad)
                continue;
            static thread_local std::vector<u8> in;
            in.resize(C / 4096);
            if (mincore(p + a, m, in.data())) {
                bad = true;
                continue;
            }
            if (std::count_if(in.begin(), in.begin() + (m + 4095) / 4096, [](u8 x) { return !(x & 1); })) {
                static thread_local std::vector<u8> b;
                b.resize(1 << 20);
                for (u64 x = a; x < a + m;) {
                    const ssize_t r = pread(fd, b.data(), std::min<u64>(b.size(), a + m - x), x);
                    if (r <= 0) {
                        bad = true;
                        break;
                    }
                    x += r;
                }
            }  // from the disk: in large reads
            if (!bad && madvise(p + a, m, 22 /* MADV_POPULATE_READ */))
                bad = true;
        }
        return !bad;
    }
    // compares pages [a, e) by `threads` threads
    void check(const std::string& path, const u32* sum, u64 a, u64 e, int threads) const {
        constexpr u64 C = 1024;
        std::atomic<u64> bad{~0ULL};
#pragma omp parallel for schedule(dynamic, 1) num_threads((int)std::min<u64>(threads, (e - a + C - 1) / C + !(e - a)))
        for (u64 i = a; i < e; i += C)
            if (const u64 x = Sums::check(p + i * SUM_PAGE, n, sum, i, std::min(e, i + C)); x != ~0ULL)
                for (u64 y = bad; x < y && !bad.compare_exchange_weak(y, x);) {
                }
        if (bad != ~0ULL)
            throw std::runtime_error(Sums::wrong(path, bad));
    }
    void open_file(const std::string& path, bool ram, int threads = 32) {
        n = file_size(path);
        sums = Sums::for_file(path);
        const u32* const sum = sums ? sums->sum + sums->must_have(path, n).first : nullptr;
        // A small file is read into the heap, also from a disk: a segment has about 30 files, and a process may have
        // 65,530 maps (vm.max_map_count), which 2,200 segments would use up
        constexpr u64 SMALL = 64 << 10;
        if (n && n <= SMALL) {
            const u64 room = (n + 127) / 64 * 64;  // a whole vector can be read at the end
            p = (u8*)aligned_alloc(64, room);
            if (!p)
                throw std::bad_alloc();
            small = true;
            memset(p + n / 64 * 64, 0, room - n / 64 * 64);
            pread_all(path, p, n, 1);
            if (sum)
                check(path, sum, 0, Sums::pages(n), 1);
            return;
        }
        static const bool copy = switches().copy || huge();
        if (n && (!ram || !copy)) {
            int fd = ::open(path.c_str(), O_RDONLY);
            if (fd < 0)
                throw std::runtime_error("open " + path);
            if (!ram || !remote(fd)) {
                void* q = mmap(nullptr, n + BEHIND, PROT_READ, MAP_SHARED, fd, 0);
                if (q == MAP_FAILED) {
                    ::close(fd);
                    throw std::runtime_error("mmap " + path);
                }
                if (!ram) {
                    madvise(q, n + BEHIND, MADV_RANDOM);  // all of it: else these are two areas for the system
                    on_disk = true;
                    name = path;
                }
                if (!ram || fill(fd, (u8*)q, n, threads)) {
                    p = (u8*)q;
                    mapped = true;
                } else
                    munmap(q, n + BEHIND);
            }
            ::close(fd);
        }
        if (!p) {
            p = big_alloc(n);
            pread_all(path, p, n, threads);
        }
        bool later = false;
        if (on_disk)
            later = g_disk.add(p, n, sum, path);
        if (sum)
            check(path, sum, 0, later ? std::min<u64>(n, 1) : Sums::pages(n), threads);
    }
    // The same for a file whose readers do not say what they read next (hint): all of it now, and from a disk into
    // memory of this process. As a map of the file the system could drop pages, and read them again when nobody
    // compares them
    void open_whole(const std::string& path, bool ram) {
        open_empty(path, ram);
        load(0, n);
    }
    // the same, but of a file on a disk only what load() asks for is there: the rest of its room takes no memory
    void open_empty(const std::string& path, bool ram) {
        if (ram)
            return open_file(path, true);
        n = file_size(path);
        sums = Sums::for_file(path);
        p = big_alloc(n);
        name = path;
    }
    void load(u64 a, u64 bytes) {
        if (name.empty())
            return;
        if (bytes > n || a > n - bytes)
            throw std::runtime_error(unfit(name));
        const u64 first = a / SUM_PAGE;
        read_checked(name, p + first * SUM_PAGE, first, Sums::pages(a + bytes), sums_of(name), true);
    }
    // of the pages of the file (null: there are none)
    const u32* sums_of(const std::string& path) const {
        return sums ? sums->sum + sums->must_have(path, n).first : nullptr;
    }
    // Pages [a, e) of the file to `to`, by several threads, each piece compared while in the cache. sum: of page 0
    // (null: there are none). fresh: `to` is new memory, of whole pages. Through a map of the file a cold page after
    // the other was waited for: seconds for 200 MB
    void read_checked(const std::string& path, u8* to, u64 a, u64 e, const u32* sum, bool fresh = false) const {
        constexpr u64 C = 512;  // pages: 2 MB
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0)
            throw std::runtime_error("open " + path);
        std::atomic<u64> bad{~0ULL};
        std::atomic<bool> cut{false};
#pragma omp parallel for schedule(dynamic, 1) num_threads((int)std::min<u64>(16, std::max<u64>(1, (e - a + C - 1) / C)))
        for (u64 i = a; i < e; i += C) {
            const u64 z = std::min(e, i + C), end = std::min(n, z * SUM_PAGE);
            u8* const d = to + (i - a) * SUM_PAGE;
            if (fresh)  // the memory in one call, not page by page. An old kernel does not know it: then as they come
                madvise(d, (z - i) * SUM_PAGE, 23 /* MADV_POPULATE_WRITE */);
            for (u64 x = i * SUM_PAGE; x < end;) {
                const ssize_t r = pread(fd, d + (x - i * SUM_PAGE), end - x, x);
                if (r <= 0) {
                    cut = true;
                    break;
                }
                x += r;
            }
            if (cut || !sum)
                continue;
            if (const u64 x = Sums::check(d, n, sum, i, z); x != ~0ULL)
                for (u64 y = bad; x < y && !bad.compare_exchange_weak(y, x);) {
                }
        }
        ::close(fd);
        if (cut)
            throw std::runtime_error("cannot read " + path);
        if (bad != ~0ULL)
            throw std::runtime_error(Sums::wrong(path, bad));
    }
    // A part that is read by every search: the bytes [a, a + bytes) of the file, from memory also when the file is on a
    // disk. (Its last 64 bytes may be followed by a read of a whole vector)
    const u8* held(u64 a, u64 bytes) {
        if (!on_disk)
            return p + a;
        std::vector<u8> room;
        const u8* const x = piece(a, bytes, room);
        copies.push_back(std::move(room));
        return x;
    }
    // the bytes [a, a + bytes) of the file, read into room when the file is on a disk, for the opening of an index: a
    // search still compares these pages itself when it reads them first
    const u8* piece(u64 a, u64 bytes, std::vector<u8>& room) const {
        if (!on_disk)
            return p + a;
        if (bytes > n || a > n - bytes)
            throw std::runtime_error(unfit(name));
        const u64 first = a / SUM_PAGE, end = Sums::pages(a + bytes);
        room.resize(std::max(room.size(), (end - first) * SUM_PAGE + 64));
        read_checked(name, room.data(), first, end, sums_of(name));
        return room.data() + a % SUM_PAGE;
    }
    // why a file is not taken whose first bytes, length or numbers are not those that a reader expects
    static std::string unfit(const std::string& path) {
        return path + " is damaged, or not of this segment, or of another version of ilogs: build the segment again" +
               " (ilogs_search/builders/add.py)";
    }
    // A file that only saves time, and is left aside as it does not fit: once for each
    static void left_aside(const std::string& path) {
        static Lock* const lock = new Lock;
        static auto* const said = new std::set<std::string>;
        const std::lock_guard<Lock> g(*lock);
        if (said->insert(path).second)
            fprintf(stderr, "ilogs: %s is not used, searches take longer: it is of other files or an older version\n",
                    path.c_str());
    }
    Region() = default;
    Region(const Region&) = delete;
    ~Region() {
        if (on_disk)
            g_disk.remove(p);
        if (small)
            free(p);
        else if (mapped)
            munmap(p, n + BEHIND);
        else
            big_free(p, n);
    }
};

// The checksums of a finished segment (null: it has none), after a look at all its files: they are there, have their
// sizes, and small ones, which are read in many ways, are whole; of the others the last page, as one of another build
// differs there
static inline std::shared_ptr<Sums> check_folder(const std::string& dir) {
    const std::shared_ptr<Sums> s = Sums::at(dir + "/sums.bin");
    std::vector<u8> b;
    for (u64 i = 0; s && i < s->h->files; i++) {
        const std::string path = dir + "/" + s->name(i);
        if (access(path.c_str(), F_OK))
            throw std::runtime_error(path + " is missing");
        const u64 n = file_size(path);
        s->must_have(path, n);
        const u64 pages = Sums::pages(n), from = pages <= 16 ? 0 : pages - 1;
        const int fd = open(path.c_str(), O_RDONLY);
        b.resize(n - from * SUM_PAGE);
        const bool ok = fd >= 0 && pread(fd, b.data(), b.size(), from * SUM_PAGE) == (ssize_t)b.size();
        if (fd >= 0)
            close(fd);
        if (!ok)
            throw std::runtime_error("cannot read " + path);
        if (const u64 x = Sums::check(b.data(), n, s->of(i), from, pages); x != ~0ULL)
            throw std::runtime_error(Sums::wrong(path, x));
    }
    return s;
}

}  // namespace ilogs_search
