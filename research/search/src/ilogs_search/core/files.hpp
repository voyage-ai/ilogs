// Files: sizes, parallel reads and writes, large zeroed memory, and Region, a read-only file in memory.
#pragma once
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>
#include <memory>
#include "core/disk.hpp"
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
    bool mapped = false, on_disk = false;
    std::vector<std::unique_ptr<u8[]>> copies;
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
    void open_file(const std::string& path, bool ram, int threads = 32) {
        n = file_size(path);
        static const bool copy = switches().copy || huge();
        if (n && (!ram || !copy)) {
            int fd = ::open(path.c_str(), O_RDONLY);
            if (fd < 0)
                throw std::runtime_error("open " + path);
            if (!ram || !remote(fd)) {
                void* q = mmap(nullptr, n, PROT_READ, MAP_SHARED, fd, 0);
                if (q == MAP_FAILED) {
                    ::close(fd);
                    throw std::runtime_error("mmap " + path);
                }
                if (!ram) {
                    madvise(q, n, MADV_RANDOM);
                    g_disk.add((const u8*)q, n);
                    on_disk = true;
                }
                if (!ram || fill(fd, (u8*)q, n, threads)) {
                    p = (u8*)q;
                    mapped = true;
                } else
                    munmap(q, n);
            }
            ::close(fd);
        }
        if (!p) {
            p = big_alloc(n);
            pread_all(path, p, n, threads);
        }
    }
    // A part that is read by every search: the bytes [a, a + bytes) of the file, from memory also when the file is on a
    // disk. (Its last 64 bytes may be followed by a read of a whole vector)
    const u8* held(u64 a, u64 bytes) {
        if (!on_disk)
            return p + a;
        copies.emplace_back(new u8[bytes + 64]);
        hint_pages(p + a, bytes);
        memcpy(copies.back().get(), p + a, bytes);
        return copies.back().get();
    }
    Region() = default;
    Region(const Region&) = delete;
    ~Region() {
        if (on_disk)
            g_disk.remove(p, n);
        if (mapped)
            munmap(p, n);
        else
            big_free(p, n);
    }
};

}  // namespace ilogs_search
