// sums.bin: what the files of a finished segment have to be. Disks give back wrong bytes now and then, a power loss
// leaves files half written, and a folder may get a file of another build. Without this file an index would answer
// from them all the same, wrongly and without a word.
//
// ilogs_check writes it as the last file of a build: a checksum (CRC32C) for every 4096 bytes of every file. A segment
// that is opened needs all its files, with their sizes. With ram = true all their bytes are compared then; from a disk
// the pages that a search asked for are, before it answers (disk.hpp). A single file, as the bits of many segments,
// has the same beside it as FILE.sums.
//
// File: SumsHeader | SumsFile for each file | their names, each with a 0 at the end | at a multiple of 4096: the sums,
// u32 for every page of the first file, of the second, ..
#pragma once
#include <fcntl.h>
#include <immintrin.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <map>
#include <memory>
#include "core/format.hpp"
#include "core/lock.hpp"
#include "core/types.hpp"

namespace ilogs_search {

constexpr u64 SUM_PAGE = 4096;
// CRC32C of n bytes, as the instruction gives it, 8 at a time
static inline u32 crc32c(u64 c, const u8* p, u64 n) {
    for (u64 x; n >= 8; p += 8, n -= 8) {
        memcpy(&x, p, 8);
        c = _mm_crc32_u64(c, x);
    }
    for (; n; p++, n--)
        c = _mm_crc32_u8((u32)c, *p);
    return (u32)c;
}
// Bytes are a polynomial over bits, and what stands d bits before others can be added to them after a multiplication
// by x^d modulo that of CRC32C. Factors for the two halves of 16 bytes, bits in the order of the checksum
struct Fold {
    u64 lo, hi;
    static u64 power(u32 n) {
        u32 c = 1u << 31;  // x^0
        for (; n; n--)
            c = c >> 1 ^ (c & 1 ? 0x82F63B78 : 0);
        return (u64)c << 1;
    }
    explicit Fold(u32 d) : lo(power(d + 32)), hi(power(d - 32)) {}
};
// The checksum of up to a page: CRC32C, 256 bytes at a time as far as there are so many (6 times as fast). next: the
// page that comes after this one, which is fetched meanwhile: most of the time is spent waiting for memory
static inline u32 page_sum(const u8* p, u64 n, const u8* next = nullptr) {
    if (n < 512)
        return ~crc32c(~0u, p, n);
    static const Fold far(2048), near(512);
    const auto fold = [](__m512i a, __m512i k, __m512i x) {
        return _mm512_ternarylogic_epi64(_mm512_clmulepi64_epi128(a, k, 0x00), _mm512_clmulepi64_epi128(a, k, 0x11), x,
                                         0x96);
    };
    const __m512i F = _mm512_broadcast_i32x4(_mm_set_epi64x((long long)far.hi, (long long)far.lo)),
                  N = _mm512_broadcast_i32x4(_mm_set_epi64x((long long)near.hi, (long long)near.lo));
    __m512i a[4];
    for (int i = 0; i < 4; i++)
        a[i] = _mm512_loadu_si512(p + 64 * i);
    a[0] = _mm512_xor_si512(a[0], _mm512_zextsi128_si512(_mm_cvtsi32_si128(-1)));
    u64 at = 256;
    for (; at + 256 <= n; at += 256)
        for (int i = 0; i < 4; i++) {
            if (next)
                __builtin_prefetch(next + at - 256 + 64 * i);
            a[i] = fold(a[i], F, _mm512_loadu_si512(p + at + 64 * i));
        }
    alignas(64) u8 rest[64];
    _mm512_store_si512(rest, fold(fold(fold(a[0], N, a[1]), N, a[2]), N, a[3]));
    return ~crc32c(crc32c(0, rest, 64), p + at, n - at);
}

struct SumsHeader {
    static constexpr u64 MAGIC = 0x31736D7573676C69ULL;
    u64 magic = MAGIC;
    u32 format = FORMAT;  // of the index: this and `magic` stay where they are
    u32 files = 0;
    u64 build = 0;  // of the sums of all files: the same for two builds only if all their bytes are the same
    u64 sums = 0;   // where they start
    u64 bytes = 0;  // of this file
    u32 own = 0;    // the checksum of what is before the sums, with 0 here
    u32 pad = 0;
};
struct SumsFile {
    u64 size, first;  // first: of its sums
    u32 name, all;    // name: where, in the names; all: the checksum of its sums
};

struct Sums {
    std::string path;
    const u8* p = nullptr;
    u64 n = 0, ino = 0, changed = 0;  // changed: ns
    const SumsHeader* h = nullptr;
    const SumsFile* f = nullptr;
    const u32* sum = nullptr;

    static u64 time_of(const struct stat& st) { return st.st_ctim.tv_sec * 1000000000ULL + st.st_ctim.tv_nsec; }
    static u64 pages(u64 bytes) { return (bytes + SUM_PAGE - 1) / SUM_PAGE; }
    static u32 of_many(const void* p, u64 n) {
        u32 x = 0;
        for (u64 i = 0; i < n; i += SUM_PAGE)
            x = _mm_crc32_u32(x, page_sum((const u8*)p + i, std::min(SUM_PAGE, n - i)));
        return x;
    }
    const char* name(u64 i) const { return (const char*)(f + h->files) + f[i].name; }
    const u32* of(u64 i) const { return sum + f[i].first; }
    const SumsFile* find(const std::string& file) const {
        for (u64 i = 0; i < h->files; i++)
            if (file == name(i))
                return f + i;
        return nullptr;
    }
    std::string build() const {
        char b[20];
        snprintf(b, sizeof b, "%016llx", (unsigned long long)h->build);
        return b;
    }

    explicit Sums(const std::string& path) : path(path) {
        const int fd = ::open(path.c_str(), O_RDONLY);
        struct stat st;
        if (fd < 0 || fstat(fd, &st))
            throw std::runtime_error("cannot read " + path);
        n = st.st_size;
        ino = st.st_ino;
        changed = time_of(st);
        // Memory of this process, 0.1% of the index: of a mapped file the system may drop pages, and then a search from a
        // disk waits once more for the checksums of a page
        void* m = n < sizeof(SumsHeader) ? MAP_FAILED
                                         : mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED && n >= sizeof(SumsHeader)) {
            ::close(fd);
            throw std::runtime_error("no memory for " + path + ": " + std::to_string(n) + " bytes");
        }
        if (m != MAP_FAILED) {
            bool cut = false;
            constexpr u64 C = 2 << 20;
#pragma omp parallel for schedule(dynamic, 1) num_threads((int)std::min<u64>(16, (n + C - 1) / C)) reduction(|| : cut)
            for (u64 a = 0; a < n; a += C) {
                const u64 e = std::min(n, a + C);
                madvise((u8*)m + a, e - a, 23 /* MADV_POPULATE_WRITE: the memory in one call */);
                for (u64 at = a; at < e && !cut;) {
                    const ssize_t r = pread(fd, (u8*)m + at, e - at, at);
                    cut = r <= 0;
                    at += cut ? 0 : r;
                }
            }
            if (cut) {
                munmap(m, n);
                m = MAP_FAILED;
            }
        }
        ::close(fd);
        if (m == MAP_FAILED)
            throw std::runtime_error(path + " is damaged: " + std::to_string(n) + " bytes");
        p = (const u8*)m;
        h = (const SumsHeader*)p;
        f = (const SumsFile*)(h + 1);
        if (h->magic == SumsHeader::MAGIC)
            same_format(name_in(path) == "sums.bin" ? path.substr(0, path.rfind('/')) : path, h->format);
        if (h->magic != SumsHeader::MAGIC || h->bytes != n || h->sums > n ||
            h->sums < sizeof(SumsHeader) + h->files * sizeof(SumsFile) || h->own != own())
            throw std::runtime_error(path + " is damaged");
        sum = (const u32*)(p + h->sums);
        // All are read now, 1 MB for 1 GB: a search from a disk would wait once more for the checksums of a page
        for (u64 i = 0; i < h->files; i++)
            if (f[i].all != of_many(of(i), pages(f[i].size) * 4))
                throw std::runtime_error(path + " is damaged: the checksums of " + name(i));
    }
    ~Sums() {
        if (p)
            munmap((void*)p, n);
    }
    Sums(const Sums&) = delete;
    u32 own() const {
        std::vector<u8> b(p, p + h->sums);
        ((SumsHeader*)b.data())->own = 0;
        return of_many(b.data(), b.size());
    }

    // those of a segment, or of one file; null: there are none. Kept as long as a file of the segment is open
    static std::shared_ptr<Sums> at(const std::string& path) {
        static Lock* const lock = new Lock;
        static auto* const known = new std::map<std::string, std::weak_ptr<Sums>>;
        struct stat st;
        if (stat(path.c_str(), &st))
            return nullptr;
        const std::lock_guard<Lock> g(*lock);
        auto& x = (*known)[path];
        std::shared_ptr<Sums> s = x.lock();
        // written again in its place, or another file with the number of one that is gone
        if (!s || s->ino != st.st_ino || s->n != (u64)st.st_size || s->changed != time_of(st))
            x = s = std::make_shared<Sums>(path);
        return s;
    }
    static std::string name_in(const std::string& path) { return path.substr(path.rfind('/') + 1); }
    static std::string folder(const std::string& path) {
        const size_t i = path.rfind('/');
        return i == path.npos ? "" : path.substr(0, i + 1);
    }
    static std::shared_ptr<Sums> for_file(const std::string& path) {
        if (auto s = at(folder(path) + "sums.bin"))
            return s;
        return at(path + ".sums");
    }

    // what is wrong with a page of a file, or nothing
    [[gnu::cold]] static std::string wrong(const std::string& path, u64 page) {
        return path + " is damaged: the bytes from " + std::to_string(page * SUM_PAGE) +
               " on are not those that were written (ilogs_check says what else is)";
    }
    // pages [a, e) of the n bytes at p, which start at page a of the file; the first that is wrong, or ~0
    static u64 check(const u8* p, u64 n, const u32* sum, u64 a, u64 e) {
        for (u64 i = a; i < e; i++)
            if (page_sum(p + (i - a) * SUM_PAGE, std::min(SUM_PAGE, n - i * SUM_PAGE)) != sum[i])
                return i;
        return ~0ULL;
    }
    // this file, which has `size` bytes; throws if it is not the one that was written
    const SumsFile& must_have(const std::string& file, u64 size) const {
        const SumsFile* x = find(name_in(file));
        if (!x)
            throw std::runtime_error(file + " is not of this build: " + path +
                                     " does not name it (if you made it yourself: ilogs_check write)");
        if (x->size != size)
            throw std::runtime_error(file + " has " + std::to_string(size) + " bytes, and " + std::to_string(x->size) +
                                     " were written: it is cut off, or of another build");
        return *x;
    }
};

}  // namespace ilogs_search
