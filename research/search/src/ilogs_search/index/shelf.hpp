// open.bin (optional, ilogs_open) caches arrays derived from the index at open time.
// A shelf has the mark of the files used to build it. Ignore it when that mark differs.
// There are two shelves, for text (ROWS) and fields (FIELDS), in one logical address space.
// Old format: Head | Parts | arrays in the order of take(). New format: Head | Parts |
// compressed frame offsets | frames. Both decode to the same 64-byte aligned arrays.
// Keep the decoded values in private memory so searches never reread unverified blocks.
#pragma once
#include <deque>
#include <zstd.h>
#include <limits>
#include "core/array.hpp"
#include "core/files.hpp"

namespace ilogs_search {

struct Shelf {
    enum Kind { ROWS, FIELDS, KINDS };
    static constexpr u64 MAGIC = 0x336E65706F6C6969ULL;
    struct Part {
        u64 at, bytes;
    };
    struct Head {
        u64 magic = MAGIC, mark[KINDS] = {}, first[KINDS + 1] = {};  // first: part of each shelf
    };
    Region r;
    const Part *next = nullptr, *end = nullptr;

    // Each 64 KiB of the original shelf is an independent compressed frame.
    // Empty spans decode to the anonymous zero page. Preserve every logical
    // offset, including padding and arrays straddling two frames.
    static constexpr u64 PACKED = 0x346E65706F6C6969ULL, BLOCK = 65536;
    Region expanded;
    void expand(const std::string& path, const Part* p, u64 parts) {
        if (!parts || next >= end)
            return;
        const u64 dir = sizeof(Head) + parts * sizeof(Part);
        u64 logical = dir;
        for (u64 i = 0; i < parts; i++) {
            if (p[i].at < logical || p[i].bytes > ~0ULL - p[i].at)
                throw std::runtime_error(Region::unfit(path));
            logical = p[i].at + p[i].bytes;
        }
        if (logical > ~0ULL - BLOCK - 64)
            throw std::runtime_error(Region::unfit(path));
        const u64 count = (logical + 64 + BLOCK - 1) / BLOCK;
        if (count + 1 > (r.n - dir) / 8)
            throw std::runtime_error(Region::unfit(path));
        r.load(dir, (count + 1) * 8);
        const u64* at = (const u64*)(p + parts);
        if (at[0] != dir + (count + 1) * 8 || at[count] != r.n || !std::is_sorted(at, at + count + 1))
            throw std::runtime_error(Region::unfit(path));
        const u64 first = next->at / BLOCK, last = (end[-1].at + end[-1].bytes + 64 + BLOCK - 1) / BLOCK;
        r.load(at[first], at[last] - at[first]);
        expanded.n = count * BLOCK;
        expanded.p = big_alloc(expanded.n);
        std::atomic<bool> bad{false};
#pragma omp parallel num_threads(std::min<u64>(8, (last - first + 7) / 8))
        {
            auto* z = ZSTD_createDCtx();
            std::vector<u8> plain(BLOCK);
#pragma omp for schedule(dynamic, 2)
            for (u64 i = first; i < last; i++) {
                const u64 len = at[i + 1] - at[i];
                if (!len)
                    continue;
                if (!z || ZSTD_decompressDCtx(z, plain.data(), BLOCK, r.p + at[i], len) != BLOCK) {
                    bad = true;
                    continue;
                }
                auto* out = expanded.p + i * BLOCK;
                for (u32 j = 0; j < BLOCK / 4; j++)
                    for (u32 k = 0; k < 4; k++)
                        out[4 * j + k] = plain[k * (BLOCK / 4) + j];
            }
            ZSTD_freeDCtx(z);
        }
        if (bad)
            throw std::runtime_error(Region::unfit(path));
        if (!r.name.empty()) {
            const u64 page = (at[first] + 4095) / 4096 * 4096;
            if (page < at[last])
                madvise(r.p + page, at[last] - page, MADV_DONTNEED);
        }
    }

    static const char* name() { return "/open.bin"; }
    // sizes and samples of files; those that are not there count too
    static u64 mark(const std::string& dir, const std::vector<const char*>& files) {
        u64 x = MAGIC;
        const auto add = [&](u64 y) {
            x = (x ^ y) * 0x9E3779B97F4A7C15ULL;
            x ^= x >> 29;
        };
        std::vector<u64> b(512);
        for (auto* f : files) {
            const int fd = ::open((dir + f).c_str(), O_RDONLY);
            struct stat st;
            if (fd < 0 || fstat(fd, &st)) {
                add(~0ULL);
                continue;
            }
            const u64 n = st.st_size, m = 4096;
            add(n);
            for (u64 i = 0; i < 4; i++) {
                std::fill(b.begin(), b.end(), 0);
                if (pread(fd, b.data(), m, n > m ? (n - m) / 3 * i / 512 * 512 : 0) < 0)
                    add(1);
                for (u64 y : b)
                    add(y);
                if (n <= m)
                    break;
            }
            ::close(fd);
        }
        return x;
    }
    // false: not there, or made from other files
    bool open(const std::string& dir, bool ram, Kind k, const std::vector<const char*>& files) {
        const std::string f = dir + name();
        if (switches().no_shelf || access(f.c_str(), F_OK) || file_size(f) < sizeof(Head))
            return false;
        r.open_empty(f, ram);  // each shelf is opened by itself, and reads its own part
        r.load(0, sizeof(Head));
        const Head* h = (const Head*)r.p;
        const u64 parts = h->first[KINDS];
        if ((h->magic != MAGIC && h->magic != PACKED) || h->mark[k] != mark(dir, files) ||
            parts > (r.n - sizeof(Head)) / sizeof(Part) || h->first[0] != 0 || h->first[1] > parts) {
            Region::left_aside(f);
            return false;
        }
        r.load(sizeof(Head), parts * sizeof(Part));
        const Part* p = (const Part*)(h + 1);
        if (h->magic == MAGIC && parts && r.n < p[parts - 1].at + p[parts - 1].bytes)
            return false;
        next = p + h->first[k];
        end = p + h->first[k + 1];
        if (h->magic == PACKED)
            expand(f, p, parts);
        else if (next < end)
            r.load(next->at, end[-1].at + end[-1].bytes - next->at);
        if (!ram) {
            for (auto* x : files)  // and for what the arrays are used with
                if (strcmp(x, "/wt.bin"))
                    read_ahead(dir + x, 0, std::numeric_limits<off_t>::max());
        }
        return true;
    }
    // Asks for a part of a file but its holes, and does not wait: with the files above 1.8 GB for 50 GB of text. The
    // first searches would else wait for these pages one after the other. The system may take back what is not used
    static void read_ahead(const std::string& f, off_t a, off_t e) {
        const int fd = ::open(f.c_str(), O_RDONLY);  // some are optional
        while (fd >= 0 && a < e && (a = lseek(fd, a, SEEK_DATA)) >= 0 && a < e) {
            const off_t hole = std::min(e, lseek(fd, a, SEEK_HOLE));
            if (hole <= a)
                break;
            for (; a < hole; a += 1 << 21)  // of one call the kernel reads only a part
                posix_fadvise(fd, a, std::min<off_t>(hole - a, 1 << 21), POSIX_FADV_WILLNEED);
            a = hole;
        }
        if (fd >= 0)
            ::close(fd);
    }
    explicit operator bool() const { return next; }
    template <class T> void take(Array<T>& a) {
        if (next == end)
            throw std::runtime_error("open.bin is cut off");
        a = Array<T>((const T*)((expanded.p ? expanded.p : r.p) + next->at), next->bytes / sizeof(T));
        next++;
    }
    template <class T> void take(Nested<T>& a) {
        take(a.all);
        take(a.at);
    }
    // the same for one that every search reads: it stays in memory
    template <class T> void take_held(Array<T>& a) {
        take(a);
        if (!expanded.p)
            a.p = (const T*)r.held((const u8*)a.p - r.p, a.n * sizeof(T));
    }
};

// The other direction: what take() reads, in the same order
struct ShelfWriter {
    struct Kept {
        const void* p;
        u64 bytes;
        std::shared_ptr<const void> own;
    };
    Shelf::Head head;
    std::vector<Kept> parts;
    template <class T> void take(const Array<T>& a) { parts.push_back({a.p, a.n * sizeof(T), a.own}); }
    template <class T> void take(const Nested<T>& a) {
        take(a.all);
        take(a.at);
    }
    void begin(Shelf::Kind k, u64 mark) {
        head.mark[k] = mark;
        head.first[k] = parts.size();
    }
    void write(const std::string& dir) {
        head.first[Shelf::KINDS] = parts.size();
        std::vector<Shelf::Part> v;
        u64 at = sizeof head + parts.size() * sizeof(Shelf::Part);
        for (auto& x : parts) {
            const u64 to = x.bytes >= 1 << 20 ? 4096 : 64;
            at = (at + to - 1) / to * to;
            v.push_back({at, x.bytes});
            at += x.bytes;
        }
        // Leave 64 logical bytes for vector reads past the last element.
        head.magic = Shelf::PACKED;
        constexpr u64 block = Shelf::BLOCK;
        const u64 count = (at + 64 + block - 1) / block;
        std::vector<std::vector<u8>> frames(count);
        std::atomic<bool> bad{false};
#pragma omp parallel num_threads(std::min<u64>(16, (count + 7) / 8))
        {
            auto* z = ZSTD_createCCtx();
            std::vector<u8> raw(block), plain(block);
            static constexpr u8 blank[block] = {};
            std::vector<u8> compressed(ZSTD_compressBound(block));
#pragma omp for schedule(dynamic, 2)
            for (u64 j = 0; j < count; j++) {
                const u64 a = j * block, e = a + block;
                memset(raw.data(), 0, block);
                auto p = std::upper_bound(v.begin(), v.end(), a,
                                          [](u64 a, const Shelf::Part& x) { return a < x.at + x.bytes; });
                for (; p != v.end() && p->at < e; ++p) {
                    const u64 l = std::max(p->at, a), r = std::min(p->at + p->bytes, e);
                    if (l < r)
                        memcpy(raw.data() + (l - a), (const u8*)parts[p - v.begin()].p + (l - p->at), r - l);
                }
                if (!memcmp(raw.data(), blank, block))
                    continue;
                for (u32 k = 0; k < 4; k++)
                    for (u32 i = 0; i < block / 4; i++)
                        plain[k * (block / 4) + i] = raw[4 * i + k];
                if (!z) {
                    bad = true;
                    continue;
                }
                const auto n = ZSTD_compressCCtx(z, compressed.data(), compressed.size(), plain.data(), block, -2);
                if (ZSTD_isError(n)) {
                    bad = true;
                    continue;
                }
                frames[j].assign(compressed.begin(), compressed.begin() + n);
            }
            ZSTD_freeCCtx(z);
        }
        if (bad)
            throw std::runtime_error("could not compress open.bin");
        std::vector<u64> offsets(count + 1);
        const u64 dir_index = sizeof head + v.size() * sizeof(Shelf::Part);
        offsets[0] = dir_index + 8 * (count + 1);
        for (u64 j = 0; j < count; j++)
            offsets[j + 1] = offsets[j] + frames[j].size();

        const std::string f = dir + Shelf::name();
        const int fd = ::open((f + ".tmp").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        bool ok = fd >= 0 && !ftruncate(fd, offsets.back());
        const auto put = [&](const void* p, u64 n, u64 to) {
            static const std::vector<u8> none(1 << 16);
            for (u64 a = 0; a < n && ok;) {  // stretches of zeros (events without values) stay holes
                const u64 m = std::min<u64>(n - a, none.size());
                if (memcmp((const u8*)p + a, none.data(), m))
                    ok = pwrite(fd, (const u8*)p + a, m, to + a) == (ssize_t)m;
                a += m;
            }
        };
        put(&head, sizeof head, 0);
        put(v.data(), v.size() * sizeof v[0], sizeof head);
        put(offsets.data(), offsets.size() * 8, dir_index);
        for (size_t i = 0; i < count; i++)
            put(frames[i].data(), frames[i].size(), offsets[i]);
        if (fd >= 0)
            ok = !::close(fd) && ok;
        if (!ok || rename((f + ".tmp").c_str(), f.c_str()))
            throw std::runtime_error("cannot write " + f);
    }
};

}  // namespace ilogs_search
