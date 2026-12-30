// open.bin (optional, ilogs_open): what an index makes of its files when it is opened (the events of every value of a
// field, the fields in the order of their values, stretches of equal values, ..), as arrays that are only mapped.
// Without it every process that opens the segment makes them: 1 GB of memory and seconds of work for 50 GB of text.
// With it they are pages of a file, which the system reads when they are used, shares and takes back. File: two
// shelves, one for the text index (ROWS) and one for the fields (FIELDS): Head | its parts | the arrays, each at 64
// bytes, in the order in which put() and take() name them. A shelf has the mark of the files it was made from and is
// not used with others.
#pragma once
#include <deque>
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
        if (h->magic != MAGIC || h->mark[k] != mark(dir, files) || r.n < sizeof(Head) + parts * sizeof(Part)) {
            Region::left_aside(f);
            return false;
        }
        r.load(sizeof(Head), parts * sizeof(Part));
        const Part* p = (const Part*)(h + 1);
        if (parts && r.n < p[parts - 1].at + p[parts - 1].bytes)
            return false;
        next = p + h->first[k];
        end = p + h->first[k + 1];
        if (next < end)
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
        a = Array<T>((const T*)(r.p + next->at), next->bytes / sizeof(T));
        next++;
    }
    template <class T> void take(Nested<T>& a) {
        take(a.all);
        take(a.at);
    }
    // the same for one that every search reads: it stays in memory
    template <class T> void take_held(Array<T>& a) {
        take(a);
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
        const std::string f = dir + Shelf::name();
        const int fd = ::open((f + ".tmp").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        bool ok = fd >= 0 && !ftruncate(fd, at + 64);  // a vector may be read past the end of the last array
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
        for (size_t i = 0; i < parts.size(); i++)
            put(parts[i].p, parts[i].bytes, v[i].at);
        if (fd >= 0)
            ok = !::close(fd) && ok;
        if (!ok || rename((f + ".tmp").c_str(), f.c_str()))
            throw std::runtime_error("cannot write " + f);
    }
};

}  // namespace ilogs_search
