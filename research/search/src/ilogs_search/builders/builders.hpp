#pragma once
#include "index/strings.hpp"
#include <atomic>
#include <condition_variable>
#include <deque>
#include <future>
#include <mutex>
#include <semaphore.h>
#include <thread>

namespace ilogs_search {

// an option of a builder program, from the environment; each program reads its options where its main starts
static inline u64 option(const char* name, u64 otherwise) {
    const char* v = getenv(name);
    return v ? strtoull(v, nullptr, 10) : otherwise;
}

struct Timer {
    double t = now();
    void step(const char* name) {
        double u = now();
        printf("[step] %s: %.3f s\n", name, u - t);
        fflush(stdout);
        t = u;
    }
};

// Has the disk take the bytes [at, at + n) of a file now. By itself the system starts only when many are waiting, and
// the disk, which a large segment waits for, would be idle until then. The call sleeps when the disk is busy: so a
// thread of its own does it, for all files of the program
static inline void to_disk_now(int fd, u64 at, u64 n) {
    struct Turn {
        int fd;
        u64 at, n;
    };
    struct Turns {
        std::mutex m;
        std::condition_variable more;
        std::deque<Turn> q;
        Turns() {
            std::thread([this] {
                while (true) {
                    std::unique_lock<std::mutex> l(m);
                    more.wait(l, [this] { return !q.empty(); });
                    const Turn t = q.front();
                    q.pop_front();
                    l.unlock();
                    sync_file_range(t.fd, t.at, t.n, SYNC_FILE_RANGE_WRITE);
                    ::close(t.fd);
                }
            }).detach();
        }
    };
    static Turns& turns = *new Turns();  // (never ends: the thread uses it until the program does)
    const std::lock_guard<std::mutex> l(turns.m);
    if (turns.q.size() >= 64)  // the disk is busy anyway
        return;
    if (const int own = dup(fd); own >= 0) {  // the file may be closed before its turn
        turns.q.push_back({own, at, n});
        turns.more.notify_one();
    }
}

// A file that is written in pieces, by any threads; it has its name once it is whole. The system lets one thread at a
// time write to a file: the others sleep, as waiting in the system takes several times the CPU time of the writing
struct FilePieces {
    std::string f;
    int fd;
    mutable std::mutex one;
    FilePieces(const std::string& f, u64 bytes)
        : f(f), fd(open((f + ".tmp").c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644)) {
        if (fd < 0 || ftruncate(fd, bytes))  // bytes: how many are expected
            throw std::runtime_error("cannot write " + f);
    }
    void put(const void* p, u64 k, u64 at) const {
        std::unique_lock<std::mutex> l(one);
        const u64 from = at, all = k;
        while (k) {
            const ssize_t w = pwrite(fd, p, std::min<u64>(k, 1 << 30), at);
            if (w <= 0) {
                perror(f.c_str());
                exit(1);
            }
            p = (const u8*)p + w;
            k -= w;
            at += w;
        }
        l.unlock();
        if (all >= 1 << 20)
            to_disk_now(fd, from, all);
    }
    void close() const {
        if (::close(fd) || rename((f + ".tmp").c_str(), f.c_str())) {
            perror(f.c_str());
            exit(1);
        }
    }
};

// a whole file from memory
static inline void put_all(const FilePieces& f, const u8* p, u64 n, int threads) {
    constexpr u64 C = 1 << 26;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (u64 a = 0; a < n; a += C)
        f.put(p + a, std::min(C, n - a), a);
}
static inline void write_whole(const std::string& f, const void* p, u64 n, int threads) {
    const FilePieces file(f, 0);
    put_all(file, (const u8*)p, n, threads);
    file.close();
}

// How many of the strings around a row, whose first rows are lo in order, start at row `prev` or before. Without
// branches, as their number is seldom foreseen
static inline size_t holds(const std::vector<u64>& lo, u64 prev) {
    if (lo.empty())
        return 0;
    const u64* x = lo.data();
    for (size_t k = lo.size(); k > 1; k -= k / 2)
        x += x[k / 2] <= prev ? k / 2 : 0;
    return x - lo.data() + (*x <= prev);
}

// The pages of new memory at once, in steps: else every page of 4 KB is a wait for the system, and the threads of a
// program wait for each other there. 16 threads at a time, while others sleep: 160 GB take 4.6 s and 74 CPU seconds,
// with 128 threads 2.6 s and 270
static inline void get_pages(void* p, u64 n) {
    constexpr u64 STEP = 1 << 21;
    const u64 off = (u64)p & 4095;  // the system wants whole pages
    p = (u8*)p - off;
    n += off;
    static struct Turns {
        sem_t free;
        Turns() { sem_init(&free, 0, 16); }
    } turns;
    for (u64 a = 0; a < n; a += STEP) {
        while (sem_wait(&turns.free)) {
        }
        madvise((u8*)p + a, std::min(STEP, n - a), 23 /* MADV_POPULATE_WRITE; without it the pages come when used */);
        sem_post(&turns.free);
    }
}
// The system hands out pages no faster to more than PAGE_THREADS threads, and takes them back no faster from more than
// half as many: the others would only wait busily. f(i) for i < n by so many threads (of all: a smaller team would end
// the other threads)
constexpr int PAGE_THREADS = 24;
template <class F> static inline void by_few(u64 n, int threads, F f) {
    std::atomic<u64> next{0};
#pragma omp parallel if (n > 4)
    if (omp_get_thread_num() < threads)
        for (u64 i; (i = next++) < n;)
            f(i);
}
// The pages of p[0, n) back to the system. One thread takes over 20 s for 250 GB; 128 are no faster than 12, and take
// ten times their CPU time
static inline void give_back(void* p, u64 n) {
    constexpr u64 C = 1 << 26;
    by_few(p ? (n + C - 1) / C : 0, PAGE_THREADS / 2,
           [&](u64 k) { madvise((u8*)p + k * C, std::min(C, n - k * C), MADV_DONTNEED); });
}
static inline void big_drop(void* p, u64 n) {  // big_free by many threads
    give_back(p, n);
    big_free(p, n);
}
// the pages of memory that many threads will write here and there: taken in order first, as threads that fault in the
// same part of memory wait for each other
static inline void* all_pages(void* p, u64 n) {
    constexpr u64 C = 1 << 26;
    by_few((n + C - 1) / C, PAGE_THREADS, [&](u64 k) { get_pages((u8*)p + k * C, std::min(C, n - k * C)); });
    return p;
}

// Files of the index that another builder has just written, so that they are in memory: they are read as such, and all
// their pages are made ready at once
static inline void in_memory(std::vector<const Region*> files, int threads) {
    constexpr u64 STEP = 1 << 24;
    g_on_disk = false;
    std::vector<std::pair<u8*, u64>> v;
    for (const Region* r : files) {
        if (r->mapped)
            madvise(r->p, r->n, MADV_NORMAL);
        for (u64 a = 0; r->mapped && a < r->n; a += STEP)
            v.push_back({r->p + a, std::min(STEP, r->n - a)});
    }
    by_few(v.size(), std::min(PAGE_THREADS, threads), [&](u64 i) {
        madvise(v[i].first, v[i].second, 22 /* MADV_POPULATE_READ; without it the pages come when used */);
    });
}

// The bytes [a, a + n) of an open file, whole pages, are at p too (of big_alloc): the pages of the file, which the
// system can take back, replace them there, while others read them
static inline void as_file(int fd, u8* p, u64 a, u64 n) {
    if (mmap(p, n, PROT_READ, MAP_SHARED | MAP_FIXED, fd, a) == MAP_FAILED)
        throw std::runtime_error("cannot map a file");
    madvise(p, n, 22 /* MADV_POPULATE_READ; without it the pages come when used */);
}

// The n bytes at p (of big_alloc) are those of file f: its whole pages replace the memory there
static inline void as_file(const std::string& f, void* p, u64 n) {
    constexpr u64 C = 1 << 26;
    const int fd = open(f.c_str(), O_RDONLY);
    if (fd < 0)
        throw std::runtime_error("cannot open " + f);
    n = n / 4096 * 4096;
    for (u64 a = 0; a < n; a += C)
        as_file(fd, (u8*)p + a, a, std::min(C, n - a));
    ::close(fd);
}

// A builder that needs the text no more says so (add.py: the prepared parts can go, others with much memory start).
// s: a Shard; only the length of its text is there afterwards
template <class S> static inline void text_read(S& s) {
    auto& parts = s.text.parts;
    by_few(parts.size(), PAGE_THREADS / 2, [&](u64 i) { delete std::exchange(parts[i], new Region()); });
    printf("[read] %s\n", s.dir.c_str());
    fflush(stdout);
}

// a vector whose items are not set when it is made or grows
template <class X> struct NotSet : std::allocator<X> {
    template <class U> struct rebind {
        typedef NotSet<U> other;
    };
    template <class U> void construct(U*) noexcept {}
    template <class U, class... A> void construct(U* p, A&&... a) { ::new ((void*)p) U(std::forward<A>(a)...); }
};
template <class X> using Items = std::vector<X, NotSet<X>>;

// many equal items, zero at first
template <class X> struct BigArray {
    X* p = nullptr;
    u64 n = 0, room = 0;
    BigArray(u64 n) : p((X*)big_alloc(n * sizeof(X))), n(n), room(n) { all_pages(p, n * sizeof(X)); }
    BigArray(const BigArray&) = delete;
    ~BigArray() { big_drop(p, room * sizeof(X)); }
    void swap(BigArray& x) {
        std::swap(p, x.p);
        std::swap(n, x.n);
        std::swap(room, x.room);
    }
    X& operator[](u64 i) { return p[i]; }
    const X& operator[](u64 i) const { return p[i]; }
    X* data() const { return p; }
    u64 size() const { return n; }
    void resize(u64 less) { n = less; }
};

// Memory that is given back all at once. Each thread has a Part, which takes large pieces: with malloc the threads
// wait for each other. The pieces come from large areas of addresses, which take no memory by themselves: whenever a
// thread asks the system for addresses, no other can get pages
struct Memory {
    static constexpr u64 AREA = 1ULL << 38;
    std::mutex mu;
    std::vector<std::pair<u8*, u64>> areas;
    u64 used = 0;  // of the last area
    u8* piece(u64 n) {
        n = (n + 4095) / 4096 * 4096;
        const std::lock_guard<std::mutex> l(mu);
        if (areas.empty() || used + n > areas.back().second)
            for (u64 k = std::max(n, AREA);; k = std::max(n, k / 4)) {  // less where the system limits addresses
                void* const p =
                    mmap(nullptr, k, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
                if (p != MAP_FAILED) {
                    madvise(p, k, MADV_HUGEPAGE);
                    areas.push_back({(u8*)p, k});
                    used = 0;
                    break;
                }
                if (k == n)
                    throw std::runtime_error("no memory");
            }
        used += n;
        return areas.back().first + used - n;
    }
    struct Part {
        static constexpr u64 PIECE = 1 << 25, STEP = 1 << 21;
        Memory& m;
        u8 *at = nullptr, *end = nullptr, *ready = nullptr;  // pages are there up to `ready`
        explicit Part(Memory& m) : m(m) {}
        u8* get(u64 n) {
            if (n > (u64)(end - at)) {
                const u64 k = std::max(n, PIECE);
                at = ready = m.piece(k);
                end = at + k;
            }
            u8* const o = at;
            at += n;
            if (ready < at) {
                u8* const to = std::min(end, ready + (at - ready + STEP - 1) / STEP * STEP);
                get_pages(ready, to - ready);
                ready = to;
            }
            return o;
        }
        void give_back(u8* last) { at = last; }  // what the last get() gave; it is not zero when it is given again
    };
    Memory() = default;
    Memory(const Memory&) = delete;
    ~Memory() { clear(); }
    void clear() {
        for (size_t i = 0; i < areas.size(); i++) {
            auto [p, n] = areas[i];
            if (i + 1 == areas.size())
                give_back(p, used);
            else
                give_back(p, n);
            munmap(p, n);
        }
        areas.clear();
        used = 0;
    }
};
// a list that grows, in pieces of a Memory
template <class X, u64 BYTES = 1 << 16> struct Chain {
    static constexpr u64 PER = BYTES / sizeof(X);
    std::vector<X*> pieces;
    u64 n = 0;
    void push(const X& x, Memory::Part& from) {
        if (n % PER == 0)
            pieces.push_back((X*)from.get(PER * sizeof(X)));
        pieces.back()[n++ % PER] = x;
    }
    const X& operator[](u64 i) const { return pieces[i / PER][i % PER]; }
    // f(items, how many) for every piece
    template <class F> void each(F f) const {
        for (size_t i = 0; i < pieces.size(); i++)
            f(pieces[i], i + 1 < pieces.size() ? PER : n - i * PER);
    }
};

// many items, zero at first, whose memory is given back by many threads
template <class X> struct Zeros {
    X* p = nullptr;
    u64 n = 0;
    void make(u64 k) {
        drop();
        n = k;
        p = (X*)all_pages(big_alloc(k * sizeof(X) + 64), k * sizeof(X) + 64);
    }
    void drop() {
        if (p)
            big_drop(p, n * sizeof(X) + 64);
        p = nullptr;
    }
    operator X*() const { return p; }
    Zeros() = default;
    Zeros(const Zeros&) = delete;
    ~Zeros() { drop(); }
};

// The run-length BWT with the marks of the rows whose bit is set in MK (RunLengthBwt::Marks), made from its blocks of
// RSB rows, which come in any order from many threads. Codes are set so that a backward-search step is two "levels"
// (Shard::level)
struct RunLengths {
    static constexpr u64 RBL = 1024;  // the marks of a block have four quarters of 256 rows
    const u64 n, ns, nb;
    std::vector<u64> st;       // the super table
    std::vector<uint32_t> sz;  // of every block, in 16 bytes
    struct Super {
        const u8* p = nullptr;
        u32 bytes = 0, marks = 0;
    };
    std::vector<Super> out;
    Memory memory;
    // The first supers that are done go to wt.bin while others are made: else the disk is idle for as long as the rows
    // are sorted, and has all large files to write afterwards. `early` of them are written: their marks count from the
    // start already, and they end `early_at` * 16 bytes after the tables
    u64 early = 0, early_at = 0, early_marks = 0;
    std::unique_ptr<FilePieces> file;
    std::atomic<bool> all_there{false};
    std::future<void> writer;

    void write_meanwhile(const std::string& name) {
        file = std::make_unique<FilePieces>(name, 0);
        writer = std::async(std::launch::async, [this] {
            std::vector<u8> some;
            for (bool last = false; !last;) {
                last = all_there;
                while (early < ns && __atomic_load_n(&out[early].p, __ATOMIC_ACQUIRE)) {
                    u8* const p = (u8*)out[early].p;
                    count_marks(early, p, early_marks);
                    early_marks += out[early].marks;
                    some.insert(some.end(), p, p + out[early++].bytes);
                    if (some.size() >= 1 << 24)
                        write_some(some);
                }
                write_some(some);
                if (!last)
                    usleep(50000);
            }
        });
    }
    void write_some(std::vector<u8>& some) {
        file->put(some.data(), some.size(), tables() + early_at * 16);
        early_at += some.size() / 16;
        some.clear();
    }
    u64 tables() const { return ns * 256 * 8 + (nb * 4 + 15) / 16 * 16; }
    // the marks of super k, which lies at p, from the start of the text on: `before` are in the ones before it
    void count_marks(u64 k, u8* p, u32 before) const {
        for (u64 b = k * (RSB / RBL); b < std::min(nb, (k + 1) * (RSB / RBL)); p += (u64)sz[b++] * 16)
            ((RunLengthBwt::Marks*)p)->base += before;
    }
    // the file, once join() has made its bytes p
    void write(const std::string& name, const u8* p, u64 bytes) {
        if (!file)
            return pwrite_all(name, p, bytes, 4);
        const u64 at = tables();
        file->put(p, at, 0);
        file->put(p + at + early_at * 16, bytes - at - early_at * 16, at + early_at * 16);
        file->close();
    }
    ~RunLengths() { all_there = true; }  // (ends `writer`)

    explicit RunLengths(u64 n) : n(n), ns(rl_supers(n)), nb(rl_blocks(n, RBL)), st(ns * 256, 0), sz(nb, 0), out(ns) {
        for (u64 k = n / RSB * 256; k < ns * 256; k++)  // the last rows may have no block of their own
            st[k] = 255;
    }

    // What a thread needs for a block of rows
    struct Room {
        Memory::Part mem;
        std::vector<u8> o;
        explicit Room(RunLengths& r) : mem(r.memory), o(RSB * 2 + 64 * (600 + 1024)) {}
    };

    // The rows [k * RSB, k * RSB + m), whose bytes are B (B[-1] can be read); every bit of theirs in MK is
    // set. short_run: the rows in runs of fewer rows (as far as they lie in this block) and those with bytes from 0xFA
    // on get a bit in few[]
    void block(u64 k, const u8* B, u64 m, const Line* MK, u64 short_run, u64* few, Room& room) {
        u32 f[256] = {};
        u64 start[RSB / 64 + 1];  // where runs start
        start[0] = 0;
        for (u64 i = 0; i < m; i += 64) {
            const __m512i x = _mm512_loadu_si512(B + i);
            const __m512i y = _mm512_loadu_si512(B + i - 1);
            start[i / 64] = _mm512_cmpneq_epi8_mask(x, y) & (m - i < 64 ? (1ULL << (m - i)) - 1 : ~0ULL);
        }
        start[0] |= 1;
        const u64 words = (m + 63) / 64;
        // f(first row, past the last) for the runs
        const auto runs = [&](auto g) {
            u64 a = 0;
            for (u64 w = 0; w < words; w++)
                for (u64 x = start[w] & (w ? ~0ULL : ~1ULL); x; x &= x - 1) {
                    const u64 e = 64 * w + __builtin_ctzll(x);
                    g(a, e);
                    a = e;
                }
            if (m)
                g(a, m);
        };
        runs([&](u64 a, u64 e) {
            f[B[a]] += (u32)(e - a);
            if (e - a < short_run || B[a] >= 0xFA)
                for (u64 i = a; i < e;) {
                    const u64 z = std::min(e, (i | 63) + 1);
                    few[i >> 6] |= (z - i == 64 ? ~0ULL : (1ULL << (z - i)) - 1) << (i & 63);
                    i = z;
                }
        });
        uint32_t loc[256], nl = 0;
        for (int c = 0; c < 256; c++)
            loc[c] = f[c] ? nl++ : 255;
        if (nl > 255) {
            fprintf(stderr, "all 256 byte values within 65536 rows\n");
            abort();
        }
        uint16_t cnt[256] = {};
        // A prefix cannot exceed the frequency of its symbol in the superblock. The single-symbol
        // case has at most 64512 occurrences before any measured block, so 16 bits always suffice.
        // Compile masks for packing four adjacent fields with a single parallel bit extract.
        u32 nbits = 0;
        u32 off[65] = {};
        u64 field_mask[64] = {};
        for (int c = 0; c < 256; c++) {
            if (!f[c]) {
                st[k * 256 + c] = 255;
                continue;
            }
            const u32 w = std::min(16, 32 - __builtin_clz(f[c]));
            const u32 d = loc[c];
            if (!(d & 3))
                off[d / 4] = nbits;
            field_mask[d / 4] |= ((1ULL << w) - 1) << (16 * (d & 3));
            st[k * 256 + c] = ((u64)f[c] << 24) | (nbits << 12) | ((w - 1) << 8) | d;
            nbits += w;
        }
        const u32 words16 = (nbits + 15) / 16;
        off[(nl + 3) / 4] = nbits;
        u8* o = room.o.data();
        const u8* const o0 = o;
        u32 marks = 0;
        for (u64 x = 0; x < m || (x == m && k * RSB + x == n && x < RSB); x += RBL) {
            const u64 y = std::min(m, x + RBL), rows = y - x;
            u8 hd[RBL], ln[RBL];
            u32 nr = 0;
            for (u64 i = x; i < y;) {
                u64 j = i + 1;  // the next run
                for (u64 w = j >> 6; j < y;) {
                    const u64 z = start[w] >> (j & 63);
                    if (z) {
                        j += __builtin_ctzll(z);
                        break;
                    }
                    j = ++w << 6;
                }
                j = std::min(j, y);
                for (; i < j; i += 256) {
                    hd[nr] = B[i];
                    ln[nr++] = (u8)(std::min<u64>(j - i, 256) - 1);
                }
                i = j;
            }
            u8* const s0 = o;
            const bool raw = 2 * nr >= rows && rows;
            // the marks first: samples before the block (here: in these RSB rows), up to the end of each quarter, the
            // low byte of every row
            RunLengthBwt::Marks k0{};
            k0.base = marks;
            u32 c = 0;
            for (u64 q = 0; q < 4; q++) {
                for (u64 i = k * RSB + x + 256 * q, e = std::min(k * RSB + y, i + 256); i < e;) {
                    const Line& l = MK[i / LB];
                    const u64 b = i % LB, z = std::min(e, i - (b & 63) + 64);  // LB is a multiple of 64
                    u64 w = l.w[b >> 6] >> (b & 63);
                    if (z - i < 64)
                        w &= (1ULL << (z - i)) - 1;
                    for (; w; w &= w - 1)
                        o[12 + c++] = (u8)(i + __builtin_ctzll(w));
                    i = z;
                }
                k0.q[q] = (uint16_t)c;
            }
            marks += c;
            o[12 + c] = 0;
            memcpy(o, &k0, 12);
            o += 12 + ((c + 1) & ~1u);
            const uint16_t field = raw ? 0xffff : (uint16_t)nr;
            const uint16_t w[2] = {field, (uint16_t)words16};
            memcpy(o, w, 4);
            o += 4;
            u32 carry = 0;
            for (u32 i = 0; i < (nl + 3) / 4; i++) {
                u64 q;
                memcpy(&q, cnt + 4 * i, 8);
                const u64 bits = _pext_u64(q, field_mask[i]);
                const u32 shift = off[i] & 7;
                const u64 lo = (bits << shift) | carry;
                memcpy(o + (off[i] >> 3), &lo, 8);
                const u32 len = off[i + 1] - off[i];
                carry = shift + len < 8 ? (u32)lo : (off[i + 1] & 7) ? (u32)(bits >> (len - (off[i + 1] & 7))) : 0;
            }
            if (nbits & 7)
                o[nbits >> 3] = (u8)carry;
            if (((nbits + 7) >> 3) & 1)
                o[words16 * 2 - 1] = 0;
            o += 2 * words16;
            if (raw) {
                memcpy(o, B + x, rows);
                o += rows;
            } else {
                memcpy(o, hd, nr);
                memcpy(o + nr, ln, nr);
                o += 2 * nr;
            }
            for (u32 i = 0; i < nr; i++)
                cnt[loc[hd[i]]] += ln[i] + 1;
            while ((o - s0) % 16)
                *o++ = 0;
            sz[(k * RSB + x) / RBL] = (uint32_t)((o - s0) / 16);
        }
        out[k].bytes = (u32)(o - o0);
        out[k].marks = marks;
        u8* const to = room.mem.get(out[k].bytes);
        memcpy(to, o0, out[k].bytes);
        __atomic_store_n(&out[k].p, to, __ATOMIC_RELEASE);
    }

    // all of them: bytes = size of wt.bin, and what of the header follows from the text
    u8* join(Header& h, int threads, u64& bytes) {
        all_there = true;
        if (writer.valid())
            writer.get();
        h.arity = 1;
        h.nnodes = 1;
        u64 acc[256] = {};
        for (u64 k = 0; k < ns; k++)
            for (int c = 0; c < 256; c++) {
                u64& e = st[k * 256 + c];
                const u64 f = e >> 24;
                if (acc[c] >> 40)
                    throw std::runtime_error("40-bit BWT count limit");
                e = acc[c] << 24 | (e & 0xffffff);
                acc[c] += f;
            }
        for (int c = 0; c < 256; c++) {
            h.C[c + 1] = h.C[c] + acc[c];
            h.code_len[c] = acc[c] ? 2 : 0;
            h.code[c] = c;
        }
        u64 tot = 0;
        std::vector<uint32_t> bp(nb), base(ns, 0);
        for (u64 b = 0; b < nb; b++) {
            if (tot >> 32) {
                fprintf(stderr, "run-length BWT over 64 GB\n");
                abort();
            }
            bp[b] = (uint32_t)tot;
            tot += sz[b];
        }
        for (u64 k = 1; k < ns; k++)
            base[k] = base[k - 1] + out[k - 1].marks;
        const u64 o1 = ns * 256 * 8, o2 = tables();
        bytes = o2 + tot * 16 + 512;  // readers may load a little past the last block
        u8* p = (u8*)all_pages(big_alloc(bytes), bytes);
        memcpy(p, st.data(), o1);
        memcpy(p + o1, bp.data(), nb * 4);
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads)
        for (u64 k = 0; k < ns; k++) {
            if (!out[k].bytes)
                continue;
            u8* const to = p + o2 + (u64)bp[k * (RSB / RBL)] * 16;
            memcpy(to, out[k].p, out[k].bytes);
            if (k >= early)
                count_marks(k, to, base[k]);
        }
        memory.clear();
        h.nlines = RBL;
        return p;
    }
};

}  // namespace ilogs_search
