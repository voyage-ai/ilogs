#pragma once
#include "index/strings.hpp"
#include <mutex>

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

static inline std::string da_name(const std::string& dir, const std::string& index) {  // see build2 save_docs
    char* r = realpath(index.c_str(), nullptr);
    std::string x = r ? r : index;
    free(r);
    for (char& c : x)
        if (c == '/')
            c = '_';
    return dir + "/ilogs_da" + x;
}

// A file that is written in pieces, by any threads; it has its name once it is whole
struct FilePieces {
    std::string f;
    int fd;
    FilePieces(const std::string& f, u64 bytes)
        : f(f), fd(open((f + ".tmp").c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644)) {
        if (fd < 0 || ftruncate(fd, bytes))  // bytes: how many are expected
            throw std::runtime_error("cannot write " + f);
    }
    void put(const void* p, u64 k, u64 at) const {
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
    }
    void close() const {
        if (::close(fd) || rename((f + ".tmp").c_str(), f.c_str())) {
            perror(f.c_str());
            exit(1);
        }
    }
};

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
// program wait for each other there
static inline void get_pages(void* p, u64 n) {
    constexpr u64 STEP = 1 << 21;
    for (u64 a = 0; a < n; a += STEP)
        madvise((u8*)p + a, std::min(STEP, n - a), 23 /* MADV_POPULATE_WRITE; without it the pages come when used */);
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
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (size_t i = 0; i < v.size(); i++)
        madvise(v[i].first, v[i].second, 22 /* MADV_POPULATE_READ; without it the pages come when used */);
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
    BigArray(u64 n) : p((X*)big_alloc(n * sizeof(X))), n(n), room(n) {
        const u64 C = 1 << 26, m = n * sizeof(X);
#pragma omp parallel for schedule(dynamic, 1) if (m > 4 * C)
        for (u64 a = 0; a < m; a += C)
            get_pages((u8*)p + a, std::min(C, m - a));
    }
    BigArray(const BigArray&) = delete;
    ~BigArray() { big_free(p, room * sizeof(X)); }
    X& operator[](u64 i) { return p[i]; }
    const X& operator[](u64 i) const { return p[i]; }
    X* data() const { return p; }
    u64 size() const { return n; }
    void resize(u64 less) { n = less; }
};

// Memory that is given back all at once. Each thread has a Part, which takes large pieces: with malloc the threads
// wait for each other
struct Memory {
    std::mutex mu;
    std::vector<std::pair<u8*, u64>> all;
    struct Part {
        static constexpr u64 PIECE = 1 << 25, STEP = 1 << 21;
        Memory& m;
        u8 *at = nullptr, *end = nullptr, *ready = nullptr;  // pages are there up to `ready`
        explicit Part(Memory& m) : m(m) {}
        u8* get(u64 n) {
            if (n > (u64)(end - at)) {
                const u64 k = std::max(n, PIECE);
                at = ready = big_alloc(k);
                end = at + k;
                std::lock_guard<std::mutex> l(m.mu);
                m.all.push_back({at, k});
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
    };
    Memory() = default;
    Memory(const Memory&) = delete;
    ~Memory() { clear(); }
    void clear() {
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < all.size(); i++)
            big_free(all[i].first, all[i].second);
        all.clear();
    }
};
// a list that grows, in pieces of a Memory
template <class X> struct Chain {
    static constexpr u64 PER = (1 << 16) / sizeof(X);
    std::vector<X*> pieces;
    u64 n = 0;
    void push(const X& x, Memory::Part& from) {
        if (n % PER == 0)
            pieces.push_back((X*)from.get(PER * sizeof(X)));
        pieces.back()[n++ % PER] = x;
    }
    // f(items, how many) for every piece
    template <class F> void each(F f) const {
        for (size_t i = 0; i < pieces.size(); i++)
            f(pieces[i], i + 1 < pieces.size() ? PER : n - i * PER);
    }
};

// big_free by many threads: the system takes back 4 KB at a time, over 20 s for 250 GB by one thread
static inline void big_drop(void* p, u64 n) {
    const u64 C = 1 << 26;
#pragma omp parallel for schedule(dynamic, 1) if (p && n > 4 * C)
    for (u64 a = 0; a < n; a += C)
        madvise((u8*)p + a, std::min(C, n - a), MADV_DONTNEED);
    big_free(p, n);
}

// run-length BWT of B[0, n) with the marks of the rows whose bit is set in MK (RunLengthBwt::Marks): codes set so that
// a backward-search step is two "levels" (Shard::level); bytes = size of wt.bin
static inline u8* build_rl(const u8* B, u64 n, const u64 freq[256], Header& h, int threads, u64& bytes,
                           const Line* MK) {
    h.arity = 1;
    h.nnodes = 1;
    for (int c = 0; c < 256; c++) {
        h.code_len[c] = freq[c] ? 2 : 0;
        h.code[c] = c;
    }
    constexpr u64 RBL = 1024;  // the marks of a block have four quarters of 256 rows
    const u64 ns = rl_supers(n), nb = rl_blocks(n, RBL);
    std::vector<u64> st(ns * 256, 0);
    std::vector<uint32_t> sz(nb, 0);
    std::vector<std::string> out(ns);
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads)
    for (u64 k = 0; k < ns; k++) {
        const u64 a = k * RSB, e = std::min(n, a + RSB);
        u64 f[256] = {};
        for (u64 i = a; i < e; i++)
            f[B[i]]++;
        uint32_t loc[256], nl = 0;
        for (int c = 0; c < 256; c++)
            loc[c] = f[c] ? nl++ : 255;
        if (nl > 255) {
            fprintf(stderr, "all 256 byte values within 65536 rows\n");
            abort();
        }
        for (int c = 0; c < 256; c++)
            st[k * 256 + c] = f[c] << 8 | loc[c];
        std::vector<uint16_t> cnt(nl, 0);
        std::string& o = out[k];
        for (u64 b = k * (RSB / RBL); b < std::min(nb, (k + 1) * (RSB / RBL)); b++) {
            const u64 x = b * RBL, y = std::min(n, x + RBL);
            std::string hd, ln;
            for (u64 i = x; i < y;) {
                u64 j = i + 1;
                while (j < y && B[j] == B[i] && j - i < 256)
                    j++;
                hd += (char)B[i];
                ln += (char)(j - i - 1);
                i = j;
            }
            const size_t s0 = o.size();
            const bool raw = 2 * hd.size() >= y - x && y > x;
            // the marks first: samples before the block, up to the end of each quarter, the low byte of every row
            RunLengthBwt::Marks k0{};
            u64 bit;
            k0.base = (uint32_t)bit_rank1(MK, x, bit);
            char low[RBL + 1];
            uint32_t c = 0;
            for (u64 q = 0; q < 4; q++) {
                for (u64 i = x + 256 * q, e = std::min(y, i + 256); i < e; i++)
                    if (MK[i / LB].w[(i % LB) >> 6] >> (i % LB & 63) & 1)
                        low[c++] = (char)(i & 255);
                k0.q[q] = (uint16_t)c;
            }
            low[c] = 0;
            o.append((const char*)&k0, 12);
            o.append(low, (c + 1) & ~1u);
            const uint16_t w[2] = {raw ? (uint16_t)0xFFFF : (uint16_t)hd.size(), (uint16_t)nl};
            o.append((const char*)w, 4);
            o.append((const char*)cnt.data(), 2 * nl);
            if (raw)
                o.append((const char*)B + x, y - x);
            else {
                o += hd;
                o += ln;
            }
            for (u64 i = x; i < y; i++)
                cnt[loc[B[i]]]++;
            while (o.size() % 16)
                o += '\0';
            sz[b] = (uint32_t)((o.size() - s0) / 16);
        }
    }
    u64 acc[256] = {};
    for (u64 k = 0; k < ns; k++)
        for (int c = 0; c < 256; c++) {
            u64& e = st[k * 256 + c];
            const u64 f = e >> 8;
            e = acc[c] << 8 | (e & 255);
            acc[c] += f;
        }
    u64 tot = 0;
    std::vector<uint32_t> bp(nb);
    for (u64 b = 0; b < nb; b++) {
        if (tot >> 32) {
            fprintf(stderr, "run-length BWT over 64 GB\n");
            abort();
        }
        bp[b] = (uint32_t)tot;
        tot += sz[b];
    }
    const u64 o1 = ns * 256 * 8, o2 = o1 + (nb * 4 + 15) / 16 * 16;
    bytes = o2 + tot * 16 + 512;  // readers may load a little past the last block
    u8* p = big_alloc(bytes);
    memcpy(p, st.data(), o1);
    memcpy(p + o1, bp.data(), nb * 4);
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads)
    for (u64 k = 0; k < ns; k++)
        if (!out[k].empty()) {
            memcpy(p + o2 + (u64)bp[k * (RSB / RBL)] * 16, out[k].data(), out[k].size());
            std::string().swap(out[k]);
        }
    h.nlines = RBL;
    return p;
}

}  // namespace ilogs_search
