// fsx: FM-index shard for exact substring search (count, locate, snippets) over a byte text.
//
// One shard = the text T of a group of documents, each doc stored as 0xFF + UTF-8 bytes, then one 0xFA sentinel
// (same layout as infini-gram mini's text_data.sdsl; 0xFA and 0xFF never occur in UTF-8). Files of a shard dir:
//   hdr.bin   Header (n, sample rate, C array, Huffman wavelet tree shape)
//   wt.bin    wavelet tree bitvectors over BWT(T), all nodes concatenated, as 64-byte lines {u64 ones-before, 7 x u64 bits}
//             so rank1 touches one cache line
//   samp.bin  samp_mode 0: SA samples SA[k*s] for k = 0..(n-1)/s, sb bytes each (little endian)
//             samp_mode 1: text positions k*s, ordered by their row; marks.bin = bitvector (Line layout) over rows,
//             1 where the row's text position is a multiple of s, so locate needs at most s-1 LF steps
//   text.bin  T itself (snippets are read here directly instead of being decoded with LF steps); or parts.txt = lines
//             "text_base meta_base PREFIX" naming the prepare parts PREFIX.text / PREFIX.meta that hold T and the
//             metadata (the final 0xFA sentinel is not stored)
//   doff.bin  u64 start of each document in T (its 0xFF byte); meta.bin / moff.bin: one JSON line per document + u64 offsets
// Build: libsais (OpenMP) suffix array, BWT and samples in parallel from the SA, wavelet tree built in parallel (byte
// histograms per block give every thread its write offset in every node).
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <queue>
#include <array>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <omp.h>

namespace fsx {

using u8 = uint8_t;
using u64 = uint64_t;

struct Line {
    u64 cnt;   // ones in all earlier lines of this node
    u64 w[7];  // 448 payload bits
};
static_assert(sizeof(Line) == 64, "line");
constexpr u64 LB = 448;

static inline u64 rank1(const Line* L, u64 i) {  // ones in [0, i)
    const Line& l = L[i / LB];
    const u64 o = i % LB, w = o >> 6, b = o & 63;
    u64 r = l.cnt;
    for (u64 k = 0; k < w; k++) r += __builtin_popcountll(l.w[k]);
    if (b) r += __builtin_popcountll(l.w[w] & ((1ULL << b) - 1));
    return r;
}

// bit i and rank1(i) from the same line
static inline u64 bit_rank1(const Line* L, u64 i, u64& bit) {
    const Line& l = L[i / LB];
    const u64 o = i % LB, w = o >> 6, b = o & 63;
    u64 r = l.cnt;
    for (u64 k = 0; k < w; k++) r += __builtin_popcountll(l.w[k]);
    if (b) r += __builtin_popcountll(l.w[w] & ((1ULL << b) - 1));
    bit = (l.w[w] >> b) & 1;
    return r;
}

struct Node {
    u64 off;        // first line of this node in wt.bin
    u64 len;        // bits
    int32_t child[2];  // >= 0: internal node index; < 0: leaf, symbol = -child - 1
};

constexpr u64 MAGIC = 0x3178736674737866ULL;  // "fxstfsx1"
struct Header {
    u64 magic = MAGIC;
    u64 n = 0;          // |T| including the sentinel
    u64 s = 32;         // SA sample rate (rows k*s are sampled)
    u64 sb = 5;         // bytes per sample
    u64 ndocs = 0;
    u64 nlines = 0;     // lines in wt.bin
    u64 C[257] = {};    // C[c] = number of symbols < c in T
    u64 code[256] = {}; // Huffman code of c, bit d = branch at depth d
    uint32_t code_len[256] = {};
    uint32_t nnodes = 0;
    uint32_t samp_mode = 0;  // 0: SA-order samples (rows k*s); 1: text-order (positions k*s, rows marked in marks.bin)
    Node nodes[256];
};

// ---------------------------------------------------------------- file helpers
static inline double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static inline u64 file_size(const std::string& p) {
    struct stat st;
    if (stat(p.c_str(), &st) != 0) throw std::runtime_error("stat " + p);
    return st.st_size;
}

// read a whole file with `threads` parallel preads into dst
static inline void pread_all(const std::string& p, u8* dst, u64 n, int threads) {
    int fd = open(p.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("open " + p);
    const u64 CH = 64ULL << 20;
    const u64 nch = (n + CH - 1) / CH;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (u64 k = 0; k < nch; k++) {
        u64 a = k * CH, b = std::min(n, a + CH);
        while (a < b) {
            ssize_t r = pread(fd, dst + a, b - a, a);
            if (r <= 0) { fprintf(stderr, "pread failed %s\n", p.c_str()); abort(); }
            a += r;
        }
    }
    close(fd);
}

static inline void pwrite_all(const std::string& p, const void* src_, u64 n, int threads) {
    const u8* src = (const u8*)src_;
    int fd = open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) throw std::runtime_error("open w " + p);
    if (n && ftruncate(fd, n) != 0) throw std::runtime_error("ftruncate " + p);
    const u64 CH = 64ULL << 20;
    const u64 nch = (n + CH - 1) / CH;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (u64 k = 0; k < nch; k++) {
        u64 a = k * CH, b = std::min(n, a + CH);
        while (a < b) {
            ssize_t r = pwrite(fd, src + a, b - a, a);
            if (r <= 0) { fprintf(stderr, "pwrite failed %s\n", p.c_str()); abort(); }
            a += r;
        }
    }
    close(fd);
}

static inline u8* big_alloc(u64 n) {  // zeroed, page aligned, huge pages if possible
    void* p = mmap(nullptr, std::max<u64>(n, 1), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) throw std::runtime_error("mmap anon");
    madvise(p, n, MADV_HUGEPAGE);
    return (u8*)p;
}
static inline void big_free(void* p, u64 n) {
    if (p) munmap(p, std::max<u64>(n, 1));
}

// A read-only region: file mmapped (ram=false) or read into anonymous memory (ram=true)
struct Region {
    u8* p = nullptr;
    u64 n = 0;
    void open_file(const std::string& path, bool ram, int threads = 32) {
        n = file_size(path);
        if (ram) {
            p = big_alloc(n);
            pread_all(path, p, n, threads);
        } else {
            int fd = ::open(path.c_str(), O_RDONLY);
            if (fd < 0) throw std::runtime_error("open " + path);
            void* q = mmap(nullptr, std::max<u64>(n, 1), PROT_READ, MAP_SHARED, fd, 0);
            ::close(fd);
            if (q == MAP_FAILED) throw std::runtime_error("mmap " + path);
            madvise(q, n, MADV_RANDOM);
            p = (u8*)q;
        }
    }
    ~Region() { big_free(p, n); }
};


// Text or metadata bytes of a shard: one file (text.bin / meta.bin) or, when the shard has parts.txt, the prepare
// parts themselves (no copy at build time); pos is the global offset, parts are consecutive.
struct TextStore {
    std::vector<Region*> parts;
    std::vector<u64> base;  // parts.size() + 1 entries
    std::vector<std::string> paths;
    void add(const std::string& path, u64 b, bool ram) {
        Region* r = new Region();
        r->open_file(path, ram);
        parts.push_back(r); paths.push_back(path);
        if (base.empty()) base.push_back(b);
        base.push_back(b + r->n);
    }
    ~TextStore() { for (auto* r : parts) delete r; }
    u64 end() const { return base.empty() ? 0 : base.back(); }
    // bytes [pos, pos + len) clipped to the stored range, across parts
    void copy(u64 pos, u64 len, std::string& out) const {
        u64 e = std::min(end(), pos + len);
        while (pos < e) {
            size_t j = std::upper_bound(base.begin(), base.end(), pos) - base.begin() - 1;
            u64 take = std::min(e, base[j + 1]) - pos;
            out.append((const char*)parts[j]->p + (pos - base[j]), take);
            pos += take;
        }
    }
    bool eq(u64 pos, const u8* q, u64 k) const {
        if (pos + k > end()) return false;
        size_t j = std::upper_bound(base.begin(), base.end(), pos) - base.begin() - 1;
        if (pos + k <= base[j + 1]) return memcmp(parts[j]->p + (pos - base[j]), q, k) == 0;
        std::string t;
        copy(pos, k, t);
        return memcmp(t.data(), q, k) == 0;
    }
};

// ---------------------------------------------------------------- Huffman shape
// Fills h.code, h.code_len, h.nodes (internal nodes in BFS order, root 0, off/len set) and h.nlines from symbol counts.
static inline void huffman_shape(const u64 freq[256], Header& h) {
    struct Item { u64 f; int id; bool operator>(const Item& o) const { return f != o.f ? f > o.f : id > o.id; } };
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
    std::vector<std::array<int, 2>> kids;  // temp internal nodes, id = 256 + index
    for (int c = 0; c < 256; c++) if (freq[c]) pq.push({freq[c], c});
    if (pq.size() < 2) throw std::runtime_error("need >= 2 distinct symbols");
    while (pq.size() > 1) {
        Item a = pq.top(); pq.pop();
        Item b = pq.top(); pq.pop();
        kids.push_back({a.id, b.id});
        pq.push({a.f + b.f, 256 + (int)kids.size() - 1});
    }
    // BFS numbering
    struct Q { int id; u64 code; uint32_t len; };
    std::vector<Q> q{{pq.top().id, 0, 0}};
    std::vector<int> num(kids.size(), -1);
    num[pq.top().id - 256] = 0;
    h.nnodes = 1;
    for (size_t k = 0; k < q.size(); k++) {
        Q cur = q[k];
        int me = num[cur.id - 256];
        for (int b = 0; b < 2; b++) {
            int ch = kids[cur.id - 256][b];
            u64 code = cur.code | ((u64)b << cur.len);
            uint32_t len = cur.len + 1;
            if (len > 64) throw std::runtime_error("huffman code > 64");
            if (ch < 256) {
                h.nodes[me].child[b] = -ch - 1;
                h.code[ch] = code;
                h.code_len[ch] = len;
            } else {
                num[ch - 256] = h.nnodes++;
                h.nodes[me].child[b] = num[ch - 256];
                q.push_back({ch, code, len});
            }
        }
    }
    for (uint32_t i = 0; i < h.nnodes; i++) h.nodes[i].len = 0;
    for (int c = 0; c < 256; c++) {  // node lengths = symbols passing through
        int nd = 0;
        for (uint32_t d = 0; d < h.code_len[c]; d++) {
            h.nodes[nd].len += freq[c];
            nd = h.nodes[nd].child[(h.code[c] >> d) & 1];
        }
    }
    u64 off = 0;
    for (uint32_t i = 0; i < h.nnodes; i++) { h.nodes[i].off = off; off += h.nodes[i].len / LB + 1; }
    h.nlines = off;
}

// ---------------------------------------------------------------- build
struct Timer {
    double t = now();
    void step(const char* name) { double u = now(); printf("[step] %s: %.3f s\n", name, u - t); fflush(stdout); t = u; }
};

static inline void put_sample(u8* p, u64 v, u64 sb) { memcpy(p, &v, sb); }  // little endian
static inline u64 get_sample(const u8* p, u64 sb) { u64 v = 0; memcpy(&v, p, sb); return v; }

// Wavelet tree lines from the BWT B[0..n), in parallel.
static inline Line* build_wt(const u8* B, u64 n, Header& h, int threads) {
    Line* L = (Line*)big_alloc(h.nlines * sizeof(Line));
    const int P = threads * 8;
    std::vector<u64> hist((size_t)P * 256, 0);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int p = 0; p < P; p++) {
        u64 a = n * p / P, b = n * (p + 1) / P;
        u64 hh[4][256] = {};
        u64 i = a;
        for (; i + 4 <= b; i += 4) { hh[0][B[i]]++; hh[1][B[i + 1]]++; hh[2][B[i + 2]]++; hh[3][B[i + 3]]++; }
        for (; i < b; i++) hh[0][B[i]]++;
        for (int c = 0; c < 256; c++) hist[(size_t)p * 256 + c] = hh[0][c] + hh[1][c] + hh[2][c] + hh[3][c];
    }
    // path of each symbol, and every part's start bit in every node
    const uint32_t NN = h.nnodes;
    std::vector<std::array<uint8_t, 64>> path(256);
    for (int c = 0; c < 256; c++) {
        int nd = 0;
        for (uint32_t d = 0; d < h.code_len[c]; d++) { path[c][d] = (uint8_t)nd; nd = h.nodes[nd].child[(h.code[c] >> d) & 1]; }
    }
    std::vector<u64> start((size_t)P * NN, 0), run(NN, 0);
    for (int p = 0; p < P; p++) {
        for (uint32_t k = 0; k < NN; k++) start[(size_t)p * NN + k] = run[k];
        for (int c = 0; c < 256; c++) {
            u64 f = hist[(size_t)p * 256 + c];
            if (f) for (uint32_t d = 0; d < h.code_len[c]; d++) run[path[c][d]] += f;
        }
    }
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int p = 0; p < P; p++) {
        u64 pos[256], word[256], acc[256];
        bool first[256];
        for (uint32_t k = 0; k < NN; k++) {
            pos[k] = start[(size_t)p * NN + k]; word[k] = pos[k] >> 6; acc[k] = 0; first[k] = true;
        }
        auto flush = [&](uint32_t k, bool atomic) {
            if (!acc[k]) return;
            u64* tgt = &L[h.nodes[k].off + word[k] / 7].w[word[k] % 7];
            if (atomic) __atomic_fetch_or(tgt, acc[k], __ATOMIC_RELAXED);
            else *tgt = acc[k];
        };
        u64 a = n * p / P, b = n * (p + 1) / P;
        for (u64 i = a; i < b; i++) {
            const u8 c = B[i];
            const u64 code = h.code[c];
            const uint32_t len = h.code_len[c];
            for (uint32_t d = 0; d < len; d++) {
                const uint32_t k = path[c][d];
                const u64 q = pos[k]++;
                if ((q >> 6) != word[k]) {
                    flush(k, first[k]);
                    first[k] = false; word[k] = q >> 6; acc[k] = 0;
                }
                acc[k] |= ((code >> d) & 1) << (q & 63);
            }
        }
        for (uint32_t k = 0; k < NN; k++) flush(k, true);
    }
    // ones-before counts per line, each node scanned on its own
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (uint32_t k = 0; k < NN; k++) {
        u64 r = 0, nl = h.nodes[k].len / LB + 1;
        Line* l = L + h.nodes[k].off;
        for (u64 j = 0; j < nl; j++) {
            l[j].cnt = r;
            for (int w = 0; w < 7; w++) r += __builtin_popcountll(l[j].w[w]);
        }
    }
    return L;
}

// ones-before counts of a single bitvector in Line layout (nl lines), parallel two-pass scan
static inline void line_counts(Line* l, u64 nl, int threads) {
    const int P = threads * 4;
    std::vector<u64> part(P + 1, 0);
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int p = 0; p < P; p++) {
        u64 a = nl * p / P, b = nl * (p + 1) / P, r = 0;
        for (u64 j = a; j < b; j++) for (int w = 0; w < 7; w++) r += __builtin_popcountll(l[j].w[w]);
        part[p + 1] = r;
    }
    for (int p = 0; p < P; p++) part[p + 1] += part[p];
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int p = 0; p < P; p++) {
        u64 a = nl * p / P, b = nl * (p + 1) / P, r = part[p];
        for (u64 j = a; j < b; j++) { l[j].cnt = r; for (int w = 0; w < 7; w++) r += __builtin_popcountll(l[j].w[w]); }
    }
}

// ---------------------------------------------------------------- query
struct Shard {
    Header h;
    Region wt, samp, doff, moff, marks;
    TextStore text, meta;
    const Line* L = nullptr;
    const Line* MK = nullptr;  // marks (samp_mode 1)
    const u64* D = nullptr;   // doc starts
    const u64* M = nullptr;   // meta starts, ndocs + 1 entries
    std::string dir;

    void open(const std::string& d, bool ram) {
        dir = d;
        FILE* f = fopen((d + "/hdr.bin").c_str(), "rb");
        if (!f || fread(&h, sizeof(h), 1, f) != 1) throw std::runtime_error("hdr " + d);
        fclose(f);
        if (h.magic != MAGIC) throw std::runtime_error("bad magic " + d);
        wt.open_file(d + "/wt.bin", ram);
        samp.open_file(d + "/samp.bin", ram);
        FILE* pf = fopen((d + "/parts.txt").c_str(), "r");
        if (pf) {  // text and metadata live in the prepare parts
            char path[4096];
            unsigned long long tb, mb;
            while (fscanf(pf, "%llu %llu %4095s", &tb, &mb, path) == 3) {
                text.add(std::string(path) + ".text", tb, ram);
                meta.add(std::string(path) + ".meta", mb, ram);
            }
            fclose(pf);
        } else {
            text.add(d + "/text.bin", 0, ram);
            meta.add(d + "/meta.bin", 0, ram);
        }
        doff.open_file(d + "/doff.bin", ram);
        moff.open_file(d + "/moff.bin", ram);
        if (h.samp_mode == 1) { marks.open_file(d + "/marks.bin", ram); MK = (const Line*)marks.p; }
        L = (const Line*)wt.p;
        D = (const u64*)doff.p;
        M = (const u64*)moff.p;
    }

    // [lo, hi) of rows whose suffix starts with q
    inline std::pair<u64, u64> find(const u8* q, size_t m) const {
        if (m == 0) return {0, h.n};
        u64 lo = h.C[q[m - 1]], hi = h.C[q[m - 1] + 1];  // last character: its range comes from C directly
        if (lo >= hi) return {0, 0};
        for (size_t k = m - 1; k-- > 0;) {
            const u8 c = q[k];
            const uint32_t len = h.code_len[c];
            if (!len) return {0, 0};
            const u64 code = h.code[c];
            int nd = 0;
            for (uint32_t d = 0; d < len; d++) {  // lo and hi walk together so their cache misses overlap
                const Node& N = h.nodes[nd];
                const Line* B = L + N.off;
                const u64 r1 = rank1(B, lo), r2 = rank1(B, hi);
                if ((code >> d) & 1) { lo = r1; hi = r2; } else { lo -= r1; hi -= r2; }
                nd = N.child[(code >> d) & 1];
            }
            lo += h.C[c]; hi += h.C[c];
            if (lo >= hi) return {0, 0};
        }
        return {lo, hi};
    }

    inline u64 lf(u64 i) const {
        int nd = 0;
        for (;;) {
            const Node& N = h.nodes[nd];
            u64 b;
            const u64 r1 = bit_rank1(L + N.off, i, b);
            i = b ? r1 : i - r1;
            const int ch = N.child[b];
            if (ch < 0) return h.C[-ch - 1] + i;
            nd = ch;
        }
    }

    // text position of row i
    inline u64 locate(u64 i) const {
        u64 k = 0;
        if (h.samp_mode == 1) {
            u64 b;
            u64 r = bit_rank1(MK, i, b);
            while (!b) { i = lf(i); k++; r = bit_rank1(MK, i, b); }
            return (get_sample(samp.p + r * h.sb, h.sb) + k) % h.n;
        }
        while (i % h.s) { i = lf(i); k++; }
        return (get_sample(samp.p + (i / h.s) * h.sb, h.sb) + k) % h.n;
    }

    // Backward search that stops early: once the rows left are few and many pattern bytes remain, locate those rows and
    // compare the rest of the pattern with text.bin directly.
    struct Hits {
        u64 lo = 0, hi = 0;        // exact row range (direct == false)
        bool direct = false;
        std::vector<u64> pos;      // verified text positions of full matches (direct == true)
        u64 count() const { return direct ? pos.size() : hi - lo; }
    };
    Hits search(const u8* q, size_t m, bool early = true) const {
        Hits H;
        if (m == 0) { H.hi = h.n; return H; }
        u64 lo = h.C[q[m - 1]], hi = h.C[q[m - 1] + 1];
        if (lo >= hi) return H;
        if (m == 1) { H.lo = lo; H.hi = hi; return H; }
        for (size_t k = m - 1; k-- > 0;) {
            const u8 c = q[k];
            const uint32_t len = h.code_len[c];
            if (!len) return H;
            const u64 code = h.code[c];
            int nd = 0;
            for (uint32_t d = 0; d < len; d++) {
                const Node& N = h.nodes[nd];
                const Line* B = L + N.off;
                const u64 r1 = rank1(B, lo), r2 = rank1(B, hi);
                if ((code >> d) & 1) { lo = r1; hi = r2; } else { lo -= r1; hi -= r2; }
                nd = N.child[(code >> d) & 1];
            }
            lo += h.C[c]; hi += h.C[c];
            if (lo >= hi) return H;
            // a locate is ~s LF steps (SA-order samples), so verify only a few rows and only when far more pattern is left;
            // an absent pattern usually ends within a few more steps, so a loose trigger would cost it locates for nothing
            if (early && hi - lo <= 4 && k >= (hi - lo) * 2 * h.s) {  // rows [lo, hi) match q[k..m); check q[0..k) in the text
                H.direct = true;
                for (u64 r = lo; r < hi; r++) {
                    u64 p = locate(r);
                    if (p >= k && text.eq(p - k, q, k)) H.pos.push_back(p - k);
                }
                std::sort(H.pos.begin(), H.pos.end());
                return H;
            }
        }
        H.lo = lo; H.hi = hi;
        return H;
    }
    // full matches among rows [lo, hi) that match q[k..m): positions p - k with q[0..k) == T[p-k..p)
    u64 verify(const u8* q, size_t k, u64 lo, u64 hi, std::vector<u64>* pos = nullptr) const {
        u64 c = 0;
        for (u64 r = lo; r < hi; r++) {
            u64 p = locate(r);
            if (p >= k && text.eq(p - k, q, k)) { c++; if (pos) pos->push_back(p - k); }
        }
        return c;
    }
    inline bool early(u64 lo, u64 hi, size_t k) const { return hi - lo <= 4 && k >= (hi - lo) * 2 * h.s; }

    inline u64 doc_of(u64 pos) const { return (u64)(std::upper_bound(D, D + h.ndocs, pos) - D) - 1; }

    struct Snip { u64 doc, pos, needle_off; std::string text, meta; };
    Snip snippet(u64 row, u64 qlen, u64 ctx) const { return snippet_at(locate(row), qlen, ctx); }
    Snip snippet_at(u64 pos, u64 qlen, u64 ctx) const {
        Snip s;
        s.pos = pos;
        s.doc = doc_of(s.pos);
        u64 ds = D[s.doc] + 1, de = s.doc + 1 < h.ndocs ? D[s.doc + 1] : h.n - 1;
        u64 a = std::max(ds, s.pos >= ctx ? s.pos - ctx : 0), b = std::min(de, s.pos + qlen + ctx);
        if (a < b) text.copy(a, b - a, s.text);
        s.needle_off = s.pos - a;
        u64 ms = M[s.doc], me = M[s.doc + 1];
        if (me > ms) meta.copy(ms, me - ms - 1, s.meta);  // drop the trailing newline
        return s;
    }
};

// Interleaved counting: one thread advances G independent (query, shard) backward searches one wavelet-tree level at a
// time, prefetching the two lines each search needs next, so their cache misses overlap instead of queueing.
// Same result as Shard::find (no early verification).
struct Task { const Shard* sh; const u8* q; uint32_t k; uint32_t d; int nd; u64 lo, hi; size_t out; };

static inline void task_prefetch(const Task& t) {
    const Line* B = t.sh->L + t.sh->h.nodes[t.nd].off;
    __builtin_prefetch(B + t.lo / LB);
    __builtin_prefetch(B + t.hi / LB);
}

// returns false when the task is finished (count in t.hi - t.lo, or empty). With early = true a task whose range got
// small is finished by verification in the text (count stored as hi - lo with lo = 0).
static inline bool task_step(Task& t, bool early = false) {
    const Header& h = t.sh->h;
    const u8 c = t.q[t.k - 1];
    const u64 code = h.code[c];
    const Node& N = h.nodes[t.nd];
    const Line* B = t.sh->L + N.off;
    const u64 r1 = rank1(B, t.lo), r2 = rank1(B, t.hi);
    const u64 bit = (code >> t.d) & 1;
    if (bit) { t.lo = r1; t.hi = r2; } else { t.lo -= r1; t.hi -= r2; }
    t.nd = N.child[bit];
    if (++t.d < h.code_len[c]) return true;
    t.lo += h.C[c]; t.hi += h.C[c];  // character done
    if (t.lo >= t.hi) { t.lo = t.hi = 0; return false; }
    if (--t.k == 0) return false;
    if (early && t.sh->early(t.lo, t.hi, t.k)) {
        t.hi = t.sh->verify(t.q, t.k, t.lo, t.hi); t.lo = 0;
        return false;
    }
    const u8 c2 = t.q[t.k - 1];
    if (!h.code_len[c2]) { t.lo = t.hi = 0; return false; }
    t.d = 0; t.nd = 0;
    return true;
}

// false: already finished (empty query: all rows; one character or absent last character: C range)
static inline bool task_init(Task& t, size_t m) {
    const Header& h = t.sh->h;
    t.d = 0; t.nd = 0;
    if (m == 0) { t.lo = 0; t.hi = h.n; t.k = 0; return false; }
    const u8 c = t.q[m - 1];
    t.lo = h.C[c]; t.hi = h.C[c + 1]; t.k = (uint32_t)m - 1;
    if (t.lo >= t.hi || t.k == 0) return false;
    if (!h.code_len[t.q[t.k - 1]]) { t.lo = t.hi = 0; return false; }
    return true;
}

// run tasks with up to G in flight; done(task) is called for every finished task
template <class Next, class Done>
static inline void run_tasks(int G, bool early, Next next, Done done) {
    std::vector<Task> act;
    act.reserve(G);
    Task t;
    for (;;) {
        while ((int)act.size() < G && next(t)) {
            if (task_init(t, t.k)) { task_prefetch(t); act.push_back(t); } else done(t);
        }
        if (act.empty()) return;
        for (size_t j = 0; j < act.size();) {
            if (task_step(act[j], early)) { task_prefetch(act[j]); j++; }
            else { done(act[j]); act[j] = act.back(); act.pop_back(); }
        }
    }
}

}  // namespace fsx
