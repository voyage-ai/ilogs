// fsx_build2 BACKEND THREADS S MODE PLAN [TEXTREF]
// TEXTREF=1: write parts.txt (the prepare parts hold text and metadata) instead of copying them to text.bin / meta.bin.
// Builds the shards listed in PLAN (one line per shard: OUT_DIR PREFIX...). The suffix array comes from the GPU
// (BACKEND=gpu: libcubwt 1.0.0 via cubwt_ext.cu, BWT and samples computed on the device, shards up to ~2.5 GB on an
// 80 GB GPU, MODE 0 only; the GPU is whatever CUDA_VISIBLE_DEVICES selects) or
// the CPU (BACKEND=cpu: libsais / libsais64 with OpenMP). The BWT and the samples are derived from it in parallel and the
// SA is freed. MODE 0: SA-order samples (rows k*S, as infini-gram mini); MODE 1: text-order samples (positions k*S, rows
// marked in marks.bin; locate needs at most S-1 LF steps). Two stages overlap: shard i+1 is read and suffix sorted while
// shard i gets its wavelet tree and files. Prints "[step] name: seconds" (per shard) and "shard ... text_bytes N" lines.
#include "fsx.hpp"
#include "libsais.h"
#include "libsais64.h"
#include <condition_variable>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>
#ifdef FSX_GPU
#include "libcubwt.cuh"
extern "C" int64_t fsx_cubwt_bwt_samples(void* device_storage, const uint8_t* T, uint8_t* B, uint32_t* S, int64_t n, int64_t s);
#endif

using namespace fsx;

struct Job { std::string out; std::vector<std::string> pre; };

struct Stage1 {
    uint32_t unit = 1;  // Header.samp_unit
    Job job;
    u64 n = 0, ndocs = 0, msz = 0;
    u8* T = nullptr;  // text
    u8* B = nullptr;  // BWT (our cyclic convention)
    u64* D = nullptr; u8* Mt = nullptr; u64* Mo = nullptr;
    std::vector<u64> tb, mb;  // text / meta base offset of each part
    u8* SP = nullptr; u64 nsamp = 0, sb = 0;  // samples
    Line* MK = nullptr; u64 nl = 0;           // marks (MODE 1)
    double t_read = 0, t_bwt = 0;
};

static void read_chunks(Stage1& st, int threads) {
    const auto& pre = st.job.pre;
    const size_t K = pre.size();
    std::vector<u64> tsz(K), dn(K), msz(K), tb(K + 1, 0), db(K + 1, 0), mb(K + 1, 0);
    for (size_t k = 0; k < K; k++) {
        tsz[k] = file_size(pre[k] + ".text"); dn[k] = file_size(pre[k] + ".doff") / 8; msz[k] = file_size(pre[k] + ".meta");
        tb[k + 1] = tb[k] + tsz[k]; db[k + 1] = db[k] + dn[k]; mb[k + 1] = mb[k] + msz[k];
    }
    st.n = tb[K] + 1; st.ndocs = db[K]; st.msz = mb[K];
    st.tb = tb; st.mb = mb;
    st.T = big_alloc(st.n);
    st.D = (u64*)big_alloc(st.ndocs * 8);
    st.Mt = big_alloc(st.msz);
    st.Mo = (u64*)big_alloc((st.ndocs + 1) * 8);
    for (size_t k = 0; k < K; k++) {
        pread_all(pre[k] + ".text", st.T + tb[k], tsz[k], threads);
        pread_all(pre[k] + ".doff", (u8*)(st.D + db[k]), dn[k] * 8, 1);
        pread_all(pre[k] + ".meta", st.Mt + mb[k], msz[k], threads);
        pread_all(pre[k] + ".moff", (u8*)(st.Mo + db[k]), dn[k] * 8, 1);
        for (u64 j = 0; j < dn[k]; j++) { st.D[db[k] + j] += tb[k]; st.Mo[db[k] + j] += mb[k]; }
    }
    st.Mo[st.ndocs] = st.msz;
    st.T[st.n - 1] = 0xFA;
}

#ifdef FSX_GPU
static void* g_storage = nullptr;
static u64 g_cap = 0;
#endif

// BWT and samples from SA (any integer type), in parallel
template <class I>
static void from_sa(Stage1& st, const I* SA, u64 S, int mode, int threads) {
    const u64 n = st.n;
    const u8* T = st.T;
    st.B = big_alloc(n);
    u8* B = st.B;
#pragma omp parallel for schedule(static) num_threads(threads)
    for (u64 i = 0; i < n; i++) { u64 p = (u64)SA[i]; B[i] = T[p ? p - 1 : n - 1]; }
    st.sb = 1;
    while ((1ULL << (8 * st.sb)) <= n) st.sb++;
    const u64 sb = st.sb;
    if (mode == 0) {
        st.nsamp = (n - 1) / S + 1;
        st.SP = big_alloc(st.nsamp * sb);
        u8* SP = st.SP;
#pragma omp parallel for schedule(static) num_threads(threads)
        for (u64 k = 0; k < st.nsamp; k++) put_sample(SP + k * sb, (u64)SA[k * S], sb);
        return;
    }
    st.nl = n / LB + 1;
    st.MK = (Line*)big_alloc(st.nl * sizeof(Line));
    Line* MK = st.MK;
#pragma omp parallel for schedule(static) num_threads(threads)
    for (u64 j = 0; j < st.nl; j++)  // each line is owned by one thread
        for (u64 i = j * LB, e = std::min(n, i + LB); i < e; i++)
            if ((u64)SA[i] % S == 0) MK[j].w[(i % LB) >> 6] |= 1ULL << (i & 63);
    line_counts(MK, st.nl, threads);
    st.unit = (uint32_t)S;  // positions are multiples of S: store position / S
    st.sb = 1;
    while ((1ULL << (8 * st.sb)) <= n / S) st.sb++;
    const u64 sq = st.sb;
    st.nsamp = (n - 1) / S + 1;
    st.SP = big_alloc(st.nsamp * sq);
    u8* SP = st.SP;
#pragma omp parallel for schedule(static) num_threads(threads)
    for (u64 j = 0; j < st.nl; j++) {
        u64 r = MK[j].cnt;
        for (u64 i = j * LB, e = std::min(n, i + LB); i < e; i++)
            if ((MK[j].w[(i % LB) >> 6] >> (i & 63)) & 1) put_sample(SP + (r++) * sq, (u64)SA[i] / S, sq);
    }
}

// FSX_DA_DIR: the document of every row (u32), known here from the suffix array, for fsx_heavy (events per node): a file in that directory (use one in
// memory, such as /dev/shm), named after the index directory; fsx_heavy removes it
template <class I>
static void save_docs(const Stage1& st, const I* SA, int threads) {
    const char* dd = getenv("FSX_DA_DIR");
    if (!dd || st.ndocs >> 32) return;
    const u64 n = st.n;
    std::vector<uint32_t> B((n >> 20) + 2);  // first document that starts after byte b << 20
    for (u64 b = 0; b < B.size(); b++) B[b] = (uint32_t)(std::upper_bound(st.D, st.D + st.ndocs, b << 20) - st.D);
    mkdir(st.job.out.c_str(), 0755);  // the name is made from the real path
    const std::string fn = da_name(dd, st.job.out);
    const int fd = open(fn.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0 || ftruncate(fd, n * 4)) { fprintf(stderr, "cannot write %s\n", fn.c_str()); if (fd >= 0) close(fd); return; }
    uint32_t* o = (uint32_t*)mmap(nullptr, n * 4, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (o == MAP_FAILED) { unlink(fn.c_str()); return; }
#pragma omp parallel for schedule(static) num_threads(threads)
    for (u64 i = 0; i < n; i++) {
        if (i + 24 < n) { __builtin_prefetch(&B[(u64)SA[i + 24] >> 20]); }
        if (i + 12 < n) __builtin_prefetch(st.D + B[(u64)SA[i + 12] >> 20]);
        const u64 p = std::min<u64>((u64)SA[i], n - 2), b = p >> 20;
        o[i] = (uint32_t)(std::upper_bound(st.D + B[b], st.D + B[b + 1], p) - st.D) - 1;
    }
    munmap(o, n * 4);
}

static void sa_stage(Stage1& st, const std::string& backend, u64 S, int mode, int threads) {
    const u64 n = st.n;
    if (backend == "gpu") {
#ifdef FSX_GPU
        if (n >= (1ULL << 32) - 64) throw std::runtime_error("gpu shard must be < 4 GiB");
        if (n > g_cap) {
            if (g_storage) libcubwt_free_device_storage(g_storage);
            g_cap = n;
            int64_t rc = libcubwt_allocate_device_storage(&g_storage, (int64_t)g_cap);
            if (rc != 0) { fprintf(stderr, "libcubwt alloc error %lld\n", (long long)rc); abort(); }
        }
        if (mode != 0) throw std::runtime_error("gpu backend: MODE 0 only");
        st.sb = 1;
        while ((1ULL << (8 * st.sb)) <= n) st.sb++;
        st.nsamp = (n - 1) / S + 1;
        st.B = big_alloc(n);
        uint32_t* S32 = (uint32_t*)big_alloc(st.nsamp * 4);
        int64_t rc = fsx_cubwt_bwt_samples(g_storage, st.T, st.B, S32, (int64_t)n, (int64_t)S);
        if (rc != 0) { fprintf(stderr, "fsx_cubwt_bwt_samples error %lld\n", (long long)rc); abort(); }
        st.SP = big_alloc(st.nsamp * st.sb);
        for (u64 k = 0; k < st.nsamp; k++) put_sample(st.SP + k * st.sb, S32[k], st.sb);
        big_free(S32, st.nsamp * 4);
#else
        throw std::runtime_error("built without FSX_GPU");
#endif
    } else if (n < (1ULL << 31) - 16) {
        int32_t* SA = (int32_t*)big_alloc(n * 4);
        if (libsais_omp(st.T, SA, (int32_t)n, 0, nullptr, threads) != 0) abort();
        from_sa(st, SA, S, mode, threads);
        save_docs(st, SA, threads);
        big_free(SA, n * 4);
    } else {
        int64_t* SA = (int64_t*)big_alloc(n * 8);
        if (libsais64_omp(st.T, SA, (int64_t)n, 0, nullptr, threads) != 0) abort();
        from_sa(st, SA, S, mode, threads);
        save_docs(st, SA, threads);
        big_free(SA, n * 8);
    }
}

static bool g_textref = false;

static void finish_stage(Stage1& st, u64 S, int threads) {
    Timer tm;
    const u64 n = st.n;
    mkdir(st.job.out.c_str(), 0755);
    Header* hp = new Header();
    Header& h = *hp;
    h.n = n; h.s = S; h.ndocs = st.ndocs;
    // symbol counts
    std::vector<u64> freq(256, 0);
#pragma omp parallel num_threads(threads)
    {
        u64 f[256] = {};
#pragma omp for schedule(static) nowait
        for (u64 i = 0; i < n; i++) f[st.B[i]]++;
#pragma omp critical
        for (int c = 0; c < 256; c++) freq[c] += f[c];
    }
    u64 runs = 1;  // runs of equal symbols in the BWT: n / runs is what a run-length index could gain from repetition
#pragma omp parallel for schedule(static) num_threads(threads) reduction(+ : runs)
    for (u64 i = 1; i < n; i++) runs += st.B[i] != st.B[i - 1];
    printf("[stat] bwt_runs %llu n %llu\n", (unsigned long long)runs, (unsigned long long)n);
    for (int c = 0; c < 256; c++) h.C[c + 1] = h.C[c] + freq[c];
    const int ar = getenv("FSX_ARITY") ? atoi(getenv("FSX_ARITY")) : 2;  // 4- or 16-ary wavelet tree
    u64 rl_bytes = 0;
    u8* rl = ar == 1 ? build_rl(st.B, n, freq.data(), h, threads, rl_bytes) : nullptr;
    if (ar == 1) {}
    else if (ar == 16) huffman_shape16(freq.data(), h); else if (ar == 4) huffman_shape4(freq.data(), h); else huffman_shape(freq.data(), h);
    Line* L = ar == 1 ? (Line*)rl : ar == 16 ? (Line*)build_wt16(st.B, n, h, threads) : ar == 4 ? (Line*)build_wt4(st.B, n, h, threads) : build_wt(st.B, n, h, threads);
    const u64 wt_bytes = ar == 1 ? rl_bytes : h.nlines * (ar == 16 ? sizeof(Line16) : sizeof(Line));
    big_free(st.B, n);
    tm.step("wavelet tree");
    if (st.MK) h.samp_mode = 1;
    h.sb = st.sb;
    h.samp_unit = st.unit;
    const std::string& o = st.job.out;
    FILE* f = fopen((o + "/hdr.bin").c_str(), "wb");
    fwrite(&h, sizeof(h), 1, f);
    fclose(f);
    pwrite_all(o + "/wt.bin", L, wt_bytes, threads);
    if (st.MK) pwrite_all(o + "/marks.bin", st.MK, st.nl * sizeof(Line), threads);
    pwrite_all(o + "/samp.bin", st.SP, st.nsamp * h.sb, threads);
    if (g_textref) {  // text and metadata stay in the prepare parts (absolute paths)
        FILE* pf = fopen((o + "/parts.txt").c_str(), "w");
        for (size_t k = 0; k < st.job.pre.size(); k++) {
            char* rp = realpath(st.job.pre[k].c_str(), nullptr);
            fprintf(pf, "%llu %llu %s\n", (unsigned long long)st.tb[k], (unsigned long long)st.mb[k], rp ? rp : st.job.pre[k].c_str());
            free(rp);
        }
        fclose(pf);
    } else {
        pwrite_all(o + "/text.bin", st.T, n, threads);
        pwrite_all(o + "/meta.bin", st.Mt, st.msz, threads);
    }
    pwrite_all(o + "/doff.bin", st.D, st.ndocs * 8, threads);
    pwrite_all(o + "/moff.bin", st.Mo, (st.ndocs + 1) * 8, threads);
    tm.step("write");
    big_free(L, wt_bytes); big_free(st.MK, st.nl * sizeof(Line)); big_free(st.SP, st.nsamp * h.sb);
    big_free(st.T, n); big_free(st.D, st.ndocs * 8); big_free(st.Mt, st.msz); big_free(st.Mo, (st.ndocs + 1) * 8);
    delete hp;
}

int main(int argc, char** argv) {
    if (argc != 6 && argc != 7) { fprintf(stderr, "usage: fsx_build2 BACKEND THREADS S MODE PLAN [TEXTREF]\n"); return 1; }
    g_textref = argc == 7 && atoi(argv[6]) == 1;
    std::string backend = argv[1];
    int threads = atoi(argv[2]);
    u64 S = strtoull(argv[3], nullptr, 10);
    int mode = atoi(argv[4]);
    std::vector<Job> jobs;
    std::ifstream in(argv[5]);
    for (std::string line; std::getline(in, line);) {
        std::istringstream ss(line);
        Job j;
        if (!(ss >> j.out)) continue;
        for (std::string p; ss >> p;) j.pre.push_back(p);
        jobs.push_back(j);
    }
    Timer total;
    // stage 1 (read + BWT) runs one shard ahead of stage 2 (wavelet tree, marks, write)
    std::mutex mu;
    std::condition_variable cv;
    Stage1* ready = nullptr;
    bool done = false;
    std::thread producer([&] {
        for (auto& j : jobs) {
            Stage1* st = new Stage1();
            st->job = j;
            double t0 = now();
            read_chunks(*st, std::max(1, threads / 4));
            double t1 = now();
            sa_stage(*st, backend, S, mode, threads);
            st->t_read = t1 - t0; st->t_bwt = now() - t1;
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return ready == nullptr; });
            ready = st;
            cv.notify_all();
        }
        std::unique_lock<std::mutex> lk(mu);
        done = true;
        cv.notify_all();
    });
    for (;;) {
        Stage1* st;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return ready != nullptr || done; });
            if (!ready) break;
            st = ready; ready = nullptr;
            cv.notify_all();
        }
        printf("shard %s text_bytes %llu docs %llu\n", st->job.out.c_str(), (unsigned long long)st->n,
               (unsigned long long)st->ndocs);
        printf("[step] read chunks: %.3f s\n[step] suffix array + BWT + samples (%s): %.3f s\n", st->t_read, backend.c_str(), st->t_bwt);
        finish_stage(*st, S, threads);
        fflush(stdout);
        delete st;
    }
    producer.join();
    total.step("total");
    return 0;
}
