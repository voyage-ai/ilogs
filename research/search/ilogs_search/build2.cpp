// ilogs_build2 cpu THREADS S 1 PLAN [TEXTREF]
// Builds the text index of the segments listed in PLAN (one line per segment: OUT_DIR PREFIX...): the suffix array of
// the text (libsais / libsais64 with OpenMP), from it the BWT in runs (wt.bin), the text positions k * S with their
// rows (samp.bin, marks.bin; ilogs_embed later moves the marks into wt.bin) and the starts of the events (doff.bin,
// moff.bin). TEXTREF=1: write parts.txt (the prepare parts hold text and metadata) instead of copying them to text.bin
// / meta.bin. Two stages overlap: segment i+1 is read and sorted while segment i gets its files. Prints "[step] name:
// seconds" (per segment) and "shard ... text_bytes N" lines. The first and fourth argument are fixed (earlier versions
// had choices). With TEXTREF the files that need no sorting (parts.txt, doff.bin, moff.bin and a first hdr.bin) are
// written as soon as the text is read, and "[early] OUT_DIR" is printed: from then on the builders that read only the
// events can run (ILOGS_TEXT_ONLY), while the suffixes are sorted.
#include "builders.hpp"
#include "libsais.h"
#include "libsais64.h"
#include <condition_variable>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>

using namespace ilogs_search;

struct Job {
    std::string out;
    std::vector<std::string> pre;
};

struct Stage1 {
    uint32_t unit = 1;  // Header.samp_unit
    Job job;
    u64 n = 0, ndocs = 0, msz = 0;
    u8* T = nullptr;  // text
    u8* B = nullptr;  // BWT (our cyclic convention)
    u64* D = nullptr;
    u8* Mt = nullptr;
    u64* Mo = nullptr;
    std::vector<u64> tb, mb;  // text / meta base offset of each part
    u8* SP = nullptr;
    u64 nsamp = 0, sb = 0;  // samples
    Line* MK = nullptr;
    u64 nl = 0;  // which rows have a stored position
    double t_read = 0, t_bwt = 0;
    std::thread docs;  // writes the document of every row (save_docs) while the BWT is packed and written
};

static void read_chunks(Stage1& st, int threads) {
    const auto& pre = st.job.pre;
    const size_t K = pre.size();
    std::vector<u64> tsz(K), dn(K), msz(K), tb(K + 1, 0), db(K + 1, 0), mb(K + 1, 0);
    for (size_t k = 0; k < K; k++) {
        tsz[k] = file_size(pre[k] + ".text");
        dn[k] = file_size(pre[k] + ".doff") / 8;
        msz[k] = file_size(pre[k] + ".meta");
        tb[k + 1] = tb[k] + tsz[k];
        db[k + 1] = db[k] + dn[k];
        mb[k + 1] = mb[k] + msz[k];
    }
    st.n = tb[K] + 1;
    st.ndocs = db[K];
    st.msz = mb[K];
    st.tb = tb;
    st.mb = mb;
    st.T = big_alloc(st.n);
    st.D = (u64*)big_alloc(st.ndocs * 8);
    st.Mt = big_alloc(st.msz);
    st.Mo = (u64*)big_alloc((st.ndocs + 1) * 8);
    for (size_t k = 0; k < K; k++) {
        pread_all(pre[k] + ".text", st.T + tb[k], tsz[k], threads);
        pread_all(pre[k] + ".doff", (u8*)(st.D + db[k]), dn[k] * 8, 1);
        pread_all(pre[k] + ".meta", st.Mt + mb[k], msz[k], threads);
        pread_all(pre[k] + ".moff", (u8*)(st.Mo + db[k]), dn[k] * 8, 1);
        for (u64 j = 0; j < dn[k]; j++) {
            st.D[db[k] + j] += tb[k];
            st.Mo[db[k] + j] += mb[k];
        }
    }
    st.Mo[st.ndocs] = st.msz;
    st.T[st.n - 1] = 0xFA;
}

// BWT and samples from SA (any integer type), in parallel
template <class I> static void from_sa(Stage1& st, const I* SA, u64 S, int threads) {
    const u64 n = st.n;
    const u8* T = st.T;
    st.B = big_alloc(n);
    u8* B = st.B;
#pragma omp parallel for schedule(static) num_threads(threads)
    for (u64 i = 0; i < n; i++) {
        u64 p = (u64)SA[i];
        B[i] = T[p ? p - 1 : n - 1];
    }
    st.nl = n / LB + 1;
    st.MK = (Line*)big_alloc(st.nl * sizeof(Line));
    Line* MK = st.MK;
#pragma omp parallel for schedule(static) num_threads(threads)
    for (u64 j = 0; j < st.nl; j++)  // each line is owned by one thread
        for (u64 i = j * LB, e = std::min(n, i + LB); i < e; i++)
            if ((u64)SA[i] % S == 0)
                MK[j].w[(i % LB) >> 6] |= 1ULL << (i & 63);
    line_counts(MK, st.nl, threads);
    st.unit = (uint32_t)S;  // positions are multiples of S: store position / S
    st.sb = 1;
    while ((1ULL << (8 * st.sb)) <= n / S)
        st.sb++;
    const u64 sq = st.sb;
    st.nsamp = (n - 1) / S + 1;
    st.SP = big_alloc(st.nsamp * sq);
    u8* SP = st.SP;
#pragma omp parallel for schedule(static) num_threads(threads)
    for (u64 j = 0; j < st.nl; j++) {
        u64 r = MK[j].cnt;
        for (u64 i = j * LB, e = std::min(n, i + LB); i < e; i++)
            if ((MK[j].w[(i % LB) >> 6] >> (i & 63)) & 1)
                put_sample(SP + (r++) * sq, (u64)SA[i] / S, sq);
    }
}

// ILOGS_DA_DIR: the document of every row (u32), known here from the suffix array, for ilogs_heavy (events per node): a
// file in that directory (use one in memory, such as /dev/shm), named after the index directory; ilogs_heavy removes it
template <class I> static void save_docs(const Stage1& st, const I* SA, int threads) {
    const char* dd = getenv("ILOGS_DA_DIR");
    if (!dd || st.ndocs >> 32)
        return;
    const u64 n = st.n;
    std::vector<uint32_t> B((n >> 20) + 2);  // first document that starts after byte b << 20
    for (u64 b = 0; b < B.size(); b++)
        B[b] = (uint32_t)(std::upper_bound(st.D, st.D + st.ndocs, b << 20) - st.D);
    mkdir(st.job.out.c_str(), 0755);  // the name is made from the real path
    const std::string fn = da_name(dd, st.job.out);
    const int fd = open(fn.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0 || ftruncate(fd, n * 4)) {
        fprintf(stderr, "cannot write %s\n", fn.c_str());
        if (fd >= 0)
            close(fd);
        return;
    }
    uint32_t* o = (uint32_t*)mmap(nullptr, n * 4, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (o == MAP_FAILED) {
        unlink(fn.c_str());
        return;
    }
#pragma omp parallel for schedule(static) num_threads(threads)
    for (u64 i = 0; i < n; i++) {
        if (i + 24 < n) {
            __builtin_prefetch(&B[(u64)SA[i + 24] >> 20]);
        }
        if (i + 12 < n)
            __builtin_prefetch(st.D + B[(u64)SA[i + 12] >> 20]);
        const u64 p = std::min<u64>((u64)SA[i], n - 2), b = p >> 20;
        o[i] = (uint32_t)(std::upper_bound(st.D + B[b], st.D + B[b + 1], p) - st.D) - 1;
    }
    munmap(o, n * 4);
}

static bool g_textref = false;

static void write_header(const std::string& dir, const Header& h) {  // readers never see half of it
    const std::string f = dir + "/hdr.bin";
    FILE* g = fopen((f + ".tmp").c_str(), "wb");
    if (!g || fwrite(&h, sizeof(h), 1, g) != 1 || fclose(g) || rename((f + ".tmp").c_str(), f.c_str()))
        throw std::runtime_error("write " + f);
}

// what finish_stage writes about the events themselves, already now; the header lacks only what the sorting gives
// (rows per block, bytes per stored position), which no reader of the events uses
static void write_early(const Stage1& st, u64 S, int threads) {
    const u64 n = st.n;
    const std::string& o = st.job.out;
    mkdir(o.c_str(), 0755);
    Header* hp = new Header();
    Header& h = *hp;
    h.n = n;
    h.s = S;
    h.ndocs = st.ndocs;
    std::vector<u64> freq(256, 0);
#pragma omp parallel num_threads(threads)
    {
        u64 f[256] = {};
#pragma omp for schedule(static) nowait
        for (u64 i = 0; i < n; i++)
            f[st.T[i]]++;
#pragma omp critical
        for (int c = 0; c < 256; c++)
            freq[c] += f[c];
    }
    for (int c = 0; c < 256; c++) {
        h.C[c + 1] = h.C[c] + freq[c];
        h.code_len[c] = freq[c] ? 2 : 0;
        h.code[c] = c;
    }
    h.arity = 1;
    h.nnodes = 1;
    h.samp_mode = 1;
    FILE* pf = fopen((o + "/parts.txt").c_str(), "w");
    for (size_t k = 0; k < st.job.pre.size(); k++) {
        char* rp = realpath(st.job.pre[k].c_str(), nullptr);
        fprintf(pf, "%llu %llu %s\n", (unsigned long long)st.tb[k], (unsigned long long)st.mb[k],
                rp ? rp : st.job.pre[k].c_str());
        free(rp);
    }
    fclose(pf);
    pwrite_all(o + "/doff.bin", st.D, st.ndocs * 8, threads);
    pwrite_all(o + "/moff.bin", st.Mo, (st.ndocs + 1) * 8, threads);
    write_header(o, h);
    delete hp;
    printf("[early] %s\n", o.c_str());
    fflush(stdout);
}

// with TEXTREF the text and the metadata are not written again: their memory goes as soon as the BWT is taken
static void free_text(Stage1& st) {
    if (!g_textref)
        return;
    big_free(st.T, st.n);
    big_free(st.Mt, st.msz);
    st.T = st.Mt = nullptr;
}

static void sa_stage(Stage1& st, u64 S, int threads) {
    const u64 n = st.n;
    if (n < (1ULL << 31) - 16) {
        int32_t* SA = (int32_t*)big_alloc(n * 4);
        if (libsais_omp(st.T, SA, (int32_t)n, 0, nullptr, threads) != 0)
            abort();
        from_sa(st, SA, S, threads);
        free_text(st);
        st.docs = std::thread([&st, SA, n, threads] {
            save_docs(st, SA, threads);
            big_free(SA, n * 4);
        });
    } else {
        int64_t* SA = (int64_t*)big_alloc(n * 8);
        if (libsais64_omp(st.T, SA, (int64_t)n, 0, nullptr, threads) != 0)
            abort();
        from_sa(st, SA, S, threads);
        free_text(st);
        st.docs = std::thread([&st, SA, n, threads] {
            save_docs(st, SA, threads);
            big_free(SA, n * 8);
        });
    }
}

static void finish_stage(Stage1& st, u64 S, int threads) {
    Timer tm;
    const u64 n = st.n;
    mkdir(st.job.out.c_str(), 0755);
    Header* hp = new Header();
    Header& h = *hp;
    h.n = n;
    h.s = S;
    h.ndocs = st.ndocs;
    // symbol counts
    std::vector<u64> freq(256, 0);
#pragma omp parallel num_threads(threads)
    {
        u64 f[256] = {};
#pragma omp for schedule(static) nowait
        for (u64 i = 0; i < n; i++)
            f[st.B[i]]++;
#pragma omp critical
        for (int c = 0; c < 256; c++)
            freq[c] += f[c];
    }
    u64 runs = 1;  // runs of equal symbols in the BWT: n / runs is what a run-length index could gain from repetition
#pragma omp parallel for schedule(static) num_threads(threads) reduction(+ : runs)
    for (u64 i = 1; i < n; i++)
        runs += st.B[i] != st.B[i - 1];
    printf("[stat] bwt_runs %llu n %llu\n", (unsigned long long)runs, (unsigned long long)n);
    for (int c = 0; c < 256; c++)
        h.C[c + 1] = h.C[c] + freq[c];
    u64 wt_bytes = 0;
    u8* L = build_rl(st.B, n, freq.data(), h, threads, wt_bytes);
    big_free(st.B, n);
    tm.step("BWT in runs");
    h.samp_mode = 1;
    h.sb = st.sb;
    h.samp_unit = st.unit;
    const std::string& o = st.job.out;
    pwrite_all(o + "/wt.bin", L, wt_bytes, threads);
    pwrite_all(o + "/marks.bin", st.MK, st.nl * sizeof(Line), threads);
    pwrite_all(o + "/samp.bin", st.SP, st.nsamp * h.sb, threads);
    if (!g_textref) {  // else text and metadata stay in the prepare parts: write_early named them (absolute paths)
        pwrite_all(o + "/text.bin", st.T, n, threads);
        pwrite_all(o + "/meta.bin", st.Mt, st.msz, threads);
        pwrite_all(o + "/doff.bin", st.D, st.ndocs * 8, threads);
        pwrite_all(o + "/moff.bin", st.Mo, (st.ndocs + 1) * 8, threads);
    }
    write_header(o, h);  // last: the header of the whole index replaces the early one
    tm.step("write");
    st.docs.join();  // it reads the starts of the events, which go now
    tm.step("documents of the rows");
    big_free(L, wt_bytes);
    big_free(st.MK, st.nl * sizeof(Line));
    big_free(st.SP, st.nsamp * h.sb);
    big_free(st.T, n);
    big_free(st.D, st.ndocs * 8);
    big_free(st.Mt, st.msz);
    big_free(st.Mo, (st.ndocs + 1) * 8);
    delete hp;
}

int main(int argc, char** argv) {
    if (argc != 6 && argc != 7) {
        fprintf(stderr, "usage: ilogs_build2 cpu THREADS S 1 PLAN [TEXTREF]\n");
        return 1;
    }
    if (std::string(argv[1]) != "cpu" || atoi(argv[4]) != 1) {
        fprintf(stderr, "ilogs_build2: only \"cpu\" and MODE 1\n");
        return 1;
    }
    g_textref = argc == 7 && atoi(argv[6]) == 1;
    int threads = atoi(argv[2]);
    u64 S = strtoull(argv[3], nullptr, 10);
    std::vector<Job> jobs;
    std::ifstream in(argv[5]);
    for (std::string line; std::getline(in, line);) {
        std::istringstream ss(line);
        Job j;
        if (!(ss >> j.out))
            continue;
        for (std::string p; ss >> p;)
            j.pre.push_back(p);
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
            if (g_textref)
                write_early(*st, S, threads);
            double t1 = now();
            sa_stage(*st, S, threads);
            st->t_read = t1 - t0;
            st->t_bwt = now() - t1;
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
            if (!ready)
                break;
            st = ready;
            ready = nullptr;
            cv.notify_all();
        }
        printf("shard %s text_bytes %llu docs %llu\n", st->job.out.c_str(), (unsigned long long)st->n,
               (unsigned long long)st->ndocs);
        printf("[step] read chunks: %.3f s\n[step] suffix array + BWT + samples (cpu): %.3f s\n", st->t_read,
               st->t_bwt);
        finish_stage(*st, S, threads);
        fflush(stdout);
        delete st;
    }
    producer.join();
    total.step("total");
    return 0;
}
