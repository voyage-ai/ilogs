// ilogs_build2 cpu THREADS S 1 PLAN [TEXTREF [LAST]]
// Builds the text index of the segments listed in PLAN (one line per segment: OUT_DIR PREFIX...): the suffix array of
// the text (suffixes.hpp: in pieces that are merged; a small text with libsais at once), from it the BWT in runs with
// the marks of the rows whose text position k * S is stored (wt.bin), these positions (samp.bin) and the starts of the
// events (doff.bin, moff.bin). LAST: these files have only every LAST-th position; those with the positions
// k * S, which the other builders read (ILOGS_DENSE), go to a folder in ILOGS_DA_DIR. TEXTREF=1: write parts.txt (the
// prepare parts hold text and metadata) instead of copying them to text.bin / meta.bin. Two stages overlap: segment i+1
// is read and sorted while segment i gets its files. Prints "[step] name: seconds" (per segment) and "shard ...
// text_bytes N" lines. The first and fourth argument are fixed (earlier versions had choices). With TEXTREF the files
// that need no sorting (parts.txt, doff.bin, moff.bin and a first hdr.bin) are written as soon as the text is read, and
// "[early] OUT_DIR" is printed: from then on the builders that read only the events can run (ILOGS_TEXT_ONLY), while
// the suffixes are sorted.
#include "builders.hpp"
#include "libsais64.h"
#include "prefixes.hpp"
#include "suffixes.hpp"
#include <condition_variable>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>

using namespace ilogs_search;

constexpr u64 PAD = 128;  // bytes after the text that can be read

struct Job {
    std::string out;
    std::vector<std::string> pre;
};

struct Stage1 {
    Job job;
    u64 n = 0, ndocs = 0, msz = 0;
    u8* T = nullptr;  // text
    u8* B = nullptr;  // BWT (our cyclic convention)
    u64* D = nullptr;
    u8* Mt = nullptr;
    u64* Mo = nullptr;
    std::vector<u64> tb, mb;  // text / meta base offset of each part
    uint32_t* SP = nullptr;   // the stored positions, divided by S
    u64 nsp = 0;
    Line* MK = nullptr;
    u64 nl = 0;  // which rows have a stored position
    double t_read = 0, t_bwt = 0;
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
    st.T = big_alloc(st.n + PAD);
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

// ILOGS_DA_DIR: the document of every row (u32), known here from the suffix array, for ilogs_heavy (events per node): a
// file in that directory (use one in memory, such as /dev/shm), named after the index directory; ilogs_heavy removes it
static uint32_t* docs_file(const Stage1& st) {
    const char* dd = getenv("ILOGS_DA_DIR");
    if (!dd || st.ndocs >> 32)
        return nullptr;
    mkdir(st.job.out.c_str(), 0755);  // the name is made from the real path
    const std::string fn = da_name(dd, st.job.out);
    const int fd = open(fn.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    void* o = fd < 0 || ftruncate(fd, st.n * 4) ? MAP_FAILED
                                                : mmap(nullptr, st.n * 4, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (fd >= 0)
        close(fd);
    if (o == MAP_FAILED) {
        fprintf(stderr, "cannot write %s\n", fn.c_str());
        unlink(fn.c_str());
        return nullptr;
    }
    return (uint32_t*)o;
}

// Which rows have a stored position, these positions, and the document of every row, from the places of the rows in the
// text: places(a, left, m, o) writes those of rows [a - left, a + m) to o - left ... Also what the frequent strings of
// the text are (prefixes.hpp)
template <class F> static void from_places(Stage1& st, F places, u64 S, int threads) {
    constexpr u64 BLOCK = Suffixes::BLOCK, NEAR = 13;
    const u64 n = st.n, nb = (n + BLOCK - 1) / BLOCK;
    if ((n - 1) / S >> 32)
        throw std::runtime_error("over 2^32 stored positions");
    st.nl = n / LB + 1;
    st.MK = (Line*)big_alloc(st.nl * sizeof(Line));
    std::vector<uint32_t> B((n >> NEAR) + 2);  // first document that starts after byte b << NEAR
#pragma omp parallel for schedule(static) num_threads(threads)
    for (u64 b = 0; b < B.size(); b++)
        B[b] = (uint32_t)(std::upper_bound(st.D, st.D + st.ndocs, b << NEAR) - st.D);
    uint32_t* docs = docs_file(st);
    std::vector<std::vector<uint32_t>> part(nb);
    Prefixes strings(st.T, n, nb, threads);
#pragma omp parallel num_threads(threads)
    {
        std::vector<u64> buffer(Prefixes::LEFT + BLOCK + Prefixes::RIGHT + 32, 0);
        u64* const o = buffer.data() + Prefixes::LEFT;
#pragma omp for schedule(dynamic, 1)
        for (u64 b = 0; b < nb; b++) {
            const u64 a = b * BLOCK, m = std::min(n - a, BLOCK);
            places(a, std::min(a, Prefixes::LEFT), std::min(n - a, m + Prefixes::RIGHT), o);
            Line* const mk = st.MK + b * (BLOCK / LB);
            part[b].reserve(BLOCK / S * 2);
            for (u64 i = 0; i < m; i++)
                if (o[i] % S == 0) {
                    mk[i / LB].w[(i % LB) >> 6] |= 1ULL << (i % LB & 63);
                    part[b].push_back((uint32_t)(o[i] / S));
                }
            if (docs)
                for (u64 i = 0; i < m; i++) {
                    __builtin_prefetch(&B[o[i + 24] >> NEAR]);
                    __builtin_prefetch(st.D + B[o[i + 12] >> NEAR]);
                    const u64 p = std::min<u64>(o[i], n - 2), x = p >> NEAR;
                    docs[a + i] = (uint32_t)(std::upper_bound(st.D + B[x], st.D + B[x + 1], p) - st.D) - 1;
                }
            if (docs)
                strings.read(b, a, m, o, omp_get_thread_num());
        }
    }
    if (docs) {
        munmap(docs, n * 4);
        strings.join();
        strings.leave(st.job.out, threads);
        printf("[rows] %s\n", st.job.out.c_str());
        fflush(stdout);
    }
    line_counts(st.MK, st.nl, threads);
    std::vector<u64> at(nb + 1, 0);
    for (u64 b = 0; b < nb; b++)
        at[b + 1] = at[b] + part[b].size();
    st.nsp = at[nb];
    st.SP = (uint32_t*)big_alloc(st.nsp * 4);
#pragma omp parallel for schedule(static) num_threads(threads)
    for (u64 b = 0; b < nb; b++) {
        std::copy(part[b].begin(), part[b].end(), st.SP + at[b]);
        std::vector<uint32_t>().swap(part[b]);
    }
}

static bool g_textref = false;

// readers never see half of it
static void write_header(const std::string& dir, const Header& h) {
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
    big_drop(st.T, st.n + PAD);
    big_drop(st.Mt, st.msz);
    st.T = st.Mt = nullptr;
}

static void sa_stage(Stage1& st, u64 S, int threads) {
    // a piece per thread, of 64 MB to 1.9 GB
    const u64 n = st.n, want = std::max<u64>(std::min<u64>(threads, n >> 26), n / 1900000000 + 1),
              pieces = option("ILOGS_PIECES", std::min<u64>(want, 250));
    if (pieces > 1 && Suffixes::fits(st.T, n, st.D, st.ndocs, threads)) {
        Suffixes s(st.T, n, st.D, st.ndocs, threads);
        if (s.sort(pieces)) {
            std::swap(st.B, s.bwt);
            Timer tm;
            from_places(st, [&](u64 a, u64 left, u64 m, u64* o) { s.places(a, left, m, o); }, S, threads);
            tm.step("events of the rows, stored positions");
            s.release();
            return free_text(st);
        }
    }
    const auto from_array = [&](const auto* SA) {
        st.B = big_alloc(n);
#pragma omp parallel for schedule(static) num_threads(threads)
        for (u64 i = 0; i < n; i++)
            st.B[i] = st.T[SA[i] ? SA[i] - 1 : n - 1];
        from_places(
            st, [&](u64 a, u64 left, u64 m, u64* o) { std::copy(SA + a - left, SA + a + m, o - left); }, S, threads);
        big_drop((void*)SA, n * sizeof *SA);
        free_text(st);
    };
    if (n < (1ULL << 31) - 16) {
        int32_t* SA = (int32_t*)big_alloc(n * 4);
        if (libsais_omp(st.T, SA, (int32_t)n, 0, nullptr, threads) != 0)
            abort();
        from_array(SA);
    } else {
        int64_t* SA = (int64_t*)big_alloc(n * 8);
        if (libsais64_omp(st.T, SA, (int64_t)n, 0, nullptr, threads) != 0)
            abort();
        from_array(SA);
    }
}

// every k-th of the stored positions only: marks and positions
static void thin(Stage1& st, u64 k, int threads) {
    const u64 C = (st.nl + 1023) / 1024;
    std::vector<std::vector<uint32_t>> part(C);
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads)
    for (u64 c = 0; c < C; c++)
        for (u64 j = c * 1024; j < std::min(st.nl, (c + 1) * 1024); j++) {
            Line& l = st.MK[j];
            u64 at = l.cnt;
            for (u64& w : l.w)
                for (u64 m = w; m; m &= m - 1, at++)
                    if (st.SP[at] % k)
                        w &= ~(m & -m);
                    else
                        part[c].push_back((uint32_t)(st.SP[at] / k));
        }
    line_counts(st.MK, st.nl, threads);
    big_drop(st.SP, st.nsp * 4);
    st.nsp = 0;
    for (auto& x : part)
        st.nsp += x.size();
    uint32_t* o = st.SP = (uint32_t*)big_alloc(st.nsp * 4);
    for (auto& x : part)
        o = std::copy(x.begin(), x.end(), o);
}

// the BWT with its marks, the stored positions and the header, to the folder o; the header last
static void write_index(const Stage1& st, const u64* freq, Header h, u64 S, const std::string& o, int threads) {
    mkdir(o.c_str(), 0755);
    u64 bytes = 0;
    u8* L = build_rl(st.B, st.n, freq, h, threads, bytes, st.MK);
    h.s = h.samp_unit = S;
    h.sb = 1;
    while ((1ULL << (8 * h.sb)) <= st.n / S)
        h.sb++;
    u8* sp = big_alloc(st.nsp * h.sb + 8);
#pragma omp parallel for schedule(static) num_threads(threads)
    for (u64 c = 0; c < st.nsp; c++)
        memcpy(sp + c * h.sb, &st.SP[c], h.sb);
    pwrite_all(o + "/wt.bin", L, bytes, threads);
    pwrite_all(o + "/samp.bin", sp, st.nsp * h.sb, threads);
    big_drop(sp, st.nsp * h.sb + 8);
    big_drop(L, bytes);
    write_header(o, h);
}

static u64 g_last = 0;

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
    h.samp_mode = 1;
    h.rl_marks = 1;
    const std::string& o = st.job.out;
    if (!g_textref) {  // else text and metadata stay in the prepare parts: write_early named them (absolute paths)
        pwrite_all(o + "/text.bin", st.T, n, threads);
        pwrite_all(o + "/meta.bin", st.Mt, st.msz, threads);
        pwrite_all(o + "/doff.bin", st.D, st.ndocs * 8, threads);
        pwrite_all(o + "/moff.bin", st.Mo, (st.ndocs + 1) * 8, threads);
    }
    if (g_last) {
        write_index(st, freq.data(), h, S, da_name(getenv("ILOGS_DA_DIR"), o) + ".index", threads);
        tm.step("BWT in runs, written");
        printf("[index] %s\n", o.c_str());
        fflush(stdout);
        thin(st, g_last / S, threads);
        write_index(st, freq.data(), h, g_last, o, threads);
    } else
        write_index(st, freq.data(), h, S, o, threads);
    tm.step("BWT in runs, written, with the places that stay");
    big_drop(st.B, n);
    big_drop(st.SP, st.nsp * 4);
    big_drop(st.MK, st.nl * sizeof(Line));
    big_drop(st.T, n + PAD);
    big_drop(st.D, st.ndocs * 8);
    big_drop(st.Mt, st.msz);
    big_drop(st.Mo, (st.ndocs + 1) * 8);
    delete hp;
}

int main(int argc, char** argv) {
    if (argc < 6 || argc > 8) {
        fprintf(stderr, "usage: ilogs_build2 cpu THREADS S 1 PLAN [TEXTREF [LAST]]\n");
        return 1;
    }
    if (std::string(argv[1]) != "cpu" || atoi(argv[4]) != 1) {
        fprintf(stderr, "ilogs_build2: only \"cpu\" and MODE 1\n");
        return 1;
    }
    g_textref = argc > 6 && atoi(argv[6]) == 1;
    int threads = atoi(argv[2]);
    u64 S = strtoull(argv[3], nullptr, 10);
    g_last = argc > 7 ? strtoull(argv[7], nullptr, 10) : 0;
    if (g_last % S || (g_last && !getenv("ILOGS_DA_DIR"))) {
        fprintf(stderr, "ilogs_build2: LAST is a multiple of S and needs ILOGS_DA_DIR\n");
        return 1;
    }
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
