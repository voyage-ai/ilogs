// ilogs_build2 cpu THREADS S 1 PLAN [TEXTREF]
// Builds the text index of the segments listed in PLAN (one line per segment: OUT_DIR PREFIX...): the suffix array of
// the text (phrases.hpp: only its distinct phrases are sorted; suffixes.hpp, in pieces that are merged, for a text with
// too many or too long phrases; libsais at once for a tiny one), from it the BWT in runs with
// the marks of the rows whose text position k * S is stored (wt.bin), these positions (samp.bin) and the starts of the
// events (doff.bin, moff.bin). With ILOGS_DA_DIR also what other files need of the order of the suffixes: rows.bin, and
// the frequent strings for ilogs_starts and ilogs_heavy, as lists in that directory (use one in memory, such as
// /dev/shm); then "[rows] OUT_DIR" is printed. TEXTREF=1: write parts.txt (the prepare parts hold text and metadata)
// instead of copying them to text.bin / meta.bin. Prints "[step] name: seconds", "shard ... text_bytes N" and, when
// the text index is written, "[index] OUT_DIR". The first and fourth argument are fixed (earlier versions had choices).
// With TEXTREF the files that need no sorting (parts.txt, doff.bin, moff.bin and a first hdr.bin) are written as soon
// as the text is read, and "[early] OUT_DIR" is printed: from then on the builders that read only the events can run
// (ILOGS_TEXT_ONLY), while the suffixes are sorted.
#include "builders.hpp"
#include "libsais64.h"
#include "phrases.hpp"
#include "prefixes.hpp"
#include "rows_table.hpp"
#include "suffixes.hpp"
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>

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

// the stored positions, found in parts of the rows, and the marks of these rows
static void stored_places(Stage1& st, std::vector<std::vector<uint32_t>>& part, int threads) {
    line_counts(st.MK, st.nl, threads);
    const u64 nb = part.size();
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

// Which rows have a stored position (a multiple of S), and these positions, from the places of the rows in the text:
// places(a, left, m, o) writes those of rows [a - left, a + m) to o - left ..
template <class F> static void stored_positions(Stage1& st, const F& places, u64 S, int threads) {
    constexpr u64 BLOCK = Suffixes::BLOCK;
    const u64 n = st.n, nb = (n + BLOCK - 1) / BLOCK;
    if ((n - 1) / S >> 32)
        throw std::runtime_error("over 2^32 stored positions");
    st.nl = n / LB + 1;
    st.MK = (Line*)big_alloc(st.nl * sizeof(Line));
    std::vector<std::vector<uint32_t>> part(nb);
#pragma omp parallel num_threads(threads)
    {
        std::vector<u64> o(BLOCK, 0);
#pragma omp for schedule(dynamic, 1)
        for (u64 b = 0; b < nb; b++) {
            const u64 a = b * BLOCK, m = std::min(n - a, BLOCK);
            places(a, 0, m, o.data());
            Line* const mk = st.MK + b * (BLOCK / LB);
            for (u64 i = 0; i < m; i++)
                if (o[i] % S == 0) {
                    mk[i / LB].w[(i % LB) >> 6] |= 1ULL << (i % LB & 63);
                    part[b].push_back((uint32_t)(o[i] / S));
                }
        }
    }
    stored_places(st, part, threads);
}

// The event that a place in the text belongs to: one look at 16 bytes per 1024 bytes of text, and only where more than
// 6 events start among these a search
struct EventAt {
    struct Cell {
        uint32_t before;    // events that start before these bytes
        uint16_t start[6];  // where events start in them, in order; 0xFFFF: no more
    };
    static_assert(sizeof(Cell) == 16);
    const u64* D;
    std::vector<Cell> cells;
    EventAt(const u64* D, u64 nd, u64 n, int threads) : D(D), cells((n >> 10) + 2) {
#pragma omp parallel for schedule(static) num_threads(threads)
        for (u64 b = 0; b < cells.size(); b++) {
            Cell& c = cells[b];
            u64 d = std::lower_bound(D, D + nd, b << 10) - D;
            c.before = (uint32_t)d;
            for (int i = 0; i < 6; i++)
                c.start[i] = d + i < nd && D[d + i] >> 10 == b ? D[d + i] & 1023 : 0xFFFF;
            if (d + 6 < nd && D[d + 6] >> 10 == b)
                c.start[0] = 0xFFFE;  // too many
        }
    }
    void fetch(u64 p) const { __builtin_prefetch(&cells[p >> 10]); }
    uint32_t operator()(u64 p) const {
        const u64 b = p >> 10;
        const Cell& c = cells[b];
        if (__builtin_expect(c.start[0] == 0xFFFE, 0))
            return (uint32_t)(std::upper_bound(D + c.before, D + cells[b + 1].before, p) - D) - 1;
        const __m128i x = _mm_loadu_si128((const __m128i*)&c);
        // the first two numbers are `before`; no start is above the place, as unsigned numbers
        const __mmask8 m = _mm_cmple_epu16_mask(x, _mm_set1_epi16((short)(p & 1023))) & 0xFC;
        return c.before + __builtin_popcount(m) - 1;
    }
};

// rows.bin has all events: the other builders can go on
static void leave_rows(const Stage1& st, RowsBuilder& rows, int threads) {
    Timer tm;
    rows.write(st.job.out, threads);
    tm.step("rows.bin checked, written");
    printf("[rows] %s\n", st.job.out.c_str());
    fflush(stdout);
}

// What the other builders need of the order of the suffixes, once the index is written, in one pass over the rows: the
// event of every row (rows.bin) and the frequent strings of the text (prefixes.hpp; in memory, ILOGS_DA_DIR)
template <class F> static void read_rows(Stage1& st, const F& places, int threads) {
    constexpr u64 BLOCK = Suffixes::BLOCK;
    static_assert(BLOCK == RowsBuilder::BLOCK);
    const u64 n = st.n, nb = (n + BLOCK - 1) / BLOCK;
    Timer tm;
    Shard s;
    s.open(st.job.out, false);
    RowsBuilder rows(s);
    rows.prepare();
    tm.step("pieces of the rows");
    const EventAt event(st.D, st.ndocs, n, threads);
    Prefixes strings(st.T, n, nb, threads);
#pragma omp parallel num_threads(threads)
    {
        std::vector<u64> buffer(Prefixes::LEFT + BLOCK + Prefixes::RIGHT + 32, 0);
        u64* const o = buffer.data() + Prefixes::LEFT;
        std::vector<uint32_t> docs(BLOCK);
#pragma omp for schedule(dynamic, 1)
        for (u64 b = 0; b < nb; b++) {
            const u64 a = b * BLOCK, m = std::min(n - a, BLOCK);
            places(a, std::min(a, Prefixes::LEFT), std::min(n - a, m + Prefixes::RIGHT), o);
            for (u64 i = 0; i < m; i++) {
                event.fetch(o[i + 24]);
                docs[i] = event(std::min<u64>(o[i], n - 2));
            }
            rows.events(a, m, docs.data());
            strings.read(b, a, m, o, omp_get_thread_num());
        }
    }
    strings.join();
    strings.leave(st.job.out, threads);
    tm.step("events of the rows, frequent strings");
    leave_rows(st, rows, threads);
}

static bool g_textref = false;

// readers never see half of it
static void write_header(const std::string& dir, const Header& h) {
    const std::string f = dir + "/hdr.bin";
    FILE* g = fopen((f + ".tmp").c_str(), "wb");
    if (!g || fwrite(&h, sizeof(h), 1, g) != 1 || fclose(g) || rename((f + ".tmp").c_str(), f.c_str()))
        throw std::runtime_error("write " + f);
}

// what write_index writes about the events themselves, already now; the header lacks only what the sorting gives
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

static void write_index(Stage1& st, u64 S, int threads);

// the files, from the BWT and the places of the rows
template <class F> static void after_sort(Stage1& st, const F& places, u64 S, int threads) {
    Timer tm;
    stored_positions(st, places, S, threads);
    tm.step("stored positions");
    write_index(st, S, threads);
    tm.step("BWT in runs, written");
    printf("[index] %s\n", st.job.out.c_str());
    fflush(stdout);
    if (getenv("ILOGS_DA_DIR"))
        read_rows(st, places, threads);
}

// Events of rows that come in stretches of any length, to RowsBuilder::events, which takes whole blocks: what a thread
// has of a block that it does not have whole is put together here
struct BlockEvents {
    static constexpr u64 BLOCK = RowsBuilder::BLOCK;
    struct Open {
        std::vector<uint32_t> d;
        u64 have = 0;
    };
    RowsBuilder& rows;
    const u64 n;
    std::mutex mu;
    std::map<u64, std::shared_ptr<Open>> open;
    BlockEvents(RowsBuilder& rows, u64 n) : rows(rows), n(n) {}

    struct Writer {
        BlockEvents& to;
        u64 row, from;  // the next row; the first one of its block that is in d
        std::vector<uint32_t> d;
        Writer(BlockEvents& to, u64 row) : to(to), row(row), from(row), d(BLOCK) {}
        void add(const uint32_t* e, u64 k) {
            while (k) {
                const u64 m = std::min(k, BLOCK - row % BLOCK);
                memcpy(d.data() + row % BLOCK, e, m * 4);
                e += m;
                k -= m;
                row += m;
                if (row % BLOCK == 0)
                    flush();
            }
        }
        void flush() {
            if (row == from)
                return;
            const u64 b = from / BLOCK, size = std::min(BLOCK, to.n - b * BLOCK), have = row - from;
            if (have == size)
                to.rows.events(b * BLOCK, size, d.data());
            else {
                std::shared_ptr<Open> x;
                {
                    std::lock_guard<std::mutex> l(to.mu);
                    auto& o = to.open[b];
                    if (!o) {
                        o = std::make_shared<Open>();
                        o->d.resize(size);
                    }
                    x = o;
                }
                memcpy(x->d.data() + from % BLOCK, d.data() + from % BLOCK, have * 4);
                bool whole;
                {
                    std::lock_guard<std::mutex> l(to.mu);
                    whole = (x->have += have) == size;
                    if (whole)
                        to.open.erase(b);
                }
                if (whole)
                    to.rows.events(b * BLOCK, size, x->d.data());
            }
            from = row;
        }
    };
};

// All files from the order that phrases.hpp gives. The text goes as soon as the rows were gone through once
static void from_phrases(Stage1& st, Phrases& ph, u64 S, int threads) {
    const u64 n = st.n;
    const bool more = getenv("ILOGS_DA_DIR");
    Timer tm;
    st.nl = n / LB + 1;
    st.MK = (Line*)big_alloc(st.nl * sizeof(Line));
    st.B = big_alloc(n);
    std::vector<std::vector<uint32_t>> part(ph.steps());
    {
        Prefixes strings(st.T, n, ph.steps(), threads);
        ph.walk(more, [&](u64 g, u64 s, u64 row, Phrases::Mixed& room) {
            std::vector<uint32_t> to;  // (not in `part` itself: threads would write to the same lines of memory)
            ph.read(g, s, row, st.B, S, more ? &strings : nullptr, room, omp_get_thread_num(), [&](u64 r, u64 p) {
                // (two steps may share a word)
                __atomic_fetch_or(&st.MK[r / LB].w[(r % LB) >> 6], 1ULL << (r % LB & 63), __ATOMIC_RELAXED);
                to.push_back((uint32_t)(p / S));
            });
            part[s] = std::move(to);
        });
        if (more) {
            strings.join();
            strings.leave(st.job.out, threads);
        }
    }
    stored_places(st, part, threads);
    tm.step("BWT, stored positions, frequent strings");
    if (g_textref) {
        big_drop(st.T, n + PAD);
        st.T = nullptr;
    }
    write_index(st, S, threads);
    tm.step("BWT in runs, written");
    printf("[index] %s\n", st.job.out.c_str());
    fflush(stdout);
    if (!more)
        return;
    Shard s;
    s.open(st.job.out, false);
    RowsBuilder rows(s);
    rows.prepare();
    tm.step("pieces of the rows");
    BlockEvents blocks(rows, n);
    constexpr u64 MANY = 32;  // steps at a time: some blocks
#pragma omp parallel num_threads(threads)
    {
        Phrases::Mixed room;
#pragma omp for schedule(dynamic, 1)
        for (u64 a = 0; a < ph.steps(); a += MANY) {
            BlockEvents::Writer to(blocks, ph.first_row[a]);
            for (u64 x = a; x < std::min(ph.steps(), a + MANY); x++)
                ph.events(x, room, [&](const uint32_t* e, u64 k) { to.add(e, k); });
            to.flush();
        }
    }
    if (!blocks.open.empty())
        throw std::runtime_error("rows: events lost");
    tm.step("events of the rows");
    ph.drop_rows();
    leave_rows(st, rows, threads);
}

static void sa_stage(Stage1& st, u64 S, int threads) {
    // a piece per thread, of 64 MB to 1.9 GB
    const u64 n = st.n, want = std::max<u64>(std::min<u64>(threads, n >> 26), n / 1900000000 + 1),
              pieces = option("ILOGS_PIECES", std::min<u64>(want, 250));
    if (!(S & (S - 1)) && (n - 1) / S >> 32 == 0) {
        Phrases ph(st.T, n, threads);
        if (ph.sort())
            return from_phrases(st, ph, S, threads);
    }
    if (pieces > 1 && Suffixes::fits(st.T, n, st.D, st.ndocs, threads)) {
        Suffixes s(st.T, n, st.D, st.ndocs, threads);
        if (s.sort(pieces)) {
            std::swap(st.B, s.bwt);
            after_sort(st, [&](u64 a, u64 left, u64 m, u64* o) { s.places(a, left, m, o); }, S, threads);
            return s.release();
        }
    }
    const auto from_array = [&](const auto* SA) {
        st.B = big_alloc(n);
#pragma omp parallel for schedule(static) num_threads(threads)
        for (u64 i = 0; i < n; i++)
            st.B[i] = st.T[SA[i] ? SA[i] - 1 : n - 1];
        after_sort(
            st, [&](u64 a, u64 left, u64 m, u64* o) { std::copy(SA + a - left, SA + a + m, o - left); }, S, threads);
        big_drop((void*)SA, n * sizeof *SA);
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

// The BWT with its marks, the stored positions and the header, which goes last; without TEXTREF the text, the metadata
// and where they start too (else write_early named them). The memory of the BWT is given back
static void write_index(Stage1& st, u64 S, int threads) {
    const u64 n = st.n;
    const std::string& o = st.job.out;
    mkdir(o.c_str(), 0755);
    Header* hp = new Header();
    Header& h = *hp;
    h.n = n;
    h.ndocs = st.ndocs;
    // symbol counts, and runs of equal symbols: n / runs is what a run-length index could gain from repetition
    std::vector<u64> freq(256, 0);
    u64 runs = 1;
#pragma omp parallel num_threads(threads) reduction(+ : runs)
    {
        u64 f[256] = {};
#pragma omp for schedule(static) nowait
        for (u64 i = 0; i < n; i++) {
            f[st.B[i]]++;
            runs += i && st.B[i] != st.B[i - 1];
        }
#pragma omp critical
        for (int c = 0; c < 256; c++)
            freq[c] += f[c];
    }
    printf("[stat] bwt_runs %llu n %llu\n", (unsigned long long)runs, (unsigned long long)n);
    for (int c = 0; c < 256; c++)
        h.C[c + 1] = h.C[c] + freq[c];
    h.samp_mode = 1;
    h.rl_marks = 1;
    if (!g_textref) {
        pwrite_all(o + "/text.bin", st.T, n, threads);
        pwrite_all(o + "/meta.bin", st.Mt, st.msz, threads);
        pwrite_all(o + "/doff.bin", st.D, st.ndocs * 8, threads);
        pwrite_all(o + "/moff.bin", st.Mo, (st.ndocs + 1) * 8, threads);
    }
    big_drop(st.Mt, st.msz);
    st.Mt = nullptr;
    u64 bytes = 0;
    u8* L = build_rl(st.B, n, freq.data(), h, threads, bytes, st.MK);
    big_drop(st.B, n);
    big_drop(st.MK, st.nl * sizeof(Line));
    h.s = h.samp_unit = S;
    h.sb = 1;
    while ((1ULL << (8 * h.sb)) <= n / S)
        h.sb++;
    std::vector<u8> sp(st.nsp * h.sb + 8);
    for (u64 c = 0; c < st.nsp; c++)
        memcpy(&sp[c * h.sb], &st.SP[c], h.sb);
    big_drop(st.SP, st.nsp * 4);
    pwrite_all(o + "/wt.bin", L, bytes, threads);
    pwrite_all(o + "/samp.bin", sp.data(), st.nsp * h.sb, threads);
    big_drop(L, bytes);
    write_header(o, h);
    delete hp;
}

int main(int argc, char** argv) {
    if (argc < 6 || argc > 7) {
        fprintf(stderr, "usage: ilogs_build2 cpu THREADS S 1 PLAN [TEXTREF]\n");
        return 1;
    }
    if (std::string(argv[1]) != "cpu" || atoi(argv[4]) != 1) {
        fprintf(stderr, "ilogs_build2: only \"cpu\" and MODE 1\n");
        return 1;
    }
    g_textref = argc > 6 && atoi(argv[6]) == 1;
    int threads = atoi(argv[2]);
    u64 S = strtoull(argv[3], nullptr, 10);
    // the index is opened here before its other files are there
    setenv("ILOGS_NOROWS", "1", 1);
    setenv("ILOGS_NOSTARTS", "1", 1);
    omp_set_num_threads(threads);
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
    for (auto& j : jobs) {
        Stage1 st;
        st.job = j;
        Timer tm;
        read_chunks(st, std::max(1, threads / 4));
        if (g_textref)
            write_early(st, S, threads);
        tm.step("read chunks");
        printf("shard %s text_bytes %llu docs %llu\n", j.out.c_str(), (unsigned long long)st.n,
               (unsigned long long)st.ndocs);
        sa_stage(st, S, threads);
        tm.step("suffix array and what follows from it");
        big_drop(st.T, st.n + PAD);
        big_drop(st.D, st.ndocs * 8);
        big_drop(st.Mo, (st.ndocs + 1) * 8);
    }
    total.step("total");
    return 0;
}
