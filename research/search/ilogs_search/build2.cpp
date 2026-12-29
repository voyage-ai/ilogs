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
#include <future>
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
    struct Piece {
        const std::string* part;
        const char* what;
        u8* to;
        u64 at, n;
    };
    std::vector<Piece> all;
    const auto add = [&](size_t k, const char* what, void* to, u64 n) {
        constexpr u64 C = 1 << 24;
        for (u64 a = 0; a < n; a += C)
            all.push_back({&pre[k], what, (u8*)to + a, a, std::min(C, n - a)});
    };
    for (size_t k = 0; k < K; k++) {
        add(k, ".text", st.T + tb[k], tsz[k]);
        add(k, ".doff", st.D + db[k], dn[k] * 8);
        add(k, ".meta", st.Mt + mb[k], msz[k]);
        add(k, ".moff", st.Mo + db[k], dn[k] * 8);
    }
    std::atomic<bool> ok{true};
    by_few(all.size(), 2 * PAGE_THREADS, [&](u64 i) {
        const Piece& x = all[i];
        const int fd = open((*x.part + x.what).c_str(), O_RDONLY);
        get_pages(x.to, x.n);
        for (u64 a = 0; a < x.n;) {
            const ssize_t r = fd < 0 ? -1 : pread(fd, x.to + a, x.n - a, x.at + a);
            if (r <= 0) {
                ok = false;
                break;
            }
            a += r;
        }
        close(fd);
    });
    if (!ok)
        throw std::runtime_error("cannot read the parts");
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (size_t k = 0; k < K; k++)
        for (u64 j = 0; j < dn[k]; j++) {
            st.D[db[k] + j] += tb[k];
            st.Mo[db[k] + j] += mb[k];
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
    st.SP = (uint32_t*)all_pages(big_alloc(st.nsp * 4), st.nsp * 4);
#pragma omp parallel for schedule(static) num_threads(threads)
    for (u64 b = 0; b < nb; b++) {
        std::copy(part[b].begin(), part[b].end(), st.SP + at[b]);
        std::vector<uint32_t>().swap(part[b]);
    }
}

// The rows in order, as many threads have them: for each its byte of the BWT, its event, and whether it may need an own
// entry in rows.bin. They come in stretches of any length and go to the BWT in runs and to KeptEvents in blocks; what a
// thread has of a block that it does not have whole is put together here
struct RowBlocks {
    static constexpr u64 BLOCK = RSB;
    static_assert(BLOCK == KeptEvents::BLOCK);
    struct Rows {
        u8 bwt_room[64 + BLOCK + 64];
        u32 event[BLOCK + 16];
        u64 few[BLOCK / 64 + 8];  // a bit for every row whose event is kept
        u8* bwt() { return bwt_room + 64; }
    };
    struct Open {
        std::unique_ptr<Rows> r;
        u64 have = 0;
    };
    const u64 n;
    const Line* const marks;
    RunLengths runs;
    KeptEvents kept;
    const RowOptions opt;
    std::mutex mu;
    std::map<u64, std::shared_ptr<Open>> open;
    std::vector<std::unique_ptr<Rows>> spare;
    RowBlocks(u64 n, u64 events, const Line* marks) : n(n), marks(marks), runs(n), kept(n, events) {}

    struct Thread {
        std::unique_ptr<Rows> r{new Rows()};
        RunLengths::Room room;
        Memory::Part mem;
        explicit Thread(RowBlocks& to) : room(to.runs), mem(to.kept.memory) {}
    };
    void whole(u64 b, u64 m, Rows& r, Thread& t) {
        runs.block(b, r.bwt(), m, marks, opt.short_run, r.few, t.room);
        kept.add(b, m, r.event, r.few, t.mem);
        memset(r.few, 0, sizeof r.few);
    }
    // The rows from `row` on, one after the other. All marks of the rows are set before they are put
    struct Writer {
        RowBlocks& to;
        Thread& t;
        Rows* r;
        u64 row, from;  // the next row; the first one of its block that is in r
        Writer(RowBlocks& to, Thread& t, u64 row) : to(to), t(t), r(t.r.get()), row(row), from(row) {}
        Writer(Writer&& x) : to(x.to), t(x.t), r(x.r), row(x.row), from(x.from) { x.from = x.row; }
        ~Writer() { flush(); }
        // f(bytes, events, how many are before, how many) fills in k rows; few: their events are kept
        template <class F> void put(u64 k, bool few, F f) {
            for (u64 i = 0; i < k;) {
                const u64 o = row % BLOCK, m = std::min(k - i, BLOCK - o);
                f(r->bwt() + o, r->event + o, i, m);
                if (few)
                    for (u64 a = o; a < o + m;) {
                        const u64 z = std::min(o + m, (a | 63) + 1);
                        r->few[a >> 6] |= (z - a == 64 ? ~0ULL : (1ULL << (z - a)) - 1) << (a & 63);
                        a = z;
                    }
                i += m;
                row += m;
                if (row % BLOCK == 0)
                    flush();
            }
        }
        void flush() {
            if (row == from)
                return;
            const u64 b = from / BLOCK, size = std::min(BLOCK, to.n - b * BLOCK), have = row - from, o = from % BLOCK;
            from = row;
            if (have == size)
                return to.whole(b, size, *r, t);
            std::shared_ptr<Open> x;
            {
                std::lock_guard<std::mutex> l(to.mu);
                auto& y = to.open[b];
                if (!y) {
                    y = std::make_shared<Open>();
                    if (to.spare.empty())
                        y->r.reset(new Rows());
                    else {
                        y->r = std::move(to.spare.back());
                        to.spare.pop_back();
                    }
                }
                x = y;
            }
            memcpy(x->r->bwt() + o, r->bwt() + o, have);
            memcpy(x->r->event + o, r->event + o, have * 4);
            for (u64 w = o >> 6; w <= (o + have - 1) >> 6; w++)
                __atomic_fetch_or(&x->r->few[w], std::exchange(r->few[w], 0), __ATOMIC_RELAXED);
            bool all;
            {
                std::lock_guard<std::mutex> l(to.mu);
                all = (x->have += have) == size;
                if (all)
                    to.open.erase(b);
            }
            if (all) {
                to.whole(b, size, *x->r, t);
                std::lock_guard<std::mutex> l(to.mu);
                to.spare.push_back(std::move(x->r));
            }
        }
    };
    void end() {
        if (!open.empty())
            throw std::runtime_error("rows lost");
        if (n % BLOCK == 0) {  // the BWT in runs has a block after the last row
            Thread t(*this);
            runs.block(n / BLOCK, t.r->bwt(), 0, marks, 0, t.r->few, t.room);
        }
    }
};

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

static u8* write_index(Stage1& st, RowBlocks& rows, Header& h, u64 S, int threads, u64& bytes,
                       std::future<void>& written);

// What is left to do once all rows were gone through: the files. Lists and the text index are written meanwhile
static void finish(Stage1& st, std::vector<std::vector<uint32_t>>& part, RowBlocks& rows, Prefixes* strings, u64 S,
                   int threads) {
    Timer tm;
    rows.end();
    stored_places(st, part, threads);
    std::future<void> lists, index;
    if (strings) {
        strings->join(threads);
        lists = std::async(std::launch::async, [&st, strings] { strings->leave(st.job.out, 4); });
    }
    if (g_textref) {
        big_drop(st.T, st.n + PAD);
        st.T = nullptr;
    }
    Shard s;  // from memory
    const std::unique_ptr<Header> none(new Header());
    memcpy((void*)&s.h, none.get(), sizeof(Header));  // with zeros between its fields, as it is written to the file
    u64 bytes = 0;
    u8* const L = write_index(st, rows, s.h, S, threads, bytes, index);
    tm.step("BWT in runs");
    if (strings) {
        s.bwt.init(L, s.h.n, s.h.nlines);
        s.bwt.marks = true;
        RowsBuilder b(s, rows.kept);
        b.make();
        tm.step("rows.bin");
        b.write(st.job.out);
        tm.step("rows.bin checked, written");
        lists.get();
        index.get();  // who waits for the rows (ilogs_heavy) opens the text index too
        tm.step("lists and index waited for");
        printf("[rows] %s\n", st.job.out.c_str());
        fflush(stdout);
    } else
        index.get();
    big_drop(L, bytes);
}

static void new_marks(Stage1& st) {
    st.nl = st.n / LB + 1;
    st.MK = (Line*)all_pages(big_alloc(st.nl * sizeof(Line)), st.nl * sizeof(Line));
}
static void mark(Stage1& st, u64 row) {  // (two threads may share a word)
    __atomic_fetch_or(&st.MK[row / LB].w[(row % LB) >> 6], 1ULL << (row % LB & 63), __ATOMIC_RELAXED);
}

// All files from the places of the rows in the text: places(a, left, m, o) writes those of rows [a - left, a + m) to
// o - left .., a a multiple of BLOCK
template <class F> static void from_places(Stage1& st, const F& places, u64 S, int threads) {
    constexpr u64 BLOCK = Suffixes::BLOCK;
    const u64 n = st.n, nb = (n + BLOCK - 1) / BLOCK;
    const bool more = getenv("ILOGS_DA_DIR");
    if ((n - 1) / S >> 32)
        throw std::runtime_error("over 2^32 stored positions");
    new_marks(st);
    const EventAt event(st.D, st.ndocs, n, threads);
    std::unique_ptr<Prefixes> strings;
    if (more)
        strings = std::make_unique<Prefixes>(st.T, n, nb, threads);
    RowBlocks rows(n, st.ndocs, st.MK);
    std::vector<std::vector<uint32_t>> part(nb);
#pragma omp parallel num_threads(threads)
    {
        std::vector<u64> buffer(Prefixes::LEFT + BLOCK + Prefixes::RIGHT + 32, 0);
        u64* const o = buffer.data() + Prefixes::LEFT;
        RowBlocks::Thread t(rows);
#pragma omp for schedule(dynamic, 1)
        for (u64 b = 0; b < nb; b++) {
            const u64 a = b * BLOCK, m = std::min(n - a, BLOCK);
            places(a, std::min(a, Prefixes::LEFT), std::min(n - a, m + Prefixes::RIGHT), o);
            for (u64 i = 0; i < m; i++)
                if (o[i] % S == 0) {
                    mark(st, a + i);
                    part[b].push_back((uint32_t)(o[i] / S));
                }
            RowBlocks::Writer to(rows, t, a);
            to.put(m, true, [&](u8* bwt, u32* e, u64 i, u64 k) {
                for (u64 j = 0; j < k; j++) {
                    const u64 p = o[i + j];
                    event.fetch(o[i + j + 24]);
                    __builtin_prefetch(st.T + o[i + j + 24] - 1);
                    bwt[j] = st.T[p ? p - 1 : n - 1];
                    e[j] = event(std::min<u64>(p, n - 2));
                }
            });
            if (more)
                strings->read(b, a, m, o, omp_get_thread_num());
        }
    }
    finish(st, part, rows, strings.get(), S, threads);
}

// All files from the order that phrases.hpp gives
static void from_phrases(Stage1& st, Phrases& ph, u64 S, int threads) {
    const u64 n = st.n;
    const bool more = getenv("ILOGS_DA_DIR");
    Timer tm;
    new_marks(st);
    std::unique_ptr<Prefixes> strings;
    if (more)
        strings = std::make_unique<Prefixes>(st.T, n, 0, threads);
    RowBlocks rows(n, st.ndocs, st.MK);
    typedef std::pair<u64, std::vector<uint32_t>> Places;  // the stored places of some rows, with the first row
    std::vector<std::vector<Places>> of(threads);
    std::vector<std::unique_ptr<RowBlocks::Thread>> room(threads);
    const u32 every = (u32)S - 1;
    ph.walk(strings.get(), [&](u64 first) {
        const int t = omp_get_thread_num();
        if (!room[t])
            room[t] = std::make_unique<RowBlocks::Thread>(rows);
        of[t].push_back({first, {}});
        return [&st, &rows, every, S, stored = &of[t].back().second, to = RowBlocks::Writer(rows, *room[t], first)](
                   u64 row, u64 k, const Phrases::Occurrence* o, int before, u32 l, u64 text) mutable {
            for (u64 j = 0; j < k; j++)
                if (const u64 p = o[j].end() - l; !(p & every)) {
                    mark(st, row + j);
                    stored->push_back((uint32_t)(p / S));
                }
            to.put(k, rows.opt.chosen(__builtin_bswap32((u32)(text >> 32))) || text >> 56 >= 0xFA,
                   [&](u8* bwt, u32* e, u64 i, u64 m) {
                       if (before < 0)
                           for (u64 j = 0; j < m; j++)
                               bwt[j] = o[i + j].before();
                       else
                           memset(bwt, before, m);
                       for (u64 j = 0; j < m; j++)
                           e[j] = o[i + j].event;
                   });
        };
    });
    tm.step("rows");
    std::vector<Places*> all;
    for (auto& x : of)
        for (auto& y : x)
            all.push_back(&y);
    std::sort(all.begin(), all.end(), [](const Places* x, const Places* y) { return x->first < y->first; });
    std::vector<std::vector<uint32_t>> part(all.size());
    for (size_t i = 0; i < all.size(); i++)
        part[i] = std::move(all[i]->second);
    room.clear();
    finish(st, part, rows, strings.get(), S, threads);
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
            from_places(st, [&](u64 a, u64 left, u64 m, u64* o) { s.places(a, left, m, o); }, S, threads);
            return s.release();
        }
    }
    const auto from_array = [&](const auto* SA) {
        from_places(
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

// The BWT with its marks (returned, `bytes` long), the stored positions and the header, which goes last; without
// TEXTREF the text, the metadata and where they start too (else write_early named them). `written` ends when the files
// are
static u8* write_index(Stage1& st, RowBlocks& rows, Header& h, u64 S, int threads, u64& bytes,
                       std::future<void>& written) {
    const u64 n = st.n;
    const std::string& o = st.job.out;
    mkdir(o.c_str(), 0755);
    h.n = n;
    h.ndocs = st.ndocs;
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
    u8* const L = rows.runs.join(h, threads, bytes);
    big_drop(st.MK, st.nl * sizeof(Line));
    h.s = h.samp_unit = S;
    h.sb = 1;
    while ((1ULL << (8 * h.sb)) <= n / S)
        h.sb++;
    written = std::async(std::launch::async, [&st, &h, &o, L, bytes] {
        std::vector<u8> sp(st.nsp * h.sb + 8);
        for (u64 c = 0; c < st.nsp; c++)
            memcpy(&sp[c * h.sb], &st.SP[c], h.sb);
        big_drop(st.SP, st.nsp * 4);
        pwrite_all(o + "/wt.bin", L, bytes, 4);
        pwrite_all(o + "/samp.bin", sp.data(), st.nsp * h.sb, 1);
        write_header(o, h);
        printf("[index] %s\n", o.c_str());
        fflush(stdout);
    });
    return L;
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
        read_chunks(st, threads);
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
