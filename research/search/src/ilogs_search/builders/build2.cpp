// ilogs_build2 cpu THREADS S 1 PLAN [TEXTREF]
// Builds the text index of the segments listed in PLAN (one line per segment: OUT_DIR PREFIX...): the suffix array of
// the text (phrases.hpp: only its distinct phrases are sorted), from it the BWT in runs with
// the marks of the rows whose text position k * S is stored (wt.bin), these positions (samp.bin) and the starts of the
// events (doff.bin, moff.bin). With ILOGS_LISTS also what other files need of the order of the suffixes: rows.bin, and
// the frequent strings for ilogs_heavy, in the files that it names (list_name in prefixes.hpp);
// then "[rows] OUT_DIR" is printed. TEXTREF=1: write parts.txt (the prepare parts hold text and metadata)
// instead of copying them to text.bin / meta.bin. Prints "[step] name: seconds", "shard ... text_bytes N" and, when
// the text index is written, "[index] OUT_DIR". The first and fourth argument are fixed (earlier versions had choices).
// With TEXTREF the files that need no sorting (parts.txt, doff.bin, moff.bin and a first hdr.bin) are written as soon
// as the text is read, and "[early] OUT_DIR" is printed: from then on the builders that read only the events can run
// (ILOGS_TEXT_ONLY), while the suffixes are sorted.
// ILOGS_TEXT (with TEXTREF; see TextPieces): the text goes to these pieces in memory, which the other builders read
// too. ILOGS_TEXT_TAKE=1: the texts of the parts are made empty as soon as they are read.
// ILOGS_TREE=1 (with TEXTREF and ILOGS_LISTS): it also does what ilogs_heavy does, from the lists,
// rows.bin and the BWT that it has in memory while these are written; only the filter for ilogs_typos is left. It needs
// cols.bin of fields.py and waits for it.
#include "builders.hpp"
#include "heavy.hpp"
#include "phrases.hpp"
#include "prefixes.hpp"
#include "rows_table.hpp"
#include <fstream>
#include <future>
#include <map>
#include <malloc.h>
#include <memory>
#include <mutex>
#include <sstream>

using namespace ilogs_search;

constexpr u64 PAD = 128;  // bytes after the text that can be read

static bool g_textref = false;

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
    std::future<void> text;   // with TEXTREF: writes text.bin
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
    st.Mt = g_textref ? nullptr : big_alloc(st.msz);  // else read from the parts, by others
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
        if (st.Mt)
            add(k, ".meta", st.Mt + mb[k], msz[k]);
        add(k, ".moff", st.Mo + db[k], dn[k] * 8);
    }
    std::atomic<bool> ok{true};
    const char* const shared = g_textref ? getenv("ILOGS_TEXT") : nullptr;
    const bool take = shared && getenv("ILOGS_TEXT_TAKE");
    TextPieces pieces;
    if (shared && !pieces.open(shared, st.n - 1, true))
        throw std::runtime_error("cannot write the text to memory");
    const auto is_text = [&](const Piece& x) { return !strcmp(x.what, ".text"); };
    if (shared)  // threads that write to one piece wait for each other: they go through all side by side
        std::stable_sort(all.begin(), all.end(), [&](const Piece& a, const Piece& b) {
            const auto place = [&](const Piece& x) { return is_text(x) ? (x.to - st.T) % TextPieces::SIZE >> 24 : 0; };
            return place(a) < place(b);
        });
    std::vector<std::atomic<u64>> left(K);  // bytes of each text that are not read yet
    for (size_t k = 0; k < K; k++)
        left[k] = tsz[k];
    by_few(all.size(), 2 * PAGE_THREADS, [&](u64 i) {
        const Piece& x = all[i];
        const int fd = open((*x.part + x.what).c_str(), O_RDONLY);
        const bool passed = shared && is_text(x);  // in few bytes at a time, which stay in the cache
        thread_local std::vector<u8> some;
        if (passed)
            some.resize(1 << 18);
        else
            get_pages(x.to, x.n);
        for (u64 a = 0; a < x.n;) {
            const u64 m = passed ? std::min<u64>(some.size(), x.n - a) : x.n - a;
            const ssize_t r = fd < 0 ? -1 : pread(fd, passed ? some.data() : x.to + a, m, x.at + a);
            if (r <= 0 || (passed && !pieces.write(some.data(), r, x.to - st.T + a))) {
                ok = false;
                break;
            }
            a += r;
        }
        close(fd);
        const size_t k = x.part - pre.data();
        if (passed && !(left[k] -= x.n) && take && truncate((pre[k] + ".text").c_str(), 0))
            ok = false;
    });
    if (!ok)
        throw std::runtime_error("cannot read the parts");
    if (shared && st.n > 1) {
        const u64 text = st.n - 1, whole = text / 4096 * 4096;
        pieces.map(st.T, whole);
        if (whole < text && pread(pieces.fd.back(), st.T + whole, text - whole, whole % TextPieces::SIZE) !=
                                (ssize_t)(text - whole))
            throw std::runtime_error("cannot read the text from memory");
    }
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

// readers never see half of it
static void write_header(const std::string& dir, const Header& h) {
    const std::string f = dir + "/hdr.bin";
    FILE* g = fopen((f + ".tmp").c_str(), "wb");
    if (!g || fwrite(&h, sizeof(h), 1, g) != 1 || fclose(g) || rename((f + ".tmp").c_str(), f.c_str()))
        throw std::runtime_error("write " + f);
}

// what write_index writes about the events themselves, already now; the header lacks only what the sorting gives
// (rows per block, bytes per stored position), which no reader of the events uses
static void write_early(Stage1& st, u64 S, int threads) {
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
    if (ferror(pf) | fclose(pf))
        throw std::runtime_error("cannot write " + o + "/parts.txt");
    pwrite_all(o + "/doff.bin", st.D, st.ndocs * 8, threads);
    pwrite_all(o + "/moff.bin", st.Mo, (st.ndocs + 1) * 8, threads);
    as_file(o + "/doff.bin", st.D, st.ndocs * 8);
    as_file(o + "/moff.bin", st.Mo, (st.ndocs + 1) * 8);
    write_header(o, h);
    delete hp;
    st.text = std::async(std::launch::async, [&st, f = o + "/text.bin"] {
        const FilePieces to(f, st.n - 1);
        // Once written, each whole page can replace its private copy in the suffix sort.
        // Keep the partial page private for the sentinel and padding beyond the text.
        constexpr u64 C = 1ULL << 30;
        for (u64 a = 0; a < st.n - 1; a += C) {
            const u64 bytes = std::min(st.n - 1 - a, C);
            to.put(st.T + a, bytes, a);
            if (bytes >= 4096)
                as_file(to.fd, st.T + a, a, bytes / 4096 * 4096);
        }
        to.close();
        printf("[text] %s\n", f.c_str());
        fflush(stdout);
    });
    printf("[early] %s\n", o.c_str());
    fflush(stdout);
}

static u8* write_index(Stage1& st, RowBlocks& rows, Header& h, u64 S, int threads, u64& bytes,
                       std::future<void>& written);

static const pid_t PARENT = getppid();

// What ilogs_heavy does, from the BWT L and, once `table` has it, rows.bin in memory
static void write_tree_from(const Stage1& st, const Header& h, const u8* L, Nodes nodes, Items<SmallNode> few,
                            std::future<const u8*> table, int threads, TreeCalls call) {
    const std::string& dir = st.job.out;
    // cols.txt, and swarm.txt if the agents have columns of their own: sessions.py writes sess.bin after both
    // (add.py kills this program if they do not come, and it ends by itself if add.py is gone)
    while (access((dir + "/sess.bin").c_str(), F_OK)) {
        if (getppid() != PARENT)
            throw std::runtime_error("the build that this is a part of has ended");
        usleep(20000);
    }
    Shard s;
    memcpy((void*)&s.h, &h, sizeof h);
    s.dir = dir;
    s.open_text(false);
    in_memory({s.text.parts.begin(), s.text.parts.end()}, threads);
    s.doc_start = st.D;
    if (!s.read_runs(false))
        s.meta_start = st.Mo;
    s.bwt.init(L, h.n, h.nlines);
    s.bwt.marks = true;
    call.rows = [&] {
        s.row_events.set(table.get());
        s.row_events.bind(s.bwt, s.h.C);
        malloc_trim(0);  // the pass over the rows needs the most: before it goes back what the threads have freed
    };
    write_tree_files(dir, s, std::move(nodes), std::move(few), NODE_ROWS, NODE_DEPTH, threads, Options(), call);
}

// What is left to do once all rows were gone through: the files. Lists and the text index are written meanwhile
static void finish(Stage1& st, std::vector<std::vector<uint32_t>>& part, RowBlocks& rows,
                   std::unique_ptr<Prefixes> strings, u64 S, int threads) {
    Timer tm;
    rows.end();
    stored_places(st, part, threads);
    const bool all = strings && g_textref && getenv("ILOGS_TREE");  // no list is left for ilogs_heavy
    std::future<void> lists, index, freed;
    if (strings)
        strings->join(threads);  // (reads the text)
    if (g_textref) {
        st.text.get();
        freed = std::async(std::launch::async, [p = std::exchange(st.T, nullptr), n = st.n] { big_drop(p, n + PAD); });
    }
    if (strings)
        lists = std::async(std::launch::async, [&st, &strings, all] {
            if (all) {
                strings->leave_filter();
                return strings->filter.drop();
            }
            strings->leave(4);
            strings->drop();
        });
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
        std::future<void> ready;
        // Who waits for the rows (add.py) also needs much memory: so not before both rows.bin is there and the pass
        // over the rows for the tree is done, which takes the most
        std::atomic<int> left{all ? 2 : 1};
        const auto rows_there = [&] {
            if (--left)
                return;
            printf("[rows] %s\n", st.job.out.c_str());
            fflush(stdout);
        };
        TreeCalls call;
        const bool together = all && Options().events;
        std::vector<u8> passed(together ? rows.kept.check.size() : 0, 0);
        std::atomic<bool> bad_frame{false};
        if (together) {
            call.inspect = [&](u64 a, u32* ids, u64 m) {
                constexpr u64 BLOCK = KeptEvents::BLOCK;
                const u64 b = a / BLOCK;
                if (a % BLOCK || b >= passed.size() || m != std::min(BLOCK, s.h.n - a) ||
                    __atomic_exchange_n(&passed[b], 1, __ATOMIC_RELAXED) ||
                    KeptEvents::checksum(ids, m) != rows.kept.check[b]) {
                    bad_frame = true;
                    // Avoid indexing external tables with unverified IDs before exiting the parallel region.
                    std::fill(ids, ids + m, 0);
                }
            };
            call.passed = [&] {
                if (bad_frame || std::find(passed.begin(), passed.end(), 0) != passed.end())
                    throw std::runtime_error("rows: mismatched or missing block in row pass");
                printf("[step] checked %llu row blocks during tree pass\n", (unsigned long long)passed.size());
                rows_there();
            };
        } else
            call.passed = rows_there;
        call.rows_read = [&] {
            ready.get();
            b.drop();
        };
        call.written = [&] {
            printf("[done] %s\n", st.job.out.c_str());
            fflush(stdout);
        };
        std::future<void> tree;
        std::promise<const u8*> table;  // (if this ends with an error, the promises go first and end `tree`)
        std::promise<void> checked;     // rows.bin is written, and not read here any more
        ready = checked.get_future();
        if (all) {
            tree = std::async(std::launch::async, write_tree_from, std::cref(st), std::cref(s.h), L,
                              Prefixes::together(strings->nodes), Prefixes::together(strings->few), table.get_future(),
                              threads, call);
            // The tree owns the two packed lists. The concurrent writer uses only filter.
            strings->drop();
            tm.step("frequent strings");
        }
        b.make();
        tm.step("rows.bin");
        if (all)
            table.set_value(b.file);
        b.write(st.job.out, together);
        tm.step(together ? "rows.bin written" : "rows.bin checked, written");
        lists.get();
        index.get();  // who waits for the rows (ilogs_heavy) opens the text index too
        tm.step("lists and index waited for");
        rows_there();
        checked.set_value();
        if (all) {
            tree.get();
            tm.step("frequent strings waited for");
        } else
            b.drop();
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

// All files from the order that phrases.hpp gives
static void sort_text(Stage1& st, u64 S, int threads) {
    const u64 n = st.n;
    if ((n - 1) / S >> 32)
        throw std::runtime_error("over 2^32 stored positions");
    Phrases ph(st.T, n, threads);
    std::future<void> freed;  // its memory goes back while the next steps run
    ph.stored = S;
    ph.sort();
    const bool more = getenv("ILOGS_LISTS");
    Timer tm;
    new_marks(st);
    std::unique_ptr<Prefixes> strings;
    if (more)
        strings = std::make_unique<Prefixes>(st.T, n, threads);
    RowBlocks rows(n, st.ndocs, st.MK);
    if (g_textref)
        rows.runs.write_meanwhile(st.job.out + "/wt.bin");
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
                   u64 row, auto k, const Phrases::Occurrence* o, int before, u32 l, u64 text) mutable {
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
    freed = std::async(std::launch::async, [&ph] { ph.drop(); });
    std::vector<Places*> all;
    for (auto& x : of)
        for (auto& y : x)
            all.push_back(&y);
    std::sort(all.begin(), all.end(), [](const Places* x, const Places* y) { return x->first < y->first; });
    std::vector<std::vector<uint32_t>> part(all.size());
    for (size_t i = 0; i < all.size(); i++)
        part[i] = std::move(all[i]->second);
    room.clear();
    malloc_trim(0);
    finish(st, part, rows, std::move(strings), S, threads);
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
    written = std::async(std::launch::async, [&st, &rows, &h, &o, L, bytes] {
        std::vector<u8> sp(st.nsp * h.sb + 8);
        for (u64 c = 0; c < st.nsp; c++)
            memcpy(&sp[c * h.sb], &st.SP[c], h.sb);
        big_drop(st.SP, st.nsp * 4);
        rows.runs.write(o + "/wt.bin", L, bytes);
        as_file(o + "/wt.bin", L, bytes);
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
    if (const u64 S = strtoull(argv[3], nullptr, 10); !S || S & (S - 1)) {
        fprintf(stderr, "ilogs_build2: S must be a power of two\n");
        return 1;
    }
    g_textref = argc > 6 && atoi(argv[6]) == 1;
    int threads = atoi(argv[2]);
    u64 S = strtoull(argv[3], nullptr, 10);
    // the index is opened here before its other files are there
    setenv("ILOGS_NOROWS", "1", 1);
    omp_set_num_threads(threads);
    std::vector<Job> jobs;
    std::ifstream in(argv[5]);
    for (std::string line; std::getline(in, line);) {
        // with tabs between the names (add.py) these can have spaces
        const char* const between = line.find('\t') == std::string::npos ? " " : "\t";
        std::vector<std::string> names;
        for (size_t a, e = 0; (a = line.find_first_not_of(between, e)) != std::string::npos;) {
            e = std::min(line.find_first_of(between, a), line.size());
            names.push_back(line.substr(a, e - a));
        }
        if (names.empty())
            continue;
        jobs.push_back({names[0], {names.begin() + 1, names.end()}});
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
        sort_text(st, S, threads);
        tm.step("suffix array and what follows from it");
        big_drop(st.T, st.n + PAD);
        big_drop(st.D, st.ndocs * 8);
        big_drop(st.Mo, (st.ndocs + 1) * 8);
    }
    total.step("total");
    return 0;
}
