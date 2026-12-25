// ilogs_rows SHARD THREADS [DOCS]: writes rows.bin (rows.hpp) from the index alone. DOCS: a file with the event of
// every row (u32), else they are computed (events.hpp). Options: ROWS_SHORT (runs of the BWT shorter than this have own
// entries, 8), ROWS_EVERY (one 4-byte string in so many has own entries, 32)
#include "events.hpp"
#include <memory>
using namespace ilogs_search;

struct Options {
    u64 short_run = option("ROWS_SHORT", 8);
    u64 every = option("ROWS_EVERY", 32);
    u64 least = 3;   // a piece has at least so many rows
    u64 far = 4000;  // most steps back before a row gets an own entry after all
};

// rows [a, e) of the BWT that hold the same byte c
struct Run {
    u8 c;
    u64 a, e;
};
// the BWT as runs, and one step back from a row
struct Bwt {
    const Shard& s;
    // runs of rows [lo, hi), cut there
    void runs(u64 lo, u64 hi, std::vector<Run>& o) const {
        o.clear();
        const auto put = [&](u8 c, u64 a, u64 e) {
            if (!o.empty() && o.back().c == c)
                o.back().e = e;
            else
                o.push_back({c, a, e});
        };
        while (lo < hi) {
            const u64 Z = s.bwt.block_rows, B = lo / Z * Z, E = std::min(hi, B + Z);
            const u8* b = s.bwt.block_runs(lo);
            const u32 nr = ((const uint16_t*)b)[0];
            const u8* H = b + 4 + 2 * ((const uint16_t*)b)[1];
            if (nr == 0xFFFF)
                for (u64 i = lo; i < E; i++)
                    put(H[i - B], i, i + 1);
            else {
                const u8* L = H + nr;
                u32 at, k = RunLengthBwt::find_run(L, nr, (u32)(lo - B), at);
                for (u64 i = lo; i < E; k++) {
                    const u64 z = std::min(E, B + at + L[k] + 1);
                    put(H[k], i, z);
                    at += L[k] + 1;
                    i = z;
                }
            }
            lo = E;
        }
    }
    u64 back(u8 c, u64 i) const { return s.h.C[c] + s.bwt.rank(c, i); }
};
// n bits of m from bit a
static inline u64 bits(const std::vector<u64>& m, u64 a, u32 n) {
    const u64 w = a >> 6;
    const u32 k = a & 63;
    u64 x = m[w] >> k;
    if (k)
        x |= m[w + 1] << (64 - k);
    return n >= 64 ? x : x & ((1ULL << n) - 1);
}
// sets bits [a, e) of m; other threads may set bits of the same word
static inline void fill(std::vector<u64>& m, u64 a, u64 e) {
    while (a < e) {
        const u64 z = std::min(e, (a | 63) + 1);
        __atomic_fetch_or(&m[a >> 6], (z - a == 64 ? ~0ULL : ((1ULL << (z - a)) - 1) << (a & 63)), __ATOMIC_RELAXED);
        a = z;
    }
}
// v as w bits from bit `at` of `to`; other threads may write the same byte
static inline void put_bits(u8* to, u64 at, u32 w, u64 v) {
    for (u32 k = 0; k < w;) {
        const u32 t = std::min<u32>(8 - (at & 7), w - k);
        __atomic_fetch_or(to + (at >> 3), (u8)((v >> k & ((1u << t) - 1)) << (at & 7)), __ATOMIC_RELAXED);
        at += t;
        k += t;
    }
}

// a line (RowTab::LR rows) while it is built: rows with own entries, rows where a piece starts, and the numbers of
// entries and pieces before the line
struct Ln {
    u64 own[RT_LW], st[RT_LW], e, p;
};

constexpr u64 CH = 2048;  // lines per chunk; a chunk is built and written by one thread

// Rows with the same byte before them in a row keep their order one step back, so a run of rows has the events of the
// rows it leads to. A row either has an own entry (its event is stored) or is part of a piece: a stretch of rows that,
// some steps back, lands on rows with own entries; then only the place it lands on is stored.
struct RowsBuilder {
    const Shard& s;
    const Options& opt;
    const Bwt W;
    const u64 n;
    const u32* da;       // the event of every row
    std::vector<u64> X;  // rows with own entries that pieces may point at
    RtHeader h;
    std::vector<Ln> L;
    std::vector<std::vector<u64>> pc;     // per chunk: the row every piece points at
    std::vector<u64> pb;                  // pieces before every chunk
    std::vector<RtLine> Z;                // the lines as stored
    std::vector<std::vector<RtBits>> ov;  // per chunk: the bitmaps of lines with too many borders
    std::vector<u64> ob;                  // such lines before every chunk
    std::atomic<u64> far{0}, steps{0};

    RowsBuilder(const Shard& s, const Options& opt, const u32* da)
        : s(s), opt(opt), W{s}, n(s.h.n), da(da), X(n / 64 + 5, 0) {}

    // short runs of the BWT: a step back would scatter their rows, so they get own entries
    void mark_short_runs() {
        const u64 SHORT = opt.short_run;
        const u64 nb = (n + 1023) / 1024;
#pragma omp parallel
        {
            std::vector<Run> r;
#pragma omp for schedule(dynamic, 1024)
            for (u64 b = 0; b < nb; b++) {
                const u64 a = b * 1024, e = std::min(n, a + 1024), lo = a - std::min(a, SHORT);
                W.runs(lo, std::min(n, e + SHORT), r);
                for (auto& x : r)
                    if (x.e > a && x.a < e && (x.e - x.a < SHORT || x.c >= 0xFA))
                        fill(X, std::max(a, x.a), std::min(e, x.e));
            }
        }
        fill(X, s.h.C[0xFA], n);  // the first bytes of the events: a step back leads to the event before
    }

    // strings of 4 bytes with short_run to n / 4096 rows, one in `every`: their rows get own entries, so that every
    // walk back ends after a few steps
    void mark_chosen_strings() {
        struct St {
            u64 lo, hi;
            u32 g, k;
        };
        std::vector<St> top;
        const auto down = [&](St x, std::vector<St>& o) {
            for (int c = 0; c < 0xFA; c++) {
                u64 lo = x.lo, hi = x.hi;
                s.bstep((u8)c, lo, hi);
                if (hi - lo >= opt.short_run)
                    o.push_back({lo, hi, x.g << 8 | (u32)c, x.k + 1});
            }
        };
        {
            std::vector<St> one;
            down({0, n, 0, 0}, one);
            for (auto& x : one)
                down(x, top);
        }
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < top.size(); i++) {
            std::vector<St> a, b;
            down(top[i], a);
            for (auto& x : a) {
                b.clear();
                down(x, b);
                for (auto& y : b)
                    if (y.hi - y.lo <= n / 4096 && (y.g * 0x9E3779B97F4A7C15ULL >> 32) % opt.every == 0)
                        fill(X, y.lo, y.hi);
            }
        }
    }

    // Cuts lines into own rows and pieces, for one thread. Nearly all the time goes to waiting for memory, so many
    // lines are cut in turns: a line asks for the memory of its next step and the others go on meanwhile.
    struct Cutter {
        RowsBuilder& b;
        struct Job {  // rows [row, row + n) of the line have the events of rows at .., k steps back
            u64 row, at;
            u32 n, k;
        };
        struct Piece {
            u32 row, n;
            u64 at;
        };
        struct Back {  // the rows of a job before the step back from rows from .. with byte c
            Job j;
            u64 from;
            u8 c;
        };
        struct Line {
            Ln* x = nullptr;  // the line and its first row
            u64 a = 0, l = 0;
            int next = 0;  // the next step of `job`: 0 none, 1 look for own entries, 2 read the runs, 3 step back
            Job job;
            std::vector<Job> todo, off;
            std::vector<Back> back;
            std::vector<Piece> v;
            void mine(u64 row, u32 m) {
                for (u64 i = row - a; m--; i++)
                    x->own[i >> 6] |= 1ULL << (i & 63);
            }
        };
        std::vector<Run> r;
        std::vector<Line> lines{48};
        std::vector<std::vector<u64>> out{CH};  // per line of the chunk: where its pieces point
        u64 st = 0, fr = 0;                     // steps taken; rows given up after the most steps

        // own entries at the rows of the job end its walk, the rest goes on
        void look(Line& w) {
            const std::vector<u64>& X = b.X;
            const auto [row, at, m, k] = w.job;
            w.off.clear();
            for (u32 i = 0; i < m;) {
                const bool on = bits(X, at + i, 1);
                u32 len = 0;
                while (i + len < m) {
                    const u32 q = std::min(64u, m - i - len);
                    const u64 z = bits(X, at + i + len, q) ^ (on ? ~0ULL >> (64 - q) : 0);
                    if (z) {
                        len += __builtin_ctzll(z);
                        break;
                    }
                    len += q;
                }
                if (!on)
                    w.off.push_back({row + i, at + i, len, k});
                else if (!k || len < b.opt.least)
                    w.mine(row + i, len);
                else
                    w.v.push_back({(u32)(row + i - w.a), len, at + i});
                i += len;
            }
        }

        // the runs of the rows that go on; short ones get own entries
        void read_runs(Line& w) {
            const auto& bwt = b.s.bwt;
            w.back.clear();
            for (const Job& j : w.off) {
                b.W.runs(j.at, j.at + j.n, r);
                for (auto& y : r) {
                    const u32 z = (u32)(y.e - y.a);
                    const u64 row = j.row + (y.a - j.at);
                    if (z < b.opt.least || j.k >= b.opt.far) {
                        w.mine(row, z);
                        fr += j.k >= b.opt.far ? z : 0;
                    } else {
                        w.back.push_back({{row, 0, z, j.k + 1}, y.a, y.c});
                        __builtin_prefetch(bwt.supers + (y.a / RSB) * 256 + y.c);
                        st++;
                    }
                }
            }
        }

        // the next step of a line; false: it is done
        bool step(Line& w) {
            const auto& bwt = b.s.bwt;
            if (w.next == 1) {
                look(w);
                w.next = w.off.empty() ? 0 : 2;
                if (w.next) {
                    for (const Job& j : w.off)
                        for (u64 z = bwt.block_rows, B = j.at / z * z; B < j.at + j.n; B += z)
                            bwt.fetch_block(B);
                    return true;
                }
            } else if (w.next == 2) {
                read_runs(w);
                w.next = w.back.empty() ? 0 : 3;
                if (w.next)
                    return true;
            } else if (w.next == 3) {
                for (Back& y : w.back) {
                    y.j.at = b.W.back(y.c, y.from);
                    w.todo.push_back(y.j);
                }
                w.next = 0;
            }
            if (w.todo.empty())
                return false;
            w.job = w.todo.back();
            w.todo.pop_back();
            const u64 at = w.job.at;
            __builtin_prefetch(&b.X[at >> 6]);
            __builtin_prefetch(&b.X[(at + w.job.n) >> 6]);
            __builtin_prefetch(bwt.pointer_of(at));
            w.next = 1;
            return true;
        }

        void start(Line& w, u64 l) {
            w.l = l;
            w.a = l * RowTab::LR;
            w.x = &b.L[l];
            *w.x = Ln();
            w.v.clear();
            w.todo.assign(1, {w.a, w.a, (u32)(std::min(b.n, w.a + RowTab::LR) - w.a), 0});
            w.next = 0;
        }

        // the starts of the pieces of a line, and where they point
        void finish(Line& w) {
            std::vector<u64>& o = out[w.l % CH];
            o.clear();
            std::sort(w.v.begin(), w.v.end(), [](const Piece& a, const Piece& b) { return a.row < b.row; });
            u32 end = ~0u;
            u64 to = 0;
            for (auto& p : w.v) {  // a piece that goes on where the one before ends, in both places, is the same piece
                if (p.row != end || p.at != to) {
                    w.x->st[p.row >> 6] |= 1ULL << (p.row & 63);
                    o.push_back(p.at);
                }
                end = p.row + p.n;
                to = p.at + p.n;
            }
        }

        // lines [l, e) of one chunk; where their pieces point goes to `all`
        void cut(u64 l, u64 e, std::vector<u64>& all) {
            const u64 from = l;
            size_t n = 0;
            for (; n < lines.size() && l < e; n++)
                start(lines[n], l++);
            while (n)
                for (size_t i = 0; i < n; i++)
                    if (!step(lines[i])) {
                        finish(lines[i]);
                        if (l < e)
                            start(lines[i], l++);
                        else if (--n > i)
                            std::swap(lines[i], lines[n]);
                    }
            for (u64 x = from; x < e; x++)
                all.insert(all.end(), out[x % CH].begin(), out[x % CH].end());
        }
    };

    void cut_lines() {
        h.n = n;
        h.ndocs = s.h.ndocs;
        h.lines = (n + RowTab::LR - 1) / RowTab::LR;
        h.w = 64 - __builtin_clzll(std::max<u64>(s.h.ndocs, 2) - 1);
        L.resize(h.lines);
        pc.resize((h.lines + CH - 1) / CH);
#pragma omp parallel
        {
            Cutter cutter{*this};
#pragma omp for schedule(dynamic, 1)
            for (size_t c = 0; c < pc.size(); c++)
                cutter.cut(c * CH, std::min(h.lines, (c + 1) * CH), pc[c]);
            far += cutter.fr;
            steps += cutter.st;
        }
    }

    // the entries and pieces before every line and chunk
    void number() {
        pb.assign(pc.size() + 1, 0);
        for (size_t c = 0; c < pc.size(); c++)
            pb[c + 1] = pb[c] + pc[c].size();
        u64 ne = 0, np = 0;
        for (auto& x : L) {
            x.e = ne;
            x.p = np;
            for (u32 j = 0; j < RT_LW; j++) {
                ne += __builtin_popcountll(x.own[j]);
                np += __builtin_popcountll(x.st[j]);
            }
        }
        h.ne = ne;
        h.np = np;
        if (np != pb.back())
            throw std::runtime_error("rows: pieces");
    }

    // a line as stored: the rows where own rows or pieces begin or end, if they are RT_K or fewer; else its two
    // bitmaps go to `over` and the line says where
    static void pack_line(const Ln& x, RtLine& z, std::vector<RtBits>& over) {
        memset(&z, 0, sizeof z);
        memcpy(z.e, &x.e, 5);
        memcpy(z.p, &x.p, 5);
        u32 k = 0;
        u64 own = 0, prev = 0;
        bool low = false;
        for (u32 j = 0; j < RT_LW && k <= RT_K; j++) {
            const u64 o = x.own[j];
            for (u64 m = x.st[j] | ((o ^ (o << 1 | prev)) & o); m && k <= RT_K; m &= m - 1) {
                const u32 r = 64 * j + __builtin_ctzll(m);
                if (k == RT_K) {
                    k++;
                    break;
                }
                if (k)
                    z.at[k - 1] = (u8)r;
                if (r >= 256 && !low) {
                    z.low = (u8)k;
                    low = true;
                }
                own |= (u64)(o >> (r & 63) & 1) << k;
                k++;
            }
            prev = o >> 63;
        }
        if (!low)
            z.low = (u8)k;
        z.k = (u8)k;
        if (k > RT_K) {
            memset(z.at, 0, sizeof z.at);
            z.k = 255;
            const u64 at = over.size();
            memcpy(z.at, &at, 5);
            RtBits b;
            memcpy(b.own, x.own, sizeof b.own);
            memcpy(b.st, x.st, sizeof b.st);
            over.push_back(b);
        } else
            memcpy(z.own, &own, 6);
    }

    void pack_lines() {
        Z.resize(h.lines);
        ov.resize(pc.size());
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t c = 0; c < pc.size(); c++)
            for (u64 l = c * CH; l < std::min(h.lines, (c + 1) * CH); l++)
                pack_line(L[l], Z[l], ov[c]);
        ob.assign(pc.size() + 1, 0);
        for (size_t c = 0; c < pc.size(); c++)
            ob[c + 1] = ob[c] + ov[c].size();
        h.over = ob.back();
    }

    // the number of the own entry of a row
    u64 entry(u64 row) const {
        const Ln& x = L[row / RowTab::LR];
        const u32 i = row % RowTab::LR;
        u64 e = x.e;
        for (u32 j = 0; j < i / 64; j++)
            e += __builtin_popcountll(x.own[j]);
        return e + __builtin_popcountll(x.own[i / 64] & ((1ULL << (i & 63)) - 1));
    }

    // rows.bin in memory at m: header, lines, bitmaps, then per piece the entry it points at and per entry its event
    void fill_file(u8* m) {
        const u32 pw = RowTab::bits(h.ne);
        memcpy(m, &h, sizeof h);
        u8 *P = m + RowTab::at_p(h), *E = m + RowTab::at_e(h);
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t c = 0; c < pc.size(); c++) {
            const u64 a = c * CH, e = std::min(h.lines, a + CH);
            for (u64 l = a; l < e; l++)
                if (Z[l].k == 255) {
                    const u64 y = RowTab::get5(Z[l].at) + ob[c];
                    memcpy(Z[l].at, &y, 5);
                }
            memcpy(m + sizeof h + a * sizeof(RtLine), &Z[a], (e - a) * sizeof(RtLine));
            if (!ov[c].empty())
                memcpy(m + sizeof h + h.lines * sizeof(RtLine) + ob[c] * sizeof(RtBits), ov[c].data(),
                       ov[c].size() * sizeof(RtBits));
            for (size_t i = 0; i < pc[c].size(); i++) {
                if (i + 8 < pc[c].size())
                    __builtin_prefetch(&L[pc[c][i + 8] / RowTab::LR]);
                put_bits(P, (pb[c] + i) * pw, pw, entry(pc[c][i]));
            }
            std::vector<u64>().swap(pc[c]);
            u64 at = L[a].e * h.w;
            for (u64 l = a; l < e; l++)
                for (u32 j = 0; j < RT_LW; j++)
                    for (u64 x = L[l].own[j]; x; x &= x - 1) {
                        put_bits(E, at, (u32)h.w, da[l * RowTab::LR + 64 * j + __builtin_ctzll(x)]);
                        at += h.w;
                    }
        }
    }

    // every row is read back from the table at m; returns the stretches that differ
    u64 wrong_stretches(u8* m) const {
        RowTab R;
        R.set(m);
        u64 bad = 0;
#pragma omp parallel for schedule(dynamic, 64) reduction(+ : bad)
        for (u64 a = 0; a < n; a += 65536) {
            static thread_local std::vector<u32> o(65536 + 8);
            const u64 e = std::min(n, a + 65536);
            R.docs(a, e, o.data());
            bad += memcmp(o.data(), da + a, 4 * (e - a)) != 0;
        }
        return bad;
    }
};

int main(int argc, char** argv) {
    if (argc < 3)
        return 1;
    // the index is opened without the files that this program and the ones after it write
    setenv("ILOGS_NOROWS", "1", 1);
    setenv("ILOGS_NOSTARTS", "1", 1);
    const std::string dir = argv[1];
    const int T = atoi(argv[2]);
    const Options opt;
    omp_set_num_threads(T);
    Shard s;
    s.open(dir, false);
    for (auto* r : {&s.wt, &s.samp, &s.doff})
        madvise(r->p, r->n, MADV_NORMAL);
    const u64 n = s.h.n;
    double t0 = now();
    const auto say = [&](const char* w) {
        fprintf(stderr, "rows: %s %.1f s\n", w, now() - t0);
        t0 = now();
    };
    Region file;
    std::unique_ptr<RowDocs> own;
    const u32* da;
    if (argc > 3) {
        file.open_file(argv[3], false);
        madvise(file.p, file.n, MADV_NORMAL);
        if (file.n != n * 4)
            throw std::runtime_error("DOCS has another size");
        da = (const u32*)file.p;
    } else {
        own.reset(new RowDocs(s, T));
        da = own->p;
    }
    say("events of the rows");

    RowsBuilder b(s, opt, da);
    b.mark_short_runs();
    say("short runs");
    b.mark_chosen_strings();
    say("chosen strings");
    b.cut_lines();
    say("pieces");
    b.number();
    b.pack_lines();
    const RtHeader& h = b.h;
    const std::string f = dir + "/rows.bin";
    const u64 B = RowTab::bytes(h);
    const int fd = ::open((f + ".tmp").c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0 || ftruncate(fd, B))
        throw std::runtime_error("cannot write " + f);
    u8* m = big_alloc(B);
    b.fill_file(m);
    say("entries");
    const u64 bad = b.wrong_stretches(m);
    say("every row compared");
    ::close(fd);
    if (bad) {
        fprintf(stderr, "rows: %llu wrong stretches\n", (long long unsigned)bad);
        unlink((f + ".tmp").c_str());
        return 1;
    }
    pwrite_all(f + ".tmp", m, B, std::min(T, 32));
    rename((f + ".tmp").c_str(), f.c_str());
    say("written");
    const u32 pw = RowTab::bits(h.ne);
    printf(
        "rows.bin %.2f GB (lines %.2f, bitmaps %.2f, pieces %.2f, entries %.2f): %.4f of the rows with own entries (%llu bits), %.2f pieces per 64 rows, %.1f steps per 64 rows, %.5f of the rows after most steps\n",
        B / 1e9, h.lines * 64 / 1e9, h.over * sizeof(RtBits) / 1e9, h.np * pw / 8e9, h.ne * h.w / 8e9, (double)h.ne / n,
        (long long unsigned)h.w, h.np * 64.0 / n, (double)b.steps * 64 / n, (double)b.far / n);
}
