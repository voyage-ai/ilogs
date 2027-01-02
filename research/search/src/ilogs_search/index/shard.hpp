// Shard: the text index of one segment (FM-index over the text of its events), for exact search of any byte string:
// the rows of a string (find, search), the places in the text of rows (locate, places), the events of rows (docs_of)
// and the text around a place (snippet_at).
//
// The text T of a segment: each event as 0xFF + its bytes, then one 0xFA at the end (neither byte occurs in UTF-8).
// A row is a suffix of T in sorted order; the rows of a string are those of the suffixes that start with it.
// Files of a segment that this header reads (each has its own header for the layout):
//   hdr.bin   Header                                   wt.bin    the BWT in runs (bwt.hpp)
//   samp.bin  text positions of the sampled rows       doff.bin  start in T of every event (offsets.hpp)
//   text and metadata (text.hpp), moff.bin: start of every event's metadata line
//   optional: q3.bin, q8.bin (tables.hpp), listed.bin (listed.hpp), starts.bin (starts.hpp), ht.bin, ev.bin, mx.bin
//   (tree.hpp), an.bin (anchors.hpp), rows.bin (rows.hpp)
#pragma once
#include <optional>
#include "core/costs.hpp"
#include "core/crew.hpp"
#include "index/anchors.hpp"
#include "index/bwt.hpp"
#include "index/header.hpp"
#include "index/listed.hpp"
#include "index/marks.hpp"
#include "index/meta.hpp"
#include "index/offsets.hpp"
#include "index/rows.hpp"
#include "index/shelf.hpp"
#include "index/starts.hpp"
#include "index/tables.hpp"
#include "index/text.hpp"
#include "index/tree.hpp"

namespace ilogs_search {

struct Grams;
struct Typos;

struct Shard {
    typedef std::pair<u64, u64> Span;
    Header h;
    std::string dir;
    std::shared_ptr<Sums> sums;  // null: built before there were any
    Region wt, samp, doff, moff, marks;
    Shelf shelf;
    RunLengthBwt bwt;  // over wt.bin
    TextStore text, meta;
    SumsFile logical{};
    const SumsFile* text_id() const {
        if (!sums)
            return nullptr;
        return logical.size ? &logical : sums->find("text.bin");
    }
    const u64* doc_start = nullptr;   // doff.bin: where each event starts in the text (its 0xFF byte)
    OffsetView meta_start;            // moff.bin: ndocs + 1 offsets into the metadata, where there are no runs
    MetaRuns meta_runs;               // meta.run
    Array<uint32_t> doc_hint;  // [b] = first event that starts after byte b << 20 (made when the index is opened)
    // Which rows have their text position in samp.bin. A finished index keeps this inside the blocks of the BWT
    // (bwt.marks). While an index is built it is in mk8.bin (ilogs_compact) or, before that, in marks.bin
    // (ilogs_build2)
    const uint32_t* mark_count = nullptr;  // mk8.bin: sampled rows before each 256 rows, then
    const u8* mark_low = nullptr;          // the low 8 bits of every sampled row
    const Line* mark_bits = nullptr;       // marks.bin: one bit per row
    // optional files
    PrefixTables tables;
    HeavyTree tree;
    Listing listed;
    Starts starts;
    BlockNewest newest;
    Anchors anchors;
    RowTab row_events;
    // set when the index has grams.bin (grams.hpp): offsets in the text of event d, len bytes long, where q may start
    // (first, past the last), from the lists of 3 bytes
    const Grams* grams = nullptr;
    void (*narrow)(const Grams&, const u8* q, size_t m, u64 d, u64 len, std::vector<std::pair<u64, u64>>&) = nullptr;
    // the same for typos.bin (typos.hpp): asks for what tells whether every 8 bytes of q occur; then does so
    const Typos* typos = nullptr;
    void (*ask_eights)(const Typos&, const u8* q, size_t m) = nullptr;
    bool (*eights_occur)(const Typos&, const u8* q, size_t m) = nullptr;
    const struct Shapes* shapes = nullptr;  // set when the index has shapes.bin (index/shapes.hpp)

    SumsFile logical_doff{}, logical_moff{};
    const SumsFile* identity(const char* file) const {
        if (!sums)
            return nullptr;
        if (!strcmp(file, "text.bin"))
            return text_id();
        if (!strcmp(file, "doff.bin") && logical_doff.size)
            return &logical_doff;
        if (!strcmp(file, "moff.bin") && logical_moff.size)
            return &logical_moff;
        return sums->find(file);
    }
    void read_docs(bool ram, bool whole = true) {
        logical_doff =
            OffsetView::read(dir + "/doff.bin", doff, h.ndocs, h.n > 1 ? h.n - 2 : 0, ram, whole, nullptr, true);
        doc_start = (const u64*)doff.p;
    }
    // false: the metadata has a line per event. (Before meta.zix is there, the prepared lines are read: also such)
    bool read_runs(bool ram) {
        if (!meta.z || access((dir + MetaRuns::name()).c_str(), F_OK))
            return false;
        meta_runs.open(dir, ram, h.ndocs, meta.end());
        return true;
    }
    void read_meta(bool ram) {
        if (read_runs(ram))
            return;
        logical_moff = OffsetView::read(dir + "/moff.bin", moff, h.ndocs + 1, meta.end(), ram, false, &meta_start);
    }
    void open(const std::string& d, bool ram, bool text_only = switches().text_only, bool packed = false) {
        dir = d;
        if (!text_only)  // else it is being built
            sums = check_folder(d);
        read_header(d);
        if (text_only) {
            read_docs(ram, !access((d + "/text.eix").c_str(), F_OK));
            open_text(ram);
            read_meta(ram);
            hint_pages(doff.p, doff.n);
            make_doc_hint();
            return;
        }
        wt.open_file(d + "/wt.bin", ram);
        samp.open_file(d + "/samp.bin", ram);
        read_docs(ram);
        open_text(ram, packed);
        read_meta(ram);
        if (h.rl_marks) {
        } else if (access((d + "/mk8.bin").c_str(), F_OK) == 0) {
            marks.open_file(d + "/mk8.bin", ram);
            mark_count = (const uint32_t*)marks.p;
            mark_low = marks.p + ((h.n >> 8) + 2) * 4;
        } else {
            marks.open_file(d + "/marks.bin", ram);
            mark_bits = (const Line*)marks.p;
        }
        anchors.open(d, ram);
        newest.open(d, ram, h.n);
        tree.open(d, ram);
        tables.open(d, ram);
        bwt.init(wt.p, h.n, h.nlines);
        Array<RunLengthBwt::PointerLine> lines;
        if (shelf.open(d, ram, Shelf::ROWS, files())) {
            shelf.take_held(doc_hint);
            shelf.take_held(lines);
            shelf.take_held(row_events.first_piece);
        }
        if (!lines.empty() && wt.on_disk)
            bwt.lines = lines.p;
        else
            bwt.pointers = (const uint32_t*)wt.held((const u8*)bwt.pointers - wt.p, rl_blocks(h.n, bwt.block_rows) * 4);
        bwt.marks = h.rl_marks == 1;
        if (bwt.marks && bwt.block_rows != 1024)
            throw std::runtime_error("marks need blocks of 1024 rows " + d);
        if (!shelf) {
            hint_pages(doff.p, doff.n);  // read whole when an index is opened without open.bin
            make_doc_hint();
        }
        row_events.bind(bwt, h.C);
        if (!switches().no_rows)
            row_events.open(d + "/rows.bin", ram, h.n, h.ndocs);
        if (!row_events || !wt.on_disk || row_events.first_piece.size() != row_events.h->lines / RowTab::PER + 2)
            row_events.first_piece = {};
        if (tree.record_of)
            listed.open(d + "/listed.bin", ram, h.n);
        if (listed && listed.h->records != ((const EvHeader*)tree.events_file.p)->records)
            throw std::runtime_error("listed.bin does not belong to ev.bin " + d);
        if (listed && !switches().no_starts)
            starts.open(d + "/starts.bin", ram, h.n, listed.h->pages);
    }

    // the files that open.bin has the arrays of
    static std::vector<const char*> files() { return {"/hdr.bin", "/doff.bin", "/wt.bin"}; }
    void make_doc_hint() {
        std::vector<uint32_t> v((h.n >> 20) + 2);
        for (u64 b = 0; b < v.size(); b++)
            v[b] = (uint32_t)(std::upper_bound(doc_start, doc_start + h.ndocs, b << 20) - doc_start);
        doc_hint = std::move(v);
    }
    // The events with line breaks, and if `small` those of one or two bytes too, ascending; many: too many to list
    std::vector<u32> odd_events(bool small, bool& many) const {
        std::vector<u32> v;
        const u64 a = h.C['\n'], n = h.C['\n' + 1] - a, N = h.ndocs;
        many = n > 1000;
        if (n && !many) {
            const Span x{a, a + n};
            docs_of(&x, 1, v);
        }
        if (small)
            for (u64 d = 0; d < N && !many; d++)
                if ((d + 1 < N ? doc_start[d + 1] : h.n - 1) - doc_start[d] <= 3) {
                    v.push_back((u32)d);
                    many = v.size() > 10000;
                }
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        return v;
    }

    void read_header(const std::string& from) {
        FILE* f = fopen((from + "/hdr.bin").c_str(), "rb");
        if (!f || fread(&h, 1, sizeof(h), f) < offsetof(Header, arity))
            throw std::runtime_error("no segment at " + from + ": cannot read its hdr.bin");
        fclose(f);
        if (h.magic != MAGIC)
            throw std::runtime_error(Region::unfit(from + "/hdr.bin"));
        same_format(from, h.format);
        if (h.arity != 1 || h.samp_mode != 1)
            throw std::runtime_error(
                "index layout that is no longer read (build it again with ilogs_search/builders/add.py): " + dir);
        if (!h.samp_unit)
            h.samp_unit = 1;  // headers written before this field have padding there
    }

    // Text and metadata: zstd blocks (text.zix, meta.zix), or the prepared parts that parts.txt names, or one file each
    void open_text(bool ram, bool packed = false) {
        const std::string& d = dir;
        FILE* pf = fopen((d + "/parts.txt").c_str(), "r");
        const bool event = access((d + "/text.eix").c_str(), F_OK) == 0;
        const bool zt = event || access((d + "/text.zix").c_str(), F_OK) == 0;
        const bool zm = access((d + "/meta.zix").c_str(), F_OK) == 0;
        if (event) {
            if (!access((d + "/text.bin").c_str(), F_OK) || !access((d + "/text.zix").c_str(), F_OK) ||
                doff.n != h.ndocs * 8 || !h.n ||
                (sums && (!sums->find("text.eix") || !sums->find("text.ev") || sums->find("text.zix") ||
                          sums->find("text.bin"))))
                throw std::runtime_error("ambiguous event text");
            logical.size = h.n - 1;
            logical.all = (u32)text.add_events(d + "/text", ram, (const u64*)doff.p, h.ndocs, logical.size, packed);
        } else if (zt)
            text.add_z(d + "/text", ram);
        if (zm)
            meta.add_z(d + "/meta", ram);
        if (zt && zm) {
            if (pf)
                fclose(pf);
        } else if (pf) {
            char path[4096];
            unsigned long long tb, mb;
            std::vector<std::pair<u64, std::string>> tx, me;
            while (fscanf(pf, "%llu %llu %4095[^\n]", &tb, &mb, path) == 3) {
                if (!zt)
                    tx.push_back({tb, std::string(path) + ".text"});
                if (!zm)
                    me.push_back({mb, std::string(path) + ".meta"});
            }
            // text.bin: the texts of all parts in one file, which is mapped at once, where the parts would have to
            // be copied to follow each other in memory. It has its name once it is whole; the parts may be gone then
            const std::string one = d + "/text.bin";
            const char* const now = getenv("ILOGS_TEXT");  // the same in memory, until text.bin is there (TextPieces)
            const auto whole = [&] { return !tx.empty() && access(one.c_str(), F_OK) == 0; };
            if (!whole() && now && !tx.empty() && text.add_pieces(now, h.n - 1)) {
            } else if (whole())
                text.add(one, 0, ram);
            else
                text.add_all(tx, ram);
            meta.add_all(me, ram);
            fclose(pf);
        } else {
            if (!zt)
                text.add(d + "/text.bin", 0, ram);
            if (!zm)
                meta.add(d + "/meta.bin", 0, ram);
        }
    }

    // ---- backward search
    // A step back with byte c is two waits for memory: the blocks of both ends of the range (fetch_step), then the
    // counts of c in them (count_step). Callers that run several searches in turn do one wait per turn.
    inline bool occurs(u8 c) const { return h.code_len[c]; }
    inline void fetch_step(u8 c, u64 lo, u64 hi) const {
        if (g_on_disk) {
            bwt.fetch_counts(c, lo);
            bwt.fetch_counts(c, hi);
        }
        bwt.fetch_block(lo);
        if (hi >> bwt.block_shift != lo >> bwt.block_shift)
            bwt.fetch_block(hi);
    }
    inline void count_step(u8 c, u64& lo, u64& hi) const { bwt.rank_pair(c, lo, hi); }
    // rows [lo, hi) of a string to those of c + string (none: lo = hi = 0)
    inline void bstep(u8 c, u64& lo, u64& hi) const {
        if (!occurs(c)) {
            lo = hi = 0;
            return;
        }
        fetch_step(c, lo, hi);
        count_step(c, lo, hi);
        lo += h.C[c];
        hi += h.C[c];
        if (lo >= hi)
            lo = hi = 0;
    }
    // Rows of the longest end of q that a table lists (starts.bin, q8.bin, q3.bin; else of its last byte); returns the
    // bytes of q that are still to be stepped over
    inline size_t start(const u8* q, size_t m, u64& lo, u64& hi) const {
        if (starts && !g_on_disk) {
            Listing::Hit x, unused;
            const size_t k = list_or_end(q, m, false, x, unused);
            if (k < m) {
                lo = x.lo;
                hi = x.hi;
                return k;
            }
        } else if (listed && m >= 4 && tables.last3(q, m) >= Listing::FEW) {
            Ends e;
            if (e.open(*this, q, m) && e.longest(*this)) {
                lo = e.best.lo;
                hi = e.best.hi;
                return e.skipped + e.from;
            }
        }
        return start_unlisted(q, m, lo, hi);
    }
    // The longest end q[k, m) of the lengths of starts.bin that is listed, its rows in x; returns k, or m if there is
    // none. all: q has 4 to LONG bytes and no separator; if it is listed itself, whole.found, and nothing else is set.
    // A listed string has a beginning and an end of the greatest length of starts.bin that are listed, too: most rare
    // strings need no more, and the others are looked for from the place of their beginning on. The waits for the
    // entries of all lengths overlap, and then those for the two places
    __attribute__((noinline)) size_t list_or_end(const u8* q, size_t m, bool all, Listing::Hit& x,
                                                 Listing::Hit& whole) const {
        u64 g[Starts::MOST_LENS], first = 0, code = 0, group = ~0ULL;
        const u8 *y[Starts::MOST_LENS], *line = nullptr;
        const u32 n = starts.nlen;
        u32 a = 0;
        while (a < n && starts.len[a] > m)
            a++;
        all = all && a < n && starts.len[a] < m;
        for (u32 i = a; i < n; i++) {
            const u32 L = starts.len[i];
            g[i] = Starts::hash(q + m - L, L);
            y[i] = starts.line(g[i]);
            hint(y[i]);
        }
        const bool from = all && m >= Starts::FROM;
        std::optional<Listing::Coded> c;
        if (all) {
            c.emplace(*listed.h, q, (u32)m);
            if (from) {
                first = Starts::hash(q, starts.len[a]);
                line = starts.line(first);
                hint(line);
            }
            if (m < Starts::SURE) {
                code = c->get(0);
                group = listed.group_of(code);
            }
        }
        for (u32 i = a; i < n; i++) {
            const u32 L = starts.len[i];
            const u32 at = starts.place(g[i], y[i]);
            if (at == Starts::NONE)
                continue;
            listed.fetch_at(at);
            if (all && i == a) {
                const u32 begin = from ? starts.place(first, line) : Starts::NONE;
                if (begin != Starts::NONE)
                    listed.fetch_at(begin);
                // a longer one is only listed if it has MANY rows, and then its end has them, too
                const bool end = m > Listing::SHORT && listed.find_at(at, q + m - L, L, x);
                if (!end || x.hi - x.lo >= Listing::MANY)
                    if (from ? begin != Starts::NONE && by_beginning(*c, L, begin, whole, group)
                             : listed.look(*c, listed.page_of(*c, 0, code, listed.last_in(0, group, code)), whole))
                        return 0;
                if (end)
                    return m - L;
            }
            if (listed.find_at(at, q + m - L, L, x) ||
                starts.each(g[i], y[i], [&](u32 z) { return z != at && listed.find_at(z, q + m - L, L, x); })) {
                if (L == m)
                    whole = x;
                return m - L;
            }
        }
        return m;
    }
    // Is c.q listed? The entry of its first L bytes says `at`, and what that needs is fetched. group: that of its page
    // if known (Listing::group_of)
    __attribute__((noinline)) bool by_beginning(const Listing::Coded& c, u32 L, u32 at, Listing::Hit& x,
                                                u64 group = ~0ULL) const {
        const u8* const p = listed.page(at / 64);
        also_read(p);
        Listing::Place z;
        if (Listing::look(p, c, 0, Listing::open_block(p, c, 0), x, z))
            return true;
        // it is between two strings of the page, one of them with the same beginning: not listed. Else it can be on a
        // later page, or the entry is that of another string
        if (z.shared >= L && (z.b || z.k) && !Listing::last(p, z))
            return false;
        const u64 code = c.get(0);
        return listed.look(
            c, listed.page_of(c, 0, code, listed.last_in(0, group + 1 ? group : listed.group_of(code), code)), x);
    }
    size_t start_unlisted(const u8* q, size_t m, u64& lo, u64& hi) const {
        if (const size_t len = tables.find(q, m, lo, hi))
            return m - len;
        lo = h.C[q[m - 1]];
        hi = h.C[q[m - 1] + 1];
        return m - 1;
    }
    // The ends of a string in listed.bin. An end of a listed one is listed too, so that the longest is found by halving
    struct Ends {
        Listing::Coded c;    // the last bytes of q, without separators
        size_t skipped = 0;  // the bytes before them
        Listing::Hit best;   // the longest that is known to be listed: c.q[from, m)
        u32 from = 0;
        u32 unlisted = 0;  // those from before this byte on are not listed
        // the smallest range of rows that some end that is not listed can only have (Listing::around)
        Listing::Hit least;
        // false: too short
        bool open(const Shard& s, const u8* q, size_t m) {
            size_t a = m - std::min<size_t>(m, Listing::LONG);
            for (size_t i = m; i-- > a;)
                if (q[i] == 0xFF || q[i] == 0xFA)
                    a = i + 1;
            if (m - a < 4)
                return false;
            c = Listing::Coded(*s.listed.h, q + a, (u32)(m - a));
            skipped = a;
            from = c.m;
            unlisted = c.m - std::min(c.m, Listing::SHORT);  // longer ones are seldom listed
            least.hi = ~0ULL;
            return true;
        }
        // The next ends to look up at once; 0: at most `most` bytes are between the longest listed one and one that is
        // not, or none has 4 bytes or more
        u32 next(Listing::End* v, u32 most) const {
            const u32 end = c.m - 3;  // from here on they are too short
            if (std::min(from, end) <= unlisted + (from < end ? most : 0) || least.lo >= least.hi)
                return 0;
            const u32 a = unlisted, n = std::min(from, end) - a, k = std::min(n, ENDS);
            for (u32 i = 0; i < k; i++)
                v[i] = {c, a + n * i / k};
            return k;
        }
        void take(const Listing::End* v, u32 k) {
            for (u32 i = 0; i < k; i++) {
                if (v[i].hit.found) {
                    from = v[i].i;
                    best = v[i].hit;
                    break;
                }
                add(v[i]);
            }
        }
        bool any() const { return from < c.m; }
        bool longest(const Shard& s, u32 most = 4) {
            Listing::End v[ENDS];
            while (const u32 k = next(v, most)) {
                s.listed.look(v, k);
                take(v, k);
            }
            return any();
        }
        void add(const Listing::End& v) {
            unlisted = std::max(unlisted, v.i + 1);
            Listing::Hit x;
            Listing::around(v.page, v.at, x);
            if (x.hi - x.lo < least.hi - least.lo)
                least = x;
        }
        static constexpr u32 ENDS = 3;
    };

    // [lo, hi) of rows whose suffix starts with q
    inline std::pair<u64, u64> find(const u8* q, size_t m) const {
        if (m == 0)
            return {0, h.n};
        if (const Listing::Hit x = list_find(q, m); x.found)
            return {x.lo, x.hi};
        u64 lo, hi;
        const size_t k0 = start(q, m, lo, hi);
        if (lo >= hi)
            return {0, 0};
        for (size_t k = k0; k-- > 0;) {
            const u8 c = q[k];
            if (!occurs(c))
                return {0, 0};
            fetch_step(c, lo, hi);
            count_step(c, lo, hi);
            lo += h.C[c];
            hi += h.C[c];
            if (lo >= hi)
                return {0, 0};
        }
        return {lo, hi};
    }

    // ---- from a row to its place in the text
    // the row of the suffix that starts one byte earlier
    inline u64 lf(u64 i) const {
        u64 in;
        const u8 c = bwt.sym_in(i, in);
        return h.C[c] + bwt.head(c, i) + in;
    }
    inline u64 sample(u64 slot) const {
        also_read(samp.p + slot * h.sb);
        also_read(samp.p + slot * h.sb + h.sb - 1);
        return get_sample(samp.p + slot * h.sb, h.sb) * h.samp_unit;
    }
    // A walk back from a row reaches a row with a stored position within h.s steps. One that does not would never end:
    // the files do not belong together (written, replaced or cut while they were read, or by another build)
    [[gnu::cold, noreturn]] void lost_walk() const {
        throw std::runtime_error("no stored position within " + std::to_string(h.s) + " steps of a row: the files of " +
                                 dir + " do not fit together");
    }

    // text position of row i
    inline u64 locate(u64 i) const {
        u64 k = 0;
        if (mark_count || bwt.marks) {
            u64 sl;
            while (!sampled(i, sl)) {
                i = lf(i);
                if (k++ >= h.s)
                    lost_walk();
            }
            return (sample(sl) + k) % h.n;
        }
        u64 b;
        u64 r = bit_rank1(mark_bits, i, b);
        while (!b) {  // the marks line of the next row is fetched while its step reads the BWT
            i = lf(i);
            if (k++ >= h.s)
                lost_walk();
            hint(mark_bits + i / LB);
            r = bit_rank1(mark_bits, i, b);
        }
        return (sample(r) + k) % h.n;
    }

    // Backward search that stops early: once the rows left are few and many pattern bytes remain, locate those rows and
    // compare the rest of the pattern with text.bin directly.
    struct Hits {
        u64 lo = 0, hi = 0;  // exact row range (direct == false)
        bool direct = false;
        std::vector<u64> pos;   // verified text positions of full matches (direct == true)
        std::vector<u32> docs;  // and the event of each, where it is known
        u64 count() const { return direct ? pos.size() : hi - lo; }
    };
    // no separators in q: it lies within an event
    static bool in_event(const u8* q, size_t m) { return !memchr(q, 0xFF, m) && !memchr(q, 0xFA, m); }
    // the rows [lo, hi) of q[k, m)
    struct End {
        u64 lo, hi;
        size_t k;
    };
    // known: an end of q to go on from, or null
    Hits search(const u8* q, size_t m, bool early = true, const End* known = nullptr) const {
        Hits H;
        if (m == 0) {
            H.hi = h.n;
            return H;
        }
        const auto& ns = cost::rows_or_steps();
        const bool ev = early && row_events && !text.z && in_event(q, m);
        const bool an = anchors && cost::LONG_PATTERN + 8 >=
                                       anchors.min_length();  // with an.bin long strings are found there before this
        u64 lo = 0, hi = 0;
        size_t k0 = m;
        if (known) {
            lo = known->lo;
            hi = known->hi;
            k0 = known->k;
        } else if (starts && !g_on_disk)
            k0 = start(q, m, lo, hi);
        else if (listed && m >= 4 && tables.last3(q, m) >= Listing::FEW) {
            Ends e;
            if (e.open(*this, q, m)) {
                const bool some = e.longest(*this);
                if (e.least.lo >= e.least.hi)
                    return H;
                if (some) {
                    lo = e.best.lo;
                    hi = e.best.hi;
                    k0 = e.skipped + e.from;
                }
            }
        }
        if (k0 == m) {
            const size_t len = tables.find(q, m, lo, hi);
            k0 = m - std::max<size_t>(len, 1);
            if (!len) {
                lo = h.C[q[m - 1]];
                hi = h.C[q[m - 1] + 1];
            }
        }
        if (lo >= hi)
            return H;
        if (k0 == 0) {
            H.lo = lo;
            H.hi = hi;
            return H;
        }
        uint32_t run = 0;
        u64 few = ev ? an ? cost::FEW_ROWS_LONG : cost::FEW_ROWS : 0;
        for (size_t k = k0; k-- > 0;) {
            if (hi - lo <= few && ns.to_events + (hi - lo) * ns.row_event < (k + 1) * ns.step) {
                if (by_events(q, m, k + 1, lo, hi, H.pos)) {
                    H.direct = true;
                    return H;
                }
                few = (hi - lo) / 2;
            }
            const u8 c = q[k];
            if (!occurs(c))
                return H;
            fetch_step(c, lo, hi);
            count_step(c, lo, hi);
            lo += h.C[c];
            hi += h.C[c];
            if (lo >= hi)
                return H;
            run = hi - lo <= 4 ? run + 1 : 0;
            // a locate is ~s LF steps (SA-order samples), so verify only a few rows and only when far more pattern is
            // left; an absent pattern usually ends within a few more steps, so a loose trigger would cost it locates
            // for nothing
            if (early && !row_events &&
                this->early(lo, hi, k, run)) {  // rows [lo, hi) match q[k..m); check q[0..k) in the text
                H.direct = true;
                for (u64 r = lo; r < hi; r++) {
                    u64 p = locate(r);
                    if (p >= k && text.eq(p - k, q, k))
                        H.pos.push_back(p - k);
                }
                std::sort(H.pos.begin(), H.pos.end());
                return H;
            }
        }
        H.lo = lo;
        H.hi = hi;
        return H;
    }
    // rows [lo, hi) match q[k..m), and a step back costs about 500 ns: when it is faster, finds all occurrences of q in
    // the text of the events of these rows. q must lie within an event
    bool by_events(const u8* q, size_t m, size_t k, u64 lo, u64 hi, std::vector<u64>& pos) const {
        const u64 r = hi - lo;
        const auto& ns = cost::rows_or_steps();
        const double most = k * (double)ns.step - (double)ns.to_events;
        uint32_t d[cost::FEW_ROWS + 8];
        row_events.docs(lo, hi, d);
        std::sort(d, d + r);
        const size_t nd = std::unique(d, d + r) - d;
        double t = 0;
        for (size_t i = 0; i < nd; i++)
            hint(doc_start + d[i]);
        const auto end = [&](u64 x) {
            return x + 1 < h.ndocs ? doc_start[x + 1] : h.n - 1;
        };
        for (size_t i = 0; i < nd; i++) {
            const u64 n = end(d[i]) - doc_start[d[i]];
            t += ns.event_open +
                 std::min(n / cost::SCAN_BYTES_PER_NS, grams && n > cost::BIG_EVENT ? cost::BIG_EVENT_NS : 1e18);
            if (t > most)
                return false;
        }
        pos.clear();
        in_events(q, m, d, nd, pos);
        return true;
    }
    // all places of q, which holds no separator, in the texts of nd events, added to pos; in order for ascending events
    void in_events(const u8* q, size_t m, const uint32_t* d, size_t nd, std::vector<u64>& pos) const {
        const auto end = [&](u64 x) {
            return x + 1 < h.ndocs ? doc_start[x + 1] : h.n - 1;
        };
        constexpr size_t AHEAD = 32;
        // Of a longer event only parts are read. On a disk one long read is faster than what tells the parts, unless
        // the events are so long together that the read itself takes longer than a wait
        u64 big = cost::BIG_EVENT;
        if (g_on_disk) {
            u64 all = 0;
            for (size_t i = 0; i < nd; i++)
                hint(doc_start + d[i]);
            for (size_t i = 0; i < nd; i++)
                all += end(d[i]) - doc_start[d[i]];
            if (all <= cost::LISTED_MOST_PAGES * 4096)
                big = std::max(big, all);
        }
        for (size_t i = 0; i < std::min(nd, AHEAD); i++) {
            const u8* p = text.addr(doc_start[d[i]]);
            hint(p);
            hint(p + 64);
        }
        const auto f = [&](size_t i) {
            return h.C[q[i] + 1] - h.C[q[i]];
        };
        size_t a = 0, b = m - 1;
        for (size_t i = 1; i < m; i++)
            if (f(i) < f(a))
                a = i;
        if (a == b)
            b = 0;
        for (size_t i = 0; i < m; i++)
            if (i != a && f(i) < f(b))
                b = i;  // the two rarest bytes
        const __m512i A = _mm512_set1_epi8((char)q[a]), Z = _mm512_set1_epi8((char)q[b]);
        if (g_on_disk && text.parts.size() == 1)
            for (size_t i = 0; i < nd; i++)
                hint_pages(text.addr(doc_start[d[i]]), std::min(end(d[i]) - doc_start[d[i]], big));
        all_asked();
        std::string own;
        std::vector<std::pair<u64, u64>> part;
        for (size_t i = 0; i < nd; i++) {
            if (i + AHEAD < nd) {
                if (i + 2 * AHEAD < nd)
                    hint(doc_start + d[i + 2 * AHEAD]);
                const u8* p = text.addr(doc_start[d[i + AHEAD]]);
                hint(p);
                hint(p + 64);
            }
            const u64 at = doc_start[d[i]], n = end(d[i]) - at;
            if (n < m)
                continue;
            const u8* p = text.addr(at);
            if (text.parts.size() > 1 && std::upper_bound(text.base.begin(), text.base.end(), at) !=
                                             std::upper_bound(text.base.begin(), text.base.end(), at + n - 1)) {
                own.clear();
                text.copy(at, n, own);
                p = (const u8*)own.data();
            }
            part.assign(1, {0, n - m + 1});
            if (grams && n > big && m >= 3 && q[0] != 0xFF) {
                narrow(*grams, q, m, d[i], n - 1, part);
                for (auto& x : part) {
                    x.first++;
                    x.second++;
                }
            }  // (the text starts after the separator)
            for (auto& [from, e] : part)
                hint_pages(p + from, e + m - 1 - from);
            for (auto& [from, e] : part)
                for (u64 x = from; x < e; x += 64) {
                    const u64 l = e - x;
                    const __mmask64 in = l >= 64 ? ~0ULL : (1ULL << l) - 1;
                    __mmask64 y = _mm512_mask_cmpeq_epi8_mask(in, _mm512_maskz_loadu_epi8(in, p + x + a), A);
                    if (!y)
                        continue;
                    y = _mm512_mask_cmpeq_epi8_mask(y, _mm512_maskz_loadu_epi8(in, p + x + b), Z);
                    for (; y; y &= y - 1) {
                        const u64 w = x + (u64)__builtin_ctzll(y);
                        if (!memcmp(p + w, q, m))
                            pos.push_back(at + w);
                    }
                }
        }
    }
    // On a disk: q by listed.bin. Not listed: most strings that do not occur have 8 bytes that do not either. The
    // events of the others are among those of the rows that the string and its ends can only be in, and few events are
    // in several such ranges of rows; q is looked for in the texts of these. false: nothing known
    bool by_list(const u8* q, size_t m, Listing::Hit& x, Hits& H) const {
        std::vector<u64>& pos = H.pos;
        if (!listed || !Listing::fits(q, m))
            return false;
        x = listed.find(q, m);
        if (x.found || x.lo >= x.hi)
            return true;
        if (!row_events || text.z)
            return false;
        constexpr size_t ENDS = 3;
        std::vector<Span> v{{x.lo, x.hi}};
        const size_t step = m / (ENDS + 1);
        const bool ends = x.hi - x.lo > cost::LISTED_FEW_ROWS && m >= 8;
        for (size_t i = 1; ends && i <= ENDS; i++)  // all that may be read next, in one round
            listed.ask(q + i * step, m - i * step);
        if (x.hi - x.lo <= cost::LISTED_MOST_ROWS)
            row_events.ask(x.lo, x.hi - x.lo);
        if (typos && m >= 8) {
            ask_eights(*typos, q, m);
            if (!eights_occur(*typos, q, m)) {
                x.lo = x.hi;
                return true;
            }
        }
        if (ends) {
            for (size_t i = 1; i <= ENDS; i++) {
                const Listing::Hit y = listed.find(q + i * step, m - i * step);
                v.push_back({y.lo, y.hi});
                if (y.lo >= y.hi) {
                    x.lo = x.hi;
                    return true;
                }
            }
        }
        const auto rows = [](const Span& x) {
            return x.second - x.first;
        };
        std::sort(v.begin(), v.end(), [&](const Span& a, const Span& b) { return rows(a) < rows(b); });
        while (!v.empty() && rows(v.back()) > cost::LISTED_MOST_ROWS)
            v.pop_back();
        if (v.empty())
            return false;
        std::vector<uint32_t> d, all, both;
        docs_of(v.data(), v.size(), all);
        const uint32_t* from = all.data();
        for (size_t i = 0; i < v.size(); i++) {
            std::vector<uint32_t> e(from, from + rows(v[i]));
            from += e.size();
            std::sort(e.begin(), e.end());
            e.erase(std::unique(e.begin(), e.end()), e.end());
            both.clear();
            std::set_intersection(d.begin(), d.end(), e.begin(), e.end(), std::back_inserter(both));
            d.swap(i ? both : e);
        }
        for (u32 e : d)
            hint_pages(doc_start + e, 16);
        all_asked();
        u64 pages = 0;
        for (u32 e : d)
            pages += 1 + ((e + 1 < h.ndocs ? doc_start[e + 1] : h.n - 1) - doc_start[e]) / 4096;
        if (pages > cost::LISTED_MOST_PAGES)
            return false;
        pos.clear();
        in_events(q, m, d.data(), d.size(), pos);
        H.docs.clear();
        for (u64 p : pos)
            H.docs.push_back(
                *(std::upper_bound(d.begin(), d.end(), p, [&](u64 p, u32 e) { return p < doc_start[e]; }) - 1));
        return true;
    }
    // events of places in the text
    void docs_at(std::vector<u64>& p) const {
        const size_t n = p.size();
        const auto b = [&](size_t i) {
            return doc_start + doc_hint[std::min<u64>(p[i] >> 20, doc_hint.size() - 1)];
        };
        if (g_on_disk)
            for (size_t i = 0; i < n; i++)
                hint_pages(b(i), (doc_hint[std::min<u64>((p[i] >> 20) + 1, doc_hint.size() - 1)] -
                                  doc_hint[std::min<u64>(p[i] >> 20, doc_hint.size() - 1)] + 1) *
                                     8);
        for (size_t i = 0; i < n; i++) {
            if (i + 16 < n)
                hint(&doc_hint[p[i + 16] >> 20]);
            if (i + 8 < n) {
                const u64* a = b(i + 8);
                hint(a);
                const u64* e = doc_start + doc_hint[std::min<u64>((p[i + 8] >> 20) + 1, doc_hint.size() - 1)];
                hint(a + (e - a) / 2);
                hint(a + (e - a) / 4);
                hint(a + (e - a) * 3 / 4);
            }
            p[i] = doc_of(p[i]);
        }
    }
    // full matches among rows [lo, hi) that match q[k..m): positions p - k with q[0..k) == T[p-k..p)
    u64 verify(const u8* q, size_t k, u64 lo, u64 hi, std::vector<u64>* pos = nullptr) const {
        u64 c = 0;
        for (u64 r = lo; r < hi; r++) {
            u64 p = locate(r);
            if (p >= k && text.eq(p - k, q, k)) {
                c++;
                if (pos)
                    pos->push_back(p - k);
            }
        }
        return c;
    }
    // (not with a zstd text store: a check would decompress a block, slower than the remaining LF steps). run = pattern
    // bytes consumed since the range got small: a pattern absent from the shard usually empties within a few more bytes
    // (median 2-4 on FineWeb-Edu), far cheaper than the locates, so the check waits early_delay() bytes.
    // row i sampled? slot = its sample index
    inline const u8* marks_of(u64 i, uint32_t& a, uint32_t& n)
        const {  // low bytes of the sampled rows of the 256 rows around i; a = slot of the first (0: relative)
        if (bwt.marks) {
            bwt.block_runs(i);  // (compares it, on a disk)
            const RunLengthBwt::Marks* m = (const RunLengthBwt::Marks*)bwt.block_start(i);
            return m->find((i >> 8) & 3, a, n);
        }
        a = mark_count[i >> 8];
        n = mark_count[(i >> 8) + 1] - a;
        return mark_low + a;
    }
    inline bool sampled(u64 i, u64& slot) const {
        if (mark_count || bwt.marks) {
            uint32_t a, n;
            const u8* mark_low = marks_of(i, a, n);
            const __m512i v = _mm512_set1_epi8((char)(i & 255));
            for (uint32_t j = 0; j < n; j += 64) {
                const __mmask64 in = n - j >= 64 ? ~0ULL : (1ULL << (n - j)) - 1;
                const __mmask64 m = _mm512_mask_cmpeq_epi8_mask(in, _mm512_maskz_loadu_epi8(in, mark_low + j), v);
                if (m) {
                    slot = a + j + (u64)__builtin_ctzll(m);
                    return true;
                }
            }
            return false;
        }
        u64 b;
        slot = bit_rank1(mark_bits, i, b);
        return b;
    }
    // text positions of rows [lo, hi), the LF walks of all rows advanced together one tree level at a time with the
    // next line prefetched, so their cache misses overlap (locate() walks one row: one dependent miss after another)
    void locate_many(u64 lo, u64 hi, std::vector<u64>& out) const {
        std::vector<u64> rows;
        for (u64 r = lo; r < hi; r++)
            rows.push_back(r);
        locate_rows(rows, out);
    }
    // locate_rows for the run-length index with compact marks. Neighboring rows with the same byte before them stay
    // neighbors after an LF step, and in repetitive text most do so for many steps: a group of up to 64 rows (mask:
    // those still to locate) takes one step with the reads of one row, and splits where the bytes differ. Up to G
    // groups advance together, each step in three waits (mark counts and block pointer; marks and block; counts of the
    // byte).
    void locate_runs(const u64* rows, size_t n, u64* out) const {
        struct Gr {
            u64 row, mask;
            uint32_t base, k;
        };  // row + j is slot base + j of out
        struct Ch {
            u64 row, mask, in;
            uint32_t base, k;
            u8 c;
        };  // a part of a group before its step
        const size_t G = g_params.locate_groups;
        static thread_local std::vector<Gr> wait, act;
        static thread_local std::vector<Ch> ch;
        wait.clear();
        act.clear();
        for (size_t e = n; e > 0;) {  // groups of consecutive rows, first ones on top
            size_t a = e - 1;
            while (a > 0 && rows[a - 1] + 1 == rows[a] && e - a < 64)
                a--;
            wait.push_back({rows[a], e - a == 64 ? ~0ULL : (1ULL << (e - a)) - 1, (uint32_t)a, 0});
            e = a;
        }
        auto take = [&](const Gr& g) {
            act.push_back(g);
            if (mark_count)
                hint(mark_count + (g.row >> 8));
            hint(bwt.pointer_of(g.row));
        };
        while (!act.empty() || !wait.empty()) {
            while (act.size() < G && !wait.empty()) {
                const Gr g = wait.back();
                wait.pop_back();
                take(g);
            }
            for (size_t x = 0; x < act.size(); x++) {
                Gr& g = act[x];
                const uint32_t top = 63 - __builtin_clzll(g.mask), o = (uint32_t)(g.row & 255);
                if (o + top > 255) {  // within one 256-row block of the marks (and so one block of runs)
                    const uint32_t w = 256 - o;
                    const u64 hi = g.mask >> w, lo = g.mask & ((1ULL << w) - 1);
                    wait.push_back({g.row + w, hi, g.base + w, g.k});
                    g.mask = lo;
                }
                if (mark_count)
                    hint(mark_low + mark_count[g.row >> 8]);
                bwt.fetch_block(g.row);
            }
            ch.clear();
            for (Gr& g : act) {
                if (!g.mask)
                    continue;
                uint32_t a, e;
                const u8* lo8 = marks_of(g.row, a, e);
                const uint32_t o = (uint32_t)(g.row & 255);
                for (uint32_t y = 0; y < e; y += 64) {  // sampled rows of the group
                    const uint32_t left = e - y;
                    const __mmask64 in = left >= 64 ? ~0ULL : (1ULL << left) - 1;
                    const __m512i v =
                        _mm512_sub_epi8(_mm512_maskz_loadu_epi8(in, lo8 + y),
                                        _mm512_set1_epi8((char)o));  // offset in the group, wraps for rows before it
                    __mmask64 m = _mm512_mask_cmplt_epu8_mask(in, v, _mm512_set1_epi8(64));
                    if (!m)
                        continue;
                    for (; m; m &= m - 1) {
                        const uint32_t t = (uint32_t)__builtin_ctzll(m);
                        const int j = (int)lo8[y + t] - (int)o;
                        if (j < 0 || !(g.mask >> j & 1))
                            continue;
                        g.mask &= ~(1ULL << j);
                        const u64 sl = (u64)a + y + t;
                        hint(samp.p + sl * h.sb);
                        out[g.base + j] = sl << 16 | g.k;
                    }
                }
                if (!g.mask)
                    continue;
                const u8* b = bwt.block_runs(g.row);
                const uint32_t nr = RunLengthBwt::runs_of(b);
                const u8* H = b + 4 + 2 * ((const uint16_t*)b)[1];
                const uint32_t bo = (uint32_t)(g.row & (bwt.block_rows - 1));
                auto put = [&](uint32_t f, u64 part, u8 c, u64 in) {
                    ch.push_back({g.row + f, part, in, g.base + f, g.k, c});
                    bwt.ask_prefix(g.row + f, c);
                };
                if (nr == 0xFFFF) {
                    while (g.mask) {
                        const uint32_t f = (uint32_t)__builtin_ctzll(g.mask);
                        const u8 c = H[bo + f];
                        uint32_t t = f + 1;
                        while (t < 64 && (g.mask >> t & 1) && H[bo + t] == c)
                            t++;
                        const u64 part = (g.mask >> f) & (t - f == 64 ? ~0ULL : (1ULL << (t - f)) - 1);
                        put(f, part, c, RunLengthBwt::count_raw(H, bo + f, c));
                        g.mask &= ~(part << f);
                    }
                } else {
                    RunLengthBwt::Lengths tmp;
                    const u8* L = tmp.get(b, H, nr);
                    uint32_t at, f = (uint32_t)__builtin_ctzll(g.mask), k = RunLengthBwt::find_run(L, nr, bo + f, at);
                    while (true) {
                        const uint32_t end = at + L[k] + 1u - bo;  // the run holds rows [f, end) of the group
                        const u64 part = (g.mask >> f) & (end - f >= 64 ? ~0ULL : (1ULL << (end - f)) - 1);
                        put(f, part, H[k], RunLengthBwt::count_runs(H, L, k, H[k]) + (bo + f - at));
                        g.mask &= ~(part << f);
                        if (!g.mask)
                            break;
                        f = (uint32_t)__builtin_ctzll(g.mask);
                        while (at + L[k] + 1u <= bo + f)
                            at += L[k++] + 1u;
                    }
                }
            }
            act.clear();
            for (const Ch& c : ch) {
                if (c.k >= h.s)
                    lost_walk();
                const Gr g{h.C[c.c] + bwt.head(c.c, c.row) + c.in, c.mask, c.base, c.k + 1};
                if (act.size() < 2 * G)
                    take(g);
                else
                    wait.push_back(g);
            }
        }
        for (size_t x = 0; x < n; x++) {
            if (x + 16 < n)
                hint(samp.p + (out[x + 16] >> 16) * h.sb);
            out[x] = (sample((out[x] >> 16)) + (out[x] & 0xFFFF)) % h.n;
        }
    }
    void locate_rows(const std::vector<u64>& rows, std::vector<u64>& out) const {
        if ((mark_count || bwt.marks) && h.s < 65536) {
            out.resize(rows.size());
            locate_runs(rows.data(), rows.size(), out.data());
            return;
        }
        locate_singly(rows, out);
    }
    // The same while an index is built (marks.bin, or samples too far apart for locate_runs): every row walks on its
    // own, all in turn, so that their waits for memory overlap
    void locate_singly(const std::vector<u64>& rows, std::vector<u64>& out) const {
        enum Phase { AT_ROW, MARKS_FETCHED, POINTER_FETCHED, BLOCK_FETCHED, COUNTS_FETCHED };
        struct Walk {
            u64 row, steps, slot;
            Phase phase;
            u8 c = 0;
            u64 in = 0;
        };
        std::vector<Walk> act;
        out.assign(rows.size(), 0);
        const auto fetch_marks = [&](u64 row) {
            if (mark_count)
                hint(mark_count + (row >> 8));
            else
                hint(mark_bits + row / LB);
        };
        for (size_t x = 0; x < rows.size(); x++) {
            act.push_back({rows[x], 0, x, AT_ROW});
            fetch_marks(rows[x]);
        }
        while (!act.empty()) {
            for (size_t j = 0; j < act.size();) {
                Walk& a = act[j];
                if (a.phase == AT_ROW && mark_count) {
                    hint(mark_low + mark_count[a.row >> 8]);
                    a.phase = MARKS_FETCHED;
                } else if (a.phase == AT_ROW || a.phase == MARKS_FETCHED) {
                    u64 sl;
                    if (sampled(a.row, sl)) {
                        out[a.slot] = (sample(sl) + a.steps) % h.n;
                        a = act.back();
                        act.pop_back();
                        continue;
                    }
                    hint(bwt.pointer_of(a.row));
                    a.phase = POINTER_FETCHED;
                } else if (a.phase == POINTER_FETCHED) {
                    bwt.fetch_block(a.row);
                    a.phase = BLOCK_FETCHED;
                } else if (a.phase == BLOCK_FETCHED) {
                    a.c = bwt.sym_in(a.row, a.in);
                    bwt.ask_prefix(a.row, a.c);
                    a.phase = COUNTS_FETCHED;
                } else {
                    a.row = h.C[a.c] + bwt.head(a.c, a.row) + a.in;
                    if (a.steps++ >= h.s)
                        lost_walk();
                    a.phase = AT_ROW;
                    fetch_marks(a.row);
                }
                j++;
            }
        }
    }
    // positions of up to k occurrences among rows [lo, hi): sampled rows first (within the first g_params.snip_scan
    // rows), then the first other rows, located together
    void positions(u64 lo, u64 hi, size_t k, std::vector<u64>& pos) const {
        pos.clear();
        const u64 e = std::min(hi, lo + g_params.snip_scan);
        if (mark_count || bwt.marks) {
            for (u64 b = lo >> 8; b << 8 < e && pos.size() < k; b++) {
                uint32_t a, n;
                const u8* m = marks_of(b << 8, a, n);
                for (uint32_t x = 0; x < n && pos.size() < k; x++) {
                    const u64 r = b << 8 | m[x];
                    if (r >= lo && r < e)
                        pos.push_back(sample((u64)(a + x)) % h.n);
                }
            }
        } else {
            for (u64 i = lo; i < e && pos.size() < k;) {  // marks words, set bits in [i, e)
                const Line& l = mark_bits[i / LB];
                const u64 o = i % LB, wi = o >> 6;
                u64 w = l.w[wi] >> (o & 63);
                const u64 span = std::min<u64>(64 - (o & 63), e - i);
                if (span < 64)
                    w &= (1ULL << span) - 1;
                while (w && pos.size() < k) {
                    const u64 r = i + __builtin_ctzll(w);
                    w &= w - 1;
                    u64 b, sl = bit_rank1(mark_bits, r, b);
                    pos.push_back(sample(sl) % h.n);
                }
                i += span;
            }
        }
        if (pos.size() >= k || pos.size() >= hi - lo)
            return;
        // not enough sampled rows: locate the first rows that are not sampled
        std::vector<u64> rows, p;
        for (u64 r = lo; r < hi && pos.size() + rows.size() < k; r++) {
            u64 sl;
            if (r < e && sampled(r, sl))
                continue;
            rows.push_back(r);
        }
        locate_rows(rows, p);
        pos.insert(pos.end(), p.begin(), p.end());
    }
    // For a partial length: try the extension, then the prefix. Check
    // the bytes in either case, with the full search as the fallback.
    bool partial_key(const u8* q, u32 m, Listing::Hit& x) const {
        const u64 shorter = starts.h->lens & ((1ULL << m) - 1);
        if (!shorter)
            return false;
        const u32 L = 63 - __builtin_clzll(shorter);
        const u64 whole = Starts::hash(q, m), prefix = Starts::hash(q, L);
        const u8* const a = starts.line(whole);
        const u8* const b = starts.line(prefix);
        hint(a);
        hint(b);
        const auto test = [&](u32 at) {
            listed.fetch_at(at);
            return listed.find_at(at, q, m, x);
        };
        return starts.each(whole, a, test) || starts.each(prefix, b, test);
    }
    // q in listed.bin, or nothing found
    Listing::Hit list_find(const u8* q, size_t m) const {
        if (!listed || !Listing::fits(q, m))
            return {};
        if (starts && m <= Listing::SHORT && starts.h->lens >> m & 1) {
            Listing::Hit x;
            const u64 g = Starts::hash(q, (u32)m);
            const u8* const y = starts.line(g);
            hint(y);
            starts.each(g, y, [&](u32 at) {
                listed.fetch_at(at);
                return listed.find_at(at, q, (u32)m, x);
            });
            return x;
        }
        const Listing::Coded c(*listed.h, q, (u32)m);
        Listing::Hit x;
        if (starts && m >= Starts::FROM && !g_on_disk) {
            u32 a = 0;
            while (starts.len[a] > m)
                a++;
            const u64 g = Starts::hash(q, starts.len[a]);
            const u8* const y = starts.line(g);
            hint(y);
            if (const u32 at = starts.place(g, y); at != Starts::NONE) {
                listed.fetch_at(at);
                by_beginning(c, starts.len[a], at, x);
            }
        } else
            listed.look(c, listed.page_of(c, 0), x);
        return x;
    }
    // The slot of q, longer than the strings of listed.bin, if it has at least T occurrences, its count, and one of
    // them. Exact: the pattern equals the text at the node's position, and its length lies in the node's span, both
    // checked whatever the hashes say. Null: not found (fewer than T occurrences, too deep, or a hash collision),
    // nothing known.
    HeavyTree::Hit ht_find(const u8* q, size_t m, u64& cnt, u64& pos) const {
        return text.z && !text.z->events ? nullptr : tree.find(q, m, cnt, pos, [&](u64 at) {
            if (g_on_disk)
                text.fetch(at);
            return text.eq(at, q, m);
        });
    }
    // The number of the record in ev.bin of a string with at least T occurrences, and its count. NO_RECORD: nothing
    // known. A record: distinct documents, distinct groups (sessions), the newest 10 documents
    u32 record_of(const u8* q, size_t m, u64& cnt) const {
        if (Listing::fits(q, m)) {
            const Listing::Hit x = list_find(q, m);
            cnt = x.hi - x.lo;
            return x.record;
        }
        u64 pos;
        u32 record;
        if (tree.record_of && tree.deep.cap && (!text.z || text.z->events) && tree.deep.bytes == h.n &&
            tree.deep.find(q, m, cnt, record, [&](u64 at) {
                if (at > text.end() || m > text.end() - at)
                    return false;
                if (g_on_disk)
                    text.fetch(at);
                return text.eq(at, q, m);
            }))
            return record;
        const auto z = tree.record_of ? ht_find(q, m, cnt, pos) : nullptr;
        return z ? tree.record_of[z.index] : Listing::NO_RECORD;
    }
    // The records of n strings whose numbers of rows are known, side by side: one with few rows has none.
    // string(i): (its text, its rows); put(i, number) for those with a record
    template <class S, class F> void records_of(size_t n, S string, F put) const {
        if (!tree.record_of || !n)
            return;
        const auto fits = [&](const std::string& x) {
            return listed && Listing::fits((const u8*)x.data(), x.size());
        };
        listed_of(
            n,
            [&](size_t i) {
                const auto [x, rows] = string(i);
                return std::make_pair((const u8*)x->data(), rows < tree.header->T || !fits(*x) ? 0 : x->size());
            },
            true,
            [&](size_t i, const Listing::Hit& x) {
                if (x.record != Listing::NO_RECORD)
                    put(i, x.record);
            });
        for (size_t i = 0; i < n; i++) {
            const auto [x, rows] = string(i);
            u64 count;
            if (rows >= tree.header->T && !fits(*x))
                if (const u32 r = record_of((const u8*)x->data(), x->size(), count); r != Listing::NO_RECORD)
                    put(i, r);
        }
    }
    // put(i, hit) for those of n strings that are listed; string(i): its bytes and length, 0: not this one. The waits
    // for memory of several overlap. sure: they are known to be listed. Else those whose beginning starts.bin does not
    // have are left out at once
    template <class S, class F> void listed_of(size_t n, S string, bool sure, F put) const {
        constexpr u32 N = Listing::TOGETHER;
        const bool from = starts && !g_on_disk;
        Listing::Coded c[N];
        Listing::End v[N];
        struct {
            u64 hash;
            const u8 *line, *q;
            u32 m, L, at;  // L: its longest beginning that starts.bin can have, and the place there
        } b[N];
        size_t of[N];
        u32 k = 0;
        for (size_t i = 0; i <= n; i++) {
            if (k == N || (i == n && k)) {
                if (from) {
                    for (u32 j = 0; j < k; j++)
                        if ((b[j].at = b[j].L ? starts.place(b[j].hash, b[j].line) : Starts::NONE) != Starts::NONE)
                            listed.fetch_at(b[j].at);
                    for (u32 j = 0; j < k; j++) {
                        const bool there = b[j].at != Starts::NONE;
                        if (!there && !sure)
                            continue;
                        c[j] = Listing::Coded(*listed.h, b[j].q, b[j].m);
                        if (!(there && by_beginning(c[j], b[j].L, b[j].at, v[j].hit)) && sure)
                            listed.look(c[j], listed.page_of(c[j], 0), v[j].hit);
                    }
                } else {
                    for (u32 j = 0; g_on_disk && j < k; j++)
                        listed.page_of(c[j], 0);
                    listed.look(v, k);
                }
                for (u32 j = 0; j < k; j++)
                    if (v[j].hit.found)
                        put(of[j], v[j].hit);
                k = 0;
            }
            if (i == n)
                break;
            const auto [q, m] = string(i);
            if (!m)
                continue;
            b[k].q = q;
            b[k].m = (u32)m;
            if (from)
                v[k].hit = {};
            else {
                c[k] = Listing::Coded(*listed.h, q, (u32)m);
                v[k] = {c[k], 0};
            }
            b[k].L = 0;
            for (u32 a = 0; from && a < starts.nlen && !b[k].L; a++)
                if (starts.len[a] <= m)
                    b[k].L = starts.len[a];
            if (b[k].L) {
                b[k].hash = Starts::hash(q, b[k].L);
                hint(b[k].line = starts.line(b[k].hash));
            }
            of[k++] = i;
        }
    }
    const EvRec* ht_events(const u8* q, size_t m, u64& cnt, EvRec& local) const {
        const u32 r = record_of(q, m, cnt);
        return r == Listing::NO_RECORD ? nullptr : tree.at(r, local);
    }
    // one place of q, which is listed
    u64 place(const u8* q, size_t m, const Listing::Hit& x) const {
        if (x.place)
            return Listing::five(x.place);
        const u64 row = x.lo;
        if (!row_events || text.z || !in_event(q, m))
            return locate(row);
        std::vector<uint32_t> d;
        std::vector<u64> pos;
        docs_of(row, row + 1, d);
        in_events(q, m, d.data(), 1, pos);
        return pos.at(0);
    }
    // Not for a string with the end of the last event (0xFA): this byte is not in the text that the table was made
    // from, and so neither are the anchors with it. The backward search finds it
    bool an_fits(const u8* q, size_t m) const {
        return anchors && (!text.z || text.z->events) && m >= anchors.min_length() && q[m - 1] != 0xFA;
    }
    // all occurrences of a long pattern whose rarest anchor has few entries
    bool an_rare(const u8* q, size_t m, std::vector<u64>& pos) const {
        if (!an_fits(q, m))
            return false;
        Anchors::Run a, b;
        anchors.probe(q, m, a, b);
        return a.n <= g_params.anchor_few && an_check(q, m, a, b, pos, g_params.anchor_few);
    }
    // occurrences among the entries of r1; a second anchor's entries must hold the position r2.off - r1.off further on.
    // false: too many to check
    bool an_check(const u8* q, size_t m, const Anchors::Run& r1, const Anchors::Run& r2, std::vector<u64>& pos,
                  u64 most) const {
        pos.clear();
        g_params.last_state = 1;
        g_params.last_candidates = 0;
        if (!r1.n)
            return true;
        if (r1.n > anchors.header->lim) {
            g_params.last_state = 2;
            g_params.last_candidates = r1.n;
            return false;
        }
        if (r1.n == 1) {  // most strings that are found here
            if (r1.first >= r1.off && r1.first - r1.off + m <= text.end()) {
                g_params.last_candidates = 1;
                const u64 p = r1.first - r1.off;
                if (text.z)
                    text.ask(p, m);
                else
                    for (size_t y = 0; y < std::min<size_t>(m, 2048); y += 64)
                        hint(text.addr(p) + y);
                if (text.eq(p, q, m))
                    pos.push_back(p);
            }
            return true;
        }
        static thread_local std::vector<u64> c, first, second;
        c.clear();
        r1.get(first);
        const bool two = r1.n > 3 && r2.n <= anchors.header->lim && r2.n < 32 * r1.n;
        const int64_t d = (int64_t)r2.off - r1.off;
        if (two)
            r2.get(second);
        size_t z = 0;
        for (const u64 p : first) {
            if (two) {
                while (z < second.size() && (int64_t)second[z] < (int64_t)p + d)
                    z++;
                if (z == second.size() || (int64_t)second[z] != (int64_t)p + d)
                    continue;
            }
            if (p < r1.off || p - r1.off + m > text.end())
                continue;
            c.push_back(p - r1.off);
        }
        g_params.last_candidates = c.size();
        if (c.size() > most) {
            g_params.last_state = 2;
            return false;
        }
        // the lines of the next candidates are fetched while one is compared: about 8 KB ahead
        const size_t len = std::min<size_t>(m, 2048), far = std::max<size_t>(1, 128 / (len / 64 + 2));
        size_t x = 0;
        const auto more = [&](size_t e) {
            for (; x < std::min(c.size(), e); x++) {
                if (text.z) {
                    text.ask(c[x], m);
                    continue;
                }
                const u8* p = text.addr(c[x]);
                for (size_t y = 0; y < len; y += 64)
                    hint(p + y);
                hint(p + len - 1);
            }
        };
        for (size_t i = 0; i < c.size(); i++) {
            more(i + far);
            if (text.eq(c[i], q, m))
                pos.push_back(c[i]);
        }
        return true;
    }
    inline bool early(u64 lo, u64 hi, size_t k, uint32_t run) const {
        return !text.z && hi - lo <= 4 && run >= g_params.early_delay && k >= (hi - lo) * 2 * h.s;
    }

    // the document of pos lies among those starting in pos's mark_count of text: a binary search in one or two pages of
    // doff.bin
    inline u64 doc_of(u64 pos) const {
        const u64 b = pos >> 20;
        if (g_on_disk && b + 1 < doc_hint.size())
            hint_pages(doc_start + doc_hint[b], (doc_hint[b + 1] - doc_hint[b] + 1) * 8);
        if (b + 1 >= doc_hint.size())
            return (u64)(std::upper_bound(doc_start, doc_start + h.ndocs, pos) - doc_start) - 1;
        return (u64)(std::upper_bound(doc_start + doc_hint[b], doc_start + doc_hint[b + 1], pos) - doc_start) - 1;
    }

    // adds the events of the places in H
    template <class V> void docs_of(const Hits& H, V& d) const {
        d.insert(d.end(), H.docs.begin(), H.docs.end());
        if (!H.docs.empty())
            return;
        std::vector<u64> at(H.pos);
        docs_at(at);
        d.insert(d.end(), at.begin(), at.end());
    }
    // For consumers which immediately tally IDs, set bits or sort the complete list.
    void docs_bag(const Span* v, size_t n, std::vector<uint32_t>& out) const {
        if (!row_events)
            return docs_of(v, n, out);
        u64 count = 0;
        for (size_t j = 0; j < n; j++)
            count += v[j].second - v[j].first;
        out.resize(count + 8);
        row_events.bag(v, n, out.data());
        out.resize(count);
    }
    // events of the rows of n ranges, in the order of the rows
    void docs_of(const Span* v, size_t n, std::vector<uint32_t>& o) const {
        u64 t = 0;
        for (size_t i = 0; i < n; i++)
            t += v[i].second - v[i].first;
        if (row_events) {
            o.resize(t + 8);
            row_events.docs(v, n, o.data());
            o.resize(t);
            return;
        }
        static thread_local std::vector<u64> r, p;
        r.clear();
        for (size_t i = 0; i < n; i++)
            for (u64 x = v[i].first; x < v[i].second; x++)
                r.push_back(x);
        locate_rows(r, p);
        o.resize(t);
        for (u64 i = 0; i < t; i++)
            o[i] = (uint32_t)doc_of(p[i]);
    }
    // the event of every row, in the order of the rows, repeated when an event has several: rows [lo, hi), or a list in
    // any order; on T threads. Works without rows.bin too, through locate_rows
    void docs_of(u64 lo, u64 hi, std::vector<uint32_t>& o, int T = 1) const {
        docs_split(hi > lo ? hi - lo : 0, o, T,
                   [&](u64 a, u64 e, std::vector<Span>& v) { v.push_back({lo + a, lo + e}); });
    }
    void docs_of(const std::vector<u64>& rows, std::vector<uint32_t>& o, int T = 1) const {
        docs_split(rows.size(), o, T, [&](u64 a, u64 e, std::vector<Span>& v) {
            for (; a < e; a++)
                if (!v.empty() && v.back().second == rows[a])
                    v.back().second++;
                else
                    v.push_back({rows[a], rows[a] + 1});
        });
    }
    // of the rows number a to e of several ranges; at: how many come before each range, and all
    void docs_part(const std::vector<Span>& v, const std::vector<u64>& at, u64 a, u64 e, std::vector<uint32_t>& o,
                   bool unordered = false) const {
        std::vector<Span> w;
        o.clear();
        if (a >= e)
            return;
        for (size_t i = std::upper_bound(at.begin(), at.end(), a) - at.begin() - 1; i < v.size() && at[i] < e; i++) {
            const u64 l = std::max(a, at[i]), h = std::min(e, at[i + 1]);
            if (l < h)
                w.push_back({v[i].first + l - at[i], v[i].first + h - at[i]});
        }
        if (unordered)
            docs_bag(w.data(), w.size(), o);
        else
            docs_of(w.data(), w.size(), o);
    }
    template <class F> void docs_split(u64 n, std::vector<uint32_t>& o, int T, F spans) const {
        const u64 step = row_events ? 16384 : 512;
        if (n <= step) {
            std::vector<Span> v;
            if (n)
                spans(0, n, v);
            docs_of(v.data(), v.size(), o);
            return;
        }
        o.resize(n);
        par(T, (n + step - 1) / step, [&](size_t i, int) {
            static thread_local std::vector<Span> v;
            static thread_local std::vector<uint32_t> d;
            const u64 a = i * step;
            {
                const u64 e = std::min(n, a + step);
                v.clear();
                spans(a, e, v);
                docs_of(v.data(), v.size(), d);
                std::copy(d.begin(), d.end(), o.begin() + a);
            }
        });
    }

    // places in the text of the string q with rows [lo, hi), in the order of the text; hi - lo < 2^32. With rows.bin
    // the texts of its events are searched: no position samples are read
    void places(const u8* q, size_t m, u64 lo, u64 hi, std::vector<u64>& pos, int T = 1) const {
        pos.clear();
        if (lo >= hi)
            return;
        if (!row_events || text.z || memchr(q, 0xFF, m) || memchr(q, 0xFA, m)) {
            std::vector<u64> r(hi - lo), p;
            for (u64 i = lo; i < hi; i++)
                r[i - lo] = i;
            const u64 G = 512, n = (r.size() + G - 1) / G;
            pos.resize(r.size());
            Disk::Team team;
#pragma omp parallel for schedule(dynamic, 1) num_threads(T) if (T > 1 && n > 1)
            for (u64 g = 0; g < n; g++) {
                const Disk::Team::Part pages{team};
                const std::vector<u64> a(r.begin() + g * G, r.begin() + std::min<u64>(r.size(), g * G + G));
                std::vector<u64> b;
                locate_rows(a, b);
                std::copy(b.begin(), b.end(), pos.begin() + g * G);
            }
            std::sort(pos.begin(), pos.end());
            return;
        }
        std::vector<uint32_t> d;
        docs_of(lo, hi, d, T);
        std::sort(d.begin(), d.end());
        d.erase(std::unique(d.begin(), d.end()), d.end());
        const size_t G = 64, n = (d.size() + G - 1) / G;
        std::vector<std::vector<u64>> part(n);
        Disk::Team team;
#pragma omp parallel for schedule(dynamic, 1) num_threads(T) if (T > 1 && n > 1)
        for (size_t g = 0; g < n; g++) {
            const Disk::Team::Part pages{team};
            in_events(q, m, &d[g * G], std::min(G, d.size() - g * G), part[g]);
        }
        for (auto& x : part)
            pos.insert(pos.end(), x.begin(), x.end());
    }

    struct Snip {
        u64 doc, pos, needle_off;
        std::string text, meta;
    };
    Snip snippet(u64 row, u64 qlen, u64 ctx) const { return snippet_at(locate(row), qlen, ctx); }
    // where the metadata of event d start and end
    std::pair<u64, u64> meta_of(u64 d) const {
        const u64 a = meta_start[d], b = meta_start[d + 1];
        if (a > b || b > meta.end())
            throw std::runtime_error("invalid metadata extent");
        return {a, b};
    }
    // the metadata line of event d with its line break, after what is in out
    void meta_line(u64 d, std::string& out) const {
        if (meta_runs)
            return meta_runs.line(meta, d, out);
        const auto [a, e] = meta_of(d);
        meta.copy(a, e - a, out);
    }
    Snip snippet_at(u64 pos, u64 qlen, u64 ctx) const {
        Snip s;
        s.pos = pos;
        s.doc = doc_of(s.pos);
        u64 ds = doc_start[s.doc] + 1, de = s.doc + 1 < h.ndocs ? doc_start[s.doc + 1] : h.n - 1;
        u64 a = std::max(ds, s.pos >= ctx ? s.pos - ctx : 0), b = std::min(de, s.pos + qlen + ctx);
        if (a < b)
            text.copy(a, b - a, s.text);
        s.needle_off = s.pos - a;
        meta_line(s.doc, s.meta);
        if (!s.meta.empty())
            s.meta.pop_back();  // the line break
        return s;
    }
};

}  // namespace ilogs_search
