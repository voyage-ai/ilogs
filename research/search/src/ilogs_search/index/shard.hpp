// Shard: the text index of one segment (FM-index over the text of its events), for exact search of any byte string:
// the rows of a string (find, search), the places in the text of rows (locate, places), the events of rows (docs_of)
// and the text around a place (snippet_at).
//
// The text T of a segment: each event as 0xFF + its bytes, then one 0xFA at the end (neither byte occurs in UTF-8).
// A row is a suffix of T in sorted order; the rows of a string are those of the suffixes that start with it.
// Files of a segment that this header reads (each has its own header for the layout):
//   hdr.bin   Header                                   wt.bin    the BWT in runs (bwt.hpp)
//   samp.bin  text positions of the sampled rows       doff.bin  u64 start in T of every event
//   text and metadata (text.hpp), moff.bin: u64 start of every event's metadata line
//   optional: q3.bin, q8.bin (tables.hpp), starts.bin (starts.hpp), ht.bin, ev.bin, mx.bin (tree.hpp), an.bin
//   (anchors.hpp), rows.bin (rows.hpp)
#pragma once
#include "core/costs.hpp"
#include "core/crew.hpp"
#include "index/anchors.hpp"
#include "index/bwt.hpp"
#include "index/header.hpp"
#include "index/listed.hpp"
#include "index/marks.hpp"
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
    Region wt, samp, doff, moff, marks;
    Shelf shelf;
    RunLengthBwt bwt;  // over wt.bin
    TextStore text, meta;
    const u64* doc_start = nullptr;   // doff.bin: where each event starts in the text (its 0xFF byte)
    const u64* meta_start = nullptr;  // moff.bin: ndocs + 1 offsets into the metadata
    Array<uint32_t> doc_hint;  // [b] = first event that starts after byte b << 20 (made when the index is opened)
    // Which rows have their text position in samp.bin. A finished index keeps this inside the blocks of the BWT
    // (bwt.marks). While an index is built it is in mk8.bin (ilogs_compact) or, before that, in marks.bin
    // (ilogs_build2)
    const uint32_t* mark_count = nullptr;  // mk8.bin: sampled rows before each 256 rows, then
    const u8* mark_low = nullptr;          // the low 8 bits of every sampled row
    const Line* mark_bits = nullptr;       // marks.bin: one bit per row
    // optional files
    PrefixTables tables;
    Starts starts;
    HeavyTree tree;
    Listing listed;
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

    void open(const std::string& d, bool ram, bool text_only = switches().text_only) {
        dir = d;
        read_header(d);
        if (text_only) {
            open_text(ram);
            doff.open_file(d + "/doff.bin", ram);
            moff.open_file(d + "/moff.bin", ram);
            hint_pages(doff.p, doff.n);
            doc_start = (const u64*)doff.p;
            meta_start = (const u64*)moff.p;
            make_doc_hint();
            return;
        }
        wt.open_file(d + "/wt.bin", ram);
        samp.open_file(d + "/samp.bin", ram);
        open_text(ram);
        doff.open_file(d + "/doff.bin", ram);
        moff.open_file(d + "/moff.bin", ram);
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
        doc_start = (const u64*)doff.p;
        if (!shelf) {
            hint_pages(doff.p, doff.n);  // read whole when an index is opened without open.bin
            make_doc_hint();
        }
        meta_start = (const u64*)moff.p;
        if (!switches().no_rows)
            row_events.open(d + "/rows.bin", ram, h.n, h.ndocs);
        if (!row_events || !wt.on_disk || row_events.first_piece.size() != row_events.h->lines / RowTab::PER + 2)
            row_events.first_piece = {};
        if (!switches().no_starts)
            starts.open(d + "/starts.bin", ram, h.n);
        if (tree.record_of)
            listed.open(d + "/listed.bin", ram, h.n);
        if (listed && listed.h->records != ((const EvHeader*)tree.events_file.p)->records)
            throw std::runtime_error("listed.bin does not belong to ev.bin " + d);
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
            throw std::runtime_error("hdr " + dir);
        fclose(f);
        if (h.magic != MAGIC)
            throw std::runtime_error("bad magic " + dir);
        if (h.arity != 1 || h.samp_mode != 1)
            throw std::runtime_error(
                "index layout that is no longer read (build it again with ilogs_search/builders/add.py): " + dir);
        if (!h.samp_unit)
            h.samp_unit = 1;  // headers written before this field have padding there
    }

    // Text and metadata: zstd blocks (text.zix, meta.zix), or the prepared parts that parts.txt names, or one file each
    void open_text(bool ram) {
        const std::string& d = dir;
        FILE* pf = fopen((d + "/parts.txt").c_str(), "r");
        const bool zt = access((d + "/text.zix").c_str(), F_OK) == 0, zm = access((d + "/meta.zix").c_str(), F_OK) == 0;
        if (zt)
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
            while (fscanf(pf, "%llu %llu %4095s", &tb, &mb, path) == 3) {
                if (!zt)
                    tx.push_back({tb, std::string(path) + ".text"});
                if (!zm)
                    me.push_back({mb, std::string(path) + ".meta"});
            }
            // text.bin: the texts of all parts in one file, which is mapped at once, where the parts would have to
            // be copied to follow each other in memory
            const std::string one = d + "/text.bin";
            if (tx.size() > 1 && !tx[0].first && access(one.c_str(), F_OK) == 0 &&
                file_size(one) == tx.back().first + file_size(tx.back().second))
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
    inline void count_step(u8 c, u64& lo, u64& hi) const {
        lo = bwt.rank(c, lo);
        hi = bwt.rank(c, hi);
    }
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
        bool rare = false;
        if (starts && !text.z && m >= 4) {
            u32 L;
            Starts::Hit z;
            if (starts.find(q, m, L, z, [&](const Starts::Hit& x, u32 l) { return text.eq(x.at, q + m - l, l); })) {
                lo = z.lo;
                hi = lo + z.n;
                return m - L;
            }
            rare = g_on_disk && tables.q8 && starts.all_from(tables.q8->thresh) && tables.last3(q, m) < Starts::MOST;
        }
        if (const size_t len = tables.find(q, m, lo, hi, rare))
            return m - len;
        lo = h.C[q[m - 1]];
        hi = h.C[q[m - 1] + 1];
        return m - 1;
    }

    // [lo, hi) of rows whose suffix starts with q
    inline std::pair<u64, u64> find(const u8* q, size_t m) const {
        if (m == 0)
            return {0, h.n};
        if (listed && Listing::fits(q, m))
            if (const Listing::Hit x = listed.find(q, m); x.found || x.lo >= x.hi)
                return x.found ? std::make_pair(x.lo, x.hi) : std::pair<u64, u64>(0, 0);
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
    inline u64 sample(u64 slot) const { return get_sample(samp.p + slot * h.sb, h.sb) * h.samp_unit; }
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
    bool parts_fit(const u8* q, size_t m) const {
        return m >= cost::LONG_PATTERN && starts && row_events && !text.z && !memchr(q, 0xFF, m) && !memchr(q, 0xFA, m);
    }
    Hits search(const u8* q, size_t m, bool early = true, bool part = true) const {
        Hits H;
        if (m == 0) {
            H.hi = h.n;
            return H;
        }
        u64 lo, hi;
        const bool ev = early && row_events && !text.z && !memchr(q, 0xFF, m) && !memchr(q, 0xFA, m);
        const bool an = anchors && cost::LONG_PATTERN + 8 >=
                                       anchors.min_length();  // with an.bin long strings are found there before this
        if (part && !an && ev && parts_fit(q, m) && by_part(q, m, H.pos)) {
            H.direct = true;
            return H;
        }
        const size_t k0 = start(q, m, lo, hi);
        if (lo >= hi)
            return H;
        if (k0 == 0) {
            H.lo = lo;
            H.hi = hi;
            return H;
        }
        uint32_t run = 0;
        const auto& ns = cost::rows_or_steps();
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
            listed.page_of(q + i * step, m - i * step);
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
    // a long string: of some parts of it the one with the fewest rows is looked up, and q in the events of these rows.
    // false: too many, pos empty
    bool by_part(const u8* q, size_t m, std::vector<u64>& pos) const {
        constexpr u32 N = cost::PARTS;
        const u32 L = starts.len[0], n = (u32)std::min<size_t>(N, 2 + (m - L) / 12);
        size_t end = m;
        u64 least = ~0ULL, g[N], y[N];
        for (u32 i = 0; i < n; i++) {
            const size_t e = m - (m - L) * i / (n - 1);
            g[i] = Starts::hash(q + e - L, L);
            y[i] = reduce(g[i], starts.h->lines);
            hint(starts.S + 64 * y[i]);
        }
        for (u32 i = 0; i < n; i++) {
            const u64 c = starts.guess(g[i], y[i]);
            if (c < least) {
                least = c;
                end = m - (m - L) * i / (n - 1);
            }
            if (!c)
                break;
        }  // not listed: rare
        if (least > 4 * cost::FEW_ROWS)
            return false;
        u64 lo, hi;
        size_t k = start(q, end, lo, hi);
        u64 few = cost::FEW_ROWS;
        for (u32 st = 0; lo < hi; st++) {
            const u64 r = hi - lo;
            if (r <= few && cost::TO_EVENTS_NS + r * cost::ROW_EVENT_NS < m * cost::STEP_NS) {
                if (by_events(q, m, m, lo, hi, pos))
                    return true;
                few = r / 2;
            }
            if (!k || st >= cost::PART_STEPS)
                return false;
            bstep(q[--k], lo, hi);
        }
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
            const RunLengthBwt::Marks* m = (const RunLengthBwt::Marks*)bwt.block_start(i);
            const uint32_t q = (uint32_t)(i & (bwt.block_rows - 1)) >> 8, f = q ? m->q[q - 1] : 0;
            a = m->base + f;
            n = m->q[q] - f;
            return m->lo + f;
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
                const uint32_t nr = ((const uint16_t*)b)[0];
                const u8* H = b + 4 + 2 * ((const uint16_t*)b)[1];
                const uint32_t bo = (uint32_t)(g.row & (bwt.block_rows - 1));
                auto put = [&](uint32_t f, u64 part, u8 c, u64 in) {
                    ch.push_back({g.row + f, part, in, g.base + f, g.k, c});
                    hint(bwt.supers + ((g.row + f) / RSB) * 256 + c);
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
                    const u8* L = H + nr;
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
                    hint(bwt.supers + (a.row / RSB) * 256 + a.c);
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
    // Count of q if it has at least T occurrences, and one of them. Exact: the pattern equals the text at the node's
    // position, and its length lies in the node's span, both checked whatever the hashes say. false: not found (fewer
    // than T occurrences, too deep, or a hash collision), nothing known.
    const HtSlot* ht_find(const u8* q, size_t m, u64& cnt, u64& pos) const {
        return text.z ? nullptr : tree.find(q, m, cnt, pos, [&](u64 at) {
            if (g_on_disk)
                text.fetch(at);
            return text.eq(at, q, m);
        });
    }
    bool ht_count(const u8* q, size_t m, u64& cnt, u64& pos) const { return m >= 2 && ht_find(q, m, cnt, pos); }
    // Events of a string with at least T occurrences, stored with its node: distinct documents, distinct groups
    // (sessions), the newest 10 documents
    const EvRec* record(const HtSlot* z) const { return tree.record(z); }
    const EvRec* ht_events(const u8* q, size_t m, u64& cnt) const {
        u64 pos;
        if (!tree.record_of)
            return nullptr;
        if (listed && tree.header->T >= Listing::MANY && Listing::fits(q, m)) {  // on a disk
            const Listing::Hit x = listed.find(q, m);
            cnt = x.hi - x.lo;
            return x.found && x.record != Listing::NO_RECORD ? tree.at(x.record) : nullptr;
        }
        return tree.record(ht_find(q, m, cnt, pos));
    }
    // Not for a string with the end of the last event (0xFA): this byte is not in the text that the table was made
    // from, and so neither are the anchors with it. The backward search finds it
    bool an_fits(const u8* q, size_t m) const {
        return anchors && !text.z && m >= anchors.min_length() && q[m - 1] != 0xFA;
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
        static thread_local std::vector<u64> c;
        c.clear();
        const bool two = r1.n > 3 && r2.n <= anchors.header->lim && r2.n < 32 * r1.n;
        const int64_t d = (int64_t)r2.off - r1.off;
        for (u32 y = 0, z = 0, ze = two ? r2.n : 0; y < r1.n; y++) {
            const u64 p = r1.at(y);
            if (two) {
                while (z < ze && (int64_t)r2.at(z) < (int64_t)p + d)
                    z++;
                if (z == ze || (int64_t)r2.at(z) != (int64_t)p + d)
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
    void docs_part(const std::vector<Span>& v, const std::vector<u64>& at, u64 a, u64 e,
                   std::vector<uint32_t>& o) const {
        std::vector<Span> w;
        o.clear();
        if (a >= e)
            return;
        for (size_t i = std::upper_bound(at.begin(), at.end(), a) - at.begin() - 1; i < v.size() && at[i] < e; i++) {
            const u64 l = std::max(a, at[i]), h = std::min(e, at[i + 1]);
            if (l < h)
                w.push_back({v[i].first + l - at[i], v[i].first + h - at[i]});
        }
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
#pragma omp parallel for schedule(dynamic, 1) num_threads(T) if (T > 1 && n > 1)
            for (u64 g = 0; g < n; g++) {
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
#pragma omp parallel for schedule(dynamic, 1) num_threads(T) if (T > 1 && n > 1)
        for (size_t g = 0; g < n; g++)
            in_events(q, m, &d[g * G], std::min(G, d.size() - g * G), part[g]);
        for (auto& x : part)
            pos.insert(pos.end(), x.begin(), x.end());
    }

    struct Snip {
        u64 doc, pos, needle_off;
        std::string text, meta;
    };
    Snip snippet(u64 row, u64 qlen, u64 ctx) const { return snippet_at(locate(row), qlen, ctx); }
    Snip snippet_at(u64 pos, u64 qlen, u64 ctx) const {
        Snip s;
        s.pos = pos;
        s.doc = doc_of(s.pos);
        u64 ds = doc_start[s.doc] + 1, de = s.doc + 1 < h.ndocs ? doc_start[s.doc + 1] : h.n - 1;
        u64 a = std::max(ds, s.pos >= ctx ? s.pos - ctx : 0), b = std::min(de, s.pos + qlen + ctx);
        if (a < b)
            text.copy(a, b - a, s.text);
        s.needle_off = s.pos - a;
        u64 ms = meta_start[s.doc], me = meta_start[s.doc + 1];
        if (me > ms)
            meta.copy(ms, me - ms - 1, s.meta);  // drop the trailing newline
        return s;
    }
};

}  // namespace ilogs_search
