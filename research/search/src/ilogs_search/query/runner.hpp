// Runner: one query on one segment. Queries over events: conditions on their text (every clause must hold; a clause is
// one of several strings), strings // that must not occur, a regular expression, and a filter on their fields
// (cols.bin, fields.py). Results: the newest k // events, on request the exact number of events and their numbers per
// value of a field. One plan for all: the clause // with the fewest matches (known exactly in microseconds) leads to
// candidate events, everything else is checked on // those. Where the better way depends on where the matches lie, two
// ways take turns with growing budgets, so the time // stays within a small factor of the better one.
#pragma once
#include "core/switches.hpp"
#include <array>
#include <functional>
#include <dlfcn.h>
#include "query/record.hpp"
#include "index/grams.hpp"
#include "index/sets.hpp"
#include "index/typos.hpp"
#include "index/words.hpp"
#include "query/ask.hpp"
#include "query/regex/shapes.hpp"
#include "query/regex/scan.hpp"
#include "query/regex/gaps.hpp"
#include "query/regex/literals.hpp"
#include "query/routes/gate.hpp"
#include "query/routes/newest.hpp"
#include "query/regex/cover.hpp"
#include "query/regex/fixed.hpp"
#include "query/regex/zones.hpp"

namespace ilogs_search {

inline const Grams NOGRAMS;
inline const Sets NOSETS;
struct RxBest;
struct Runner {
    const Shard& s;
    const Cols& C;
    const Query& q;
    int drv = -1;
    u64 n;
    const Grams* G = nullptr;
    const Sets* E = &NOSETS;
    std::vector<std::vector<Needle>> all_n;
    std::vector<Needle> none_n;
    std::vector<u64> occ;
    std::vector<One> got;
    u64 total = 0;            // of the driving clause: matches and stored events per string
    std::vector<u64> occ_of;  // matches of each clause
    Runner(const Shard& s, const Cols& C, const Query& q, const Grams* G = nullptr, const Sets* E = nullptr)
        : s(s), C(C), q(q), n(s.h.ndocs), G(G), E(E ? E : &NOSETS) {
        for (auto& c : q.all) {
            all_n.emplace_back();
            for (auto& x : c)
                all_n.back().push_back(needle(x));
        }
        for (auto& x : q.none)
            none_n.push_back(Needle(x, s.h.C));
    }
    Needle needle(const std::string& x) const;
    struct Th {
        std::string own;
        std::unique_ptr<Regex::Th> re;
        Shared<RxDfa>::P dfa;
        RxGate::Spans at;
        RxScan::Seen seen;
    };
    const std::shared_ptr<Shared<RxDfa>> dfas = std::make_shared<Shared<RxDfa>>();
    struct MatchStarts {
        std::once_flag once;
        RxScan x;
    };
    const std::shared_ptr<MatchStarts> scans = std::make_shared<MatchStarts>();
    struct Counted {
        std::once_flag once;
        RxGaps x;
    };
    const std::shared_ptr<Counted> counted = std::make_shared<Counted>();
    void give_gaps(RxDfa& D) const;
    RxScan::Rate rate() const;
    const RxScan& scan() const;
    mutable std::atomic<u64> rx_since{0};  // cycles: when it looked at a text for the first time (RxScan::Seen)
    bool rx_run(RxDfa& D, u64 d, const u8* p, u64 a, u64 e, u64 n, u64 z, RxScan::Seen& t) const;
    bool rx_spans(RxDfa& D, u64 d, const u8* p, const RxGate::Spans& v, u64 n, u64 z, RxScan::Seen& t) const;
    static constexpr int ROWS = 1 << 20;
    std::vector<std::pair<u64, u64>>
        found;  // the driving clause can be the rows of all matches of the regular expression (rx_rows)
    bool matches(u64 d, const u8* p, u64 len, Th& t, const Gate* g = nullptr, u32 u = 0) const;
    u64 text_end(u64 d) const {
        return d + 1 < n ? s.doc_start[d + 1] : s.text.end() - (s.text.end() == s.h.n ? 1 : 0);
    }
    // bytes of event d, with the separator
    u64 length(u64 d) const { return (d + 1 < n ? s.doc_start[d + 1] : s.h.n) - s.doc_start[d]; }
    const u8* text(u64 d, u64& len, Th& t) const;
    static bool has(const u8* p, u64 n, const Needle& N);
    bool text_ok(u64 d, int skip, Th& t) const;
    bool matches_early(u64 d, u64 most, Th& t) const;
    // sure: events that are known to pass the filter, ascending
    bool passes(u64 d, const std::vector<u32>& sure) const {
        if (!sure.empty() && std::binary_search(sure.begin(), sure.end(), (u32)d))
            return !q.f.dead || !q.f.dead->has(d);
        return q.f.test(d);
    }
    // on a disk: what ok() reads for the events v[i, e), in three rounds
    template <class V> void ask(const V& v, size_t i, size_t e, int skip, const std::vector<u32>& sure = {}) const {
        if (!g_on_disk)
            return;
        e = std::min(e, v.size());
        const bool texts = ((s.text.z && s.text.z->events) || s.text.parts.size() == 1) && reads_text(skip);
        for (size_t j = i; j < e; j++) {
            if (sure.empty() || !std::binary_search(sure.begin(), sure.end(), (u32)v[j]))
                q.f.ask(v[j]);
            if (texts) {
                hint(s.doc_start + v[j]);
                if (s.text.z)
                    hint(s.text.z->events->off + v[j]);
            }
        }
        for (size_t j = i; texts && j < e; j++)
            if (v[j] >= q.f.d0 && v[j] < q.f.d1 && passes(v[j], sure)) {
                if (s.text.z)
                    s.text.z->events->ask_event(v[j], LONG_READ);
                else
                    s.text.ask(s.doc_start[v[j]], std::min<u64>(LONG_READ, length(v[j])));
            }
    }
    static constexpr u64 LONG_READ = 1 << 18;  // bytes of a long text that are asked for at once
    bool reads_text(int skip) const {
        return (q.re && skip != ROWS) || q.fz || !q.none.empty() ||
               (q.re && q.rx && q.re_implies ? 0 : (int)q.all.size()) > (skip >= 0 && skip != ROWS ? 1 : 0);
    }
    bool ok(u64 d, int skip, Th& t, const std::vector<u32>& sure = {}) const {
        return d >= q.f.d0 && d < q.f.d1 && passes(d, sure) && text_ok(d, skip, t);
    }
    const Strs& D() const { return q.all[drv]; }
    u64 dead_with(const std::string& x) const;
    void pick();

    // ---- query/routes/rows.hpp
    bool rows(const std::string& x, u64& lo, u64& hi) const;
    void look_up(const Strs& x, std::vector<std::pair<const std::string*, u32>>* numbers = nullptr) const;
    bool rows(int i, u64& lo, u64& hi) const;
    std::vector<u64> locate_docs(bool in_order = true) const;
    bool back(u64& from, std::vector<u64>& out, int most, double budget) const;
    void newest_fields(u64 from, std::vector<u64>& out, const size_t most) const;
    // the same from the rows of the driving clause: opens the 64 rows with the newest event first. false: budget
    // (seconds) used up; can go on later, also from an older event
    struct Rows {
        struct It {
            u32 m;
            u32 lev;
            u64 b;
            u32 r;
            bool operator<(const It& o) const { return m < o.m; }
        };
        std::vector<It> h;
        std::vector<u64> found, seen;
        bool begun = false;
        size_t batch = 0;
    };
    bool from_rows(Rows& S, const std::vector<std::pair<u64, u64>>& R, u64 from, std::vector<u64>& out, int T,
                   double budget) const;

    // ---- query/routes/lists.hpp
    bool gate_ok(const Gate& g, const Cand& c, int skip, bool sure, Th& t) const;
    template <class F>
    size_t check(const Gate& g, const std::vector<Cand>& v, int skip, bool sure, Th& t, double end, F f,
                 const std::function<bool()>& stop = nullptr) const;
    bool cands(Gate& g, u64 z, u64 lo, u64 hi, std::vector<Cand>& v, const u64* bits = nullptr, int skip = -1) const;
    bool batch(Scan& S, Gate& g, const u64* zs, int k, u64 from, u64 lo, size_t want, double end, std::vector<Cand>& v,
               Th& t, std::vector<u64>& out, u64& to, const std::atomic<size_t>* stop = nullptr, size_t me = 0,
               const std::function<bool(u64)>* ahead = nullptr) const;
    bool newest(Scan& S, Gate& g, u64& from, u64 lo, std::vector<u64>& out, int T, double budget, double spent) const;
    void pf(const Gate& g, const std::vector<Cand>& v, size_t i, size_t n) const;
    bool left_ok(const Scan& S, const Gate& g, const Cand& c, Th& t) const;
    Ranges ranges(const Strs& x) const;

    // ---- query/answers/counts.hpp
    static bool exact_only();
    static bool exact_never();
    double exact_cost(int T) const;
    double in_range() const { return q.f.d1 > q.f.d0 ? (double)(q.f.d1 - q.f.d0) / n : 0; }  // share of the events
    bool sets_sooner(double least) const;                                                    // query/run.hpp
    void exact(Out& o, u64 from) const;

    // ---- query/routes/lists.hpp
    bool walk_sets(u64& from, std::vector<u64>& out, double budget) const;
    void turns(Out& o, u64 from, int T);
    void meet_rare(Out& o, u64 from) const;
    void meet_newest(Out& o, u64 from) const;  // query/routes/meet.hpp
    bool gated(Gate& g, u64& from, std::vector<u64>& out, int T, double budget) const;
    // the lists for the conditions on the text; the pieces of a regular expression are left out where its own lists say
    // more
    mutable std::vector<std::pair<u64, u64>> found_rest;
    Gate lists() const { return lists(G); }
    Gate lists(const Grams* G) const;
    static int rx_off();
    std::vector<std::pair<u64, u64>> ranges() const;
    void rx_drive(u64 steps);
    double sample(const Gate& gate) const;

    // ---- query/answers/scored.hpp
    template <class V> void add_group(V& g, u64 d, const Col& c) const;
    void add_group(Tally& g, u64 d, const Col& c) const { g.add(c.at(d) / q.per); }
    // the k best events for a classifier from the lists over its best events (best.bin), in the order of the scores.
    // most: seconds to spend. false: fewer than k found
    struct BestAt {
        std::unique_ptr<Gate> gate;
        u64 zone = 0;
        size_t read = 0;
        bool over = false;
        Out found;
        Th t;
    };  // where it stopped: a zone and how many of its candidates were read; over: there is nothing to go on with
    bool scored(Out& o, const Col& c, double most, BestAt* at = nullptr) const;
    u64 useful(const Col& c, const u32* events, u64 count) const;
    bool filtered(std::vector<u32>& v, u64 most) const;
    // some events by their value of a number field, a part at a time from the highest: value << 32 | event
    struct Falling {
        std::vector<u32> p;
        std::vector<u8> v;
        std::vector<u64> w, o;
        u32 h[256] = {};
        int top = 256;
        size_t at = 0;
        const bool bytes;
        Falling(const Col& c, std::vector<u32>&& e) : p(std::move(e)), bytes(c.w == 1) {
            const size_t m = p.size();
            if (!bytes) {
                w.resize(m);
                for (size_t i = 0; i < m; i++) {
                    if (i + 32 < m)
                        hint(c.p + (u64)p[i + 32] * c.w);
                    w[i] = (u64)c.at(p[i]) << 32 | p[i];
                }
                return;
            }
            v.resize(m);
            p.resize(m + 64);
            u8* const x = v.data();
            const u32* const d = p.data();
            const u8* const q = c.p;
            for (size_t i = 0; i < m; i++) {
                hint(q + d[i + 48]);
                x[i] = q[d[i]];
            }
            for (size_t i = 0; i < m; i++)
                h[x[i]]++;
            p.resize(m);
        }
        size_t size() const { return p.size(); }
        // about `want` more, those that `cut` leaves, sorted; false: none left
        template <class F> bool next(size_t want, F cut) {
            o.clear();
            if (!bytes) {
                const size_t e = std::min(w.size(), at + want);
                if (at >= e)
                    return false;
                if (e < w.size())
                    std::nth_element(w.begin() + at, w.begin() + e - 1, w.end(), std::greater<u64>());
                o.assign(w.begin() + at, w.begin() + e);
                at = e;
                cut(o);
                std::sort(o.begin(), o.end(), std::greater<u64>());
                return true;
            }
            int lo = top;
            size_t c = 0;
            while (lo > 0 && c < want)
                c += h[--lo];
            if (!c)
                return false;
            const __m512i L = _mm512_set1_epi8((char)lo), H = _mm512_set1_epi8((char)(top - 1));
            o.reserve(c);
            const size_t m = v.size();
            for (size_t i = 0; i < m; i += 64) {
                const __mmask64 in = m - i >= 64 ? ~0ULL : (1ULL << (m - i)) - 1;
                const __m512i x = _mm512_maskz_loadu_epi8(in, &v[i]);
                for (u64 y = _mm512_mask_cmple_epu8_mask(_mm512_mask_cmpge_epu8_mask(in, x, L), x, H); y; y &= y - 1) {
                    const size_t j = i + __builtin_ctzll(y);
                    o.push_back((u64)v[j] << 32 | p[j]);
                }
            }
            top = lo;
            cut(o);
            std::sort(o.begin(), o.end(), std::greater<u64>());
            return true;
        }
    };
    bool best_of(Out& o, Falling& f, int skip, bool tested, double most) const;
    bool scored_rows(Out& o, const Col& c, double most) const;
    bool scored_filter(Out& o, const Col& c, u64 zones, double most) const;
    void give_best(Out& o, std::vector<std::pair<u64, u64>>& best) const;
    bool ranked_best(Out& o, const Col& c);
    void ranked_exact(Out& o, const Col& c);
    bool ranked_lists(Out& o, const Col& c, const Gate& gate, double ex);
    void ranked_rare(Out& o, const Col& c, const std::vector<u64>& cand);
    void ranked_zones(Out& o, const Col& c);
    void ranked(Out& o);
    bool typos_first(Out& o, u64& from, double budget) const;

    // ---- query/answers/counts.hpp
    static void fields(const Filt& f, std::vector<const Col*>& o);
    // a condition on the text: one of the strings x, or none of them (no). v: the stored sets of some, R: the rows of
    // the others, s: their events once they are read
    struct Op {
        bool no = false;
        Strs x;
        std::vector<Sets::View> v;
        std::vector<std::pair<u64, u64>> R;
        EvSet::P s;
        double cost = 0;
        const u8* list = nullptr;
        bool ready() const { return R.empty() || s; }
        bool may(u64 z) const {
            if (s && s->z[z])
                return true;
            for (auto& y : v)
                if (y.count(z))
                    return true;
            return false;
        }
    };
    typedef std::vector<long long> Nums;  // number of events, then per value of the field that is counted
    template <class F> void zones(EvSet* a, bool filter, int T, F f, const Col* gc = nullptr) const;
    u64 zones(const std::vector<Op*>& ops, EvSet::P& a, bool filter, bool last, const Col* gc,
              std::vector<Nums>* g) const;
    void every(u64 b, u64* m) const;
    // ---- query/answers/numbers.hpp
    u64 number(const std::vector<Op*>& ops, bool filter) const;
    bool zone_bits(struct ZoneSum& S, const std::vector<std::vector<struct ZonePart>>& P, size_t yes, u64* m) const;
    static void within(u64 b, u64 lo, u64 hi, u64* m);
    // Places of the values in the numbers per group. Times (a list of hours): 0 comes first, then from the least on
    struct Slots {
        const Runs::List* l = nullptr;
        bool time = false, shared = false;
        u64 per = 1, lo = 0;
        u64 at(u64 x) const { return !time ? x / per : x ? x / per - lo + 1 : 0; }
        u64 value(u64 i) const { return !time ? i : i ? i - 1 + lo : 0; }
    };
    Slots slots(const Col& c) const;
    void add_groups(Nums& g, u64 b, const u64* m, const Col& c, const Slots& S) const;
    bool known(const Filt& f, u64& c) const;
    Op op(bool no, const Strs& x) const;
    Nums meet(std::vector<Op>& ops, const Col* gc, u64 gn, int force, std::string& plan, EvSet::P* keep = nullptr,
              EvSet::P given = nullptr) const;
    void read(EvSet& a, const std::vector<Op*>& ops, bool parts, std::string& plan) const;
    // the same from the numbers per class, for a filter on their fields: of all events (x: null) or those with a
    // string; deleted ones do not count
    struct ByClass {
        std::vector<u8> ok;
        std::vector<u32> of;
    };
    bool by_class(const Col* gc, ByClass& k) const;
    void add_class(const ByClass& k, const Op* x, long long sign, const Col* gc, Nums& o) const;
    Nums tally(std::vector<Op>& ops, const Col* gc, u64 gn, const ByClass& k, int force, std::string& plan) const;
    void by_sets(Out& o, const Col* gc, int force, EvSet::P given = nullptr,
                 const std::function<void(EvSet&, std::string&)>& last = nullptr) const;
    // pieces of an expression with any bytes between them: found one after the other, each only in the parts of an
    // event that can hold it
    struct Seg {
        std::shared_ptr<Rx> rx;
        u64 gap = 0;
        Gate g;
        std::string name;
        std::shared_ptr<RxLit> lit;
        std::shared_ptr<RxScan> scan;  // when it is no RxLit: where it can begin, or null
    };

    // ---- query/regex/order.hpp
    bool segments(const RxAlts& A, const RxAlts::Alt& a, std::vector<Seg>& o) const;
    static std::vector<u32> list(const EvSet& a);
    // those of the events d (ascending) whose text holds the pieces in this order
    struct Work {
        struct Own {
            std::vector<Gate> g;
            std::unique_ptr<RxWalk> f;
            std::vector<RxWalk::Next> next;
            Th t;
            std::vector<Cand> c;
            std::vector<u32> good;
            u32 skip = 0;                                             // see ask_zones
            void open(const std::vector<Seg>& segs, const Work& W) {  // for `walk`, once
                if (f)
                    return;
                f.reset(new RxWalk);
                f->tally = W.tally;
                for (auto& x : segs) {
                    g.push_back(x.g);
                    f->add(x.rx->T, *x.rx->fw, x.gap, x.lit, x.scan);
                }
            }
        };
        std::vector<Own> own;
        std::shared_ptr<RxWalk::Tally> tally = std::make_shared<RxWalk::Tally>();
        Query r;
        std::unique_ptr<Runner> R;
        Gate gate;
        bool made = false;
    };  // kept from call to call
    static std::vector<u32> gather(Work& w);
    std::vector<std::pair<u32, u32>> zones_of(const std::vector<u32>& d) const;
    EvSet::P repeats(const std::vector<Seg>& segs, EvSet& a) const;
    EvSet::P by_strings(const std::vector<Seg>& segs, EvSet& a, u32 sure) const;  // known.hpp
    template <class F> void walk(const std::vector<Seg>& segs, Work& W, int who, u64 z, u64* m, u32 sure, F out) const;
    std::vector<u32> in_order(const std::vector<Seg>& segs, const std::vector<u32>& d, Work& W, u32 sure) const;
    template <class M> void ask_zones(Work::Own& w, size_t first, bool back, size_t k, M map) const;
    template <class M, class F>
    void read_texts(Work::Own& o, const std::vector<Seg>* segs, u32 sure, const Runner& R, size_t k, M map,
                    F out) const;
    u32 ask_words(u64 a, const u64* in, u32 to, u64 most) const;
    template <class V> void ask_starts(const V& d) const {  // on a disk: where the texts of these events are
        Round r;
        for (size_t i = 0; i < d.size() && g_on_disk; i++)
            r.add(&s.doc_start[d[i]], 16);
        r.send();
    }
    void ask_events(const std::vector<u32>& d, size_t a, size_t e) const;
    bool zone_map(const EvSet& a, u64 z, u64* m) const;
    template <class A, class F, class R>
    void put_zones(const EvSet& a, EvSet& o, int T, Work& W, A ask, F f, R read) const;
    // blocks of 512 bytes (disk_reads): 16 pages. To wait for so many takes less time than rounds cost for a run of
    // events that are in memory
    static constexpr long FEW_READS = 128;
    static constexpr u64 TOGETHER = 8192;  // events and lists that a thread reads together from a disk (texts.hpp)
    bool texts_in_rounds() const;
    template <class V, class F, class O> void in_runs(size_t k, int T, Work& W, V events, F read, O one) const;
    void in_order(const std::vector<Seg>& segs, const EvSet& a, Work& W, u32 sure, EvSet& out) const;
    void make(Work& W) const;
    std::vector<u32> holds(const std::vector<u32>& d, Work& W) const;
    void holds(const EvSet& a, Work& W, EvSet& out) const;
    // ---- A regular expression through the rows of its matches (rxset.hpp): of what is found completely, all events;
    // of the rest, those that hold every atom are candidates and are read
    typedef std::vector<std::pair<u64, u64>> Rs;
    struct RxPlan {
        bool tried = false, ok = false;
        RxAlts A;
        std::vector<std::unique_ptr<RxCover>> cov;
        std::vector<std::string> names;  // of the covers' parts of the expression
        std::unordered_map<std::string, int> cover_of;
        // An alternative that is not known completely. c: seconds and covers (-1: the driving clause) whose events hold
        // all of its matches; whole: the cover of all of it
        struct Need {
            std::vector<std::pair<double, int>> c;
            int seg = -1, whole = -1;
            EvSet::P may;         // events that may match and are not in `got`: those in the rows of
            std::vector<int> by;  // these covers
            u32 sure = 0;
        };
        std::vector<Need> need;
        std::vector<int> open;               // alternatives that are read as a whole
        std::vector<std::vector<Seg>> segs;  // the pieces of the others, and
        std::vector<u32> held;               // which of these (bits) the candidates hold for certain
        Rs yes, own;                         // rows of matches; rows of the driving clause
        double cost = 0;                     // seconds for all sets
        u64 ny = 0;
        std::vector<Work> work;
        double event_s = 0;  // to read one of the events that are left; 0: not measured
        EvSet::P got;        // for counts: events of rows of matches that were looked up already (rx_largest)
        // for counts. Y: events that match, M and chains: that may
        EvSet::P Y, M;
        struct Chain {
            int seg;
            EvSet::P m;
            u32 sure;
        };
        std::vector<Chain> chains;
    };
    mutable RxPlan P;
    // What all ways of one search know of the alternatives that are read as a whole, so that none does it again
    struct RxKnown {
        std::vector<int> open;  // (RxPlan::open)
        bool shared = false;    // there are several ways: which events were read, and which of them match
        EvSet::P read, good;
        // for much text to read: covers that take steps for as long as that may save time (rx_deep)
        bool tried = false, can = false, done = false;
        std::vector<std::unique_ptr<RxCover>> cov;
        double spent = 0, due = 0;           // seconds: so far, and what all reading so far allows it
        double rate = cost::RX_DEEP_READ_S;  // seconds per byte of the texts, at best
        EvSet::P all;  // done: the events that match, and perhaps others that the filter leaves out
        bool may() const { return !done && (!tried || can); }
    };
    mutable std::shared_ptr<RxKnown> rx_knows;
    RxKnown& rx_known() const {
        if (!rx_knows || rx_knows->open != P.open) {
            rx_knows.reset(new RxKnown());
            rx_knows->open = P.open;
        }
        return *rx_knows;
    }

    // ---- query/regex/rows.hpp
    static bool TRACE();
    static u64 rx_few();
    bool rx_plan(u64 steps, u64 follow, double limit = 1e9) const;
    int rx_cover(int root, u64 most, double limit, bool again = false) const;
    int rx_whole(const RxAlts::Alt& a, u64 steps, double limit, double end, RxPlan::Need& m) const;
    void rx_grow(int i, double steps, u64 few, double most = 2e6) const;
    bool rx_largest(int i, u64 few, const RxAlts::Alt& a, RxPlan::Need& m) const;
    bool rx_many(const RxAlts::Alt& a) const;
    u64 rx_common(const RxAlts::Alt& a) const;
    double rx_threads() const;
    double rx_taste(const EvSet& a) const;
    std::vector<u8> filter_zones() const;
    u64 size(EvSet& a) const;
    void join(EvSet& a, EvSet& b) const;
    void both(EvSet& a, const EvSet& b) const;
    void less(EvSet& a, const EvSet& b) const;
    u32 holds_piece(const RxPlan::Need& m, int i) const;
    void rx_sets() const;
    static int shape_off();
    double to_read(double events) const;
    bool shape_first() const;
    mutable bool quick = false;       // a plan without rx_largest, only to see whether there is much to read
    mutable EvSet* shaped = nullptr;  // while a plan is made: the events that the shapes of words leave
    bool rx_runs(EvSet::P& Y, EvSet::P& M) const;  // query/regex/longest.hpp
    bool rx_words(EvSet::P& Y, EvSet::P& M, double left, double most, double secs) const;
    double read_s(EvSet& a) const;
    bool rx_shapes(EvSet::P& Y, EvSet::P& M, double left, double most, double secs) const;
    void shape_sets(EvSet& Y, EvSet* M) const;
    bool shape_plan() const;
    bool runs_decide() const;
    void shape_rest() const;
    bool shape_newest(const EvSet& Y, const EvSet* M, u64& from, std::vector<u64>& top, int T, double budget) const;
    Work& work(int i) const;
    void rx_read_or_follow(EvSet& a, EvSet& out) const;
    void rx_check(EvSet& a) const;
    void rx_check_best(EvSet& a) const;  // the same, or only for the highest scores
    void rx_take(EvSet& a) const;
    EvSet::P rx_all() const;
    // An expression next to a filter that leaves few events: those are read, unless a plan shows that its rows take
    // less. No plan takes much longer than what it can save
    mutable double read_all = 1e300;
    mutable bool fields_first = false;  // seconds on one thread to read all events that pass the filter, about; they
    double rx_reading(double events) const;
    double passing() const;
    bool rx_by_cost(u64 steps, u64 follow, int force) const;
    bool few_pass() const;
    bool rx_newest_fields(Out& o) const;
    bool rx_few_with_pieces(Out& o, const Col* gc) const;
    bool by_rx(Out& o, const Col* gc, int force) const;
    static Rs merged(Rs v);
    // all candidates per alternative (its place in P.segs, -1: another, SURE: they match), ascending: each set of rows
    // after the first only keeps those that it holds too
    typedef std::map<int, std::vector<u32>> Candidates;
    Candidates rx_candidates(size_t most = ~0ULL, double each = 1e-6) const;
    Rs rx_rows_of(int cover) const;
    void rx_keep(std::vector<u32>& d, const Rs& rows) const;
    template <class F> static std::vector<u32> judge(const Candidates& by, F read);
    std::vector<u32> rx_read(int id, const std::vector<u32>& d) const;
    double rx_read_seconds(const std::vector<u32>& d, double than = 1e300) const;
    double rx_try(const std::vector<u32>& d, u64 bytes, std::vector<u32>& read, std::vector<u32>& good) const;
    bool rx_deep(double most) const;
    // the newest events, and those with the highest scores (rxturns.hpp)
    void rx_turns(Out& o, u64& from);
    bool rx_ranked(Out& o, const Col& c, bool best_first);
    template <class F> std::vector<u32> rx_judge_best(const Candidates& by, F read) const;
    RxBest* best = nullptr;  // of a count that only looks for the highest scores (best.hpp): takes the matches
    bool rx_count(Out& o, const Col* gc) const;
    u64 groups_raw(const Col& c) const { /* largest value + 1 */
        u64 m = c.values.size();
        if (c.values.empty())
            for (auto& z : C.zone.at(q.group))
                m = std::max(m, z.second / q.per + 1);
        return m;
    }
    u64 groups_of(const Col& c) const;
    void newest_of(const EvSet& a, u64 from, std::vector<u64>& out) const;
    void newest(Out& o, Gate& gate, u64& from, bool all, bool force);
    void complete();
    bool alone_rx() const;

    // ---- query/run.hpp
    // What the stages of run() share: what the query asks for, which ways are open, how far the newest are found.
    struct Plan {
        const Col* group = nullptr;  // the field to count by
        bool all = false;            // every match is needed: a count or groups
        bool plain = false;          // one string, no filter, few deleted events
        bool sets = false;           // the stored sets of events can count
        bool alone = false;          // the driving clause is the only condition on the text
        bool table = false;          // rows.bin, the lists and the newest per block are there
        // tests (ILOGS_PLAN): 1: always the lists, 2: also prove first; 3 to 6: ways to count (by_sets); 3: the newest
        // from the events of the rows only, 4: from the lists only, 5: both in turns, 6, 7: 5 after the newest per
        // value (near.hpp), 7: with no time for it. ILOGS_SMALL=1: threads for the smallest work
        int force = 0;
        bool exact = false;   // the filter leaves a few zones, and their sets are the fastest way
        bool later = false;   // it leaves a few zones: after the stored events, are the sets the fastest way?
        u64 from = 0;         // the newest events are found down to this one
        bool stored = false;  // stored_newest ran
        double traced = 0;    // time of the last trace line
        Th t0;
    };
    // seconds to find every match: from the rows without and with rows.bin, or by reading the events
    struct CountCosts {
        double rows, rows_fast, reading;
    };
    // how count_all goes through the zones
    struct ZoneCount {
        bool parts, located, sure;  // through the lists; only events of the rows; the lists need no reading
        const EvSet* set;
        const u64* bits;  // the events of the rows
        u64 zone_events;
    };
    void run(Out& o);
    void run_ranked(Out& o);
    static void no_match(Out& o);
    void trace(Plan& p, const char* what) const;
    bool excluded_by_none() const;
    void shape(Plan& p) const;
    bool rare(Plan& p, Out& o, double on_disk = cost::RARE_ON_DISK);
    u64 stored_events(const Plan& p, Out& o, std::vector<u64>& d, std::vector<u32>& sure) const;
    void stored_newest(Plan& p, Out& o, u32 few);
    bool regex_first(Plan& p, Out& o);
    bool shapes_before_rows(int force) const;
    bool rx_by_rows(const Plan& p) const;
    bool counts_and_newest(const Plan& p, Out& o);
    bool nothing_passes(const Plan& p) const;
    bool regex_newest(Plan& p, Out& o);
    void lists_and_rows_in_turns(Plan& p, Gate& gate, Out& o);
    void back_or_rows(Plan& p, Out& o);
    void newest_events(Plan& p, Gate& gate, Out& o);
    CountCosts count_costs(const Plan& p) const;
    bool count_by_lists(Plan& p, Gate& gate, const CountCosts& c, double& work);
    template <class Add>
    void count_zone(const ZoneCount& zc, u64 z, Gate& mine, std::vector<Cand>& cands_of_zone, Th& t, long long& c,
                    Add add) const;
    void count_all(Plan& p, Gate& gate, Out& o);
};

inline Needle Runner::needle(const std::string& x) const {
    return !x.empty() && ((u8)x[0] == 0xFF || (u8)x.back() == 0xFF || (u8)x.back() == 0xFA) ? Needle(x, nullptr)
                                                                                            : Needle(x, s.h.C);
}

inline RxScan::Rate Runner::rate() const {
    return [this](const std::string& x) {
        const auto r = s.find((const u8*)x.data(), x.size());
        return (double)(r.second - r.first) / s.h.n;
    };
}

inline const RxScan& Runner::scan() const {
    std::call_once(scans->once, [&] {
        const bool off = switches().no_scan;
        if (!off)
            scans->x.open(q.rx->T, s.h.C, q.rx->behind, rate());
    });
    return scans->x;
}

// for a repeat with a count of LONG or more (RxDfa::run: only when it makes many states)
__attribute__((noinline)) inline void Runner::give_gaps(RxDfa& D) const {
    D.asked = true;
    if (&D.N != &*q.rx->fw)
        return;
    std::call_once(counted->once, [&] { counted->x.prepare(q.rx->T); });
    if (counted->x.on) {
        D.gaps = &counted->x;
        D.many = switches().gaps == 2;
    }
}

// the first texts without the scan: it is made only when there is much to read
// d: the event of the text p
inline bool Runner::rx_run(RxDfa& D, u64 d, const u8* p, u64 a, u64 e, u64 n, u64 z, RxScan::Seen& t) const {
    if (t.of(d))
        D.next_event();
    if (!D.asked)
        give_gaps(D);
    const bool tiny = e - a <= 64;
    if (tiny && z <= e + RxScan::PIECE)  // else it can read far behind e
        return D.run(p, a, e, n, z);
    if (!t.is_late(rx_since)) {
        const bool r = tiny || t.never ? t.walk(D, p, a, e, n, z)
                       : t.more()      ? scan().run(D, p, a, e, n, z, t)
                                       : t.alone(D, p, a, e, n, z);
        if (r || !t.late)
            return r;
    }
    return scan().by_turns(D, p, a, e, n, z, t);
}

// Does a match begin in one of the spans v (ascending) of the event p with n bytes and end before z? A run goes on
// behind its span while a match can still be open; the next one begins where it stopped (RxScan::read_to: why nothing
// is lost), or many spans would read the end of a long event again and again
inline bool Runner::rx_spans(RxDfa& D, u64 d, const u8* p, const RxGate::Spans& v, u64 n, u64 z,
                             RxScan::Seen& t) const {
    u64 done = 0;
    for (auto& x : v) {
        const u64 a = std::max(x.first, done);
        // an empty span is read too, and so is the end of the text: ^$ matches in an event without a byte
        if (a > x.second || (a == x.second && a > x.first && a < n))
            continue;
        if (rx_run(D, d, p, a, x.second, n, z, t))
            return true;
        done = D.N.back ? x.second : D.far;
    }
    return false;
}

inline bool Runner::matches(u64 d, const u8* p, u64 len, Th& t, const Gate* g, u32 u) const {
    if (!q.rx) {
        if (!t.re)
            t.re.reset(new Regex::Th(*q.re));
        return q.re->test(p, len, *t.re);
    }
    if (q.rx->one || q.rx->any || q.rx->never)
        return q.rx->any || (q.rx->one && len > 0);
    if (!t.dfa)
        t.dfa = Shared<RxDfa>::take(dfas, q.T, *q.rx->fw);
    if (!g || !g->rx.on)
        return rx_run(*t.dfa, d, p, 0, len, len, len, t.seen);
    u64 to;
    g->rx.spans(d, u, g->end(u), len, g->part(), p, t.at, &to);
    return rx_spans(*t.dfa, d, p, t.at, len, to, t.seen);
}

// does a match of the expression begin and end in the first `most` bytes of the event?
inline bool Runner::matches_early(u64 d, u64 most, Th& t) const {
    u64 len;
    const u8* p = text(d, len, t);
    if (!t.dfa)
        t.dfa = Shared<RxDfa>::take(dfas, q.T, *q.rx->fw);
    most = std::min(most, len);
    return rx_run(*t.dfa, d, p, 0, most, len, most, t.seen);
}

inline const u8* Runner::text(u64 d, u64& len, Th& t) const {
    const u64 a = s.doc_start[d] + 1, e = text_end(d);
    len = e - a;
    if (g_on_disk && len > LONG_READ && !s.text.z)
        hint_pages(s.text.addr(a), std::min<u64>(len, 64 * LONG_READ));
    if (!s.text.z && e <= s.text.base[s.text.part_of(a) + 1])
        return s.text.addr(a);
    if (s.text.z && s.text.z->events) {
        const auto& x = *s.text.z->events;
        const auto at = x.place(d);
        const u8* p = x.event(d, at) + 1;
        if (!at.coded())
            hint_pages(p, len);
        return p;
    }
    t.own.clear();
    s.text.copy(a, len, t.own);
    return (const u8*)t.own.data();
}

// x occurs in the event; a first byte 0xFF or last byte 0xFF / 0xFA stands for the start or end of the event
inline bool Runner::has(const u8* p, u64 n, const Needle& N) {
    const std::string& x = N.x;
    const size_t a = !x.empty() && (u8)x[0] == 0xFF, z = x.size() > a && ((u8)x.back() == 0xFF || (u8)x.back() == 0xFA),
                 m = x.size() - a - z;
    const char* y = x.data() + a;
    if (!a && !z)
        return N.in(p, n);
    if (m > n)
        return false;
    if (a && z)
        return m == n && !memcmp(p, y, m);
    return !memcmp(a ? p : p + n - m, y, m);
}

// the conditions on the text; skip: clause known to hold
inline bool Runner::text_ok(u64 d, int skip, Th& t) const {
    const bool re = q.re && skip != ROWS;
    if (!reads_text(skip))
        return true;
    if (re && q.rx && q.rx->one && !q.fz && q.none.empty() && q.all.empty())
        return (d + 1 < n ? s.doc_start[d + 1] : s.text.end() - (s.text.end() == s.h.n ? 1 : 0)) - s.doc_start[d] > 1;
    u64 len;
    const u8* p = text(d, len, t);
    hint_pages(p, std::min(len, LONG_READ));
    all_asked();
    for (int c = 0; c < (int)q.all.size(); c++) {
        if (c == skip || (q.re && q.re_implies && (skip >= 0 || q.rx)))
            continue;
        bool any = false;
        for (auto& x : all_n[c])
            if (has(p, len, x)) {
                any = true;
                break;
            }
        if (!any)
            return false;
    }
    for (auto& x : none_n)
        if (x.in(p, len))
            return false;
    if (q.fz && !q.fz->in(p, len))
        return false;
    return !re || matches(d, p, len, t);
}

// deleted events that hold x: stored counts include them
inline u64 Runner::dead_with(const std::string& x) const {
    if (!q.f.dead)
        return 0;
    u64 c = 0;
    Th t;
    const Needle N = needle(x);
    for (u32 d : q.f.dead->list) {
        u64 len;
        const u8* p = text(d, len, t);
        c += has(p, len, N);
    }
    return c;
}

inline void Runner::pick() {
    std::vector<u64> o;
    if (g_on_disk) {  // the strings at the same time, one per thread, as each waits for the disk several times
        std::vector<const std::string*> v;
        for (auto& c : q.all)
            for (auto& x : c)
                if (!x.empty())
                    v.push_back(&x);
        for (auto* x : v)
            if (s.listed && Listing::fits((const u8*)x->data(), x->size()))
                s.listed.ask((const u8*)x->data(), x->size());
        const bool more = v.size() > 1 || !q.none.empty() || q.f.k != Filt::ALL;  // than the number of events
        par((int)std::min<size_t>(v.size(), 16), v.size(), [&](size_t i, int) {
            One y;
            find_one(s, (const u8*)v[i]->data(), v[i]->size(), y);
            if (more && y.common())
                s.tree.ask_record(y.number);
        });
    }  // their pages are in memory for what follows
    for (int c = 0; c < (int)q.all.size(); c++) {
        u64 t = 0;
        o.clear();
        std::vector<One> g(q.all[c].size());
        size_t i = 0;
        std::vector<std::pair<const std::string*, u32>> numbers;  // of the records of some, in the order of the strings
        if (E->h && (q.count || !q.group.empty()))
            look_up(q.all[c], &numbers);  // the sets go by rows: they are needed anyway
        size_t next = 0;
        std::vector<std::pair<const std::string*, One*>> known;  // the strings whose rows are known
        for (auto& x : q.all[c]) {
            One& y = g[i++];
            if (x.empty())
                y.occ = y.H.hi = s.h.n;
            else if (const auto at = q.rows ? q.rows->find(x) : RowsOf::iterator();
                     q.rows && !g_on_disk && at != q.rows->end()) {
                std::tie(y.H.lo, y.H.hi) = at->second;
                y.occ = y.H.count();
                if (next < numbers.size() && numbers[next].first == &x)
                    y.number = numbers[next++].second;
                else
                    known.push_back({&x, &y});
            } else
                find_one(s, (const u8*)x.data(), x.size(), y);
            o.push_back(y.occ);
            t += y.occ;
        }
        s.records_of(
            known.size(), [&](size_t i) { return std::make_pair(known[i].first, known[i].second->occ); },
            [&](size_t i, u32 number) { known[i].second->number = number; });
        occ_of.push_back(t);
        if (drv < 0 || t < total) {
            drv = c;
            total = t;
            occ.swap(o);
            got.swap(g);
        }
    }
}

}  // namespace ilogs_search
