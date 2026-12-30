// Where in a text a match of an expression can begin, 64 places at a time (included by query.hpp after rx.hpp). Every
// match has, a known number of bytes after its first at most, a run of bytes of known sets (of one alternative each):
// [0-9a-f]{8}-[0-9a-f]{4} is 13 of them. The sets of 128 bytes are masks; the same set several times in a row takes a
// few shifts, the rarest piece comes first, and mostly it is the last. Only around what is left the automaton runs,
// which reads classes byte by byte
#pragma once
#include <cmath>
#include "core/types.hpp"
#include "query/regex/automata.hpp"
namespace ilogs_search {
struct RxScan {
    struct Piece {
        u8 set, off, n;
        double p;
    };
    // The bytes of a run that are one letter each, in either case or not: byte i is right where p[i] & keep[i] is
    // to[i]. Two neighbors of them, the rarest, are looked for first: that takes two reads for 64 places
    struct Word {
        alignas(64) u8 to[64] = {}, keep[64] = {};
        u32 len = 0, two = 0;            // of the run; where the two bytes are in it
        bool on = false, whole = false;  // are there two such bytes; are all of them such?
        u64 pair(const u8* p) const {
            const auto at = [&](u32 i) {
                return _mm512_cmpeq_epi8_mask(
                    _mm512_and_si512(_mm512_loadu_si512(p + i), _mm512_set1_epi8((char)keep[i])),
                    _mm512_set1_epi8((char)to[i]));
            };
            return at(two) & at(two + 1);
        }
        bool here(const u8* p, u64 i, u64 n) const {  // at p[i] of the event p with n bytes
            if (i + len > n)
                return false;
            p += i;
            const __mmask64 m = len >= 64 ? ~0ULL : (1ULL << len) - 1;
            return !_mm512_mask_cmpneq_epi8_mask(
                m, _mm512_and_si512(_mm512_maskz_loadu_epi8(m, p), _mm512_load_si512(keep)), _mm512_load_si512(to));
        }
    };
    struct Way {
        std::vector<Piece> v;
        Word word, other_word;
        u32 len = 0;
        bool top = false;  // only at the start of the event (^)
        RxPath to;         // from the start of a match to the run
        // Another run of the same matches, and how far it is from the first: where it is not near, nothing matches
        std::vector<Piece> other;
        RxPath between;
        bool after = false;  // it comes after the first
        u64 apart = 0;       // their starts are so many bytes apart at least
    };
    struct alignas(64) Lut {
        u8 t[256];
    };
    std::vector<Way> w;
    std::vector<Lut> luts;
    u64 behind = 0;
    Lut all;
    bool on = false, narrow = false;  // all: the bytes that a match can have; narrow: not nearly every one, so that a
                                      // match around a place can not go far
    bool brief = false;               // behind a run too, a match can not go far: a long text can be read in pieces
    bool limited = false;             // a match has a length
    static constexpr u64 PIECE = 8192;
    static constexpr double SHORT = 1600;           // cycles, 16 times what the clock takes, about
    static constexpr double TURN = 6e5, LESS = 15;  // Turns; the longest turn: cycles, about 200 us
    static constexpr u64 LATE = 6000000;            // cycles, about 2 ms: Seen::late
    // how often a string occurs per byte of the text, or -1
    typedef std::function<double(const std::string&)> Rate;
    // of the expression itself: T also keeps those that were rewritten
    static u64 nodes(const RxTree& T, int n) {
        u64 c = 1;
        for (int x : T.t[n].v)
            c += nodes(T, x);
        return c;
    }
    static Word word(const std::vector<BSet>& s, const BSet& T, u32 len, const Rate& rate) {
        Word w;
        w.len = len;
        w.whole = true;
        std::string x(len, 0);
        for (u32 i = 0; i < len; i++) {
            const BSet b = s[i] & T;
            int lo = -1, hi = 0;
            for (int c = 0; c < 256; c++)
                if (b.has((u8)c)) {
                    lo = lo < 0 ? c : lo;
                    hi = c;
                }
            const u32 differ = (u32)(lo ^ hi), n = b.count();
            if (n == 1 || (n == 2 && !(differ & (differ - 1)))) {
                w.keep[i] = (u8)~differ;
                w.to[i] = x[i] = (char)(lo & hi);
            } else
                w.whole = false;
        }
        double least = 0;
        for (u32 i = 0; i + 1 < len; i++)
            if (w.keep[i] && w.keep[i + 1]) {
                const double r = rate(x.substr(i, 2));
                if (!w.on || r < least) {
                    least = r;
                    w.two = i;
                }
                w.on = true;
            }
        return w;
    }
    static std::shared_ptr<RxScan> of(const RxTree& T, const u64* C, u64 lookbehind, const Rate& rate) {
        auto r = std::make_shared<RxScan>();
        r->open(T, C, lookbehind, rate);
        return r->on ? r : nullptr;
    }
    void open(const RxTree& T, const u64* C, u64 lookbehind, const Rate& rate) {
#ifdef __AVX512VBMI__
        if (nodes(T, T.root) > 1000)
            return;
        std::vector<RxChain> alts = RxChains{T, 8}.all();
        if (alts.empty() || alts.size() > 8)
            return;
        double tot = 0;
        std::vector<BSet> sets;
        const auto f = [&](const BSet& s) {
            double x = 0;
            for (int i = 0; i < 4; i++)
                for (u64 y = s.w[i]; y; y &= y - 1) {
                    const int c = 64 * i + __builtin_ctzll(y);
                    x += C[c + 1] - C[c];
                }
            return x;
        };
        tot = f(T.P);
        double sum = 0;
        {
            BSet b;
            T.bytes(T.root, b);
            b = b & T.P;
            narrow = f(b) < .8 * tot;
            for (int i = 0; i < 256; i++)
                all.t[i] = b.has((u8)i);
        }
        brief = true;
        for (auto& ch : alts) {
            Way best;
            double p = 2;
            RxPath to;
            struct Run {
                std::vector<Piece> v;
                double q = 1;
                u32 len = 0;
            };
            std::vector<Run> all(ch.r.size());
            std::vector<RxPath> own(ch.r.size());  // the bytes of the runs
            size_t first = 0;
            ch.rest.limit(T.P, C);
            bool rest = !ch.rest.any;  // is there a limit after the last run?
            for (size_t i = 0; i < ch.r.size(); i++) {
                ch.r[i].gap.limit(T.P, C);
                rest = rest && (!i || !ch.r[i].gap.any);
            }
            brief = brief && rest;
            for (size_t nth = 0; nth < ch.r.size(); nth++) {
                auto& r = ch.r[nth];
                to.add(r.gap);
                const RxPath here = to;
                u64 at = here.any ? RXINF : 0;
                for (auto& x : r.s)
                    own[nth].add(RxStep{(u64)!x.has(0xFF), BSet()});
                to.add(own[nth]);
                if (r.before < RXINF)
                    at = r.before;
                BSet edge;
                edge.add(0xFF);
                const bool top = !at && !r.s.empty() && r.s[0] == edge;
                while (!r.s.empty() && r.s[0].has(0xFF))
                    r.s.erase(r.s.begin());
                while (!r.s.empty() && r.s.back().has(0xFF))
                    r.s.pop_back();
                if (r.s.empty())
                    continue;
                Way y;
                double q = top ? 1e-4 : 1;
                y.top = top;
                y.len = (u32)std::min<size_t>(64, r.s.size());
                for (u32 i = 0; i < y.len;) {
                    u32 j = i + 1;
                    while (j < y.len && r.s[j] == r.s[i])
                        j++;
                    const BSet s = r.s[i] & T.P;
                    u32 k = 0;
                    while (k < sets.size() && !(sets[k] == s))
                        k++;
                    if (k == sets.size()) {
                        if (k >= 64)
                            return;
                        sets.push_back(s);
                    }
                    const double a = f(s) / tot, e = a * std::pow(s.count() > 4 ? .9 : a, j - i - 1);
                    if (a < .95) {
                        y.v.push_back({(u8)k, (u8)i, (u8)(j - i), e});
                        q *= e;
                    }
                    i = j;
                }  // after a letter another one is likely
                if (!y.v.empty() && !top) {
                    std::string x;
                    for (u32 i = 0; i < y.len; i++)
                        if (const BSet s = r.s[i] & T.P; s.count() == 1)
                            for (int c = 0; c < 256; c++)
                                if (s.has((u8)c))
                                    x += (char)c;
                    if (x.size() == y.len)
                        if (const double z = rate(x); z >= 0)
                            q = z;
                }
                std::sort(y.v.begin(), y.v.end(), [](const Piece& a, const Piece& b) { return a.p < b.p; });
                if (!top)
                    all[nth] = {y.v, q, y.len};
                if (at > 512 && !narrow)
                    continue;
                if (!y.v.empty() && q < p) {
                    p = q;
                    first = nth;
                    y.to = here;
                    best = std::move(y);
                }
            }
            if (best.v.empty())
                return;
            if (!best.top)
                best.word = word(ch.r[first].s, T.P, best.len, rate);
            double least = 1. / 32;  // seldom within the few bytes that a match has between them
            for (size_t j = 0; j < all.size(); j++) {
                if (j == first || all[j].v.empty() || all[j].q >= least)
                    continue;
                RxPath x;
                u64 bytes = 0, again = 0;
                for (size_t k = std::min(j, first); k < std::max(j, first); k++) {
                    x.add(own[k]);
                    x.add(ch.r[k + 1].gap);
                    for (auto& y : own[k].v)
                        bytes += y.len;
                    again += ch.r[k + 1].again;
                }
                if (x.any)
                    continue;
                least = all[j].q;
                best.other = all[j].v;
                best.between = std::move(x);
                best.apart = bytes - std::min(bytes, again);
                best.after = j > first;
                best.other_word = word(ch.r[j].s, T.P, all[j].len, rate);
            }
            sum += p;
            w.push_back(std::move(best));
        }
        limited = brief;
        behind = lookbehind;
        if (sum > .02)
            return;
        for (auto& s : sets) {
            Lut l;
            for (int i = 0; i < 256; i++)
                l.t[i] = s.has((u8)i) ? 255 : 0;
            luts.push_back(l);
        }
        on = true;
#endif
    }
#ifdef __AVX512VBMI__
    typedef unsigned __int128 M;
    struct Text {
        __m512i a, b;
        M in;
    };
    static Text text(const u8* p, u64 i, u64 n) {
        const u64 l = n - i;
        const __mmask64 x = l >= 64 ? ~0ULL : (1ULL << l) - 1, y = l >= 128 ? ~0ULL
                                                                   : l > 64 ? (1ULL << (l - 64)) - 1
                                                                            : 0;
        return {_mm512_maskz_loadu_epi8(x, p + i), y ? _mm512_maskz_loadu_epi8(y, p + i + 64) : _mm512_setzero_si512(),
                (M)y << 64 | x};
    }
    M mask(const Text& t, u32 k) const {
        const u8* l = luts[k].t;
        return ((M)_mm512_movepi8_mask(RxDfa::look(l, t.b)) << 64 | _mm512_movepi8_mask(RxDfa::look(l, t.a))) & t.in;
    }
    u64 starts(const std::vector<Piece>& v, const Text& t) const {
        u64 r = ~0ULL;
        for (auto& x : v) {
            M m = mask(t, x.set) >> x.off;
            for (u32 have = 1; have < x.n;) {
                const u32 s = std::min<u32>(have, x.n - have);
                m &= m >> s;
                have += s;
            }
            if (!(r &= (u64)m))
                return 0;
        }
        return r;
    }
#endif
    // as RxDfa::find: does a match begin in [a, e) of the event p with n bytes and end before z? The automaton alone is
    // faster where it can skip to a rare byte itself: both are timed, the scan on 8 short texts after the first 512 KB
    // where the text is not yet read after a run over places before e: it goes on while a match can be open (read_to)
    static u64 ended(const RxDfa& D, u64 e) { return D.N.back ? e : std::max(e, D.far); }
    // Which way for the next call? Both get turns, through the whole search. The one that read more bytes in its time
    // then gets as long as the other took, also where one call of that was far longer than a turn, and each time that
    // it is the faster one again twice as much, up to LESS times: so a first turn that also made states, or a lucky
    // one, can not cost much, and the slower way never costs more than that share. The turns go by time, as one call
    // can take a thousand times another, and never look at the text to come: a way that got only the short ones would
    // seem slow for ever. Of older turns less and less counts.
    struct Turns {
        double t[2] = {0, 0}, b[2] = {0, 0};  // time and bytes of the automaton alone and of the scan, the last turns
        double left = 0, spent = 0;           // time left of this turn and taken in it
        int now = 0, was = -1;                // whose turn it is, and which way was the faster one
        double sure = 1;                      // how many times the other's turn that one gets
        double all = 0;                       // time of all turns so far
        // A turn: a share of the time so far, so that a short search does not try for longer than it reads
        double turn() const { return std::min(TURN, std::max(TURN, all) / 16); }
        bool known() const { return now == was && sure > 1; }
        // as * x: with the calls that this one stands for
        void add(int w, double x, double n, int as) {
            left -= as * x;
            all += as * x;
            spent += x;
            if (n >= 0) {
                t[w] += x;
                b[w] += n;
            }
        }
        int pick() {
            if (switches().scan == 1)
                return 1;
            if (left <= 0 || switches().scan) {
                const int best = t[1] * b[0] < t[0] * b[1];
                const bool both = t[0] > 0 && t[1] > 0 && b[0] + b[1] > 0;
                now = !now;
                left = turn();
                if (both && now == best) {
                    sure = best == was ? std::min(LESS, 2 * sure) : 1;
                    was = best;
                    left = sure * std::max(turn(), spent);
                }
                spent = 0;
                t[now] /= 2;
                b[now] /= 2;
            }
            return now;
        }
    };
    // The turns of a search, one for each thread: a Seen may live for a millisecond only, and the next one goes on
    // where an earlier one stopped, or a search in many short steps would try both ways all the time
    struct Pool {
        std::mutex m;
        std::vector<std::unique_ptr<Turns>> v;
        static std::shared_ptr<Turns> take(const std::shared_ptr<Pool>& P) {
            std::unique_ptr<Turns> x;
            {
                std::lock_guard<std::mutex> l(P->m);
                if (!P->v.empty()) {
                    x = std::move(P->v.back());
                    P->v.pop_back();
                }
            }
            if (!x)
                x.reset(new Turns);
            return std::shared_ptr<Turns>(x.release(), [P](Turns* y) {
                std::unique_ptr<Turns> z(y);
                std::lock_guard<std::mutex> l(P->m);
                P->v.push_back(std::move(z));
            });
        }
    };
    std::shared_ptr<Pool> turns = std::make_shared<Pool>();
    mutable std::atomic<u64> since{0};  // for find(): Seen::is_late
    struct Seen {
        double t[2] = {0, 0}, b[2] = {0, 0};
        u32 calls = 0;
        // pick() decides after a few calls and nearly for good. That is quick, and mostly right; where it is not, a
        // search could take a hundred times too long. So behind LATE after the first look at a text in this search
        // (until), which most never reach, it is by turns (w)
        std::shared_ptr<Turns> w;
        u64 until = 0;
        u32 looks = 0;
        bool late = false;
        bool warm = false, never = false;
        // of this event: how far its loops go, per way, and where no run is: [from, to)
        std::vector<RxPath::Seen> far;
        u64 from = 1, to = 0;
        u64 event = ~0ULL;
        // Before every look at the text of event d (Runner::rx_run, RxWalk::end; so no caller has to think of it).
        // true: it was another one before, of which nothing holds
        bool of(u64 d) {
            if (d == event)
                return false;
            event = d;
            for (auto& x : far)
                x.clear();
            from = 1;
            to = 0;
            return true;
        }
        bool more() const {
            return (warm && b[0] > 262144) || switches().scan;
        }  // the automaton's first 256 KB do not count: it makes its states then
        void add(int w, u64 x, u64 n) {
            t[w] += (double)x;
            b[w] += (double)n;
            if (!warm) {
                if (b[0] > 262144) {
                    warm = true;
                    t[0] = b[0] = 0;
                }
            } else if (b[w] > 1 << 24) {
                t[w] /= 2;
                b[w] /= 2;
            }
        }
        // before a look: is it late? since: when the search looked at a text for the first time, of all threads
        bool is_late(std::atomic<u64>& since) {
            if (!late && looks++ % 16 == 0) {
                const u64 x = __rdtsc();
                if (!until) {
                    u64 y = 0;
                    until = (since.compare_exchange_strong(y, x) ? x : y) + LATE;
                    if (switches().scan == 2)  // tests: some at once
                        until = x & 64 ? 0 : until;
                }
                late = x > until;
            }
            return late;
        }
        // the automaton alone, until it is late: it gives up then (RxDfa::gave_up)
        bool walk(RxDfa& D, const u8* p, u64 a, u64 e, u64 n, u64 z) {
            D.check = a + 4096;
            D.until = until;
            const bool r = D.run(p, a, e, n, z);
            D.check = ~0ULL;
            late |= D.gave_up;
            return r;
        }
        // From here on for the calls when it is late
        void add(int way, u64 x, long n, int as) { w->add(way, (double)x, (double)n, as); }
        int turn(const RxScan& S) {
            if (!w) {
                w = Pool::take(S.turns);
                if (!w->all)
                    for (int i : {0, 1}) {  // what pick() saw
                        w->t[i] = t[i];
                        w->b[i] = b[i];
                    }
            }
            return w->pick();
        }
        // In pieces up to e, and behind the end of one it reads on while a match is open, in some texts for ever. So it
        // gives up when its turn is over, and the scan reads the piece then. many: for how many calls it stands
        bool piece_alone(RxDfa& D, const u8* p, u64 a, u64 e, u64 n, u64 z, int many) {
            const u64 x = __rdtsc();
            D.check = a + 64;
            D.until = x + (u64)std::max(w->turn(), w->left);
            const bool r = D.run(p, a, e, n, z);
            D.check = ~0ULL;
            add(0, __rdtsc() - x, D.gave_up ? 0 : read(D, r, a, e), many);  // the scan reads it again
            return r;
        }
        // The clock takes longer than many a call. So in the turns of the way that is known to be faster one of 16
        // stands for all of those that take less than SHORT by what is known; which one does not depend on its text,
        // and a slow one is always timed. Is a call for n bytes one of the 15?
        bool untimed(u64 n) { return w && w->known() && w->t[w->now] * n <= SHORT * w->b[w->now] && calls++ % 16; }
        // for how many a timed call stands
        int as(u64 n) const { return w && w->known() && w->t[w->now] * n <= SHORT * w->b[w->now] ? 16 : 1; }
        // bytes that a run over [a, e) read; r: was there a match? Then only the text before its end was read
        static long read(const RxDfa& D, bool r, u64 a, u64 e) {
            const u64 to = r ? D.hit : ended(D, e);
            return to > a ? (long)(to - a) : -1;
        }
        // Where a run of the automaton from a stops: behind PIECE bytes, or behind as many as it reads in SHORT by what
        // is known, or a fast one would mostly wait for the clock. A piece that takes longer after all ends by time
        // (alone)
        u64 piece(const RxDfa& D, u64 a, u64 e) const {
            if (D.N.back || e - a <= PIECE)
                return e;
            const double x = w->t[0], y = w->b[0], z = e - a;
            return SHORT * y >= x * z ? e : a + std::max(PIECE, (u64)(SHORT * y / x));
        }
        bool alone(RxDfa& D, const u8* p, u64 a, u64 e, u64 n, u64 z) {
            const u64 x = __rdtsc();
            const bool r = walk(D, p, a, e, n, z);
            if (!r && !D.gave_up)  // else not all of it was read
                add(0, __rdtsc() - x, ended(D, e) - a);
            return r;
        }
        int pick(u64 n) {
            if (switches().scan)
                return switches().scan == 1 || calls++ & 1;
            if (calls < 8) {
                if (n >= 16384)
                    return 0;
                calls++;
                return 1;
            }
            const u32 c = calls++;
            if (c == 8 && t[1] * b[0] > 1.5 * t[0] * b[1]) {
                never = true;
                return 0;
            }
            const int f = t[1] * b[0] < .8 * t[0] * b[1];
            return c % 512 == 0 && n < 16384 ? !f : f;
        }
    };
    // run() when it is late: by turns
    bool by_turns(RxDfa& D, const u8* p, u64 a, u64 e, u64 n, u64 z, Seen& s) const {
#ifdef __AVX512VBMI__
        if (!on)
            return D.run(p, a, e, n, z);
        if (s.untimed(e - a)) {
            if (s.w->now)
                return scan(D, p, a, e, n, z, s);
            D.check = e + 4096;  // not far behind e, while a match is open: then it is no short call, and timed
            D.until = 0;
            const bool r = D.run(p, a, e, n, z);
            D.check = ~0ULL;
            if (!D.gave_up)
                return r;
        }
        // A long text in pieces: for the scan where behind a run too a match can not go far, and always for the
        // automaton alone, or one call of it could take longer than many turns
        z = std::max(z, e);  // a match that is open at the end of a piece
        const u64 all = e - a;
        do {
            if (!s.turn(*this)) {
                const u64 f = s.piece(D, a, e);
                if (s.piece_alone(D, p, a, f, n, z, s.as(all)))
                    return true;
                if (!D.gave_up) {
                    a = ended(D, f);
                    continue;
                }
            }
            // Nothing ends a call of the scan early. Where it is not in pieces it can last as long as the scan and one
            // run of the automaton over the rest of this event take: no byte is run over twice (read_to), but the event
            // can be long
            const u64 f = brief ? std::min(e, a + PIECE) : e, t = __rdtsc();
            const bool r = scan(D, p, a, f, n, z, s);
            s.add(1, __rdtsc() - t, s.read(D, r, a, f), s.as(all));
            if (r)
                return true;
            a = ended(D, f);
        } while (a < e);
        return false;
#else
        return D.run(p, a, e, n, z);
#endif
    }
    bool run(RxDfa& D, const u8* p, u64 a, u64 e, u64 n, u64 z, Seen& s) const {
#ifdef __AVX512VBMI__
        if (!on)
            s.never = true;
        else {
            if (brief && e - a > PIECE) {
                for (u64 b = a; b < e; b = ended(D, std::min(e, b + PIECE)))
                    if (run(D, p, b, std::min(e, b + PIECE), n, z, s))
                        return true;
                    else if (s.late)
                        return false;
                return false;
            }
            const int w = s.pick(e - a);
            // of many short calls only some are timed: the clock takes longer than a few bytes. But all of the trial
            if (s.warm && s.calls > 8 && s.calls % 16 != 1)
                return w ? scan(D, p, a, e, n, z, s) : s.walk(D, p, a, e, n, z);
            if (!w)
                return s.alone(D, p, a, e, n, z);
            const u64 t = __rdtsc();
            const bool r = scan(D, p, a, e, n, z, s);
            if (!r && s.calls != 1)  // nor does the first one count: it is slow, as nothing of it is in the caches
                s.add(1, __rdtsc() - t, ended(D, e) - a);
            return r;
        }
#endif
        return D.run(p, a, e, n, z);
    }
    // as RxDfa::find(p, a, e, n): where the first match in [a, e) to end does, or ~0
    u64 find(RxDfa& D, const u8* p, u64 a, u64 e, u64 n, Seen& s) const {
        if (e - a <= 64)
            return D.find(p, a, e, n);
        const bool late = on && s.is_late(since);
        if (s.never && !late)
            return D.find(p, a, e, n);
        const int w = late ? s.turn(*this) : s.more() ? s.pick(e - a) : 0;
        u64 r = ~0ULL;
        const u64 t = __rdtsc();
#ifdef __AVX512VBMI__
        if (w)
            around(p, a, e, n, e, s, [&, read = (u64)0](u64 b, u64 f, u64& next) mutable {
                D.far = f;  // a match leaves it as it was
                r = D.find(p, b > a + behind ? b - behind : a, f, n, e);
                next = read_to(D, b, f, e - a, read);
                if (r != ~0ULL && f < r)
                    r = std::min(r, D.find(p, f, r, n));  // one that begins later can end earlier
                return r != ~0ULL;
            });
        else
#endif
            r = D.find(p, a, e, n);
        if (late)
            s.add(w, __rdtsc() - t, std::min(r, e) - a, 1);
        else
            s.add(w, __rdtsc() - t, std::min(r, e) - a);
        return r;
    }
#ifdef __AVX512VBMI__
    bool scan(RxDfa& D, const u8* p, u64 a, u64 e, u64 n, u64 z, Seen& s) const {
        z = std::max(z, e);
        u64 read = 0, done = e;  // done: as RxDfa::far
        const bool r = around(p, a, e, n, z, s, [&](u64 b, u64 f, u64& next) {
            D.far = f;
            if (D.run(p, b > behind ? b - behind : 0, f, n, z))
                return true;
            next = read_to(D, b, f, z - a, read);
            done = std::max(done, next);
            return false;
        });
        D.far = done;
        return r;
    }
    // Where the next run of the automaton begins after one over [b, f) without a match. The run goes on behind f while
    // a match can still be open, and in a run of the bytes that the expression looks for one always is: if the next one
    // began at f, a long event would take the square of its length. Nothing is lost, as the automaton is not tied to
    // where it began: it adds a new start before every byte (RxDfa::step), so it has also followed all matches that
    // begin in what it read. It stopped at D.far either because none of them was open there, or because no match may
    // end behind that place. One that reads backwards adds no starts: there f counts
    static u64 read_to(const RxDfa& D, u64 b, u64 f, u64 len, u64& read) {
        const u64 next = ended(D, f);
        read += std::max(f, D.far) - b;
        if (switches().scan && read > 2 * len + 4096)
            throw std::runtime_error("regular expression: the scan reads bytes again and again");  // tests
        return next;
    }
    // Can 192 bytes be read from p[i] on, though the event ends before? What is of the same page as p[i] is there
    static bool can_read(const u8* p, u64 i, u64 n) { return i + 192 <= n || ((u64)(p + i) & 4095) <= 4096 - 192; }
    // is the other run of y as near to place h as in a match?
    bool near(const Way& y, const u8* p, u64 n, u64 h, RxPath::Seen& S) const {
        if (!y.after && h < y.apart)
            return false;
        const u64 a = y.after ? h + y.apart : y.between.back(p, h, S),
                  e = y.after ? y.between.on(p, n, h, S) : h - y.apart;
        if (e < a)
            return false;
        if (e - a > 256)
            return true;
        for (u64 i = a; i <= e && i < n; i += 64) {
            if (y.other_word.on && can_read(p, i, n)) {
                u64 m = y.other_word.pair(p + i) & (e - i >= 63 ? ~0ULL : (2ULL << (e - i)) - 1);
                if (y.other_word.whole)
                    while (m && !y.other_word.here(p, i + __builtin_ctzll(m), n))
                        m &= m - 1;
                if (!m)
                    continue;
                if (y.other_word.whole)
                    return true;
            }
            if (starts(y.other, text(p, i, n)) & (e - i >= 63 ? ~0ULL : (2ULL << (e - i)) - 1))
                return true;
        }
        return false;
    }
    // at(b, f, next): the stretches of [a, e) where a match can begin that ends before z >= e, until one returns true.
    // next: no match begins before it
    template <class F> bool around(const u8* p, u64 a, u64 e, u64 n, u64 z, Seen& S, F at) const {
        S.far.resize(2 * w.size());
        u64 last = 0;  // no run of a match that begins before e starts there or later
        for (size_t y = 0; y < w.size(); y++)
            last = std::max(last, w[y].to.any ? z : std::min(z, w[y].to.on(p, n, e, S.far[y]) + 1));
        // (+ 1: on() gives the last place that a match can reach, and its run can start right there: x\w*- over e)
        const bool words = std::all_of(w.begin(), w.end(), [](const Way& y) { return y.word.on; });
        u64 from = a, seen = a;  // from: no match begins before it; seen: the last run
        bool more = false;
        for (u64 i = a; i < last; i += 64) {
            if (i >= S.from && i < S.to) {
                i = S.to;
                if (i >= last)
                    break;
            }
            u64 m = 0, of[8];
            bool known = words && can_read(p, i, n);
            if (known) {
                for (size_t y = 0; y < w.size(); y++) {
                    of[y] = w[y].word.pair(p + i);
                    known &= w[y].word.whole || !of[y];
                }
                for (size_t y = 0; y < w.size() && known; y++)
                    for (u64 x = of[y]; x; x &= x - 1) {
                        const u32 j = (u32)__builtin_ctzll(x);
                        if (w[y].word.here(p, i + j, n))
                            m |= 1ULL << j;
                        else
                            of[y] &= ~(1ULL << j);
                    }
            }
            const Text t = known ? Text() : text(p, i, n);
            for (size_t y = 0; y < w.size() && !known; y++)
                m |= of[y] = !w[y].top ? starts(w[y].v, t) : i ? 0 : starts(w[y].v, t) & 1;
            for (; m; m &= m - 1) {
                const u32 j = __builtin_ctzll(m);
                const u64 h = i + j;
                if (h >= last) {
                    more = true;
                    break;
                }
                seen = h + 1;
                u64 b = h;
                bool some = false;
                for (size_t y = 0; y < w.size(); y++)
                    if (of[y] >> j & 1) {
                        if (!w[y].other.empty() && !near(w[y], p, n, h, S.far[w.size() + y]))
                            of[y] &= ~(1ULL << j);
                        some |= of[y] >> j & 1;
                    }
                if (!some)
                    continue;
                // The first place where a match of any way with a run at h or later can begin, not only of those with
                // one here: of A.*B|C one that is seen at B can begin before a C. As this place only goes on with h, no
                // later run asks for what lies before it, and `from` and the end below hold for all ways
                for (size_t y = 0; y < w.size(); y++)
                    b = std::min(b, w[y].to.back(p, h, S.far[y]));
                b = std::max(b, from);
                if (narrow) {
                    const u64 lo = b;
                    b = h;
                    while (b > lo && all.t[p[b - 1]])
                        b--;
                    b = std::max(b, from);
                }
                if (b >= e)
                    return false;
                const u64 f = std::min(e, h + 1);
                if (b >= f)
                    continue;
                u64 next = f;
                if (at(b, f, next))
                    return true;
                from = next;
            }
            if (more)
                break;
        }
        if (seen < last && !(S.from <= seen && last <= S.to))
            S.from = seen, S.to = last;
        return false;
    }
#endif
};
}  // namespace ilogs_search
