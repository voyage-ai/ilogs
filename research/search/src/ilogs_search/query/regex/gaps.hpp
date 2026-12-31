// An expression run on 64 places of a text at a time, for repeats with a count: a[^x]{0,300}b. An automaton has a state
// for every set of counts that are open at once; here a repeat of one class takes a few operations per 64 bytes,
// whatever its count, and a few words of memory.
//
// Bit x of a word says that a part of the expression can end before byte x. A set moves the bits over one byte, a
// choice joins them. Of a repeat of a set S from lo to hi times, entered at the places Q, only the latest place y with
// lo <= x - y counts for each end x: an earlier one has more bytes that must be of S, and the same least count is met.
// So the ends are the places that are reached from Q, lo bytes on, over bytes of S (the carry of an addition goes
// through a run of S), and that have such a place at most hi - lo bytes before them.
#pragma once
#include <immintrin.h>
#include "query/regex/automata.hpp"
namespace ilogs_search {
class RxGaps {
public:
    bool on = false;
    u32 cost = 0;  // operations per 64 bytes, about
    static constexpr u32 MOST = 200;
    static constexpr u64 LONG = 8;  // counts from which it is made ready

    // For one thread: what is open at the border of two blocks
    struct Run {
        std::vector<u64> w;
        u64 far = 0;  // as RxDfa::far
    };

    // the largest count of a repeat of one set below i
    static u32 largest(const RxTree& T, int i) {
        if (i < 0)
            return 0;
        const auto& x = T.t[i];
        u32 m = x.k == RxTree::REP && T.t[x.v[0]].k == RxTree::SET ? (x.hi == 0xFFFF ? x.lo : x.hi) : 0;
        for (int c : x.v)
            m = std::max(m, largest(T, c));
        return m;
    }
    // open(), if the switch and the counts of T say so
    void prepare(const RxTree& T, bool backwards = false) {
        const int way = switches().gaps;
        if (way == 2 || (way && largest(T, T.root) >= LONG))
            open(T, backwards);
    }
    // backwards: for start()
    void open(const RxTree& T, bool backwards = false) {
        back = backwards;
#ifdef __AVX512VBMI__
        on = false;
        ops.clear();
        sets.clear();
        words = 0;
        cost = 0;
        if (T.root < 0 || T.far(T.root) || T.doubt(T.root) || T.nullable(T.root) || !build(T, T.root, 0))
            return;
        first = T.edge(T.root, !back);
        leads = !T.holds(T.root, RxTree::AT) && !T.holds(T.root, RxTree::BEHIND) && !T.holds(T.root, RxTree::AHEAD);
        lead = set(first);
        if (sets.size() > 24 || ops.size() > MOST)
            return;
        luts.assign((sets.size() + 7) / 8, Lut());
        for (size_t i = 0; i < sets.size(); i++)
            for (int c = 0; c < 256; c++)
                luts[i / 8].t[c] |= sets[i].has((u8)c) << (i % 8);
        for (const Op& o : ops)
            cost += o.k == GAP ? 10 : 1;
        on = true;
#endif
    }

#ifdef __AVX512VBMI__
    // Of an expression opened backwards: where the shortest match that ends at e begins, or e. The text is turned round
    // piece by piece, with a byte more on each side that a border looks at
    u64 start(Run& r, const u8* p, u64 e, u64 n) const {
        std::vector<u8> b;
        const u64 pre = e < n;
        for (u64 most = 1 << 14;; most *= 8) {
            const bool all = most >= e;
            const u64 m = all ? e : most;
            b.resize(pre + m + !all);
            if (pre)
                b[0] = p[e];
            for (u64 i = 0; i < m + !all; i++)
                b[pre + i] = p[e - 1 - i];
            const u64 x = find(r, b.data(), pre, pre + 1, b.size(), all ? b.size() : b.size() - 1);
            if (x != ~0ULL)
                return e - (x - pre);
            if (all)
                return e;
        }
    }
    // As RxDfa::find: where the first match to end does that begins in [a, e) of the event p with n bytes and ends
    // before z (or at n), or ~0
    u64 find(Run& r, const u8* p, u64 a, u64 e, u64 n, u64 z = 0, RxDfa* turn = nullptr) const {
        z = std::max(z, e);
        r.w.assign(words, 0);
        const u64 end = z >= n ? n : z - 1;  // the last place where a match may end
        u64 M[25], reg[DEEP + 1];
        u8 before = a ? p[a - 1] : 0;
        const bool borders = needs_borders;
        bool open = false;
        for (u64 at = a; at <= end; at += 64) {
            // A timed-out turn has proved nothing. The scheduler retries from a with the other method.
            if (turn && at >= turn->check) {
                if (__rdtsc() > turn->until) {
                    r.far = at;
                    turn->gave_up = true;
                    return ~0ULL;
                }
                turn->check = at + std::max<u64>(512, (at - a) / 4);
            }
            if (at >= e && !open) {
                r.far = at;
                return ~0ULL;
            }
            const u64 left = n - at;
            const __mmask64 in = left >= 64 ? ~0ULL : (1ULL << left) - 1;
            const __m512i v = _mm512_maskz_loadu_epi8(in, p + at);
            masks(v, in, M);
            if (!open && leads && !M[lead]) {
                if (left >= 64)
                    before = p[at + 63];
                continue;
            }
            const u64 places = left >= 64 ? ~0ULL : (2ULL << left) - 1;  // the place behind the last byte too
            u64 kind_word = 0, was_word = 0, kind_line = 0, was_line = 0;
            if (borders) {
                kind_word = word(v) & in;
                kind_line = _mm512_mask_cmpeq_epi8_mask(in, v, _mm512_set1_epi8('\n'));
                was_word = kind_word << 1 | (at && is_word(before));
                was_line = kind_line << 1 | (at && before == '\n');
            }
            u64 q = !back ? places : at == a ? 1 : 0, some = 0;  // backwards all matches begin at a
            reg[0] = q;
            u64* w = r.w.data();
            for (const Op& o : ops) {
                switch (o.k) {
                case SET: {
                    const u64 x = q & M[o.set];
                    q = x << 1 | w[o.at];
                    some |= w[o.at] = x >> 63;
                    break;
                }
                case GAP:
                    q = gap(o, q, M[o.set], w + o.at, some);
                    break;
                case SAVE:
                    reg[o.at] = q;
                    break;
                case LOAD:
                    q = reg[o.at];
                    break;
                case CLEAR:
                    reg[o.at] = 0;
                    break;
                case JOIN:
                    reg[o.at] |= q;
                    break;
                case ALL:
                    q = places;
                    break;
                case BOTH:
                    q &= reg[o.at];
                    break;
                case AHEAD:
                    q &= M[o.set];
                    break;
                case BEFORE: {  // the byte before is of the set
                    const u64 m = M[o.set];
                    q &= m << 1 | (at && sets[o.set].has(before));
                    break;
                }
                case PLACE: {
                    const u64 start = at ? 0 : 1, stop = left >= 64 ? 0 : 1ULL << left;
                    switch (o.at) {
                    case 'A':
                        q &= start;
                        break;
                    case 'Z':
                        q &= stop;
                        break;
                    case '^':
                        q &= start | (was_line & ~stop);
                        break;
                    case '$':
                        q &= stop | kind_line;
                        break;
                    case 'b':
                        q &= was_word ^ kind_word;
                        break;
                    case 'B':
                        q &= ~(was_word ^ kind_word);
                        break;
                    case UP:  // ^ and $ of a text that is turned round
                        q &= stop | (kind_line & ~start);
                        break;
                    default:
                        q &= start | was_line;
                    }
                    break;
                }
                }
            }
            q &= places;
            if (end - at < 63)
                q &= (2ULL << (end - at)) - 1;
            if (q)
                return at + __builtin_ctzll(q);
            open = some;
            if (left >= 64)
                before = p[at + 63];
        }
        r.far = std::max(end, e);
        return ~0ULL;
    }
    bool run(u64& far, const u8* p, u64 a, u64 e, u64 n, u64 z = 0) const {
        thread_local Run r;
        const bool some = find(r, p, a, e, n, z) != ~0ULL;
        if (!some)
            far = r.far;
        return some;
    }
#else
    u64 start(Run&, const u8*, u64 e, u64) const { return e; }
#endif

private:
    enum Kind : u8 { SET, GAP, SAVE, LOAD, CLEAR, JOIN, ALL, BOTH, AHEAD, BEFORE, PLACE };
    struct Op {
        Kind k;
        u8 set = 0;
        u32 at = 0;           // SET, GAP: its words; SAVE to JOIN, BOTH: the register; PLACE: which
        u32 lo = 0, len = 0;  // GAP: the least count, and how many ends an entry has (0: no limit)
    };
    struct alignas(64) Lut {
        u8 t[256] = {};
    };
    static constexpr u32 DEEP = 12, UP = 1, DOWN = 2;
    bool back = false;
    std::vector<Op> ops;
    std::vector<BSet> sets;
    std::vector<Lut> luts;
    u32 words = 0, lead = 0;
    BSet first;
    bool leads = false, needs_borders = false;

    u8 set(const BSet& s) {
        for (size_t i = 0; i < sets.size(); i++)
            if (sets[i] == s)
                return (u8)i;
        sets.push_back(s);
        return (u8)(sets.size() - 1);
    }
    Op& add(Kind k, u32 at = 0, u8 s = 0) {
        ops.push_back(Op());
        Op& o = ops.back();
        o.k = k;
        o.at = at;
        o.set = s;
        return o;
    }
    static bool is_word(u8 c) {
        static const BSet w = word_set();
        return w.has(c);
    }
    // deep: registers in use
    bool build(const RxTree& T, int i, u32 deep) {
        const auto& x = T.t[i];
        if (deep + 1 >= DEEP || ops.size() > MOST || sets.size() > 24)
            return false;
        switch (x.k) {
        case RxTree::SET:
            add(SET, words++, set(x.s));
            return true;
        case RxTree::CAT:
            for (size_t k = 0; k < x.v.size(); k++)
                if (!build(T, x.v[back ? x.v.size() - 1 - k : k], deep))
                    return false;
            return true;
        case RxTree::ALT: {
            const u32 from = deep + 1, to = deep + 2;
            add(SAVE, from);
            add(CLEAR, to);
            for (size_t k = 0; k < x.v.size(); k++) {
                if (k)
                    add(LOAD, from);
                if (!build(T, x.v[k], deep + 2))
                    return false;
                add(JOIN, to);
            }
            add(LOAD, to);
            return true;
        }
        case RxTree::REP: {
            const bool ever = x.hi == 0xFFFF;
            const auto& y = T.t[x.v[0]];
            if (y.k == RxTree::SET) {
                if (!ever && x.hi <= 4 && x.lo == x.hi) {
                    for (u32 k = 0; k < x.lo; k++)
                        add(SET, words++, set(y.s));
                    return true;
                }
                Op& o = add(GAP, words, set(y.s));
                o.lo = x.lo;
                o.len = ever ? 0 : x.hi - x.lo + 1;
                words += 3 + (x.lo ? x.lo / 64 + 2 : 0);
                return true;
            }
            if (ever || x.hi > 16)
                return false;  // of a group: the places would go round
            for (u32 k = 0; k < x.lo; k++)
                if (!build(T, x.v[0], deep))
                    return false;
            if (x.hi == x.lo)
                return true;
            const u32 to = deep + 1;
            add(SAVE, to);
            for (u32 k = x.lo; k < x.hi; k++) {
                if (!build(T, x.v[0], deep + 1))
                    return false;
                add(JOIN, to);
            }
            add(LOAD, to);
            return true;
        }
        case RxTree::AT:
            needs_borders = true;
            add(PLACE, !back         ? (u32)(u8)x.at
                       : x.at == 'A' ? 'Z'
                       : x.at == 'Z' ? 'A'
                       : x.at == '^' ? UP
                       : x.at == '$' ? DOWN
                                     : (u32)(u8)x.at);
            return true;
        case RxTree::AHEAD:
            if (back || x.lo || T.t[x.v[0]].k != RxTree::SET)
                return false;
            add(AHEAD, 0, set(T.t[x.v[0]].s));
            return true;
        case RxTree::BEHIND:
            if (back || x.lo)
                return false;
            if (T.t[x.v[0]].k == RxTree::SET) {
                add(BEFORE, 0, set(T.t[x.v[0]].s));
                return true;
            }
            add(SAVE, deep + 1);
            add(ALL);
            if (!build(T, x.v[0], deep + 1))
                return false;
            add(BOTH, deep + 1);
            return true;
        }
        return false;
    }

#ifdef __AVX512VBMI__
    void masks(__m512i v, __mmask64 in, u64* M) const {
        for (size_t i = 0; i < luts.size(); i++) {
            const __m512i x = RxDfa::look(luts[i].t, v);
            const size_t to = std::min(sets.size(), 8 * i + 8);
            for (size_t k = 8 * i; k < to; k++)
                M[k] = _mm512_mask_test_epi8_mask(in, x, _mm512_set1_epi8((char)(1 << (k % 8))));
        }
    }
    static u64 word(__m512i v) {
        const auto between = [&](__m512i x, char a, char b) {
            return _mm512_cmple_epu8_mask(_mm512_sub_epi8(x, _mm512_set1_epi8(a)), _mm512_set1_epi8((char)(b - a)));
        };
        return between(v, '0', '9') | between(_mm512_or_si512(v, _mm512_set1_epi8(32)), 'a', 'z') |
               _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8('_'));
    }
    // the places from each of m on, len in all. left: how many of the next block, before and after
    static u64 smear(u64 m, u64 len, u64& left) {
        u64 r = left >= 64 ? ~0ULL : (1ULL << left) - 1;
        left = left > 64 ? left - 64 : 0;
        if (!m)
            return r;
        const u64 top = 63 - __builtin_clzll(m);
        if (top + len > 64)
            left = std::max(left, top + len - 64);
        if (len >= 64)
            return r | (~0ULL << __builtin_ctzll(m));
        for (u64 have = 1; have < len;) {
            const u64 s = std::min(have, len - have);
            m |= m << s;
            have += s;
        }
        return r | m;
    }
    // w: [the carry, places left of the limit, places left without lo bytes of S, the entries of the last blocks..]
    static u64 gap(const Op& o, u64 q, const u64 s, u64* w, u64& some) {
        if (o.lo) {
            // lo bytes on, where all of these are of S
            u64* ring = w + 3;
            const u32 k = o.lo / 64, b = o.lo % 64;
            u64 out = k ? ring[k - 1] : q;  // ring[i]: the entries of i + 1 blocks ago
            if (b)
                out = out << b | ring[k] >> (64 - b);
            for (u32 i = k; i > 0; i--)
                ring[i] = ring[i - 1];
            ring[0] = q;
            for (u32 i = 0; i <= k; i++)
                some |= ring[i];
            const u64 bad = ~s;  // byte x is not of S: no end at x + 1 .. x + lo
            const u64 out_of = smear(bad << 1, o.lo, w[2]);
            if (bad >> 63)
                w[2] = std::max<u64>(w[2], o.lo);
            q = out & ~out_of;
        }
        u64 near = ~0ULL;
        if (o.len)
            near = smear(q, o.len, w[1]);
        q |= w[0];
        // from each of q through the run of S that it stands in: the bits of the sum change up to its end
        u64 sum;
        const bool over = __builtin_add_overflow(q & s, s, &sum);
        const u64 all = (sum ^ s) | q;
        const u64 r = all & near;
        w[0] = over && (!o.len || w[1]);
        some |= w[0];
        return r;
    }
#endif
};
inline u64 RxDfa::end(const u8* p, u64 n) {
    u64 r = ~0ULL;
    if (!gaps || !many) {
        leave = gaps;
        r = find(p, 0, n, n);
        leave = false;
    }
#ifdef __AVX512VBMI__
    if (gaps && many) {
        RxGaps::Run w;
        return gaps->find(w, p, 0, n, n);
    }
#endif
    return r;
}
inline bool RxDfa::counted(const u8* p, u64 a, u64 e, u64 n, u64 z) {
#ifdef __AVX512VBMI__
    thread_local RxGaps::Run state;
    hit = gaps->find(state, p, a, e, n, z, this);
    if (hit == ~0ULL)
        far = state.far;
    return hit != ~0ULL;
#else
    return false;
#endif
}
}  // namespace ilogs_search
