// Does an event hold a match of an expression that is not regular (a back reference, an atomic group)? Decided by
// trying one way after another, as PCRE2 does, but no state twice: a state is a place in the expression, a place in the
// text and the texts of the groups that are still referred to, of which only the content counts. So the work grows with
// the length of the event and the number of its different strings, not exponentially, and it is counted in steps: an
// event is decided or not whatever else the machine does. Three things make the usual form (\w+).*\1 fast: a repeat of
// one class before a reference goes from one occurrence of the string to the next; the same repeat is not followed
// again for the same string from a later place; and a repeat stops only where the next byte fits.
#pragma once
#include "query/regex/automata.hpp"
namespace ilogs_search {
struct RxExact {
    bool ok = false;
    bool best = false;  // quicker than PCRE2 on most texts: when anything can stand between a group and its reference,
                        // where PCRE2 tries all ways, and for one group after which few bytes can come

private:
    enum Op : u8 { SET, RUN, SPLIT, AT, PEEK, OPEN, CLOSE, REF, COND, SUB, ACC };
    enum Look : u8 { ATOM, AHEAD, BEHIND };
    static constexpr u32 INF = ~0u, MOST_NODES = 4000, MOST_GROUPS = 8;
    // ---- the parsed expression: program() of rxparse.py
    struct Tree {
        char k;  // S set, C sequence, | choice, R repeat, A place, < N > ! lookarounds, * atomic, ( group, \ reference,
                 // ? condition on a group
        std::vector<Tree> v;
        BSet s;
        u32 lo = 0, hi = 0;
        bool lazy = false;
        char at = 0;
        u32 g = 0;
    };
    static Tree parse(const u8*& p, const u8* e) {
        const auto need = [&](size_t n) {
            if ((size_t)(e - p) < n)
                throw std::length_error("program");
        };
        const auto num = [&] {
            need(2);
            p += 2;
            return (u32)(p[-2] | p[-1] << 8);
        };
        need(1);
        Tree t{(char)*p++, {}};
        u32 kids = 0;
        switch (t.k) {
        case 'S':
            need(32);
            memcpy(t.s.w, p, 32);
            p += 32;
            break;
        case 'C':
        case '|':
            kids = num();
            break;
        case 'r':
        case 'R':
            t.lazy = t.k == 'r';
            t.k = 'R';
            t.lo = num();
            t.hi = num();
            if (t.hi == 0xFFFF)
                t.hi = INF;
            kids = 1;
            break;
        case 'A':
            need(1);
            t.at = (char)*p++;
            break;
        case '<':
        case 'N':
        case '>':
        case '!':
        case '*':
            kids = 1;
            break;
        case '(':
            t.g = num();
            kids = 1;
            break;
        case '\\':
            t.g = num();
            t.lo = num();  // 1: in any case
            break;
        case ':':
            t.g = num();
            kids = 2;
            break;
        default:
            throw std::length_error("program");  // ? of the first part: something is missing
        }
        for (u32 i = 0; i < kids; i++)
            t.v.push_back(parse(p, e));
        return t;
    }
    static const Tree& bare(const Tree& t) { return t.k == 'C' && t.v.size() == 1 ? bare(t.v[0]) : t; }
    static bool nullable(const Tree& t) {
        switch (t.k) {
        case 'S':
            return false;
        case 'C':
        case '(':
        case '*':
            return std::all_of(t.v.begin(), t.v.end(), nullable);
        case '|':
        case ':':
            return std::any_of(t.v.begin(), t.v.end(), nullable);
        case 'R':
            return !t.lo || nullable(t.v[0]);
        default:
            return true;
        }
    }
    static bool holds(const Tree& t, const char* kinds) {
        return strchr(kinds, t.k) || std::any_of(t.v.begin(), t.v.end(), [&](auto& x) { return holds(x, kinds); });
    }
    // the length of all matches of a lookbehind
    static u32 width(const Tree& t) {
        u32 n = 0;
        switch (t.k) {
        case 'S':
            return 1;
        case 'C':
        case '(':
        case '*':
            for (auto& x : t.v)
                n += width(x);
            return n;
        case '|':
            for (auto& x : t.v)
                if (width(x) != width(t.v[0]))
                    throw std::length_error("lookbehind");
            return t.v.empty() ? 0 : width(t.v[0]);
        case 'R':
            if (t.lo != t.hi)
                throw std::length_error("lookbehind");
            return t.lo * width(t.v[0]);
        case '\\':
        case ':':
            throw std::length_error("lookbehind");
        default:
            return 0;
        }
    }
    static bool sets(const Tree& t, std::vector<BSet>& o) {
        if (t.k == 'S')
            o.push_back(t.s);
        return t.k == 'S' || (t.k == 'C' && std::all_of(t.v.begin(), t.v.end(), [&](auto& x) { return sets(x, o); }));
    }

    // ---- places in the expression
    struct Node {
        Op op;
        u32 next = 0, x = 0;     // x: the other way (SPLIT, COND), the start of what is inside (SUB), the group
        u32 lo = 0, hi = 0;      // RUN; SUB, PEEK: bytes to go back first
        bool lazy = false;       // RUN
        bool no = false;         // SUB, PEEK: it must not match
        bool sets = false;       // SUB: groups inside are referred to
        bool any_case = false;   // REF
        char at = 0;             // AT
        u8 look = 0;             // SUB
        BSet s;                  // SET, RUN
        std::vector<BSet> peek;  // PEEK
        // what follows from the others
        bool memo = false;    // no state twice here
        bool loop = false;    // SPLIT: of what can be empty: it would go on for ever
        bool recurs = false;  // CLOSE: a match needs the text of the group once more, further on
        bool checks = false;  // RUN: conditions come next
        bool whole = false;   // RUN: gives back nothing
        bool free = false;    // a match can go on from here whatever the next byte is, also at the end
        BSet first;           // else with these bytes
        int ref = -1;         // the reference that comes next in any case, after `skip` bytes and conditions
        u32 skip = 0;
        u32 caps = 0, opened = 0;  // groups of which the text, or the start, matters from here on
    };
    std::vector<Node> v;
    std::vector<RxDfa::Lut> ends, starts;  // RUN: bytes that end it; of all: bytes of `first`
    std::vector<u32> group;                // numbers of the groups that are referred to
    u32 start = 0;
    u32 lead = INF;       // the unbounded RUN that every match begins with
    u32 echo = INF;       // the group is the text of `lead`, and so many bytes after its end it has to stand again
    bool slides = false;  // a match begins with `lead`, unless groups open, and then goes on over any byte of it
    RxDfa::Lut prior;     // bytes that can stand before a match
    int atomic = 0, ahead = 0;  // build() is inside so many atomic groups, lookaheads
    u32 any_case = 0;           // groups with a reference in any case

    u32 add(Op op, u32 next) {
        if (v.size() >= MOST_NODES)
            throw std::length_error("expression");
        v.push_back({op, next});
        return (u32)v.size() - 1;
    }
    u32 slot(u32 g) const { return std::find(group.begin(), group.end(), g) - group.begin(); }
    void refers(const Tree& t) {
        if ((t.k == '\\' || t.k == ':') && slot(t.g) == group.size())
            group.push_back(t.g);
        for (auto& x : t.v)
            refers(x);
    }
    bool sets_group(const Tree& t) const {
        return (t.k == '(' && slot(t.g) < group.size()) ||
               std::any_of(t.v.begin(), t.v.end(), [&](auto& x) { return sets_group(x); });
    }
    u32 build(const Tree& t, u32 to) {
        switch (t.k) {
        case 'S': {
            const u32 i = add(SET, to);
            v[i].s = t.s;
            return i;
        }
        case 'C':
            for (size_t i = t.v.size(); i-- > 0;)
                to = build(t.v[i], to);
            return to;
        case '|': {
            if (t.v.empty()) {  // never
                const u32 i = add(SET, to);
                return i;
            }
            u32 r = build(t.v.back(), to);
            for (size_t i = t.v.size() - 1; i-- > 0;) {
                const u32 a = build(t.v[i], to);
                r = add(SPLIT, r);
                v[r].x = a;
            }
            return r;
        }
        case 'R': {
            const Tree& b = bare(t.v[0]);
            if (b.k == 'S') {
                if (t.lo == 1 && t.hi == 1)
                    return build(b, to);
                const u32 i = add(RUN, to);
                v[i].s = b.s;
                v[i].lo = t.lo;
                v[i].hi = t.hi;
                v[i].lazy = t.lazy;
                return i;
            }
            const auto either = [&](u32 body, u32 on) {  // the first way is tried first
                const u32 r = add(SPLIT, t.lazy ? body : on);
                v[r].x = t.lazy ? on : body;
                return r;
            };
            u32 r = to;
            if (t.hi == INF) {
                if (nullable(b) && (sets_group(b) || atomic))
                    throw std::length_error("a loop of what can be empty");  // when it ends would matter
                r = either(0, to);
                v[r].loop = nullable(b);
                const u32 body = build(b, r);
                (t.lazy ? v[r].next : v[r].x) = body;
            } else
                for (u32 i = t.lo; i < t.hi; i++)
                    r = either(build(b, r), to);
            for (u32 i = 0; i < t.lo; i++)
                r = build(b, r);
            return r;
        }
        case 'A': {
            const u32 i = add(AT, to);
            v[i].at = t.at;
            return i;
        }
        case '(': {
            const u32 g = slot(t.g);
            if (g == group.size())
                return build(t.v[0], to);
            const u32 e = add(CLOSE, to);
            v[e].x = g;
            v[e].recurs = !ahead;
            const u32 b = build(t.v[0], e), i = add(OPEN, b);
            v[i].x = g;
            return i;
        }
        case '\\': {
            const u32 i = add(REF, to);
            v[i].x = slot(t.g);
            v[i].any_case = t.lo;
            any_case |= t.lo << v[i].x;
            return i;
        }
        case ':': {
            const u32 a = build(t.v[0], to), b = build(t.v[1], to), i = add(COND, a);
            v[i].x = b;
            v[i].lo = slot(t.g);
            return i;
        }
        default: {
            const Tree& all = bare(t.v[0]);
            if (t.k == '*' && all.k == 'R' && !all.lazy && all.hi == INF && bare(all.v[0]).k == 'S') {
                const u32 i = build(all, to);
                v[i].whole = v[i].op == RUN;
                return i;
            }
            const bool behind = t.k == '<' || t.k == 'N', no = t.k == 'N' || t.k == '!';
            std::vector<BSet> s;
            u32 i;
            if (t.k != '*' && sets(t.v[0], s)) {
                i = add(PEEK, to);
                v[i].lo = behind ? (u32)s.size() : 0;
                v[i].peek = std::move(s);
            } else {
                const u32 w = behind ? width(t.v[0]) : 0;
                (t.k == '*' ? atomic : ahead)++;
                const u32 b = build(t.v[0], add(ACC, 0));
                (t.k == '*' ? atomic : ahead)--;
                i = add(SUB, to);
                v[i].x = b;
                v[i].lo = w;
                v[i].look = t.k == '*' ? ATOM : behind ? BEHIND : AHEAD;
                v[i].sets = sets_group(t.v[0]);
            }
            v[i].no = no;
            return i;
        }
        }
    }
    // the reference that every way from i comes to first, after as many bytes on each (skip)
    int leads(u32 i, u32& skip, int depth) const {
        const Node& n = v[i];
        if (depth > 40)
            return -1;
        switch (n.op) {
        case REF:
            return (int)i;
        case SET:
            skip++;
            return leads(n.next, skip, depth + 1);
        case RUN:
            skip += n.lo;
            return n.lo == n.hi && skip < 1000 ? leads(n.next, skip, depth + 1) : -1;
        case AT:
        case PEEK:
        case OPEN:
            return leads(n.next, skip, depth + 1);
        case SUB:
            return n.look == ATOM || n.sets ? -1 : leads(n.next, skip, depth + 1);
        case CLOSE: {
            const int r = leads(n.next, skip, depth + 1);
            return r >= 0 && v[r].x == n.x ? -1 : r;
        }
        case SPLIT: {
            u32 other = skip;
            const int a = leads(n.next, skip, depth + 1), b = a < 0 ? -1 : leads(n.x, other, depth + 1);
            return b >= 0 && skip == other && v[a].x == v[b].x && v[a].any_case == v[b].any_case ? a : -1;
        }
        default:
            return -1;
        }
    }
    // the first item that every way from i comes to, with only conditions before it, or INF
    u32 meet(u32 i, int depth) const {
        const Node& n = v[i];
        if (depth > 10)
            return INF;
        if (n.op == SPLIT) {
            const u32 a = meet(n.x, depth + 1);
            return a == meet(n.next, depth + 1) ? a : INF;
        }
        return n.op == OPEN || n.op == AT || n.op == PEEK ? meet(n.next, depth + 1) : i;
    }
    // the bytes that can stand before a match that begins at i (not before: with none, too)
    BSet before(u32 i, int depth) const {
        const Node& n = v[i];
        const BSet any = ~BSet(), word = word_set();
        BSet s = any;
        if (depth > 40)
            return any;
        if (n.op == SPLIT)
            return before(n.x, depth + 1) | before(n.next, depth + 1);
        if (n.op != AT && n.op != PEEK && n.op != OPEN)
            return any;
        if (n.op == PEEK && n.lo && !n.no)
            s = n.peek.back();
        else if (n.op == AT && n.at == '^') {
            s = BSet();
            s.add('\n');
        } else if (n.op == AT && n.at == 'A')
            s = BSet();
        else if (n.op == AT && (n.at == 'b' || n.at == 'B') && !v[n.next].free) {
            const BSet f = v[n.next].first;
            if ((f & ~word).none())
                s = n.at == 'b' ? ~word : word;
            else if ((f & word).none())
                s = n.at == 'b' ? word : ~word;
        }
        return s & before(n.next, depth + 1);
    }
    // does a condition on the bytes around come next, or more than one byte?
    bool conditions(u32 i, int depth) const {
        const Op o = v[i].op;
        if (o == AT || o == PEEK || depth > 10)
            return depth <= 10;
        if (o == SET)  // (a second byte can be looked at as well)
            return v[v[i].next].op == SET || conditions(v[i].next, depth + 1);
        return ((o == OPEN || o == CLOSE) && conditions(v[i].next, depth + 1)) ||
               (o == SPLIT && (conditions(v[i].next, depth + 1) || conditions(v[i].x, depth + 1)));
    }
    // is the group that ends at i one repeat, some sets and conditions? Then each of its texts is found once
    bool single(u32 i, u32 e) const {
        for (int runs = 0; i != e; i = v[i].next)
            if (v[i].op == SPLIT || v[i].op == SUB || v[i].op == COND || v[i].op == REF || (v[i].op == RUN && runs++) ||
                v[i].op == OPEN || v[i].op == CLOSE)
                return false;
        return true;
    }
    void study() {
        for (bool more = true; more;) {
            more = false;
            for (auto& n : v) {
                BSet f;
                bool free = false;
                u32 caps = 0, opened = 0;
                const auto with = [&](u32 i) {
                    f = f | v[i].first;
                    free |= v[i].free;
                };
                const auto lives = [&](u32 i) {
                    caps |= v[i].caps;
                    opened |= v[i].opened;
                };
                if (n.op != ACC)
                    lives(n.next);
                switch (n.op) {
                case SET:
                    f = n.s;
                    break;
                case RUN:
                    f = n.s;
                    if (!n.lo)
                        with(n.next);
                    break;
                case SPLIT:
                    with(n.next);
                    with(n.x);
                    lives(n.x);
                    break;
                case COND:
                    with(n.next);
                    with(n.x);
                    lives(n.x);
                    caps |= 1u << n.lo;
                    break;
                case SUB:
                    with(n.look == ATOM ? n.x : n.next);
                    lives(n.x);
                    break;
                case REF:
                    free = true;
                    caps |= 1u << n.x;
                    break;
                case ACC:
                    free = true;
                    break;
                case CLOSE:
                    with(n.next);
                    caps &= ~(1u << n.x);
                    opened |= 1u << n.x;
                    break;
                case OPEN:
                    with(n.next);
                    opened &= ~(1u << n.x);
                    break;
                default:
                    with(n.next);
                }
                more |= free != n.free || !(f == n.first) || caps != n.caps || opened != n.opened;
                n.free = free;
                n.first = f;
                n.caps = caps;
                n.opened = opened;
            }
        }
        // the groups that every way to the end refers to
        std::vector<u32> must(v.size(), ~0u);
        for (bool more = true; more;) {
            more = false;
            for (u32 i = 0; i < v.size(); i++) {
                const Node& n = v[i];
                u32 m = n.op == ACC ? 0 : must[n.next];
                if (n.op == SPLIT || n.op == COND)
                    m &= must[n.x];
                else if (n.op == REF)
                    m |= 1u << n.x;
                else if (n.op == CLOSE)
                    m &= ~(1u << n.x);
                else if (n.op == SUB && !n.no)
                    m |= must[n.x];
                more |= m != must[i];
                must[i] = m;
            }
        }
        u32 far = 0;  // groups with a reference that may be anywhere further on
        for (auto& n : v)
            far |= n.op == RUN && n.hi == INF && n.s.count() >= 64 ? n.caps : 0;
        for (auto& n : v) {
            if (n.op == CLOSE)
                n.recurs &= (must[n.next] & far) >> n.x & 1;
            if (n.op == RUN)
                n.checks = conditions(n.next, 0);
        }
        std::vector<u32> in(v.size(), 0);
        for (auto& n : v) {
            if (n.op == ACC)
                continue;
            in[n.next] += n.op == RUN ? 2 : 1;
            if (n.op == SPLIT || n.op == SUB || n.op == COND)
                in[n.x]++;
        }
        in[start]++;
        for (u32 i = 0; i < v.size(); i++) {
            if (in[i] < 2 || v[i].op == ACC)
                continue;
            if (v[i].op != CLOSE)
                v[i].memo = true;
            else {  // (before it the start of the group would count)
                bool once = false;
                for (auto& n : v)
                    once |= n.op == OPEN && n.x == v[i].x && single(n.next, i);
                const Op o = v[v[i].next].op;
                if (!once && o != CLOSE && o != ACC)
                    v[v[i].next].memo = true;
            }
        }
        for (u32 i = 0; i < v.size(); i++) {
            v[i].ref = leads(i, v[i].skip, 0);
            starts.push_back(table(v[i].first));
            ends.push_back(table(~v[i].s));
        }
        prior = table(before(start, 0));
        lead = meet(start, 0);
        if (lead != INF && (v[lead].op != RUN || v[lead].hi != INF))
            lead = INF;
        if (lead != INF && v[v[lead].next].op == CLOSE) {
            const u32 g = v[v[lead].next].x;
            u32 skip = 0;
            const int r = leads(v[v[lead].next].next, skip, 0);
            for (auto& n : v)
                if (r >= 0 && v[r].x == g && !v[r].any_case && n.op == OPEN && n.x == g && n.next == lead)
                    echo = skip;
        }
        if (lead != INF && !v[lead].whole) {
            u32 a = start, b = v[lead].next;
            while (v[a].op == OPEN)
                a = v[a].next;
            while (v[b].op == CLOSE)
                b = v[b].next;
            // (in a group that is still open there the byte before would make its text longer)
            slides = a == lead && v[b].op == RUN && v[b].hi == INF && !v[b].whole && !v[b].opened &&
                     (v[lead].s & ~v[b].s).none();
        }
        best = far || (lead != INF && group.size() < 2 && !v[v[lead].next].free);
    }
    static RxDfa::Lut table(const BSet& s) {
        RxDfa::Lut l;
        for (int c = 0; c < 256; c++)
            l.t[c] = s.has((u8)c) ? 255 : 0;
        return l;
    }

public:
    // the last part of a program: the whole expression, if the first lets more through (a ? in it)
    void open(const std::string& prog) {
        try {
            const u8 *p = (const u8*)prog.data(), *e = p + prog.size();
            RxTree rest;
            rest.parse(p, e);
            if (p == e)
                p = (const u8*)prog.data();
            const Tree t = parse(p, e);
            refers(t);
            if (group.size() > MOST_GROUPS)
                return;
            start = build(t, add(ACC, 0));
            study();
            ok = true;
        } catch (const std::length_error&) {
            v.clear();
        }
    }

    // ---- one thread
    class Walk {
        struct Slot {
            u64 a, b;
            u32 x, y, event;
        };
        struct Text {
            u64 hash;
            u32 at, n, id, event;
        };
        struct Frame {
            enum Kind : u8 { GO, NEXT, CAP, OPENED } kind;
            bool down;
            u32 n, i, z;  // GO: a place; NEXT: the repeat n may still end at i to z; CAP, OPENED: what group n was
        };
        struct Cap {
            u32 a = INF, z = 0;
        };
        const RxExact& R;
        const u8* p = nullptr;
        u32 n = 0;
        u64 steps = 0, most = 0, plain = 0;  // plain: so many before states are kept
        std::vector<Slot> seen;
        std::vector<Text> texts;
        std::vector<Frame> stack;
        std::vector<u64> sums;  // hashes of what comes before a place
        struct Chain {
            std::vector<u32> after, heads, many;  // many: places with these letters, by their hash as heads
        };
        Chain chains[3];  // the next place with the same 4, 8, 16 letters, in any case
        struct Again {
            u32 a = INF, z = 0, at = 0;
        };
        std::vector<Again> last;  // of each group: the text [a, z) stands again at `at`, and not between z and there
        std::vector<Cap> cap;
        std::vector<u32> opened;
        struct Run {
            u32 a = 1, z = 0;        // the text of the class that was found last
            u32 from = 1, stop = 0;  // from here on no byte fits what comes next, but maybe that at `stop`
        };
        std::vector<Run> runs;  // of each RUN
        u32 event = 0, used = 0, known = 0, room = 0, inside = 0, calls = 0, depth = 0;
        bool out = false;  // too many steps
        u64 scanned = 0;   // steps of occurs() that read the text: when they are many, a Chain costs less
        u32 shift = 46;    // 64 - bits of the numbers of letters()
        static constexpr u32 LONG = 1 << 15, WIDE = 2048, FAR = 8;  // FAR: steps for a place that is not in the cache

        static u64 mix(u64 a, u64 b) {
            const unsigned __int128 x = (unsigned __int128)(a ^ 0x9E3779B97F4A7C15ULL) * (b ^ 0xD6E8FEB86659FD93ULL);
            return (u64)x ^ (u64)(x >> 64);
        }
        static u8 low(u8 c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; }
        static u32 find(const RxDfa::Lut& l, const u8* p, u32 i, u32 e) {  // the first byte of a set in [i, e), or e
#ifdef __AVX512VBMI__
            for (; i < e; i += 64) {
                const u32 k = e - i;
                const __mmask64 in = k >= 64 ? ~0ULL : (1ULL << k) - 1,
                                m = in & _mm512_movepi8_mask(RxDfa::look(l.t, _mm512_maskz_loadu_epi8(in, p + i)));
                if (m)
                    return i + (u32)__builtin_ctzll(m);
            }
            return e;
#else
            while (i < e && !l.t[p[i]])
                i++;
            return i;
#endif
        }
        // the first place from i on where a match may begin, by the bytes there and before it
        u32 begins(u32 i) const {
            const RxDfa::Lut& f = R.starts[R.start];
            if (!i && n) {
                if (f.t[p[0]])
                    return 0;
                i = 1;
            }
#ifdef __AVX512VBMI__
            for (; i < n; i += 64) {
                const u32 k = n - i;
                const __mmask64 in = k >= 64 ? ~0ULL : (1ULL << k) - 1,
                                m = in & _mm512_test_epi8_mask(
                                             RxDfa::look(f.t, _mm512_maskz_loadu_epi8(in, p + i)),
                                             RxDfa::look(R.prior.t, _mm512_maskz_loadu_epi8(in, p + i - 1)));
                if (m)
                    return i + (u32)__builtin_ctzll(m);
            }
            return n;
#else
            while (i < n && !(f.t[p[i]] && R.prior.t[p[i - 1]]))
                i++;
            return i;
#endif
        }
        // the entry of a key, made if there is none (fresh). null: there are too many
        Slot* entry(u64 a, u64 b, bool& fresh) {
            if (2 * (used + 1) > seen.size()) {
                if (used >= room)
                    return nullptr;
                std::vector<Slot> old(std::max<size_t>(1024, 2 * seen.size()), Slot{0, 0, 0, 0, 0});
                old.swap(seen);
                for (auto& s : old)
                    if (s.event == event) {
                        size_t h = mix(s.a, s.b) & (seen.size() - 1);
                        while (seen[h].event == event)
                            h = (h + 1) & (seen.size() - 1);
                        seen[h] = s;
                    }
            }
            size_t h = mix(a, b) & (seen.size() - 1);
            for (; seen[h].event == event; h = (h + 1) & (seen.size() - 1))
                if (seen[h].a == a && seen[h].b == b) {
                    fresh = false;
                    return &seen[h];
                }
            used++;
            seen[h] = {a, b, 0, 0, event};
            fresh = true;
            return &seen[h];
        }
        u64 hash(u32 a, u32 m) {
            if (m <= 64) {
                const __m512i x = _mm512_maskz_loadu_epi8(m == 64 ? ~0ULL : (1ULL << m) - 1, p + a);
                alignas(64) u64 w[8];
                _mm512_store_si512(w, x);
                u64 h = m;
                for (u32 i = 0; 8 * i < m; i++)
                    h = mix(h, w[i]);
                return h;
            }
            constexpr u64 M = 0x9FB21C651E98DF25ULL;
            if (sums.empty()) {
                sums.resize((size_t)n + 1);
                for (u32 i = 0; i < n; i++)
                    sums[i + 1] = sums[i] * M + p[i] + 1;
                steps += n;
            }
            u64 pow = 1, x = M;
            for (u32 k = m; k; k >>= 1, x *= x)
                if (k & 1)
                    pow *= x;
            return mix(sums[a + m] - sums[a] * pow, m);
        }
        // a number for the text [a, z), the same for the same text
        u32 number(u32 a, u32 z) {
            const u32 m = z - a;
            const u64 k = hash(a, m);
            if (2 * (known + 1) > texts.size()) {
                std::vector<Text> old(std::max<size_t>(1024, 2 * texts.size()), Text{0, 0, 0, 0, 0});
                old.swap(texts);
                for (auto& s : old)
                    if (s.event == event) {
                        size_t h = s.hash & (texts.size() - 1);
                        while (texts[h].event == event)
                            h = (h + 1) & (texts.size() - 1);
                        texts[h] = s;
                    }
            }
            size_t h = k & (texts.size() - 1);
            for (; texts[h].event == event; h = (h + 1) & (texts.size() - 1))
                if (texts[h].hash == k && texts[h].n == m) {
                    steps += m / 32;
                    if (texts[h].at == a || !memcmp(p + texts[h].at, p + a, m))
                        return texts[h].id;
                }
            texts[h] = {k, a, m, ++known, event};
            return known;
        }
        // the groups that matter at x as one number. false: there are too many
        bool state(const Node& x, u64& o) {
            u32 k = 0;
            bool one = true;
            const auto put = [&](u32 y) {
                if (one) {
                    k = y;
                    one = false;
                    return true;
                }
                bool fresh;
                Slot* s = entry(1ULL << 63 | k, y, fresh);
                if (!s)
                    return false;
                if (fresh)
                    s->x = used;
                k = s->x;
                return true;
            };
            for (u32 m = x.caps; m; m &= m - 1) {
                const Cap& c = cap[__builtin_ctz(m)];
                if (!put(c.a == INF ? 0 : number(c.a, c.z)))
                    return false;
            }
            for (u32 m = x.opened; m; m &= m - 1)
                if (!put(opened[__builtin_ctz(m)] + 1))
                    return false;
            o = (u64)inside << 32 | k;
            return true;
        }
        // has the search been here already?
        bool again(u32 q, u32 i) {
            u64 k;
            bool fresh = true;
            if (state(R.v[q], k))
                entry((u64)q << 32 | i, k, fresh);
            return !fresh;
        }
        // has the repeat q, up to z, been followed from i or an earlier place?
        bool followed(u32 q, u32 i, u32 z) {
            u64 k;
            bool fresh;
            Slot* s = state(R.v[q], k) ? entry(1ULL << 62 | q, k, fresh) : nullptr;
            if (!s)
                return false;
            if (!fresh && s->x <= i && i <= s->y)
                return true;
            s->x = i;
            s->y = z;
            return false;
        }
        bool equal(u32 a, u32 b, u32 m, bool any_case) {
            steps += m / 32;
            if (!any_case)
                return !memcmp(p + a, p + b, m);
            for (u32 i = 0; i < m; i++)
                if (low(p[a + i]) != low(p[b + i]))
                    return false;
            return true;
        }
        u32 letters(u32 i, u32 m) const {
            const __m128i x = _mm_or_si128(_mm_maskz_loadu_epi8((__mmask16)((1u << m) - 1), p + i), _mm_set1_epi8(32));
            return (u32)(mix(_mm_extract_epi64(x, 0), _mm_extract_epi64(x, 1)) >> shift);
        }
        const Chain& chain(u32 k) {
            Chain& c = chains[k];
            const u32 m = 4u << k;
            if (c.after.empty()) {
                c.after.resize(n);
                c.heads.assign(1ULL << (64 - shift), INF);
                c.many.assign(1ULL << (64 - shift), 0);
                for (u32 i = n - m + 1; i-- > 0;) {
                    const u32 h = letters(i, m);
                    c.after[i] = c.heads[h];
                    c.heads[h] = i;
                    c.many[h]++;
                }
                steps += n;
            }
            return c;
        }
        // the first place in [i, z] where a byte stands m times in a row, or INF
        u32 row(u8 c, u32 m, u32 i, u32 z) {
            const __m512i C = _mm512_set1_epi8((char)c);
            for (u32 sure = i; i <= z;) {  // from i to sure there is only c
                u32 e = i + m;
                bool good = true;
                while (e > sure) {  // the last other byte
                    steps++;
                    const u32 k = std::min(64u, e - sure);
                    const __mmask64 in = k == 64 ? ~0ULL : (1ULL << k) - 1,
                                    other = _mm512_mask_cmpneq_epi8_mask(in, _mm512_maskz_loadu_epi8(in, p + e - k), C);
                    if (other) {
                        e = e - k + 64 - (u32)__builtin_clzll(other);
                        good = false;
                        break;
                    }
                    e -= k;
                }
                if (good)
                    return i;
                sure = i + m;
                i = e;
            }
            return INF;
        }
        // the first place in [i, z] where the text of c stands again, or INF. from: a place before i where
        // it stands, or the first `sure` bytes of it
        u32 occurs(const Cap& c, u32 i, u32 z, bool any_case, u32 from, u32 sure = INF) {
            const u32 m = c.z - c.a;
            if (m > n || i > (z = std::min(z, n - m)))
                return INF;
            if (!m)
                return i;
            if (m >= 4 && !any_case && p[c.a] == p[c.a + 1] && !memcmp(p + c.a, p + c.a + 1, m - 1))
                return row(p[c.a], m, i, z);
            if ((scanned > 2ULL * n + LONG || !keep) && m >= 4 && from < i) {
                const u32 k = m >= 16 ? 2 : m >= 8 ? 1 : 0, w = 4u << k;
                const Chain& l = chain(k);
                // the letters of the text that are the rarest here, of a few
                u32 o = 0, least = INF;
                for (u32 j = 0, step = std::max(1u, (m - w) / 16); j + w <= m && least > 8; j += step) {
                    const u32 h = l.many[letters(c.a + j, w)];
                    if (h < least) {
                        least = h;
                        o = j;
                    }
                }
                u32 x = l.after[(o + w <= sure ? from : c.a) + o];
                for (; x < i + o; x = l.after[x])
                    steps += FAR;
                for (; x <= z + o && x != INF; x = l.after[x]) {
                    steps += FAR;
                    if (equal(c.a, x - o, m, any_case))
                        return x - o;
                }
                return INF;
            }
            const u8 *w = p + c.a, a = w[0], b = w[m - 1];
            const auto both = [&](u8 x) {
                return any_case && ((x | 32) >= 'a' && (x | 32) <= 'z') ? (u8)(x ^ 32) : x;
            };
            const __m512i A = _mm512_set1_epi8((char)a), A2 = _mm512_set1_epi8((char)both(a)),
                          B = _mm512_set1_epi8((char)b), B2 = _mm512_set1_epi8((char)both(b));
            for (; i <= z; i += 64) {
                steps++;
                scanned++;
                const u32 k = z - i + 1;
                const __mmask64 in = k >= 64 ? ~0ULL : (1ULL << k) - 1;
                const __m512i x = _mm512_maskz_loadu_epi8(in, p + i), y = _mm512_maskz_loadu_epi8(in, p + i + m - 1);
                __mmask64 h = in & (_mm512_cmpeq_epi8_mask(x, A) | _mm512_cmpeq_epi8_mask(x, A2)) &
                              (_mm512_cmpeq_epi8_mask(y, B) | _mm512_cmpeq_epi8_mask(y, B2));
                for (; h; h &= h - 1) {
                    const u32 at = i + (u32)__builtin_ctzll(h);
                    steps++;
                    if (m < 3 || equal(c.a, at, m, any_case))
                        return at;
                }
                if (k <= 64)
                    break;
            }
            return INF;
        }
        // the text of group g, which was just found, stands again further on (Node::recurs)
        bool recurs(u32 g) {
            const Cap& c = cap[g];
            Again& l = last[g];
            const bool any_case = R.any_case >> g & 1;
            u32 i = c.z, from = c.a, sure = INF;
            if (l.a == c.a && l.z <= c.z) {  // a longer text stands only where the shorter one does
                if (l.at == INF)
                    return false;
                if (l.at >= i && equal(c.a, l.at, std::min(c.z - c.a, n - l.at), any_case) && c.z - c.a <= n - l.at) {
                    l.z = c.z;
                    return true;
                }
                from = l.at;
                sure = l.z - l.a;
                i = std::max(i, l.at + 1);
            }
            l = {c.a, c.z, occurs(c, i, n, any_case, from, sure)};
            return l.at != INF;
        }
        // do the next conditions and few bytes fit at i, as far as they do not depend on groups?
        bool holds(u32 q, u32 i, int depth = 0) {
            const Node& x = R.v[q];
            steps++;
            switch (x.op) {
            case AT:
                return at(x, i) && holds(x.next, i, depth + 1);
            case PEEK:
                return peek(x, i) && holds(x.next, i, depth + 1);
            case OPEN:
            case CLOSE:
                return holds(x.next, i, depth + 1);
            case SPLIT:
                return depth > 5 || holds(x.x, i, depth + 1) || holds(x.next, i, depth + 1);
            case SET:
                return i < n && x.s.has(p[i]) && (depth > 3 || holds(x.next, i + 1, depth + 1));
            default:
                return x.free || (i < n && x.first.has(p[i]));
            }
        }
        bool at(const Node& x, u32 i) const {
            return RxNfa::holds(x.at, kind(i ? (int)p[i - 1] : -1), kind(i < n ? (int)p[i] : -1));
        }
        bool peek(const Node& x, u32 i) const {
            bool m = i >= x.lo && i - x.lo + x.peek.size() <= n;
            for (size_t k = 0; m && k < x.peek.size(); k++)
                m = x.peek[k].has(p[i - x.lo + k]);
            return m != x.no;
        }
        // the first place in [k, f.z] at which what comes after the repeat of f can begin, by its first byte and the
        // conditions before that, or INF
        u32 next(const Frame& f, u32 k) {
            const Node& x = R.v[f.n];
            const Node& y = R.v[x.next];
            if (k > f.z)
                return INF;
            if (y.free && !x.checks)
                return k;
            Run& r = runs[f.n];
            const auto fits = [&](u32 j) {
                return x.checks ? holds(x.next, j) : j < n && y.first.has(p[j]);
            };
            if (k < r.from || k > r.stop)
                r.from = r.stop = k;
            while (r.stop < f.z && !fits(r.stop)) {
                if (y.free) {
                    r.stop++;
                    continue;
                }
                const u32 e = std::min(n, f.z + 1), j = find(R.starts[x.next], p, r.stop + 1, e);
                steps += (j - r.stop) / 64;
                r.stop = std::min(j, f.z);
            }
            return r.stop <= f.z && fits(r.stop) ? r.stop : INF;
        }
        // the next place where the repeat of f may end; f then holds what is left
        bool stop(Frame& f, u32& i) {
            const Node& x = R.v[f.n];
            const Node& y = R.v[x.next];
            if (f.i > f.z || f.i == INF)
                return false;
            if (f.down) {
                for (u32 k = f.z + 1; k-- > f.i;) {
                    steps++;
                    if (y.free || (k < n && y.first.has(p[k]))) {
                        i = k;
                        if (k == f.i)
                            f.i = INF;
                        else
                            f.z = k - 1;
                        return true;
                    }
                }
                return false;
            }
            u32 k = f.i;
            if (y.ref >= 0) {
                const u32 g = R.v[y.ref].x;
                const Cap& c = cap[g];
                const Again& l = last[g];
                if (c.a == INF)
                    return false;
                const u32 m = c.z - c.a, z = f.z + y.skip;
                const bool any_case = R.v[y.ref].any_case;
                k += y.skip;
                // (the place before is mostly the last one that was found)
                const bool there = k > c.a && k - c.a > m && k <= n && m <= n - k && equal(c.a, k - 1, m, any_case);
                u32 from = there ? k - 1 : c.a;
                bool found = false;
                if (l.a == c.a && l.z == c.z && k >= l.z && k <= l.at) {
                    if (l.at == INF || l.at > z)
                        return false;
                    k = from = l.at;
                    found = equal(c.a, k, m, any_case);
                }
                for (;;) {  // until what comes before the text fits as well
                    const u32 j = next(f, k - y.skip);
                    if (j == INF)
                        return false;
                    if (found && j == k - y.skip)
                        break;
                    k = occurs(c, j + y.skip, z, any_case, from);
                    if (k == INF)
                        return false;
                    if (k == j + y.skip)
                        break;
                    from = k;
                    found = true;
                }
                k -= y.skip;
            } else
                k = next(f, k);
            if (k == INF)
                return false;
            i = k;
            f.i = k + 1;
            return true;
        }
        u32 end_of_run(u32 q, u32 i) {
            Run& r = runs[q];
            if (i < r.a || i > r.z) {
                r = {i, find(R.ends[q], p, i, n)};
                steps += (r.z - i) / 64;
            }
            return r.z;
        }
        void keep_groups() {
            for (u32 g = 0; g < cap.size(); g++) {
                stack.push_back({Frame::CAP, false, g, cap[g].a, cap[g].z});
                stack.push_back({Frame::OPENED, false, g, opened[g], 0});
            }
        }
        // a match of what begins at the place q of the expression, from i on; e: where it ends. first: the one that
        // PCRE2 finds, else any
        bool run(u32 q, u32 i, bool first, u32& e) {
            const size_t base = stack.size();
            for (;;) {
                const Node& x = R.v[q];
                bool good = true;
                if (++steps > most) {
                    out = true;
                    stack.resize(base);
                    return false;
                }
                if (x.memo && (x.loop || steps > plain) && again(q, i))
                    good = false;
                else
                    switch (x.op) {
                    case SET:
                        good = i < n && x.s.has(p[i]);
                        i++;
                        q = x.next;
                        break;
                    case RUN: {
                        const u32 z = end_of_run(q, i), to = x.hi < z - i ? i + x.hi : z;
                        if (z - i < x.lo) {
                            good = false;
                            break;
                        }
                        // (looking for the string in a short text costs less than its number)
                        if (!first && x.hi == INF && !x.opened && (R.v[x.next].ref < 0 || z - i > WIDE) &&
                            followed(q, i, z)) {
                            good = false;
                            break;
                        }
                        Frame f{Frame::NEXT, first && !x.lazy, q, x.whole ? z : i + x.lo, to};
                        good = stop(f, i);
                        if (good && f.i <= f.z)
                            stack.push_back(f);
                        q = x.next;
                        break;
                    }
                    case SPLIT: {
                        const auto fits = [&](const Node& y) {
                            return y.free || (i < n && y.first.has(p[i]));
                        };
                        const bool a = fits(R.v[x.x]), b = fits(R.v[x.next]);
                        good = a || b;
                        if (a && b)
                            stack.push_back({Frame::GO, false, x.next, i, 0});
                        q = a ? x.x : x.next;
                        break;
                    }
                    case AT:
                        good = at(x, i);
                        q = x.next;
                        break;
                    case PEEK:
                        good = peek(x, i);
                        q = x.next;
                        break;
                    case OPEN:
                        stack.push_back({Frame::OPENED, false, x.x, opened[x.x], 0});
                        opened[x.x] = i;
                        q = x.next;
                        break;
                    case CLOSE:
                        stack.push_back({Frame::CAP, false, x.x, cap[x.x].a, cap[x.x].z});
                        cap[x.x] = {opened[x.x], i};
                        if (x.recurs && !recurs(x.x)) {  // nor does a longer text
                            good = false;
                            cap[x.x] = {stack.back().i, stack.back().z};
                            stack.pop_back();
                            if (stack.size() > base && stack.back().kind == Frame::NEXT && !stack.back().down &&
                                R.v[stack.back().n].next == q)
                                stack.pop_back();
                        }
                        q = x.next;
                        break;
                    case REF: {
                        const Cap c = cap[x.x];
                        const u32 m = c.z - c.a;
                        good = c.a != INF && m <= n - i && equal(c.a, i, m, x.any_case);
                        i += good ? m : 0;
                        q = x.next;
                        break;
                    }
                    case COND:
                        q = cap[x.lo].a != INF ? x.next : x.x;
                        break;
                    case SUB: {
                        u32 z = i;
                        if (x.sets)
                            keep_groups();
                        const u32 around = inside;
                        inside = ++calls;
                        const bool m = i >= x.lo && run(x.x, i - x.lo, x.look == ATOM || x.sets, z);
                        inside = around;
                        if (out) {
                            stack.resize(base);
                            return false;
                        }
                        good = m != x.no;
                        if (x.look == ATOM)
                            i = z;
                        q = x.next;
                        break;
                    }
                    case ACC:
                        e = i;
                        stack.resize(base);
                        return true;
                    }
                while (!good) {
                    if (stack.size() == base)
                        return false;
                    Frame& f = stack.back();
                    switch (f.kind) {
                    case Frame::GO:
                        q = f.n;
                        i = f.i;
                        good = true;
                        stack.pop_back();
                        break;
                    case Frame::NEXT: {
                        const u32 next = R.v[f.n].next;
                        good = stop(f, i);
                        q = next;
                        if (!good || f.i > f.z)
                            stack.pop_back();
                        break;
                    }
                    case Frame::CAP:
                        cap[f.n] = {f.i, f.z};
                        stack.pop_back();
                        break;
                    case Frame::OPENED:
                        opened[f.n] = f.i;
                        stack.pop_back();
                        break;
                    }
                    if (steps > most) {
                        out = true;
                        stack.resize(base);
                        return false;
                    }
                }
            }
        }
        static RxNfa::Kind kind(int c) {
            static const BSet w = word_set();
            return c < 0 ? RxNfa::EDGE : c == '\n' ? RxNfa::NL : w.has((u8)c) ? RxNfa::WORD : RxNfa::OTHER;
        }
        void begin() {
            if (!++event) {
                seen.clear();
                texts.clear();
                event = 1;
            }
            if (seen.size() > 1 << 16)
                std::vector<Slot>().swap(seen);
            if (texts.size() > 1 << 16)
                std::vector<Text>().swap(texts);
            used = known = inside = calls = 0;
            cap.assign(R.group.size(), Cap());
            opened.assign(R.group.size(), 0);
            last.assign(R.group.size(), Again());
            runs.assign(R.v.size(), Run());
            stack.clear();
        }

    public:
        explicit Walk(const RxExact& r) : R(r) {}
        // steps per byte before states are kept: until then to look for them costs more than it saves (0, for tests:
        // everything that pays only for hard texts is used at once)
        u32 keep = 32;
        // 1: the text of m bytes holds a match, 0: none, -1: not known after `limit` steps. at: where the match is
        // that PCRE2 finds. taken: steps are added to it
        int match(const u8* text, u64 m, u64 limit, u64& taken, size_t* at = nullptr) {
            if (m >= 1ULL << 31)
                return -1;
            p = text;
            n = (u32)m;
            steps = 0;
            most = limit;
            plain = (u64)keep * n;
            out = false;
            room = std::min<u32>(1 << 24, std::max<u32>(1 << 20, 4 * std::min<u32>(n, 1 << 22)));
            sums.clear();
            scanned = 0;
            shift = std::clamp(__builtin_clz(n | 1) + 31, 46, 54);
            for (Chain& c : chains)
                c.after.clear();
            begin();
            const Node& x = R.v[R.start];
            bool r = false;
            u32 e = 0, i = 0, tried = INF;
            for (; i <= n && !r && !out; i++) {
                if (!x.free) {
                    const u32 k = begins(i);
                    steps += (k - i) / 64;
                    if ((i = k) == n)
                        break;
                }
                if (R.lead != INF) {  // where no repeat from here can end, none from further on in its text can
                    const u32 z = end_of_run(R.lead, i), lo = R.v[R.lead].lo;
                    const u32 k = R.v[R.lead].whole ? z : i + lo;
                    const u32 to = z - i < lo ? INF : next({Frame::NEXT, false, R.lead, k, z}, k);
                    if (to == INF) {
                        steps++;
                        i = std::max(z, i + 1) - 1;
                        continue;
                    }
                    if (R.echo != INF && to == z && z > i && (R.echo >= n - z || p[z + R.echo] != p[i])) {
                        steps++;
                        continue;
                    }
                    if (R.slides && i && z > i && tried == i - 1 && !memcmp(p + i - 1, p + i, z - i)) {
                        i = z - 1;  // one byte many times: what matches from here did so from the byte before
                        continue;
                    }
                }
                r = run(R.start, i, false, e);
                tried = i;
            }
            if (r && at) {
                begin();
                i--;
                if (!run(R.start, i, true, e))
                    e = i;  // (only when the steps ran out)
                at[0] = i;
                at[1] = std::max(i, e);
            }
            taken += steps;
            return r ? 1 : out ? -1 : 0;
        }
    };
};
}  // namespace ilogs_search
