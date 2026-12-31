// Regular expressions as automata (included by query.hpp): search.py sends the parsed expression (program()); PCRE2 is
// left for what is not regular (back references, most lookaheads). Only "does the event hold a match" is asked, so the
// expression is first made simpler for that question (foo.* is foo, .*x{2,5} is x{2}), also with the bytes that occur
// in the logs (without line breaks in the events, $foo can not match). Then, whichever applies: the rows of the text
// index of all matches (rx_rows), the parts of events that can hold a match from the lists of 3 bytes (RxGate), and an
// automaton built while it reads these parts, which skips bytes that do not change its state (RxDfa).
#pragma once
#include "index/grams.hpp"
#include <algorithm>
#include <atomic>
#include <functional>
#include <map>
#include <set>
#include <memory>
#include <unordered_map>
#include "index/strings.hpp"
namespace ilogs_search {
struct BSet {
    u64 w[4] = {0, 0, 0, 0};
    bool has(u8 c) const { return w[c >> 6] >> (c & 63) & 1; }
    void add(u8 c) { w[c >> 6] |= 1ULL << (c & 63); }
    bool none() const { return !(w[0] | w[1] | w[2] | w[3]); }
    BSet operator&(const BSet& o) const {
        BSet r;
        for (int i = 0; i < 4; i++)
            r.w[i] = w[i] & o.w[i];
        return r;
    }
    BSet operator|(const BSet& o) const {
        BSet r;
        for (int i = 0; i < 4; i++)
            r.w[i] = w[i] | o.w[i];
        return r;
    }
    BSet operator~() const {
        BSet r;
        for (int i = 0; i < 4; i++)
            r.w[i] = ~w[i];
        return r;
    }
    bool operator==(const BSet& o) const { return !memcmp(w, o.w, 32); }
    bool in(const BSet& o) const { return (*this & ~o).none(); }
    template <class F> void each(F f) const {
        for (int i = 0; i < 4; i++)
            for (u64 x = w[i]; x; x &= x - 1)
                f((u8)(64 * i + __builtin_ctzll(x)));
    }
    int count() const {
        int n = 0;
        for (u64 x : w)
            n += __builtin_popcountll(x);
        return n;
    }
};
static inline BSet word_set() {
    BSet b;
    for (int c = 0; c < 256; c++)
        if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_')
            b.add((u8)c);
    return b;
}
constexpr u64 RXINF = 1ULL << 40;
}  // namespace ilogs_search
#include "query/regex/reach.hpp"
namespace ilogs_search {
struct RxTree {
    enum K : u8 {
        SET,
        CAT,
        ALT,
        REP,
        AT,
        BEHIND,
        AHEAD
    };  // AT: ^ $ (at lines), A Z (at the event), b B; BEHIND, AHEAD: the text before / after matches v[0]
    struct Node {
        K k;
        std::vector<int> v;
        BSet s;
        u32 lo = 0, hi = 0;
        char at = 0;
    };  // BEHIND, AHEAD: lo 1: it does not match; AHEAD, lo 2: UNSURE: something here that is not regular, for which
        // more is let through; PCRE2 decides
    enum : u32 { YES, NO, UNSURE };
    std::vector<Node> t;
    int root = -1;
    BSet P;
    bool nl = true;  // P: bytes that occur
    int add(Node n) {
        if (t.size() > 200000)
            throw std::length_error("expression");
        t.push_back(std::move(n));
        return (int)t.size() - 1;
    }
    int cat(std::vector<int> v) { return v.size() == 1 ? v[0] : add({CAT, std::move(v)}); }
    int alt(std::vector<int> v) { return v.size() == 1 ? v[0] : add({ALT, std::move(v)}); }
    int same(int n, const Node& x) { return x.v == t[n].v ? n : add(x); }  // n with other parts
    int never() { return add({ALT, {}}); }
    int empty() { return add({CAT, {}}); }
    bool is_never(int n) const { return t[n].k == ALT && t[n].v.empty(); }
    bool is_empty(int n) const { return t[n].k == CAT && t[n].v.empty(); }
    int parse(const u8*& p, const u8* e) {
        const auto need = [&](size_t n) {
            if ((size_t)(e - p) < n)
                throw std::length_error("program");
        };
        const auto num = [&] {
            need(2);
            const u32 x = p[0] | p[1] << 8;
            p += 2;
            return x;
        };
        need(1);
        switch (*p++) {
        case 'S': {
            need(32);
            Node n{SET, {}};
            memcpy(n.s.w, p, 32);
            p += 32;
            return add(std::move(n));
        }
        case 'C':
        case '|': {
            const K k = p[-1] == 'C' ? CAT : ALT;
            const u32 c = num();
            std::vector<int> v;
            for (u32 i = 0; i < c; i++)
                v.push_back(parse(p, e));
            return add({k, std::move(v)});
        }
        case 'R': {
            Node n{REP, {}};
            n.lo = num();
            n.hi = num();
            n.v.push_back(parse(p, e));
            return add(std::move(n));
        }
        case 'A': {
            need(1);
            Node n{AT, {}};
            n.at = (char)*p++;
            return add(std::move(n));
        }
        case '<':
            return add({BEHIND, {parse(p, e)}});
        case '>':
            return add({AHEAD, {parse(p, e)}});
        case 'N':
        case '!': {
            const K k = p[-1] == 'N' ? BEHIND : AHEAD;
            Node n{k, {parse(p, e)}};
            n.lo = NO;
            return add(std::move(n));
        }
        case '?':
            return unsure();
        }
        throw std::length_error("program");
    }
    int unsure() {
        Node n{AHEAD, {}};
        n.lo = UNSURE;
        return add(std::move(n));
    }
    // ---- facts
    bool far(int n) const {
        const Node& x = t[n];
        if (x.k == AHEAD && (x.lo || t[x.v[0]].k != SET))
            return true;
        if (x.k == BEHIND && x.lo)
            return true;
        for (int c : x.v)
            if (far(c))
                return true;
        return false;
    }  // lookarounds that only RxDfa::move can follow
    int looks(int n) const {
        const Node& x = t[n];
        int r = x.k == AHEAD || x.k == BEHIND;
        for (int c : x.v)
            r += looks(c);
        return r;
    }
    bool doubt(int n) const {
        const Node& x = t[n];
        if (x.k == AHEAD && x.lo == UNSURE)
            return true;
        for (int c : x.v)
            if (doubt(c))
                return true;
        return false;
    }
    // the bytes that node n can take
    void bytes(int n, BSet& o) const {
        const auto& x = t[n];
        if (x.k == SET)
            o = o | x.s;
        if (x.k != BEHIND && x.k != AHEAD)
            for (int c : x.v)
                bytes(c, o);
    }
    u64 beyond(int n) const {
        const Node& x = t[n];
        u64 r = x.k == AHEAD && !x.v.empty() ? longest(x.v[0]) : 0;
        for (int c : x.v)
            r = std::max(r, beyond(c));
        return x.k == AHEAD && !x.v.empty() ? std::min(RXINF, longest(x.v[0]) + (x.v.empty() ? 0 : beyond(x.v[0]))) : r;
    }  // bytes that lookaheads read behind a match, at most
    bool nullable(int n) const {
        const Node& x = t[n];
        switch (x.k) {
        case SET:
            return false;
        case CAT:
            for (int c : x.v)
                if (!nullable(c))
                    return false;
            return true;
        case ALT:
            for (int c : x.v)
                if (nullable(c))
                    return true;
            return false;
        case REP:
            return !x.lo || nullable(x.v[0]);
        default:
            return true;
        }
    }
    u64 longest(int n) const {
        const Node& x = t[n];
        u64 r = 0;
        switch (x.k) {
        case SET:
            return 1;
        case CAT:
            for (int c : x.v)
                r += longest(c);
            break;
        case ALT:
            for (int c : x.v)
                r = std::max(r, longest(c));
            break;
        case REP:
            r = longest(x.v[0]);
            r = r ? x.hi == 0xFFFF ? RXINF : r * x.hi : 0;
            break;
        default:
            return 0;
        }
        return std::min(r, RXINF);
    }
    BSet edge(int n, bool first) const {
        const Node& x = t[n];
        BSet r;
        switch (x.k) {
        case SET:
            return x.s;
        case CAT:
            for (size_t i = 0; i < x.v.size(); i++) {
                const int c = x.v[first ? i : x.v.size() - 1 - i];
                r = r | edge(c, first);
                if (!nullable(c))
                    break;
            }
            return r;
        case ALT:
            for (int c : x.v)
                r = r | edge(c, first);
            return r;
        case REP:
            return edge(x.v[0], first);
        default:
            return r;
        }
    }
    bool holds(int n, K k) const {
        if (t[n].k == k)
            return true;
        for (int c : t[n].v)
            if (holds(c, k))
                return true;
        return false;
    }
    // ---- without what can not match or says nothing. A part that stays as it is keeps its number
    int simple(int n) {
        if (t[n].k == SET && t[n].s.in(P) && !t[n].s.none())
            return n;
        if (t[n].k == AT && (nl || (t[n].at != '^' && t[n].at != '$')))
            return n;
        Node x = t[n];
        switch (x.k) {
        case SET:
            x.s = x.s & P;
            return x.s.none() ? never() : add(x);
        case AT:
            x.at = x.at == '^' ? 'A' : 'Z';
            return add(x);
        case CAT: {
            std::vector<int> v;
            for (int c : x.v) {
                const int y = simple(c);
                if (is_never(y))
                    return y;
                const bool some = t[y].k == CAT;
                for (size_t j = 0; j < (some ? t[y].v.size() : 1); j++) {
                    const int z = some ? t[y].v[j] : y;
                    bool old = false;
                    if (t[z].k == AT)
                        for (size_t i = v.size(); i-- > 0 && t[v[i]].k == AT;)
                            old |= t[v[i]].at == t[z].at;
                    if (!old)
                        v.push_back(z);
                }
            }
            return v == x.v && v.size() != 1 ? n : cat(std::move(v));
        }  // $$ is $
        case ALT: {
            std::vector<int> v;
            for (int c : x.v) {
                const int y = simple(c);
                if (t[y].k == ALT)
                    v.insert(v.end(), t[y].v.begin(), t[y].v.end());
                else
                    v.push_back(y);
            }
            return v == x.v && v.size() != 1 ? n : alt(std::move(v));
        }
        case REP: {
            x.v[0] = simple(x.v[0]);
            if (!x.hi || is_empty(x.v[0]))
                return empty();
            if (is_never(x.v[0]))
                return x.lo ? never() : empty();
            if (t[x.v[0]].k == AT)
                return x.lo ? x.v[0] : empty();
            if (x.lo == 1 && x.hi == 1)
                return x.v[0];
            return x.v[0] == t[n].v[0] ? n : add(x);
        }
        default: {
            if (x.lo == UNSURE)
                return n;
            const int y = simple(x.k == AHEAD ? trim(simple(x.v[0]), false) : x.v[0]);
            if (x.lo) {
                if (is_never(y))
                    return empty();
                if (nullable(y) && !holds(y, AT) && !holds(y, BEHIND) && !holds(y, AHEAD))
                    return never();
                if (t[y].k == ALT) {
                    std::vector<int> v;
                    for (int c : std::vector<int>(t[y].v)) {
                        v.push_back(add({x.k, {c}}));
                        t[v.back()].lo = NO;
                    }
                    return cat(v);
                }
                if (t[y].k == SET) {
                    Node z{SET, {}};
                    z.s = ~t[y].s & P;
                    Node e{AT, {}};
                    e.at = x.k == AHEAD ? 'Z' : 'A';
                    const int w = add(e);
                    if (z.s.none())
                        return w;
                    const int u = add(z), o = add({x.k, {u}});
                    return add({ALT, {o, w}});
                }
                x.v[0] = y;
                return same(n, x);
            }
            if (is_never(y))
                return y;
            if (nullable(y) && !holds(y, AT) && !holds(y, BEHIND) && !holds(y, AHEAD))
                return empty();
            if (t[y].k == ALT) {
                std::vector<int> v;
                for (int c : std::vector<int>(t[y].v))
                    v.push_back(add({x.k, {c}}));
                return alt(v);
            }
            x.v[0] = y;
            return same(n, x);
        }
        }
    }
    // has it something that its neighbors could decide?
    bool asserts(int n) const {
        const Node& x = t[n];
        if (x.k == AT || x.k == BEHIND || x.k == AHEAD)
            return true;
        for (int c : x.v)
            if (asserts(c))
                return true;
        return false;
    }
    // assertions that their neighbors decide. prev: sets of the bytes before (nearest first, as far as known), next: of
    // the byte after (known: there is one)
    int decide(int n, const std::vector<BSet>& prev, const BSet& next, bool known) {
        if (t[n].k == SET)
            return n;
        Node x = t[n];
        BSet N;
        N.add('\n');
        static const BSet W = word_set();
        switch (x.k) {
        case AT: {
            const auto kind = [&](const BSet& b) {
                return b.in(W) ? 1 : (b & W).none() ? 0 : -1;
            };
            if (!prev.empty()) {
                if (x.at == 'A')
                    return never();
                if (x.at == '^') {
                    if (!prev[0].has('\n'))
                        return never();
                    if (prev[0] == N && known)
                        return empty();
                }
            }
            if (known) {
                if (x.at == 'Z')
                    return never();
                if (x.at == '$') {
                    if (!next.has('\n'))
                        return never();
                    if (next == N)
                        return empty();
                }
            }
            if ((x.at == 'b' || x.at == 'B') && !prev.empty() && known) {
                const int a = kind(prev[0]), b = kind(next);
                if (a >= 0 && b >= 0)
                    return (a != b) == (x.at == 'b') ? empty() : never();
            }
            return n;
        }
        case BEHIND: {
            if (x.lo)
                return n;
            const Node& y = t[x.v[0]];
            std::vector<int> c = y.k == CAT ? y.v : std::vector<int>{x.v[0]};
            bool all = true;
            for (size_t i = 0; i < c.size(); i++) {
                const Node& z = t[c[c.size() - 1 - i]];
                if (z.k != SET || i >= prev.size()) {
                    all = false;
                    break;
                }
                if ((z.s & prev[i]).none())
                    return never();
                all &= prev[i].in(z.s);
            }
            return all ? empty() : n;
        }
        case AHEAD: {
            if (x.lo == UNSURE)
                return n;
            const int y = x.v[0];
            if (!known || nullable(y))
                return n;
            if ((edge(y, true) & next).none())
                return x.lo ? empty() : never();
            return !x.lo && t[y].k == SET && next.in(t[y].s) ? empty() : n;
        }
        case ALT: {
            for (int& c : x.v)
                c = decide(c, prev, next, known);
            return same(n, x);
        }
        case REP:
            x.v[0] = decide(x.v[0], {}, BSet(), false);
            return same(n, x);
        case CAT: {
            const std::vector<int> v = x.v;
            for (size_t i = 0; i < v.size(); i++) {
                if (!asserts(v[i]))
                    continue;
                std::vector<BSet> pr;
                bool open = true;
                for (size_t j = i; j-- > 0 && open;) {
                    const Node& y = t[v[j]];
                    if (y.k == SET)
                        pr.push_back(y.s);
                    else if (y.k == AT || y.k == BEHIND || y.k == AHEAD)
                        continue;
                    else {
                        if (!nullable(v[j]))
                            pr.push_back(edge(v[j], false));
                        open = false;
                    }
                }
                if (open)
                    pr.insert(pr.end(), prev.begin(), prev.end());
                BSet nx;
                bool kn = false;
                for (size_t j = i + 1; j < v.size() && !kn; j++) {
                    nx = nx | edge(v[j], true);
                    kn = !nullable(v[j]);
                }
                if (!kn) {
                    nx = nx | next;
                    kn = known;
                }
                x.v[i] = decide(v[i], pr, nx, kn);
            }
            return same(n, x);
        }
        default:
            return n;
        }
    }
    // nothing like the sets of n next to a match, as bytes next to it: (?<!ab)x is [^b]x, [^a]bx, ^x or ^bx. n itself:
    // it is something else
    int beside(int n) {
        const int y = t[n].v[0];
        const std::vector<int> c = t[y].k == CAT ? t[y].v : std::vector<int>{y};
        if (c.empty() || c.size() > 12)
            return n;
        for (int i : c)
            if (t[i].k != SET)
                return n;
        const bool left = t[n].k == BEHIND;
        const size_t m = c.size();
        std::vector<int> v;
        Node e{AT, {}};
        e.at = left ? 'A' : 'Z';
        const int edge = add(e);
        for (size_t i = 0; i < m; i++) {
            Node o{SET, {}};
            o.s = ~t[c[left ? m - 1 - i : i]].s & P;
            std::vector<int> w;
            for (size_t j = 0; j < i; j++)
                w.push_back(c[left ? m - 1 - j : j]);
            for (int x : {o.s.none() ? -1 : add(o), edge}) {
                if (x < 0)
                    continue;
                std::vector<int> z = w;
                z.push_back(x);
                if (left)
                    std::reverse(z.begin(), z.end());
                v.push_back(cat(z));
            }
        }
        return alt(v);
    }
    // the first (left) or last piece of the whole expression: only its shortest forms matter
    int trim(int n, bool left, bool edge = true) {
        Node x = t[n];
        BSet N;
        N.add('\n');
        switch (x.k) {
        case REP:
            if (!x.lo)
                return empty();
            if (x.lo == 1)
                return trim(x.v[0], left, edge);
            if (x.hi == x.lo)
                return n;
            x.hi = x.lo;
            return add(x);
        case ALT:
            for (int& c : x.v) {
                c = trim(c, left, edge);
                if (is_empty(c))
                    return c;
            }
            return same(n, x);
        case BEHIND:
            return !left ? n : x.lo ? beside(n) : trim(x.v[0], left, edge);
        case AHEAD:
            return left || x.lo == UNSURE ? n : x.lo ? beside(n) : trim(x.v[0], left, edge);
        case CAT: {
            std::vector<int> v = x.v;
            if (!left)
                std::reverse(v.begin(), v.end());
            size_t i = 0;
            while (i < v.size()) {
                const Node& a = t[v[i]];
                const auto line = [&](const Node& a) {
                    return a.k == AT &&
                           (left ? a.at == '^' || (a.at == 'A' && !nl) : a.at == '$' || (a.at == 'Z' && !nl));
                };
                bool any = line(a);
                if (a.k == ALT)
                    for (int c : a.v)
                        any |= line(t[c]);
                if (edge && i + 1 < v.size() && any) {
                    const Node& b = t[v[i + 1]];
                    if (b.k == REP && !b.lo && b.hi == 0xFFFF && t[b.v[0]].k == SET && (P & ~N).in(t[b.v[0]].s)) {
                        i += 2;
                        continue;
                    }
                }  // ^.*, (^|x).*
                const int y = trim(v[i], left, edge);
                if (is_empty(y)) {
                    i++;
                    continue;
                }
                if (t[y].k == CAT) {
                    std::vector<int> w = t[y].v;
                    if (!left)
                        std::reverse(w.begin(), w.end());
                    w.insert(w.end(), v.begin() + i + 1, v.end());
                    v = w;
                    i = 0;
                } else
                    v[i] = y;
                break;
            }
            v.erase(v.begin(), v.begin() + i);
            if (!left)
                std::reverse(v.begin(), v.end());
            return v == x.v && v.size() != 1 ? n : cat(std::move(v));
        }
        default:
            return n;
        }
    }
    // counts of the bytes of a segment: C[c + 1] - C[c]
    void open(const std::string& prog, const u64* C, bool lines) {
        for (int c = 0; c < 0xFA; c++)
            if (C[c + 1] > C[c])
                P.add((u8)c);
        for (int c = 0xFB; c < 0xFF; c++)
            if (C[c + 1] > C[c])
                P.add((u8)c);
        if (!lines)
            P.w[0] &= ~(1ULL << '\n');
        nl = P.has('\n');
        const u8* p = (const u8*)prog.data();
        root = parse(p, p + prog.size());
        for (int i = 0, was = -1; i < 3 && root != was; i++) {
            was = root;
            root = simple(decide(simple(root), {}, BSet(), false));
            root = simple(trim(trim(root, true), false));
        }
        if (always(root))
            root = empty();
        *this = part(root);
    }
    // only the nodes below n, which is the root
    RxTree part(int n) const {
        RxTree o;
        o.P = P;
        o.nl = nl;
        std::vector<int> at(t.size(), -1);
        o.root = copy(n, o, at);
        return o;
    }
    int copy(int n, RxTree& o, std::vector<int>& at) const {
        if (at[n] < 0) {
            Node x = t[n];
            for (int& c : x.v)
                c = copy(c, o, at);
            at[n] = o.add(std::move(x));
        }
        return at[n];
    }
    bool always(int n) const {
        const Node& x = t[n];
        if (x.k == AT)
            return x.at != 'b' && x.at != 'B';
        if (x.k == ALT) {
            for (int c : x.v)
                if (is_empty(c) || always(c))
                    return true;
        }
        return false;
    }  // ^ alone
};
struct RxNfa {
    enum : u8 { CHAR, SPLIT, AT, BEH, AHD, ACC, BACC, NBEH, LOOK, NLOOK };
    std::function<std::function<bool(const u8*, u64)>()> slow;
    bool doubt = false; /* slow: makes a test of whole events with PCRE2; doubt: a match has to pass it. LOOK, NLOOK:
                           from place x too there is a match, or none */
    struct N {
        u8 op;
        u32 x, y;
    };
    std::vector<N> v;
    std::vector<BSet> sets;
    u32 start = 0, behind = 0;
    std::vector<u32> bstart;  // nodes below `behind` belong to lookbehinds
    u8 cls[256];
    std::vector<u8> rep;
    u32 W = 0;
    bool back = false, edges = false, lines = false, borders = false;
    std::vector<u8> bytes;
    std::vector<u32> byte_of;
    std::vector<u64> freq;
    u64 total = 0;  // W classes of bytes that act alike, then the end
    enum Kind : u8 { EDGE, NL, WORD, OTHER };
    u32 add(u8 op, u32 x, u32 y) {
        if (v.size() > 3000)
            throw std::length_error("expression");
        v.push_back({op, x, y});
        return (u32)v.size() - 1;
    }
    u32 set(const BSet& s) {
        for (size_t i = 0; i < sets.size(); i++)
            if (sets[i] == s)
                return (u32)i;
        sets.push_back(s);
        return (u32)sets.size() - 1;
    }
    u32 build(const RxTree& T, int n, u32 to) {
        const auto& x = T.t[n];
        switch (x.k) {
        case RxTree::SET:
            return add(CHAR, set(x.s), to);
        case RxTree::CAT:
            for (size_t i = 0; i < x.v.size(); i++)
                to = build(T, x.v[back ? i : x.v.size() - 1 - i], to);
            return to;
        case RxTree::ALT: {
            u32 r = build(T, x.v.back(), to);
            for (size_t i = x.v.size() - 1; i-- > 0;) {
                const u32 a = build(T, x.v[i], to);
                r = add(SPLIT, a, r);
            }
            return r;
        }
        case RxTree::REP: {
            u32 r = to;
            if (x.hi == 0xFFFF) {
                r = add(SPLIT, 0, to);
                const u32 b = build(T, x.v[0], r);
                v[r].x = b;
            } else
                for (u32 i = x.lo; i < x.hi; i++) {
                    const u32 b = build(T, x.v[0], r);
                    r = add(SPLIT, b, to);
                }
            for (u32 i = 0; i < x.lo; i++)
                r = build(T, x.v[0], r);
            return r;
        }
        case RxTree::AT:
            if (x.at == 'A' || x.at == 'Z')
                edges = true;
            else if (x.at == '^' || x.at == '$')
                edges = lines = true;
            else
                borders = true;
            return add(AT, (u32)x.at, to);
        default: {
            if (x.k == RxTree::AHEAD && !back && !x.lo && T.t[x.v[0]].k == RxTree::SET)
                return add(AHD, set(T.t[x.v[0]].s), to);
            if (back)
                throw std::length_error("lookaround");
            if (x.k == RxTree::AHEAD) {
                if (x.lo == RxTree::UNSURE) {
                    doubt = true;
                    return to;
                }
                looks = true;
                const u32 a = build(T, x.v[0], add(ACC, 0, 0));
                return add(x.lo ? NLOOK : LOOK, a, to);
            }
            u32 i = (u32)bat.size();
            for (u32 j = 0; j < bat.size(); j++)
                if (bat[j] == n)
                    i = j;
            if (i == bat.size())
                throw std::length_error("lookbehind");
            return add(x.lo ? NBEH : BEH, i, to);
        }
        }
    }
    std::vector<int> bat;
    bool looks = false;
    void find(const RxTree& T, int n) {
        if (T.t[n].k == RxTree::BEHIND) {
            if (T.holds(T.t[n].v[0], RxTree::AT) || T.holds(T.t[n].v[0], RxTree::BEHIND) ||
                T.holds(T.t[n].v[0], RxTree::AHEAD) || bat.size() >= 32)
                throw std::length_error("lookbehind");
            bat.push_back(n);
            return;
        }
        for (int c : T.t[n].v)
            find(T, c);
    }
    void open(const RxTree& T, bool backwards, const u64* C) { open(T, T.root, backwards, C); }
    void open(const RxTree& T, int root, bool backwards, const u64* C) {
        back = backwards;
        if (!back) {
            find(T, root);
            for (u32 i = 0; i < bat.size(); i++)
                bstart.push_back(build(T, T.t[bat[i]].v[0], add(BACC, i, 0)));
            behind = (u32)v.size();
        }
        start = build(T, root, add(ACC, 0, 0));
        std::vector<BSet> all = sets;
        if (borders)
            all.push_back(word_set());
        if (lines) {
            BSet b;
            b.add('\n');
            all.push_back(b);
        }
        u32 c[256], n = 2;
        for (int i = 0; i < 256; i++)
            c[i] = T.P.has((u8)i);  // class 0: bytes that do not occur
        u32 to[1024];
        memset(to, 255, sizeof to);
        const auto compact = [&] {
            u32 id[1024];
            memset(id, 255, sizeof id);
            id[0] = 0;
            u32 m = 1;
            for (int i = 0; i < 256; i++) {
                if (id[c[i]] == ~0u)
                    id[c[i]] = m++;
                c[i] = id[c[i]];
            }
            n = m;
        };
        for (auto& s : all) {
            if (s.count() == 1)
                continue;
            u32 moved[256], k = 0;
            s.each([&](u8 i) {
                if (!c[i])
                    return;
                u32& x = to[c[i]];
                if (x == ~0u) {
                    moved[k++] = c[i];
                    x = n++;
                }
                c[i] = x;
            });
            for (u32 i = 0; i < k; i++)
                to[moved[i]] = ~0u;
            if (n > 700)
                compact();
        }
        for (auto& s : all)
            if (s.count() == 1)
                for (int i = 0; i < 4; i++)
                    if (s.w[i]) {
                        u32& x = c[64 * i + __builtin_ctzll(s.w[i])];
                        if (x)
                            x = n++;
                    }
        compact();  // single bytes: each its own class
        W = n;
        rep.assign(W, 0);
        freq.assign(W, 0);
        byte_of.assign(W + 2, 0);
        for (int i = 0; i < 256; i++) {
            cls[i] = (u8)c[i];
            rep[c[i]] = (u8)i;
            freq[c[i]] += C[i + 1] - C[i];
            total += c[i] ? C[i + 1] - C[i] : 0;
        }
        {
            u32 at[300] = {0};
            for (int i = 0; i < 256; i++)
                at[c[i] + 1]++;
            for (u32 k = 0; k < W; k++)
                at[k + 1] += at[k];
            for (u32 k = 0; k <= W; k++)
                byte_of[k] = at[k];
            bytes.resize(256);
            for (int i = 0; i < 256; i++)
                bytes[at[c[i]]++] = (u8)i;
        }
        if (W > 250)
            throw std::length_error("classes");
    }
    Kind kind(u8 c) const {
        static const BSet w = word_set();
        return lines && c == '\n' ? NL : borders && w.has(c) ? WORD : OTHER;
    }
    static bool holds(char a, Kind l, Kind r) {
        switch (a) {
        case 'A':
            return l == EDGE;
        case 'Z':
            return r == EDGE;
        case '^':
            return l == EDGE || (l == NL && r != EDGE);
        case '$':
            return r == EDGE || r == NL;
        case 'b':
            return (l == WORD) != (r == WORD);
        default:
            return (l == WORD) == (r == WORD);
        }
    }
};
// The states of the automaton that the text visits, built when first needed; one per thread. Forward a match may start
// anywhere; backward (RxNfa::back) it ends where the search begins. A state is a set of places in the expression (its
// core) and the kind of the byte before
class RxGaps;
struct RxDfa {
    static constexpr u32 NEW = ~0u, MATCH = ~0u - 1, NO = ~0u - 2,
                         FAST =
                             1u
                             << 30;  // a state is the place of its row in tr; FAST: most bytes do not change its core
    const RxNfa& N;
    const u32 S;
    std::vector<u32> tr;
    struct St {
        u32 core;
        u8 ctx;
    };
    std::vector<St> st;
    struct Core {
        u32 at, n;
        u8 seen = 0, how = 0;
        u8 b[3] = {0, 0, 0};
        int lut = -1;
        u32 by[4] = {NEW, NEW, NEW, NEW};
    };
    std::vector<Core> co;
    std::vector<u32> pool, mark, stack, next;
    u32 stamp = 0;
    std::unordered_map<std::string, u32> ids;
    std::string key;
    struct alignas(64) Lut {
        u8 t[256];
    };
    std::vector<Lut> luts;
    u32 begin[4] = {NEW, NEW, NEW, NEW};
    typedef std::vector<u32> All;  // a set of places, see below
    std::vector<All> sets;
    std::map<All, u32> setid;
    RxDfa(const RxNfa& N) : N(N), S(N.W + 1), mark(N.v.size(), 0) {}
    u32 state(std::vector<u32>& k, u8 ctx) {  // k: sorted
        if (N.back && k.empty())
            return NO;
        key.assign((const char*)k.data(), 4 * k.size());
        auto it = ids.find(key);
        if (it == ids.end()) {
            it = ids.emplace(key, (u32)co.size()).first;
            co.push_back({(u32)pool.size(), (u32)k.size()});
            pool.insert(pool.end(), k.begin(), k.end());
        }
        return with(it->second, ctx);
    }
    u32 with(u32 c, u8 ctx) {
        u32& id = co[c].by[ctx];
        if (id == NEW) {
            id = (u32)st.size() * S;
            st.push_back({c, ctx});
            tr.resize(tr.size() + S, NEW);
        }
        return id | (co[c].how && ctx != RxNfa::EDGE ? FAST : 0);
    }  // (at the start of the event: one byte first)
    u32 first(RxNfa::Kind c) {
        if (begin[c] == NEW) {
            next.clear();
            if (N.back)
                next.push_back(N.start);
            begin[c] = state(next, ctx(c));
        }
        const u32 s = begin[c] & ~FAST;
        return s | (co[st[s / S].core].how && st[s / S].ctx != RxNfa::EDGE ? FAST : 0);
    }
    // The states take too many bytes, about: a[^x]{900}b can have a new one of 7 KB for every byte of an event. Asked
    // before a new state is made, so that one long event does not take all memory either. An automaton may take MOST;
    // when those of all threads and searches have ALL together it may only fill what it has already, or LEAST
    static constexpr u64 MOST = 64 << 20, LEAST = 8 << 20, ALL = 1 << 30;
    struct Held {  // the most bytes that an automaton had, as its vectors keep them
        static inline std::atomic<u64> all{0};
        u64 n = 0;
        Held() {}
        Held(const Held&) {}
        ~Held() {
            if (n)
                all.fetch_sub(n, std::memory_order_relaxed);
        }
    } held_bytes;
    u64 in_sets = 0;  // bytes
    bool full() {
        const u64 b = 8 * pool.size() + 4 * tr.size() + 160 * co.size() + 16 * st.size() + in_sets;
        if (b < LEAST)
            return false;
        if (b > held_bytes.n) {
            if (b > MOST || Held::all.load(std::memory_order_relaxed) > ALL)
                return true;
            const u64 more = std::min(MOST, b + LEAST / 8) - held_bytes.n;
            held_bytes.n += more;
            Held::all.fetch_add(more, std::memory_order_relaxed);
        }
        return false;
    }
    void clear() {
        tr.clear();
        st.clear();
        co.clear();
        pool.clear();
        ids.clear();
        luts.clear();
        sets.clear();
        setid.clear();
        in_sets = 0;
        for (u32& x : begin)
            x = NEW;
    }
    // forgets all states but s and returns its new number, without FAST
    u32 alone(u32 s) {
        const St x = st[(s & ~FAST) / S];
        const Core c = co[x.core];
        std::vector<u32> k(pool.begin() + c.at, pool.begin() + c.at + c.n);
        std::vector<All> of;
        for (u32& i : k)
            if (i >= N.v.size()) {
                of.push_back(std::move(sets[i - N.v.size()]));
                i = (u32)(N.v.size() + of.size() - 1);
            }
        clear();
        for (All& a : of)
            number(a);
        return state(k, x.ctx) & ~FAST;  // k is still sorted: the sets have the last numbers, in this order
    }
    // of a set of places
    u32 number(const All& a) {
        const auto it = setid.emplace(a, (u32)sets.size());
        if (it.second) {
            sets.push_back(a);
            in_sets += 160 + 8 * a.size();
        }
        return it.first->second;
    }
    u8 ctx(RxNfa::Kind k) const { return k == RxNfa::EDGE && !N.edges ? RxNfa::OTHER : k; }
    // ---- Lookarounds of any length. A place with a number from N.v.size() on is a set of places that all have to lead
    // to a match, or (NEG) must not: the automaton is an alternating one, its states are sets of such sets
    static constexpr u32 NEG = 1u << 31;
    bool hard = false;
    bool told = false, held = false;  // slow has read the event: whether it matches
    std::vector<All> open;
    std::function<bool(const u8*, u64)> slow;  // hard: too many of them: PCRE2 decides
    struct Here {
        bool end;
        u8 b;
        RxNfa::Kind l, r;
        u32 behind;
    };
    // what has to hold after this byte so that place q leads to a match (NEG: does not): one of the sets of o. An empty
    // set: nothing more
    void after(u32 q, const Here& h, std::vector<All>& o) {
        const bool neg = q & NEG;
        o.clear();
        if (std::find(open.begin(), open.end(), All{q}) != open.end()) {
            if (neg)
                o.push_back({});
            return;
        }  // round a loop without a byte: no match
        const size_t depth = open.size();
        if (depth > 40) {
            hard = true;
            return;
        }
        std::vector<u32> todo{q & ~NEG};
        std::vector<char> seen(N.v.size(), 0);
        All one;
        std::vector<All> a, b, c;
        if (neg)
            o.push_back({});  // neg: all places reached must fail: o are the choices so far
        while (!todo.empty() && !hard) {
            const u32 i = todo.back();
            todo.pop_back();
            if (seen[i])
                continue;
            seen[i] = 1;
            const auto& n = N.v[i];
            switch (n.op) {
            case RxNfa::CHAR:
                if (!h.end && N.sets[n.x].has(h.b)) {
                    if (neg)
                        one.push_back(n.y | NEG);
                    else
                        o.push_back({n.y});
                }
                break;
            case RxNfa::SPLIT:
                todo.push_back(n.y);
                todo.push_back(n.x);
                break;
            case RxNfa::AT:
                if (RxNfa::holds((char)n.x, h.l, h.r))
                    todo.push_back(n.y);
                break;
            case RxNfa::AHD:
                if (!h.end && N.sets[n.x].has(h.b))
                    todo.push_back(n.y);
                break;
            case RxNfa::BEH:
            case RxNfa::NBEH:
                if ((h.behind >> n.x & 1) == (n.op == RxNfa::BEH))
                    todo.push_back(n.y);
                break;
            case RxNfa::ACC:
                if (neg) {
                    o.clear();
                    return;
                }
                o.assign(1, {});
                return;
            case RxNfa::BACC:
                break;
            default: {
                open.push_back({q});
                open.push_back({i});
                const bool no = n.op == RxNfa::NLOOK;
                if (neg) {
                    after(no ? n.x : n.x | NEG, h, a);
                    after(n.y | NEG, h, b);
                    a.insert(a.end(), b.begin(), b.end());
                    less(a);
                    cross(o, a, c);
                    o.swap(c);
                } else {
                    after(no ? n.x | NEG : n.x, h, a);
                    if (!a.empty()) {
                        after(n.y, h, b);
                        cross(a, b, c);
                        o.insert(o.end(), c.begin(), c.end());
                    }
                }
                open.resize(depth);
                if (neg && o.empty())
                    return;
            }
            }
        }
        if (neg && !one.empty()) {
            std::sort(one.begin(), one.end());
            cross(o, {one}, c);
            o.swap(c);
        }
        less(o);
    }
    void cross(const std::vector<All>& a, const std::vector<All>& b, std::vector<All>& o) {
        o.clear();
        if (a.size() * b.size() > 4096) {
            hard = true;
            return;
        }
        for (auto& x : a)
            for (auto& y : b) {
                All z;
                std::set_union(x.begin(), x.end(), y.begin(), y.end(), std::back_inserter(z));
                bool both = false;
                for (u32 q : z)
                    both |= !(q & NEG) && std::binary_search(z.begin(), z.end(), q | NEG);
                if (!both && z.size() < 512)
                    o.push_back(std::move(z));
                else
                    hard |= !both;
            }
    }
    static void less(std::vector<All>& o) {  // a set that holds another one of them says nothing
        if (o.size() < 2)
            return;
        std::sort(o.begin(), o.end(),
                  [](const All& a, const All& b) { return a.size() != b.size() ? a.size() < b.size() : a < b; });
        o.erase(std::unique(o.begin(), o.end()), o.end());
        if (o.size() > 512)
            return;
        size_t k = 0;
        for (size_t i = 0; i < o.size(); i++) {
            bool in = false;
            for (size_t j = 0; j < k && !in; j++)
                in = std::includes(o[i].begin(), o[i].end(), o[j].begin(), o[j].end());
            if (!in) {
                if (k != i)
                    o[k] = std::move(o[i]);
                k++;
            }
        }
        o.resize(k);
    }
    // the same for all places k[0, n), into `next`
    bool move_sets(const u32* k, u32 n, const Here& h, bool start) {
        std::vector<All> o, a, b, c;
        const auto put = [&](const std::vector<All>& x) {
            o.insert(o.end(), x.begin(), x.end());
            if (o.size() > 2048)
                less(o);
            if (o.size() > 2048)
                hard = true;
        };
        if (start) {
            after(N.start, h, a);
            put(a);
        }
        for (u32 i = 0; i < n && !hard; i++) {
            if (k[i] < N.behind)
                continue;
            if (k[i] < N.v.size()) {
                after(k[i], h, a);
                put(a);
                continue;
            }
            const All s = sets[k[i] - N.v.size()];
            a.assign(1, {});
            for (u32 q : s) {
                after(q, h, b);
                cross(a, b, c);
                a.swap(c);
                less(a);
                if (a.empty() || hard)
                    break;
            }
            put(a);
        }
        less(o);
        if (hard)
            return false;
        for (auto& x : o) {
            if (x.empty())
                return true;
            if (x.size() == 1 && !(x[0] & NEG)) {
                next.push_back(x[0]);
                continue;
            }
            next.push_back((u32)N.v.size() + number(x));
        }
        return false;
    }
    // from the places k[0, n) over a byte of class c (W: the end) with a byte of kind x before: the next places,
    // sorted, in `next`; start: a match may begin here. true: a match ends before the byte
    bool move(const u32* k, u32 n, u8 x, u32 c, bool start) {
        const bool end = c == N.W;
        const u8 b = end ? 0 : N.rep[c];
        const RxNfa::Kind y = end ? RxNfa::EDGE : N.kind(b), l = N.back ? y : (RxNfa::Kind)x,
                          r = N.back ? (RxNfa::Kind)x : y;
        next.clear();
        u32 behind = 0;
        bool acc = false;
        if (!++stamp) {
            std::fill(mark.begin(), mark.end(), 0);
            stamp = 1;
        }
        const auto go = [&](u32 a) {
            stack.push_back(a);
            while (!stack.empty()) {
                const u32 i = stack.back();
                stack.pop_back();
                if (mark[i] == stamp)
                    continue;
                mark[i] = stamp;
                const auto& n = N.v[i];
                switch (n.op) {
                case RxNfa::CHAR:
                    if (!end && N.sets[n.x].has(b))
                        next.push_back(n.y);
                    break;
                case RxNfa::SPLIT:
                    stack.push_back(n.y);
                    stack.push_back(n.x);
                    break;
                case RxNfa::AT:
                    if (RxNfa::holds((char)n.x, l, r))
                        stack.push_back(n.y);
                    break;
                case RxNfa::AHD:
                    if (!end && N.sets[n.x].has(b))
                        stack.push_back(n.y);
                    break;
                case RxNfa::BEH:
                    if (behind >> n.x & 1)
                        stack.push_back(n.y);
                    break;
                case RxNfa::NBEH:
                    if (!(behind >> n.x & 1))
                        stack.push_back(n.y);
                    break;
                case RxNfa::ACC:
                    acc = true;
                    break;
                case RxNfa::BACC:
                    behind |= 1u << n.x;
                    break;
                default:
                    break;
                }
            }
        };
        for (u32 i : N.bstart)
            go(i);
        for (u32 i = 0; i < n; i++)
            if (k[i] < N.behind)
                go(k[i]);
        if (N.looks)
            acc = move_sets(k, n, {end, b, l, r, behind}, start);
        else {
            if (start)
                go(N.start);
            for (u32 i = 0; i < n; i++)
                if (k[i] >= N.behind)
                    go(k[i]);
        }
        std::sort(next.begin(), next.end());
        next.erase(std::unique(next.begin(), next.end()), next.end());
        return acc;
    }
    u32 step(u32 s, u32 c) {
        const St x = st[s / S];
        const Core k = co[x.core];
        const bool acc = move(pool.data() + k.at, k.n, x.ctx, c, !N.back);
        const u32 t = acc ? MATCH : c == N.W ? NO : state(next, ctx(N.kind(N.rep[c])));
        tr[s + c] = t;
        return t;
    }
    u32 to(u32 s, u32 c) {
        const u32 t = tr[s + c];
        return t == NEW ? step(s, c) : t;
    }
    // How to find the next byte that matters while the core of state s stays the same (how): 1: none does, 2: up to 3
    // different ones, 3: a set of bytes, 4: three bytes in a row that something could begin with (everything that
    // begins elsewhere ends within three bytes without a match); 0: too frequent
    void study(u32 s) {
        const u32 c = st[s / S].core;
        co[c].seen = 255;
        BSet out;
        u64 f = 0;
        int n = 0;
        u8 b[3] = {0, 0, 0};
        for (u32 k = 1; k < N.W; k++) {
            const u32 t = to(s, k);
            if (t < NO && st[(t & ~FAST) / S].core == c)
                continue;
            f += N.freq[k];
            for (u32 i = N.byte_of[k]; i < N.byte_of[k + 1]; i++) {
                out.add(N.bytes[i]);
                if (n < 3)
                    b[n] = N.bytes[i];
                n++;
            }
        }
        if (N.lines || N.borders)
            for (u8 x = 1; x < 4; x++)
                if (co[c].by[x] != NEW && co[c].by[x] != s)
                    for (u32 k = 1; k < N.W; k++) {
                        const u32 t = to(co[c].by[x], k);
                        if (t < NO && st[(t & ~FAST) / S].core == c)
                            continue;
                        if (!out.has(N.rep[k])) {
                            f += N.freq[k];
                            for (u32 i = N.byte_of[k]; i < N.byte_of[k + 1]; i++) {
                                out.add(N.bytes[i]);
                                if (n < 3)
                                    b[n] = N.bytes[i];
                                n++;
                            }
                        }
                    }
        const bool ctxs = N.lines || N.borders;
        int how = !n ? 1 : f * 8 > N.total || ctxs ? 0 : n <= 3 ? 2 : 3;
        if (ctxs && n)
            f = N.total;  // (with \b, what a byte does depends on the one before)
        if (f * 100 > N.total && triples(c, how ? (double)f / N.total : .1))
            how = 4;
        if (!how)
            return;
        Core& x = co[c];
        x.how = (u8)how;
        if (n == 1)
            b[1] = b[2] = b[0];
        if (n == 2)
            b[2] = b[0];
        memcpy(x.b, b, 3);
        if (how == 3) {
            Lut l;
            for (int i = 0; i < 256; i++)
                l.t[i] = out.has((u8)i) ? 255 : 0;
            x.lut = (int)luts.size();
            luts.push_back(l);
        }
        for (u32& t : tr)
            if (t < FAST && st[t / S].core == c && st[t / S].ctx != RxNfa::EDGE)
                t |= FAST;
    }
    // the triples as 8 products of three sets, which can hold others too. false: more frequent than `most` allows
    // (a byte of `bad` ends the skip with K alone: what began before it and goes on, be it to places of K, must have
    // ended the skip earlier)
    bool triples(u32 c, double most) {
        if (N.behind || N.back)
            return false;
        const std::vector<u32> K(pool.begin() + co[c].at, pool.begin() + co[c].at + co[c].n);
        typedef std::vector<u32> V;
        struct Box {
            BSet s[3];
        };
        std::vector<Box> box;
        std::map<V, BSet> one;
        BSet every, bad;
        for (u32 k = 1; k < N.W; k++)
            every.add((u8)k);
        const bool ctxs = N.lines || N.borders;
        for (u32 k = 1; k < N.W; k++) {
            V all;
            bool stop = false;
            for (u8 x = 1; x < 4 && !stop; x++) {
                if (!ctxs && x != RxNfa::OTHER)
                    continue;
                if (move(K.data(), (u32)K.size(), x, k, true) ||
                    !std::includes(next.begin(), next.end(), K.begin(), K.end())) {
                    stop = true;
                    break;
                }
                all.insert(all.end(), next.begin(), next.end());
            }
            if (stop) {
                bad.add((u8)k);
                continue;
            }
            std::sort(all.begin(), all.end());
            all.erase(std::unique(all.begin(), all.end()), all.end());
            V side;
            std::set_difference(all.begin(), all.end(), K.begin(), K.end(), std::back_inserter(side));
            if (!side.empty())
                one[side].add((u8)k);
        }
        if (!bad.none())
            box.push_back({{bad, every, every}});
        if (one.size() > 24)
            return false;
        const auto rest = [&](V& o) {
            o.clear();
            std::set_difference(next.begin(), next.end(), K.begin(), K.end(), std::back_inserter(o));
        };
        std::map<std::pair<V, u8>, BSet> last;  // third bytes after some places and a kind of byte
        for (auto& [a, A] : one)
            for (u8 x = 0; x < 4; x++) {
                BSet A1;
                for (u32 k = 1; k < N.W; k++)
                    if (A.has((u8)k) && ctx(N.kind(N.rep[k])) == x)
                        A1.add((u8)k);
                if (A1.none())
                    continue;
                std::map<std::pair<V, u8>, BSet> two;
                BSet hit;
                V o;
                for (u32 k = 1; k < N.W; k++) {
                    if (move(a.data(), (u32)a.size(), x, k, false) || (bad.has((u8)k) && !next.empty())) {
                        hit.add((u8)k);
                        continue;
                    }
                    rest(o);
                    if (!o.empty())
                        two[{o, ctx(N.kind(N.rep[k]))}].add((u8)k);
                }
                if (!hit.none())
                    box.push_back({{A1, hit, every}});
                for (auto& [v, B] : two) {
                    auto it = last.find(v);
                    if (it == last.end()) {
                        BSet C;
                        for (u32 k = 1; k < N.W; k++) {
                            if (move(v.first.data(), (u32)v.first.size(), v.second, k, false) ||
                                (bad.has((u8)k) && !next.empty()))
                                C.add((u8)k);
                            else {
                                rest(o);
                                if (!o.empty())
                                    C.add((u8)k);
                            }
                        }
                        it = last.emplace(v, C).first;
                    }
                    if (!it->second.none())
                        box.push_back({{A1, B, it->second}});
                    if (box.size() > 80)
                        return false;
                }
            }
        const auto F = [&](const BSet& b) {
            double t = 0;
            for (int i = 0; i < 4; i++)
                for (u64 x = b.w[i]; x; x &= x - 1)
                    t += N.freq[64 * i + __builtin_ctzll(x)];
            return t / N.total;
        };
        const auto P = [&](const Box& b) {
            return F(b.s[0]) * F(b.s[1]) * F(b.s[2]);
        };
        const auto join = [](const Box& a, const Box& b) {
            return Box{{a.s[0] | b.s[0], a.s[1] | b.s[1], a.s[2] | b.s[2]}};
        };
        std::vector<Box> o;
        std::vector<double> p;
        for (auto& b : box) {
            o.push_back(b);
            p.push_back(P(b));
            if (o.size() <= 8)
                continue;
            double best = 1e9;
            size_t bi = 0, bj = 1;
            for (size_t i = 0; i < o.size(); i++)
                for (size_t j = i + 1; j < o.size(); j++) {
                    const double d = P(join(o[i], o[j])) - p[i] - p[j];
                    if (d < best) {
                        best = d;
                        bi = i;
                        bj = j;
                    }
                }
            o[bi] = join(o[bi], o[bj]);
            p[bi] = P(o[bi]);
            o.erase(o.begin() + bj);
            p.erase(p.begin() + bj);
        }
        double sum = 0;
        for (double x : p)
            sum += x;
        if (sum > most * .6 || sum > .05)
            return false;
        co[c].lut = (int)luts.size();
        for (int k = 0; k < 3; k++) {
            Lut l;
            memset(&l, 0, sizeof l);
            for (size_t i = 0; i < o.size(); i++)
                for (int y = 0; y < 256; y++)
                    if (N.cls[y] && o[i].s[k].has(N.cls[y]))
                        l.t[y] |= 1 << i;
            luts.push_back(l);
        }
        return true;
    }
#ifdef __AVX512VBMI__
    static inline __m512i look(const u8* t, __m512i v) {
        const __m512i r = _mm512_permutex2var_epi8(_mm512_load_si512(t), v, _mm512_load_si512(t + 64));
        const __mmask64 h = _mm512_movepi8_mask(v);
        return h ? _mm512_mask_blend_epi8(
                       h, r, _mm512_permutex2var_epi8(_mm512_load_si512(t + 128), v, _mm512_load_si512(t + 192)))
                 : r;
    }
#endif
    u64 skip(const Core& x, const u8* p, u64 i, u64 e) const {  // first byte in [i, e) that matters
        if (x.how == 1)
            return e;
        if (x.how == 2) {
            const __m512i A = _mm512_set1_epi8((char)x.b[0]), B = _mm512_set1_epi8((char)x.b[1]),
                          C = _mm512_set1_epi8((char)x.b[2]);
            for (; i < e; i += 64) {
                const u64 l = e - i;
                const __mmask64 in = l >= 64 ? ~0ULL : (1ULL << l) - 1;
                const __m512i v = _mm512_maskz_loadu_epi8(in, p + i);
                const __mmask64 k =
                    in & (_mm512_cmpeq_epi8_mask(v, A) | _mm512_cmpeq_epi8_mask(v, B) | _mm512_cmpeq_epi8_mask(v, C));
                if (k)
                    return i + __builtin_ctzll(k);
            }
            return e;
        }
        const u8* t = luts[x.lut].t;
        if (x.how == 4) {
            const u64 z = e > 2 ? e - 2 : 0;
            if (i >= z)
                return i;  // the last two bytes: one by one
#ifdef __AVX512VBMI__
            for (; i < z; i += 64) {
                const u64 l = z - i;
                const __mmask64 in = l >= 64 ? ~0ULL : (1ULL << l) - 1;
                const __mmask64 k =
                    _mm512_mask_test_epi8_mask(in,
                                               _mm512_and_si512(look(t, _mm512_maskz_loadu_epi8(in, p + i)),
                                                                look(t + 256, _mm512_maskz_loadu_epi8(in, p + i + 1))),
                                               look(t + 512, _mm512_maskz_loadu_epi8(in, p + i + 2)));
                if (k)
                    return i + __builtin_ctzll(k);
            }
#else
            for (; i < z; i++)
                if (t[p[i]] & t[256 + p[i + 1]] & t[512 + p[i + 2]])
                    return i;
#endif
            return z;
        }
#ifdef __AVX512VBMI__
        for (; i < e; i += 64) {
            const u64 l = e - i;
            const __mmask64 in = l >= 64 ? ~0ULL : (1ULL << l) - 1,
                            k = in & _mm512_movepi8_mask(look(t, _mm512_maskz_loadu_epi8(in, p + i)));
            if (k)
                return i + __builtin_ctzll(k);
        }
        return e;
#else
        while (i < e && !t[p[i]])
            i++;
        return i;
#endif
    }
    // does [a, e) of the event p with n bytes hold a match, or one that begins there and ends before z? (one that only
    // ends or starts outside may be missed)
    bool run(const u8* p, u64 a, u64 e, u64 n, u64 z = 0) {
        hit = 0;
        gave_up = false;
        if (hard || told)
            return sure(p, n);
        if (gaps && many)
            return counted(p, a, e, n, z);
        leave = gaps != nullptr;
        const u64 i = find(p, a, e, n, z);
        leave = false;
        if (gaps && many)
            return counted(p, a, e, n, z);
        if (hard || (i != ~0ULL && N.doubt))
            return sure(p, n);
        hit = i;
        return i != ~0ULL;
    }
    // the event as a whole: asked once, however many parts of it have a match (next_event() comes before every one, in
    // Runner::rx_run)
    bool sure(const u8* p, u64 n) {
        far = n;
        if (told)
            return held;
        if (!slow) {
            if (!N.slow)
                throw std::runtime_error("regular expression: too many states");
            slow = N.slow();
        }
        held = slow(p, n);
        told = true;
        return held;
    }
    void next_event() { told = false; }
    // The same expression without states (Runner::rx_run): run() goes over to it for good when there are more than
    // MANY. With few the automaton is the quicker one
    static constexpr size_t MANY = 500;
    const RxGaps* gaps = nullptr;
    bool asked = false, many = false, leave = false;  // leave: find() may give up for that
    bool counted(const u8* p, u64 a, u64 e, u64 n, u64 z);
    u64 end(const u8* p, u64 n);  // find(p, 0, n, n), which goes over in the same way
    u64 far = 0;  // after find() or run() without a match: none that ends before z begins before this byte
    // From byte `check` on find() looks at the clock, ever less often. Behind the time `until` it gives up, and nothing
    // is known then: far is how far it read
    u64 check = ~0ULL, until = 0;
    bool gave_up = false;
    u64 hit = 0;  // after run() with a match: where it ends; 0: not known
    // where the first match to end does, or ~0
    u64 find(const u8* p, u64 a, u64 e, u64 n, u64 z = 0) {
        if (st.size() > 20000 || full())
            clear();
        u32 s = first(a ? N.kind(p[a - 1]) : RxNfa::EDGE);
        u64 i = a;
        const u8* cls = N.cls;
        bool past = false;
        for (;;) {
            if (i >= check) {
                if (__rdtsc() > until) {
                    far = i;
                    gave_up = true;
                    return ~0ULL;
                }
                check = i + std::max<u64>(512, (i - a) / 4);
            }
            if (past && !co[st[(s & ~FAST) / S].core].n) {
                far = i;
                return ~0ULL;  // behind the last place where a match may begin, and none has
            }
            if (s & FAST) {
                s &= ~FAST;
                const u32 c = st[s / S].core;
                const u64 j = skip(co[c], p, i, e);
                if (j > i) {
                    i = j;
                    s = with(c, ctx(N.kind(p[i - 1]))) & ~FAST;
                }
            }
            if (i >= e) {
                if (e >= z)
                    break;
                e = z;
                past = true;
            }

            const u64 stop = std::min(e, i + 64);
            const u32* T = tr.data();
            const u32 was = s;
            u32 t = s;
            while (i < stop && (t = T[s + cls[p[i]]]) < FAST) {
                s = t;
                i++;
            }
            if (t >= FAST && i < stop) {
                if (t == NEW) {
                    if (full())
                        s = alone(s);
                    t = step(s, cls[p[i]]);
                    if (leave && st.size() > MANY) {
                        many = true;
                        return ~0ULL;
                    }
                }
                if (t == MATCH)
                    return i;
                s = t;
                i++;
                continue;
            }
            const u32 c = st[s / S].core;
            if (c == st[was / S].core && st[s / S].ctx != RxNfa::EDGE && co[c].seen < 255 && ++co[c].seen == 16) {
                study(s);
                if (co[c].how)
                    s |= FAST;
            }
        }
        far = i;
        return e == n && to(s & ~FAST, N.W) == MATCH ? n : ~0ULL;
    }
};
// The rows of the text index of all matches (of each shortest match that ends at a place), by backward search over all
// strings that occur. false: more than `most` steps
static inline bool rx_rows(const Shard& s, const RxNfa& N, u64 most, std::vector<std::pair<u64, u64>>& R) {
    RxDfa d(N);
    struct Way {
        u32 s;
        u64 lo, hi;
    };
    std::vector<Way> w;
    u64 steps = 0;
    struct Info {
        bool all = false, known = false;
        std::vector<std::pair<u8, u32>> e;
    };
    std::unordered_map<u32, Info> info;
    const u64* C = s.h.C;
    const auto same = [&] {
        for (auto k : {RxNfa::EDGE, RxNfa::NL, RxNfa::WORD})
            for (u32 c = 1; c <= N.W; c++)
                if (d.to(d.first(k), c) != d.to(d.first(RxNfa::OTHER), c))
                    return false;
        return true;
    };  // does what follows the match matter?
    if (!same()) {
        for (int c = 0; c < 256; c++)
            if (C[c + 1] > C[c])
                w.push_back({d.first(c == 0xFF || c == 0xFA ? RxNfa::EDGE : N.kind((u8)c)), C[c], C[c + 1]});
    } else
        w.push_back({d.first(RxNfa::OTHER), 0, s.h.n});
    while (!w.empty()) {
        const Way x = w.back();
        w.pop_back();
        Info& f = info[x.s];
        if (!f.known) {
            f.known = f.all = true;
            for (u32 c = 1; c <= N.W; c++) {
                const u32 t = d.to(x.s, c);
                f.all &= t == RxDfa::MATCH;
                if (t == RxDfa::NO)
                    continue;
                if (c == N.W)
                    f.e.push_back({(u8)0xFF, t});
                else
                    for (u32 i = N.byte_of[c]; i < N.byte_of[c + 1]; i++)
                        f.e.push_back({N.bytes[i], t});
            }
        }
        if (f.all) {
            R.push_back({x.lo, x.hi});
            continue;
        }
        BSet have;
        const bool few = s.h.arity == 1 && x.hi - x.lo < f.e.size();
        if (few) {
            for (u64 r = x.lo; r < x.hi; r++)
                have.add(s.bwt.sym(r));
            steps += (x.hi - x.lo) / 4;
        }
        for (auto& [c, t] : f.e) {
            if (few && !have.has(c))
                continue;
            if (++steps > most)
                return false;
            u64 lo = x.lo, hi = x.hi;
            if (lo == 0 && hi == s.h.n) {
                lo = C[c];
                hi = C[c + 1];
            } else
                s.bstep(c, lo, hi);
            if (lo >= hi)
                continue;
            if (t == RxDfa::MATCH)
                R.push_back({lo, hi});
            else
                w.push_back({t, lo, hi});
        }
    }
    std::sort(R.begin(), R.end());
    size_t k = 0;
    for (auto& x : R)
        if (k && R[k - 1].second >= x.first)
            R[k - 1].second = std::max(R[k - 1].second, x.second);
        else
            R[k++] = x;
    R.resize(k);
    return true;
}
// The expression as alternatives, each a chain of runs (one set per byte) with gaps between them
struct RxRun {
    std::vector<BSet> s;
    u64 before = 0, after = 0;
    u64 len = 0;    // when s is cut (RxGate)
    RxPath gap;     // from the end of the run before it, or the start of the match
    u64 again = 0;  // so many of its first bytes can be the last of the run before it: of (abc)+ both have one abc
};  // most bytes of a match before the run, and from its first byte to the end of the match
struct RxChain {
    std::vector<RxRun> r;
    int alt = 0;
    RxPath rest;  // from the end of the last run to the end of the match
};  // alt: which of the alternatives at the top
struct RxChains {
    const RxTree& T;
    size_t most;
    bool pieces = false; /* also what lookaheads find: only that a match needs it, not where */
    bool edges = false;  // also the bytes next to ^, $ and before (?<=): of a line, 0xFF or a line break
    enum : u8 { IN, BEFORE, AFTER };
    struct Item {
        bool gap;
        BSet s;
        u64 len;
        u8 look = IN;   // BEFORE, AFTER: a byte next to a match, only known as long as nothing else stands there
        u64 again = 0;  // of a gap: RxRun::again of what follows
    };
    typedef std::vector<Item> Items;
    // a = a b. The byte that ^ or $ stands at is one byte, also when both ask for it
    static void join(Items& a, const Items& b) {
        while (!a.empty() && !b.empty() && a.back().look == AFTER)
            a.pop_back();
        size_t i = a.size(), j = 0;
        while (i && a[i - 1].gap && !a[i - 1].len)
            i--;
        const bool next = i && !a[i - 1].gap;  // to what a ends with
        while (j < b.size() && ((b[j].gap && !b[j].len) || (next && b[j].look == BEFORE)))
            j++;
        const bool one =
            i && j < b.size() && !a[i - 1].gap && !a[i - 1].len && !b[j].gap && !b[j].len && a[i - 1].s == b[j].s;
        const bool skip = next && !b.empty() && b[0].look == BEFORE;
        a.insert(a.end(), b.begin() + (one ? j + 1 : skip ? j : 0), b.end());
    }
    std::vector<Items> of(int n, size_t lim) const {
        const auto& x = T.t[n];
        const auto gap = [&](u64 l) {
            Item o{true, BSet(), l};
            if (l >= RXINF)
                T.bytes(n, o.s);
            return o;
        };
        switch (x.k) {
        case RxTree::SET:
            return {{{false, x.s, 1}}};
        case RxTree::ALT: {
            std::vector<Items> r;
            for (int c : x.v) {
                if (r.size() >= lim)
                    return {{gap(T.longest(n))}};
                auto y = of(c, lim);
                r.insert(r.end(), y.begin(), y.end());
            }
            if (r.size() > lim)
                return {{gap(T.longest(n))}};
            return r;
        }
        case RxTree::CAT: {
            std::vector<Items> r(1);
            for (int c : x.v) {
                auto y = of(c, std::max<size_t>(1, lim / r.size()));
                if (y.size() == 1) {
                    for (auto& a : r)
                        join(a, y[0]);
                    continue;
                }
                std::vector<Items> z;
                for (auto& a : r)
                    for (auto& b : y) {
                        z.push_back(a);
                        join(z.back(), b);
                    }
                r = std::move(z);
            }
            return r;
        }
        case RxTree::REP: {
            const u64 l = T.longest(x.v[0]), rest = x.hi == 0xFFFF ? RXINF : std::min(RXINF, l * (x.hi - x.lo));
            if (!x.lo) {
                if (x.hi == 1 && lim >= 8) {
                    auto y = of(x.v[0], lim - 1);
                    y.push_back({});
                    return y;
                }
                return {{gap(l ? rest : 0)}};
            }
            auto y = of(x.v[0], lim);
            if (y.size() > 1 || x.lo > 64) {
                if (x.lo == 1 && x.hi == 1)
                    return y;
                return {{gap(T.longest(n))}};
            }
            Items r;
            for (u32 i = 0; i < x.lo; i++)
                join(r, y[0]);
            if (x.hi > x.lo) {
                r.push_back(gap(l ? rest : 0));
                bool solid = true;
                for (auto& i : y[0])
                    solid &= !i.gap;
                if (solid) {
                    for (auto& i : y[0])
                        r.back().again += i.len;
                    join(r, y[0]);
                }
            }
            return {r};
        }  // the last one stands before what follows; it may be the first one too
        case RxTree::AT:
            if (x.at == 'A' || x.at == 'Z') {
                BSet b;
                b.add(0xFF);
                if (x.at == 'Z')
                    b.add(0xFA);
                return {{{false, b, 0}}};
            }
            if (edges && (x.at == '^' || x.at == '$')) {
                std::vector<Items> r;
                for (u8 c : {(u8)0xFF, (u8)'\n'}) {
                    BSet b;
                    b.add(c);
                    r.push_back({{false, b, 0, (u8)(x.at == '^' ? BEFORE : AFTER)}});
                }
                return r;
            }
            return {{}};  // the bytes between events
        default:
            if (edges && x.k == RxTree::BEHIND && !x.lo) {
                auto y = of(x.v[0], lim);
                for (auto& i : y) {
                    Items z;  // the bytes right before
                    while (!i.empty() && !i.back().gap && i.back().look != AFTER) {
                        z.insert(z.begin(), {false, i.back().s, 0, BEFORE});
                        i.pop_back();
                    }
                    i = std::move(z);
                }
                return y;
            }
            if (pieces && x.k == RxTree::AHEAD && !x.lo) {
                auto y = of(x.v[0], lim);
                for (auto& i : y) {
                    i.insert(i.begin(), {true, BSet(), RXINF});
                    i.push_back({true, BSet(), RXINF});
                }
                return y;
            }
            return {{}};
        }
    }  // other assertions take no bytes
    static void bare(RxRun& r) {
        while (!r.s.empty() && r.s[0].has(0xFF))
            r.s.erase(r.s.begin());
        while (!r.s.empty() && r.s.back().has(0xFF))
            r.s.pop_back();
    }  // without them
    std::vector<RxChain> all() const {
        std::vector<RxChain> o;
        const std::vector<int> top = T.t[T.root].k == RxTree::ALT ? T.t[T.root].v : std::vector<int>{T.root};
        for (size_t t = 0; t < top.size(); t++)
            for (auto& I : of(top[t], most)) {
                u64 tot = 0;
                for (auto& i : I)
                    tot = std::min(RXINF, tot + i.len);
                RxChain ch;
                ch.alt = (int)t;
                auto& c = ch.r;
                u64 at = 0, again = 0;
                bool open = false;
                for (auto& i : I) {
                    if (i.gap) {
                        again += i.again;
                        open = open && !i.len;
                        ch.rest.add({i.len, i.s});
                    } else {
                        if (!open) {
                            c.push_back({{}, at, tot >= RXINF ? RXINF : tot - at, 0, std::move(ch.rest), again});
                            ch.rest = RxPath();
                            again = 0;
                        }
                        open = true;
                        c.back().s.push_back(i.s);
                    }
                    at = std::min(RXINF, at + i.len);
                }
                if (tot >= RXINF)
                    for (size_t r = 0; r < c.size(); r++) {
                        u64 a = 0;
                        size_t k = 0;
                        bool in = false, on = false;
                        size_t seen = 0;
                        for (; k < I.size(); k++) {
                            if (I[k].gap)
                                on = on && !I[k].len;
                            else if (!on) {
                                on = true;
                                if (seen++ == r)
                                    in = true;
                            }
                            if (in)
                                a = std::min(RXINF, a + I[k].len);
                        }
                        c[r].after = a;
                    }
                if (const u64 far = T.far(T.root) ? T.beyond(T.root) : 0)
                    for (auto& r : c) {
                        r.after = std::min(RXINF, r.after + far);
                        ch.rest.any = true;
                    }
                o.push_back(std::move(ch));
            }
        return o;
    }
};
static inline bool expand_sets(const Shard& s, const std::vector<std::string>& sets, u64 most, size_t keep,
                               std::vector<std::string>& out);
// Strings of which every match holds one: of each alternative the piece with the fewest matches. false: an alternative
// has none
static inline bool rx_pieces(const Shard& s, const RxTree& T, std::vector<std::string>& out) {
    std::vector<RxChain> all = RxChains{T, 32, true}.all();
    if (all.size() > 1024)
        return false;
    std::set<std::string> u;
    std::map<std::vector<std::string>, std::pair<u64, std::vector<std::string>>> memo;
    for (auto& ch : all) {
        u64 best = ~0ULL;
        std::vector<std::string> v;
        for (auto& r : ch.r) {
            size_t a = 0, b = r.s.size();
            while (a < b && r.s[a].count() > 16)
                a++;
            while (b > a && r.s[b - 1].count() > 16)
                b--;
            if (b - a < 2 && !(b > a && r.s[a].count() == 1 && ch.r.size() == 1))
                continue;
            std::vector<std::string> sets(b - a);
            bool wide = false;
            for (size_t i = a; i < b; i++) {
                r.s[i].each([&](u8 c) { sets[i - a].push_back((char)c); });
                wide |= sets[i - a].size() > 1;
            }
            auto it = memo.find(sets);
            if (it == memo.end()) {
                std::vector<std::string> w;
                u64 t = 0;
                if (!wide) {
                    w.emplace_back();
                    for (auto& x : sets)
                        w[0] += x;
                } else if (!expand_sets(s, sets, 2000, 512, w)) {
                    t = ~0ULL;
                    for (size_t most : {4, 1}) {
                        size_t p = 0, q = 0;
                        for (size_t i = 0, j = 0; i < sets.size(); i = j + 1) {
                            j = i;
                            while (j < sets.size() && sets[j].size() <= most)
                                j++;
                            if (j - i > q - p) {
                                p = i;
                                q = j;
                            }
                        }
                        w.clear();
                        if (q - p >= 2 && expand_sets(s, std::vector<std::string>(sets.begin() + p, sets.begin() + q),
                                                      2000, 512, w)) {
                            t = 0;
                            break;
                        }
                    }
                    if (t)
                        w.clear();
                }  // too many: its longest part without large sets
                for (auto& x : w)
                    t += count2(s, (const u8*)x.data(), x.size());
                it = memo.emplace(sets, std::make_pair(t, w)).first;
            }
            if (it->second.first < best) {
                best = it->second.first;
                v = it->second.second;
            }
            if (!best)
                break;
        }
        if (best == ~0ULL)
            return false;
        u.insert(v.begin(), v.end());
        if (u.size() > 4096)
            return false;
    }
    out.assign(u.begin(), u.end());
    if (out.empty())
        out.push_back("\xff\xfe\xff");
    return true;
}
// Per alternative, the parts of a zone that hold what it needs: groups of runs that lie in one part, each a few sets of
// 3-byte keys
struct RxGate {
    typedef std::array<u64, GW> Map;
    struct Group {
        std::vector<std::vector<u32>> f;
        std::vector<std::vector<Grams::Cur>> c;
        Map m;
        RxPath from;  // from the start of the group before it, or of the match, to its own
        mutable RxPath::Seen seen;
        mutable u32 at = 0;  // spans(): the part that was last found, 0: none. It only goes on
    };
    struct Way {
        std::vector<Group> g;
        u64 before, after;
        bool on = false;
        RxPath rest;  // from the start of the last group to the end of the match
        mutable RxPath::Seen seen;
    };
    std::vector<Way> w;
    bool on = false, never = false;
    u64 behind = 0;
    double keys = 0;
    std::vector<int> rest;
    const std::vector<u64>* plus = nullptr;  // rest: alternatives at the top without a usable piece; plus: a bitmap of
                                             // the events that match one of those
    // pairs: events of one or two bytes are looked at elsewhere, so that a piece of two bytes has a neighbor
    // C: how often the bytes occur
    void open(const Grams& G, const RxTree& T, const u64* C, u64 lookbehind, bool pairs) {
        if (!G.h)
            return;
        behind = lookbehind;
        std::vector<RxChain> all = RxChains{T, 32}.all();
        if (all.size() > 2048)
            return;
        for (auto& c : all)
            for (auto& x : c.r) {
                RxChains::bare(x);
                x.len = x.s.size();
            }
        const u64 parts = G.h->nz * GZ;
        const size_t per = std::max<size_t>(3, std::min<size_t>(10, 64 / std::max<size_t>(1, all.size())));
        std::vector<u8> free;
        const auto mask = [&](const BSet& s) {
            u64 m = 0;
            for (int c = 0; c < 256; c++)
                if (s.has((u8)c))
                    m |= 1ULL << GMAP.c[c];
            return m;
        };
        const u64 any = mask(T.P);
        // one alternative; two: also with pieces of two bytes. false: it can not match
        const auto make = [&](RxChain& chain, bool two, Way& y) {
            std::vector<RxRun>& ch = chain.r;
            RxPath path;  // since the start of the last group in y
            u64 from = 0;
            y.before = y.after = 0;
            size_t i = 0;
            while (i < ch.size()) {
                const u64 b0 = ch[i].before;
                if (ch[i].s.size() > OVER)
                    ch[i].s.resize(OVER);
                Group g;
                std::vector<std::pair<u64, std::vector<u32>>> one, many;
                size_t j = i + 1, left = 16384;
                while (j < ch.size() && ch[j].before < RXINF && b0 < RXINF &&
                       ch[j].before + ch[j].s.size() - b0 <= OVER)
                    j++;
                for (int wide = 0; wide < 2; wide++)
                    for (size_t r = i; r < j; r++) {
                        if (wide && one.size() >= 3)
                            break;
                        std::vector<u64> m;
                        for (auto& s : ch[r].s)
                            m.push_back(mask(s));
                        std::vector<std::array<u64, 3>> t;
                        const bool pair = two && m.size() == 2;
                        for (size_t a = 0; a + 3 <= m.size(); a++)
                            t.push_back({m[a], m[a + 1], m[a + 2]});
                        if (pair) {
                            t.push_back({m[0], m[1], any});
                            t.push_back({any, m[0], m[1]});
                        }
                        std::vector<u32> k;
                        u64 df = 0;
                        for (auto& x3 : t) {
                            const u64 n = (u64)__builtin_popcountll(x3[0]) * __builtin_popcountll(x3[1]) *
                                          __builtin_popcountll(x3[2]);
                            if (n > 2048) {
                                if (pair)
                                    break;
                                continue;
                            }
                            if ((n > 2) != wide || n > left)
                                continue;
                            left -= wide ? n : 0;
                            if (!pair) {
                                k.clear();
                                df = 0;
                            }
                            for (u64 x = x3[0]; x; x &= x - 1)
                                for (u64 y = x3[1]; y; y &= y - 1)
                                    for (u64 z = x3[2]; z; z &= z - 1) {
                                        const u32 q = (u32)__builtin_ctzll(x) << 12 | (u32)__builtin_ctzll(y) << 6 |
                                                      (u32)__builtin_ctzll(z);
                                        if (G.k[q].df) {
                                            df += G.k[q].df;
                                            k.push_back(q);
                                        }
                                    }
                            if (pair && &x3 == &t[0])
                                continue;
                            if (k.empty())
                                return false;
                            std::sort(k.begin(), k.end());
                            k.erase(std::unique(k.begin(), k.end()), k.end());
                            (wide ? many : one).push_back({df, k});
                        }
                    }
                std::sort(one.begin(), one.end());
                one.erase(std::unique(one.begin(), one.end()), one.end());
                if (one.size() > per)
                    one.resize(per);
                std::sort(many.begin(), many.end());
                size_t extra = one.empty() ? 2 : one.size() < 3 ? 1 : 0;
                for (auto& x : many)
                    if (extra && x.first < parts / 2 && (one.empty() || x.second.size() <= 64)) {
                        one.push_back(std::move(x));
                        extra--;
                    }
                path.add(ch[i].gap);
                RxPath inside;
                for (size_t r = i; r < j; r++) {
                    if (r > i)
                        inside.add(ch[r].gap);
                    inside.add(RxStep{ch[r].len, BSet()});
                }
                if (!one.empty() && one[0].first < parts) {
                    g.from = std::move(path);
                    path = RxPath();
                    for (auto& x : one)
                        g.f.push_back(std::move(x.second));
                    if (y.g.empty())
                        y.before = b0;
                    y.g.push_back(std::move(g));
                    from = ch[i].after;
                }
                path.add(inside);
                i = j;
            }
            y.after = from;
            path.add(chain.rest);
            y.rest = std::move(path);
            return true;
        };
        std::vector<int> alts;
        for (auto& ch : all) {
            Way y;
            if (!make(ch, false, y))
                continue;
            if (y.g.empty() && pairs) {
                y = Way();
                if (!make(ch, true, y))
                    continue;
            }
            if (y.g.empty()) {
                rest.push_back(ch.alt);
                continue;
            }
            bool twin = false;
            for (auto& o : w)
                if (o.g.size() == y.g.size()) {
                    bool eq = true;
                    for (size_t k = 0; k < o.g.size(); k++)
                        eq &= o.g[k].f == y.g[k].f;
                    if (eq) {
                        o.before = std::max(o.before, y.before);
                        o.after = std::max(o.after, y.after);
                        o.rest.any |= !o.rest.same(y.rest);
                        for (size_t k = 0; k < o.g.size(); k++)
                            o.g[k].from.any |= !o.g[k].from.same(y.g[k].from);
                        twin = true;
                        break;
                    }
                }
            if (!twin)
                w.push_back(std::move(y));
        }
        if (w.empty()) {
            never = rest.empty();
            return;
        }
        for (auto& x : w)
            for (auto& g : x.g)
                for (auto& f : g.f)
                    keys += f.size();
        if (w.size() > 512 || keys > 20000) {
            w.clear();
            return;
        }
        for (auto& x : w)
            for (auto& g : x.g)
                for (auto& f : g.f) {
                    g.c.emplace_back();
                    for (u32 k : f)
                        g.c.back().push_back(G.cur(k));
                }
        rest.erase(std::unique(rest.begin(), rest.end()), rest.end());
        for (auto& x : w) {
            x.rest.limit(T.P, C);
            for (auto& g : x.g)
                g.from.limit(T.P, C);
        }
        on = true;
    }
    // on a disk: asks for the lists of zone z: where they are (data: false), then what they hold
    void ask(const Grams& G, u64 z, bool data) const {
        for (auto& x : w)
            for (auto& g : x.g)
                for (auto& f : g.c)
                    for (auto& c : f)
                        data ? G.ask_data(c, z) : G.ask(c, z);
    }
    void ask(const Grams& G, u64 z, bool data, Round& r) const {
        for (auto& x : w)
            for (auto& g : x.g)
                for (auto& f : g.c)
                    for (auto& c : f)
                        data ? G.ask_data(c, z, r) : G.ask(c, z, r);
    }
    static bool parts(Group& g, u64 z, const Map& lim) {
        g.m = lim;
        for (auto& f : g.c) {
            if (f.size() == 1) {
                u32 b;
                const u8* p = Grams::at(f[0], z, b);
                if (!b || !Grams::cut(p, b, g.m.data()))
                    return false;
            } else {
                alignas(64) u64 t[GW] = {};
                for (auto& c : f) {
                    u32 b;
                    const u8* p = Grams::at(c, z, b);
                    if (b)
                        Grams::set(p, b, t);
                }
                u64 any = 0;
                for (u32 i = 0; i < GW; i++)
                    any |= g.m[i] &= t[i];
                if (!any)
                    return false;
            }
        }
        return true;
    }
    static u32 next(const Map& m, u32 v, u32 z) {
        while (v < z) {
            const u64 x = m[v >> 6] >> (v & 63);
            if (x) {
                v += __builtin_ctzll(x);
                return v < z ? v : z;
            }
            v = (v | 63) + 1;
        }
        return z;
    }
    static u32 last(const Map& m, u32 u, u32 z) {
        while (z > u) {
            const u32 v = z - 1;
            const u64 x = m[v >> 6] << (63 - (v & 63));
            if (x) {
                const u32 l = v - __builtin_clzll(x);
                return l >= u ? l : ~0u;
            }
            z = v & ~63u;
        }
        return ~0u;
    }
    // the bytes of the event with parts [u, z) and len bytes where a match can be; empty: none. p: its text. Of that
    // only the bytes at the end of a part are looked at, when the next piece is not in the same part and a loop may
    // reach it (null: every loop does)
    typedef std::vector<std::pair<u64, u64>> Spans;
    void spans(u64 d, u32 u, u32 z, u64 len, u64 part, const u8* p, Spans& o,
               u64* to = nullptr) const {  // to: a match begins in one of the spans and ends before *to
        o.clear();
        if (to)
            *to = 0;
        if (z == u + 1 || (plus && (*plus)[d >> 6] >> (d & 63) & 1)) {
            o.push_back({0, len});
            if (to)
                *to = len;
            return;
        }
        u32 n;
        u64 step;
        gparts(len, part, n, step);
        const auto end = [&](u32 v) {
            return v - u + 1 >= n ? len : std::min(len, (v - u + 1) * step + OVER);
        };
        for (auto& x : w) {
            if (!x.on)
                continue;
            const RxPath& lead = x.g[0].from;
            const size_t was = o.size();
            x.seen.clear();
            for (auto& g : x.g) {
                g.seen.clear();
                g.at = 0;
            }
            // a match whose first group starts in part v
            for (u32 v = u; (v = next(x.g[0].m, v, z)) < z; v++) {
                const u64 r = (v - u) * step;
                u64 e = v - u + 1 >= n ? len : r + step;  // the last place where the next group can start
                bool good = true;
                u32 last = v;
                for (size_t i = 1; i < x.g.size(); i++) {
                    u32& k = x.g[i].at;
                    if (!k || k < last)
                        k = next(x.g[i].m, last, z);
                    if (k >= z) {
                        v = z;  // nor after another v
                        good = false;
                        break;
                    }
                    if (to && k == last && i + 1 == x.g.size())
                        break;
                    e = x.g[i].from.on(p, len, e, x.g[i].seen);
                    if (k - u > e / step) {
                        good = false;
                        break;
                    }
                    last = k;
                }
                if (v >= z)
                    break;
                if (!good)
                    continue;
                const u64 a = x.before < RXINF ? r - std::min(r, x.before) : lead.back(p, r, x.g[0].seen);
                u64 stop = end(v);
                if (!to)
                    stop = std::min(len, (x.after < RXINF ? e + x.after : x.rest.on(p, len, e, x.seen)) + 1);
                o.push_back({a - std::min(a, behind), stop});
            }
            if (to && o.size() > was) {  // (without a span no match of x is here: its last piece says nothing)
                const u32 l = RxGate::last(x.g.back().m, u, z);
                if (l != ~0u)
                    *to = std::max(*to, std::min(len, end(l) + x.after + 1));
            }
        }
        if (o.size() > 1) {
            std::sort(o.begin(), o.end());
            size_t k = 0;
            for (auto& x : o)
                if (k && o[k - 1].second >= x.first)
                    o[k - 1].second = std::max(o[k - 1].second, x.second);
                else
                    o[k++] = x;
            o.resize(k);
        }
    }
};
// the expression on one segment
struct Rx {
    RxTree T;
    std::unique_ptr<RxNfa> fw;
    bool pairs = false, ok = false, never = false, any = false, one = false, far = false;
    u64 behind = 0;             // far: with lookarounds of any length, or not regular
    mutable bool back = false;  // there may be an automaton that reads backward
    mutable std::unique_ptr<RxNfa> bw;
    void check(const std::function<std::function<bool(const u8*, u64)>()>& f) {
        if (fw)
            fw->slow = f;
    }
    // any: every event matches; one: every event that is not empty
    Rx(const std::string& prog, const u64* C, bool lines) {
        try {
            T.open(prog, C, lines);  // lines: also for events with line breaks
            never = T.is_never(T.root);
            any = T.is_empty(T.root);
            one = T.t[T.root].k == RxTree::SET && T.t[T.root].s == T.P;
            far = T.far(T.root);
            if (never || any || one) {
                ok = true;
                return;
            }
            fw.reset(new RxNfa());
            fw->open(T, false, C);
            for (int b : fw->bat)
                behind = std::max(behind, T.longest(T.t[b].v[0]));
            if (behind > 256)
                return;
            ok = true;
            for (auto& c : RxChains{T, 32}.all()) {
                size_t l = 0;
                for (auto& x : c.r) {
                    RxChains::bare(x);
                    l = std::max(l, x.s.size());
                }
                pairs |= l == 2;
            }  // pairs: has an alternative with pieces of two bytes only
            back = !wide(T.root);
        } catch (const std::length_error&) {
            if (!ok)
                fw.reset();
        }
    }
    // The same without what a match reads before the line it begins in, as (^|[^\\]\\n|") does: it matches in every
    // event that the expression matches in, and in others. Only what stands before the shapes of words needs it, as a
    // match that begins in the word before may be anywhere. nullptr: there is no such thing in it
    std::unique_ptr<RxNfa> without_line_start(const u64* C) const {
        RxTree X = T;
        bool some = false;
        const std::function<int(int)> cut = [&](int n) {
            const RxTree::Node x = X.t[n];
            std::vector<int> v = x.v;
            if (x.k == RxTree::ALT) {
                for (int& c : v)
                    c = cut(c);
                return X.alt(v);
            }
            if (x.k != RxTree::CAT || v.empty() || X.t[v[0]].k != RxTree::ALT || !X.longest(v[0]))
                return n;
            bool line = false;
            for (int c : X.t[v[0]].v)
                line |= X.t[c].k == RxTree::AT && (X.t[c].at == 'A' || X.t[c].at == '^');
            if (!line)
                return n;
            some = true;
            v.erase(v.begin());
            return X.cat(v);
        };
        X.root = cut(X.root);
        if (!some || X.nullable(X.root))
            return nullptr;
        std::unique_ptr<RxNfa> o(new RxNfa());
        try {
            o->open(X, false, C);
        } catch (const std::length_error&) {
            return nullptr;
        }
        return o;
    }
    // some alternatives of the same expression: only the automaton that reads events
    Rx(const Rx& o, const RxTree& X, int part, const u64* C) {
        T = X.part(part);
        const int root = T.root;
        never = T.is_never(root);
        any = T.is_empty(root);
        one = T.t[root].k == RxTree::SET && T.t[root].s == T.P;
        far = T.far(root);
        if (never || any || one) {
            ok = true;
            return;
        }
        try {
            fw.reset(new RxNfa());
            fw->open(T, false, C);
            if (o.fw)
                fw->slow = o.fw->slow;
            for (int b : fw->bat)
                behind = std::max(behind, T.longest(T.t[b].v[0]));
            pairs = o.pairs;
            ok = behind <= 256;
        } catch (const std::length_error&) {
        }
        if (!ok)
            fw.reset();
    }
    // An expression with lookaheads as conditions on whole events: those of `yes` match somewhere in it, those of `no`
    // nowhere. exact: that is all. must: more that has to be there. (.*A means the same from every place as long as A
    // comes later: the start of the event is as good as any other place)
    struct Split {
        std::vector<int> yes, no, must;
        bool exact = false;
    };
    Split split() {
        Split o;
        if (T.t[T.root].k == RxTree::ALT)
            return o;
        const auto items = [&](int n) {
            return T.t[n].k == RxTree::CAT ? T.t[n].v : std::vector<int>{n};
        };
        const auto all = [&](int n) {
            return T.t[n].k == RxTree::SET && T.P.in(T.t[n].s);
        };
        const auto wide = [&](int n) {
            return T.t[n].k == RxTree::REP && !T.t[n].lo && T.t[n].hi == 0xFFFF;
        };
        const std::vector<int> v = items(T.root);
        size_t i = 0;
        bool zero = false, good = true, no = false;
        std::vector<std::pair<bool, int>> c;
        for (; i < v.size(); i++) {
            const RxTree::Node x = T.t[v[i]];
            if (x.k == RxTree::AT && x.at == 'A') {
                zero = true;
                continue;
            }
            if (x.k == RxTree::AHEAD) {
                if (x.lo == RxTree::UNSURE)
                    good = false;
                else
                    c.push_back({!x.lo, x.v[0]});
                continue;
            }
            if (x.k == RxTree::ALT) {
                bool a = false;
                for (int y : x.v)
                    a |= T.t[y].k == RxTree::AT && T.t[y].at == 'A';
                if (a && !zero)
                    continue;  // behind \A not: in \A(\A|x)(?!B)C the x moves B and C on
            }
            break;
        }  // ^ or something else
        if (i < v.size())
            c.push_back({true, T.cat(std::vector<int>(v.begin() + i, v.end()))});
        for (size_t j = i; j < v.size(); j++)
            if (T.t[v[j]].k == RxTree::AHEAD && !T.t[v[j]].lo)
                o.must.push_back(T.t[v[j]].v[0]);
        const auto bare = [&](int n) {
            return T.simple(T.trim(T.trim(n, true), false));
        };
        for (auto [yes, n] : c) {
            const std::vector<int> w = items(n);
            if (wide(w[0]) && all(T.t[w[0]].v[0])) {
                const int y = bare(T.cat(std::vector<int>(w.begin() + 1, w.end())));
                if (T.is_empty(y)) {
                    if (!yes) {
                        o.yes.assign(1, T.never());
                        o.no.clear();
                        o.exact = true;
                        return o;
                    }
                    continue;
                }
                (yes ? o.yes : o.no).push_back(y);
                no |= !yes;
                continue;
            }
            if (zero && w.size() == 2 && wide(w[0]) && T.t[w[1]].k == RxTree::AT && T.t[w[1]].at == 'Z') {
                const std::vector<int> u = items(T.t[w[0]].v[0]);
                if (u.size() == 2 && T.t[u[0]].k == RxTree::AHEAD && T.t[u[0]].lo == RxTree::NO && all(u[1])) {
                    const int y = bare(T.t[u[0]].v[0]);
                    if (!T.nullable(y)) {
                        (yes ? o.no : o.yes).push_back(y);
                        continue;
                    }
                }
            }  // ((?!A).)*$
            if (zero) {
                RxTree::Node a{RxTree::AT, {}};
                a.at = 'A';
                std::vector<int> u{T.add(a)};
                u.insert(u.end(), w.begin(), w.end());
                (yes ? o.yes : o.no).push_back(T.simple(T.trim(T.cat(u), false)));
                continue;
            }
            good = false;
            if (yes)
                o.must.push_back(bare(n));
        }
        o.exact = good && (zero || !no);
        for (int n : o.yes)
            if (T.is_empty(n))
                o.exact = false;
        if (!o.exact)
            o.must.insert(o.must.end(), o.yes.begin(), o.yes.end());
        return o;
    }
    // The expression without its negative lookarounds: the same for events that hold none of the strings `no`, of which
    // each of them needs one. -1: that is not known
    int without(const Shard& s, std::vector<std::string>& no) {
        std::vector<int> todo{T.root}, at;
        while (!todo.empty()) {
            const int n = todo.back();
            todo.pop_back();
            const auto& x = T.t[n];
            if ((x.k == RxTree::AHEAD || x.k == RxTree::BEHIND) && x.lo == RxTree::NO) {
                at.push_back(n);
                continue;
            }
            todo.insert(todo.end(), x.v.begin(), x.v.end());
        }
        if (at.empty() || at.size() > 16)
            return -1;
        std::vector<std::string> v;
        const int root = T.root;
        for (int n : at) {
            T.root = T.t[n].v[0];
            const bool ok = rx_pieces(s, T, v);
            T.root = root;
            if (!ok || no.size() + v.size() > 128)
                return -1;
            for (auto& x : v)
                if (x.find_first_of("\xff\xfa") == x.npos) {
                    if (std::find(no.begin(), no.end(), x) == no.end())
                        no.push_back(x);
                } else if (x != "\xff\xfe\xff")
                    return -1;
        }
        for (int n : at)
            T.t[n] = {RxTree::CAT, {}};
        int r = root;
        for (int i = 0; i < 2; i++)
            r = T.simple(T.trim(T.trim(T.simple(r), true), false));
        return T.always(r) ? T.empty() : r;
    }
    // the strings that n stands for, as far as they occur; false: it is something else, or too many
    static bool strings(const Shard& s, const RxTree& T, int n, bool edges, std::vector<std::string>& out) {
        out.clear();
        std::set<std::string> u;
        for (auto& I : RxChains{T, 64}.of(n, 64)) {
            std::vector<std::string> v, w;
            // \A first and \Z last are the byte 0xFF there. Elsewhere a string would go from one event into the next,
            // as of (\W|\A)\Aa, which trim() makes of (?<!\w)\Aa
            bool never = false, odd = false, taken = false;
            for (size_t j = 0; j < I.size(); j++) {
                const auto& i = I[j];
                const bool end = i.s.has(0xFA);
                if (!i.gap && !i.len && i.s.has(0xFF)) {
                    never |= !end && taken;
                    odd |= I.size() > 1 && (end ? j + 1 < I.size() : j > 0);
                } else
                    taken |= !i.gap;
            }
            if (never)
                continue;
            if (odd)
                return false;
            for (auto& i : I) {
                if (i.gap || (!edges && i.s.has(0xFF)))
                    return false;
                v.emplace_back();
                for (int c = 0; c < 256; c++)
                    if (i.s.has((u8)c))
                        v.back().push_back((char)c);
            }
            if (v.empty() || !expand_sets(s, v, 20000, 512, w))
                return false;
            u.insert(w.begin(), w.end());
            if (u.size() > 512)
                return false;
        }
        out.assign(u.begin(), u.end());
        return true;
    }
    static bool plain_sets(const RxTree& T, int n) {
        const auto& x = T.t[n];
        if (x.k == RxTree::BEHIND || x.k == RxTree::AHEAD || (x.k == RxTree::AT && x.at != 'A' && x.at != 'Z'))
            return false;
        for (int c : x.v)
            if (!plain_sets(T, c))
                return false;
        return true;
    }
    // the string, when the expression is nothing else
    static bool plain(const RxTree& T, std::string& x) {
        x.clear();
        const auto one = [&](int n) {
            const auto& y = T.t[n];
            if (y.k != RxTree::SET || y.s.count() != 1)
                return false;
            for (int i = 0; i < 4; i++)
                if (y.s.w[i])
                    x.push_back((char)(64 * i + __builtin_ctzll(y.s.w[i])));
            return true;
        };
        if (one(T.root))
            return true;
        if (T.t[T.root].k != RxTree::CAT)
            return false;
        for (int c : T.t[T.root].v)
            if (!one(c))
                return false;
        return !x.empty();
    }
    // the automaton that reads backward, made when first asked for (by one thread); nullptr: there is none
    const RxNfa* backward(const u64* C) const {
        if (back && !bw)
            try {
                bw = backward(T, C);
            } catch (const std::length_error&) {
                back = false;
            }
        return bw.get();
    }
    static std::unique_ptr<RxNfa> backward(const RxTree& T, const u64* C) {
        std::unique_ptr<RxNfa> b(new RxNfa());
        b->open(T, true, C);
        return b;
    }
    // some of the alternatives at the top, for rx_rows
    std::unique_ptr<RxNfa> some(const std::vector<int>& alts, const u64* C) const {
        if (T.t[T.root].k != RxTree::ALT)
            return nullptr;
        RxTree X = T;
        std::vector<int> v;
        for (int a : alts)
            v.push_back(T.t[T.root].v[a]);
        for (int a : v)
            if (wide(a))
                return nullptr;
        X.root = X.alt(v);
        try {
            return backward(X, C);
        } catch (const std::length_error&) {
            return nullptr;
        }
    }
    bool wide(int n) const {
        const auto& x = T.t[n];
        if (x.k == RxTree::BEHIND || x.k == RxTree::AHEAD)
            return true;
        if (x.k == RxTree::REP && x.hi > x.lo + 3 && T.t[x.v[0]].k == RxTree::SET && (T.t[x.v[0]].s & T.P).count() > 64)
            return true;
        for (int c : x.v)
            if (wide(c))
                return true;
        return false;
    }
};
}  // namespace ilogs_search
#include "query/regex/gaps.hpp"
