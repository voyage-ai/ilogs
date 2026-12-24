// Where in an event an expression that is not regular (a back reference, an atomic group) can match, so that PCRE2
// reads only that. The program of such an expression lets more through (rxparse.py); here its tree is kept whole, so
// every match of the expression is, byte for byte, a match of the tree. The automaton of the tree reads the event once
// and may begin a match at every byte: where none it has begun is still alive, no match reaches across. Between two
// such places lies a stretch; a match of the expression lies in one stretch in which the automaton has a match, and
// begins at one of its bytes. (\w+)=\1 has such stretches only around a =, whatever else the event holds.
#pragma once
#include <map>
#include <mutex>
#include "query/regex/automata.hpp"
#include "query/regex/pcre.hpp"
namespace ilogs_search {
struct RxLocal {
    RxTree T;
    RxNfa N;
    bool ok = false;  // false: PCRE2 reads whole events
    void open(const std::string& prog, const u64* C, bool lines) {
        try {
            T.open(prog, C, lines, true);
            if (T.is_never(T.root) || T.nullable(T.root))
                return;
            N.open(T, false, C);
            ok = !N.looks && N.bat.empty();  // without lookarounds of more than a byte
        } catch (const std::length_error&) {
        }
    }
    // one per thread: the sets of places of the automaton that the texts lead to, made when first needed. A state is
    // the places that matches begun earlier have reached and the kind of the byte before; the first four have none
    struct Walk {
        static constexpr u32 ACC = 1u << 31, NEW = ~0u, MOST = 3000;
        const RxLocal& L;
        const u32 W1;
        std::vector<std::vector<u32>> st;
        std::vector<u8> kind;
        std::map<std::pair<std::vector<u32>, u8>, u32> ids;
        std::vector<u32> tr, next, stack, mark;
        u32 stamp = 0;
        bool full = false;  // too many states: no answer
        u8 quiet[256];      // bytes at which no match begins, whatever stands before
        Walk(const RxLocal& l) : L(l), W1(l.N.W + 1), mark(l.N.v.size(), 0) {
            for (u8 k = 0; k < 4; k++)
                id({}, k);
            for (u32 b = 0; b < 256; b++) {
                quiet[b] = 1;
                for (u32 k = 0; k < 4; k++)
                    quiet[b] &= step(k, L.N.cls[b]) < 4;
            }
        }
        u32 id(const std::vector<u32>& v, u8 k) {
            const auto it = ids.find({v, k});
            if (it != ids.end())
                return it->second;
            if (st.size() >= MOST) {
                full = true;
                return 0;
            }
            const u32 i = (u32)st.size();
            ids.emplace(std::make_pair(v, k), i);
            st.push_back(v);
            kind.push_back(k);
            tr.resize(st.size() * W1, NEW);
            return i;
        }
        // from state s over a byte of class c (N.W: the end of the event); ACC: a match ends before that byte
        u32 step(u32 s, u32 c) {
            const RxNfa& N = L.N;
            const bool end = c == N.W;
            const u8 b = end ? 0 : N.rep[c];
            const RxNfa::Kind l = (RxNfa::Kind)kind[s], r = end ? RxNfa::EDGE : N.kind(b);
            next.clear();
            if (!++stamp) {
                std::fill(mark.begin(), mark.end(), 0);
                stamp = 1;
            }
            bool acc = false;
            stack.assign(st[s].begin(), st[s].end());
            stack.push_back(N.start);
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
                case RxNfa::ACC:
                    acc = true;
                    break;
                default:
                    full = true;  // (open() lets no other in)
                }
            }
            std::sort(next.begin(), next.end());
            next.erase(std::unique(next.begin(), next.end()), next.end());
            u32 t = end ? 0 : id(next, (u8)r);
            if (acc)
                t |= ACC;
            if (!full)
                tr[s * W1 + c] = t;
            return t;
        }
        // f(a, b) for every stretch with a match of the tree: one of the expression begins at a to b, if at all. f
        // returns true to end it. 1: it did, 0: no stretch was left, -1: not known
        template <class F> int spans(const u8* p, u64 n, F f) {
            if (full)
                return -1;
            const u8* cls = L.N.cls;
            u32 s = 0;
            u64 a = 0;
            bool acc = false;
            for (u64 i = 0; i < n; i++) {
                if (s < 4) {
                    if (quiet[p[i]]) {
                        while (++i < n && quiet[p[i]]) {
                        }
                        if (i == n) {
                            s = L.N.kind(p[n - 1]);
                            break;
                        }
                        s = L.N.kind(p[i - 1]);
                    }
                    a = i;
                }
                u32 t = tr[s * W1 + cls[p[i]]];
                if (t == NEW) {
                    t = step(s, cls[p[i]]);
                    if (full)
                        return -1;
                }
                if (t & ACC) {
                    acc = true;
                    t &= ~ACC;
                }
                s = t;
                if (s < 4 && acc) {
                    if (f(a, i))
                        return 1;
                    acc = false;
                }
            }
            if (s < 4)
                a = n;
            u32 t = tr[s * W1 + L.N.W];
            if (t == NEW) {
                t = step(s, L.N.W);
                if (full)
                    return -1;
            }
            return (acc || t & ACC) && f(a, n) ? 1 : 0;
        }
    };
};
// The test of whole events for one thread, with the stretches of this segment's automaton. An automaton that is copied
// for another thread (Shared<RxDfa>) copies its test: the copy starts with nothing of its own, since neither the
// states here nor what PCRE2 writes can be shared
struct RxLocalTest {
    struct Once {
        std::once_flag made;
        RxLocal L;
    };
    std::shared_ptr<Regex> r;
    std::shared_ptr<Once> o;
    const u64* C;
    bool lines;
    std::unique_ptr<Regex::Th> t;
    std::unique_ptr<RxLocal::Walk> w;
    bool asked = false;
    // the stretches, with the automaton made at the first event that needs it: most expressions never do
    template <class F> int spans(const u8* p, u64 n, F f) {
        if (!asked) {
            asked = true;
            std::call_once(o->made, [&] { o->L.open(r->prog, C, lines); });
            if (o->L.ok)
                w.reset(new RxLocal::Walk(o->L));
        }
        return w ? w->spans(p, n, f) : -1;
    }
    RxLocalTest(const std::shared_ptr<Regex>& r, const std::shared_ptr<Once>& o, const u64* C, bool lines)
        : r(r), o(o), C(C), lines(lines) {}
    RxLocalTest(const RxLocalTest& x) : r(x.r), o(x.o), C(x.C), lines(x.lines) {}
    bool operator()(const u8* p, u64 n) {
        if (!t)
            t.reset(new Regex::Th(*r));
        return r->test(p, n, *t, switches().rx_local ? this : nullptr);
    }
    // as Regex::tests (C: the numbers of the segment's bytes)
    static std::function<std::function<bool(const u8*, u64)>()> tests(const std::shared_ptr<Regex>& r, const u64* C,
                                                                    bool lines) {
        const auto o = std::make_shared<Once>();
        return [r, o, C, lines] { return RxLocalTest(r, o, C, lines); };
    }
};
}  // namespace ilogs_search
