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
    struct Way {
        std::vector<Piece> v;
        u32 len = 0;
        bool top = false;  // only at the start of the event (^)
    };
    struct alignas(64) Lut {
        u8 t[256];
    };
    std::vector<Way> w;
    std::vector<Lut> luts;
    u64 before = 0, behind = 0;
    Lut all;
    bool on = false, narrow = false;  // all: the bytes that a match can have; narrow: not nearly every one, so that a
                                      // match around a place can not go far
    static void bytes(const RxTree& T, int n, BSet& o) {
        const auto& x = T.t[n];
        if (x.k == RxTree::SET)
            o = o | x.s;
        if (x.k != RxTree::BEHIND && x.k != RxTree::AHEAD)
            for (int c : x.v)
                bytes(T, c, o);
    }
    // of the expression itself: T also keeps those that were rewritten
    static u64 nodes(const RxTree& T, int n) {
        u64 c = 1;
        for (int x : T.t[n].v)
            c += nodes(T, x);
        return c;
    }
    static std::shared_ptr<RxScan> of(const RxTree& T, const u64* C, u64 lookbehind) {
        auto r = std::make_shared<RxScan>();
        r->open(T, C, lookbehind);
        return r->on ? r : nullptr;
    }
    void open(const RxTree& T, const u64* C, u64 lookbehind) {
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
            bytes(T, T.root, b);
            b = b & T.P;
            narrow = f(b) < .8 * tot;
            for (int i = 0; i < 256; i++)
                all.t[i] = b.has((u8)i);
        }
        for (auto& ch : alts) {
            Way best;
            double p = 2;
            u64 far = 0;
            for (auto& r : ch.r) {
                u64 at = r.before;
                BSet edge;
                edge.add(0xFF);
                const bool top = !at && !r.s.empty() && r.s[0] == edge;
                while (!r.s.empty() && r.s[0].has(0xFF))
                    r.s.erase(r.s.begin());
                while (!r.s.empty() && r.s.back().has(0xFF))
                    r.s.pop_back();
                if ((at > 512 && !narrow) || r.s.empty())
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
                if (!y.v.empty() && q < p) {
                    p = q;
                    best = std::move(y);
                    far = at;
                }
            }
            if (best.v.empty())
                return;
            std::sort(best.v.begin(), best.v.end(), [](const Piece& a, const Piece& b) { return a.p < b.p; });
            sum += p;
            before = std::max(before, far);
            w.push_back(std::move(best));
        }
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
    u64 starts(const Way& y, const Text& t) const {
        u64 r = ~0ULL;
        for (auto& x : y.v) {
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
    struct Seen {
        double t[2] = {0, 0}, b[2] = {0, 0};
        u32 calls = 0;
        bool warm = false, never = false;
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
        bool alone(RxDfa& D, const u8* p, u64 a, u64 e, u64 n, u64 z) {
            const u64 x = __rdtsc();
            const bool r = D.run(p, a, e, n, z);
            add(0, __rdtsc() - x, e - a);
            return r;
        }
        int pick(u64 n) {
            if (switches().scan)
                return 1;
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
    bool run(RxDfa& D, const u8* p, u64 a, u64 e, u64 n, u64 z, Seen& s) const {
#ifdef __AVX512VBMI__
        if (!on)
            s.never = true;
        else {
            const int w = s.pick(e - a);
            if (!w)
                return s.alone(D, p, a, e, n, z);
            const u64 t = __rdtsc();
            const bool r = scan(D, p, a, e, n, z);
            s.add(1, __rdtsc() - t, e - a);
            return r;
        }
#endif
        return D.run(p, a, e, n, z);
    }
    // as RxDfa::find(p, a, e, n): where the first match in [a, e) to end does, or ~0
    u64 find(RxDfa& D, const u8* p, u64 a, u64 e, u64 n, Seen& s) const {
        if (s.never || e - a <= 64)
            return D.find(p, a, e, n);
        const int w = s.more() ? s.pick(e - a) : 0;
        u64 r = ~0ULL;
        const u64 t = __rdtsc();
#ifdef __AVX512VBMI__
        if (w)
            around(p, a, e, n, e, [&, read = (u64)0](u64 b, u64 f, u64& next) mutable {
                r = D.find(p, b > a + behind ? b - behind : a, f, n, e);
                next = read_to(D, b, f, e - a, read);
                if (r != ~0ULL && f < r)
                    r = std::min(r, D.find(p, f, r, n));  // one that begins later can end earlier
                return r != ~0ULL;
            });
        else
#endif
            r = D.find(p, a, e, n);
        s.add(w, __rdtsc() - t, std::min(r, e) - a);
        return r;
    }
#ifdef __AVX512VBMI__
    bool scan(RxDfa& D, const u8* p, u64 a, u64 e, u64 n, u64 z) const {
        z = std::max(z, e);
        u64 read = 0;
        return around(p, a, e, n, z, [&](u64 b, u64 f, u64& next) {
            D.far = f;
            if (D.run(p, b > behind ? b - behind : 0, f, n, z))
                return true;
            next = read_to(D, b, f, z - a, read);
            return false;
        });
    }
    // Where the next run of the automaton begins after one over [b, f) without a match. The run goes on behind f while
    // a match can still be open, and in a run of the bytes that the expression looks for one always is: if the next one
    // began at f, a long event would take the square of its length. Nothing is lost, as the automaton is not tied to
    // where it began: it adds a new start before every byte (RxDfa::step), so it has also followed all matches that
    // begin in what it read. It stopped at D.far either because none of them was open there, or because no match may
    // end behind that place. One that reads backwards adds no starts: there f counts
    static u64 read_to(const RxDfa& D, u64 b, u64 f, u64 len, u64& read) {
        const u64 next = D.N.back ? f : std::max(f, D.far);
        read += std::max(f, D.far) - b;
        if (switches().scan && read > 2 * len + 4096)
            throw std::runtime_error("regular expression: the scan reads bytes again and again");  // tests
        return next;
    }
    // at(b, f, next): the stretches of [a, e) where a match can begin that ends before z >= e, until one returns true.
    // next: no match begins before it
    template <class F> bool around(const u8* p, u64 a, u64 e, u64 n, u64 z, F at) const {
        const u64 last = before >= RXINF ? z : std::min(n, e + before);
        u64 from = a;  // from: no match begins before it
        for (u64 i = a; i < last; i += 64) {
            const Text t = text(p, i, n);
            u64 m = 0;
            for (auto& y : w)
                if (!y.top)
                    m |= starts(y, t);
                else if (!i)
                    m |= starts(y, t) & 1;
            for (; m; m &= m - 1) {
                const u64 h = i + __builtin_ctzll(m);
                if (h >= last)
                    return false;
                const u64 lo = std::max(from, h > before ? h - before : 0);
                u64 b = h;
                if (!narrow)
                    b = std::min(h, lo);
                else
                    while (b > lo && all.t[p[b - 1]])
                        b--;
                if (b < from)
                    b = from;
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
        }
        return false;
    }
#endif
};
}  // namespace ilogs_search
