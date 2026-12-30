// Pieces of an expression with any bytes between them (A.*B) in one event, reading as few bytes as possible (included
// by query.hpp after rx.hpp). On this many threads the text comes from memory hardly faster than 0.25 ns per byte, so
// what counts is where to stop: when it is known that the event holds the last piece (its rows are all known,
// rxset.hpp), the first place of the pieces before it is enough, as long as the last piece does not also occur before
// that; the same from the other end.
#pragma once
#include "core/switches.hpp"
#include <atomic>
#include "core/types.hpp"
#include "query/regex/automata.hpp"
namespace ilogs_search {
// a piece in which every place has one set of bytes, perhaps between \b, \B or the ends of the event: the three rarest
// places are compared 64 starts at a time
struct RxLit {
    u32 n = 0;
    u32 o[3];
    u8 c[3], m[3];
    bool rest = false;
    char pre = 0, post = 0;
    std::vector<BSet> s;
    bool open(const RxTree& T, int root, const u64* C) {
        const auto& x = T.t[root];
        s.clear();
        n = 0;
        if (x.k == RxTree::SET)
            s.push_back(x.s);
        else if (x.k == RxTree::CAT) {
            for (size_t i = 0; i < x.v.size(); i++) {
                const auto& y = T.t[x.v[i]];
                if (y.k == RxTree::AT && !T.nl && x.v.size() > 1 &&
                    (y.at == 'b' || y.at == 'B' || y.at == (i ? 'Z' : 'A')) && (!i || i + 1 == x.v.size())) {
                    (i ? post : pre) = y.at;
                    continue;
                }
                if (y.k != RxTree::SET)
                    return false;
                s.push_back(y.s);
            }
        }
        if (s.empty() || s.size() > 64)
            return false;
        struct Pl {
            double f;
            u32 i;
            u8 c, m;
        };
        std::vector<Pl> v;
        double all = 0;
        const auto each = [](const BSet& b, auto f) {
            for (int i = 0; i < 4; i++)
                for (u64 x = b.w[i]; x; x &= x - 1)
                    f((u8)(64 * i + __builtin_ctzll(x)));
        };
        each(T.P, [&](u8 b) { all += C[b + 1] - C[b]; });
        for (u32 i = 0; i < s.size(); i++) {
            s[i] = s[i] & T.P;
            u8 a = 255, r = 0;
            double f = 0;
            int in = 0;
            each(s[i], [&](u8 b) {
                a &= b;
                r |= b;
                f += C[b + 1] - C[b];
            });
            const u8 k = (u8) ~(a ^ r);
            if (k == 255)
                in = 1;
            else if (s[i].count() <= 16)
                each(T.P, [&](u8 b) { in += (b & k) == a; });
            if (in && in == s[i].count())
                v.push_back({f / all, i, a, k});
        }  // sets that a mask can tell
        if (v.empty())
            return false;
        std::sort(v.begin(), v.end(), [](const Pl& a, const Pl& b) { return a.f < b.f; });
        double p = 1;
        for (int k = 0; k < 3; k++) {
            const Pl& y = v[std::min<size_t>(k, v.size() - 1)];
            if (k < (int)v.size())
                p *= y.f;
            o[k] = y.i;
            c[k] = y.c;
            m[k] = y.m;
        }
        rest = s.size() > 3 || v.size() < s.size();
        if (p > 2e-3 && rest)
            return false;
        if (pre || post)
            rest = true;
        n = (u32)s.size();
        return true;
    }
    static bool edge(char a, const u8* p, u64 i, u64 len) {
        static const BSet W = word_set();
        if (!a)
            return true;
        if (a == 'A')
            return !i;
        if (a == 'Z')
            return i == len;
        return ((i && W.has(p[i - 1])) != (i < len && W.has(p[i]))) == (a == 'b');
    }
    bool good(const u8* p, u64 i, u64 len) const {
        if (!rest)
            return true;
        if (!edge(pre, p, i, len) || !edge(post, p, i + n, len))
            return false;
        for (u32 k = 0; k < n; k++)
            if (!s[k].has(p[i + k]))
                return false;
        return true;
    }
    __mmask64 near(const u8* p, __mmask64 in) const {
        const auto f = [&](int k) {
            return _mm512_and_si512(
                _mm512_xor_si512(_mm512_maskz_loadu_epi8(in, p + o[k]), _mm512_set1_epi8((char)c[k])),
                _mm512_set1_epi8((char)m[k]));
        };
        return _mm512_mask_testn_epi8_mask(in, _mm512_or_si512(_mm512_or_si512(f(0), f(1)), f(2)),
                                           _mm512_set1_epi8(-1));
    }
    // the first / last start of a match inside [a, e), or ~0. The text comes from memory: it is asked for this far
    // ahead
    static constexpr u64 FAR = 1024;
    u64 first(const u8* p, u64 a, u64 e, u64 len) const {
        if (e < a + n)
            return ~0ULL;
        const u64 z = e - n + 1;
        for (u64 i = a; i < z; i += 64) {
            const u64 l = z - i;
            if (l > FAR)
                __builtin_prefetch(p + i + FAR);
            for (u64 k = near(p + i, l >= 64 ? ~0ULL : (1ULL << l) - 1); k; k &= k - 1)
                if (good(p, i + __builtin_ctzll(k), len))
                    return i + __builtin_ctzll(k);
        }
        return ~0ULL;
    }
    u64 last(const u8* p, u64 a, u64 e, u64 len) const {
        if (e < a + n)
            return ~0ULL;
        for (u64 z = e - n + 1; z > a;) {
            const u64 l = std::min<u64>(64, z - a);
            z -= l;
            if (z > a + FAR)
                __builtin_prefetch(p + z - FAR);
            for (u64 k = near(p + z, l >= 64 ? ~0ULL : (1ULL << l) - 1); k;) {
                const int b = 63 - __builtin_clzll(k);
                if (good(p, z + b, len))
                    return z + b;
                k ^= 1ULL << b;
            }
        }
        return ~0ULL;
    }
};
// one per thread. Four ways to read an event: from the start or from the end, and with few or all bytes read to show
// that a piece is not on the wrong side. Which one reads the fewest depends on where the pieces are: all are tried on
// some events
struct RxWalk {
    struct Tally {  // per way, then forward and backward of the rounds (texts.hpp), which count bytes asked for
        std::atomic<u64> bytes[6] = {}, n[6] = {};
    };  // of all threads
    typedef RxGate::Spans Spans;
    struct Piece {
        std::shared_ptr<RxLit> lit;
        std::shared_ptr<RxScan> scan;
        RxScan::Seen seen;
        std::unique_ptr<RxDfa> dfa;
        u64 gap = 0, most = 0;
    };
    std::vector<Piece> v;
    std::vector<Spans> at;
    u32 sure = 0;
    bool turn = true;
    u64 cost = 0;
    Spans read;
    std::shared_ptr<Tally> tally;
    static constexpr u32 AHEAD = 8;
    struct Next {
        const u8* p = nullptr;
        u64 len = 0;
        u32 y = 0;
        bool one = false;
        u64 to = 0;
        Spans at;
    } next[AHEAD];  // most: bytes of its longest match; sure: pieces that every event asked about holds; turn: can go
                    // backward
    void add(const RxTree& T, const RxNfa& N, u64 gap, const std::shared_ptr<RxLit>& lit,
             const std::shared_ptr<RxScan>& scan) {
        Piece x;
        x.gap = gap;
        x.most = T.longest(T.root);
        x.lit = lit;
        x.scan = scan;
        turn &= (bool)lit;
        x.dfa.reset(new RxDfa(N));
        if (v.empty() && gap)
            turn = false;
        v.push_back(std::move(x));
        at.resize(v.size());
    }
    int way = 0;
    u32 left = 0, seen = 0;
    u64 pre = 768;
    bool open = false;  // left: the same way for so many more events; open: they count
    void choose() {     // before each event
        if (left) {
            left--;
            return;
        }
        if (open) {
            tally->bytes[way].fetch_add(cost, std::memory_order_relaxed);
            tally->n[way].fetch_add(seen, std::memory_order_relaxed);
        }
        cost = seen = 0;
        left = 7;
        if (v.size() < 2)
            return;
        const bool A = sure >> (v.size() - 1) & 1, B = turn && sure & 1;
        double best = 1e300;
        u64 few = ~0ULL;
        int w = 0;
        const int force = switches().rx_way;
        if (force) {
            way = turn || force < 3 ? force - 1 : 1;
            return;
        }  // tests: 1 to 4: always this way
        for (int i = 0; i < 4; i++) {
            if (i >= 2 ? !turn : false)
                continue;
            if (i & 1 && !(i >= 2 ? B : A))
                continue;
            const u64 n = tally->n[i].load(std::memory_order_relaxed);
            if (n < 256) {
                if (n < few) {
                    few = n;
                    w = i;
                }
                continue;
            }
            const double c = (double)tally->bytes[i].load(std::memory_order_relaxed) / n;
            if (few == ~0ULL && c < best) {
                best = c;
                w = i;
            }
        }
        way = w;
        open = few != ~0ULL;
        if (!open) {
            left = 255;
            pre = (u64)std::max(256.0, std::min(4096.0, best * .4));
        }
    }
    bool back() const { return way >= 2; }
    // Texts on a disk are looked at in rounds (texts.hpp). For long ones the bytes that are asked for decide between
    // the two directions; both are tried on some events, but not on those longer than `most`, where a wrong guess is
    // dear
    bool from_end(u64 len, u64 most) {
        if (switches().rx_way)
            return turn && switches().rx_way > 2;
        if (!turn || v.size() < 2)
            return false;
        const u64 a = tally->n[4].load(std::memory_order_relaxed), b = tally->n[5].load(std::memory_order_relaxed);
        if (a < 256 || b < 256)
            return len <= most && ++tried & 1;
        return tally->bytes[5].load(std::memory_order_relaxed) / b <
               tally->bytes[4].load(std::memory_order_relaxed) / a;
    }
    u32 tried = 0;
    void took(bool back, u64 bytes) {
        tally->bytes[4 + back].fetch_add(bytes, std::memory_order_relaxed);
        tally->n[4 + back].fetch_add(1, std::memory_order_relaxed);
    }
    // an event of one part, which is there
    bool short_text(u64 d, const u8* p, u64 len) {
        const int was = way;
        way = 0;
        const bool yes = pair() ? one(p, len) : forward(d, p, len, [&](u32 y) -> const Spans& {
            at[y].assign(1, {0, len});
            return at[y];
        });
        way = was;
        return yes;
    }
    // of event d
    u64 end(Piece& x, u64 d, const u8* p, u64 a, u64 e, u64 len) {
        x.seen.of(d);
        if (!x.lit)
            return x.scan ? x.scan->find(*x.dfa, p, a, e, len, x.seen) : x.dfa->find(p, a, e, len);
        const u64 r = x.lit->first(p, a, e, len);
        return r == ~0ULL ? r : r + x.lit->n;
    }
    u64 unread(const Spans& S, u64 a, u64 e) const {
        u64 t = 0;
        for (auto& x : S) {
            const u64 b = std::max(a, x.first), z = std::min(e, x.second);
            if (b >= z)
                continue;
            t += z - b;
            for (auto& y : read) {
                const u64 c = std::max(b, y.first), d = std::min(z, y.second);
                if (c < d)
                    t -= d - c;
            }
        }
        return t;
    }
    // two plain pieces in an event of one part: the same as forward() and backward(), without lists of spans
    bool pair() const { return v.size() == 2 && v[0].lit && v[1].lit; }
    bool one(const u8* p, u64 len) {
        const RxLit &a = *v[0].lit, &b = *v[1].lit;
        const u64 gap = v[1].gap;
        seen++;
        if (way < 2) {
            u64 x = v[0].gap <= len ? a.first(p, v[0].gap, len, len) : ~0ULL;
            if (x == ~0ULL) {
                cost += len;
                return false;
            }
            x += a.n + gap;
            cost += x;
            if (x + b.n > len)
                return false;
            if (sure & 2 && b.first(p, 0, x + b.n - 1, len) == ~0ULL)
                return true;
            const u64 y = b.first(p, x, len, len);
            cost += (y == ~0ULL ? len : y) - x;
            return y != ~0ULL;
        }
        const u64 y = b.last(p, 0, len, len);
        if (y == ~0ULL) {
            cost += len;
            return false;
        }
        cost += len - y;
        if (y < a.n + gap)
            return false;
        const u64 x = y - gap;
        if (sure & 1 && a.first(p, x - a.n + 1, len, len) == ~0ULL)
            return true;
        const u64 z = a.last(p, 0, x, len);
        cost += x - (z == ~0ULL ? 0 : z);
        return z != ~0ULL;
    }
    // where(i): the spans of piece i
    template <class W> bool forward(u64 d, const u8* p, u64 len, W where) {
        u64 q = 0;
        read.clear();
        const u32 K = (u32)v.size();
        u64& c = cost;
        seen++;
        for (u32 y = 0; y < K; y++) {
            Piece& x = v[y];
            q += x.gap;
            if (q > len)
                return false;
            const Spans& S = where(y);
            if (S.empty())
                return false;
            if (y && y == K - 1 && sure >> y & 1 && x.most <= OVER) {
                const u64 z = std::min(len, q + x.most - (x.lit ? 1 : 0)), u = unread(S, 0, z);
                if (u <= (way & 1 ? ~0ULL : 1024)) {
                    c += u;
                    bool seen = false;
                    for (auto& s : S)
                        if (s.first < z && end(x, d, p, s.first, std::min(s.second, z), len) != ~0ULL) {
                            seen = true;
                            break;
                        }
                    if (!seen)
                        return true;
                }
            }
            u64 r = ~0ULL;
            for (auto& s : S) {
                if (s.second <= q)
                    continue;
                const u64 a = std::max(s.first, q);
                r = end(x, d, p, a, s.second, len);
                const u64 z = r == ~0ULL ? s.second : r;
                c += z - a;
                read.push_back({a, z});
                if (r != ~0ULL)
                    break;
            }
            if (r == ~0ULL)
                return false;
            q = r;
        }
        return true;
    }
    template <class W> bool backward(const u8* p, u64 len, W where) {
        u64 q = len;
        read.clear();
        u64& c = cost;
        seen++;  // the pieces before end at q or earlier
        for (u32 y = (u32)v.size(); y-- > 0;) {
            const RxLit& x = *v[y].lit;
            const Spans& S = where(y);
            if (S.empty())
                return false;
            if (!y && sure & 1) {
                const u64 a = q >= x.n ? q - x.n + 1 : 0, u = unread(S, a, len);
                if (u <= (way & 1 ? ~0ULL : 1024)) {
                    c += u;
                    bool seen = false;
                    for (auto& s : S)
                        if (s.second > a && x.first(p, std::max(s.first, a), s.second, len) != ~0ULL) {
                            seen = true;
                            break;
                        }
                    if (!seen)
                        return true;
                }
            }
            u64 r = ~0ULL;
            for (size_t j = S.size(); j-- > 0;) {
                if (S[j].first >= q)
                    continue;
                const u64 e = std::min(S[j].second, q);
                r = x.last(p, S[j].first, e, len);
                const u64 a = r == ~0ULL ? S[j].first : r;
                c += e - a;
                read.push_back({a, e});
                if (r != ~0ULL)
                    break;
            }
            if (r == ~0ULL || r < v[y].gap)
                return false;
            q = r - v[y].gap;
        }
        return true;
    }
};
}  // namespace ilogs_search
