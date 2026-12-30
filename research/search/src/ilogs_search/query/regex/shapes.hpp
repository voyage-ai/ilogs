// An expression on the shapes of words (shapes.hpp; included by query.hpp after rx.hpp): which shapes make every event
// with them match, and with which an event can match.
#pragma once
#include "index/shapes.hpp"
#include "query/regex/automata.hpp"
namespace ilogs_search {
struct RxShapes {
    enum : u32 { YES = 0, DEAD = 1 };
    static constexpr size_t MOST = 4096, WAYS = 20000;
    const RxNfa& N;
    RxDfa D;  // states of the expression on bytes: the places it has reached and the kind of the byte before. YES: a
              // match has ended, DEAD: none has begun, and none may begin any more
    struct St {
        std::vector<u32> k;
        u8 ctx;
    };
    std::vector<St> st;
    std::map<std::pair<std::vector<u32>, u8>, u32> ids;
    std::vector<u32> tr[2];  // tr: [may a match begin here]
    typedef std::vector<u32> Set;
    std::vector<Set> sets;
    std::map<Set, u32> sid;
    std::vector<std::array<int, 256>> to[2];
    std::vector<u32> cls[256];  // sets of states; cls: classes of the bytes that a byte of a shape stands for
    Shapes::Ids sure, may;
    static constexpr u8 LINK = 7,
                        APART = 8;  // more kinds of bytes that are not in a word: those that can join words; the others
                                    // without %. CUT: all of them. 10 to 15: one class of Shape::cl
    static BSet set(u8 t) {
        BSet b;
        if (t & 128) {
            b.add(t & 127);
            return b;
        }
        for (int c = 0; c < 256; c++) {
            const int x = Shape::cl((u8)c);
            bool in = false;
            switch (t) {
            case 'D':
                in = x == 1;
                break;
            case 'x':
                in = x == 2;
                break;
            case 'H':
                in = x == 1 || x == 2;
                break;
            case 'l':
            case 'm':
                in = x == 2 || x == 3;
                break;
            case 'X':
                in = x == 4;
                break;
            case 'I':
                in = x == 1 || x == 4;
                break;
            case 'U':
            case 'V':
                in = x == 4 || x == 5;
                break;
            case '_':
                in = x == 6;
                break;
            case 'W':
                in = x;
                break;
            default:
                in = t >= 10 && t < 16 ? x == t - 9 : (u8)c == t;
            }
            if (in)
                b.add((u8)c);
        }
        return b;
    }
    RxShapes(const RxNfa& N) : N(N), D(N) {
        st.resize(2);
        for (int t = 0; t < 256; t++) {
            BSet b;
            if (t == Shape::OTHER || t == LINK || t == APART || t == Shape::CUT) {
                for (int c = 0; c < 256; c++)
                    if (!Shape::cl((u8)c) && (t == Shape::OTHER ? !Shape::before((u8)c)
                                              : t == LINK       ? Shape::joins((u8)c)
                                              : t == APART      ? !Shape::joins((u8)c) && c != '%'
                                                                : true))
                        b.add((u8)c);
            } else
                b = set((u8)t);
            for (u32 c = 1; c < N.W; c++)
                for (u32 i = N.byte_of[c]; i < N.byte_of[c + 1]; i++)
                    if (b.has(N.bytes[i])) {
                        cls[t].push_back(c);
                        break;
                    }
        }
    }
    u32 state(const std::vector<u32>& k, u8 ctx) {
        auto it = ids.emplace(std::make_pair(k, ctx), (u32)st.size());
        if (it.second) {
            if (st.size() > MOST)
                throw std::length_error("shapes");
            st.push_back({k, ctx});
        }
        return it.first->second;
    }
    u32 byte(u32 s, u32 c, bool begin) {
        if (s < 2)
            return s;
        auto& t = tr[begin];
        const size_t i = (size_t)s * (N.W + 1) + c;
        if (i >= t.size())
            t.resize((st.size() + 64) * (N.W + 1), ~0u);
        if (t[i] != ~0u)
            return t[i];
        const St x = st[s];
        u32 r;
        if (D.move(x.k.data(), (u32)x.k.size(), x.ctx, c, begin))
            r = YES;
        else if (c == N.W || (!begin && D.next.empty()))
            r = DEAD;
        else {
            const std::vector<u32> k = D.next;
            r = state(k, D.ctx(N.kind(N.rep[c])));
        }
        tr[begin][i] = r;
        return r;
    }
    u32 id(Set& s) {
        std::sort(s.begin(), s.end());
        s.erase(std::unique(s.begin(), s.end()), s.end());
        auto it = sid.emplace(s, (u32)sets.size());
        if (it.second) {
            if (sets.size() > 16 * MOST || s.size() > 256)
                throw std::length_error("shapes");
            sets.push_back(s);
            for (auto& t : to) {
                t.emplace_back();
                t.back().fill(-1);
            }
        }
        return it.first->second;
    }
    u32 step(u32 a, u8 t, bool begin) {
        const int x = to[begin][a][t];
        if (x >= 0)
            return x;
        Set o;
        for (u32 s : Set(sets[a])) {
            if (s < 2)
                o.push_back(s);
            else
                for (u32 c : cls[t])
                    o.push_back(byte(s, c, begin));
        }
        if (o.empty())
            o.push_back(DEAD);
        const u32 r = id(o);
        to[begin][a][t] = (int)r;
        return r;
    }
    u32 more(u32 a, u8 t, bool begin) {
        Set all = sets[a];
        std::set<u32> seen{a};
        for (u32 b = step(a, t, begin); seen.insert(b).second; b = step(b, t, begin))
            all.insert(all.end(), sets[b].begin(), sets[b].end());
        return id(all);
    }  // after any number of bytes
    u32 run(u32 a, u8 t, u32 n, bool begin) {
        for (u32 i = 0; i < n; i++) {
            const u32 b = step(a, t, begin);
            if (b == a)
                return a;
            a = b;
        }
        return n < Shape::LONG ? a : more(a, t, begin);
    }  // LONG: or more
    // words of which more is known than the bytes that may be in them: which must be (H: both digits and letters), and
    // the longest runs (W). The states go through the word with how long the current runs are; of two that differ only
    // in that, the one with the shorter runs can do all that the other can
    struct Way {
        u32 s;
        u8 d, h, u, us, has;
        bool operator<(const Way& o) const { return key() < o.key(); }
        u64 key() const { return (u64)s << 48 | (u64)us << 40 | (u64)has << 32 | (u32)u << 16 | (u32)d << 8 | h; }
        bool operator==(const Way& o) const { return key() == o.key(); }
    };
    struct Word {
        u8 in, need;
        u32 d, h, u, us;
    };
    struct Walk {
        std::vector<Way> w;
        std::vector<u32> at;
        u32 beyond = ~0u;  // after LONG bytes or more, once known
        bool still = false;
        size_t work = 0;
    };
    // rough: of words with limits (W) only the classes and the longest run of digits and a-f are looked at, so that
    // most of them are the same; limit: steps for one kind of word, after which it is a "perhaps"
    bool rough = false;
    size_t limit = ~0ULL;
    std::unordered_map<u64, Walk>
        walks;  // in, need: bits of the classes; has: those seen; at: the states after so many bytes
    static Word word(u8 t, u8 l1, u8 l2) {
        const u32 no = ~0u;
        switch (t) {
        case 'H':
            return {6, 6, no, no, no, 9};
        case 'I':
            return {18, 18, no, no, no, 9};
        case 'l':
            return {12, 8, no, no, no, 9};
        case 'U':
            return {48, 32, no, no, no, 9};
        }
        if (l1 == Shape::ANY)
            return {126, 0, no, no, no, 9};
        Word w{126, 0, Shape::TOP[0][l1 >> 3], Shape::TOP[1][l1 & 7], Shape::TOP[2][l2 >> 3], (u32)(l2 >> 1 & 3)};
        if (w.us == 2)
            w.us = 9;
        if (!w.d)
            w.in &= ~2;
        else
            w.need |= 2;
        if (!w.u)
            w.in &= ~48;
        else
            w.need |= 1;
        if (!(l2 & 1))
            w.in &= ~12;
        else
            w.need |= 128;
        if (!w.us)
            w.in &= ~64;
        else
            w.need |= 64;
        return w;
    }  // need: 1: a capital, 128: a small letter
    double end = 1e300;  // no longer than until then: std::length_error
    size_t ways = 0;     // since the clock was read
    void roughly(bool yes) {
        rough = yes;
        limit = yes ? WAYS : ~0ULL;
    }
    u32 through(u32 a, u8 t, u32 n, u8 l1, u8 l2, bool begin) {
        Word R = word(t, l1, l2);
        u32 key = (u32)t << 24 | (u32)l1 << 16 | (u32)l2 << 8;
        if (rough && t == 'W') {
            R.d = R.u = R.us = ~0u;
            R.need = 0;
            key = (u32)t << 24 | (u32)R.in << 16 | (l1 == Shape::ANY ? 7u : l1 & 7u) << 8;
        }
        Walk& W = walks[(u64)a << 32 | key | (u32)begin];
        if (W.at.empty()) {
            for (u32 s : sets[a])
                W.w.push_back({s, 0, 0, 0, 0, 0});
            W.at.push_back(a);
        }
        const u32 most = Shape::LONG + 64;
        const auto one = [&] {
            if (W.still)
                return;
            // a single word can have thousands of ways, which took seconds
            if ((ways += W.w.size()) > 1024) {
                ways = 0;
                if (now() > end)
                    throw std::length_error("time");
            }
            if ((W.work += W.w.size()) > limit) {
                W.still = true;
                Set y{YES, DEAD};
                W.at.assign(1, id(y));
                return;
            }
            std::vector<Way> o;
            for (const Way& w : W.w)
                for (int c = 1; c < 7; c++) {
                    if (!(R.in >> c & 1))
                        continue;
                    Way y = w;
                    y.d = c == 1 ? w.d + 1 : 0;
                    y.h = c < 3 ? w.h + 1 : 0;
                    y.u = c == 4 || c == 5 ? w.u + 1 : 0;
                    y.us += c == 6;
                    if (y.d > R.d || y.h > R.h || y.u > R.u || y.us > R.us)
                        continue;
                    if (R.d > 100)
                        y.d = 0;
                    if (R.h > 100)
                        y.h = 0;
                    if (R.u > 100)
                        y.u = 0;
                    if (R.us > 2)
                        y.us = 0;
                    y.has |= (1 << c | (c == 4 || c == 5 ? 1 : 0));
                    if (c == 2 || c == 3)
                        y.has |= 128;
                    y.has &= R.need;
                    if (w.s < 2) {
                        y.d = y.h = y.u = 0;
                        o.push_back(y);
                        continue;
                    }
                    for (u32 k : cls[9 + c]) {
                        y.s = byte(w.s, k, begin);
                        Way z = y;
                        if (z.s < 2)
                            z.d = z.h = z.u = 0;
                        o.push_back(z);
                    }
                }
            std::sort(o.begin(), o.end());
            o.erase(std::unique(o.begin(), o.end()), o.end());
            size_t k = 0;
            for (size_t i = 0, g = 0; i < o.size(); i++) {
                if (k && o[k - 1].key() >> 32 != o[i].key() >> 32)
                    g = k;
                bool less = false;
                for (size_t j = g; j < k && !less; j++)
                    less = o[j].d <= o[i].d && o[j].h <= o[i].h && o[j].u <= o[i].u;
                if (!less)
                    o[k++] = o[i];
            }
            o.resize(k);
            if (o.size() > MOST)
                throw std::length_error("shapes");
            W.still = o == W.w;
            W.w.swap(o);
            Set r;
            for (const Way& w : W.w)
                if ((w.has & R.need) == R.need)
                    r.push_back(w.s);
            if (r.empty())
                r.push_back(DEAD);
            W.at.push_back(id(r));
        };
        if (n >= 128) {
            const u32 lo = Shape::ABOUT[n - 128], hi = Shape::ABOUT[n - 127];
            if (lo == Shape::LONG)
                n = lo;
            else {
                while (W.at.size() < hi && !W.still)
                    one();
                Set y;
                for (u32 i = lo; i < hi; i++) {
                    const Set& z = sets[W.at[std::min<size_t>(i, W.at.size() - 1)]];
                    y.insert(y.end(), z.begin(), z.end());
                }
                return id(y);
            }
        }
        if (n < Shape::LONG) {
            while (W.at.size() <= n && !W.still)
                one();
            return W.at[std::min<size_t>(n, W.at.size() - 1)];
        }
        while (W.at.size() <= most && !W.still)
            one();
        if (!W.still) {
            if (W.beyond != ~0u)
                return W.beyond;
            Set y;
            for (u32 i = Shape::LONG; i < W.at.size(); i++)
                y.insert(y.end(), sets[W.at[i]].begin(), sets[W.at[i]].end());
            // W.at has only those that have seen all kinds of bytes that must be there (need). The others go on, too:
            // 300 digits and then the first letter
            Set all;
            for (const Way& w : W.w)
                all.push_back(w.s);
            const Set& z = sets[more(id(all), 'W', begin)];
            y.insert(y.end(), z.begin(), z.end());
            return W.beyond = id(y);
        }
        Set y;
        for (u32 i = std::min<u32>(n, W.at.size() - 1); i < W.at.size(); i++)
            y.insert(y.end(), sets[W.at[i]].begin(), sets[W.at[i]].end());
        return id(y);
    }
    bool dead(u32 a) const { return sets[a].size() == 1 && sets[a][0] == DEAD; }
    bool yes(u32 a) const { return sets[a].size() == 1 && sets[a][0] == YES; }
    // after the last word: 0: no match because of these words, 1: perhaps, 2: a match
    std::vector<signed char> ends;
    int last(u32 a, u8 t, bool begin) {
        const size_t i = (size_t)a * 16 + t * 2 + begin;
        if (i >= ends.size())
            ends.resize(2 * i + 1024, -1);
        if (ends[i] >= 0)
            return ends[i];
        const int r = last_of(a, t, begin);
        return ends[i] = (signed char)r;
    }
    int last_of(u32 a, u8 t, bool begin) {
        bool all = true, any = false;
        const auto see = [&](u32 s) {
            all &= s == YES;
            any |= s != DEAD && (s == YES || !st[s].k.empty());
        };
        for (u32 s : Set(sets[a])) {
            if (s < 2) {
                see(s);
                continue;
            }
            if (t == Shape::MORE) {
                for (u32 c : cls['W'])
                    see(byte(s, c, false));
                continue;
            }
            if (t == Shape::PERCENT) {
                for (u32 c : cls['%'])
                    see(byte(s, c, false));
                continue;
            }
            see(byte(s, N.W, false));
            if (t == Shape::CUT) {
                for (u32 c : cls[APART])
                    see(byte(s, c, false));
                for (u32 c : cls['%'])
                    see(byte(s, c, false));
                for (u32 c : cls[LINK])
                    see(byte(s, c, begin));
                continue;
            }
            for (u32 c : cls[APART])
                see(byte(s, c, false));
            for (u32 c : cls[LINK]) {
                const u32 x = byte(s, c, false);
                if (x < 2) {
                    see(x);
                    continue;
                }
                see(byte(x, N.W, false));
                for (u32 e : cls[Shape::CUT])
                    see(byte(x, e, false));
            }
        }
        return all ? 2 : any;
    }
    // what the bytes before a word can have begun, by the first byte of a shape. false: a match can be without a word
    u32 first[256];
    bool start() {
        Set open{state({}, D.ctx(RxNfa::EDGE)), state({}, D.ctx(RxNfa::NL)), state({}, D.ctx(RxNfa::WORD)),
                 state({}, D.ctx(RxNfa::OTHER))};
        const u32 edge = open[0], mid = open[3];
        for (u32 s : open)  // at the end, right behind a word or in an event without a byte: \b$, ^\w*$
            if (byte(s, N.W, true) == YES)
                return false;
        std::fill(first, first + 256, ~0u);
        u32 a = id(open);
        while (true) {
            const u32 b = step(a, Shape::CUT, true);
            for (u32 s : sets[b])
                if (s == YES || byte(s, N.W, true) == YES)
                    return false;
            Set y = sets[a];
            y.insert(y.end(), sets[b].begin(), sets[b].end());
            const u32 e = id(y);
            if (e == a)
                break;
            a = e;
        }
        Set y{mid};
        first[Shape::MID] = id(y);
        for (int p = 0; p < 256; p++)
            if (p == Shape::OTHER || (Shape::before((u8)p) && !cls[p].empty())) {
                Set z = sets[step(a, (u8)p, true)];
                if (p == Shape::OTHER)
                    z.push_back(edge);
                first[p] = id(z);
            }
        return true;
    }
    // the shapes [i0, i1); the first one is there with all its bytes
    void part(const Shapes& S, u32 i0, u32 i1) {
        struct At {
            u32 pos, set;
            bool one;
        } v[80];
        int nv = 0;
        u8 x[256 + 64];
        u32 len = 0;
        u32 cut = ~0u;
        int what = 0;
        const auto put = [](Shapes::Ids& o, u32 a, u32 e) {
            if (!o.empty() && o.back().second == a)
                o.back().second = e;
            else
                o.push_back({a, e});
        };
        for (u32 i = i0; i < i1; i++) {
            const u32 c = S.same[i];
            if (c >= cut) {
                const u32 a = i;
                const __m512i C = _mm512_set1_epi8((char)cut);
                for (;; i += 64) {
                    const u32 l = i1 - i;
                    const __mmask64 in = l >= 64 ? ~0ULL : (1ULL << l) - 1,
                                    m = ~_mm512_mask_cmpge_epu8_mask(in, _mm512_maskz_loadu_epi8(in, S.same + i), C);
                    if (m) {
                        i += __builtin_ctzll(m);
                        break;
                    }
                }
                if (what)
                    put(what == 2 ? sure : may, a, i);
                i--;
                continue;
            }
            cut = ~0u;
            {
                const u32 o = S.off[i], k = S.off[i + 1] - o;
                if (k <= 64)
                    _mm512_storeu_si512(x + c, _mm512_loadu_si512(S.str + o));
                else
                    memcpy(x + c, S.str + o, k);
                len = c + k;
            }
            while (nv && v[nv - 1].pos > c)
                nv--;
            if (!nv) {
                if (first[x[0]] == ~0u) {
                    what = 0;
                    cut = 1;
                    continue;
                }
                v[nv++] = {1, first[x[0]], true};
            }
            while (true) {
                At a = v[nv - 1];
                const u8 t = x[a.pos];
                if (a.pos + 1 == len) {
                    what = last(a.set, t, a.one);
                    break;
                }
                if (Shape::joins(t)) {
                    a.set = step(a.set, t, a.one);
                    a.one = false;
                    a.pos++;
                } else if (t == 'W' || t == 'H' || t == 'I' || t == 'l' || t == 'U') {
                    const bool w = t == 'W';
                    a.set = through(a.set, t, x[a.pos + 1], w ? x[a.pos + 3] : 0, w ? x[a.pos + 5] : 0, a.one);
                    a.pos += w ? 6 : 2;
                } else {
                    a.set = run(a.set, t, x[a.pos + 1], a.one);
                    a.pos += 2;
                }
                v[nv++] = a;
                if (yes(a.set) || dead(a.set)) {
                    what = yes(a.set) ? 2 : 0;
                    cut = a.pos;
                    break;
                }
            }
            if (what)
                put(what == 2 ? sure : may, i, i + 1);
        }
    }
    // false: the shapes do not help: a match without a word, or too many states
    // most, secs: false when more events than that may match, or it takes longer
    static bool find(const RxNfa& N, const Shapes& S, int T, Shapes::Ids& sure, Shapes::Ids& may, u64 most = ~0ULL,
                     double secs = 1e9, bool rough = false) {
        if (!S.h || N.behind)
            return false;
        const double end = now() + secs;
        std::atomic<u64> events{0};
        const size_t k = (S.h->count + Shapes::FULL - 1) / Shapes::FULL;
        std::vector<std::unique_ptr<RxShapes>> own(std::max(1, T));
        std::vector<std::pair<Shapes::Ids, Shapes::Ids>> o(k);
        std::atomic<bool> bad{false};
        try {
            own[0].reset(new RxShapes(N));
            if (!own[0]->start())
                return false;
            own[0]->roughly(rough);
            own[0]->end = end;
        } catch (const std::length_error&) {
            return false;
        }
        par(T, k, [&](size_t j, int who) {
            if (bad.load(std::memory_order_relaxed))
                return;
            try {
                auto& x = own[who];
                if (!x || x->sets.size() > MOST) {
                    x.reset(new RxShapes(N));
                    x->start();
                    x->roughly(rough);
                    x->end = end;
                }
                x->sure.clear();
                x->may.clear();
                x->part(S, (u32)(j * Shapes::FULL), (u32)std::min<u64>(S.h->count, (j + 1) * Shapes::FULL));
                o[j].first.swap(x->sure);
                o[j].second.swap(x->may);
                if (most != ~0ULL && ((events += S.total(o[j].second)) > most || now() > end))
                    bad = true;
            } catch (const std::length_error&) {
                bad = true;
            }
        });
        if (bad)
            return false;
        const auto add = [](Shapes::Ids& a, const Shapes::Ids& b) {
            for (auto& x : b)
                if (!a.empty() && a.back().second == x.first)
                    a.back().second = x.second;
                else
                    a.push_back(x);
        };
        for (auto& x : o) {
            add(sure, x.first);
            add(may, x.second);
        }
        return true;
    }
};
}  // namespace ilogs_search
