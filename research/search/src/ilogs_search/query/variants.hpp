// The spellings of a string that occur in a segment when case is ignored, and sets of strings by name.
#pragma once
#include "query/runner.hpp"
#include "query/rank.hpp"
#include "index/typos.hpp"

namespace ilogs_search {

// case_variants for a string of 10 to 64 bytes, with the strings of 8 bytes that occur (typos.bin): the spellings of 8
// bytes of x with few letters, then of a few bytes more at a time, first to the end of x and then towards its start
// while there are several, up to 16 bytes; of those that are left the rows, in both cases of the bytes before x[low]. A
// spelling is a bit per byte of x: the other case. false: to be found the other way
struct CaseByEights {
    const Shard& s;
    const Typos& t;
    const std::string& x;
    const int m;
    int low = 0;  // x[low] and what follows is spelled out
    u64 letters = 0;
    std::vector<u64> now, at;
    std::vector<u32> bit;

    // Those of the spellings `now` with 8 bytes that occur, at each of x[a], .. x[a + n - 1]. All are looked up at once
    void keep(int a, int n) {
        const size_t all = now.size();
        at.resize(all * n);
        bit.resize(all * n);
        for (int j = 0; j < n; j++) {
            u64 w;
            memcpy(&w, x.data() + a + j, 8);
            for (size_t i = 0; i < all; i++) {
                const u64 y = w ^ _pdep_u64(now[i] >> (a + j) & 255, 0x2020202020202020ULL);
                u32 b;
                const u64 l = t.place(y, b);
                b ^= y >> 32 & 255;
                at[j * all + i] = l + (b >> 6);
                bit[j * all + i] = b & 63;
                hint(t.F + at[j * all + i]);
            }
        }
        size_t left = 0;
        for (size_t i = 0; i < all; i++) {
            u64 has = 1;
            for (int j = 0; j < n; j++)
                has &= t.F[at[j * all + i]] >> bit[j * all + i];
            now[left] = now[i];
            left += has & 1;
        }
        now.resize(left);
    }
    // each spelling with both cases of x[a]
    void both(int a) {
        if (letters >> a & 1)
            for (size_t i = 0, n = now.size(); i < n; i++)
                now.push_back(now[i] | 1ULL << a);
    }
    // so many bytes more at a time that few lookups wait side by side
    static constexpr u64 SIDE = 16;
    static constexpr u64 KEEP = 2;     // so many spellings are walked in less time than one more round takes,
    static constexpr int ENOUGH = 16;  // and all are when so many bytes are spelled out: few spellings of them occur
    int more(int left) const {
        int n = 1;
        while (n < left && (now.size() << (n + 1)) * (n + 1) <= SIDE)
            n++;
        return n;
    }

    // Spellings now[a, b), which share all bytes from x[k] on: the rows of those bytes; before x[low] one spelling v
    struct Same {
        u64 lo, hi, v;
        u32 k, a, b;
    };
    std::vector<Same> same;
    void spell(u64 v, char* y) const {
        memcpy(y, x.data(), m);
        for (; v; v &= v - 1)
            y[__builtin_ctzll(v)] ^= 32;
    }
    // the longest ends of the spellings that starts.bin lists
    void begin() {
        const Starts& S = s.starts;
        struct Try {
            u32 a, b, len;
            u32 at;
            u64 hash;
            const u8* line;
            Listing::Hit hit;
        };
        std::vector<Try> tries;
        std::vector<int> best(now.size(), -1);
        char y[64];
        if (S)
            for (u32 j = 0; j < S.nlen; j++) {
                const u32 len = S.len[j];
                for (u32 a = 0, b; (int)len <= m - low && a < now.size(); a = b) {
                    for (b = a + 1; b < now.size() && now[b] >> (m - len) == now[a] >> (m - len);)
                        b++;
                    spell(now[a], y);
                    const u64 g = Starts::hash((const u8*)y + m - len, len);
                    tries.push_back({a, b, len, Starts::NONE, g, S.line(g), {}});
                    hint(tries.back().line);
                }
            }
        for (size_t i = 0; i < tries.size(); i++) {  // the longest first
            Try& z = tries[i];
            u32 v = z.a;
            while (v < z.b && best[v] >= 0)
                v++;
            if (v == z.b || (z.at = S.place(z.hash, z.line)) == Starts::NONE)
                continue;
            s.listed.fetch_at(z.at);
            for (; v < z.b; v++)
                if (best[v] < 0)
                    best[v] = (int)i;
        }
        for (u32 v = 0; v < now.size(); v++) {
            if (best[v] < 0)
                continue;
            Try& z = tries[best[v]];
            if (!z.hit.found) {
                spell(now[v], y);
                if (!s.listed.find_at(z.at, (const u8*)y + m - z.len, z.len, z.hit))
                    best[v] = -1;  // another string with the same bits
            }
        }
        for (u32 a = 0, b; a < now.size(); a = b) {
            b = a + 1;
            Same z{0, 0, now[a], 0, a, b};
            if (best[a] < 0) {
                spell(now[a], y);
                z.k = low + (u32)s.start((const u8*)y + low, m - low, z.lo, z.hi);
            } else {
                const Try& w = tries[best[a]];
                while (b < now.size() && best[b] == best[a])
                    b++;
                z = {w.hit.lo, w.hit.hi, now[a], m - w.len, a, b};
            }
            same.push_back(z);
        }
    }
    template <class F> void rows(F f) {
        std::vector<Same> next;
        while (!same.empty()) {
            next.clear();
            for (const Same& z : same) {
                if (z.lo >= z.hi)
                    continue;
                if (!z.k) {
                    f(z.v, z.lo, z.hi);
                    continue;
                }
                const u64 one = 1ULL << (z.k - 1);
                const auto step = [&](u64 v, u32 a, u32 b) {
                    const u8 c = byte(z.k - 1, v & one);
                    if (!s.occurs(c))
                        return;
                    s.bwt.fetch_counts(c, z.lo);
                    s.bwt.fetch_counts(c, z.hi);
                    next.push_back({z.lo, z.hi, v, z.k - 1, a, b});
                };
                if ((int)z.k <= low) {
                    step(z.v, z.a, z.b);
                    if (letters & one)
                        step(z.v | one, z.a, z.b);
                    continue;
                }
                u32 mid = z.a;  // the spellings as in x, then those with the other case
                while (mid < z.b && !(now[mid] & one))
                    mid++;
                if (z.a < mid)
                    step(now[z.a], z.a, mid);
                if (mid < z.b)
                    step(now[mid], mid, z.b);
            }
            same.swap(next);
            for (const Same& z : same)
                s.fetch_step(0, z.lo, z.hi);
            for (Same& z : same) {
                const u8 c = byte(z.k, z.v >> z.k & 1);
                s.count_step(c, z.lo, z.hi);
                z.lo += s.h.C[c];
                z.hi += s.h.C[c];
            }
        }
    }
    u8 byte(u32 i, bool other) const { return (u8)x[i] ^ (other ? 32 : 0); }

    // f(string, rows) for every spelling that occurs
    template <class F> void run(F f) {
        for (int i = 0; i < m; i++)
            letters |= (u64)(isalpha((u8)x[i]) != 0) << i;
        int first = 0;
        u64 least = ~0ULL;  // lookups: the spellings of the 8 bytes, and half a round for each byte after them
        for (int i = 0; i + 8 <= m; i++)
            if (const u64 n = (1ULL << __builtin_popcountll(letters >> i & 255)) + SIDE / 2 * (m - 8 - i); n <= least) {
                least = n;
                first = i;
            }
        now.assign(1, 0);
        for (int a = first; a < first + 8; a++)
            both(a);
        keep(first, 1);
        for (int e = first + 8, n; e < m && !now.empty(); e += n) {
            n = more(m - e);
            for (int i = 0; i < n; i++)
                both(e + i);
            keep(e - 7, n);
        }
        low = first;
        for (int n; low > 0 && now.size() > KEEP && m - low < ENOUGH; low -= n) {
            n = more(low);
            for (int i = 1; i <= n; i++)
                both(low - i);
            keep(low - n, n);
        }
        std::sort(now.begin(), now.end());  // those with the same end stand together
        begin();
        rows([&](u64 v, u64 lo, u64 hi) {
            std::string y(m, 0);
            spell(v, y.data());
            f(std::move(y), lo, hi);
        });
    }
};
static inline bool case_by_eights(const Shard& s, const Typos* t, const std::string& x, Strs& out, RowsOf* rows) {
    if (!t || !*t || g_on_disk || switches().typo_way || s.h.arity != 1 || x.size() < 10 || x.size() > 64 ||
        std::any_of(x.begin(), x.end(), [](char c) { return (u8)c >= 0xFA; }))
        return false;
    CaseByEights{s, *t, x, (int)x.size()}.run([&](std::string y, u64 lo, u64 hi) {
        if (rows)
            rows->emplace(y, std::make_pair(lo, hi));
        out.push_back(std::move(y));
    });
    return true;
}

// The strings that occur and equal x when case is ignored (ASCII), and their rows; false: more than most steps. From
// the last byte to the first, all spellings of one length at a time, so that their waits for memory overlap; the first
// three bytes come from a table
static inline bool case_variants(const Shard& s, const std::string& x, u64 most, Strs& out, RowsOf* rows = nullptr) {
    struct St {
        u64 lo, hi;
        u32 next;  // the state of the string without its first byte
        u8 c;
    };
    std::vector<St> st{{0, s.h.n, 0, 0}};
    const auto other = [](u8 c) {
        return isalpha(c) ? (u8)(c ^ 32) : c;
    };
    size_t k = x.size(), a = 0;  // the states of the length at hand are st[a ..]
    u64 steps = 0;
    if (s.tables.three && k >= 3) {  // the spellings of the last three bytes, in the order of a walk
        const u8 *p = (const u8*)x.data() + k - 3, c0 = p[0], c1 = p[1], c2 = p[2];
        u64 at[8];
        for (int i = 0; i < 8; i++) {
            at[i] = (u64)(i & 4 ? other(c0) : c0) << 16 | (u64)(i & 2 ? other(c1) : c1) << 8 | (i & 1 ? other(c2) : c2);
            hint(s.tables.three + 2 * at[i]);
        }
        std::vector<St> end;
        for (int i = 0; i < 8; i++) {
            if ((i & 4 && other(c0) == c0) || (i & 2 && other(c1) == c1) || (i & 1 && other(c2) == c2))
                continue;
            const u64 lo = s.tables.three[2 * at[i]], hi = s.tables.three[2 * at[i] + 1];
            if (lo >= hi)
                continue;
            st.push_back({0, 0, 0, (u8)at[i]});
            st.push_back({0, 0, (u32)st.size() - 1, (u8)(at[i] >> 8)});
            end.push_back({lo, hi, (u32)st.size() - 1, (u8)(at[i] >> 16)});
        }
        a = st.size();
        st.insert(st.end(), end.begin(), end.end());
        k -= 3;
    }
    for (; k-- > 0;) {
        const u8 c = (u8)x[k], d = other(c);
        const int ways = c == d ? 1 : 2;
        const size_t e = st.size();
        if ((steps += (e - a) * ways) > most)
            return false;
        const size_t G = g_on_disk ? 256 : 16;
        for (size_t g = a; g < e; g += G) {
            const size_t z = std::min(e, g + G);
            for (size_t i = g; i < z; i++)
                for (const u64 r : {st[i].lo, st[i].hi}) {
                    s.bwt.fetch_counts(c, r);
                    if (ways > 1)
                        s.bwt.fetch_counts(d, r);
                }
            for (size_t i = g; i < z; i++)
                s.fetch_step(c, st[i].lo, st[i].hi);
            for (size_t i = g; i < z; i++)
                for (int w = 0; w < ways; w++) {
                    const u8 y = w ? d : c;
                    u64 lo = st[i].lo, hi = st[i].hi;
                    if (!s.occurs(y))
                        continue;
                    s.count_step(y, lo, hi);
                    if (lo < hi)
                        st.push_back({lo + s.h.C[y], hi + s.h.C[y], (u32)i, y});
                }
        }
        a = e;
    }
    for (size_t i = a; i < st.size(); i++) {
        std::string t;
        for (size_t j = i; t.size() < x.size(); j = st[j].next)
            t += (char)st[j].c;
        if (rows)
            rows->emplace(t, std::make_pair(st[i].lo, st[i].hi));
        out.push_back(std::move(t));
    }
    return true;
}
// the strings with one byte of each set that occur, found from the last set to the first: all of the same length are
// extended together, so that their waits overlap. false: more than most steps or strings
static inline bool expand_sets(const Shard& s, const std::vector<std::string>& sets, u64 most, size_t keep,
                               std::vector<std::string>& out) {
    struct St {
        u64 lo, hi;
        std::string t;
    };
    std::vector<St> now{{0, s.h.n, ""}}, next;
    u64 steps = 0;
    for (size_t k = sets.size(); k-- > 0 && !now.empty(); now.swap(next)) {
        next.clear();
        constexpr size_t AHEAD = 16;
        const auto fetch = [&](size_t i) {
            for (u8 c : sets[k])
                s.fetch_step(c, now[i].lo, now[i].hi);
        };
        const size_t ahead = g_on_disk ? 256 : AHEAD;
        for (size_t i = 0; i < std::min(now.size(), ahead); i++)
            fetch(i);
        for (size_t i = 0; i < now.size(); i++) {
            if (i + ahead < now.size())
                fetch(i + ahead);
            for (char c : sets[k]) {
                if (++steps > most)
                    return false;
                u64 lo = now[i].lo, hi = now[i].hi;
                s.bstep((u8)c, lo, hi);
                if (lo < hi)
                    next.push_back({lo, hi, now[i].t + c});
            }
        }
    }
    if (now.size() > keep)
        return false;
    for (auto& x : now)
        out.emplace_back(x.t.rbegin(), x.t.rend());
    return true;
}
inline bool Ranker::case_forms(const std::string& x, Strs& out) const {
    return case_variants(s, x, 100000, out);
}

}  // namespace ilogs_search
