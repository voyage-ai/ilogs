// The strings with one typo that occur (included by query.hpp)
#pragma once
#include "index/strings.hpp"
#include "index/before.hpp"
#include "index/typos.hpp"

namespace ilogs_search {

// An event has a match for p with one typo exactly if it holds p without one of its bytes, or p with another byte in
// place of one that is not at its ends, or with one more byte between two others.
//  1. The longest end of p that occurs, and the longest ends of some starts of p: where one of them stops, a string is
//     found that occurs nowhere, so the typo is in it. That leaves few places.
//  2. For the rest of p after each place, the bytes that occur before it.
//  3. The strings of 8 bytes with such a byte and the bytes of p before it: is one of them in no event (typos.bin)?
//  4. The strings that are left, most of them occur: their rows.
struct OneTypo {
    const Shard& s;
    const Typos& t;
    const std::string& p;
    const int m;
    u8 q[64 + 8] = {};  // p with zeros after it
    std::vector<BackWalk> walks;

    OneTypo(const Shard& s, const Typos& t, const std::string& p) : s(s), t(t), p(p), m((int)p.size()) {
        memcpy(q, p.data(), m);
    }
    static bool fits(const std::string& p) {
        return p.size() >= 6 && p.size() <= 64 && std::all_of(p.begin(), p.end(), [](char c) { return (u8)c < 0xFA; });
    }

    static constexpr u32 NONE = ~0u;
    static constexpr u32 WALK = 2;  // steps after which most strings that do not occur are gone; shorter walks go on
    // the typo is in p[from, to)
    int from = 0, to = 0;
    std::pair<u64, u64> rows[65] = {};  // of p[r, m), for some r
    void places() {
        to = m;
        // the longest beginning of p that starts.bin has: the shorter ones occur, too, and need no walk. The wait for
        // the longest end overlaps with that for it
        const Starts& S = s.starts;
        const u8 *begin[Starts::MOST_LENS], *end[Starts::MOST_LENS];
        u32 at = Starts::NONE;
        int there = 0;
        for (u32 j = 0; S && j < S.nlen; j++) {
            const int L = S.len[j];
            if (L < m && L >= 8)
                hint(begin[j] = S.line(Starts::hash(q, L)));
            if (L <= m)
                hint(end[j] = S.line(Starts::hash(q + m - L, L)));
        }
        for (u32 j = 0; S && j < S.nlen; j++)
            if (const int L = S.len[j]; L <= m)
                if (const u32 x = S.place(Starts::hash(q + m - L, L), end[j]); x != Starts::NONE) {
                    s.listed.fetch_at(x, 128);
                    break;
                }
        for (u32 j = 0; S && j < S.nlen && !there; j++)
            if (const int L = S.len[j]; L < m && L >= 8)
                if ((at = S.place(Starts::hash(q, L), begin[j])) != Starts::NONE)
                    there = L;
        if (there)
            s.listed.fetch_at(at, 128);
        const int step = 2;
        for (int e = m; e == m || (e >= 8 && e > there); e -= step)
            walks.push_back({0, 0, q, (u32)e, (u32)e});
        begin_walks(s, walks);
        if (Listing::Hit x; there && !s.listed.find_at(at, q, there, x)) {  // it was another string with the same bits
            walks.clear();
            for (int e = m; e == m || e >= 8; e -= step)
                walks.push_back({0, 0, q, (u32)e, (u32)e});
            begin_walks(s, walks);
        }
        rows[walks[0].k] = {walks[0].lo, walks[0].hi};
        const auto absent = [&](int a, int e) {
            from = std::max(from, a);
            to = std::min(to, e);
        };
        walk_all(
            s, walks,
            [&](const BackWalk& x) {
                if ((int)x.id != m)
                    return (int)x.id < to;  // else a shorter beginning is known to be absent
                rows[x.k] = {x.lo, x.hi};
                return true;
            },
            [&](const BackWalk& x) {
                if (x.lo >= x.hi)
                    absent(std::max(0, (int)x.k - 1), (int)x.id);
            });
    }
    struct Way {     // p[0, left) + byte + p[r, m), or without the byte
        u64 lo, hi;  // rows of the string without p[0, left); with `more` those of p[r, m) at first
        u16 x, y;    // see Before; y = ALL: the rows are known
        u8 left, r, more, byte;
    };
    static constexpr u16 ALL = 0xFFFF;  // a block has at most 2048 rows
    std::vector<Way> ways;
    struct Look {
        const u64* word;  // null: no look
        u64 bit;
    };
    std::vector<Look> looks;
    // 8 bytes of it, the first `left` of them from p[0, x.left)
    u64 word(const Way& x, int left) const {
        u64 a = 0, b;
        memcpy(&a, q + x.left - left, 8);
        memcpy(&b, q + x.r, 8);
        a &= (1ULL << 8 * left) - 1;
        return x.more ? a | (u64)x.byte << 8 * left | (left < 7 ? b << 8 * (left + 1) : 0) : a | b << 8 * left;
    }
    int size(const Way& x) const { return x.left + x.more + m - x.r; }

    void bytes() {
        ways.reserve(1024);
        // the rows of p[r, m) that the walk from the end left out
        for (int r = from + 1; r <= std::min(to, m - 1); r++)
            if (!rows[r].second)
                walks.push_back({0, 0, q + r, (u32)(m - r), (u32)r});
        begin_walks(s, walks);
        walk_all(
            s, walks, [&](const BackWalk&) { return true; }, [&](const BackWalk& x) { rows[x.id] = {x.lo, x.hi}; });
        struct Place {
            u64 id = ~0ULL;  // of the first 3 bytes of p[r, m), or all: which bytes come before them (typos.bin)
            const TyNext *e = nullptr, *end = nullptr;
            u64 at[2];
            u32 bit[2];
            bool has[2];
        };
        const int first = std::max(from + 1, 1), last = std::min(to, m - 1);
        Place look[65];
        const auto other = [&](int r) {  // a byte in place of p[r - 1]
            return r >= 2;
        };
        const auto more = [&](int r) {  // one more byte before p[r]
            return r < to && r > from;
        };
        for (int r = first; r <= last; r++) {
            Place& l = look[r];
            for (int i = 0; i < 2; i++) {
                const int left = r - 1 + i;
                l.has[i] = left >= 4 && m - r >= 3;
                if (l.has[i]) {
                    const Way x{0, 0, 0, 0, (u8)left, (u8)r, 1, 0};
                    l.at[i] = t.place(word(x, 4), l.bit[i]);
                    hint(t.F + l.at[i]);
                }
            }
            const int len = std::min(3, m - r);
            u64 w;
            memcpy(&w, q + r, 8);
            bool all = rows[r].first < rows[r].second;
            for (int i = 0; i < len; i++)
                all &= t.num[q[r + i]] != 255;
            if (all) {
                l.id = t.id(w, len);
                hint(t.at + l.id);
                if (m - r > 3) {
                    hint(s.bwt.pointer_of(rows[r].first));
                    hint(s.bwt.pointer_of(rows[r].second));
                }
            }
        }
        for (int r = first; r <= last; r++)
            if (Place& l = look[r]; l.id != ~0ULL) {
                l.e = t.e + t.at[l.id];
                l.end = t.e + t.at[l.id + 1];
                for (const char* x = (const char*)l.e; x < (const char*)l.end; x += 64)
                    hint(x);
                if (m - r > 3)
                    s.fetch_step(0, rows[r].first, rows[r].second);
            }
        Before before;
        for (int r = first; r <= last; r++) {
            const auto [lo, hi] = rows[r];
            if (lo >= hi)
                continue;
            u64 can[2][4], any[4];
            for (int i = 0; i < 2; i++) {
                memset(can[i], i ? more(r) ? 255 : 0 : other(r) ? 255 : 0, 32);
                if (look[r].has[i]) {
                    u64 v[4];
                    _mm256_storeu_si256((__m256i*)v, t.set(look[r].at[i], look[r].bit[i]));
                    for (int y = 0; y < 4; y++)
                        can[i][y] &= v[y];
                }
            }
            const u8 was = q[r - 1];  // as it was
            for (int y = 0; y < 4; y++)
                any[y] = can[0][y] | can[1][y];
            any[was >> 6] &= ~(1ULL << (was & 63));
            any[3] &= (1ULL << (0xFA & 63)) - 1;
            u64 here[4] = {};  // what comes before the 3 bytes
            for (const TyNext* e = look[r].e; e < look[r].end; e++) {
                const u8 c = (u8)(e->hi >> 24);
                here[c >> 6] |= 1ULL << (c & 63);
                if (m - r <= 3)
                    for (int i = 0; i < 2; i++)
                        if (any[c >> 6] & can[i][c >> 6] & 1ULL << (c & 63))
                            ways.push_back({t.lo(*e), t.lo(*e) + t.rows(*e), 0, ALL, (u8)(r - 1 + i), (u8)r, 1, c});
            }
            if (r == to || q[r - 1] != q[r])  // without p[r - 1]; of equal bytes side by side the last one
                ways.push_back({lo, hi, 0, ALL, (u8)(r - 1), (u8)r, 0, 0});
            if (m - r <= 3)
                continue;
            for (int y = 0; y < 4; y++)
                any[y] &= here[y];
            before.read(s.bwt, lo, hi, any);
            for (int i = 0; i < 2; i++)
                for (int y = 0; y < 4; y++)
                    for (u64 v = before.found[y] & can[i][y]; v; v &= v - 1) {
                        const u8 c = (u8)(64 * y + __builtin_ctzll(v));
                        ways.push_back({lo, hi, (u16)before.x[c], (u16)before.y[c], (u8)(r - 1 + i), (u8)r, 1, c});
                    }
        }
    }

    // the rows with the byte
    void ranks() {
        for (const Way& x : ways)
            if (x.y != ALL) {
                hint(s.bwt.supers + x.lo / RSB * 256 + x.byte);
                hint(s.bwt.supers + x.hi / RSB * 256 + x.byte);
            }
        size_t n = 0;
        for (Way& x : ways) {
            if (x.y != ALL) {
                x.lo = Before::rank(s, x.lo, x.byte, x.x);
                x.hi = Before::rank(s, x.hi, x.byte, x.y);
            }
            if (x.lo < x.hi)
                ways[n++] = x;
        }
        ways.resize(n);
    }

    // the strings of 8 bytes at the byte or the gap, one of each way at a time
    void look() {
        for (int left : {5, 6, 7, 3, 2, 1}) {
            size_t n = 0, asked = 0;
            looks.resize(ways.size());
            for (size_t i = 0; i < ways.size(); i++) {
                const Way& x = ways[i];
                looks[i].word = nullptr;
                if (left <= x.left && size(x) - x.left >= 8 - left) {
                    const u64 w = word(x, left);
                    u32 bit;
                    const u64* const at = t.F + t.place(w, bit);
                    bit ^= w >> 32 & 255;
                    looks[i] = {at + (bit >> 6), 1ULL << (bit & 63)};
                    hint(at);
                    asked++;
                }
            }
            if (!asked)
                continue;
            for (size_t i = 0; i < ways.size(); i++) {
                ways[n] = ways[i];
                n += !looks[i].word || *looks[i].word & looks[i].bit;
            }
            ways.resize(n);
        }
    }
    // Strings of up to 4 bytes have their rows in typos.bin: the first steps of the walks for ends that short
    void short_ends() {
        struct End {
            u32 walk;
            u64 id;
        };
        static thread_local std::vector<End> ends;
        for (bool more = true; more;) {
            ends.clear();
            for (u32 i = 0; i < walks.size(); i++) {
                const Way& x = ways[walks[i].id];
                const int len = size(x) - (int)walks[i].k;
                if (!walks[i].k || len > 3 || walks[i].lo >= walks[i].hi)
                    continue;
                u8 y[80];  // the last bytes of the string, from the 3 before the byte on
                const int a = std::max(0, x.left - 3);
                memcpy(y, q + a, x.left - a);
                y[x.left - a] = x.byte;
                memcpy(y + x.left - a + x.more, q + x.r, 8);
                u64 w;
                memcpy(&w, y + walks[i].k - a, 8);
                ends.push_back({i, t.id(w, len)});
                hint(t.at + ends.back().id);
            }
            for (const End& x : ends)
                hint(t.e + (t.at[x.id] + t.at[x.id + 1]) / 2);
            for (const End& x : ends) {
                BackWalk& w = walks[x.walk];
                const TyNext* const e = t.find(x.id, w.q[w.k - 1]);
                w.lo = e ? t.lo(*e) : 0;
                w.hi = e ? w.lo + t.rows(*e) : 0;
                w.k -= e != nullptr;
            }
            more = !ends.empty();
        }
    }
    // first(seconds, rows): before the walks, with the time that they and a look at each string take at most, and the
    // most rows that the matches can have; true: they are not needed
    template <class F, class G> void run(F f, G first) {
        places();
        if (from >= to)
            return;
        bytes();
        ranks();
        look();
        u64 steps = 0, most = 0;
        for (const Way& x : ways) {
            steps += x.left;
            most += x.hi - x.lo;
        }
        if (first(steps * cost::TYPO_STEP_S + ways.size() * cost::LOOKUP_S, most))
            return;
        const auto put = [&](const Way& x, u64 lo, u64 hi) {
            std::string y(p, 0, x.left);
            if (x.more)
                y += (char)x.byte;
            y.append(p, x.r, std::string::npos);
            f(y, lo, hi);
        };
        if (to == m)
            ways.push_back({0, 0, 0, ALL, (u8)(m - 1), (u8)m, 0, 0});
        for (u32 i = 0; i < ways.size(); i++) {
            const Way& x = ways[i];
            BackWalk w{x.lo, x.hi, q, (u32)x.left, i};
            if (x.r == m)
                w.k = (u32)s.start(q, m - 1, w.lo, w.hi);
            walks.push_back(w);
        }
        short_ends();
        const auto each = [](const BackWalk&) {
            return true;
        };
        const auto done = [&](const BackWalk& x) {
            if (x.lo < x.hi)
                put(ways[x.id], x.lo, x.hi);
        };
        walk_all(s, walks, each, done, WALK);
        // most that do not occur are gone; those that are listed as a whole need not walk on
        if (s.starts && !g_on_disk) {
            static thread_local std::vector<std::array<u8, 72>> text;
            text.resize(walks.size());
            s.listed_of(
                walks.size(),
                [&](size_t i) {
                    const BackWalk& w = walks[i];
                    const Way& x = ways[w.id];
                    const size_t n = size(x);
                    u8* const y = text[i].data();
                    if (w.k < WALK || n > Listing::LONG ||
                        w.hi - w.lo < (n > Listing::SHORT ? Listing::MANY : Listing::FEW))
                        return std::make_pair((const u8*)y, (size_t)0);
                    memcpy(y, q, x.left);
                    y[x.left] = x.byte;
                    memcpy(y + x.left + x.more, q + x.r, m - x.r);
                    return std::make_pair((const u8*)y, n);
                },
                false,
                [&](size_t i, const Listing::Hit& x) {
                    put(ways[walks[i].id], x.lo, x.hi);
                    walks[i].id = NONE;
                });
            const auto listed = [](const BackWalk& w) {
                return w.id == NONE;
            };
            walks.erase(std::remove_if(walks.begin(), walks.end(), listed), walks.end());
        }
        walk_all(s, walks, each, done);
    }
};

// The strings within k typos of p that occur, with their rows, each once; false: they have to be found another way
// (Variants)
template <class F, class G>
static inline bool each_edited(const Shard& s, const Typos& t, const std::string& p, int k, F f, G first) {
    if (k != 1 || !OneTypo::fits(p) || s.h.arity != 1)
        return false;
    OneTypo(s, t, p).run(f, first);
    return true;
}

}  // namespace ilogs_search
