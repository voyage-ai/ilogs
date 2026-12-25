// The spellings of a string that occur in a segment when case is ignored, and sets of strings by name.
#pragma once
#include "query/runner.hpp"
#include "query/rank.hpp"

namespace ilogs_search {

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
