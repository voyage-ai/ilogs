// The spellings of a string that occur in a segment when case is ignored, and sets of strings by name.
#pragma once
#include "query/runner.hpp"
#include "query/rank.hpp"

namespace ilogs_search {

// strings that occur and equal x when case is ignored (ASCII); false: more than most steps
static inline bool case_variants(const Shard& s, const std::string& x, u64 most, Strs& out) {
    struct St {
        int k;
        u64 lo, hi;
        std::string t;
    };
    std::vector<St> st{{(int)x.size(), 0, s.h.n, ""}};
    u64 steps = 0;
    while (!st.empty()) {
        St a = std::move(st.back());
        st.pop_back();
        if (!a.k) {
            std::reverse(a.t.begin(), a.t.end());
            out.push_back(a.t);
            continue;
        }
        const u8 c = (u8)x[a.k - 1], alt = isalpha(c) ? c ^ 32 : c;
        for (int v = 0; v < (alt != c ? 2 : 1); v++) {
            if (++steps > most)
                return false;
            u64 lo = a.lo, hi = a.hi;
            const u8 b = v ? alt : c;
            s.bstep(b, lo, hi);
            if (lo < hi)
                st.push_back({a.k - 1, lo, hi, a.t + (char)b});
        }
    }
    return true;
}
// the strings with one byte of each set that occur, found from the last set to the first. false: more than most steps
// or strings
static inline bool expand_sets(const Shard& s, const std::vector<std::string>& sets, u64 most, size_t keep,
                               std::vector<std::string>& out) {
    struct St {
        int k;
        u64 lo, hi;
        std::string t;
    };
    std::vector<St> st{{(int)sets.size(), 0, s.h.n, ""}};
    u64 steps = 0;
    while (!st.empty()) {
        St a = std::move(st.back());
        st.pop_back();
        if (!a.k) {
            if (out.size() >= keep)
                return false;
            std::reverse(a.t.begin(), a.t.end());
            out.push_back(a.t);
            continue;
        }
        for (char c : sets[a.k - 1]) {
            if (++steps > most)
                return false;
            u64 lo = a.lo, hi = a.hi;
            s.bstep((u8)c, lo, hi);
            if (lo < hi)
                st.push_back({a.k - 1, lo, hi, a.t + c});
        }
    }
    return true;
}
inline bool Ranker::case_forms(const std::string& x, Strs& out) const {
    return case_variants(s, x, 100000, out);
}

}  // namespace ilogs_search
