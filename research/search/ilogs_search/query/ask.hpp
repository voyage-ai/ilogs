// What is asked of one segment (Query) and what comes out (Out), with the numbers per value of a field (Tally).
#pragma once
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include "query/needle.hpp"
#include "query/filter.hpp"
#include "query/fuzzy.hpp"
#include "query/regex/pcre.hpp"
#include "query/regex/automata.hpp"
#include "index/runs.hpp"

namespace ilogs_search {

// the rows of strings, once they are looked up: {0, 0} for one that does not occur
typedef std::unordered_map<std::string, std::pair<u64, u64>> RowsOf;
// own: the clause of `all` that is made of pieces of the expression
struct Query {
    std::shared_ptr<Fuzzy> fz;
    std::string rank;
    std::vector<Strs> all;
    Strs none;
    std::shared_ptr<RowsOf> rows;  // set for a clause of several strings, which are looked up together
    std::shared_ptr<Regex> re;
    std::shared_ptr<Rx> rx;
    bool re_implies = false;
    int own = -1;
    Filt f;
    size_t k = 10;
    u64 least = 0;  // with rank: events with a lower value are of no use, as other segments gave k better ones
    bool count = false;
    bool every = false;  // all events are wanted (with count and k = all): no shortcut for the newest few
    bool probe = false;  // one of several segments: first ask the numbers per class whether any event passes the filter
    std::string group;
    u64 per = 1;
    int T = 1;
};
// numbers per value of a field: an array, or for more than 2^20 different values (times by a small step) a table of
// those that occur
struct Tally {
    static constexpr u64 most = 1ULL << 20;
    std::vector<u64> v;
    std::unordered_map<u64, u64> m;
    u64 last = 0, c = 0;
    Tally(u64 n = 0) {
        if (n <= most)
            v.assign(n, 0);
    }
    void add(u64 x) {
        if (!v.empty()) {
            v[x]++;
            return;
        }
        if (x != last) {
            if (c)
                m[last] += c;
            last = x;
            c = 0;
        }
        c++;
    }
    static void merge(const std::vector<std::unique_ptr<Tally>>& v,
                      Groups& o) {  // of several threads: sorted first, as every step in a large map takes long
        std::vector<std::pair<u64, u64>> a;
        for (auto& t : v)
            if (t) {
                if (!t->v.empty()) {
                    t->into(o);
                    continue;
                }
                if (t->c)
                    t->m[t->last] += t->c, t->c = 0;
                a.insert(a.end(), t->m.begin(), t->m.end());
            }
        std::sort(a.begin(), a.end());
        for (auto& x : a) {
            o[x.first] += x.second;
        }
    }
    void into(Groups& o) {
        if (c) {
            m[last] += c;
            c = 0;
        }
        for (u64 i = 0; i < v.size(); i++)
            if (v[i])
                o[i] += v[i];
        for (auto& x : m)
            o[x.first] += x.second;
    }
};
struct Out {
    std::vector<u64> score;
    std::vector<u64> top;
    long long docs = -1;
    Groups groups;
    std::string plan;
};

}  // namespace ilogs_search
