// A set of events found by a query, as an ascending array of event numbers. The tools pass these arrays to each
// other inside C++, so a query with a million matches never becomes a Python list.
#pragma once
#include "audit/segments.hpp"
namespace ilogs_search::audit {
// What the query looked for in the text, kept so that a tool can find the place of the match in an event again.
struct MatchSpec {
    bool ignore_case = false;
    Strs any;
    std::string program;
    std::string regex;
    std::shared_ptr<Fuzzy> fuzzy;
    std::shared_ptr<Regex> compiled;
    std::vector<Seg> per_segment;
    std::vector<std::shared_ptr<void>> hold;  // keeps what per_segment points to

    bool has_text() const { return !any.empty() || !regex.empty() || !program.empty() || fuzzy; }
    // A Find holds scratch memory of one thread: every thread makes its own.
    std::unique_ptr<Find> finder() const {
        auto f = std::make_unique<Find>();
        f->icase = ignore_case;
        f->any = any;
        f->prog = program;
        f->regex = regex;
        f->fz = fuzzy;
        f->re = compiled;
        f->seg = per_segment;
        return f;
    }
};

struct EventSet {
    std::vector<u64> ids;  // ascending, no event twice, none deleted
    u64 total = 0;         // events of the query; more than ids.size() when only the newest were asked for
    std::string plan;      // how the planner found them
    u64 gave_up = 0;       // events on which a regular expression reached its step limit
    std::shared_ptr<const MatchSpec> match;
};

// Checks numbers that came from outside: sorted, unique, existing, not deleted.
inline std::shared_ptr<EventSet> checked_set(const Segments& segments, std::vector<u64> ids) {
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    if (!ids.empty() && ids.back() >= segments.size)
        throw std::runtime_error("no such event: e" + std::to_string(ids.back()));
    auto set = std::make_shared<EventSet>();
    size_t i = 0;
    for (const u64 id : ids) {
        while (i + 1 < segments.list.size() && segments.list[i + 1].base <= id)
            i++;
        if (!segments.list[i].deleted(id - segments.list[i].base))
            set->ids.push_back(id);
    }
    set->total = set->ids.size();
    set->plan = "given";
    return set;
}

// Calls f(segment, first, last) for the stretch [first, last) of `ids` that lies in each segment.
template <class F> void for_each_segment(const Segments& segments, const std::vector<u64>& ids, F f) {
    size_t at = 0;
    for (const Segment& s : segments.list) {
        const size_t end = std::lower_bound(ids.begin() + at, ids.end(), s.base + s.size) - ids.begin();
        if (end > at)
            f(s, at, end);
        at = end;
    }
}
}  // namespace ilogs_search::audit
