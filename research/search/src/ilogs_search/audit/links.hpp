// links: the events that belong to an event by the calls of its session (calls.bin): the results of the calls it makes,
// the calls whose results it holds, and the parent it names.
#pragma once
#include "audit/segments.hpp"
namespace ilogs_search::audit {
struct Links {
    std::vector<std::pair<u64, bool>> results;  // (event with the result, is it an error) of every call the event makes
    u64 open = 0;                               // calls of the event whose result is not in the log
    std::vector<u64> calls;                     // the events of the calls whose results this event holds, ascending
    u64 parent = NONE;                          // the event it names as its parent, when that is not the event before
};

inline Links links(const Segment& s, u64 d) {
    Links out;
    const CallTable& calls = *s.calls;
    calls.each(d, d + 1, [&](const CallTable::Call& c) {
        if (c.result == NO_EVENT)
            out.open++;
        else
            out.results.push_back({s.base + c.result, c.failed});
    });
    // calls.bin keeps the far pairs (result, call) sorted by result, so no look back through the session is needed
    calls.calls_of_result(d, [&](u32 call) { out.calls.push_back(s.base + call); });
    std::sort(out.calls.begin(), out.calls.end());
    const u32 parent = calls.far_parent(d);
    if (parent != NO_EVENT)
        out.parent = s.base + parent;
    return out;
}
}  // namespace ilogs_search::audit
