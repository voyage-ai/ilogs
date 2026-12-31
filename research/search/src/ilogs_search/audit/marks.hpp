// Which events make a call, and which failed: a tool call whose result is an error, or an event that says it is an
// error (the field `error`). The one answer to this for all tools that ask it of events: rule(), group(by="pattern",
// failed=True), Unit.failed, storms().
#pragma once
#include "audit/across.hpp"
namespace ilogs_search::audit {
struct CallMarks {
    std::vector<u64> failed, calls;  // a bit per event of the index
    u64 left = 0;  // sessions in several segments of which one is of an older version: their calls are known segment by
                   // segment

    // known: the calls of sessions in several segments. A call of theirs can have its result in a later one, and be the
    // same as one of an earlier segment, which calls.bin does not know
    CallMarks(const Segments& segments, const SessionPlaces* places, const AcrossCalls* known)
        : failed(segments.size / 64 + 2), calls(failed.size()) {
        const auto set = [](std::vector<u64>& bits, u64 event) {
            bits[event >> 6] |= 1ULL << (event & 63);
        };
        std::vector<std::vector<u32>> linked(segments.list.size());  // the codes of the sessions that `known` has
        if (places && known) {
            for (const auto& [name, all] : places->all) {
                const AcrossSession* const s = known->of(segments, *places, std::string(name));
                left += !s;
                if (!s)
                    continue;
                for (const auto& at : all)
                    linked[at.segment].push_back(at.code);
                for (const auto& c : s->calls) {
                    set(calls, c.event);
                    if (c.failed)
                        set(failed, c.event);
                }
            }
        }
        for (size_t i = 0; i < segments.list.size(); i++) {
            const Segment& s = segments.list[i];
            if (s.error && s.error_yes != ~0u) {
                const u64 words = s.size / 64 + 1;
                std::vector<u64> mine(words, 0);
#pragma omp parallel for schedule(static) num_threads(words < 1024 ? 1 : 8)
                for (u64 word = 0; word < words; word++) {
                    u64 found = 0;
                    for (u64 d = word * 64; d < std::min(s.size, word * 64 + 64); d++)
                        found |= (u64)(s.error->at(d) == s.error_yes) << (d & 63);
                    mine[word] = found;
                }
                for (u64 d = 0; d < s.size; d++) {  // the segment does not start at a multiple of 64 as a rule
                    if (!mine[d >> 6])
                        d |= 63;
                    else if (mine[d >> 6] >> (d & 63) & 1)
                        set(failed, s.base + d);
                }
            }
            if (!s.calls)
                continue;
            std::sort(linked[i].begin(), linked[i].end());
            s.calls->each(0, s.size, [&](const CallTable::Call& c) {
                if (!linked[i].empty() && std::binary_search(linked[i].begin(), linked[i].end(), s.session_of(c.event)))
                    return;
                set(calls, s.base + c.event);
                if (c.failed)
                    set(failed, s.base + c.event);
            });
        }
    }
};
}  // namespace ilogs_search::audit
