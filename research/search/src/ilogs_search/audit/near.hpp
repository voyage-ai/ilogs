// near: the events of A that have (or lack) an event of B close by in the same session. "Close" counts events: the
// events of a session have consecutive numbers, so B is at most `within` numbers away. With `seconds`, B must also be
// at most so many seconds away by the times in the log.
// B is either a set of events (a query with text) or a test on the fields of an event (a filter), which needs no list.
#pragma once
#include "audit/events.hpp"
#include "core/crew.hpp"
namespace ilogs_search::audit {
struct NearOptions {
    enum Order { AFTER, BEFORE, ANY } order = AFTER;
    u64 within = 5;       // events
    u64 seconds = 0;      // 0: no condition on time
    bool absent = false;  // keep the events of A that have no such B
    int threads = 1;
};

struct NearResult {
    u64 of = 0;          // events of A
    std::vector<u64> a;  // those kept, ascending
    std::vector<u64> b;  // the partner of each: the nearest B (NONE with `absent`)
};

namespace detail {
// Is B at event c close enough in time to A at event d? Events without a time are never close in time.
inline bool in_time(const Segment& s, const NearOptions& o, u64 d, u64 c) {
    if (!o.seconds)
        return true;
    const u64 ta = s.time_of(d);
    const u64 tb = s.time_of(c);
    if (!ta || !tb)
        return false;
    return (ta > tb ? ta - tb : tb - ta) <= o.seconds;
}

// B as a sorted list of the events of one segment (numbers inside the segment).
struct ListB {
    const u64* ids;
    size_t n;
    u64 base;

    // the nearest B behind d (direction +1) or before it (-1) that is close enough; NONE: there is none
    u64 nearest(const Segment& s, const NearOptions& o, u64 d, int direction) const {
        const u64 event = s.base + d;
        size_t i =
            direction > 0 ? std::upper_bound(ids, ids + n, event) - ids : std::lower_bound(ids, ids + n, event) - ids;
        for (;;) {
            if (direction > 0 ? i >= n : i == 0)
                return NONE;
            const u64 c = ids[direction > 0 ? i : i - 1] - s.base;
            const u64 apart = direction > 0 ? c - d : d - c;
            if (apart > o.within || !s.same_session(d, c))
                return NONE;
            if (in_time(s, o, d, c))
                return c;
            i += direction;
        }
    }
};

// B as a test on the events around d.
template <class Test> struct TestB {
    const Test& test;

    u64 nearest(const Segment& s, const NearOptions& o, u64 d, int direction) const {
        for (u64 apart = 1; apart <= o.within; apart++) {
            if (direction > 0 ? d + apart >= s.size : apart > d)
                return NONE;
            const u64 c = direction > 0 ? d + apart : d - apart;
            if (!s.same_session(d, c))
                return NONE;  // the session ends here
            if (!s.deleted(c) && test(c) && in_time(s, o, d, c))
                return c;
        }
        return NONE;
    }
};

template <class B> u64 partner_of(const Segment& s, const NearOptions& o, const B& b, u64 d) {
    const u64 after = o.order == NearOptions::BEFORE ? NONE : b.nearest(s, o, d, +1);
    const u64 before = o.order == NearOptions::AFTER ? NONE : b.nearest(s, o, d, -1);
    if (after == NONE)
        return before;
    if (before == NONE)
        return after;
    return after - d <= d - before ? after : before;
}

// partner[i] for the events ids[first .. last) of segment s
template <class B>
void find_partners(const Segment& s, const NearOptions& o, const B& b, const std::vector<u64>& ids, size_t first,
                   size_t last, std::vector<u64>& partner) {
    parallel_for(std::max(1, o.threads), last - first, 1 << 14, [&](size_t a, size_t e, int) {
        for (size_t i = first + a; i < first + e; i++) {
            const u64 c = partner_of(s, o, b, ids[i] - s.base);
            partner[i] = c == NONE ? NONE : s.base + c;
        }
    });
}

inline NearResult kept(const std::vector<u64>& ids, const std::vector<u64>& partner, bool absent) {
    NearResult result;
    result.of = ids.size();
    for (size_t i = 0; i < ids.size(); i++) {
        if ((partner[i] == NONE) != absent)
            continue;
        result.a.push_back(ids[i]);
        result.b.push_back(partner[i]);
    }
    return result;
}
}  // namespace detail

inline NearResult near_set(const Segments& segments, const EventSet& a, const EventSet& b, const NearOptions& options) {
    std::vector<u64> partner(a.ids.size(), NONE);
    for_each_segment(segments, a.ids, [&](const Segment& s, size_t first, size_t last) {
        const auto from = std::lower_bound(b.ids.begin(), b.ids.end(), s.base);
        const auto to = std::lower_bound(from, b.ids.end(), s.base + s.size);
        const detail::ListB list{b.ids.data() + (from - b.ids.begin()), (size_t)(to - from), s.base};
        detail::find_partners(s, options, list, a.ids, first, last, partner);
    });
    return detail::kept(a.ids, partner, options.absent);
}

// tests[i](d): does event d of segment i pass the filter of B?
inline NearResult near_filter(const Segments& segments, const EventSet& a, const std::vector<Filt>& tests,
                              const NearOptions& options) {
    std::vector<u64> partner(a.ids.size(), NONE);
    for_each_segment(segments, a.ids, [&](const Segment& s, size_t first, size_t last) {
        const Filt& filter = tests[&s - segments.list.data()];
        const auto test = [&](u64 d) {
            return d >= filter.d0 && d < filter.d1 && filter.test(d);
        };
        const detail::TestB<decltype(test)> b{test};
        detail::find_partners(s, options, b, a.ids, first, last, partner);
    });
    return detail::kept(a.ids, partner, options.absent);
}
}  // namespace ilogs_search::audit
