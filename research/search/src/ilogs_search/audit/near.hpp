// near: the events of A that have (or lack) an event of B close by in the same session. "Close" counts events of the
// session: B is among the next (or last) `within` of them. Their numbers are consecutive as a rule, so the difference
// is the distance; where events of other sessions lie between them, their places in the list of the session are used
// (SessionEvents). Deleted events count. With `seconds`, B must also be at most so many seconds away by the times in the log.
// B is either a set of events (a query with text) or a test on the fields of an event (a filter), which needs no list.
#pragma once
#include "audit/events.hpp"
#include "core/crew.hpp"
namespace ilogs_search::audit {
struct NearOptions {
    enum Order { AFTER, BEFORE, ANY } order = AFTER;
    u64 within = 5;       // events
    u64 seconds = NONE;   // NONE: no condition on time; 0: the same second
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
    if (o.seconds == NONE)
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
        if (!s.session_of(d))
            return NONE;
        const auto [from, to] = s.cols->ses[s.session_of(d)];  // events of other sessions can be between them
        const u64 event = s.base + d;
        size_t i =
            direction > 0 ? std::upper_bound(ids, ids + n, event) - ids : std::lower_bound(ids, ids + n, event) - ids;
        for (;;) {
            if (direction > 0 ? i >= n : i == 0)
                return NONE;
            const u64 c = ids[direction > 0 ? i : i - 1] - s.base;
            const u64 apart = direction > 0 ? c - d : d - c;
            if (apart > o.within || c < from || c >= to)
                return NONE;
            if (s.same_session(d, c) && in_time(s, o, d, c))
                return c;
            i += direction;
        }
    }
};

// The list of the session of an event, where sessions are mixed, and the place of the event in it
struct Stretch {
    const u32 *begin, *end, *at;
    Stretch(const SessionEvents& all, u32 session, u64 d)
        : begin(all.events.data() + all.start[session]), end(all.events.data() + all.start[session + 1]),
          at(std::lower_bound(begin, end, (u32)d)) {}
    u64 left(int direction) const { return direction > 0 ? end - at - 1 : at - begin; }
};

// B as a list, where sessions are mixed: by session.
struct ListBySession {
    const SessionEvents& all;
    std::vector<u32> start, ids;  // of session number k: ids[start[k] .. start[k + 1]), numbers inside the segment

    ListBySession(const Segment& s, const ListB& b)
        : all(s.cols->session_events()), start(s.session->values.size() + 1, 0), ids(b.n) {
        for (size_t i = 0; i < b.n; i++)
            start[s.session_of(b.ids[i] - s.base) + 1]++;
        for (size_t k = 1; k < start.size(); k++)
            start[k] += start[k - 1];
        std::vector<u32> at(start.begin(), start.end() - 1);
        for (size_t i = 0; i < b.n; i++)
            ids[at[s.session_of(b.ids[i] - s.base)]++] = (u32)(b.ids[i] - s.base);
    }
    u64 nearest(const Segment& s, const NearOptions& o, u64 d, int direction) const {
        const u32 session = s.session_of(d);
        const u32 *const a = ids.data() + start[session], *const e = ids.data() + start[session + 1];
        if (!session || a == e)
            return NONE;
        const u32* x = direction > 0 ? std::upper_bound(a, e, (u32)d) : std::lower_bound(a, e, (u32)d);
        if (direction > 0 ? x == e : x == a)
            return NONE;
        const Stretch y(all, session, d);
        const u64 steps = std::min(o.within, y.left(direction));
        const u32 last = direction > 0 ? y.at[steps] : *(y.at - steps);  // the farthest event that is close enough
        while (direction > 0 ? x < e : x > a) {
            const u32 c = direction > 0 ? *x++ : *--x;
            if (direction > 0 ? c > last : c < last)
                return NONE;
            if (in_time(s, o, d, c))
                return c;
        }
        return NONE;
    }
};

// B as a test, where sessions are mixed: on the other events of the session.
template <class Test> struct TestBySession {
    const Test& test;
    const SessionEvents& all;

    u64 nearest(const Segment& s, const NearOptions& o, u64 d, int direction) const {
        const u32 session = s.session_of(d);
        if (!session)
            return NONE;
        const Stretch y(all, session, d);
        const u64 steps = std::min(o.within, y.left(direction));
        for (u64 i = 1; i <= steps; i++) {
            const u64 c = direction > 0 ? y.at[i] : *(y.at - i);
            if (!s.deleted(c) && test(c) && in_time(s, o, d, c))
                return c;
        }
        return NONE;
    }
};

// B as a test on the events around d.
template <class Test> struct TestB {
    const Test& test;

    u64 nearest(const Segment& s, const NearOptions& o, u64 d, int direction) const {
        if (!s.session_of(d))
            return NONE;
        const auto [from, to] = s.cols->ses[s.session_of(d)];
        for (u64 apart = 1; apart <= o.within; apart++) {
            if (direction > 0 ? d + apart >= to : d < from + apart)
                return NONE;
            const u64 c = direction > 0 ? d + apart : d - apart;
            if (s.same_session(d, c) && !s.deleted(c) && test(c) && in_time(s, o, d, c))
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
    if (!s.cols->sessions_mixed())
        return after - d <= d - before ? after : before;
    const Stretch y(s.cols->session_events(), s.session_of(d), d);
    return std::lower_bound(y.at, y.end, (u32)after) - y.at <= y.at - std::lower_bound(y.begin, y.at, (u32)before)
               ? after
               : before;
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
        if (!list.n)
            return;
        if (s.session && s.cols->sessions_mixed()) {
            // B by session takes a pass over B; for few A and a short way B is looked up instead
            if ((last - first) * std::min<u64>(options.within, s.size) * 4 >= list.n + s.session->values.size())
                detail::find_partners(s, options, detail::ListBySession(s, list), a.ids, first, last, partner);
            else {
                const auto in_b = [&](u64 d) {
                    return std::binary_search(from, to, s.base + d);
                };
                detail::find_partners(s, options, detail::TestBySession<decltype(in_b)>{in_b, s.cols->session_events()},
                                      a.ids, first, last, partner);
            }
        }
        else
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
        if (s.session && s.cols->sessions_mixed())
            detail::find_partners(s, options, detail::TestBySession<decltype(test)>{test, s.cols->session_events()},
                                  a.ids, first, last, partner);
        else
            detail::find_partners(s, options, detail::TestB<decltype(test)>{test}, a.ids, first, last, partner);
    });
    return detail::kept(a.ids, partner, options.absent);
}
}  // namespace ilogs_search::audit
