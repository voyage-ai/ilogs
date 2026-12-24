// order: events in order of time. The index keeps whole seconds, so two events of different sessions in the same second
// have no order from it. Where the text of each starts with a finer time stamp, that decides; where not, the events are
// marked as tied, so that an answer can say "same second" instead of showing an order it does not know.
#pragma once
#include "audit/events.hpp"
#include <algorithm>
#include <string_view>
#include <vector>
namespace ilogs_search::audit {
constexpr u32 NO_FRACTION = ~0u;
constexpr size_t STAMP_WITHIN = 600;  // bytes at the start of an event in which its time stamp is looked for
constexpr u32 NS_PER_SECOND = 1000000000;

// 32 bytes: a query can have millions of events, and they are sorted.
struct Timed {
    u64 time = 0;  // whole seconds since 1970
    u64 event = 0;
    const std::string* session_name = nullptr;  // in the values of its segment; null: the event has no session
    u32 fraction_ns = NO_FRACTION;              // the part of the second that the text gives
    bool tied = false;  // same second as an event of another session, and the text does not settle it

    std::string_view session() const { return session_name ? std::string_view(*session_name) : std::string_view(); }
    // The same name can live in two segments, at two addresses.
    bool same_session(const Timed& o) const { return session_name == o.session_name || session() == o.session(); }
};

inline bool decimal_digit(char c) {
    return c >= '0' && c <= '9';
}

// Up to nine digits from `at` on as the nanoseconds of a second: "25" is 250 ms.
inline u32 nanoseconds_at(std::string_view text, size_t at) {
    u32 value = 0;
    u32 scale = NS_PER_SECOND;
    for (; at < text.size() && decimal_digit(text[at]) && scale > 1; at++) {
        scale /= 10;
        value += (u32)(text[at] - '0') * scale;
    }
    return value;
}

// Do the ten digits before `end` spell `time`? (A time in seconds since 1970 as logs write it.)
inline bool epoch_ends_at(std::string_view text, size_t end, u64 time) {
    if (end < 10)
        return false;
    u64 value = 0;
    for (size_t i = end - 10; i < end; i++) {
        if (!decimal_digit(text[i]))
            return false;
        value = value * 10 + (u64)(text[i] - '0');
    }
    return value == time && (end == 10 || !decimal_digit(text[end - 11]));
}

// Does "mm:ss" end at `end` with the seconds of `time`? (The clock part of a date; minutes and seconds are the same in
// every time zone that logs use.)
inline bool clock_ends_at(std::string_view text, size_t end, u64 time) {
    if (end < 5 || text[end - 3] != ':' || !decimal_digit(text[end - 1]) || !decimal_digit(text[end - 2]) ||
        !decimal_digit(text[end - 4]) || !decimal_digit(text[end - 5]))
        return false;
    const u64 seconds = (u64)(text[end - 2] - '0') * 10 + (u64)(text[end - 1] - '0');
    const u64 minutes = (u64)(text[end - 5] - '0') * 10 + (u64)(text[end - 4] - '0');
    return seconds == time % 60 && minutes == time / 60 % 60;
}

// The part of the second `time` that a time stamp near the start of the text gives: 1939137372.739, 1939137372739 or
// ..T17:16:12.739Z. NO_FRACTION: no such stamp.
inline u32 fraction_of(std::string_view text, u64 time) {
    text = text.substr(0, STAMP_WITHIN);
    for (size_t i = 5; i + 1 < text.size(); i++) {
        const bool point = (text[i] == '.' || text[i] == ',') && decimal_digit(text[i + 1]);
        if (point && (epoch_ends_at(text, i, time) || clock_ends_at(text, i, time)))
            return nanoseconds_at(text, i + 1);
        const bool milliseconds = i >= 10 && i + 3 <= text.size() && decimal_digit(text[i]) &&
                                  decimal_digit(text[i + 1]) && decimal_digit(text[i + 2]) &&
                                  (i + 3 == text.size() || !decimal_digit(text[i + 3]));
        if (milliseconds && epoch_ends_at(text, i, time))
            return nanoseconds_at(text, i);
    }
    return NO_FRACTION;
}

namespace detail {
constexpr size_t SETTLE_MOST = 512;  // events of one call whose text is read for a finer time; the rest stay tied
constexpr size_t MISS_COSTS = 64;    // a text without a finer time counts as so many: such logs are given up soon

inline bool by_second(const Timed& x, const Timed& y) {
    return x.time != y.time ? x.time < y.time : x.event < y.event;
}

inline bool one_session(const Timed* from, const Timed* to) {
    for (const Timed* x = from + 1; x < to; x++) {
        if (!x->same_session(*from))
            return false;
    }
    return true;
}

// Orders the events [from, to) of one second by the finer stamps of their text, or marks them as tied.
// `budget`: how many more events may be read. The histories that need an order are short (a file, a branch); a set of
// a million events is not read for it.
inline void settle_second(const Segments& segments, Timed* from, Timed* to, size_t& budget) {
    std::string own;
    bool all = (size_t)(to - from) <= budget;
    for (Timed* x = from; all && x < to; x++) {
        const Segment& s = segments.of(x->event);
        x->fraction_ns = fraction_of(text_of(s, x->event - s.base, own), x->time);
        all = x->fraction_ns != NO_FRACTION;
        budget -= std::min(budget, all ? (size_t)1 : MISS_COSTS);
    }
    if (!all) {
        for (Timed* x = from; x < to; x++)
            x->tied = true;
        return;
    }
    std::sort(from, to, [](const Timed& x, const Timed& y) {
        return x.fraction_ns != y.fraction_ns ? x.fraction_ns < y.fraction_ns : x.event < y.event;
    });
}

// Settles every second of [from, to), which is ordered by second and holds whole seconds only.
inline void settle(const Segments& segments, Timed* from, Timed* to) {
    size_t budget = SETTLE_MOST;
    while (from < to) {
        Timed* end = from + 1;
        while (end < to && end->time == from->time)
            end++;
        if (end - from > 1 && !one_session(from, end))
            settle_second(segments, from, end, budget);
        from = end;
    }
}

// The events `ids` (ascending) that have a time, not ordered; the others are counted in `untimed`.
inline std::vector<Timed> with_time(const Segments& segments, const std::vector<u64>& ids, u64& untimed) {
    std::vector<Timed> timed;
    untimed = 0;
    for_each_segment(segments, ids, [&](const Segment& s, size_t a, size_t e) {
        for (size_t i = a; i < e; i++) {
            const u64 d = ids[i] - s.base;
            const u64 time = s.time_of(d);
            if (!time) {
                untimed++;
                continue;
            }
            timed.push_back({time, ids[i], s.session ? &s.session->values[s.session->at(d)] : nullptr});
        }
    });
    return timed;
}
}  // namespace detail

// The events `ids` (ascending) in order of time; those without a time are left out and counted in `untimed`.
// Events of one session keep the order of the log.
inline std::vector<Timed> in_order_of_time(const Segments& segments, const std::vector<u64>& ids, u64& untimed) {
    std::vector<Timed> timed = detail::with_time(segments, ids, untimed);
    std::sort(timed.begin(), timed.end(), detail::by_second);
    detail::settle(segments, timed.data(), timed.data() + timed.size());
    return timed;
}

// The same order, but only the places [offset, offset + limit) of it: a page of a long list. Sorts no more than the
// page, and settles the seconds of the page together with the events outside it that share its first or last second.
inline std::vector<Timed> page_in_order_of_time(const Segments& segments, const std::vector<u64>& ids, size_t offset,
                                                size_t limit, u64& untimed) {
    std::vector<Timed> timed = detail::with_time(segments, ids, untimed);
    const size_t from = std::min(offset, timed.size());
    const size_t to = from + std::min(limit, timed.size() - from);
    if (from == to)
        return {};
    std::nth_element(timed.begin(), timed.begin() + from, timed.end(), detail::by_second);
    std::partial_sort(timed.begin() + from, timed.begin() + to, timed.end(), detail::by_second);
    const u64 first_second = timed[from].time;
    const u64 last_second = timed[to - 1].time;
    std::vector<Timed> span;  // all events of the seconds that the page touches
    for (size_t i = 0; i < from; i++) {
        if (timed[i].time == first_second)
            span.push_back(timed[i]);
    }
    const size_t before = span.size();
    span.insert(span.end(), timed.begin() + from, timed.begin() + to);
    for (size_t i = to; i < timed.size(); i++) {
        if (timed[i].time == last_second)
            span.push_back(timed[i]);
    }
    std::sort(span.begin(), span.end(), detail::by_second);
    detail::settle(segments, span.data(), span.data() + span.size());
    return {span.begin() + before, span.begin() + before + (to - from)};
}
}  // namespace ilogs_search::audit
