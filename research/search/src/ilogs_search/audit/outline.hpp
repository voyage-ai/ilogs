// outline: a session, or a range of its events, in a fixed number of lines. If the events fit, one line each; if not,
// one line per stretch of events, with what happened in it, so that the reader can ask for a stretch again.
#pragma once
#include "audit/show.hpp"
#include <map>
namespace ilogs_search::audit {
struct Counted {
    std::string_view name;
    u64 events = 0;
};

// What happened in a range of events: enough to decide where to look.
struct Tally {
    u64 events = 0;
    u64 errors = 0;
    u64 bytes = 0;
    u64 time_from = 0;  // 0: no event has a time
    u64 time_to = 0;
    std::map<u32, u64> roles;
    std::map<u32, u64> tools;
    std::map<u32, u64> error_tools;

    void add(const Segment& s, u64 d) {
        events++;
        bytes += s.bytes_of(d);
        const u64 time = s.time_of(d);
        if (time) {
            time_from = time_from ? std::min(time_from, time) : time;
            time_to = std::max(time_to, time);
        }
        const u32 tool = s.tool ? s.tool->at(d) : 0;
        if (s.role)
            roles[s.role->at(d)]++;
        if (tool)
            tools[tool]++;
        if (s.is_error(d)) {
            errors++;
            error_tools[tool]++;
        }
    }
};

inline std::vector<Counted> most_frequent(const std::map<u32, u64>& counts, const Col* col, size_t most) {
    std::vector<Counted> out;
    for (const auto& [code, n] : counts)
        out.push_back({col ? std::string_view(col->values[code]) : std::string_view(), n});
    std::stable_sort(out.begin(), out.end(), [](const Counted& x, const Counted& y) { return x.events > y.events; });
    if (out.size() > most)
        out.resize(most);
    return out;
}

struct OutlineLine {
    u64 first = 0;  // events of the index
    u64 last = 0;
    u64 events = 0;
    u64 errors = 0;
    u64 seconds = 0;
    std::vector<Counted> tools;
    Shown start;  // fields and gist of the first event (the only one, at the level of events)
};

struct Outline {
    std::string_view session;
    std::string_view source;
    u64 first = 0;
    u64 last = 0;
    Tally all;
    std::vector<Counted> roles;
    std::vector<Counted> tools;
    std::vector<Counted> error_tools;
    bool per_event = false;
    std::vector<OutlineLine> lines;
};

namespace detail {
// The live events of the range that belong to the session, in order.
inline std::vector<u64> members(const Segment& s, u64 from, u64 to, u32 session) {
    std::vector<u64> out;
    for (u64 d = from; d < to; d++) {
        if (s.session_of(d) == session && !s.deleted(d))
            out.push_back(d);
    }
    return out;
}

// Where stretches begin: `lines` equal parts, each start moved to an event of the user when one is near, because a
// new instruction is where a reader would cut.
inline std::vector<size_t> stretch_starts(const Segment& s, const std::vector<u64>& events, size_t lines) {
    std::vector<size_t> starts;
    const size_t n = events.size();
    const size_t reach = n / (4 * lines);
    for (size_t k = 0; k < lines; k++) {
        size_t at = k * n / lines;
        for (size_t step = 0; k > 0 && step <= reach && s.role; step++) {
            if (at + step < n && s.role->at(events[at + step]) == s.role_user) {
                at += step;
                break;
            }
            if (step <= at && s.role->at(events[at - step]) == s.role_user) {
                at -= step;
                break;
            }
        }
        if (starts.empty() || at > starts.back())
            starts.push_back(at);
    }
    return starts;
}
}  // namespace detail

// Events [from, to) of segment `s` (numbers inside it) that belong to the session of event `from`. skip: events of the
// index, ascending, that the numbers of the whole do not count (copied history); the lines have them.
inline Outline outline(const Segment& s, u64 from, u64 to, size_t max_lines, size_t width, int threads,
                       const std::vector<u64>& skip = {}) {
    Outline o;
    max_lines = std::max<size_t>(1, max_lines);
    const u32 session = s.session_of(from);
    const std::vector<u64> events = detail::members(s, from, to, session);
    if (events.empty())
        throw std::runtime_error("no events in this range");
    o.session = value_at(s.session, from);
    o.source = value_at(s.source, events[0]);
    o.first = s.base + events.front();
    o.last = s.base + events.back();
    o.per_event = events.size() <= max_lines;
    const std::vector<size_t> starts =
        o.per_event ? std::vector<size_t>() : detail::stretch_starts(s, events, max_lines);
    const size_t lines = o.per_event ? events.size() : starts.size();
    o.lines.resize(lines);
    std::vector<u64> shown(lines);
    for (size_t k = 0; k < lines; k++) {
        const size_t a = o.per_event ? k : starts[k];
        const size_t e = o.per_event ? k + 1 : k + 1 < lines ? starts[k + 1] : events.size();
        Tally part;
        for (size_t i = a; i < e; i++) {
            part.add(s, events[i]);
            if (skip.empty() || !std::binary_search(skip.begin(), skip.end(), s.base + events[i]))
                o.all.add(s, events[i]);
        }
        OutlineLine& line = o.lines[k];
        line.first = s.base + events[a];
        line.last = s.base + events[e - 1];
        line.events = part.events;
        line.errors = part.errors;
        line.seconds = part.time_to - part.time_from;
        if (!o.per_event)
            line.tools = most_frequent(part.tools, s.tool, 3);
        shown[k] = line.first;
    }
    Segments one;
    one.list.push_back(s);
    one.size = s.base + s.size;
    ShowOptions show;
    show.width = width;
    show.threads = threads;
    std::vector<Shown> gists = show_events(one, shown, nullptr, show);
    for (size_t k = 0; k < lines; k++)
        o.lines[k].start = std::move(gists[k]);
    o.roles = most_frequent(o.all.roles, s.role, 8);
    o.tools = most_frequent(o.all.tools, s.tool, 8);
    o.error_tools = most_frequent(o.all.error_tools, s.tool, 5);
    return o;
}
}  // namespace ilogs_search::audit
