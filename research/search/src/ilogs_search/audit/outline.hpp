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

// The codes of a field differ between segments. A value has its code in the first segment with a number per value of
// all segments: there the code itself, later the next free numbers.
struct ValuesOfAll {
    std::vector<std::string_view> values;

    std::vector<u64> add(const Col* col) {
        std::vector<u64> number(col ? col->values.size() : 1);
        for (u32 k = 0; k < number.size(); k++) {
            const std::string_view value = col ? std::string_view(col->values[k]) : std::string_view();
            const auto [x, fresh] = of.emplace(value, values.size());
            if (fresh)
                values.push_back(value);
            number[k] = x->second;
        }
        return number;
    }

private:
    std::unordered_map<std::string_view, u64> of;
};
struct NamesOfAll {
    std::vector<u64> role, tool;  // of a segment: from the code to the number
};

// What happened in a range of events: enough to decide where to look.
struct Tally {
    u64 events = 0;
    u64 errors = 0;
    u64 bytes = 0;
    u64 time_from = 0;  // 0: no event has a time
    u64 time_to = 0;
    std::map<u64, u64> roles;
    std::map<u64, u64> tools;
    std::map<u64, u64> error_tools;

    // n: the segment's numbers of the values
    void add(const Segment& s, u64 d, const NamesOfAll& n) {
        events++;
        bytes += s.bytes_of(d);
        const u64 time = s.time_of(d);
        if (time) {
            time_from = time_from ? std::min(time_from, time) : time;
            time_to = std::max(time_to, time);
        }
        const u32 tool = s.tool ? s.tool->at(d) : 0;
        if (s.role)
            roles[n.role[s.role->at(d)]]++;
        if (tool)
            tools[n.tool[tool]]++;
        if (s.is_error(d)) {
            errors++;
            error_tools[tool ? n.tool[tool] : 0]++;
        }
    }
};

inline std::vector<Counted> most_frequent(const std::map<u64, u64>& counts, const ValuesOfAll& all, size_t most) {
    std::vector<Counted> out;
    for (const auto& [code, n] : counts)
        out.push_back({all.values[code], n});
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
struct Member {
    u32 part;  // number in the list of the segments that have events of the session
    u64 d;     // inside the segment
};
struct Members {
    std::vector<const Segment*> parts;
    std::vector<Member> events;
    const Segment& of(size_t i) const { return *parts[events[i].part]; }
    u64 event(size_t i) const { return of(i).base + events[i].d; }
};

// The live events from `from` to `to` (numbers of the index) that belong to the session of the first, in order, in all
// segments from there on. Without a session they are those of one segment.
inline Members members(const Segments& segments, u64 from, u64 to) {
    Members out;
    const size_t begin = segments.index_of(from), end = segments.index_of(to);
    const Segment& own = segments.list[begin];
    const u32 code = own.session_of(from - own.base);
    const std::string_view name = code ? value_at(own.session, from - own.base) : std::string_view();
    for (size_t i = begin; i <= end; i++) {
        const Segment& s = segments.list[i];
        const u32 session = i == begin ? code : code_of(s.session, name);
        u64 a = from > s.base ? from - s.base : 0, e = std::min(s.size, to + 1 - s.base);
        if (i > begin && (!code || session == Names::NONE || !session))
            continue;
        if (code) {
            a = std::max<u64>(a, s.cols->ses[session].first);
            e = std::min<u64>(e, s.cols->ses[session].second);
        }
        const size_t before = out.events.size();
        const auto take = [&](u64 d) {
            if (!s.deleted(d))
                out.events.push_back({(u32)out.parts.size(), d});
        };
        if (code && s.cols->sessions_mixed()) {
            const SessionEvents& all = s.cols->session_events();
            const u32* const last = all.events.data() + all.start[session + 1];
            for (const u32* x = std::lower_bound(all.events.data() + all.start[session], last, (u32)a);
                 x < last && *x < e; x++)
                take(*x);
        } else {
            for (u64 d = a; d < e; d++)
                if (s.session_of(d) == session)
                    take(d);
        }
        if (out.events.size() > before)
            out.parts.push_back(&s);
    }
    return out;
}

// Where stretches begin: `lines` equal parts, each start moved to an event of the user when one is near, because a
// new instruction is where a reader would cut.
inline std::vector<size_t> stretch_starts(const Members& all, size_t lines) {
    std::vector<size_t> starts;
    const size_t n = all.events.size();
    const auto of_user = [&](size_t i) {
        const Segment& s = all.of(i);
        return s.role && s.role->at(all.events[i].d) == s.role_user;
    };
    const size_t reach = n / (4 * lines);
    for (size_t k = 0; k < lines; k++) {
        size_t at = k * n / lines;
        for (size_t step = 0; k > 0 && step <= reach; step++) {
            if (at + step < n && of_user(at + step)) {
                at += step;
                break;
            }
            if (step <= at && of_user(at - step)) {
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

// The events from `from` to `to` that belong to the session of event `from`, also in later segments. skip: events of
// the index, ascending, that the numbers of the whole do not count (copied history); the lines have them.
inline Outline outline(const Segments& segments, u64 from, u64 to, size_t max_lines, size_t width, int threads,
                       const std::vector<u64>& skip = {}) {
    Outline o;
    max_lines = std::max<size_t>(1, max_lines);
    const detail::Members all = detail::members(segments, from, to);
    const auto& events = all.events;
    if (events.empty())
        throw std::runtime_error("no events in this range");
    ValuesOfAll roles, tools;
    std::vector<NamesOfAll> names;
    for (const Segment* s : all.parts)
        names.push_back({roles.add(s->role), tools.add(s->tool)});
    const Segment& s = all.of(0);
    o.session = value_at(s.session, events[0].d);
    o.source = value_at(s.source, events[0].d);
    o.first = all.event(0);
    o.last = all.event(events.size() - 1);
    o.per_event = events.size() <= max_lines;
    const std::vector<size_t> starts = o.per_event ? std::vector<size_t>() : detail::stretch_starts(all, max_lines);
    const size_t lines = o.per_event ? events.size() : starts.size();
    o.lines.resize(lines);
    std::vector<u64> shown(lines);
    for (size_t k = 0; k < lines; k++) {
        const size_t a = o.per_event ? k : starts[k];
        const size_t e = o.per_event ? k + 1 : k + 1 < lines ? starts[k + 1] : events.size();
        Tally part;
        for (size_t i = a; i < e; i++) {
            part.add(all.of(i), events[i].d, names[events[i].part]);
            if (skip.empty() || !std::binary_search(skip.begin(), skip.end(), all.event(i)))
                o.all.add(all.of(i), events[i].d, names[events[i].part]);
        }
        OutlineLine& line = o.lines[k];
        line.first = all.event(a);
        line.last = all.event(e - 1);
        line.events = part.events;
        line.errors = part.errors;
        line.seconds = part.time_to - part.time_from;
        if (!o.per_event)
            line.tools = most_frequent(part.tools, tools, 3);
        shown[k] = line.first;
    }
    ShowOptions show;
    show.width = width;
    show.threads = threads;
    std::vector<Shown> gists = show_events(segments, shown, nullptr, show);
    for (size_t k = 0; k < lines; k++)
        o.lines[k].start = std::move(gists[k]);
    o.roles = most_frequent(o.all.roles, roles, 8);
    o.tools = most_frequent(o.all.tools, tools, 8);
    o.error_tools = most_frequent(o.all.error_tools, tools, 5);
    return o;
}
}  // namespace ilogs_search::audit
