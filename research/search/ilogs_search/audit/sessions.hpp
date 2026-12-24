// One row per session, computed from the fields of its events: how long it is, how many errors and tool calls, when it
// ran. This is the slow way (all events of the index are read once), for an index without sess.bin; with that file the
// rows come from it (AllSessions in ../sessions.hpp) and hold more.
#pragma once
#include "audit/segments.hpp"
#include "core/crew.hpp"
#include <unordered_map>
namespace ilogs_search::audit {
struct ScannedSession {
    std::string_view name;
    std::string_view source;
    u64 first = NONE;  // its first event
    u64 last = 0;
    u64 events = 0;
    u64 errors = 0;
    u64 calls = 0;  // events that call a tool
    u64 bytes = 0;
    u64 time_from = 0;
    u64 time_to = 0;
    u64 longest_repeat = 0;  // the same call so many times in a row; 0 without calls.bin

    void merge(const ScannedSession& o) {
        if (o.first < first)
            source = o.source;
        first = std::min(first, o.first);
        last = std::max(last, o.last);
        events += o.events;
        errors += o.errors;
        calls += o.calls;
        bytes += o.bytes;
        time_from = time_from && o.time_from ? std::min(time_from, o.time_from) : std::max(time_from, o.time_from);
        time_to = std::max(time_to, o.time_to);
        longest_repeat = std::max(longest_repeat, o.longest_repeat);
    }
};

struct ScannedSessions {
    bool has_calls = false;
    std::vector<ScannedSession> rows;
};

inline ScannedSession session_row(const Segment& s, u32 code) {
    ScannedSession row;
    row.name = s.session->values[code];
    const auto [from, to] = s.cols->ses[code];
    u64 last_call = 0;
    u64 repeat = 0;
    for (u64 d = from; d < to; d++) {
        if (s.session->at(d) != code || s.deleted(d))
            continue;  // the events of a session are consecutive as a rule, not always
        if (row.first == NONE) {
            row.first = s.base + d;
            row.source = s.source ? std::string_view(s.source->values[s.source->at(d)]) : std::string_view();
        }
        row.last = s.base + d;
        row.events++;
        row.errors += s.is_error(d);
        row.calls += s.tool && s.tool->at(d) != 0 && !(s.role && s.role->at(d) == s.role_tool);
        row.bytes += s.bytes_of(d);
        const u64 time = s.time_of(d);
        if (time) {
            row.time_from = row.time_from ? std::min(row.time_from, time) : time;
            row.time_to = std::max(row.time_to, time);
        }
        const u64 call = s.call_of(d);
        if (!call)
            continue;  // events between two calls (results, messages) do not end a run of equal calls
        repeat = call == last_call ? repeat + 1 : 1;
        last_call = call;
        row.longest_repeat = std::max(row.longest_repeat, repeat);
    }
    return row;
}

inline ScannedSessions session_table(const Segments& segments, int threads) {
    ScannedSessions table;
    std::unordered_map<std::string_view, size_t> by_name;  // a session can have events in several segments
    for (const Segment& s : segments.list) {
        if (!s.session)
            continue;
        table.has_calls |= s.calls != nullptr;
        const size_t n = s.session->values.size();
        std::vector<ScannedSession> rows(n);
        parallel_for(std::max(1, threads), n, 64, [&](size_t a, size_t e, int) {
            for (size_t code = std::max<size_t>(a, 1); code < e; code++)
                rows[code] = session_row(s, (u32)code);  // code 0: no session
        });
        for (size_t code = 1; code < n; code++) {
            if (!rows[code].events)
                continue;
            const auto [it, fresh] = by_name.emplace(rows[code].name, table.rows.size());
            if (fresh)
                table.rows.push_back(rows[code]);
            else
                table.rows[it->second].merge(rows[code]);
        }
    }
    return table;
}
}  // namespace ilogs_search::audit
