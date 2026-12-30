// group: the events of a query per value of a field (session, tool, role, a time step, the call hash), with what an
// auditor asks next: how many, the first and the last, who said it first and who only saw it.
#pragma once
#include "audit/events.hpp"
#include "audit/order.hpp"
#include "core/crew.hpp"
#include <memory>
#include <mutex>
#include <unordered_map>
namespace ilogs_search::audit {
// An event with its time, ordered by time. Events without a time come after all that have one, in event order.
struct Moment {
    u64 event = NONE;
    u64 time = 0;  // seconds since 1970, 0: the log gives none

    bool before(const Moment& o) const {
        if (o.event == NONE)
            return event != NONE;
        if (event == NONE)
            return false;
        const u64 mine = time ? time : ~0ULL;
        const u64 theirs = o.time ? o.time : ~0ULL;
        return mine != theirs ? mine < theirs : event < o.event;
    }
};

struct GroupStats {
    u64 events = 0;
    u64 first = NONE;  // smallest and largest event number
    u64 last = 0;
    Moment earliest;  // by time, among the events that have one
    Moment latest;
    Moment said;  // first event written by the assistant: a message or a tool call
    Moment seen;  // first event that the agent read: a tool result or a message of the user
    u64 said_events = 0;
    u64 seen_events = 0;

    void add(u64 event, u64 time, bool is_said, bool is_seen) {
        events++;
        first = std::min(first, event);
        last = std::max(last, event);
        const Moment m{event, time};
        if (time && m.before(earliest))
            earliest = m;
        if (time && (latest.event == NONE || time > latest.time || (time == latest.time && event > latest.event)))
            latest = m;
        if (is_said) {
            said_events++;
            if (m.before(said))
                said = m;
        }
        if (is_seen) {
            seen_events++;
            if (m.before(seen))
                seen = m;
        }
    }
    void merge(const GroupStats& o) {
        events += o.events;
        first = std::min(first, o.first);
        last = std::max(last, o.last);
        if (o.earliest.before(earliest))
            earliest = o.earliest;
        if (o.latest.event != NONE && (latest.event == NONE || o.latest.time > latest.time ||
                                       (o.latest.time == latest.time && o.latest.event > latest.event)))
            latest = o.latest;
        if (o.said.before(said))
            said = o.said;
        if (o.seen.before(seen))
            seen = o.seen;
        said_events += o.said_events;
        seen_events += o.seen_events;
    }
};

struct GroupKey {
    enum Kind { NAMED, NUMBER, CALL } kind = NAMED;
    std::string field;
    u64 step = 1;  // of a number field: values are grouped in steps of this size
};

struct GroupResult {
    u64 events = 0;
    u64 groups = 0;  // all groups, also those that `limit` left out
    bool named = true;
    std::vector<std::string> names;  // of the rows, when the field has names
    std::vector<u64> numbers;        // else: the value (the start of its step)
    std::vector<GroupStats> rows;
};

enum class GroupOrder { COUNT, FIRST, KEY };

namespace detail {
// The groups of one segment by the code of their value. Codes of a field with names are small numbers: a plain array
// finds the group then, which is what makes many groups cheap. Other keys (numbers, call hashes) go through a map.
struct GroupTable {
    std::vector<u32> slot_of_code;  // of a field with names: the group of every code, ~0u: none yet
    std::vector<u32> slots;         // else a hash table of groups (number + 1, 0: free); its size is a power of 2
    std::vector<u64> codes;
    std::vector<GroupStats> stats;

    // codes_bound: how many codes the field has (0: not known); events: how many events will be added
    GroupTable(u64 codes_bound, size_t events) {
        const bool dense =
            codes_bound && codes_bound <= std::max<u64>(4096, 8 * events);  // else filling the array costs more
        if (dense)
            slot_of_code.assign(codes_bound, ~0u);
        else
            slots.assign(1024, 0);
    }
    GroupStats& at(u64 code) {
        if (!slot_of_code.empty()) {
            u32& slot = slot_of_code[code];
            if (slot == ~0u)
                slot = add(code);
            return stats[slot];
        }
        if (2 * (codes.size() + 1) > slots.size())
            grow();
        u32& slot = slots[place_of(code)];
        if (!slot)
            slot = add(code) + 1;
        return stats[slot - 1];
    }
    void merge(const GroupTable& o) {
        for (size_t i = 0; i < o.codes.size(); i++)
            at(o.codes[i]).merge(o.stats[i]);
    }

private:
    u32 add(u64 code) {
        codes.push_back(code);
        stats.emplace_back();
        return (u32)codes.size() - 1;
    }
    // the slot of the code, or the free one where it belongs
    size_t place_of(u64 code) const {
        size_t i = (code * 0x9E3779B97F4A7C15ULL) >> 20 & (slots.size() - 1);
        while (slots[i] && codes[slots[i] - 1] != code)
            i = (i + 1) & (slots.size() - 1);
        return i;
    }
    void grow() {
        slots.assign(4 * slots.size(), 0);
        for (size_t k = 0; k < codes.size(); k++)
            slots[place_of(codes[k])] = (u32)k + 1;
    }
};

// The key column of one segment. Without it all its events have the name "", as events without the field have in other
// segments. A number they do not have: they are in no group. Throws when no segment has the field.
struct KeyReader {
    const Segment& segment;
    const GroupKey& key;
    const Col* col = nullptr;

    // any: the field in some segment
    KeyReader(const Segment& s, const GroupKey& k, const Col* any) : segment(s), key(k) {
        if (key.kind == GroupKey::CALL) {
            if (!segment.calls)
                throw std::runtime_error(
                    "not in these logs: call (a segment has no calls.bin; ilogs_search/builders/sessions.py makes it)");
            return;
        }
        col = column(*segment.cols, key.field.c_str());
        if (!any)
            throw std::runtime_error("no field " + key.field);
        if ((key.kind == GroupKey::NAMED) != !any->values.empty())
            throw std::runtime_error("field " + key.field + (any->values.empty() ? " holds numbers" : " holds names"));
    }
    // false: the event belongs to no group (it calls no tool, or has no such number)
    bool read(u64 d, u64& code) const {
        if (key.kind == GroupKey::CALL) {
            code = segment.call_of(d);
            return code != 0;
        }
        if (!col) {
            code = 0;
            return key.kind == GroupKey::NAMED;
        }
        code = key.kind == GroupKey::NUMBER ? col->at(d) / key.step : col->at(d);
        return true;
    }
};

inline void tally_stretch(const Segment& s, const KeyReader& reader, const u64* ids, size_t n, GroupTable& out) {
    u64 last_code = NONE;
    GroupStats* last = nullptr;  // events of a session follow each other: mostly the same group as before
    for (size_t i = 0; i < n; i++) {
        const u64 d = ids[i] - s.base;
        u64 code = 0;
        if (!reader.read(d, code))
            continue;
        if (code != last_code) {
            last = &out.at(code);
            last_code = code;
        }
        const u32 role = s.role ? s.role->at(d) : 0;
        last->add(ids[i], s.time_of(d), role == s.role_assistant, role == s.role_tool || role == s.role_user);
    }
}

inline GroupTable tally_segment(const Segment& s, const GroupKey& key, const Col* any, const u64* ids, size_t n,
                                int threads) {
    const KeyReader reader(s, key, any);
    const u64 codes = key.kind != GroupKey::NAMED ? 0 : reader.col ? reader.col->values.size() : 1;
    constexpr size_t STEP = 1 << 15;
    GroupTable all(codes, n);
    if (n <= 2 * STEP || threads <= 1) {
        tally_stretch(s, reader, ids, n, all);
        return all;
    }
    std::vector<std::unique_ptr<GroupTable>> own(threads);  // one table per thread, merged at the end
    parallel_for(threads, n, STEP, [&](size_t a, size_t e, int id) {
        if (!own[id])
            own[id] = std::make_unique<GroupTable>(codes, n);
        tally_stretch(s, reader, ids + a, e - a, *own[id]);
    });
    for (const auto& part : own) {
        if (part)
            all.merge(*part);
    }
    return all;
}
}  // namespace detail

inline bool row_before(GroupOrder order, const GroupStats& a, const GroupStats& b, u64 key_a, u64 key_b) {
    if (order == GroupOrder::COUNT && a.events != b.events)
        return a.events > b.events;
    if (order == GroupOrder::KEY)
        return key_a < key_b;
    const Moment ma = a.earliest.event != NONE ? a.earliest : Moment{a.first, 0};
    const Moment mb = b.earliest.event != NONE ? b.earliest : Moment{b.first, 0};
    return ma.before(mb);
}

inline GroupResult group(const Segments& segments, const EventSet& set, const GroupKey& key, GroupOrder order,
                         size_t limit, int threads) {
    GroupResult result;
    result.named = key.kind == GroupKey::NAMED;
    std::vector<GroupStats> rows;
    std::vector<std::string_view> names;
    std::vector<u64> numbers;
    std::unordered_map<std::string_view, size_t> by_name;  // a value can occur in several segments
    std::unordered_map<u64, size_t> by_number;
    const bool one_segment = segments.list.size() == 1;  // then a code is a group: no need to compare names
    const Col* any = nullptr;  // the field in the first segment that has it
    for (size_t i = 0; !any && key.kind != GroupKey::CALL && i < segments.list.size(); i++)
        any = column(*segments.list[i].cols, key.field.c_str());
    for_each_segment(segments, set.ids, [&](const Segment& s, size_t a, size_t e) {
        detail::GroupTable part = detail::tally_segment(s, key, any, set.ids.data() + a, e - a, threads);
        const Col* col = result.named ? column(*s.cols, key.field.c_str()) : nullptr;
        for (size_t i = 0; i < part.codes.size(); i++) {
            const u64 code = part.codes[i];
            const GroupStats& stats = part.stats[i];
            result.events += stats.events;
            size_t at = rows.size();
            if (result.named) {
                const std::string_view name = col ? col->values[code] : std::string_view();
                if (!one_segment) {
                    const auto [it, fresh] = by_name.emplace(name, at);
                    at = it->second;
                }
                if (at == rows.size())
                    names.push_back(name);
            } else {
                const u64 value = key.kind == GroupKey::NUMBER ? code * key.step : code;
                const auto [it, fresh] = by_number.emplace(value, at);
                at = it->second;
                if (fresh)
                    numbers.push_back(value);
            }
            if (at == rows.size())
                rows.emplace_back();
            rows[at].merge(stats);
        }
    });
    result.groups = rows.size();
    std::vector<size_t> rank(rows.size());
    for (size_t i = 0; i < rank.size(); i++)
        rank[i] = i;
    const auto before = [&](size_t x, size_t y) {
        const u64 kx = result.named ? 0 : numbers[x];
        const u64 ky = result.named ? 0 : numbers[y];
        if (row_before(order, rows[x], rows[y], kx, ky))
            return true;
        if (row_before(order, rows[y], rows[x], ky, kx))
            return false;
        return rows[x].first < rows[y].first;  // a fixed order among equals
    };
    const size_t keep = std::min(limit, rank.size());
    std::partial_sort(rank.begin(), rank.begin() + keep, rank.end(), before);
    for (size_t i = 0; i < keep; i++) {
        result.rows.push_back(rows[rank[i]]);
        if (result.named)
            result.names.emplace_back(names[rank[i]]);
        else
            result.numbers.push_back(numbers[rank[i]]);
    }
    return result;
}

// stretches: the events in order of time, as runs of the same session. Shows who acted when and how often the hands
// changed. Events without a time are left out and counted.
struct Stretch {
    std::string_view session;
    u64 events = 0;
    Moment from;
    Moment to;
    bool tied = false;  // holds an event whose order against another session is not known (same second)
};
struct StretchResult {
    u64 events = 0;
    u64 untimed = 0;
    u64 tied = 0;       // events whose order is not known
    u64 stretches = 0;  // all, also those that `limit` left out
    u64 sessions = 0;
    std::vector<Stretch> rows;
};

inline StretchResult stretches(const Segments& segments, const EventSet& set, size_t limit) {
    StretchResult result;
    const std::vector<Timed> timed = in_order_of_time(segments, set.ids, result.untimed);
    result.events = timed.size();
    std::unordered_map<std::string_view, bool> seen;
    for (size_t i = 0; i < timed.size();) {
        size_t j = i;
        bool tied = false;
        while (j < timed.size() && timed[j].same_session(timed[i])) {
            tied |= timed[j].tied;
            result.tied += timed[j].tied;
            j++;
        }
        seen.emplace(timed[i].session(), true);
        if (result.rows.size() < limit)
            result.rows.push_back({timed[i].session(),
                                   j - i,
                                   {timed[i].event, timed[i].time},
                                   {timed[j - 1].event, timed[j - 1].time},
                                   tied});
        result.stretches++;
        i = j;
    }
    result.sessions = seen.size();
    return result;
}
}  // namespace ilogs_search::audit
