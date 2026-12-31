// The calls of sessions that go on in later segments, linked over all of them. A swarm adds its logs all the time, so a
// call can be in one segment and its result in the next, which calls.bin of either does not know.
//
// Every segment links its own calls and keeps its open ends in calls.bin (sessions.py, _ends). Here the ends are
// joined, the oldest segment first, without a look at any text:
// - A result without a call before it in its segment belongs to the last call of the session with its id that had none
// in its
//   own segment; without an id, to the next call of the last event with calls that waits for one.
// - A call without a result is known again in a later segment by its id, name and arguments: the program that runs it
// says it a
//   second time, say. It counts once, where it is first.
// - Nothing else goes over a border: a call that has its result in its segment is not changed by a later one.
// So the answer depends on the segments alone, not on what was asked before. What is known stays for the next question,
// which then takes only the new segments; when segments were merged, all begins again.
#pragma once
#include "audit/places.hpp"
#include <unordered_map>
namespace ilogs_search::audit {
class AcrossSession {
public:
    struct Call {
        u64 event, hash, result = NONE;
        bool failed = false;
    };
    struct Numbers {
        u64 calls = 0, failed = 0, open = 0, distinct = 0, top_same = 0;
        u64 longest_repeat = 0, repeat_event = NONE, failed_repeat = 0, failed_event = NONE;
    };
    std::vector<Call> calls;  // in the order of the log
    size_t segments = 0;      // those of the index before this one are in it

    void late_result(u64 event, u64 id, bool failed) {
        fresh_ = false;
        if (id) {
            if (const auto x = open_.find(id); x != open_.end())
                answer(calls[x->second], event, failed);
            return;
        }
        for (const auto& [call, wait] : waiting_)
            if (wait == came_)
                answer(calls[call], event, failed);
        came_++;
    }
    // the first call of a segment: results without an id belong to its calls from now on
    void begin() {
        begins_ = calls.size();
        waiting_.clear();
        came_ = 0;
    }
    // id, wait: of a call without a result in its segment (CallTable::Ends)
    void add(const Call& c, u32 mark, u64 id, u32 wait) {
        fresh_ = false;
        const u64 said = c.hash ^ mark * 0x9E3779B97F4A7C15ull;
        if (const auto x = said_.find(said); mark && x != said_.end() && x->second < begins_) {
            if (c.result != NONE)
                answer(calls[x->second], c.result, c.failed);
            return;
        }
        if (id)
            open_[id] = said_[said] = (u32)calls.size();
        if (wait != NO_EVENT)
            waiting_.push_back({(u32)calls.size(), wait});
        calls.push_back(c);
    }
    const Numbers& numbers() const {
        if (!fresh_) {
            numbers_ = counted();
            fresh_ = true;
        }
        return numbers_;
    }

private:
    std::unordered_map<u64, u32> open_;         // id -> the call that had no result in its segment
    std::unordered_map<u64, u32> said_;         // name, arguments and 31 bits of the id -> the same call
    size_t begins_ = 0;                         // the calls before this one are of earlier segments
    std::vector<std::pair<u32, u32>> waiting_;  // (call, results without an id before its own)
    u64 came_ = 0;                              // results without an id since then, in later segments
    mutable Numbers numbers_;
    mutable bool fresh_ = false;

    // a call can have several results (the end of the command, then the message to the model): one failure counts
    static void answer(Call& c, u64 event, bool failed) {
        if (c.result == NONE)
            c.result = event;
        c.failed |= failed;
    }
    Numbers counted() const {
        Numbers n;
        n.calls = calls.size();
        std::unordered_map<u64, u64> same;
        for (const Call& c : calls)
            n.top_same = std::max(n.top_same, ++same[c.hash]);
        n.distinct = same.size();
        u64 row = 0, bad = 0, row_event = 0, bad_event = 0;
        for (size_t i = 0; i < calls.size(); i++) {
            const Call& c = calls[i];
            n.failed += c.failed;
            n.open += c.result == NONE;
            const bool same = i && calls[i - 1].hash == c.hash;
            if (!same)
                row = 0;
            if (!row++)
                row_event = c.event;
            if (!same || !c.failed)
                bad = 0;
            if (c.failed && !bad++)
                bad_event = c.event;
            if (row > n.longest_repeat)
                n.longest_repeat = row, n.repeat_event = row_event;
            if (bad > n.failed_repeat)
                n.failed_repeat = bad, n.failed_event = bad_event;
        }
        return n;
    }
};

class AcrossCalls {
public:
    // the events of a session in one segment
    template <class F> static void each_event(const Segments& segments, const SessionPlaces::At& at, F f) {
        const Segment& s = segments.list[at.segment];
        const auto [first, end] = s.cols->ses[at.code];
        if (s.cols->sessions_mixed()) {
            const SessionEvents& all = s.cols->session_events();
            const u32* const e = all.events.data() + all.start[at.code + 1];
            for (const u32* x = all.events.data() + all.start[at.code]; x < e; x++)
                f(s.base + *x);
        } else {
            for (u64 d = first; d < end; d++)
                if (s.session_of(d) == at.code)
                    f(s.base + d);
        }
    }

    // Joins what is new since the last time. False: a segment has no session files
    bool update(const Index& ix, const Segments& segments, const SessionPlaces& places) {
        for (const Segment& s : segments.list)
            if (!s.calls || !s.session || !s.cols->session_files->sessions)
                return false;
        size_t same = 0;
        while (same < serials_.size() && same < ix.cols.size() && serials_[same] == ix.cols[same]->serial)
            same++;
        if (same < serials_.size()) {
            serials_.clear();
            sessions_.clear();
        }
        for (size_t i = serials_.size(); i < ix.cols.size(); i++)
            serials_.push_back(ix.cols[i]->serial);
        for (const auto& [name, all] : places.all) {
            AcrossSession& s = sessions_[std::string(name)];
            for (auto at = std::partition_point(all.begin(), all.end(),
                                                [&](const auto& p) { return p.segment < s.segments; });
                 at < all.end(); at++)
                join(s, segments, *at);
        }
        return true;
    }
    // the session if it is in several segments; null also if one of them is of an older version, without the open ends
    const AcrossSession* of(const Segments& segments, const SessionPlaces& places, const std::string& name) const {
        const auto* const all = places.of(name);
        const auto x = sessions_.find(name);
        if (!all || x == sessions_.end())
            return nullptr;
        for (const auto& at : *all)
            if (!segments.list[at.segment].calls->ends)
                return nullptr;
        return &x->second;
    }

    // The sessions with `least` failed calls one after another. skip: events whose calls do not count, ascending;
    // deleted ones do not either. Sessions that are not linked are all named
    std::vector<std::string> failed_rows(const Segments& segments, const SessionPlaces& places,
                                         const std::vector<u64>& skip, u64 least, int threads) const {
        const auto counts = [&](const Segment& s, u64 d) {
            return !s.deleted(d) && !std::binary_search(skip.begin(), skip.end(), s.base + d);
        };
        std::vector<std::string> out;
        for (const auto& [name, all] : places.all) {
            const AcrossSession* const s = of(segments, places, std::string(name));
            u64 row = 0;
            bool found = !s;
            for (size_t i = 0; s && i < s->calls.size() && !found; i++) {
                const auto& c = s->calls[i];
                const Segment& g = segments.of(c.event);
                if (c.failed || counts(g, c.event - g.base))
                    row = !c.failed ? 0 : row + counts(g, c.event - g.base);
                found = row >= least;
            }
            if (found)
                out.push_back(std::string(name));
        }
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (size_t i = 0; i < segments.list.size(); i++) {
            const Segment& s = segments.list[i];
            std::vector<u64> row(s.cols->ses.size()), best(row.size());
            s.calls->each(0, s.size, [&](const CallTable::Call& c) {
                const u32 code = s.session_of(c.event);
                if (code && counts(s, c.event)) {
                    row[code] = c.failed ? row[code] + 1 : 0;
                    best[code] = std::max(best[code], row[code]);
                }
            });
            for (size_t code = 1; code < best.size(); code++) {
                if (best[code] < least || places.of(s.session->values[code]))
                    continue;
#pragma omp critical(failed_rows)
                out.push_back(std::string(s.session->values[code]));
            }
        }
        return out;
    }

private:
    std::unordered_map<std::string, AcrossSession> sessions_;
    std::vector<u64> serials_;  // of the segments that are in it

    static void join(AcrossSession& s, const Segments& segments, const SessionPlaces::At& at) {
        const Segment& g = segments.list[at.segment];
        const CallTable::Ends& ends = g.calls->ends;
        s.segments = at.segment + 1;
        if (!ends)
            return;  // `of` does not give it
        const auto mine = [&](const u32* events, u64 n) {
            const auto before = [&](u32 e, u32 code) {
                return g.session_of(e) < code;
            };
            const auto after = [&](u32 code, u32 e) {
                return code < g.session_of(e);
            };
            return std::pair(std::lower_bound(events, events + n, at.code, before) - events,
                             std::upper_bound(events, events + n, at.code, after) - events);
        };
        const auto [a, b] = mine(ends.late_event, ends.late);
        for (auto i = a; i < b; i++)
            s.late_result(g.base + ends.late_event[i], ends.late_id[i], ends.late_failed[i]);
        auto open = mine(ends.open_event, ends.open).first;
        bool first = true;
        each_event(segments, at, [&](u64 event) {
            const u64 d = event - g.base;
            if (!g.calls->calls(d))
                return;
            if (first)
                s.begin();
            first = false;
            g.calls->each(d, d + 1, [&](const CallTable::Call& c) {
                const bool is_open = c.result == NO_EVENT && open < (ptrdiff_t)ends.open;
                s.add({event, c.hash, c.result == NO_EVENT ? NONE : g.base + c.result, c.failed}, c.mark,
                      is_open ? ends.open_id[open] : 0, is_open ? ends.open_wait[open] : NO_EVENT);
                open += is_open;
            });
        });
    }
};
}  // namespace ilogs_search::audit
