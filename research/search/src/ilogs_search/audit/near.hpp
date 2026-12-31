// near: the events of A that have (or lack) an event of B close by in the same session. "Close" counts events of the
// session: B is among the next (or last) `within` of them, whatever lies between, also in the next segments of the
// index that have the session. Deleted events count. With `seconds`, B must also be at most so many seconds away by the
// times in the log. B is either a set of events (a query with text) or a test on the fields of an event (a filter),
// which needs no list.
#pragma once
#include "audit/events.hpp"
#include "audit/places.hpp"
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
// Is B close enough in time to A? Events without a time are never close in time.
inline bool in_time(const NearOptions& o, u64 ta, const Segment& s, u64 c) {
    if (o.seconds == NONE)
        return true;
    const u64 tb = s.time_of(c);
    return ta && tb && (ta > tb ? ta - tb : tb - ta) <= o.seconds;
}

// The events of a session in one segment, ascending: numbers that follow each other, or where sessions are mixed a list
struct Track {
    const u32* list = nullptr;
    u64 from = 0, n = 0;
    Track(const Segment& s, u32 session) {
        if (s.cols->sessions_mixed()) {
            const SessionEvents& all = s.cols->session_events();
            list = all.events.data() + all.start[session];
            n = all.start[session + 1] - all.start[session];
        } else {
            from = s.cols->ses[session].first;
            n = s.cols->ses[session].second - from;
        }
    }
    u64 operator[](u64 i) const { return list ? list[i] : from + i; }
    u64 place(u64 d) const { return list ? std::lower_bound(list, list + n, (u32)d) - list : d - from; }
};

// Where nearest() looks: events i, i + direction, .. of a track, `left` of them; event i is `apart` steps from A
struct Way {
    const Segment& s;
    const Track& track;
    u32 session;
    u64 time;  // of A
    int direction;
    u64 i, left;
    u64 step(u64 k) const { return track[direction > 0 ? i + k : i - k]; }
};

constexpr u64 FEW = 64;  // so many events of a session are looked up in B one by one, else B is sorted by session

// B as a sorted list of events; where sessions are mixed, also by session, made when it is first needed.
struct ListB {
    struct BySession {
        mutable std::once_flag once;
        mutable std::vector<u32> start, ids;  // of session number k: ids[start[k] .. start[k + 1])
        void fill(const Segment& s, const u64* a, const u64* e) const {
            start.assign(s.session->values.size() + 1, 0);
            ids.resize(e - a);
            for (const u64* p = a; p < e; p++)
                start[s.session_of(*p - s.base) + 1]++;
            for (size_t k = 1; k < start.size(); k++)
                start[k] += start[k - 1];
            std::vector<u32> at(start.begin(), start.end() - 1);
            for (const u64* p = a; p < e; p++)
                ids[at[s.session_of(*p - s.base)]++] = (u32)(*p - s.base);
        }
    };
    const std::vector<u64>& ids;
    const Segment* first;
    const bool many_a;  // B by session takes a pass over B: at once, or for a long way only
    std::unique_ptr<BySession[]> by_session;
    ListB(const Segments& segments, const std::vector<u64>& ids, u64 a, u64 within)
        : ids(ids), first(segments.list.data()), many_a(a * std::min(within, FEW) * 4 >= ids.size()),
          by_session(new BySession[segments.list.size()]) {}

    // the first event of the ascending list [a, e) on the way that is close enough in time
    template <class T> static u64 among(const T* a, const T* e, u64 base, const NearOptions& o, const Way& w) {
        const u64 begin = w.step(0) + base, end = w.step(w.left - 1) + base;
        for (const T* p = w.direction > 0 ? std::lower_bound(a, e, (T)begin) : std::upper_bound(a, e, (T)begin);
             w.direction > 0 ? p < e : p > a;) {
            const u64 c = w.direction > 0 ? *p++ : *--p;
            if (w.direction > 0 ? c > end : c < end)
                return NONE;
            if (in_time(o, w.time, w.s, c - base))
                return c - base;
        }
        return NONE;
    }

    const BySession& sorted(const Segment& s) const {
        const BySession& b = by_session[&s - first];
        std::call_once(b.once, [&] {
            const u64* const a = std::lower_bound(ids.data(), ids.data() + ids.size(), s.base);
            b.fill(s, a, std::lower_bound(a, ids.data() + ids.size(), s.base + s.size));
        });
        return b;
    }
    // known at once: the session has no B in this segment
    bool none(const Segment& s, u32 session) const {
        if (!many_a || !s.cols->sessions_mixed())
            return false;
        const BySession& b = sorted(s);
        return b.start[session] == b.start[session + 1];
    }

    u64 nearest(const NearOptions& o, const Way& w) const {
        const Segment& s = w.s;
        if (!w.track.list)
            return among(ids.data(), ids.data() + ids.size(), s.base, o, w);
        if (!many_a && w.left <= FEW) {
            const u64* const a = std::lower_bound(ids.data(), ids.data() + ids.size(), s.base);
            const u64* const e = std::lower_bound(a, ids.data() + ids.size(), s.base + s.size);
            for (u64 k = 0; k < w.left && a < e; k++)
                if (const u64 c = w.step(k); std::binary_search(a, e, s.base + c) && in_time(o, w.time, s, c))
                    return c;
            return NONE;
        }
        const BySession& b = sorted(s);
        return among(b.ids.data() + b.start[w.session], b.ids.data() + b.start[w.session + 1], 0, o, w);
    }
};

// B as a test on the events, of every segment.
struct TestB {
    const std::vector<Filt>& tests;
    const Segment* first;

    bool none(const Segment&, u32) const { return false; }
    u64 nearest(const NearOptions& o, const Way& w) const {
        const Filt& f = tests[&w.s - first];
        for (u64 k = 0; k < w.left; k++) {
            const u64 c = w.step(k);
            if (!w.s.deleted(c) && c >= f.d0 && c < f.d1 && f.test(c) && in_time(o, w.time, w.s, c))
                return c;
        }
        return NONE;
    }
};

// The nearest B of event d in one direction, as (event of the index, how far). A session can go on in a later segment:
// its first event there comes after the last one here.
template <class B>
std::pair<u64, u64> partner(const Segments& segments, const SessionPlaces& places, const Segment& a,
                            const NearOptions& o, const B& b, u64 d, int direction) {
    u32 session = a.session_of(d);
    if (!session)
        return {NONE, NONE};
    const u64 time = a.time_of(d);
    u64 apart = 0;  // of the last event looked at
    size_t at = &a - segments.list.data();
    for (bool here = true;; here = false) {
        const Segment& s = segments.list[at];
        if (b.none(s, session) && !places.next(segments, at, session, direction))
            return {NONE, NONE};
        const Track track(s, session);
        const u64 i = here ? track.place(d) + direction : direction > 0 ? 0 : track.n - 1;
        const u64 left = std::min(direction > 0 ? track.n - i : i + 1, o.within - apart);
        if (left) {
            const Way way{s, track, session, time, direction, i, left};
            if (const u64 c = b.nearest(o, way); c != NONE) {
                const u64 j = track.place(c);
                return {s.base + c, apart + 1 + (direction > 0 ? j - i : i - j)};
            }
        }
        apart += left;
        if (apart >= o.within)
            return {NONE, NONE};
        const auto* const next = places.next(segments, at, session, direction);
        if (!next)
            return {NONE, NONE};
        at = next->segment;
        session = next->code;
    }
}

template <class B>
std::vector<u64> find_partners(const Segments& segments, const SessionPlaces& places, const std::vector<u64>& ids,
                               const NearOptions& o, const B& b) {
    std::vector<u64> found(ids.size(), NONE);
    for_each_segment(segments, ids, [&](const Segment& s, size_t first, size_t last) {
        parallel_for(std::max(1, o.threads), last - first, 1 << 14, [&](size_t a, size_t e, int) {
            for (size_t i = first + a; i < first + e; i++) {
                std::pair<u64, u64> after{NONE, NONE}, before{NONE, NONE};
                if (o.order != NearOptions::BEFORE)
                    after = partner(segments, places, s, o, b, ids[i] - s.base, +1);
                if (o.order != NearOptions::AFTER)
                    before = partner(segments, places, s, o, b, ids[i] - s.base, -1);
                found[i] = after.second <= before.second ? after.first : before.first;
            }
        });
    });
    return found;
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

inline NearResult near_set(const Segments& segments, const SessionPlaces& places, const EventSet& a, const EventSet& b,
                           const NearOptions& options) {
    const auto partner = detail::find_partners(segments, places, a.ids, options,
                                               detail::ListB(segments, b.ids, a.ids.size(), options.within));
    return detail::kept(a.ids, partner, options.absent);
}

// tests[i](d): does event d of segment i pass the filter of B?
inline NearResult near_filter(const Segments& segments, const SessionPlaces& places, const EventSet& a,
                              const std::vector<Filt>& tests, const NearOptions& options) {
    const auto partner =
        detail::find_partners(segments, places, a.ids, options, detail::TestB{tests, segments.list.data()});
    return detail::kept(a.ids, partner, options.absent);
}
}  // namespace ilogs_search::audit
