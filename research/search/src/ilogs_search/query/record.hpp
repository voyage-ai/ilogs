// What follows the record (EvRec) of a string in counts.bin. A full record (of a string in CtHeader::full events or
// more) can answer most searches for its newest events under a filter from this one page, without the events' fields.
// The others have only the first and the last part: all rows of their strings are read soon enough.
//
//   where the numbers per class begin, from here (u16; classes.hpp)
//   per event of the record, the newest first: its class, and its time less that of the one before (zigzag)
//   the 10 events with the latest times, the latest first. The time of the first; then
//     for each its place in the record, or 9 + how far it is before the last one there, and how much earlier it is than
//     the one before
//   the newest 10 events with each common value of role, error and tool that are not in the record: how many; for each,
//     the newest first, how far it is before the last one, and its class
//   the numbers per class
//
// All numbers have 7 bits per byte. A record lies in one page of 4096 bytes unless it is longer.
#pragma once
#include "query/classes.hpp"

namespace ilogs_search {

struct FullRecord {
    static constexpr u32 UNKNOWN = ~0u;
    struct Event {
        u32 d, cls;
        long long time;  // -1: not known, as cls UNKNOWN
    };
    enum Answer { NO, YES, OPEN };

    const Counts& N;
    const Cols& C;
    const EvRec& r;
    const u8* classes;
    std::vector<Event> events;  // the newest first
    long long latest = -1;      // all events of the string with a later time than this are there

    // rest: what follows r, which is full
    FullRecord(const Counts& N, const Cols& C, const EvRec* r, const u8* rest) : N(N), C(C), r(*r) {
        classes = Counts::classes_of(rest);
        const u8* p = rest + 2;
        events.reserve(128);
        long long t = 0;
        for (u32 i = 0; i < 10; i++) {
            const u32 c = (u32)Counts::num(p);
            const u64 z = Counts::num(p);
            t += (long long)(z >> 1) ^ -(long long)(z & 1);
            events.push_back({r->top[i], c, t});
        }
        Event by_time[10];
        int k = 0;
        t = (long long)Counts::num(p);
        for (int i = 0; i < 10; i++) {
            const u32 x = (u32)Counts::num(p);
            t -= (long long)Counts::num(p);
            if (x > 9)
                by_time[k++] = {r->top[9] + 9 - x, UNKNOWN, t};
        }
        latest = t;
        u32 d = r->top[9];
        for (u64 m = Counts::num(p); m--;) {
            d -= (u32)Counts::num(p);
            events.push_back({d, (u32)Counts::num(p), -1});
        }
        for (int i = 0; i < k; i++) {
            const Event& x = by_time[i];
            const auto e =
                std::lower_bound(events.begin(), events.end(), x.d, [](const Event& a, u32 d) { return a.d > d; });
            if (e != events.end() && e->d == x.d)
                e->time = x.time;
            else
                events.insert(e, x);
        }
    }

    static int field(const Filt& f, const Cols& C) {
        for (int i = 0; i < 5; i++)
            if (f.col == &C.c.at(Counts::FIELDS[i]))
                return i;
        return -1;
    }
    bool has(u32 cls, u32 field, u32 code) const {
        const CtClass& c = N.cl[cls];
        if (c.code[field] == code)
            return true;
        for (u32 j = 0; field == 4 && j < c.n; j++)
            if (N.extra[c.from + j] == code)
                return true;
        return false;
    }
    // does the event pass the filter, as far as the record tells? (Deleted events are not looked at)
    Answer test(const Filt& f, const Event& e) const {
        switch (f.k) {
        case Filt::ALL:
            return YES;
        case Filt::AND:
        case Filt::OR: {
            const Answer stop = f.k == Filt::AND ? NO : YES;
            Answer o = f.k == Filt::AND ? YES : NO;
            for (auto& s : f.sub) {
                const Answer x = test(s, e);
                if (x == stop)
                    return stop;
                if (x == OPEN)
                    o = OPEN;
            }
            return o;
        }
        case Filt::NOT: {
            const Answer x = test(f.sub[0], e);
            return x == OPEN ? OPEN : x == YES ? NO : YES;
        }
        case Filt::SET: {
            const int i = field(f, C);
            if (i < 0 || e.cls == UNKNOWN)
                return OPEN;
            const CtClass& c = N.cl[e.cls];
            if (f.lut[c.code[i]])
                return YES;
            for (u32 j = 0; i == 4 && j < c.n; j++)
                if (f.lut[N.extra[c.from + j]])
                    return YES;
            return NO;
        }
        default:
            if (f.len || f.col != &C.c.at("time") || e.time < 0)
                return OPEN;
            return (u64)e.time >= f.lo && (u64)e.time <= f.hi ? YES : NO;
        }
    }
    // every event of the string that is this one or newer, and passes the filter, is in `events`
    u64 complete_from(const Filt& f) const {
        const u64 all = r.top[9];
        u64 o = all;
        switch (f.k) {
        case Filt::AND:
            for (auto& s : f.sub)
                o = std::min(o, complete_from(s));
            return o;
        case Filt::OR:
            o = 0;
            for (auto& s : f.sub)
                o = std::max(o, complete_from(s));
            return o;
        case Filt::SET: {
            const int i = field(f, C);
            if (i < 0)
                return all;
            o = 0;
            for (u32 code : f.codes)
                if ((o = std::max(o, complete_from_value((u32)i, code))) == all)
                    break;
            return o;
        }
        case Filt::RANGE:
            return !f.len && f.col == &C.c.at("time") && (long long)std::min<u64>(f.lo, 1ULL << 40) > latest ? 0 : all;
        default:
            return all;
        }
    }
    // the same for a filter on the fields of the classes: 0 if as many events pass as those that are here
    bool complete(const Filt& f) const {
        u64 here = 0, all = 0;
        for (auto& e : events)
            here += e.cls != UNKNOWN && test(f, e) == YES;
        Counts::each(classes, [&](u32 c, u64 k) { all += test(f, {0, c, -1}) == YES ? k : 0; });
        return here == all;
    }

private:
    u64 complete_from_value(u32 field, u32 code) const {
        u64 v = 0;
        while (v < N.h->nvalue && (N.values[v].field != field || N.values[v].code != code))
            v++;
        if (v == N.h->nvalue)
            return r.top[9];
        int k = 0;
        for (auto& e : events)
            if (e.cls != UNKNOWN && has(e.cls, field, code) && ++k == 10)
                return std::min(e.d, r.top[9]);
        return 0;
    }
};

}  // namespace ilogs_search
