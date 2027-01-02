// The metadata lines of a segment as runs. In the lines of a session as a rule only numbers change, by one from event
// to event (line, linenum). meta.zst keeps of every run: u32 how many numbers count on | u32 where each of them starts in
// the line | the first line. meta.run: Head | u64 where each of these records starts, and their end | u32 first event of
// each run. Segments whose lines do not go on like this have one line per event in meta.zst, and moff.bin.
#pragma once
#include <charconv>
#include "text.hpp"

namespace ilogs_search {

struct MetaRuns {
    static constexpr u64 MAGIC = 0x316E75726174656DULL, EVENTS = 16;  // a run has as many events as this, on average
    static constexpr u32 DIGITS = 18;  // of a number that counts on: it fits u64
    struct Head {
        u64 magic = MAGIC, events = 0, runs = 0, bytes = 0;
    };
    Region r;
    const Head* h = nullptr;
    const u64* at = nullptr;
    const u32* first = nullptr;
    explicit operator bool() const { return h; }
    static const char* name() { return "/meta.run"; }
    static bool digit(char c) { return c >= '0' && c <= '9'; }

    void open(const std::string& dir, bool ram, u64 events, u64 bytes) {
        const std::string f = dir + name();
        r.open_whole(f, ram);
        const Head* x = (const Head*)r.p;
        if (r.n < sizeof(Head) || x->magic != MAGIC || x->events != events || !x->runs || x->runs > events ||
            x->bytes != bytes || r.n != sizeof(Head) + 8 * (x->runs + 1) + 4 * x->runs)
            throw std::runtime_error(Region::unfit(f));
        at = (const u64*)(x + 1);
        first = (const u32*)(at + x->runs + 1);
        if (first[0] || at[x->runs] != bytes)
            throw std::runtime_error(Region::unfit(f));
        h = x;
    }
    u64 run_of(u64 d) const { return std::upper_bound(first, first + h->runs, (u32)d) - first - 1; }
    // the line of event d, after what is in out
    void line(const TextStore& lines, u64 d, std::string& out) const {
        if (d >= h->events)
            throw std::runtime_error("event outside meta.run");
        const u64 i = run_of(d), a = at[i], e = at[i + 1], more = d - first[i];
        if (a + 4 > e || e > h->bytes)
            throw std::runtime_error("invalid metadata extent");
        static thread_local std::string s;
        s.clear();
        lines.copy(a, e - a, s);
        u32 k, x;
        memcpy(&k, s.data(), 4);
        if (k > (s.size() - 4) / 4)
            throw std::runtime_error("invalid metadata run");
        const char *const line = s.data() + 4 + 4 * k, *const end = s.data() + s.size(), *p = line;
        for (u32 j = 0; j < k && more; j++) {
            memcpy(&x, s.data() + 4 + 4 * j, 4);
            const char* q = line + x;
            if (q < p || q >= end)
                throw std::runtime_error("invalid metadata run");
            out.append(p, q - p);
            u64 v = 0;
            while (q < end && digit(*q))
                v = 10 * v + (u64)(*q++ - '0');
            char to[20];
            out.append(to, std::to_chars(to, to + sizeof to, v + more).ptr - to);
            p = q;
        }
        out.append(p, end - p);
    }
};

}  // namespace ilogs_search
