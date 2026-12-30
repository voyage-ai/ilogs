// What a tool shows of single events: their fields, a gist, a piece around the match, or the text without envelope.
// Also the neighbors of an event in its session.
#pragma once
#include "audit/events.hpp"
#include "audit/render.hpp"
#include "core/crew.hpp"
#include <unordered_map>
namespace ilogs_search::audit {
enum class Show { FIELDS, GIST, SNIPPET, LINE, TEXT, RAW };

struct Shown {
    u64 event = 0;
    u64 time = 0;
    u64 bytes = 0;  // of the whole event in the log
    u64 at = 0;     // place in its session, from 0 (in its segment)
    bool error = false;
    std::string_view session;
    std::string_view role;
    std::string_view tool;
    std::string_view source;
    std::string text;       // what Show asks for
    bool matched = false;   // SNIPPET, RAW: the match was found again
    size_t match_from = 0;  // its place in `text`
    size_t match_to = 0;
};

struct ShowOptions {
    Show show = Show::GIST;
    size_t width = 80;  // bytes of a gist or snippet; of TEXT and RAW: the most bytes of an event (0: all)
    int threads = 1;
};

inline std::string_view value_at(const Col* col, u64 d) {
    return col ? std::string_view(col->values[col->at(d)]) : std::string_view();
}

inline void fill_fields(const Segment& s, u64 d, Shown& out) {
    out.event = s.base + d;
    out.time = s.time_of(d);
    out.bytes = s.bytes_of(d);
    out.error = s.is_error(d);
    out.session = value_at(s.session, d);
    out.role = value_at(s.role, d);
    out.tool = value_at(s.tool, d);
    out.source = value_at(s.source, d);
    const u32 code = s.session_of(d);
    out.at = code ? d - s.cols->ses[code].first : 0;
}

// A window of `width` bytes of the raw text around the match (or its start, when there is no match).
inline void fill_snippet(std::string_view text, bool hit, size_t a, size_t b, size_t width, Shown& out) {
    const size_t length = hit ? std::min(b - a, width) : 0;
    const size_t room = width - length;
    size_t from = hit && a > room / 2 ? a - room / 2 : 0;
    const size_t to = utf8_floor(text, std::min(text.size(), from + width));
    from = utf8_ceil(text, from);
    out.text.assign(text.substr(from, to > from ? to - from : 0));
    out.matched = hit;
    out.match_from = hit ? a - std::min(a, from) : 0;
    out.match_to = hit ? std::min(b, to) - std::min(std::min(b, to), from) : 0;
}

// The line that holds a match, on one line and without the escapes of JSON: at most `width` bytes of it, a third of
// them before the match. In the JSON of a log a line ends at \n too (however often it is escaped), and at the quote
// that ends the string (json).
inline std::string line_around(std::string_view text, size_t a, size_t b, size_t width, bool json) {
    // the backslashes before place i
    const auto escapes = [&](size_t i) {
        size_t n = 0;
        while (n < i && text[i - 1 - n] == '\\')
            n++;
        return n;
    };
    const auto ends_line = [&](size_t i) {
        const char c = text[i];
        return c == '\n' || (json && ((c == 'n' && escapes(i) > 0) || (c == '"' && escapes(i) % 2 == 0)));
    };
    b = std::min(b, a + width);
    size_t to = b;
    while (to < text.size() && to < a + width && !ends_line(to))
        to++;
    if (to < text.size() && !ends_line(to)) {  // cut: at the last blank after the match
        const size_t blank = text.substr(b, to - b).rfind(' ');
        to = blank == std::string_view::npos ? to : b + blank;
    } else if (to < text.size() && text[to] == 'n') {
        to -= escapes(to);
    }
    to = std::max(to, b);
    const size_t least = to > width ? to - width : 0;  // where a line of `width` bytes begins that ends here
    size_t from = a;
    while (from > least && !ends_line(from - 1))
        from--;
    if (from == least && to - a > width - width / 3)  // too long on both sides: a third before the match
        from = std::max(from, a > width / 3 ? a - width / 3 : 0);
    if (from > 0 && !ends_line(from - 1)) {
        const size_t blank = text.substr(from, a - from).find(' ');
        from = blank == std::string_view::npos ? from : from + blank + 1;
    }
    from = utf8_ceil(text, from);
    to = std::max(from, utf8_floor(text, to));
    const std::string_view line = text.substr(from, to - from);
    std::string plain;
    if (json)
        unescape(line, plain);
    std::string out;
    append_one_line(json ? std::string_view(plain) : line, width, out);
    return out;
}

inline void fill_text(const Segment& s, u64 d, const ShowOptions& o, Find* find, std::string& own, Shown& out) {
    if (o.show == Show::FIELDS)
        return;
    const std::string_view text = text_of(s, d, own);
    if (o.show == Show::GIST) {
        out.text = gist_of(text, o.width);
        return;
    }
    if (o.show == Show::TEXT) {
        const std::string plain = rendered(text);
        out.text = o.width ? cut_to(plain, o.width) : plain;
        return;
    }
    size_t a = 0;
    size_t b = 0;
    const bool hit = find && find->place(*s.shard, d, (const u8*)text.data(), text.size(), a, b);
    if (o.show == Show::LINE) {
        out.text = hit ? line_around(text, a, b, o.width, !text.empty() && text[0] == '{') : gist_of(text, o.width);
        out.matched = hit;
        return;
    }
    if (o.show == Show::SNIPPET) {
        fill_snippet(text, hit, a, b, o.width, out);
        return;
    }
    out.matched = hit;
    out.text = !o.width ? std::string(text) : hit ? cut_to(text, o.width, a, b) : cut_to(text, o.width);
}

// `match`: of the query that found the events, or null.
inline std::vector<Shown> show_events(const Segments& segments, const std::vector<u64>& events, const MatchSpec* match,
                                      const ShowOptions& options) {
    std::vector<Shown> out(events.size());
    const bool finds = match && match->has_text() && options.show >= Show::SNIPPET && options.show != Show::TEXT;
    parallel_for(std::max(1, options.threads), events.size(), 8, [&](size_t a, size_t e, int) {
        std::unique_ptr<Find> find = finds ? match->finder() : nullptr;
        std::string own;
        for (size_t i = a; i < e; i++) {
            const Segment& s = segments.of(events[i]);
            const u64 d = events[i] - s.base;
            fill_fields(s, d, out[i]);
            fill_text(s, d, options, find.get(), own, out[i]);
        }
    });
    return out;
}

// Which events a list shows: from the newest or the oldest, skipping `offset`, at most `per_session` of every session
// (0: no such limit; events without a session count each on their own).
inline std::vector<u64> pick(const Segments& segments, const std::vector<u64>& ids, bool oldest, u64 per_session,
                             size_t offset, size_t limit) {
    std::vector<u64> out;
    std::unordered_map<u64, u64> taken;  // (segment, session) -> events taken
    for (size_t i = 0; i < ids.size() && out.size() < limit; i++) {
        const u64 event = ids[oldest ? i : ids.size() - 1 - i];
        if (per_session) {
            const size_t segment = segments.index_of(event);
            const u32 session = segments.list[segment].session_of(event - segments.list[segment].base);
            if (session && ++taken[(u64)segment << 32 | session] > per_session)
                continue;
        }
        if (offset)
            offset--;
        else
            out.push_back(event);
    }
    return out;
}

// The event with up to `before` events before it and `after` behind it in its session, ascending. Deleted events are
// left out and do not count.
inline std::vector<u64> neighbors(const Segments& segments, u64 event, u64 before, u64 after) {
    const Segment& s = segments.of(event);
    const u64 d = event - s.base;
    if (s.deleted(d))
        throw std::runtime_error("no such event: e" + std::to_string(event) + " (deleted)");
    std::vector<u64> out;
    const u32 session = s.session_of(d);
    // Events of other sessions can be between those of this one: a few are passed, for more there is a list
    const auto walk = [&](int direction, u64 left) {
        if (!session)
            return;
        constexpr u64 FEW = 256;
        const auto [from, to] = s.cols->ses[session];
        u64 c = d + direction;
        for (u64 n = 0; left && (direction > 0 ? c < to : c + 1 > from) && (n < FEW || !s.cols->sessions_mixed());
             c += direction, n++)
            if (s.session_of(c) == session && !s.deleted(c)) {
                out.push_back(s.base + c);
                left--;
            }
        if (!left || (direction > 0 ? c >= to : c + 1 <= from))
            return;
        const SessionEvents& all = s.cols->session_events();
        const u32* const a = &all.events[all.start[session]];
        const u32* const e = all.events.data() + all.start[session + 1];
        const u32* x = direction > 0 ? std::lower_bound(a, e, (u32)c) : std::upper_bound(a, e, (u32)c);
        while (left && (direction > 0 ? x < e : x > a)) {
            const u32 event = direction > 0 ? *x++ : *--x;
            if (!s.deleted(event)) {
                out.push_back(s.base + event);
                left--;
            }
        }
    };
    walk(-1, before);
    std::reverse(out.begin(), out.end());
    out.push_back(event);
    walk(+1, after);
    return out;
}
}  // namespace ilogs_search::audit
