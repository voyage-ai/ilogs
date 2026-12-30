// group by what the text says: the kind of a hit (the line from the match on, numbers and ids masked), the matched
// text itself, or a group of the regular expression. Reads the text of the events, so above `exact_limit` events it
// looks at a sample spread evenly over them and says so.
#pragma once
#include "audit/events.hpp"
#include "audit/render.hpp"
#include "core/crew.hpp"
#include <mutex>
#include <unordered_map>
namespace ilogs_search::audit {
struct KindOptions {
    enum By { KIND, LINE, MATCH, CAPTURE } by = KIND;  // LINE: a kind with its numbers kept
    int capture = 1;                                   // which group of the expression (CAPTURE)
    size_t exact_limit = 100000;                       // up to so many events every one is read
    size_t sample = 20000;                             // above: so many, spread evenly
    bool exact = false;                                // read all events whatever their number
    size_t limit = 12;
    size_t width = 60;  // bytes of a kind
    int threads = 1;
};

struct KindRow {
    std::string text;
    u64 events = 0;  // among those looked at
    u64 example = NONE;
};

struct KindResult {
    u64 events = 0;  // exact
    u64 looked_at = 0;
    u64 kinds = 0;  // distinct among those looked at
    bool exact = true;
    std::vector<KindRow> rows;
};

inline bool is_digit(char c) {
    return c >= '0' && c <= '9';
}
inline bool is_hex(char c) {
    return is_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

// Numbers, and hexadecimal ids of 8 or more digits, as '#': hits that differ only in those are one kind.
inline void append_masked(std::string_view text, std::string& out) {
    for (size_t i = 0; i < text.size();) {
        size_t hex_end = i;
        bool digit = false;
        while (hex_end < text.size() && is_hex(text[hex_end]))
            digit |= is_digit(text[hex_end++]);
        if (hex_end - i >= 8 && digit) {
            out += '#';
            i = hex_end;
        } else if (is_digit(text[i])) {
            while (i < text.size() && is_digit(text[i]))
                i++;
            out += '#';
        } else {
            out += text[i++];
        }
    }
}

// From `from` to the end of the line: a line break, or one as the JSON of a log has it (\n), or the end of the JSON
// string (\"). At most `most` bytes.
inline std::string_view rest_of_line(std::string_view text, size_t from, size_t most) {
    const size_t end = std::min(text.size(), from + most);
    size_t i = from;
    while (i < end) {
        if (text[i] == '\n')
            break;
        if (text[i] != '\\') {
            i++;
            continue;
        }
        size_t after = i;
        while (after < end && text[after] == '\\')
            after++;
        if (after < end && (text[after] == 'n' || text[after] == '"'))
            break;
        i = after + 1;
    }
    return text.substr(from, std::min(i, end) - from);
}

namespace detail {
constexpr size_t LOOK_LEFT = 256;  // bytes before the reported match in which the match may really start

// Per thread: finds the match in an event and names the group the event belongs to.
struct KindReader {
    const KindOptions& options;
    const MatchSpec* match;
    std::unique_ptr<Find> find;
    std::unique_ptr<Regex::Th> regex_scratch;
    std::string own;
    std::string key;

    KindReader(const KindOptions& o, const MatchSpec* m) : options(o), match(m) {
        if (match && match->has_text())
            find = match->finder();
        if (options.by != KindOptions::KIND && match && match->compiled)
            regex_scratch = std::make_unique<Regex::Th>(*match->compiled);
    }
    // The text of a group (0: the whole match). Matches again: the search only needs to know that an event matches,
    // so it reports the first match to end at its shortest ("d value" for (\w+) value in "bad value"). A reader
    // expects the match that starts first, which begins at most a little to the left of that.
    void capture(std::string_view text, size_t from, int group) {
        const Pcre& pcre = Pcre::get();
        const size_t left = utf8_ceil(text, from > LOOK_LEFT ? from - LOOK_LEFT : 0);
        int pairs = pcre.match(match->compiled->code, (const u8*)text.data(), text.size(), left, 0, regex_scratch->md,
                               regex_scratch->mc);
        if (pairs < 0)
            pairs = pcre.match(match->compiled->code, (const u8*)text.data(), text.size(), from, 0, regex_scratch->md,
                               regex_scratch->mc);
        const size_t* ends = pcre.ends(regex_scratch->md);
        if (pairs < Regex::NOTHING) {
            key = "(too much work to match again)";
            return;
        }
        if (pairs <= group || ends[2 * group] == ~(size_t)0) {
            key = "(the group matched nothing)";
            return;
        }
        const size_t a = ends[2 * group];
        const size_t b = std::max(a, ends[2 * group + 1]);
        key.assign(text.substr(a, std::min(b - a, 4 * options.width)));
    }
    const std::string& read(const Segment& s, u64 d) {
        const std::string_view text = text_of(s, d, own);
        size_t a = 0;
        size_t b = 0;
        const bool hit = find && find->place(*s.shard, d, (const u8*)text.data(), text.size(), a, b);
        key.clear();
        if (options.by == KindOptions::CAPTURE) {
            if (hit)
                capture(text, a, options.capture);
            else
                key = "(no match found again)";
        } else if (options.by == KindOptions::MATCH) {
            if (hit && regex_scratch)
                capture(text, a, 0);
            else if (hit)
                key.assign(text.substr(a, std::min(b - a, 4 * options.width)));
            else
                key = "(no match found again)";
        } else if (options.by == KindOptions::LINE) {
            key = hit ? std::string(rest_of_line(text, a, 4 * options.width)) : gist_of(text, 2 * options.width);
        } else if (hit) {
            append_masked(rest_of_line(text, a, 4 * options.width), key);
        } else {
            append_masked(gist_of(text, 2 * options.width),
                          key);  // no condition on the text: by what the event is about
        }
        if (key.size() > options.width)
            key.resize(utf8_floor(key, options.width));
        return key;
    }
};
using KindCounts = std::unordered_map<std::string, KindRow>;
}  // namespace detail

inline KindResult kinds(const Segments& segments, const EventSet& set, const KindOptions& options) {
    if (options.by == KindOptions::CAPTURE && !(set.match && set.match->compiled))
        throw std::runtime_error(
            "by a group: the query needs a regular expression with a group, such as regex=\"exit code (\\\\d+)\"");
    KindResult result;
    const size_t n = set.ids.size();
    result.events = n;
    result.exact = options.exact || n <= options.exact_limit;
    const size_t looked = result.exact ? n : std::min(n, std::max<size_t>(1, options.sample));
    result.looked_at = looked;
    detail::KindCounts all;
    std::mutex lock;
    parallel_for(std::max(1, options.threads), looked, 256, [&](size_t a, size_t e, int) {
        detail::KindReader reader(options, set.match.get());
        detail::KindCounts part;
        for (size_t i = a; i < e; i++) {
            const u64 event = set.ids[result.exact ? i : (size_t)((unsigned __int128)i * n / looked)];
            const Segment& s = segments.of(event);
            KindRow& row = part[reader.read(s, event - s.base)];
            row.events++;
            row.example = std::min(row.example, event);
        }
        std::lock_guard<std::mutex> guard(lock);
        for (auto& [text, row] : part) {
            KindRow& into = all[text];
            into.events += row.events;
            into.example = std::min(into.example, row.example);
        }
    });
    result.kinds = all.size();
    std::vector<KindRow> rows;
    rows.reserve(all.size());
    for (auto& [text, row] : all)
        rows.push_back({text, row.events, row.example});
    const size_t keep = std::min(options.limit, rows.size());
    std::partial_sort(rows.begin(), rows.begin() + keep, rows.end(), [](const KindRow& x, const KindRow& y) {
        return x.events != y.events ? x.events > y.events : x.example < y.example;
    });
    rows.resize(keep);
    result.rows = std::move(rows);
    return result;
}
}  // namespace ilogs_search::audit
