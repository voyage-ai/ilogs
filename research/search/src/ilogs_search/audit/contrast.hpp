// contrast: the words and word pairs that tell the events of one query from those of another. Read from the text of
// the events without the envelope of the log format, so that ids and token counts do not win.
#pragma once
#include "audit/events.hpp"
#include "audit/render.hpp"
#include "core/crew.hpp"
#include <array>
#include <cmath>
#include <iterator>
#include <memory>
#include <unordered_map>
namespace ilogs_search::audit {
struct ContrastOptions {
    size_t sample = 1000;  // events read of each side, spread evenly over its events
    size_t bytes = 1500;   // of the text of an event: its start, where the payload is
    size_t limit = 12;     // terms per side
    int threads = 1;
};

struct ContrastTerm {
    std::string text;
    u64 in_a = 0;  // events of the sample with the term
    u64 in_b = 0;
    double score = 0;  // how surely the shares differ (see `score_of`); above 0: more in a
};

struct ContrastResult {
    u64 events_a = 0;
    u64 events_b = 0;
    u64 looked_a = 0;
    u64 looked_b = 0;
    std::vector<ContrastTerm> more_in_a;
    std::vector<ContrastTerm> more_in_b;
};

// The difference of the two shares divided by its standard error under "both sides are alike" (the z of the test for
// two proportions). A term in 3 of 1000 events against 0 gets 1.7, one in 600 against 200 gets 18, and one in all
// events of a and none of b the most there is. 0 when the term is in all events or in none.
inline double score_of(u64 in_a, u64 looked_a, u64 in_b, u64 looked_b) {
    if (!looked_a || !looked_b)
        return 0;
    const double share = (double)(in_a + in_b) / (looked_a + looked_b);
    const double error = std::sqrt(share * (1 - share) * (1.0 / looked_a + 1.0 / looked_b));
    return error > 0 ? ((double)in_a / looked_a - (double)in_b / looked_b) / error : 0;
}

namespace detail {
struct TermCount {
    u32 in_a = 0;
    u32 in_b = 0;
    u32 last = 0;  // the event that counted it last: a term counts once per event
};
using TermCounts = std::unordered_map<std::string, TermCount>;

inline bool word_byte(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c >= 0x80;
}

// Words that every text has; sorted. They count only inside pairs.
inline constexpr std::array<std::string_view, 46> COMMON_WORDS = {
    "a",   "all",  "an",   "and",  "are",   "as",   "at",   "be",    "been",  "but",  "by",  "can",
    "do",  "for",  "from", "has",  "have",  "i",    "if",   "in",    "is",    "it",   "its", "no",
    "not", "of",   "on",   "or",   "so",    "that", "the",  "then",  "there", "this", "to",  "was",
    "we",  "were", "what", "when", "which", "will", "with", "would", "you",   "your"};

// Per thread: counts the words and the pairs of neighboring words of one event after another.
struct TermReader {
    TermCounts counts;
    u32 stamp = 0;
    std::string own;
    std::string word;
    std::string before;
    std::string pair;
    bool before_common = false;

    void count(const std::string& term, bool side_a) {
        TermCount& c = counts[term];
        if (c.last == stamp)
            return;
        c.last = stamp;
        (side_a ? c.in_a : c.in_b)++;
    }
    void read(std::string_view text, bool side_a) {
        stamp++;
        before.clear();
        size_t i = 0;
        while (i < text.size()) {
            while (i < text.size() && !word_byte(text[i]))
                i++;
            const size_t start = i;
            bool letters = false;
            while (i < text.size() && word_byte(text[i])) {
                letters |= !(text[i] >= '0' && text[i] <= '9');
                i++;
            }
            const size_t length = i - start;
            const bool is_key = (start == 0 || text[start - 1] == '\n') && i < text.size() && text[i] == ':';
            if (length < 2 || length > 32 || !letters || is_key) {  // numbers and ids say little and are many; the keys
                before.clear();                                     // of rendered text ("command: ..") are not log text
                continue;
            }
            word.assign(text.substr(start, length));
            for (char& c : word) {
                if (c >= 'A' && c <= 'Z')
                    c |= 32;
            }
            const bool common = std::binary_search(COMMON_WORDS.begin(), COMMON_WORDS.end(), std::string_view(word));
            if (!common)
                count(word, side_a);                              // "the" alone says nothing, "the build" may
            if (!before.empty() && !(common && before_common)) {  // "of the" says as little as its words
                pair.assign(before).append(1, ' ').append(word);
                count(pair, side_a);
            }
            before = word;
            before_common = common;
        }
    }
    void read_event(const Segments& segments, u64 event, size_t bytes, bool side_a) {
        const Segment& s = segments.of(event);
        const std::string_view raw = text_of(s, event - s.base, own);
        const std::string text = rendered_start(raw, 8 * bytes);
        read(std::string_view(text).substr(0, utf8_floor(text, bytes)), side_a);
    }
};

// `most` of the ids, spread evenly
inline std::vector<u64> spread(const std::vector<u64>& ids, size_t most) {
    if (ids.size() <= most)
        return ids;
    std::vector<u64> out(most);
    for (size_t i = 0; i < most; i++)
        out[i] = ids[i * ids.size() / most];
    return out;
}

// Do two terms have a word in common ("most recent" and "recent call")?
inline bool share_a_word(const std::string& x, const std::string& y) {
    size_t from = 0;
    while (from <= x.size()) {
        const size_t to = std::min(x.find(' ', from), x.size());
        const std::string_view word = std::string_view(x).substr(from, to - from);
        size_t at = y.find(word);
        while (at != std::string::npos) {
            const bool starts = at == 0 || y[at - 1] == ' ';
            const bool ends = at + word.size() == y.size() || y[at + word.size()] == ' ';
            if (starts && ends)
                return true;
            at = y.find(word, at + 1);
        }
        from = to + 1;
    }
    return false;
}

inline bool close(u64 x, u64 y) {
    return 10 * std::min(x, y) + 10 >= 9 * std::max(x, y);
}

// The best terms of one side. The words of one phrase ("most recent call last") would fill the list, each with the
// same events. So of the strongest candidates the pairs are taken first, and a term is left out when one with a word
// in common is already there for about as many events.
inline std::vector<ContrastTerm> best_terms(std::vector<ContrastTerm>& terms, size_t limit, bool side_a) {
    const auto stronger = [&](const ContrastTerm& x, const ContrastTerm& y) {
        if (x.score != y.score)
            return side_a ? x.score > y.score : x.score < y.score;
        return x.text < y.text;
    };
    std::sort(terms.begin(), terms.end(), stronger);
    size_t candidates = 0;
    while (candidates < terms.size() && candidates < 4 * limit &&
           (side_a ? terms[candidates].score > 0 : terms[candidates].score < 0))
        candidates++;
    std::vector<ContrastTerm> out;
    for (const bool pairs : {true, false}) {
        for (size_t i = 0; i < candidates; i++) {
            const ContrastTerm& t = terms[i];
            if ((t.text.find(' ') != std::string::npos) != pairs)
                continue;
            bool said = false;
            for (const ContrastTerm& o : out)
                said |= close(side_a ? t.in_a : t.in_b, side_a ? o.in_a : o.in_b) && share_a_word(t.text, o.text);
            if (!said)
                out.push_back(t);
        }
    }
    std::sort(out.begin(), out.end(), stronger);
    if (out.size() > limit)
        out.resize(limit);
    return out;
}
}  // namespace detail

inline ContrastResult contrast(const Segments& segments, const EventSet& a, const EventSet& b,
                               const ContrastOptions& o) {
    ContrastResult result;
    result.events_a = a.ids.size();
    result.events_b = b.ids.size();
    const std::vector<u64> ids_a = detail::spread(a.ids, o.sample);
    const std::vector<u64> ids_b = detail::spread(b.ids, o.sample);
    result.looked_a = ids_a.size();
    result.looked_b = ids_b.size();
    const size_t n = ids_a.size() + ids_b.size();
    const int threads = std::max(1, o.threads);
    std::vector<std::unique_ptr<detail::TermReader>> readers(threads);
    parallel_for(threads, n, 32, [&](size_t from, size_t to, int id) {
        if (!readers[id])
            readers[id] = std::make_unique<detail::TermReader>();
        for (size_t i = from; i < to; i++) {
            const bool side_a = i < ids_a.size();
            readers[id]->read_event(segments, side_a ? ids_a[i] : ids_b[i - ids_a.size()], o.bytes, side_a);
        }
    });
    // Each thread has counted its own events. The sums are made in parallel too: thread p takes the terms whose hash
    // falls into part p from all of them. One thread for all terms took longer than reading the events.
    std::vector<std::vector<ContrastTerm>> parts(threads);
    parallel_for(threads, threads, 1, [&](size_t part, size_t, int) {
        detail::TermCounts sums;
        const std::hash<std::string> hash;
        for (const auto& reader : readers) {
            if (!reader)
                continue;
            for (const auto& [term, c] : reader->counts) {
                if (hash(term) % threads != part)
                    continue;
                detail::TermCount& sum = sums[term];
                sum.in_a += c.in_a;
                sum.in_b += c.in_b;
            }
        }
        for (const auto& [term, c] : sums) {
            if (c.in_a + c.in_b < 3)
                continue;  // too few events to say anything
            parts[part].push_back({term, c.in_a, c.in_b, score_of(c.in_a, result.looked_a, c.in_b, result.looked_b)});
        }
    });
    std::vector<ContrastTerm> terms;
    for (auto& part : parts)
        terms.insert(terms.end(), std::make_move_iterator(part.begin()), std::make_move_iterator(part.end()));
    result.more_in_a = detail::best_terms(terms, o.limit, true);
    result.more_in_b = detail::best_terms(terms, o.limit, false);
    return result;
}
}  // namespace ilogs_search::audit
