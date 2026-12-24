// How an event is shown to a reader: a one-line gist, or its payload without the envelope (ids, usage numbers,
// signatures), cut to a number of bytes. Works on every log format in the index because it goes by the names of the
// members only, not by where they are.
#pragma once
#include "audit/json.hpp"
#include <array>
#include <vector>
namespace ilogs_search::audit {
// Members whose strings say what an event did or said, the most telling first: a gist is the first of these that
// occurs.
inline constexpr std::array<std::string_view, 30> PAYLOAD_KEYS = {
    "command",   "cmd",        "file_path",  "filePath", "path",    "pattern", "query",       "url",
    "prompt",    "title",      "text",       "thinking", "content", "value",   "body",        "function_arguments",
    "arguments", "input",      "tool_input", "output",   "stdout",  "stderr",  "tool_output", "result",
    "patch",     "new_string", "old_string", "message",  "summary", "error"};
// Containers that are shown whole, as the JSON the log has: the arguments of a tool call.
inline constexpr std::array<std::string_view, 3> WHOLE_KEYS = {"input", "arguments", "tool_input"};
// Containers that are never payload: passed over without a look inside.
inline constexpr std::array<std::string_view, 9> ENVELOPE_KEYS = {
    "usage",    "tools",     "toolTelemetry",     "copilot_usage", "rate_limits",
    "metadata", "signature", "encrypted_content", "token_details"};

template <size_t N> int rank_in(const std::array<std::string_view, N>& keys, std::string_view key) {
    for (size_t i = 0; i < N; i++) {
        if (keys[i] == key)
            return (int)i;
    }
    return -1;
}

inline bool blank(std::string_view raw) {
    for (const char c : raw) {
        if (c != ' ' && c != '\\' && c != 'n' && c != 't' && c != 'r')
            return false;
    }
    return true;
}

// Finds the most telling payload string of an event.
struct GistVisitor {
    int best_rank = (int)PAYLOAD_KEYS.size();
    std::string_view best;

    JsonEnter enter(std::string_view key, JsonKind, int) const {
        if (rank_in(ENVELOPE_KEYS, key) >= 0)
            return JsonEnter::SKIP;
        return JsonEnter::WALK;
    }
    void member(std::string_view key, JsonKind kind, std::string_view raw, int) {
        if (kind != JsonKind::STRING)
            return;
        const int rank = rank_in(PAYLOAD_KEYS, key);
        if (rank < 0 || rank >= best_rank || blank(raw))
            return;
        best_rank = rank;
        best = raw;
    }
};

// Removes a UTF-8 character at the end of `out` (behind `start`) that was cut in the middle.
inline void drop_split_character(std::string& out, size_t start) {
    size_t lead_at = out.size();
    int following = 0;
    while (lead_at > start && following < 4 && ((u8)out[lead_at - 1] & 0xC0) == 0x80) {
        lead_at--;
        following++;
    }
    if (lead_at == start)
        return;
    const u8 lead = (u8)out[lead_at - 1];
    const int needed = lead >= 0xF0 ? 3 : lead >= 0xE0 ? 2 : lead >= 0xC0 ? 1 : 0;
    if (needed > following)
        out.resize(lead_at - 1);
}

// Appends `text` with every run of white space as one blank, up to `width` bytes, never splitting a character.
inline void append_one_line(std::string_view text, size_t width, std::string& out) {
    const size_t start = out.size();
    bool space = true;  // true at the start: no leading blank
    for (const char c : text) {
        const bool white = c == ' ' || c == '\n' || c == '\t' || c == '\r';
        if (white && space)
            continue;
        if (out.size() - start >= width)
            break;
        out += white ? ' ' : c;
        space = white;
    }
    drop_split_character(out, start);
    while (out.size() > start && out.back() == ' ')
        out.pop_back();
}

// Finds the arguments of a tool call as the log has them, for a call without any telling string.
struct ArgumentsVisitor {
    std::string_view arguments;

    JsonEnter enter(std::string_view key, JsonKind, int) const {
        if (rank_in(ENVELOPE_KEYS, key) >= 0)
            return JsonEnter::SKIP;
        return rank_in(WHOLE_KEYS, key) >= 0 ? JsonEnter::RAW : JsonEnter::WALK;
    }
    void member(std::string_view key, JsonKind kind, std::string_view raw, int) {
        if (arguments.empty() && kind == JsonKind::OBJECT && rank_in(WHOLE_KEYS, key) >= 0 && raw.size() > 2)
            arguments = raw;
    }
};

// One line that says what the event is about: a command, a path, a query, or the start of its text. A call whose
// arguments have none of these (a branch, an id) shows its arguments, not the envelope around them.
inline std::string gist_of(std::string_view event, size_t width) {
    std::string out;
    GistVisitor visitor;
    JsonWalker<GistVisitor> walker(event, visitor);
    const bool json = walker.walk();
    if (json && !visitor.best.empty()) {
        std::string plain;
        unescape(visitor.best, plain, 6 * width + 64);  // enough escaped text for `width` bytes of a line
        append_one_line(plain, width, out);
        return out;
    }
    ArgumentsVisitor call;
    JsonWalker<ArgumentsVisitor> call_walker(event, call);
    if (json && call_walker.walk() && !call.arguments.empty()) {
        append_one_line(call.arguments, width, out);
        return out;
    }
    append_one_line(event.substr(0, 4 * width + 64), width, out);
    return out;
}

// Collects the payload of an event in the order of the log: "key: value" lines.
struct RenderVisitor {
    std::string out;
    std::vector<std::string_view> seen;  // values already shown: logs often hold the same output twice

    JsonEnter enter(std::string_view key, JsonKind, int) const {
        if (rank_in(ENVELOPE_KEYS, key) >= 0)
            return JsonEnter::SKIP;
        if (rank_in(WHOLE_KEYS, key) >= 0)
            return JsonEnter::RAW;
        return JsonEnter::WALK;
    }
    void member(std::string_view key, JsonKind kind, std::string_view raw, int) {
        const bool whole = kind == JsonKind::OBJECT || kind == JsonKind::ARRAY;
        const bool named = kind == JsonKind::STRING && (key == "name" || key == "toolName" || key == "tool_name" ||
                                                        key == "tool");  // which tool: short and always wanted
        if (!whole && !named && (kind != JsonKind::STRING || rank_in(PAYLOAD_KEYS, key) < 0))
            return;
        if (raw.empty() || (!named && blank(raw)))
            return;
        if (!named && std::find(seen.begin(), seen.end(), raw) != seen.end())
            return;
        if (!named)
            seen.push_back(raw);
        out.append(key);
        out += ": ";
        if (whole) {
            out.append(raw);
        } else {
            unescape(raw, out);
        }
        out += '\n';
    }
};

// The event without its envelope. Text that is not JSON, or JSON without any payload member, is returned as it is.
inline std::string rendered(std::string_view event) {
    RenderVisitor visitor;
    JsonWalker<RenderVisitor> walker(event, visitor);
    if (!walker.walk() || visitor.out.empty())
        return std::string(event);
    if (visitor.out.back() == '\n')
        visitor.out.pop_back();
    return std::move(visitor.out);
}

// Where the string begins that is still open at the end of a piece of JSON; npos: none is.
inline size_t open_string(std::string_view json) {
    size_t open = std::string_view::npos;
    for (size_t i = 0; i < json.size(); i++) {
        if (json[i] == '\\' && open != std::string_view::npos)
            i++;
        else if (json[i] == '"')
            open = open == std::string_view::npos ? i + 1 : std::string_view::npos;
    }
    return open;
}

// The start of an event without its envelope, for tools that read many events: only the first `raw_most` bytes of a
// long event are read. The member that is cut off there (often the one long output) is shown as far as it goes.
inline std::string rendered_start(std::string_view event, size_t raw_most) {
    if (event.size() <= raw_most)
        return rendered(event);
    const std::string_view start = event.substr(0, raw_most);
    RenderVisitor visitor;
    JsonWalker<RenderVisitor> walker(start, visitor);
    walker.walk();  // false where the text is cut; the members before that were seen
    const size_t open = start.empty() || start[0] != '{' ? std::string_view::npos : open_string(start);
    if (open != std::string_view::npos)
        unescape(start.substr(open), visitor.out);
    return visitor.out.empty() ? std::string(start) : std::move(visitor.out);
}

// Keeps the first two thirds and the last third of `most` bytes of a long text and says how much is left out between.
// With `keep_from` .. `keep_to` (a match) the kept middle part is around that place instead.
inline std::string cut_to(std::string_view text, size_t most, size_t keep_from = ~(size_t)0, size_t keep_to = 0) {
    if (text.size() <= most)
        return std::string(text);
    const auto marker = [](size_t n) {
        return " <... " + std::to_string(n) + " bytes left out ...> ";
    };
    std::string out;
    if (keep_from < text.size() && keep_to > most / 2) {  // the match is not in the head that is shown anyway
        const size_t room = most / 2;
        const size_t middle = (keep_from + std::min(keep_to, text.size())) / 2;
        const size_t from = utf8_ceil(text, middle > room / 2 ? middle - room / 2 : 0);
        const size_t to = utf8_floor(text, std::min(text.size(), from + room));
        const size_t head = utf8_floor(text, std::min(from, most / 4));
        const size_t tail = utf8_ceil(text, std::max(to, text.size() - std::min(text.size(), most / 4)));
        out.append(text.substr(0, head));
        if (from > head)
            out += marker(from - head);
        out.append(text.substr(from, to - from));
        if (tail > to)
            out += marker(tail - to);
        out.append(text.substr(tail));
        return out;
    }
    const size_t head = utf8_floor(text, most * 2 / 3);
    const size_t tail = utf8_ceil(text, text.size() - most / 3);
    out.append(text.substr(0, head));
    out += marker(tail - head);
    out.append(text.substr(tail));
    return out;
}
}  // namespace ilogs_search::audit
