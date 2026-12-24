// The patterns of an event: what kind of event it is, as short texts in which everything that changes from one event
// of the kind to the next is masked. Four levels, each a refinement of the one before:
//   0  the frame: the labels of the event (type, role, tool name ..), the names of the arguments of its calls, and
//      whether it says that it failed.                    type=tool_use name=Bash (command,timeout)
//   1  the frame and the first 3 words of the line.       type=tool_use name=Bash (command,timeout) | command: git
//   commit -m 2  the frame and the line: the first line of the most telling string of the event (the command, the path,
//   the
//      message), masked, 12 words at most.                .. | command: git commit -m "*"
//   3  the same and the last line of that string, if it has several: what a result ends on.
// An event that is no JSON (a line of a terminal) has the frame "(text)" and its masked line.
// Masked are numbers ("#"), ids, paths ("/*.py"), quoted strings ("*"), long words ("*") and the names of agents
// ("@"). Real logs hold much free text, whose lines are all different: the builder (patterns.cpp) gives an event the
// finest of its four patterns that enough events share, so a sentence falls back to its first words or to its frame.
// Nothing here knows a log format: it goes by the names of members only.
#pragma once
#include "core/types.hpp"
#include "audit/json.hpp"
#include <array>
#include <unordered_set>

namespace ilogs_search {
using audit::JsonEnter;
using audit::JsonKind;
using audit::JsonWalker;
using audit::unescape;
using audit::utf8_floor;

// Members whose strings say what an event did or said, the most telling first: the line of a pattern is the first
// line of the first of these that occurs.
inline constexpr std::array<std::string_view, 30> PATTERN_PAYLOAD_KEYS = {
    "command",   "cmd",        "file_path",  "filePath", "path",    "pattern", "query",       "url",
    "prompt",    "title",      "text",       "thinking", "content", "value",   "body",        "function_arguments",
    "arguments", "input",      "tool_input", "output",   "stdout",  "stderr",  "tool_output", "result",
    "patch",     "new_string", "old_string", "message",  "summary", "error"};
// Containers with the arguments of a tool call: their member names go into the frame.
inline constexpr std::array<std::string_view, 4> PATTERN_ARGUMENT_KEYS = {"input", "arguments", "tool_input", "args"};
// Containers that are never payload: passed over without a look inside.
inline constexpr std::array<std::string_view, 9> PATTERN_ENVELOPE_KEYS = {
    "usage",    "tools",     "toolTelemetry",     "copilot_usage", "rate_limits",
    "metadata", "signature", "encrypted_content", "token_details"};
// Members whose short string says what kind of event or part this is.
inline constexpr std::array<std::string_view, 22> PATTERN_LABEL_KEYS = {
    "type",   "subtype",   "role",   "name",   "tool",          "tool_name",   "toolName",   "customType",
    "method", "recipient", "status", "object", "content_type",  "stop_reason", "stopReason", "finish_reason",
    "event",  "kind",      "op",     "level",  "subagent_type", "channel"};
// Members that say who speaks: a label only with one of the usual roles, since they also hold names of agents.
inline constexpr std::array<std::string_view, 2> PATTERN_SPEAKER_KEYS = {"from", "sender"};
inline constexpr std::array<std::string_view, 8> PATTERN_ROLES = {"system", "human", "user", "assistant",
                                                                  "gpt",    "tool",  "bot",  "developer"};
// Members that say an event failed: true, or a number that is not 0.
inline constexpr std::array<std::string_view, 6> PATTERN_FAILURE_KEYS = {"is_error", "isError",    "exit_code",
                                                                         "exitCode", "returncode", "exit_status"};

template <size_t N> int pattern_rank(const std::array<std::string_view, N>& keys, std::string_view key) {
    for (size_t i = 0; i < N; i++) {
        if (keys[i] == key)
            return (int)i;
    }
    return -1;
}

// FNV-1a with a final mix: the number of a word or of a pattern text
inline u64 pattern_hash(std::string_view text) {
    u64 h = 0xCBF29CE484222325ULL;
    for (const char c : text)
        h = (h ^ (u8)c) * 0x100000001B3ULL;
    h ^= h >> 32;
    h *= 0x9E3779B97F4A7C15ULL;
    return h ^ h >> 29;
}

// The names of the agents of the logs: masked as "@" wherever a line names one.
struct Vocabulary {
    std::unordered_set<u64> names;
    bool names_agent(std::string_view word) const { return word.size() >= 3 && names.count(pattern_hash(word)) > 0; }

    // The names of agents that the swarm columns of a segment hold (swarm.txt, swarm.vals). No columns: none.
    void read_names(const std::string& segment) {
        FILE* columns = fopen((segment + "/swarm.txt").c_str(), "r");
        FILE* values = fopen((segment + "/swarm.vals").c_str(), "rb");
        char name[64];
        char type[64];
        unsigned long long offset, events, count;
        std::string value;
        while (columns && values &&
               fscanf(columns, "%63s %63s %llu %llu %llu", name, type, &offset, &events, &count) == 5) {
            const std::string_view column = name;
            const bool agents =
                column == "agent" || column == "parent_agent" || column == "sender" || column == "receiver";
            for (u64 i = 0; i < count; i++) {
                u32 bytes = 0;
                if (fread(&bytes, 4, 1, values) != 1)
                    break;
                value.resize(bytes);
                if (bytes && fread(value.data(), 1, bytes, values) != bytes)
                    break;
                if (agents && bytes >= 3)
                    names.insert(pattern_hash(value));
            }
        }
        if (columns)
            fclose(columns);
        if (values)
            fclose(values);
    }
};

struct PatternOptions {
    size_t head_words = 3;   // words of the line at level 1
    size_t line_words = 12;  // words of the line at level 2
    size_t line_bytes = 80;  // and its bytes at most
    size_t last_words = 6;   // of the last line at level 3
    size_t last_bytes = 40;
    size_t frame_bytes = 200;                // a longer frame is cut
    size_t long_word = 32;                   // a longer word is masked
    size_t key_bytes = 32;                   // a quoted string before a colon is a key and stays if it is not longer
    const Vocabulary* vocabulary = nullptr;  // the names of agents, or none
};

constexpr int PATTERN_LEVELS = 4;

// The patterns of one event. Equal texts at two levels have equal numbers: the finer level adds nothing there.
struct EventPatterns {
    std::string text[PATTERN_LEVELS];
    u64 hash[PATTERN_LEVELS] = {};
};

inline bool pattern_digit(char c) {
    return c >= '0' && c <= '9';
}
inline bool pattern_hex(char c) {
    return pattern_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}
inline bool pattern_letter(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (u8)c >= 0x80;
}
// what a name of an agent is made of
inline bool pattern_name_char(char c) {
    return pattern_letter(c) || pattern_digit(c) || c == '_' || c == '-';
}

// Appends `word` with every name of an agent in it as "@".
inline void append_names_masked(std::string_view word, const Vocabulary& vocabulary, std::string& out) {
    for (size_t i = 0; i < word.size();) {
        if (!pattern_name_char(word[i])) {
            out += word[i++];
            continue;
        }
        size_t end = i;
        while (end < word.size() && pattern_name_char(word[end]))
            end++;
        const std::string_view piece = word.substr(i, end - i);
        if (vocabulary.names_agent(piece))
            out += '@';
        else
            out.append(piece);
        i = end;
    }
}

// Numbers, and hexadecimal ids of 8 or more digits, as '#'.
inline void append_numbers_masked(std::string_view text, std::string& out) {
    for (size_t i = 0; i < text.size();) {
        size_t hex_end = i;
        bool digit = false;
        while (hex_end < text.size() && pattern_hex(text[hex_end]))
            digit |= pattern_digit(text[hex_end++]);
        if (hex_end - i >= 8 && digit) {
            out += '#';
            i = hex_end;
        } else if (pattern_digit(text[i])) {
            while (i < text.size() && pattern_digit(text[i]))
                i++;
            out += '#';
        } else {
            out += text[i++];
        }
    }
}

// Appends one word of a line, masked: a path as "/*" with its extension, a long word as "*", numbers as "#".
inline void append_word_masked(std::string_view word, const PatternOptions& options, std::string& out) {
    const size_t slash = word.find('/');
    if (slash != std::string_view::npos && word.size() >= 2) {
        const size_t equals = word.rfind('=', slash);  // --out=/a/b keeps its "--out="
        if (equals != std::string_view::npos)
            append_numbers_masked(word.substr(0, equals + 1), out);
        out += "/*";
        const size_t dot = word.rfind('.');
        const size_t last_slash = word.rfind('/');
        const bool extension =
            dot != std::string_view::npos && dot > last_slash && word.size() - dot <= 6 && word.size() - dot >= 2;
        if (extension) {
            for (size_t i = dot; i < word.size(); i++) {
                if (i > dot && !pattern_letter(word[i]) && !pattern_digit(word[i]))
                    break;
                out += word[i];
            }
        }
        return;
    }
    if (word.size() > options.long_word) {
        out += '*';
        return;
    }
    if (options.vocabulary && !options.vocabulary->names.empty()) {
        std::string named;
        append_names_masked(word, *options.vocabulary, named);
        append_numbers_masked(named, out);
    } else {
        append_numbers_masked(word, out);
    }
}

// Appends a line as a pattern: its first `words` words, each masked, a quoted string as "*" (a quoted key before a
// colon stays). Runs of the same mask become one.
inline void append_line_masked(std::string_view line, const PatternOptions& options, size_t words, size_t bytes,
                               std::string& out) {
    std::string masked;
    size_t count = 0;
    size_t i = 0;
    while (i < line.size() && count < words && masked.size() < bytes) {
        if (line[i] == ' ' || line[i] == '\t' || line[i] == '\r') {
            i++;
            continue;
        }
        if (count && (line[i - 1] == ' ' || line[i - 1] == '\t' || line[i - 1] == '\r'))
            masked += ' ';
        count++;
        const char first = line[i];
        const size_t close =
            first == '"' || first == '\'' || first == '`' ? line.find(first, i + 1) : std::string_view::npos;
        if (close != std::string_view::npos) {  // a quoted string: what is inside is an argument, not the kind
            size_t after = close + 1;
            while (after < line.size() && line[after] == ' ')
                after++;
            const bool key = after < line.size() && line[after] == ':' && close - i - 1 <= options.key_bytes;
            masked += first;
            if (key)
                append_numbers_masked(line.substr(i + 1, close - i - 1), masked);
            else
                masked += '*';
            masked += first;
            i = close + 1;
            continue;
        }
        size_t end = i;
        while (end < line.size() && line[end] != ' ' && line[end] != '\t' && line[end] != '\r')
            end++;
        append_word_masked(line.substr(i, end - i), options, masked);
        i = end;
    }
    // "* * *" and "# # #" say no more than one of them
    const size_t start = out.size();
    for (size_t k = 0; k < masked.size(); k++) {
        const char c = masked[k];
        const size_t n = out.size() - start;
        const bool alone = (c == '*' || c == '#') && (k + 1 == masked.size() || masked[k + 1] == ' ');
        const bool repeats = alone && n >= 2 && out[start + n - 1] == ' ' && out[start + n - 2] == c &&
                             (n == 2 || out[start + n - 3] == ' ');
        if (repeats) {
            out.pop_back();  // the blank before the repeated mask
            continue;
        }
        out += c;
    }
    if (out.size() - start > bytes)
        out.resize(start + utf8_floor(std::string_view(out).substr(start), bytes));
    while (out.size() > start && out.back() == ' ')
        out.pop_back();
}

// The first `words` words of a masked line.
inline std::string_view first_words(std::string_view masked, size_t words) {
    size_t at = 0;
    for (size_t k = 0; k < words && at != std::string_view::npos; k++)
        at = masked.find(' ', at + (k ? 1 : 0));
    return at == std::string_view::npos ? masked : masked.substr(0, at);
}

// The first line of `text` that is not blank, and the last one if there are several (else empty).
inline void first_and_last_line(std::string_view text, std::string_view& first, std::string_view& last) {
    first = {};
    last = {};
    size_t at = 0;
    while (at < text.size()) {
        size_t end = text.find('\n', at);
        if (end == std::string_view::npos)
            end = text.size();
        const std::string_view line = text.substr(at, end - at);
        if (line.find_first_not_of(" \t\r") != std::string_view::npos) {
            if (first.data() == nullptr)
                first = line;
            else
                last = line;
        }
        at = end + 1;
    }
}

// Makes the patterns of events. One per thread: it keeps its buffers.
class PatternMaker {
public:
    explicit PatternMaker(const PatternOptions& options) : options_(options) {}

    // event: the text of an event as the log has it.
    void make(std::string_view event, EventPatterns& out) {
        tokens_.clear();
        keys_.clear();
        arguments_.clear();
        best_rank_ = (int)PATTERN_PAYLOAD_KEYS.size();
        best_.clear();
        best_tail_.clear();
        arguments_depth_ = 0;
        std::string& frame = out.text[0];
        frame.clear();
        if (walk(event)) {
            for (const std::string& token : tokens_) {
                if (frame.size() + token.size() > options_.frame_bytes)
                    break;
                if (!frame.empty())
                    frame += ' ';
                frame += token;
            }
            if (frame.empty())  // no labels: the names of its members say what it is
                frame = "{" + keys_ + "}";
            plain_.clear();
            plain_tail_.clear();
            if (best_rank_ < (int)PATTERN_PAYLOAD_KEYS.size())
                unescape(best_, plain_);
            if (!best_tail_.empty())
                unescape(best_tail_, plain_tail_);
            finish(best_rank_ < (int)PATTERN_PAYLOAD_KEYS.size() ? PATTERN_PAYLOAD_KEYS[best_rank_]
                                                                 : std::string_view(),
                   !best_tail_.empty(), out);
        } else {
            frame = "(text)";
            plain_.assign(event.substr(0, HEAD_BYTES));
            const std::string_view tail = tail_of(event);
            plain_tail_.assign(tail);
            finish({}, !tail.empty(), out);
        }
    }

private:
    static constexpr size_t HEAD_BYTES = 1024;     // of a string: the first line is looked for in its first bytes
    static constexpr size_t TAIL_BYTES = 512;      // and the last line in its last bytes
    static constexpr size_t NESTED_BYTES = 16384;  // of arguments that are JSON inside a string
    static constexpr size_t PREFIX_BYTES = 48;     // a time stamp before the JSON of an event is passed over
    static constexpr size_t LABEL_BYTES = 40;
    static constexpr size_t TOP_KEYS = 8;

    struct Visitor {
        PatternMaker& maker;
        int base;  // depth of the string that holds this JSON, 0: the event itself
        JsonEnter enter(std::string_view key, JsonKind kind, int depth) { return maker.enter(key, kind, base + depth); }
        void member(std::string_view key, JsonKind kind, std::string_view raw, int depth) {
            maker.member(key, kind, raw, base + depth);
        }
    };

    static std::string_view tail_of(std::string_view text) {
        return text.size() > HEAD_BYTES ? text.substr(text.size() - TAIL_BYTES) : std::string_view();
    }

    // Walks the JSON object of an event, which may come after a short prefix such as "[time] ". false: no JSON.
    bool walk(std::string_view event) {
        size_t start = 0;
        while (start < event.size() && (event[start] == ' ' || event[start] == '\n'))
            start++;
        if (start >= event.size())
            return false;
        if (event[start] != '{') {
            start = event.substr(0, PREFIX_BYTES).find("{\"");
            if (start == std::string_view::npos)
                return false;
        }
        Visitor visitor{*this, 0};
        JsonWalker<Visitor> walker(event.substr(start), visitor);
        const bool whole = walker.walk();
        close_arguments(0);
        return whole;
    }

    // One piece of the frame. A piece that the frame has already is not said again: an event with five results of
    // the same kind is of that kind.
    void token(std::string_view text) {
        if (std::find(tokens_.begin(), tokens_.end(), text) == tokens_.end() && tokens_.size() < 32)
            tokens_.emplace_back(text);
    }
    // The names of the arguments end when the walk leaves their container.
    void close_arguments(int depth) {
        if (arguments_depth_ && depth < arguments_depth_) {
            arguments_ += ')';
            token(arguments_);
            arguments_.clear();
            arguments_depth_ = 0;
        }
    }
    void member_name(std::string_view key, int depth) {
        if (depth == 1 && !arguments_depth_ && std::count(keys_.begin(), keys_.end(), ',') + 1 < (long)TOP_KEYS) {
            if (!keys_.empty())
                keys_ += ',';
            keys_ += key;
        }
        if (depth != arguments_depth_ || arguments_.size() > options_.frame_bytes)
            return;
        if (arguments_.back() != '(')
            arguments_ += ',';
        arguments_ += key;
    }
    void open_arguments(int depth) {
        if (arguments_depth_)
            return;
        arguments_depth_ = depth + 1;
        arguments_ = "(";
    }
    JsonEnter enter(std::string_view key, JsonKind kind, int depth) {
        close_arguments(depth);
        if (pattern_rank(PATTERN_ENVELOPE_KEYS, key) >= 0)
            return JsonEnter::SKIP;
        member_name(key, depth);
        if (kind == JsonKind::OBJECT && pattern_rank(PATTERN_ARGUMENT_KEYS, key) >= 0)
            open_arguments(depth);
        return JsonEnter::WALK;
    }
    void member(std::string_view key, JsonKind kind, std::string_view raw, int depth) {
        close_arguments(depth);
        const bool argument = arguments_depth_ && depth >= arguments_depth_;
        if (kind == JsonKind::OTHER) {
            member_name(key, depth);
            if (!argument && pattern_rank(PATTERN_FAILURE_KEYS, key) >= 0 && raw != "false" && raw != "0" &&
                raw != "null")
                token("failed");
            return;
        }
        if (kind != JsonKind::STRING)
            return;
        member_name(key, depth);
        if (!argument && raw.size() <= LABEL_BYTES && is_label(key, raw)) {
            label_.assign(key);
            label_ += '=';
            append_numbers_masked(raw, label_);
            if (std::count(label_.begin(), label_.end(), '#') < 2)  // several numbers: an id, not a kind
                token(label_);
            return;
        }
        // arguments as JSON inside a string (the form of the OpenAI API): their names and strings count as well
        const bool nested = pattern_rank(PATTERN_ARGUMENT_KEYS, key) >= 0 && raw.size() > 4 && raw[0] == '{' &&
                            !arguments_depth_ && depth < 16;
        if (nested) {
            std::string inner;
            unescape(raw, inner, NESTED_BYTES);
            open_arguments(depth);
            Visitor visitor{*this, depth};
            JsonWalker<Visitor> walker(inner, visitor);
            walker.walk();  // cut off arguments: what was walked so far counts
            close_arguments(depth);
            return;
        }
        const int rank = pattern_rank(PATTERN_PAYLOAD_KEYS, key);
        if (rank < 0 || rank >= best_rank_ || blank(raw))
            return;
        best_rank_ = rank;
        best_.assign(raw.substr(0, HEAD_BYTES));  // a copy: nested arguments live in a buffer that goes away
        best_tail_.assign(tail_of(raw));
    }
    static bool is_label(std::string_view key, std::string_view raw) {
        if (raw.empty())
            return false;
        for (const char c : raw) {
            if (c == ' ' || c == '\\' || (u8)c < 0x20)
                return false;
        }
        if (pattern_rank(PATTERN_LABEL_KEYS, key) >= 0)
            return true;
        return pattern_rank(PATTERN_SPEAKER_KEYS, key) >= 0 && pattern_rank(PATTERN_ROLES, raw) >= 0;
    }
    static bool blank(std::string_view raw) {
        for (const char c : raw) {
            if (c != ' ' && c != '\\' && c != 'n' && c != 't' && c != 'r')
                return false;
        }
        return true;
    }
    // Levels 1 to 3 from the frame and the string in plain_ (and its end in plain_tail_), and the numbers.
    void finish(std::string_view key, bool long_string, EventPatterns& out) {
        std::string_view first;
        std::string_view last;
        first_and_last_line(plain_, first, last);
        if (long_string) {  // the end of a long string is in plain_tail_, which may start in the middle of a line
            const size_t line_start = plain_tail_.find('\n');
            const std::string_view whole =
                std::string_view(plain_tail_).substr(line_start == std::string::npos ? 0 : line_start + 1);
            std::string_view only;
            std::string_view very_last;
            first_and_last_line(whole, only, very_last);
            last = very_last.empty() ? only : very_last;
        }
        const std::string& frame = out.text[0];
        if (first.empty()) {
            for (int level = 1; level < PATTERN_LEVELS; level++)
                out.text[level] = frame;
        } else {
            line_.clear();
            append_line_masked(first, options_, options_.line_words, options_.line_bytes, line_);
            std::string start = frame + " | ";
            if (!key.empty()) {
                start += key;
                start += ": ";
            }
            out.text[1] = start;
            out.text[1] += first_words(line_, options_.head_words);
            out.text[2] = start + line_;
            out.text[3] = out.text[2];
            if (!last.empty()) {
                out.text[3] += " .. ";
                append_line_masked(last, options_, options_.last_words, options_.last_bytes, out.text[3]);
            }
        }
        out.hash[0] = pattern_hash(frame);
        for (int level = 1; level < PATTERN_LEVELS; level++) {
            const bool same = out.text[level] == out.text[level - 1];
            out.hash[level] = same ? out.hash[level - 1] : pattern_hash(out.text[level]) ^ out.hash[level - 1] * 31;
        }
    }

    PatternOptions options_;
    std::vector<std::string> tokens_;  // the pieces of the frame so far
    std::string keys_;                 // the names of the first members of the event
    std::string arguments_;            // "(name,name" while the walk is inside the arguments of a call
    std::string label_;
    std::string line_;
    std::string best_;       // the most telling string so far, its first bytes
    std::string best_tail_;  // and its last bytes if it is long
    std::string plain_;
    std::string plain_tail_;
    int best_rank_ = 0;
    int arguments_depth_ = 0;  // members at this depth are arguments of a call, 0: not inside arguments
};

}  // namespace ilogs_search
