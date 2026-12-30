// A small reader for the JSON of one event. It does not build a tree: it walks the text once and reports the members
// it passes, so that a tool can pick a command, a path or a message out of an event of several megabytes cheaply.
// Text that is not JSON is simply not walked (walk returns false) and the caller shows it as it is.
#pragma once
#include <cstring>
#include <string>
#include <string_view>
namespace ilogs_search::audit {
enum class JsonKind { STRING, OBJECT, ARRAY, OTHER };

enum class JsonEnter { WALK, SKIP, RAW };

// Visitor:
//   enter(key, kind, depth) is asked before an object or array inside the event: WALK reports its members, SKIP passes
//     over it, RAW passes over it and reports it whole.
//   member(key, kind, raw, depth) is called for every string (raw: the text between the quotes, still escaped), for
//     every number, true, false, null (OTHER), and for containers entered as RAW (raw: the whole value).
// The items of an array are reported under the key of the array.
template <class Visitor> class JsonWalker {
public:
    JsonWalker(std::string_view text, Visitor& visitor)
        : at_(text.data()), end_(text.data() + text.size()), visitor_(visitor) {}

    bool walk() {
        skip_space();
        if (at_ >= end_ || (*at_ != '{' && *at_ != '['))
            return false;
        return value({}, 0);
    }

private:
    static constexpr int MAX_DEPTH = 24;  // deeper values are skipped, not walked
    const char* at_;
    const char* end_;
    Visitor& visitor_;

    void skip_space() {
        while (at_ < end_ && (*at_ == ' ' || *at_ == '\n' || *at_ == '\t' || *at_ == '\r'))
            at_++;
    }
    // After the opening quote: moves behind the closing quote. raw: the text between them.
    bool string(std::string_view& raw) {
        const char* start = at_;
        for (;;) {
            const char* quote = (const char*)memchr(at_, '"', (size_t)(end_ - at_));
            if (!quote)
                return false;
            const char* back = quote;
            while (back > start && back[-1] == '\\')
                back--;
            at_ = quote + 1;
            if ((quote - back) % 2 == 0) {  // an even number of backslashes before it: the quote is not escaped
                raw = {start, (size_t)(quote - start)};
                return true;
            }
        }
    }
    // Moves behind a value without reporting what is inside.
    bool skip_value() {
        skip_space();
        if (at_ >= end_)
            return false;
        if (*at_ == '"') {
            std::string_view raw;
            at_++;
            return string(raw);
        }
        if (*at_ != '{' && *at_ != '[') {
            while (at_ < end_ && *at_ != ',' && *at_ != '}' && *at_ != ']')
                at_++;
            return true;
        }
        int open = 0;
        while (at_ < end_) {
            const char c = *at_++;
            if (c == '"') {
                std::string_view raw;
                if (!string(raw))
                    return false;
            } else if (c == '{' || c == '[') {
                open++;
            } else if (c == '}' || c == ']') {
                if (--open == 0)
                    return true;
            }
        }
        return false;
    }
    bool value(std::string_view key, int depth) {
        skip_space();
        if (at_ >= end_)
            return false;
        const char* start = at_;
        if (*at_ == '"') {
            std::string_view raw;
            at_++;
            if (!string(raw))
                return false;
            visitor_.member(key, JsonKind::STRING, raw, depth);
            return true;
        }
        if (*at_ != '{' && *at_ != '[') {
            if (!skip_value())
                return false;
            visitor_.member(key, JsonKind::OTHER, {start, (size_t)(at_ - start)}, depth);
            return true;
        }
        const bool object = *at_ == '{';
        const JsonKind kind = object ? JsonKind::OBJECT : JsonKind::ARRAY;
        const JsonEnter how = depth == 0           ? JsonEnter::WALK
                              : depth >= MAX_DEPTH ? JsonEnter::SKIP
                                                   : visitor_.enter(key, kind, depth);
        if (how != JsonEnter::WALK) {
            if (!skip_value())
                return false;
            if (how == JsonEnter::RAW)
                visitor_.member(key, kind, {start, (size_t)(at_ - start)}, depth);
            return true;
        }
        at_++;
        if (!(object ? members(depth + 1) : items(key, depth + 1)))
            return false;
        at_++;  // the closing bracket
        return true;
    }
    bool members(int depth) {
        for (;;) {
            skip_space();
            if (at_ < end_ && *at_ == '}')
                return true;
            if (at_ >= end_ || *at_ != '"')
                return false;
            std::string_view key;
            at_++;
            if (!string(key))
                return false;
            skip_space();
            if (at_ >= end_ || *at_ != ':')
                return false;
            at_++;
            if (!value(key, depth))
                return false;
            skip_space();
            if (at_ < end_ && *at_ == ',')
                at_++;
        }
    }
    // The items of an array are reported under the key of the array.
    bool items(std::string_view key, int depth) {
        for (;;) {
            skip_space();
            if (at_ < end_ && *at_ == ']')
                return true;
            if (at_ >= end_)
                return false;
            const char* item = at_;
            if (!value(key, depth))
                return false;
            skip_space();
            if (at_ < end_ && *at_ == ',')
                at_++;
            if (at_ == item)
                return false;  // a closing brace where an item should be: no JSON, and the walk would never end
        }
    }
};

inline void append_utf8(std::string& out, u32 c) {
    if (c < 0x80) {
        out += (char)c;
    } else if (c < 0x800) {
        out += (char)(0xC0 | c >> 6);
        out += (char)(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
        out += (char)(0xE0 | c >> 12);
        out += (char)(0x80 | (c >> 6 & 0x3F));
        out += (char)(0x80 | (c & 0x3F));
    } else {
        out += (char)(0xF0 | c >> 18);
        out += (char)(0x80 | (c >> 12 & 0x3F));
        out += (char)(0x80 | (c >> 6 & 0x3F));
        out += (char)(0x80 | (c & 0x3F));
    }
}

inline bool hex4(const char* p, const char* end, u32& value) {
    if (end - p < 4)
        return false;
    value = 0;
    for (int i = 0; i < 4; i++) {
        const char c = p[i];
        const int digit = c >= '0' && c <= '9'   ? c - '0'
                          : c >= 'a' && c <= 'f' ? c - 'a' + 10
                          : c >= 'A' && c <= 'F' ? c - 'A' + 10
                                                 : -1;
        if (digit < 0)
            return false;
        value = value << 4 | (u32)digit;
    }
    return true;
}

// Appends the string that the escaped text `raw` stands for; at most `most` bytes of raw are read.
// An escape that is not valid JSON is copied as it is: logs are not always clean.
inline void unescape(std::string_view raw, std::string& out, size_t most = ~(size_t)0) {
    const char* p = raw.data();
    const char* end = p + std::min(raw.size(), most);
    while (p < end) {
        if (*p != '\\' || p + 1 >= end) {
            out += *p++;
            continue;
        }
        const char c = p[1];
        p += 2;
        switch (c) {
        case 'n':
            out += '\n';
            break;
        case 't':
            out += '\t';
            break;
        case 'r':
            out += '\r';
            break;
        case 'b':
            out += '\b';
            break;
        case 'f':
            out += '\f';
            break;
        case 'u': {
            u32 high = 0;
            u32 low = 0;
            if (!hex4(p, end, high)) {
                out += "\\u";
                break;
            }
            p += 4;
            const bool pair = high >= 0xD800 && high < 0xDC00 && end - p >= 6 && p[0] == '\\' && p[1] == 'u' &&
                              hex4(p + 2, end, low) && low >= 0xDC00 && low < 0xE000;
            if (pair) {
                p += 6;
                append_utf8(out, 0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00));
            } else if (high >= 0xD800 && high < 0xE000) {
                append_utf8(out, 0xFFFD);  // half of a pair
            } else {
                append_utf8(out, high);
            }
            break;
        }
        default:
            out += c;  // \" \\ \/ and anything else: the character itself
        }
    }
}

// The largest length <= n at which `text` can be cut without splitting a UTF-8 character.
inline size_t utf8_floor(std::string_view text, size_t n) {
    if (n >= text.size())
        return text.size();
    while (n > 0 && ((u8)text[n] & 0xC0) == 0x80)
        n--;
    return n;
}
// The smallest position >= n at which a UTF-8 character starts.
inline size_t utf8_ceil(std::string_view text, size_t n) {
    while (n < text.size() && ((u8)text[n] & 0xC0) == 0x80)
        n++;
    return std::min(n, text.size());
}
}  // namespace ilogs_search::audit
