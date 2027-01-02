// The Python module ilogs_logs: reads log lines for prepare.py and fields.py.
//
//   cut(lines, head, first, other)      jsonl to the text and metadata of its events, as prepare.py keeps them;
//                                       other(line, number): Python reads a line that is odd or no JSON
//   Reader(keys, names, learn).read(..) what every event says, for the columns of fields.py and the files of
//   sessions.py
//
// What an event says about roles, tools, calls and agents is decided in Python alone (fields.py, agents.py, forks.py).
// Logs repeat their form, not their values: 300,000 events have about 3,000 forms. So a form is read once by Python,
// with marks in place of its values (forms.py). The answer, where the marks tell which value goes where, serves for all
// events of the form. Python itself reads an event that is odd in any way, all events while forms do not repeat, and
// some of the others to compare: should one differ, fields.py has Python read all of them.
#include "core/types.hpp"
#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <immintrin.h>
#include <map>
#include <optional>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace py = pybind11;
namespace ilogs_search {
typedef std::string_view Text;
struct Odd {};  // no JSON, or something in it that is left to Python

// ---- JSON
static u32 hex4(const char* p, const char* end) {
    u32 v = 0;
    for (int k = 0; k < 4; k++, p++) {
        if (p >= end || !isxdigit((u8)*p))
            throw Odd();
        v = v << 4 | (u32)(*p <= '9' ? *p - '0' : (*p | 32) - 'a' + 10);
    }
    return v;
}
// a place in a JSON text. What orjson does not read is Odd
struct Json {
    const char *p, *const end;
    explicit Json(Text x) : p(x.data()), end(p + x.size()) {}
    char next() {  // the first character that is no space
        while (p < end && (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r'))
            p++;
        return p < end ? *p : '\0';
    }
    bool take(char c) {
        const bool is = p < end && next() == c;
        p += is;
        return is;
    }
    void need(char c) {
        if (!take(c))
            throw Odd();
    }
    void done() {
        next();
        if (p < end)
            throw Odd();
    }
    // the text between the quotes
    Text string(bool& escaped) {
        need('"');
        const char* const from = p;
        for (escaped = false;; escaped = true) {
            for (;; p += 64) {
                if (p >= end)
                    throw Odd();
                const u64 n = end - p;
                const __m512i x = _mm512_maskz_loadu_epi8(n < 64 ? (1ULL << n) - 1 : ~0ULL, p);
                if (const u64 stop = _mm512_cmpeq_epi8_mask(x, _mm512_set1_epi8('"')) |
                                     _mm512_cmpeq_epi8_mask(x, _mm512_set1_epi8('\\')) |
                                     _mm512_cmplt_epu8_mask(x, _mm512_set1_epi8(32))) {
                    p += __builtin_ctzll(stop);
                    break;
                }
            }
            if (p >= end || (u8)*p < 32)
                throw Odd();
            if (*p == '"')
                return {from, (size_t)(p++ - from)};
            if (end - p < 2 || !p[1] || !strchr("\"\\/bfnrtu", p[1]))
                throw Odd();
            p += 2;
            if (p[-1] != 'u')
                continue;
            const u32 v = hex4(p, end);
            p += 4;
            if (v < 0xD800 || v >= 0xE000)
                continue;
            if (v >= 0xDC00 || end - p < 2 || p[0] != '\\' || p[1] != 'u')  // half of a character
                throw Odd();
            const u32 low = hex4(p + 2, end);
            if (low < 0xDC00 || low >= 0xE000)
                throw Odd();
            p += 6;
        }
    }
    // a number, true, false or null
    Text word() {
        const char* const from = p;
        const auto digits = [&] {
            const char* const a = p;
            while (p < end && isdigit((u8)*p))
                p++;
            return p - a;
        };
        for (const Text x : {"true", "false", "null"})
            if (Text(p, end - p).substr(0, x.size()) == x) {
                p += x.size();
                return x;
            }
        p += p < end && *p == '-';
        const char* const whole = p;
        const auto n = digits();
        if (!n || n > 18 || (*whole == '0' && n > 1))
            throw Odd();
        if (p < end && *p == '.') {
            p++;
            if (!digits())
                throw Odd();
        }
        if (p < end && (*p | 32) == 'e') {
            p++;
            p += p < end && (*p == '-' || *p == '+');
            const auto e = digits();
            if (!e || e > 2)
                throw Odd();
        }
        return {from, (size_t)(p - from)};
    }
};
// what the text between the quotes stands for
static void plain(Text x, bool escaped, std::string& o) {
    if (!escaped) {
        o += x;
        return;
    }
    const size_t had = o.size();
    o.resize(had + x.size() + 64);  // it gets no longer
    char* to = &o[had];
    for (const char *p = x.begin(), *const end = x.end(); p < end;) {
        const u64 n = std::min<u64>(64, end - p);
        const __m512i block = _mm512_maskz_loadu_epi8(n < 64 ? (1ULL << n) - 1 : ~0ULL, p);
        const u64 k = std::min<u64>(n, _tzcnt_u64(_mm512_cmpeq_epi8_mask(block, _mm512_set1_epi8('\\'))));
        _mm512_storeu_si512(to, block);
        to += k;
        p += k;
        if (k == n)
            continue;
        const char e = p[1];
        p += 2;
        if (e != 'u') {
            *to++ = e == 'n' ? '\n' : e == 't' ? '\t' : e == 'r' ? '\r' : e == 'b' ? '\b' : e == 'f' ? '\f' : e;
            continue;
        }
        u32 c = hex4(p, end);
        p += 4;
        if (c >= 0xD800 && c < 0xE000) {
            c = 0x10000 + ((c - 0xD800) << 10) + (hex4(p + 2, end) - 0xDC00);
            p += 6;
        }
        const int more = c < 0x80 ? 0 : c < 0x800 ? 1 : c < 0x10000 ? 2 : 3;
        *to++ = (char)(more ? 0xF0 << (3 - more) | c >> 6 * more : c);  // 110xxxxx, 1110xxxx, 11110xxx
        for (int i = more - 1; i >= 0; i--)
            *to++ = (char)(0x80 | (c >> 6 * i & 63));
    }
    o.resize(to - o.data());
}
// Writes the object at j as orjson.dumps(orjson.loads(..)) does, without the key `without`, whose string goes to `cut`
struct Rewriter {
    std::vector<Text> keys;  // of the objects around the place
    std::string room;
    bool found = false;  // the key `without`
    void string(Json& j, std::string& o) {
        bool escaped;
        const Text x = j.string(escaped);
        o += '"';
        if (!escaped)
            o += x;
        else {
            room.clear();
            plain(x, true, room);
            for (const char c : room) {
                const char short_form = c == '"'    ? '"'
                                        : c == '\\' ? '\\'
                                        : c == '\n' ? 'n'
                                        : c == '\t' ? 't'
                                        : c == '\r' ? 'r'
                                        : c == '\b' ? 'b'
                                        : c == '\f' ? 'f'
                                                    : '\0';
                if (short_form)
                    (o += '\\') += short_form;
                else if ((u8)c < 32) {
                    char u[8];
                    snprintf(u, sizeof u, "\\u%04x", c);
                    o += u;
                } else
                    o += c;
            }
        }
        o += '"';
    }
    // a number, true, false or null: Odd if orjson could write it in another way
    static Text word(Text x) {
        const Text n = x.substr(x[0] == '-');
        const size_t point = n.find('.');
        if (isalpha((u8)x[0]) || (n.find_first_of(".e") == Text::npos && x != "-0"))
            return x;
        // up to 15 digits, from 0.0001 on: a float has no shorter name
        if (point == Text::npos || point > 15 || n.find_first_of("eE") != Text::npos || n.substr(0, 6) == "0.0000" ||
            (n.back() == '0' && point + 2 < n.size()))
            throw Odd();
        if (n.size() > 16) {  // is there a shorter one?
            double v;
            char name[400];
            std::from_chars(n.begin(), n.end(), v);
            if (Text(name, std::to_chars(name, std::end(name), v, std::chars_format::fixed).ptr - name) != n)
                throw Odd();
        }
        return x;
    }
    void value(Json& j, std::string& o, Text without = {}, std::string* cut = nullptr, int depth = 0) {
        const char c = j.next();
        if (c == '"')
            return string(j, o);
        if (c != '{' && c != '[') {
            o += word(j.word());
            return;
        }
        if (depth > 100)
            throw Odd();
        const size_t first = keys.size();
        const char close = c == '{' ? '}' : ']';
        j.p++;
        o += c;
        const size_t start = o.size();
        if (!j.take(close)) {
            do {
                const size_t was = o.size();
                if (was > start)
                    o += ',';
                bool left_out = false;
                if (c == '{') {
                    bool escaped;
                    const Text key = j.string(escaped);
                    if (escaped || std::find(keys.begin() + first, keys.end(), key) != keys.end())
                        throw Odd();
                    keys.push_back(key);
                    j.need(':');
                    left_out = !without.empty() && key == without;
                    ((o += '"') += key) += "\":";
                }
                if (left_out && cut) {
                    bool escaped;
                    const Text x = j.string(escaped);
                    plain(x, escaped, *cut);
                    found = true;
                } else
                    value(j, o, {}, nullptr, depth + 1);
                if (left_out)
                    o.resize(was);
            } while (j.take(','));
            j.need(close);
        }
        keys.resize(first);
        o += close;
    }
};

static bool is_utf8(Text x) {
    for (size_t i = 0; i < x.size();) {
        const u64 left = x.size() - i;
        const __m512i block = _mm512_maskz_loadu_epi8(left < 64 ? (1ULL << left) - 1 : ~0ULL, &x[i]);
        const u64 high = _mm512_movepi8_mask(block);
        if (!high) {
            i += 64;
            continue;
        }
        i += __builtin_ctzll(high);
        const u8 c = x[i];
        const int more = c >= 0xC2 && c <= 0xDF ? 1 : c >= 0xE0 && c <= 0xEF ? 2 : c >= 0xF0 && c <= 0xF4 ? 3 : 0;
        if (!more || i + more >= x.size())
            return false;
        const u8 second = x[i + 1];
        if (second < (c == 0xE0   ? 0xA0
                      : c == 0xF0 ? 0x90
                                  : 0x80) ||
            second > (c == 0xED   ? 0x9F
                      : c == 0xF4 ? 0x8F
                                  : 0xBF))
            return false;
        for (int k = 2; k <= more; k++)
            if (((u8)x[i + k] & 0xC0) != 0x80)
                return false;
        i += more + 1;
    }
    return true;
}

template <class T> static py::array_t<T> array_of(const std::vector<T>& v) {
    return py::array_t<T>(v.size(), v.data());
}

// the same without a copy
template <class V> static py::array given(V&& v) {
    V* const own = new V(std::move(v));
    typedef std::conditional_t<sizeof(typename V::value_type) == 1, u8, typename V::value_type> T;
    return py::array_t<T>(own->size(), (const T*)own->data(), py::capsule(own, [](void* p) { delete (V*)p; }));
}

// lines: whole lines of jsonl. Returns the text and the metadata of the events, each with the places where they start.
// head: how a line of metadata begins, before its number; first: number of the first line. other(line): the text and
// the metadata of an odd one, None if it is empty. Returns also the number of lines
static py::tuple cut(Text lines, Text head, const u64 first, const py::function& other) {
    std::string text, meta;
    std::vector<u64> text_at, meta_at;
    text.reserve(lines.size());
    Rewriter w;
    u64 n = 0;
    // After an odd line the next is left to Python without a look at it, after the next odd one 3, then 7, 15, 31: so
    // logs of odd lines cost little more than with Python alone
    u32 odd = 0, leave = 0;
    // a file can begin with a byte order mark, which is no part of its first line
    for (size_t a = !first && lines.substr(0, 3) == "\xEF\xBB\xBF" ? 3 : 0; a < lines.size(); n++) {
        const size_t e = std::min(lines.find('\n', a), lines.size());
        const Text line = lines.substr(a, e - a);
        a = e + 1;
        text_at.push_back(text.size());
        meta_at.push_back(meta.size());
        text += '\xFF';
        ((meta += head) += std::to_string(first + n)) += ",\"metadata\":";
        const size_t t = text.size(), m = meta.size();
        bool done = false;
        if (leave)
            leave--;
        else
            try {
                Json j(line);
                w.keys.clear();
                w.found = false;
                if (j.next() != '{' || !is_utf8(line))
                    throw Odd();
                w.value(j, meta, "text", &text);
                j.done();
                if (!w.found)
                    throw Odd();
                done = true;
                odd = 0;
            } catch (const Odd&) {
                leave = odd = std::min(2 * odd + 1, 31u);
            }
        if (!done) {
            text.resize(t);
            meta.resize(m);
            const py::object event = other(py::bytes(line.data(), line.size()), first + n);
            if (event.is_none()) {
                text.resize(text_at.back());
                meta.resize(meta_at.back());
                text_at.pop_back();
                meta_at.pop_back();
                continue;
            }
            const auto x = event.cast<std::pair<std::string, std::string>>();
            text += x.first;
            meta += x.second;
        }
        meta += "}\n";
    }
    return py::make_tuple(n, given(std::move(text)), given(std::move(meta)), given(std::move(text_at)),
                          given(std::move(meta_at)));
}

// ---- what events say
// 64 bits of BLAKE2b, as hashlib.blake2b(x, digest_size=8), never 0 (agents.number)
static u64 number(Text x) {
    static constexpr u64 IV[8] = {0x6A09E667F3BCC908, 0xBB67AE8584CAA73B, 0x3C6EF372FE94F82B, 0xA54FF53A5F1D36F1,
                                  0x510E527FADE682D1, 0x9B05688C2B3E6C1F, 0x1F83D9ABFB41BD6B, 0x5BE0CD19137E2179};
    static constexpr u8 ORDER[10][16] = {
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
        {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4}, {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
        {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13}, {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
        {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11}, {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
        {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5}, {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0}};
    u64 h[8];
    memcpy(h, IV, sizeof h);
    h[0] ^= 0x01010008;
    size_t done = 0;
    do {
        u64 m[16] = {}, v[16];
        const size_t n = std::min<size_t>(128, x.size() - done);
        memcpy(m, x.data() + done, n);
        done += n;
        memcpy(v, h, 64);
        memcpy(v + 8, IV, 64);
        v[12] ^= done;
        v[14] ^= done == x.size() ? ~0ULL : 0;
        const auto turn = [](u64 a, int k) {
            return a >> k | a << (64 - k);
        };
        for (int r = 0; r < 12; r++) {
            const u8* const o = ORDER[r % 10];
            const auto mix = [&](int i, int a, int b, int c, int d) {
                v[a] += v[b] + m[o[2 * i]];
                v[d] = turn(v[d] ^ v[a], 32);
                v[c] += v[d];
                v[b] = turn(v[b] ^ v[c], 24);
                v[a] += v[b] + m[o[2 * i + 1]];
                v[d] = turn(v[d] ^ v[a], 16);
                v[c] += v[d];
                v[b] = turn(v[b] ^ v[c], 63);
            };
            for (int i = 0; i < 4; i++)
                mix(i, i, 4 + i, 8 + i, 12 + i);
            for (int i = 0; i < 4; i++)
                mix(4 + i, i, 4 + (i + 1) % 4, 8 + (i + 2) % 4, 12 + (i + 3) % 4);
        }
        for (int i = 0; i < 8; i++)
            h[i] ^= v[i] ^ v[i + 8];
    } while (done < x.size());
    return h[0] ? h[0] : 1;
}
static constexpr double LATEST = 4e9;  // as in fields.py
// seconds since 1970 of a time in a log, as fields.when: 0 if it is none
static u32 seconds_of(Text x, bool is_string) {
    if (!is_string) {
        const std::string s(x);
        double v = strtod(s.c_str(), nullptr);
        if (v > 1e11 && v < 1e20 && x.find_first_of(".eE") == Text::npos)  // not every whole number is a double
            v = (double)((__float128)strtoll(s.c_str(), nullptr, 10) / 1000);
        while (v > 1e11 && v < 1e20)
            v /= 1000;
        return v > 1e9 && v < LATEST ? (u32)v : 0;
    }
    if (x.find('\\') != Text::npos || std::any_of(x.begin(), x.end(), [](char c) { return c < 0; }))
        throw Odd();
    if (x.size() < 19 || x[4] != '-')
        return 0;
    // 2026-01-31T23:59:59, then maybe .123 and Z or +01:00; whatever else there may be is Odd
    const auto two = [&](size_t i, int most) {
        const int v = isdigit((u8)x[i]) && isdigit((u8)x[i + 1]) ? 10 * (x[i] - '0') + x[i + 1] - '0' : 100;
        if (v > most)
            throw Odd();
        return v;
    };
    const int year = 100 * two(0, 99) + two(2, 99), month = two(5, 12), day = two(8, 31);
    const bool leap = year % 4 == 0 && (year % 100 || year % 400 == 0);
    const int days[] = {31, 28 + leap, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (year < 1 || month < 1 || day < 1 || day > days[month - 1] || x[7] != '-' || (x[10] != 'T' && x[10] != ' ') ||
        x[13] != ':' || x[16] != ':')
        throw Odd();
    const long y = year - 1;
    long s = 365 * y + y / 4 - y / 100 + y / 400 + day - 1 - 719162;
    for (int k = 0; k < month - 1; k++)
        s += days[k];
    s = s * 86400 + two(11, 23) * 3600 + two(14, 59) * 60 + two(17, 59);
    size_t i = 19;
    if (i < x.size() && x[i] == '.') {
        while (++i < x.size() && isdigit((u8)x[i])) {
        }
        if (i == 20)
            throw Odd();
    }
    if (x.size() == i + 6 && (x[i] == '+' || x[i] == '-') && x[i + 3] == ':')
        s -= (x[i] == '+' ? 1 : -1) * (two(i + 1, 23) * 3600 + two(i + 4, 59) * 60);
    else if (i != x.size() && x.substr(i) != "Z")
        throw Odd();
    return s > 0 && s < LATEST ? (u32)s : 0;
}
// a string as Python gives it, or from a mold: its pieces, with values of the event between them (forms.py)
struct Mold {
    enum { TEXT, VALUE, SECONDS, RAW, CONTENT };  // RAW: the text of the event, CONTENT: without its time
    struct Piece {
        int what, leaf;
        std::string text;
    };
    std::vector<Piece> pieces;
    Mold() = default;
    // A mark is U+E000 + what and U+E100 + leaf, each 3 bytes of UTF-8
    Mold(const std::string& x, bool marks) {
        const auto at = [&](size_t i) {
            return i + 3 <= x.size() && ((u8)x[i] & 0xF0) == 0xE0
                       ? (x[i] & 15) << 12 | (x[i + 1] & 63) << 6 | (x[i + 2] & 63)
                       : 0;
        };
        for (size_t i = 0; i < x.size();) {
            const int what = marks ? at(i) - 0xE000 : 0;
            if (what >= VALUE && what <= CONTENT) {
                pieces.push_back({what, at(i + 3) - 0xE100, {}});
                i += 6;
                continue;
            }
            if (pieces.empty() || pieces.back().what != TEXT)
                pieces.push_back({TEXT, 0, {}});
            pieces.back().text += x[i++];
        }
    }
};
// a number that Python gives, or that of a string from a mold
struct Number {
    u64 is = 0;
    bool made = false;
    Mold of;
};
// what the events of one form say (forms.py)
struct Answer {
    std::vector<Mold> columns, tools;
    int64_t time;  // -1 - leaf for the time of the event
    struct Call {
        Number hash, ident;
        int outcome;
        u32 tool;
        std::string name;  // of a call whose arguments are a value: Python makes the hash
        int arguments;
    };
    std::vector<Call> calls;
    std::vector<std::pair<Number, bool>> results;
    std::vector<std::pair<int, Mold>> facts, session;  // by the number of the field
    struct Spawned {
        Mold agent, call;
        bool sure;
    };
    std::vector<Spawned> spawned;
    Number ident, parent, key;
    int mark;
    Answer(const py::tuple& t, bool marks) : time(t[2].cast<int64_t>()), mark(t[11].cast<int>()) {
        const auto number = [&](const py::handle& x) {
            return py::isinstance<py::bytes>(x) ? Number{0, true, Mold(x.cast<std::string>(), marks)}
                                                : Number{x.cast<u64>(), false, {}};
        };
        const auto molds = [&](const py::handle& x, std::vector<Mold>& o) {
            for (const auto y : x)
                o.emplace_back(y.cast<std::string>(), marks);
        };
        const auto by_field = [&](const py::handle& x, std::vector<std::pair<int, Mold>>& o) {
            for (const auto y : x) {
                const auto [k, v] = y.cast<std::pair<int, std::string>>();
                o.emplace_back(k, Mold(v, marks));
            }
        };
        molds(t[0], columns);
        molds(t[1], tools);
        for (const auto x : t[3]) {
            const py::tuple c = x.cast<py::tuple>();
            Call y{{}, number(c[1]), c[2].cast<int>(), c[3].cast<u32>(), "", -1};
            if (py::isinstance<py::tuple>(c[0]))
                std::tie(y.name, y.arguments) = c[0].cast<std::pair<std::string, int>>();
            else
                y.hash = number(c[0]);
            calls.push_back(std::move(y));
        }
        for (const auto x : t[4]) {
            const py::tuple r = x.cast<py::tuple>();
            results.emplace_back(number(r[0]), r[1].cast<bool>());
        }
        by_field(t[5], facts);
        by_field(t[6], session);
        for (const auto x : t[7]) {
            const auto [agent, call, sure] = x.cast<std::tuple<std::string, std::string, bool>>();
            spawned.push_back({Mold(agent, marks), Mold(call, marks), sure});
        }
        ident = number(t[8]);
        parent = number(t[9]);
        key = number(t[10]);
    }
};
// strings by number, in the order in which they come; 0: ""
struct Codes {
    std::unordered_map<Text, u32> number;
    std::deque<std::string> own{""};
    u32 last = 0;
    u32 of(Text x) {
        if (x == own[last])
            return last;
        const auto i = number.find(x);
        if (i != number.end())
            return last = i->second;
        own.emplace_back(x);
        last = (u32)own.size() - 1;
        if (!x.empty())
            number[own.back()] = last;
        else
            own.pop_back(), last = 0;
        return last;
    }
    py::list values() const {
        py::list o;
        for (const std::string& x : own)
            o.append(py::str(x));
        return o;
    }
};

// How often each form was read by its answer, in all processes of a step: a table in memory that they share, of the
// upper half of the hash of a form and its number. All 0 at first
class Together {
public:
    void in(void* p, size_t bytes) {
        slots_ = (u64*)p;
        while (2 * sizeof(u64) * n_ <= bytes)
            n_ *= 2;
    }
    // adds n events of this form; returns how many there are now, 0: there is no table, or no place in it
    u64 add(u64 hash, u32 n) {
        const u64 tag = hash >> 32 ? hash >> 32 << 32 : 1ULL << 32;
        for (size_t i = 0; slots_ && i < 16; i++) {
            u64* const at = &slots_[(hash + i) & (n_ - 1)];
            u64 x = __atomic_load_n(at, __ATOMIC_RELAXED);
            if (!x && __atomic_compare_exchange_n(at, &x, tag, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
                x = tag;
            if (x >> 32 == tag >> 32)
                return (u32)__atomic_add_fetch(at, n, __ATOMIC_RELAXED);
        }
        return 0;
    }

private:
    u64* slots_ = nullptr;
    size_t n_ = 1;
};
// The answers for forms that a process of a step has learned, for the others: in memory that they share, all 0 at
// first. An entry is written once, and seen when it is complete
class Learned {
public:
    void in(void* p, size_t bytes) {
        all_ = (char*)p;
        bytes_ = bytes;
        u64 none = 0;  // the first process that comes sets where the entries begin
        __atomic_compare_exchange_n(end(), &none, (SLOTS + 1) * sizeof(u64), false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
    }
    // the answer, empty: Python reads the events of this form. nullopt: nobody has learned it
    std::optional<Text> find(u64 hash, Text form) const {
        for (size_t i = 0; all_ && i < 16; i++) {
            const u64 at = __atomic_load_n(slot(hash + i), __ATOMIC_ACQUIRE);
            if (!at)
                break;
            const Entry& e = *(const Entry*)(all_ + at);
            if (e.hash == hash && Text(all_ + at + sizeof e, e.form) == form)
                return Text(all_ + at + sizeof e + e.form, e.answer);
        }
        return {};
    }
    void add(u64 hash, Text form, Text answer) {
        const Entry e = {hash, (u32)form.size(), (u32)answer.size()};
        const u64 size = (sizeof e + form.size() + answer.size() + 7) / 8 * 8;
        // what finds no place is learned by each process
        if (!all_ || __atomic_load_n(end(), __ATOMIC_RELAXED) + size > bytes_)
            return;
        const u64 at = __atomic_fetch_add(end(), size, __ATOMIC_RELAXED);
        if (at + size > bytes_)
            return;
        memcpy(all_ + at, &e, sizeof e);
        memcpy(all_ + at + sizeof e, form.data(), form.size());
        memcpy(all_ + at + sizeof e + form.size(), answer.data(), answer.size());
        for (size_t i = 0; i < 16; i++)
            if (u64 x = 0; __atomic_compare_exchange_n(slot(hash + i), &x, at, false, __ATOMIC_RELEASE,
                                                       __ATOMIC_RELAXED))
                return;
    }

private:
    struct Entry {
        u64 hash;
        u32 form, answer;  // bytes of each, which follow
    };
    static constexpr size_t SLOTS = 1 << 18;
    u64* end() const { return (u64*)all_; }  // of the entries so far
    u64* slot(u64 i) const { return (u64*)all_ + 1 + i % SLOTS; }
    char* all_ = nullptr;
    size_t bytes_ = 0;
};

class [[gnu::visibility("hidden")]] Reader {
public:
    enum { STRING = 1, NUMBER = 2, WHOLE = 4, TIME = 8 };  // of a key, see forms.HOW

    // keys: the keys that Python asks for, and how their values count for the form. learn(text, metadata, leaves):
    // (Answer, that of the form as bytes, b"": none). hash(name, arguments): of a call. small: characters that a name
    // can have
    Reader(const std::map<std::string, int>& keys, int fields, int small, double free, py::function learn,
           py::function hash)
        : slots_(1 << 12, -1), fields_(fields), small_(small), free_(free), left_(free), learn_(std::move(learn)),
          hash_(std::move(hash)) {
        if (keys.size() > 65535)  // a form has two bytes for each
            throw std::runtime_error("the functions that read logs ask for " + std::to_string(keys.size()) +
                                     " different keys (forms.keys()), and a form can have 65535");
        while (slots_.size() < 16 * keys.size())
            slots_.assign(2 * slots_.size(), -1);
        words_ = (keys.size() + 63) / 64;
        for (const auto& [name, how] : keys) {
            size_t i = slot(name);
            while (slots_[i] >= 0)
                i = (i + 1) % slots_.size();
            slots_[i] = (int)keys_.size();
            keys_.push_back({name, how});
        }
    }

    // memory: shared by all processes of the step, for Together and, most of it, Learned
    void share(const py::buffer& memory) {
        shared_ = memory.request(true);
        const size_t all = (size_t)shared_.size * shared_.itemsize, counts = all / 32;
        together_.in(shared_.ptr, counts);
        learned_.in((char*)shared_.ptr + counts, all - counts);
    }

    // text: the text of the events, event d at [from[d], to[d]); meta: their lines of metadata, from meta_at[d] on.
    // all: Python reads all events
    py::dict read(const py::buffer& text, const py::array_t<int64_t>& from, const py::array_t<int64_t>& to,
                  const py::buffer& meta, const py::array_t<int64_t>& meta_at, bool all) {
        const py::buffer_info t = text.request(), m = meta.request();
        const auto a = from.unchecked<1>(), e = to.unchecked<1>(), ma = meta_at.unchecked<1>();
        const size_t n = a.shape(0);
        std::unordered_map<std::string, u64> differ;  // forms with events that say something else to Python
        Out o(n, fields_);
        for (size_t j = 0; j < n; j++) {
            const Text raw((const char*)t.ptr + a(j), e(j) - a(j)), line((const char*)m.ptr + ma(j), ma(j + 1) - ma(j));
            left_ = std::clamp(left_ + SHARE, -COST, free_);
            bool done = false;
            if (!all && left_ >= 0)
                try {
                    left_ -= WALK;
                    read_form(raw, line);
                    done = by_form(raw, line, j, o, differ);
                } catch (const Odd&) {
                }
            if (!done)
                put(ask(raw, line, py::none()).first, j, raw, o);
        }
        py::dict r = o.dict(), counts;
        for (const auto& [form, events] : differ)
            counts[py::bytes(form)] = events;
        r["differ"] = counts;
        return r;
    }

private:
    struct Leaf {
        char kind;  // s: string that can be a name, S: longer, n: whole number, f: other number, w: any value, t:
                    // time
        Text x;     // strings: between the quotes
        bool escaped;
        u32 seconds;
    };
    struct Key {
        std::string name;
        int how;
    };
    std::vector<Key> keys_;
    size_t words_ = 0;       // of 64 bits, a bit for each key
    std::vector<u64> seen_;  // the keys of the objects around the place
    std::vector<int> slots_;
    const int fields_;
    const size_t small_;
    const double free_;
    double left_;  // what reading by form may still cost, see COST
    const py::function learn_, hash_;
    struct Form {
        std::optional<Answer> answer;  // none: Python reads every event of it
        u64 seed, read = 0;            // read: events by this answer
        u32 own = 0, later = 0;        // events of this process, and those that are not in the table yet
        // whether Python reads the next event as well: always the first SURE, then the n-th with chance 1 / 2n, and at
        // least one of RARELY. They are counted over all processes: each has made the same answer from the same form
        bool drawn(Together& all) {
            read++;
            if (own < SURE || later == LATER - 1) {  // not every event: the processes would wait for each other
                own += own < SURE;
                if (const u64 n = all.add(seed, later + 1))
                    read = n;
                later = 0;
            } else
                later++;
            if (read <= SURE)
                return true;
            u64 x = seed ^ read * 0x9E3779B97F4A7C15ULL;
            x = (x ^ x >> 32) * 0xD6E8FEB86659FD93ULL;
            return (x >> 32) * std::min<u64>(2 * read, RARELY) < 1ULL << 32;
        }
    };
    std::unordered_map<std::string, Form> forms_;
    static constexpr size_t MOST = 1 << 26;  // bytes that the forms may take: then it starts anew
    std::unordered_map<size_t, u32> came_;   // how often each form came, by its hash
    // What reading by form costs and saves, in events read by Python. Without repeats it only costs: an event that no
    // form serves WALK, a new form COST, or LOAD if another process has learned it. It may cost SHARE of all events
    // beyond what it has just saved; else Python reads on alone. At most free_ is kept for later, so that good logs do
    // not pay for others after them
    static constexpr double WALK = 0.2, LOAD = 0.5, COST = 8, SHARE = 0.05;
    static constexpr u64 SURE = 32, RARELY = 1000;
    static constexpr u32 LATER = 256;  // events that a process counts alone
    static constexpr size_t SHORT = 80;  // as in forms.py
    size_t bytes_ = 0;
    Together together_;
    Learned learned_;
    py::buffer_info shared_;
    std::string form_, room_;
    std::vector<Leaf> leaves_;
    struct Out;
    Rewriter rewriter_;

    // the answer for a form, as forms.learn gives it; empty: none
    static std::optional<Answer> answer_of(Text x) {
        if (x.empty())
            return {};
        const py::object loads = py::module_::import("marshal").attr("loads");
        return Answer(loads(py::bytes(x.data(), x.size())).cast<py::tuple>(), true);
    }
    std::pair<Answer, std::string> ask(Text raw, Text line, const py::object& kinds) {
        const auto [says, of_form] =
            learn_(py::bytes(raw.data(), raw.size()), py::bytes(line.data(), line.size()), kinds)
                .cast<std::pair<py::tuple, std::string>>();
        return {Answer(says, false), of_form};
    }
    // what event j says, by its form; false: Python has to read it
    bool by_form(Text raw, Text line, size_t j, Out& o, std::unordered_map<std::string, u64>& differ) {
        auto known = forms_.find(form_);
        if (known == forms_.end()) {
            if (bytes_ > MOST || came_.size() > MOST / 64) {
                forms_.clear();
                came_.clear();
                bytes_ = 0;
            }
            const size_t hash = std::hash<std::string>()(form_);
            const auto other = learned_.find(hash, form_);
            if (!other && !came_[hash]++)  // a form is learned when it comes again
                return false;
            bytes_ += form_.size() + 1000;
            if (other) {
                left_ -= LOAD;
                known = forms_.insert({form_, {answer_of(*other), hash}}).first;
            }
        }
        if (known == forms_.end()) {
            std::string kinds;
            for (const Leaf& x : leaves_)
                kinds += x.kind;
            const auto [says, of_form] = ask(raw, line, py::str(kinds));
            left_ -= COST;
            const size_t hash = std::hash<std::string>()(form_);
            learned_.add(hash, form_, of_form);
            forms_.insert({form_, {answer_of(of_form), hash}});
            put(says, j, raw, o);
            return true;
        }
        Form& form = known->second;
        if (!form.answer)
            return false;
        if (!form.drawn(together_)) {
            left_ += 1;
            put(*form.answer, j, raw, o);
            return true;
        }
        Out by_form(1, fields_), by_python(1, fields_);
        put(*form.answer, 0, raw, by_form);
        const Answer says = ask(raw, line, py::none()).first;
        put(says, 0, raw, by_python);
        put(says, j, raw, o);
        if (!by_form.same(by_python)) {
            form.answer.reset();
            differ[form_]++;
        }
        return true;
    }

    size_t slot(Text x) const {
        u64 v = 0;
        memcpy(&v, x.data(), std::min<size_t>(8, x.size()));
        return ((v ^ x.size() * 0x9E3779B97F4A7C15ULL) * 0xFF51AFD7ED558CCDULL >> 40) % slots_.size();
    }
    int key(Text x) const {
        for (size_t i = slot(x); slots_[i] >= 0; i = (i + 1) % slots_.size())
            if (keys_[slots_[i]].name == x)
                return slots_[i];
        return -1;
    }

    // the form of the event into form_, its values into leaves_
    void read_form(Text raw, Text line) {
        form_.clear();
        seen_.clear();
        leaves_.clear();
        const size_t head = line.find(",\"metadata\":");  // written by prepare.py: no string can hold it
        Json m(line);
        m.p += head + 12;
        if (head == Text::npos || m.next() != '{')
            throw Odd();
        walk(m, 0, true, 0);
        if (raw.empty() || raw[0] != '{')
            return;
        form_ += '+';
        Json j(raw);
        walk(j, 0, true, 0);
        j.done();
    }
    void leaf(char kind, Text x, bool escaped = false, u32 seconds = 0) {
        form_ += kind;
        leaves_.push_back({kind, x, escaped, seconds});
        if (leaves_.size() > 5000)
            throw Odd();
    }
    // how: of the key whose value is at j. wanted: else it is only read over
    void walk(Json& j, int how, bool wanted, int depth) {
        if (depth > 100)
            throw Odd();
        const char c = j.next();
        const char* const from = j.p;
        if (wanted && how & WHOLE) {
            walk(j, 0, false, depth);
            const Text x(from, j.p - from);
            return x == "null" ? (void)(form_ += '0') : leaf('w', x);
        }
        if (c == '{' || c == '[') {
            const size_t seen = seen_.size();  // a bit for each key of this object
            seen_.resize(seen + words_);
            bool some = false;  // keys that nobody asks for
            const char close = c == '{' ? '}' : ']';
            j.p++;
            if (wanted)
                form_ += c;
            if (!j.take(close)) {
                do {
                    int k = -1;
                    if (c == '{') {
                        bool escaped;
                        const Text name = j.string(escaped);
                        j.need(':');
                        if (wanted) {
                            if (escaped) {
                                room_.clear();
                                plain(name, true, room_);
                            }
                            k = key(escaped ? Text(room_) : name);
                        }
                        if (k >= 0) {
                            u64& of_key = seen_[seen + k / 64];
                            if (escaped || of_key >> (k % 64) & 1)
                                throw Odd();
                            of_key |= 1ULL << (k % 64);
                            ((form_ += ':') += (char)(k & 255)) += (char)(k >> 8);
                        }
                        some |= k < 0;
                    }
                    walk(j, c == '[' ? how : k < 0 ? 0 : keys_[k].how, wanted && (c == '[' || k >= 0), depth + 1);
                } while (j.take(','));
                j.need(close);
            }
            if (wanted && some && std::all_of(seen_.begin() + seen, seen_.end(), [](u64 x) { return !x; }))
                form_ += '.';  // not empty, though no key of it is known
            seen_.resize(seen);
            if (wanted)
                form_ += close;
        } else if (c == '"') {
            bool escaped;
            Text x = j.string(escaped);
            if (!wanted)
                return;
            if (x.empty()) {
                form_ += 'e';
                return;
            }
            if (how & TIME)
                return time(x, true);
            room_.clear();
            const bool some = escaped && x.size() <= small_ * 12;
            if (some)
                plain(x, true, room_);
            const Text y = some ? Text(room_) : x;
            const auto count = [](Text y) {
                return (size_t)std::count_if(y.begin(), y.end(), [](char c) { return (c & 0xC0) != 0x80; });
            };
            const size_t chars = y.size() <= 4 * small_ ? count(y) : y.size();
            if (how & STRING && chars <= SHORT) {
                form_ += '=';
                form_ += (char)(y.size() & 255);
                form_ += (char)(y.size() >> 8);
                form_ += y;
            } else
                leaf(chars <= small_ ? 's' : 'S', x, escaped);
        } else {
            const Text x = j.word();
            if (!wanted)
                return;
            if (isalpha((u8)x[0]))
                form_ += x[0] == 't' ? 'T' : x[0] == 'f' ? 'F' : '0';
            else if (x.find_first_of("123456789") == Text::npos) {
                if (x != "0")
                    throw Odd();
                form_ += 'z';
            } else if (how & TIME)
                time(x, false);
            else if (how & NUMBER)
                ((form_ += '#') += x) += ';';
            else
                leaf(x.find_first_of(".eE") == Text::npos ? 'n' : 'f', x);
        }
    }
    void time(Text x, bool is_string) {
        const u32 s = seconds_of(x, is_string);
        form_ += s ? 'T' : 'Z';
        leaf('t', x, false, s);
    }

    struct Out {
        std::vector<Codes> column, said;
        std::vector<std::vector<u32>> code, said_code;
        std::vector<std::vector<int64_t>> said_event;
        std::vector<u32> time, call_tool;
        std::vector<int64_t> call_event, result_event, ident_event, parent_event, copy_event;
        std::vector<u64> call_hash, call_ident, result_ident, ident, parent, copy_key;
        std::vector<u8> call_outcome, result_failed, copy_mark;
        py::list extra, session, spawned;
        Out(size_t n, int fields) : column(6), said(fields), code(6), said_code(fields), said_event(fields), time(n) {
            for (auto& x : code)
                x.assign(n, 0);
        }
        bool same(const Out& x) const {
            const auto all = [](const Out& o) {
                return std::tie(o.code, o.said_code, o.said_event, o.time, o.call_tool, o.call_event, o.result_event,
                                o.ident_event, o.parent_event, o.copy_event, o.call_hash, o.call_ident, o.result_ident,
                                o.ident, o.parent, o.copy_key, o.call_outcome, o.result_failed, o.copy_mark);
            };
            const auto strings = [](const std::vector<Codes>& a, const std::vector<Codes>& b) {
                return std::equal(a.begin(), a.end(), b.begin(),
                                  [](const Codes& x, const Codes& y) { return x.own == y.own; });
            };
            return all(*this) == all(x) && strings(column, x.column) && strings(said, x.said) && extra.equal(x.extra) &&
                   session.equal(x.session) && spawned.equal(x.spawned);
        }
        py::dict dict() const {
            const auto list = [](const auto&... v) {
                py::list o;
                (o.append(array_of(v)), ...);
                return o;
            };
            py::list values, codes, says, said_values;
            for (size_t k = 0; k < column.size(); k++) {
                values.append(column[k].values());
                codes.append(array_of(code[k]));
            }
            for (size_t k = 0; k < said.size(); k++) {
                says.append(list(said_event[k], said_code[k]));
                said_values.append(said[k].values());
            }
            using namespace py::literals;
            return py::dict(
                "values"_a = values, "codes"_a = codes, "time"_a = array_of(time), "extra"_a = extra, "said"_a = says,
                "said_values"_a = said_values, "session"_a = session, "spawned"_a = spawned,
                "call"_a = list(call_event, call_hash, call_ident, call_outcome, call_tool),
                "result"_a = list(result_event, result_ident, result_failed), "ident"_a = list(ident_event, ident),
                "parent"_a = list(parent_event, parent), "copy"_a = list(copy_event, copy_key, copy_mark));
        }
    };

    Text fill(const Mold& x, Text raw) {
        if (x.pieces.size() == 1) {  // most: no copy
            const Mold::Piece& p = x.pieces[0];
            if (p.what == Mold::TEXT)
                return p.text;
            if (p.what == Mold::RAW)
                return raw;
            if (p.what == Mold::VALUE && !leaves_[p.leaf].escaped)
                return leaves_[p.leaf].x;
        }
        room_.clear();
        for (const Mold::Piece& p : x.pieces)
            if (p.what == Mold::TEXT)
                room_ += p.text;
            else if (p.what == Mold::VALUE)
                plain(leaves_[p.leaf].x, leaves_[p.leaf].escaped, room_);
            else if (p.what == Mold::SECONDS)
                room_ += std::to_string(leaves_[p.leaf].seconds);
            else if (p.what == Mold::RAW)
                room_ += raw;
            else {
                Json j(raw);
                rewriter_.keys.clear();
                rewriter_.value(j, room_, "timestamp");
            }
        return room_;
    }
    u64 number_of(const Number& x, Text raw) { return x.made ? number(fill(x.of, raw)) : x.is; }

    // what event j says, by the answer for its form
    void put(const Answer& a, size_t j, Text raw, Out& o) {
        const u64 key = number_of(a.key, raw);  // first, as it can be Odd
        for (size_t k = 0; k < a.columns.size(); k++)
            o.code[k][j] = o.column[k].of(fill(a.columns[k], raw));
        for (size_t i = 0; i < a.tools.size(); i++) {
            const u32 tool = o.column.back().of(fill(a.tools[i], raw));
            if (i)
                o.extra.append(py::make_tuple(j, tool));
            else
                o.code.back()[j] = tool;
        }
        o.time[j] = a.time < 0 ? leaves_[-1 - a.time].seconds : (u32)a.time;
        for (const Answer::Call& c : a.calls) {
            u64 hash;
            if (c.arguments >= 0) {
                const Leaf& y = leaves_[c.arguments];
                const Text x = y.kind == 'w' ? y.x : Text(y.x.data() - 1, y.x.size() + 2);  // a string: with its quotes
                hash = hash_(c.name, py::bytes(x.data(), x.size())).cast<u64>();
            } else
                hash = number_of(c.hash, raw);
            o.call_event.push_back(j);
            o.call_hash.push_back(hash);
            o.call_ident.push_back(number_of(c.ident, raw));
            o.call_outcome.push_back((u8)c.outcome);
            o.call_tool.push_back(c.tool);
        }
        for (const auto& [ident, failed] : a.results) {
            o.result_event.push_back(j);
            o.result_ident.push_back(number_of(ident, raw));
            o.result_failed.push_back(failed);
        }
        for (const auto& [k, x] : a.facts) {
            o.said_event[k].push_back(j);
            o.said_code[k].push_back(o.said[k].of(fill(x, raw)));
        }
        const auto string = [&](const Mold& x) {
            const Text y = fill(x, raw);
            return py::str(y.data(), y.size());
        };
        if (!a.session.empty()) {
            py::dict d;
            for (const auto& [k, x] : a.session)
                d[py::int_(k)] = string(x);
            o.session.append(py::make_tuple(j, d));
        }
        for (const Answer::Spawned& s : a.spawned)
            o.spawned.append(py::make_tuple(j, string(s.agent), string(s.call), s.sure));
        const auto add = [&](u64 x, std::vector<int64_t>& events, std::vector<u64>& to) {
            if (x) {
                events.push_back(j);
                to.push_back(x);
            }
        };
        add(number_of(a.ident, raw), o.ident_event, o.ident);
        add(number_of(a.parent, raw), o.parent_event, o.parent);
        if (key || a.mark & 3) {
            o.copy_event.push_back(j);
            o.copy_key.push_back(key);
            o.copy_mark.push_back((u8)a.mark);
        }
    }
};
}  // namespace ilogs_search

PYBIND11_MODULE(ilogs_logs, m) {
    using namespace ilogs_search;
    m.def("cut", &cut);
    py::class_<Reader>(m, "Reader")
        .def(py::init<const std::map<std::string, int>&, int, int, double, py::function, py::function>())
        .def("share", &Reader::share)
        .def("read", &Reader::read);
}
