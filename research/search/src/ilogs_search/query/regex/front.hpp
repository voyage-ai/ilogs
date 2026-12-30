// Strings and expressions as typed, made ready for the index: the same results as forms(), readable(), typed_regex()
// and program() of search.py (tests/test_front.py compares them), without their 100 us of Python per expression. Only
// what agents usually type: OTHER leaves the rest to search.py (bytes above 127, named groups, back references, flags,
// lookarounds typed by hand, octal numbers)
#pragma once
#include <string>
#include <vector>
#include <cstring>
#include <cstdint>
#include "query/regex/automata.hpp"
#include "query/regex/pcre.hpp"
namespace ilogs_search {
struct Front {
    static bool colon_class(const std::string& p) {
        const size_t a = p.find("[:");
        return a != p.npos && p.find(":]", a + 2) != p.npos;
    }  // maybe [:alpha:]; [:=] is a set of two bytes
    enum Res { OK, WRONG, OTHER };  // WRONG: Python's parser refuses it
    enum Op : u8 { LIT, NLIT, IN, ANY, AT, SUB, BRANCH, REP, POSS, ASSERT, NASSERT };
    struct Item {
        Op op;
        bool neg = false;
        bool ahead = false;
        char at = 0;
        int lo = 0, hi = 0;
        std::vector<std::array<int, 3>> set;
        std::vector<std::vector<Item>> sub;  // set: (0, byte, 0), (1, from, to), (2, category, 0)
        bool simple() const { return op <= AT; }
        bool same(const Item& o) const {
            return simple() && op == o.op && neg == o.neg && at == o.at && lo == o.lo && set == o.set;
        }
    };
    typedef std::vector<Item> Seq;
    // ---- Python's parser (re._parser) for bytes
    struct Parser {
        const std::string& s;
        size_t i = 0;
        Res r = OK;
        int depth = 0;
        Parser(const std::string& s) : s(s) {}
        bool end() const { return i >= s.size(); }
        bool eat(char c) {
            if (!end() && s[i] == c) {
                i++;
                return true;
            }
            return false;
        }
        void fail(Res x) {
            if (r == OK)
                r = x;
        }
        static int hex(char c) {
            return c >= '0' && c <= '9'   ? c - '0'
                   : c >= 'a' && c <= 'f' ? c - 'a' + 10
                   : c >= 'A' && c <= 'F' ? c - 'A' + 10
                                          : -1;
        }
        // after a backslash: the byte, or a category (cat), or outside of [..] an assertion (at)
        int escape(bool cls, char& cat, char& at) {
            cat = at = 0;
            if (end()) {
                fail(WRONG);
                return 0;
            }
            const char c = s[i++];
            switch (c) {
            case 'a':
                return 7;
            case 'f':
                return 12;
            case 'n':
                return 10;
            case 'r':
                return 13;
            case 't':
                return 9;
            case 'v':
                return 11;
            case '\\':
                return '\\';
            case 'd':
            case 'D':
            case 's':
            case 'S':
            case 'w':
            case 'W':
                cat = c;
                return 0;
            case 'b':
                if (cls)
                    return 8;
                at = 'b';
                return 0;
            case 'B':
            case 'A':
                if (cls)
                    fail(WRONG);
                at = c;
                return 0;
            case 'Z':
                fail(cls ? WRONG : OTHER);
                return 0;
            case 'x': {
                int v = 0;
                for (int k = 0; k < 2; k++) {
                    const int h = end() ? -1 : hex(s[i]);
                    if (h < 0) {
                        fail(WRONG);
                        return 0;
                    }
                    v = 16 * v + h;
                    i++;
                }
                return v;
            }
            }
            if (c >= '0' && c <= '9') {
                fail(OTHER);
                return 0;
            }
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) {
                fail(c == 'u' || c == 'U' || c == 'N' ? OTHER : WRONG);
                return 0;
            }
            return (u8)c;
        }
        void set(Item& o) {
            o.op = IN;
            o.neg = eat('^');
            if (!end() && s[i] == '[')
                return fail(OTHER);
            bool any = false;
            auto& v = o.set;
            const auto put = [&](std::array<int, 3> x) {
                if (std::find(v.begin(), v.end(), x) == v.end())
                    v.push_back(x);
                any = true;
            };
            for (;;) {
                if (end())
                    return fail(WRONG);
                char cat = 0, at = 0;
                int a;
                const char c = s[i++];
                if (c == ']' && any)
                    break;
                if (c == '\\')
                    a = escape(true, cat, at);
                else {
                    if (any && (c == '-' || c == '&' || c == '~' || c == '|') && !end() && s[i] == c)
                        return fail(OTHER);
                    a = (u8)c;
                }
                if (r != OK)
                    return;
                if (eat('-')) {
                    if (end())
                        return fail(WRONG);
                    const char d = s[i++];
                    if (d == ']') {
                        put({cat ? 2 : 0, cat ? cat : a, 0});
                        put({0, '-', 0});
                        break;
                    }
                    char cat2 = 0;
                    int b;
                    if (d == '\\')
                        b = escape(true, cat2, at);
                    else {
                        if (d == '-')
                            return fail(OTHER);
                        b = (u8)d;
                    }
                    if (r != OK)
                        return;
                    if (cat || cat2 || b < a)
                        return fail(WRONG);
                    put({1, a, b});
                } else
                    put({cat ? 2 : 0, cat ? cat : a, 0});
            }
            if (v.size() == 1 && v[0][0] == 0) {
                o.op = o.neg ? NLIT : LIT;
                o.lo = v[0][1];
                o.neg = false;
                v.clear();
            }
        }
        Seq alternatives() {
            std::vector<Seq> v;
            if (++depth > 100) {
                fail(OTHER);
                return {};
            }
            do
                v.push_back(sequence());
            while (r == OK && eat('|'));
            depth--;
            if (r != OK || v.size() == 1)
                return std::move(v[0]);
            Seq o;
            for (;;) {
                bool all = true;
                for (auto& x : v)
                    if (x.empty() || !x[0].same(v[0][0])) {
                        all = false;
                        break;
                    }
                if (!all)
                    break;
                o.push_back(v[0][0]);
                for (auto& x : v)
                    x.erase(x.begin());
            }  // what all start with
            Item u{IN};
            bool one = true;
            for (auto& x : v) {
                if (x.size() != 1 || !(x[0].op == LIT || (x[0].op == IN && !x[0].neg))) {
                    one = false;
                    break;
                }
                if (x[0].op == LIT)
                    u.set.push_back({0, x[0].lo, 0});
                else
                    u.set.insert(u.set.end(), x[0].set.begin(), x[0].set.end());
            }
            if (!one) {
                u = Item{BRANCH};
                u.sub = std::move(v);
            }
            o.push_back(std::move(u));
            return o;
        }
        Seq sequence() {
            Seq o;
            while (r == OK && !end() && s[i] != '|' && s[i] != ')') {
                const char c = s[i++];
                Item x{LIT};
                switch (c) {
                case '\\': {
                    char cat, at;
                    const int a = escape(false, cat, at);
                    if (cat) {
                        x.op = IN;
                        x.set.push_back({2, cat, 0});
                    } else if (at) {
                        x.op = AT;
                        x.at = at;
                    } else
                        x.lo = a;
                    break;
                }
                case '[':
                    set(x);
                    break;
                case '.':
                    x.op = ANY;
                    break;
                case '^':
                case '$':
                    x.op = AT;
                    x.at = c;
                    break;
                case '(': {
                    bool cap = true;
                    x.op = SUB;
                    if (eat('?')) {
                        cap = false;
                        if (eat(':'))
                            ;
                        else if (eat('=')) {
                            x.op = ASSERT;
                            x.ahead = true;
                        } else if (eat('!')) {
                            x.op = NASSERT;
                            x.ahead = true;
                        } else if (eat('<') && (eat('=') || eat('!')))
                            x.op = s[i - 1] == '=' ? ASSERT : NASSERT;
                        else {
                            fail(OTHER);
                            break;
                        }
                    }
                    x.sub.push_back(alternatives());
                    if (r == OK && !eat(')'))
                        fail(WRONG);
                    x.neg = !cap;
                    break;
                }  // neg: a group without a number
                case '*':
                case '+':
                case '?':
                case '{': {
                    int lo = c == '+', hi = c == '?' ? 1 : -1;
                    if (c == '{') {
                        const size_t was = i;
                        if (!end() && s[i] == '}') {
                            x.lo = c;
                            break;
                        }
                        std::string a, b;
                        while (!end() && isdigit((u8)s[i]))
                            a += s[i++];
                        if (eat(','))
                            while (!end() && isdigit((u8)s[i]))
                                b += s[i++];
                        else
                            b = a;
                        if (!eat('}')) {
                            i = was;
                            x.lo = c;
                            break;
                        }
                        if (a.size() > 6 || b.size() > 6) {
                            fail(OTHER);
                            break;
                        }
                        lo = a.empty() ? 0 : atoi(a.c_str());
                        hi = b.empty() ? -1 : atoi(b.c_str());
                        if (hi >= 0 && hi < lo) {
                            fail(WRONG);
                            break;
                        }
                    }
                    if (o.empty() || o.back().op == AT || o.back().op == REP || o.back().op == POSS) {
                        fail(WRONG);
                        break;
                    }
                    Item y{REP};
                    y.lo = lo;
                    y.hi = hi;
                    if (o.back().op == SUB && o.back().neg)
                        y.sub = std::move(o.back().sub);
                    else {
                        y.sub.emplace_back();
                        y.sub[0].push_back(std::move(o.back()));
                    }
                    if (eat('?'))
                        ;
                    else if (eat('+'))
                        y.op = POSS;
                    o.back() = std::move(y);
                    continue;
                }
                default:
                    x.lo = (u8)c;
                }
                if (r == OK)
                    o.push_back(std::move(x));
            }
            Seq z;
            for (auto& x : o)
                if (x.op == SUB && x.neg)
                    for (auto& y : x.sub[0])
                        z.push_back(std::move(y));
                else
                    z.push_back(std::move(x));
            return z;
        }
        Res all(Seq& o) {
            o = alternatives();
            if (r == OK && !end())
                fail(WRONG); /* a ) too many */
            return r;
        }
    };
    static Res parse(const std::string& p, Seq& o) {
        size_t n = 0;
        while (n < p.size() && p[p.size() - 1 - n] == '\\')
            n++;
        Parser x(p);
        const Res r = x.all(o);
        return r == OTHER ? OTHER : n & 1 ? WRONG : r;
    }
    // whether PCRE2 accepts an expression that does not parse here, as (?-i)a or \Qa\E: then rxparse.py reads it
    static bool pcre2(const std::string& p) {
        if (p.compare(0, 2, "(*") == 0)
            return false;
        try {
            Regex x(p, false);
            return true;
        } catch (const std::runtime_error&) {
            return false;
        }
    }
    // ---- read_as(): the expression itself, or, when no engine accepts it, read as grep does without -E (*how is 2), or
    // else as plain text (1)
    static Res readable(std::string& p, Seq& tree, int* how = nullptr) {
        for (char c : p)
            if ((u8)c >= 0x80)
                return OTHER;
        if (p.find("(?<") != p.npos || colon_class(p))
            return OTHER;
        const Res r = parse(p, tree);
        if (r != WRONG)
            return r;
        if (pcre2(p))
            return OTHER;
        std::string o;
        bool cls = false;
        const auto op = [](char c) {
            return c && strchr("(){}|+?", c);
        };
        for (size_t i = 0; i < p.size(); i++) {
            const char c = p[i];
            if (c == '\\' && i + 1 < p.size() && !cls) {
                if (!op(p[i + 1]))
                    o += c;
                o += p[++i];
                continue;
            }
            if (cls)
                cls = c != ']' || p[i - 1] == '[';
            else if (c == '[')
                cls = true;
            if (op(c) && !cls)
                o += '\\';
            o += c;
        }
        const std::string was = p;
        p = o;
        if (p.find("(?<") != p.npos)
            return OTHER;
        const Res r2 = parse(p, tree);
        if (how)
            *how = 2;
        if (r2 != WRONG)
            return r2;
        // no engine accepts it: plain text (as re.escape), and the answer says so
        p.clear();
        for (char c : was) {
            if (strchr("()[]{}?*+-|^$\\.&~# \t\n\r\v\f", c) && c)
                p += '\\';
            p += c;
        }
        if (how)
            *how = 1;
        return parse(p, tree) == OK ? OK : OTHER;
    }
    // ---- typed_regex(); false: nothing changes
    static bool typed(std::string& p) {
        std::string o;
        bool cls = false, any = false;
        const auto put = [&](const char* x) {
            o += x;
            any = true;
        };
        for (size_t i = 0; i < p.size(); i++) {
            const char c = p[i];
            if (c == '\\' && i + 1 < p.size()) {
                const char d = p[++i];
                if (!cls && d == 'b')
                    put(R"((?:\b|(?<=\\[nrt])))");
                else if (!cls && d == 's')
                    put(R"((?:\s|\\{1,3}[nrt]))");
                else {
                    o += c;
                    o += d;
                }
                continue;
            }
            if (cls)
                cls = c != ']' || p[i - 1] == '[' || (i >= 2 && p[i - 2] == '[' && p[i - 1] == '^');
            else if (c == '[')
                cls = true;
            else if (c == '^') {
                put(R"((?:^|(?<=[^\\]\\n)|(?<=\")))");
                continue;
            } else if (c == '$') {
                put(R"((?:$|(?=\\{1,2}n|\\{0,3}\")))");
                continue;
            }
            o += c;
        }
        p = std::move(o);
        return any;
    }
    // ---- program(); OTHER: search.py decides
    struct Writer {
        std::string o;
        bool icase, ok = true;
        void n2(size_t x) {
            if (x > 65535)
                ok = false;
            o.push_back((char)(x & 255));
            o.push_back((char)(x >> 8 & 255));
        }
        void put(const BSet& b) {
            o.push_back('S');
            o.append((const char*)b.w, 32);
        }
        static bool one(const Item& x) { return x.op <= ANY; }
        static BSet cat(char c) {
            BSet b;
            switch (c | 32) {
            case 'd':
                for (int i = '0'; i <= '9'; i++)
                    b.add((u8)i);
                break;
            case 's':
                for (int i = 9; i <= 13; i++)
                    b.add((u8)i);
                b.add(' ');
                break;
            default:
                b = word_set();
            }
            return c & 32 ? b : ~b;
        }
        BSet bytes(const Item& x) const {
            BSet b;
            if (x.op == ANY) {
                b.add('\n');
                return ~b;
            }
            if (x.op == LIT || x.op == NLIT)
                b.add((u8)x.lo);
            for (auto& v : x.set) {
                if (v[0] == 2)
                    b = b | cat((char)v[1]);
                else
                    for (int i = v[1]; i <= (v[0] ? v[2] : v[1]); i++)
                        b.add((u8)i);
            }
            if (icase)
                for (int i = 'A'; i <= 'Z'; i++) {
                    if (b.has((u8)i))
                        b.add((u8)(i + 32));
                    else if (b.has((u8)(i + 32)))
                        b.add((u8)i);
                }
            return x.op == NLIT || x.neg ? ~b : b;
        }
        void seq(const Seq& q, bool last) {
            o.push_back('C');
            n2(q.size());
            for (size_t i = 0; i < q.size() && ok; i++) {
                const Item& x = q[i];
                const bool end = last && i + 1 == q.size();
                if (one(x)) {
                    put(bytes(x));
                    continue;
                }
                switch (x.op) {
                case SUB:
                    seq(x.sub[0], end);
                    break;
                case BRANCH:
                    o.push_back('|');
                    n2(x.sub.size());
                    for (auto& y : x.sub)
                        seq(y, end);
                    break;
                case REP:
                    if (x.lo > 1000 || (x.hi > 1000 && x.hi != 65535)) {
                        ok = false;
                        break;
                    }
                    o.push_back('R');
                    n2(x.lo);
                    n2(x.hi < 0 ? 65535 : x.hi);
                    seq(x.sub[0], false);
                    break;
                case AT:
                    o.push_back('A');
                    o.push_back(x.at);
                    break;
                case ASSERT:
                    o.push_back(x.ahead ? '>' : '<');
                    seq(x.sub[0], false);
                    break;
                case NASSERT:
                    if (x.sub[0].size() != 1 || !one(x.sub[0][0])) {
                        o.push_back(x.ahead ? '!' : 'N');
                        seq(x.sub[0], false);
                        break;
                    }
                    o.push_back('|');
                    n2(2);
                    o.push_back(x.ahead ? '>' : '<');
                    put(~bytes(x.sub[0][0]));
                    o += x.ahead ? "AZ" : "AA";
                    break;
                case POSS: {
                    if (x.hi >= 0 || x.lo > 1000 || x.sub[0].size() != 1 || !one(x.sub[0][0])) {
                        ok = false;
                        break;
                    }
                    const BSet b = bytes(x.sub[0][0]);
                    o.push_back('C');
                    n2(2);
                    o.push_back('R');
                    n2(x.lo);
                    n2(65535);
                    put(b);
                    o.push_back('|');
                    n2(2);
                    o.push_back('>');
                    put(~b);
                    o += "AZ";
                    break;
                }
                default:
                    ok = false;
                }
            }
        }
    };
    // what Python and PCRE2 read differently
    static bool twofold(const std::string& p) {
        if (colon_class(p))
            return true;
        bool esc = false;
        for (size_t i = 0; i + 1 < p.size(); i++) {
            esc = !esc && p[i] == '\\';
            if (esc && p[i + 1] == 'v')
                return true;
            if (p[i] != '{')
                continue;
            size_t j = i + 1;
            while (j < p.size() && (p[j] == ' ' || (p[j] >= 9 && p[j] <= 13)))
                j++;
            if (j < p.size() && p[j] == ',')
                return true;
            j = i + 1;
            const auto in = [&](bool sp) {
                return j < p.size() && (isdigit((u8)p[j]) || p[j] == ',' || (sp && p[j] == ' '));
            };
            while (in(false))
                j++;
            if (j < p.size() && p[j] == ' ') {
                while (in(true))
                    j++;
                if (j < p.size() && p[j] == '}')
                    return true;
            }
        }
        return false;
    }
    // an expression as typed: the expression to search for and its program; false: search.py does it
    static bool regex(std::string& p, bool as_typed, bool icase, std::string& prog, int* how = nullptr) {
        std::string q = p;
        Seq t;
        if (readable(q, t, how) != OK)
            return false;
        if (as_typed && typed(q) && parse(q, t) != OK)
            return false;
        if (twofold(q))
            return false;
        Writer w;
        w.icase = icase;
        w.seq(t, true);
        if (!w.ok)
            return false;
        p = std::move(q);
        prog = std::move(w.o);
        return true;
    }
    // ---- forms(): a string and how it looks inside the JSON of an event; false: search.py does it
    static void escape(const std::string& q, bool ascii, std::string& o) {
        static const char* H = "0123456789abcdef";
        for (char c : q)
            switch (c) {
            case '"':
                o += "\\\"";
                break;
            case '\\':
                o += "\\\\";
                break;
            case '\n':
                o += "\\n";
                break;
            case '\r':
                o += "\\r";
                break;
            case '\t':
                o += "\\t";
                break;
            case '\f':
                o += "\\f";
                break;
            case '\b':
                o += "\\b";
                break;
            default:
                if ((u8)c < 32 || (ascii && c == 127)) {
                    o += "\\u00";
                    o += H[(u8)c >> 4];
                    o += H[c & 15];
                } else
                    o += c;
            }
    }
    static bool plain(const char* p, size_t n) {
        for (size_t i = 0; i < n; i++)
            if ((u8)p[i] < 32 || (u8)p[i] >= 127 || p[i] == '"' || p[i] == '\\')
                return false;
        return true;
    }  // one form
    static bool forms(const std::string& q, std::vector<std::string>& o) {
        o.push_back(q);
        if (plain(q.data(), q.size()))
            return true;
        for (char c : q)
            if ((u8)c >= 0x80)
                return false;
        const size_t a = o.size() - 1;
        for (int k = 0; k < 2; k++) {
            std::string x, y;
            escape(q, k, x);
            escape(x, k, y);
            for (auto* z : {&x, &y})
                if (std::find(o.begin() + a, o.end(), *z) == o.end())
                    o.push_back(std::move(*z));
        }
        return true;
    }
};
}  // namespace ilogs_search
