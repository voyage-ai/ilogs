// (\w+)=\1: a repeat of one class, a few bytes, and the same text again. An event with a match has a place where these
// bytes stand between two equal strings of the class, which is found by looking at them alone; the other events never
// reach PCRE2, which would try every start and every length. Read from the text of the expression; whatever is not
// understood there gives no test. (included by local.hpp)
#pragma once
#include <cstring>
#include "core/types.hpp"
#include "query/regex/automata.hpp"
#include "query/regex/pcre.hpp"
namespace ilogs_search {
struct RxAgain {
    bool on = false;

private:
    static constexpr const char* BORDER = R"((?:\b|(?<=\\[nrt])))";  // \b as front.hpp writes it
    BSet group, before, after;  // before, after: of the byte next to the match of the two strings and what is between
    std::vector<BSet> between;
    u64 lo = 1, hi = ~0ULL;
    bool fold = false, left = false, right = false;  // left, right: a border of a word stands there
    u32 at = 0;                                      // the rarest byte of those between, and its place
    u8 rare = 0;

    static bool word(u8 c) {
        static const BSet w = word_set();
        return w.has(c);
    }
    u8 same(u8 c) const { return fold && c >= 'A' && c <= 'Z' ? c + 32 : c; }
    // one of \w \d ... (true) or an escaped sign
    static bool escaped(char c, BSet& o) {
        const auto all = [&](auto f) {
            for (int i = 0; i < 256; i++)
                if (f(i))
                    o.add((u8)i);
        };
        const auto digit = [](int i) {
            return i >= '0' && i <= '9';
        };
        const auto space = [](int i) {
            return i == ' ' || (i >= 9 && i <= 13);
        };
        switch (c) {
        case 'w':
            all([&](int i) { return word((u8)i); });
            return true;
        case 'W':
            all([&](int i) { return !word((u8)i); });
            return true;
        case 'd':
            all(digit);
            return true;
        case 'D':
            all([&](int i) { return !digit(i); });
            return true;
        case 's':
            all(space);
            return true;
        case 'S':
            all([&](int i) { return !space(i); });
            return true;
        default:
            if ((u8)c >= 128 || word((u8)c) || c <= ' ')
                return false;
            o.add((u8)c);
            return true;
        }
    }
    // the set of one byte at t[i]; false: something else, or a repeat of it
    bool one(const std::string& t, size_t& i, BSet& o) const {
        if (i >= t.size())
            return false;
        o = BSet();
        const char c = t[i];
        if (c == '\\') {
            if (i + 1 >= t.size() || !escaped(t[i + 1], o))
                return false;
            i += 2;
        } else if (c == '[') {
            size_t j = i + 1;
            const bool no = j < t.size() && t[j] == '^';
            j += no;
            for (bool first = true;; first = false) {
                if (j >= t.size() || t[j] == '[' || (first && t[j] == ']') || (u8)t[j] >= 128)
                    return false;
                if (t[j] == ']')
                    break;
                if (t[j] == '\\') {
                    if (j + 1 >= t.size() || !escaped(t[j + 1], o))
                        return false;
                    j += 2;
                    if (j < t.size() && t[j] == '-' && j + 1 < t.size() && t[j + 1] != ']')
                        return false;
                    continue;
                }
                const u8 a = (u8)t[j++];
                u8 b = a;
                if (j + 1 < t.size() && t[j] == '-' && t[j + 1] != ']') {
                    b = (u8)t[j + 1];
                    if (b == '\\' || b == '[' || b >= 128 || b < a)
                        return false;
                    j += 2;
                }
                for (int x = a; x <= b; x++)
                    o.add((u8)x);
            }
            cases(o);
            if (no)
                o = ~o;
            i = j + 1;
        } else if (c == '.') {
            o.add('\n');
            o = ~o;
            i++;
        } else {
            if ((u8)c >= 128 || strchr("^$|?*+()]{}", c))
                return false;
            o.add((u8)c);
            i++;
        }
        if (c != '[')
            cases(o);
        return i >= t.size() || !strchr("?*+{", t[i]);
    }
    void cases(BSet& o) const {
        if (fold)
            for (int c = 'a'; c <= 'z'; c++)
                if (o.has((u8)c) || o.has((u8)(c - 32))) {
                    o.add((u8)c);
                    o.add((u8)(c - 32));
                }
    }
    // the length of a class or an escape at t[i], 1 for any other byte; 0: not understood
    static size_t skip(const std::string& t, size_t i) {
        if (t[i] == '\\')
            return i + 1 < t.size() && (!word((u8)t[i + 1]) || strchr("wWdDsSbBnrt123456789", t[i + 1])) ? 2 : 0;
        if (t[i] != '[')
            return 1;
        size_t j = i + 1;
        j += j < t.size() && t[j] == '^';
        j += j < t.size() && t[j] == ']';
        for (; j < t.size() && t[j] != ']'; j++) {
            if (t[j] == '[')
                return 0;
            j += t[j] == '\\';
        }
        return j < t.size() ? j + 1 - i : 0;
    }
    bool read(const std::string& t) {
        // groups and their numbers: only (...) (?:...) and lookarounds
        size_t open = 0, last = 0, n = 0, depth = 0, prev = 0;  // open: the group; last: the place before it
        int number = 0;
        for (size_t i = 0; i < t.size();) {
            n = skip(t, i);
            if (!n)
                return false;
            if (!depth && t[i] == '|')
                return false;
            if (t[i] == '(') {
                if (i + 1 < t.size() && t[i + 1] == '*')
                    return false;
                if (i + 1 < t.size() && t[i + 1] == '?') {
                    if (i + 2 >= t.size() || !strchr(":=!<", t[i + 2]) ||
                        (t[i + 2] == '<' && (i + 3 >= t.size() || !strchr("=!", t[i + 3]))))
                        return false;
                } else {
                    number++;
                    if (!depth && !open && follows(t, i, number)) {
                        open = i + 1;
                        last = prev;
                    }
                }
                depth++;
            }
            if (t[i] == ')' && !depth--)
                return false;
            if (!depth || (t[i] == '(' && depth == 1))
                prev = t[i] == ')' ? prev : i;
            i += n;
        }
        if (!open || depth)
            return false;
        // what stands before the group
        const std::string head = t.substr(0, open - 1), B = BORDER;
        const auto ends = [&](const std::string& x) {
            return head.size() >= x.size() && !head.compare(head.size() - x.size(), x.size(), x);
        };
        size_t i = last;
        if ((last + B.size() == head.size() && ends(B)) || (last + 2 == head.size() && ends("\\b")))
            left = true;
        else if (!(last < head.size() && one(t, i, before) && i == head.size()))
            before = ~BSet();
        return true;
    }
    // is t[i] the start of (C+) M \number, with a class C and a few single bytes M?
    bool follows(const std::string& t, size_t i, int number) {
        between.clear();
        lo = 1;
        hi = ~0ULL;
        right = false;
        i++;
        one(t, i, group);  // (says no because of the repeat, too)
        if (group.none() || i >= t.size())
            return false;
        if (t[i] == '+')
            i++;
        else if (t[i] == '{') {
            u64 v[2] = {0, 0};
            int k = 0, digits = 0;
            for (i++; i < t.size() && t[i] != '}'; i++) {
                if (t[i] == ',' && !k && digits)
                    k = 1, digits = 0;
                else if (t[i] >= '0' && t[i] <= '9' && digits < 5) {
                    v[k] = v[k] * 10 + (t[i] - '0');
                    digits++;
                } else
                    return false;
            }
            if (i >= t.size() || !v[0] || (!k && !digits))
                return false;
            lo = v[0];
            hi = !k ? lo : digits ? v[1] : ~0ULL;
            i++;
        } else if (t[i] != ')')
            return false;
        else
            hi = 1;
        if (i < t.size() && t[i] == '?')
            i++;
        if (i >= t.size() || t[i] != ')' || (i + 1 < t.size() && strchr("?*+{", t[i + 1])))
            return false;
        i++;
        const std::string ref = "\\" + std::to_string(number);
        while (t.compare(i, ref.size(), ref)) {
            BSet s;
            if (between.size() > 32 || !one(t, i, s))
                return false;
            between.push_back(s);
        }
        i += ref.size();
        if (number > 9 || between.empty() || (i < t.size() && strchr("?*{0123456789", t[i])))
            return false;
        after = ~BSet();
        if (i < t.size() && t[i] == '+')
            return true;
        const std::string B = BORDER;
        BSet s;
        if (!t.compare(i, B.size(), B) || !t.compare(i, 2, "\\b")) {
            const size_t e = i + (t[i] == '(' ? B.size() : 2);
            right = e >= t.size() || !strchr("?*+{", t[e]);
        } else if (one(t, i, s))
            after = s;
        return true;
    }
    // may a border of a word stand at i (or, as front.hpp has it, a line break that is written \n end there)?
    static bool border(const u8* p, u64 n, u64 i) {
        return (i && word(p[i - 1])) != (i < n && word(p[i])) ||
               (i > 1 && p[i - 2] == '\\' && (p[i - 1] == 'n' || p[i - 1] == 'r' || p[i - 1] == 't'));
    }
    // are there equal strings that end at m and begin at e?
    bool equal(const u8* p, u64 n, u64 m, u64 e) const {
        u64 work = 0;
        for (u64 k = 1; k <= hi && k <= m && e + k <= n; k++) {
            if (!group.has(p[m - k]) || !group.has(p[e + k - 1]))
                return false;
            if (k < lo || same(p[m - k]) != same(p[e]) || same(p[m - 1]) != same(p[e + k - 1]))
                continue;
            if (left ? !border(p, n, m - k)
                     : !(before.has(0) && before.has(255)) && !(m > k && before.has(p[m - k - 1])))
                continue;
            if (right ? !border(p, n, e + k) : !(after.has(0) && after.has(255)) && !(e + k < n && after.has(p[e + k])))
                continue;
            u64 j = 1;
            while (j < k && same(p[m - k + j]) == same(p[e + j]))
                j++;
            if (j >= k || (work += j) > 10000)
                return true;
        }
        return false;
    }

public:
    void open(const Regex& r, const u64* C) {
        fold = r.flags & Regex::ICASE;
        if (!read(r.text))
            return;
        u64 best = ~0ULL;
        for (u32 i = 0; i < between.size(); i++)
            for (int c = 0; c < 256; c++)
                if (between[i].count() == 1 && between[i].has((u8)c) && C[c + 1] - C[c] < best) {
                    best = C[c + 1] - C[c];
                    at = i;
                    rare = (u8)c;
                }
        on = best != ~0ULL;
    }
    // false: the event holds no match
    bool may(const u8* p, u64 n) const {
        const u64 len = between.size();
        if (n < len + 2 * lo)
            return false;
        const u64 z = n - len;  // the bytes between begin before z
        const __m512i x = _mm512_set1_epi8((char)rare);
        for (u64 i = 1; i < z; i += 64) {
            const u64 l = z - i;
            const __mmask64 in = l >= 64 ? ~0ULL : (1ULL << l) - 1;
            for (u64 k = _mm512_mask_cmpeq_epi8_mask(in, _mm512_maskz_loadu_epi8(in, p + i + at), x); k; k &= k - 1) {
                const u64 m = i + __builtin_ctzll(k);
                u64 j = 0;
                while (j < len && between[j].has(p[m + j]))
                    j++;
                if (j == len && equal(p, n, m, m + len))
                    return true;
            }
        }
        return false;
    }
};
}  // namespace ilogs_search
