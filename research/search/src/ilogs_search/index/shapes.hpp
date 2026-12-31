// Which events hold which shapes of words (shapes.bin, optional): answers expressions made of classes, like
// [0-9a-f]{8}-[0-9a-f]{4}, \d+\.\d+\.\d+ or \b[0-9a-f]{40}\b, without the text. A word is a longest run of
// [A-Za-z0-9_]; its shape is what its bytes are and how many: digits, small letters a-f, both, small letters, .., or a
// few such runs one after the other (Us3r_12). Words with exactly one of -.:/@,+ between them are a chain. For every
// word: the shape of it and of up to WORDS - 1 words that follow in the chain, with these bytes, and what stands before
// and after. Shapes that few events have are cut after fewer words. A shape stands for a set of strings, so the
// automaton of an expression can be run over it with sets of states: when all states have a match, every event with the
// shape matches; when none can, none does because of this word; the rest is read. Every match with a word in it begins
// in one word, or in the other bytes just before it, and is found there. The shapes are sorted, so all that begin alike
// are decided at once, and are one range of numbers.
#pragma once
#include <string_view>
#include "index/longest.hpp"
#include "index/sets.hpp"
namespace ilogs_search {
constexpr u64 SH_MAGIC = 0x3465706168736c69ULL;  // "ilshape4"
// same: u8 per shape, how many bytes it shares with the one before; off: u32, where its other bytes are; docs: u32, its
// events; list: u64, their place in data
struct ShHeader {
    u64 magic, n, ndocs, count, at_same, at_off, at_str, at_docs, at_list, at_data, bytes, least;
};
// the class of every byte: 0 no word byte, 1 digit, 2 a-f, 3 g-z, 4 A-F, 5 G-Z, 6 _
struct ShapeTab {
    u8 c[256] = {};
    constexpr ShapeTab() {
        for (int i = 0; i < 10; i++)
            c['0' + i] = 1;
        for (int i = 0; i < 26; i++) {
            c['a' + i] = i < 6 ? 2 : 3;
            c['A' + i] = i < 6 ? 4 : 5;
        }
        c['_'] = 6;
    }
};
inline constexpr ShapeTab SHAPE_TAB;
struct Shape {
    static constexpr u32 WORDS = 6, RUNS = 8, LONG = 101;
    // after the last word: END: the chain ends, PERCENT: a %, a byte that joins and MORE: another word, CUT: not
    // known. Before the first: MID: another word of the chain, OTHER: not one of these: before()
    enum : u8 { END = 1, CUT = 2, PERCENT = 3, OTHER = 4, MID = 5, MORE = 6 };
    static int cl(u8 c) { return SHAPE_TAB.c[c]; }
    static bool joins(u8 c) { return c == '-' || c == '.' || c == ':' || c == '/' || c == '@' || c == ',' || c == '+'; }
    static bool before(u8 c) {
        return c == '-' || c == '.' || c == '/' || c == '@' || c == '+' || c == ':' || c == '$';
    }
    // The shape of a word: pairs of a kind and a length (LONG: or more). Of one kind: D digits, x a-f, H both of these,
    // l small letters (one after f), X A-F, I digits and A-F, U capitals (one after F). Up to RUNS runs: D, m small
    // letters, V capitals, _, or one letter next to a digit as it is, with its high bit set. More: W and two pairs of w
    // and a Lim.
    // Lim: at most so many digits, digits and a-f, capitals after each other; how many _ (2: or more); any small letter
    struct Lim {
        u32 d = 0, h = 0, u = 0, us = 0, low = 0;
    };
    static constexpr u32 TOP[3][8] = {
        {0, 1, 2, 3, 4, 7, 15, ~0u}, {3, 5, 7, 11, 15, 31, 39, ~0u}, {0, 1, 2, 3, 5, 9, 19, ~0u}};
    static constexpr u8 ANY = 255;
    // a limit as one of 8 steps (TOP[k]: of digits, of digits and a-f, of capitals)
    static u32 top(int k, u32 x) {
        u32 i = 0;
        while (x > TOP[k][i])
            i++;
        return i;
    }
    // a word of n bytes of which only its limits are kept
    static void wide(std::string& o, u64 n, const Lim& l) {
        o.push_back('W');
        o.push_back((char)std::min<u64>(n, LONG));
        o.push_back('w');
        o.push_back((char)(top(0, l.d) * 8 + top(1, l.h)));
        o.push_back('w');
        o.push_back((char)(top(2, l.u) * 8 + l.us * 2 + l.low));
    }
    static Lim limits(const u8* p, u64 n) {
        Lim l;
        u32 d = 0, h = 0, u = 0;
        for (u64 a = 0; a < n; a++) {
            const int x = cl(p[a]);
            d = x == 1 ? d + 1 : 0;
            h = x == 1 || x == 2 ? h + 1 : 0;
            u = x == 4 || x == 5 ? u + 1 : 0;
            l.d = std::max(l.d, d);
            l.h = std::max(l.h, h);
            l.u = std::max(l.u, u);
            l.us += x == 6 && l.us < 2;
            l.low |= x == 2 || x == 3;
        }
        return l;
    }
    // the shape of word p[0, n), added to o
    static void word(const u8* p, u64 n, std::string& o) {
        u32 m = 0;
        for (u64 i = 0; i < n; i++)
            m |= 1u << cl(p[i]);
        const auto put = [&](u8 t, u64 l) {
            o.push_back((char)t);
            o.push_back((char)std::min<u64>(l, LONG));
        };
        switch (m) {
        case 2:
            return put('D', n);
        case 4:
            return put('x', n);
        case 6:
            return put('H', n);
        case 8:
        case 12:
            return put('l', n);
        case 16:
            return put('X', n);
        case 18:
            return put('I', n);
        case 32:
        case 48:
            return put('U', n);
        }
        // several kinds: runs, where a-f count as small letters and A-F as capitals
        const size_t at = o.size();
        u32 k = 0;
        const auto g = [&](u8 c) {
            const int x = cl(c);
            return x == 2 ? 3 : x == 4 ? 5 : x;
        };
        for (u64 i = 0; i < n;) {
            u64 j = i + 1;
            const int c = g(p[i]);
            while (j < n && g(p[j]) == c)
                j++;
            if (++k > RUNS) {
                o.resize(at);
                return wide(o, n, limits(p, n));
            }
            if (c == 6)
                put('_', j - i);
            else if (c == 1)
                put('D', j - i);
            else if (j - i == 1 && ((i && cl(p[i - 1]) == 1) || (j < n && cl(p[j]) == 1)))
                put(p[i] | 128, 1);
            else
                put(c == 3 ? 'm' : 'V', j - i);
            i = j;
        }
    }
    static bool one_kind(u8 t) {
        return t == 'D' || t == 'x' || t == 'H' || t == 'l' || t == 'X' || t == 'I' || t == 'U';
    }
    // a word of an event: its bytes [at, at + n), its shape (at most 2 * RUNS bytes) and a hash of this
    struct W {
        u64 at, n;
        u8 x[16];
        u32 bytes;
        u64 hash;
    };
    static u64 mix(u64 a, u64 b) {
        const __uint128_t m = (__uint128_t)(a ^ 0x9E3779B97F4A7C15ULL) * (b ^ 0xD6E8FEB86659FD93ULL);
        return (u64)m ^ (u64)(m >> 64);
    }
    // The words of an event, by one bit per byte for each class of bytes: a word of one kind, the most frequent, is
    // seen from a few masks
    struct Cutter {
        enum { DIGIT, AF, SMALL, XF, LARGE, LINE, WORD, MASKS };  // SMALL, LARGE: with a-f and A-F
        std::vector<u64> m;                                       // MASKS words per 64 bytes
        std::vector<W> w;
        std::string slow;
        // bits [i, i + n) of a mask, n <= 64
        u64 bits(int k, u64 i, u64 n) const {
            const u64 *a = &m[(i >> 6) * MASKS + k], s = i & 63;
            return _bzhi_u64(a[0] >> s | (s ? a[MASKS] << (64 - s) : 0), (u32)n);
        }
        static u32 longest(u64 x) {  // run of ones
            u32 n = 0;
            for (; x; x &= x << 1)
                n++;
            return n;
        }
        // the shape of p[at, at + n), as Shape::word makes it
        void word(const u8* p, W& o) {
            const u64 n = o.n, i = o.at;
            const auto put = [&](u8 t, u64 l) {
                o.x[o.bytes++] = t;
                o.x[o.bytes++] = (u8)std::min<u64>(l, LONG);
            };
            memset(o.x, 0, 16);
            o.bytes = 0;
            if (n > 64) {
                slow.clear();
                Shape::word(p + i, n, slow);
                o.bytes = (u32)slow.size();
                memcpy(o.x, slow.data(), o.bytes);
                return;
            }
            const u64 full = _bzhi_u64(~0ULL, (u32)n), small = bits(SMALL, i, n);
            if (small == full)
                return put(bits(AF, i, n) == full ? 'x' : 'l', n);
            const u64 digit = bits(DIGIT, i, n);
            if (digit == full)
                return put('D', n);
            const u64 large = bits(LARGE, i, n);
            if (large == full)
                return put(bits(XF, i, n) == full ? 'X' : 'U', n);
            if (digit && (digit | bits(AF, i, n)) == full)
                return put('H', n);
            if (digit && (digit | bits(XF, i, n)) == full)
                return put('I', n);
            const u64 line = bits(LINE, i, n);
            const auto starts = [](u64 x) {
                return x & ~(x << 1);
            };
            u64 runs = starts(small) | starts(digit) | starts(large) | starts(line);
            if (__builtin_popcountll(runs) > (int)RUNS) {
                slow.clear();
                Lim l;  // as limits() has it
                l.d = longest(digit);
                l.h = longest(digit | bits(AF, i, n));
                l.u = longest(large);
                l.us = std::min(2u, (u32)__builtin_popcountll(line));
                l.low = small != 0;
                wide(slow, n, l);
                o.bytes = (u32)slow.size();
                memcpy(o.x, slow.data(), o.bytes);
                return;
            }
            while (runs) {
                const u64 a = _tzcnt_u64(runs);
                runs &= runs - 1;
                const u64 e = runs ? _tzcnt_u64(runs) : n;
                if (line >> a & 1)
                    put('_', e - a);
                else if (digit >> a & 1)
                    put('D', e - a);
                else if (e - a == 1 && ((a && digit >> (a - 1) & 1) || (e < n && digit >> e & 1)))
                    put(p[i + a] | 128, 1);
                else
                    put(small >> a & 1 ? 'm' : 'V', e - a);
            }
        }
        // the words of p[0, len), in order, into w; 64 bytes after p + len are read
        void cut(const u8* p, u64 len) {
            w.clear();
            const u64 blocks = len / 64 + 2;
            if (m.size() < blocks * MASKS)
                m.resize(2 * blocks * MASKS);
            const __m512i low = _mm512_loadu_si512(SHAPE_TAB.c), high = _mm512_loadu_si512(SHAPE_TAB.c + 64);
            for (u64 b = 0; b < blocks; b++) {
                u64* o = &m[b * MASKS];
                if (b * 64 >= len) {
                    memset(o, 0, 8 * MASKS);
                    continue;
                }
                const __m512i x = _mm512_loadu_si512(p + b * 64);
                const u64 in = _bzhi_u64(~0ULL, (u32)std::min<u64>(64, len - b * 64)) & ~_mm512_movepi8_mask(x);
                const __m512i c = _mm512_permutex2var_epi8(low, x, high);
                const auto is = [&](int v) {
                    return _mm512_mask_cmpeq_epi8_mask(in, c, _mm512_set1_epi8((char)v));
                };
                o[DIGIT] = is(1);
                o[AF] = is(2);
                o[SMALL] = o[AF] | is(3);
                o[XF] = is(4);
                o[LARGE] = o[XF] | is(5);
                o[LINE] = is(6);
                o[WORD] = o[DIGIT] | o[SMALL] | o[LARGE] | o[LINE];
            }

            u64 start = 0;
            bool before = false;
            for (u64 b = 0; b < blocks; b++) {
                const u64* mask = &m[b * MASKS];
                const u64 x = mask[WORD];
                u64 starts = x & ~((x << 1) | before);
                u64 ends = ~x & ((x << 1) | before);
                const u64 base = b * 64;
                while (ends) {
                    const u64 end = _tzcnt_u64(ends);
                    ends &= ends - 1;
                    if (!before) {
                        start = base + _tzcnt_u64(starts);
                        starts &= starts - 1;
                    }
                    before = false;
                    w.emplace_back();
                    W& o = w.back();
                    o.at = start;
                    o.n = base + end - start;
                    u8 kind = 0;
                    if (start >= base) {
                        const u64 part = _bzhi_u64(~0ull << (start - base), end);
                        const auto all_of = [&](u64 y) {
                            return (y & part) == part;
                        };
                        if (all_of(mask[SMALL]))
                            kind = all_of(mask[AF]) ? 'x' : 'l';
                        else if (all_of(mask[DIGIT]))
                            kind = 'D';
                        else if (all_of(mask[LARGE]))
                            kind = all_of(mask[XF]) ? 'X' : 'U';
                        else if (all_of(mask[DIGIT] | mask[AF]))
                            kind = 'H';
                        else if (all_of(mask[DIGIT] | mask[XF]))
                            kind = 'I';
                    }
                    if (kind) {
                        const u64 h[2] = {kind | (o.n << 8), 0};
                        memcpy(o.x, h, 16);
                        o.bytes = 2;
                        o.hash = mix(h[0] ^ (2ull << 56), mix(0, 2));
                    } else {
                        word(p, o);
                        u64 y[2];
                        memcpy(y, o.x, 16);
                        o.hash = mix(y[0] ^ (u64)o.bytes << 56, mix(y[1], o.bytes));
                    }
                }
                if (starts)
                    start = base + _tzcnt_u64(starts);
                before = x >> 63;
            }
        }
    };
    // f(hash of a shape, hash of its first word, shape) for every word of an event p[0, len): the word, the words that
    // follow it in its chain, and what stands before and after. shape(s) writes the shape to s: few are needed. 64
    // bytes after p + len are read
    template <class F> static void each(const u8* p, u64 len, Cutter& cut, F f) {
        cut.cut(p, len);
        const std::vector<W>& w = cut.w;
        const auto linked = [&](size_t k) {
            const u64 z = w[k - 1].at + w[k - 1].n;
            return w[k].at == z + 1 && joins(p[z]);
        };
        bool joined = false;  // word i to the one before
        for (size_t i = 0; i < w.size(); i++) {
            const u8 b = w[i].at ? p[w[i].at - 1] : 0;
            const u8 head = joined ? (u8)MID : before(b) ? b : (u8)OTHER;
            const u64 first = mix(w[i].hash, head);
            u64 h = first;
            size_t k = i + 1;
            joined = k < w.size() && linked(k);
            if (joined)
                do {
                    h = mix(h ^ p[w[k].at - 1], w[k].hash);
                    k++;
                } while (k < w.size() && k < i + WORDS && linked(k));
            const u64 z = w[k - 1].at + w[k - 1].n;
            const bool more = k == i + WORDS && k < w.size() && linked(k);
            const u8 end = more ? (u8)MORE : z < len && p[z] == '%' ? (u8)PERCENT : (u8)END;
            h = mix(h + (k - i), (u64)end << 8 | (more ? p[z] : 0));
            f(h, first, [&](std::string& s) {
                s.assign(1, (char)head);
                for (size_t j = i; j < k; j++) {
                    if (j > i)
                        s.push_back((char)p[w[j].at - 1]);
                    s.append((const char*)w[j].x, w[j].bytes);
                }
                if (more)
                    s.push_back((char)p[z]);
                s.push_back((char)end);
            });
        }
    }
    // where the first word of a shape ends
    static size_t first(std::string_view s) {
        size_t f = 1;
        while (f + 1 < s.size() && !joins((u8)s[f]))
            f += 2;
        return f;
    }
    // the words of a shape
    static u32 words(std::string_view s) {
        u32 k = 1;
        for (size_t i = 3; i + 1 < s.size();) {
            if (joins((u8)s[i])) {
                k += s[i + 1] != MORE;
                i++;
            }
            i += 2;
        }
        return k;
    }
    static constexpr u8 ABOUT[15] = {1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 49, 65, LONG, LONG + 1};
    // 128 + b: a length from ABOUT[b] to the next - 1
    static u8 about(u32 n) {
        u32 b = 0;
        while (n >= ABOUT[b + 1])
            b++;
        return (u8)(128 + b);
    }
    // the length of the first word of a shape
    static u64 length(std::string_view s) {
        const size_t e = first(s);
        u64 n = 0;
        for (size_t i = 1; i < e; i += 2)
            n += s[i] == 'w' ? 0 : (u8)s[i + 1];
        return std::min<u64>(n, LONG);
    }
    // the limits of a shape of one word that is given as runs
    static Lim limits_of_runs(std::string_view s) {
        Lim l;
        u32 h = 0;
        for (size_t i = 1; i + 1 < s.size(); i += 2) {
            const u8 t = (u8)s[i], n = (u8)s[i + 1];
            const int c = t & 128 ? cl(t & 127) : t == 'D' ? 1 : t == 'm' ? 2 : t == 'V' ? 5 : 6;
            const u32 m = n == LONG ? ~0u : n;
            h = c == 1 || c == 2 ? (h > 1000 || m > 1000 ? ~0u : h + m) : 0;
            l.h = std::max(l.h, h);
            if (c == 1)
                l.d = std::max(l.d, m);
            if (c == 4 || c == 5)
                l.u = std::max(l.u, m);
            if (c == 6)
                l.us = std::min(2u, l.us + n);
            l.low |= c == 2 || c == 3;
        }
        return l;
    }
    // a shape for more: without its last word, then not that there is one; of one word: not what follows it, then only
    // its limits, then only about its length, then without the limits. "": there is none
    static std::string shorter(const std::string& s) {
        std::string o;
        shorter(s, o);
        return o;
    }
    static void shorter(std::string_view s, std::string& o) {
        const auto ending = [&](std::string_view x, u8 end) {
            o.assign(x);
            o.push_back((char)end);
        };
        size_t cut = 0;
        for (size_t i = 1; i + 1 < s.size(); i += 2)
            if (joins((u8)s[i]))
                cut = i++;
        if (cut)
            return s[cut + 1] == MORE ? ending(s.substr(0, cut), CUT) : ending(s.substr(0, cut + 1), MORE);
        if (s.back() != CUT)
            return ending(s.substr(0, s.size() - 1), CUT);
        o.clear();
        if (s.size() == 4 && one_kind((u8)s[1]))
            return;
        if (s[1] == 'W') {
            if ((u8)s[4] == ANY)
                return;
            if ((u8)s[2] < 128) {
                o = s;
                o[2] = (char)about((u8)s[2]);
                return;
            }
            o = s.substr(0, 3);
            for (int i = 0; i < 2; i++) {
                o.push_back('w');
                o.push_back((char)ANY);
            }
        } else {
            o.push_back(s[0]);
            wide(o, length(s), limits_of_runs(s));
        }
        o.push_back((char)CUT);
    }
};
// The lists of events: up to MANY as the distances between them, 1, 3 or 5 bytes each; more: per STRIPE events either a
// bitmap or distances from its first one, after u32 where each stripe begins
struct Shapes {
    static constexpr u64 STRIPE = 1 << 18, MAP = STRIPE / 8;
    static constexpr u32 MANY = 4096;
    static constexpr u32 FULL = 4096;  // every so many shapes, one is written with all its bytes
    Region r;
    Longest longest;
    const ShHeader* h = nullptr;
    const u8 *same = nullptr, *str = nullptr, *data = nullptr;
    const u32 *off = nullptr, *docs = nullptr;
    const u64* at = nullptr;
    void open(const std::string& f, bool ram, const Shard& s) {
        if (access((f + "/shapes.bin").c_str(), F_OK))
            return;
        r.open_file(f + "/shapes.bin", ram);
        h = (const ShHeader*)r.p;
        if (h->magic != SH_MAGIC || h->n != s.h.n || h->ndocs != s.h.ndocs)
            throw std::runtime_error(Region::unfit(f + "/shapes.bin"));
        same = r.p + h->at_same;
        off = (const u32*)(r.p + h->at_off);
        str = r.p + h->at_str;
        docs = (const u32*)(r.p + h->at_docs);
        at = (const u64*)(r.p + h->at_list);
        data = r.p + h->at_data;
        longest.open(f, ram, s);
    }
    // a distance in 1, 3 or 5 bytes
    static void put(std::string& o, u32 d) {
        if (d < 254)
            o.push_back((char)d);
        else if (d < 65536) {
            o.push_back((char)254);
            o.append((const char*)&d, 2);
        } else {
            o.push_back((char)255);
            o.append((const char*)&d, 4);
        }
    }
    static inline u32 get(const u8*& p) {
        u32 d = *p++;
        if (d < 254)
            return d;
        if (d == 254) {
            uint16_t x;
            memcpy(&x, p, 2);
            p += 2;
            return x;
        }
        memcpy(&d, p, 4);
        p += 4;
        return d;
    }
    // the list of events v[0, n) added to o; it starts and ends at a multiple of 4 bytes
    static void write(const u32* v, u32 n, u64 ndocs, std::string& o) {
        if (n <= MANY) {
            u32 x = 0;
            for (u32 i = 0; i < n; i++) {
                put(o, v[i] - x);
                x = v[i];
            }
        } else {
            const u64 k = (ndocs + STRIPE - 1) / STRIPE, a = o.size();
            o.resize(a + 4 * (k + 1));
            u32 i = 0;
            std::string t;
            for (u64 z = 0; z <= k; z++) {
                const u32 y = (u32)(o.size() - a);
                memcpy(&o[a + 4 * z], &y, 4);
                if (z == k)
                    break;
                t.clear();
                const u32 i0 = i;
                for (u32 x = (u32)(z * STRIPE); i < n && v[i] < (z + 1) * STRIPE; i++) {
                    put(t, v[i] - x);
                    x = v[i];
                }
                if (t.size() >= MAP) {
                    t.assign(MAP, 0);
                    for (u32 j = i0; j < i; j++)
                        t[(v[j] % STRIPE) >> 3] |= (char)(1 << (v[j] & 7));
                }
                o += t;
            }
        }
        while (o.size() & 3)
            o.push_back(0);
    }
    typedef std::vector<std::pair<u32, u32>> Ids;  // ranges of shapes
    u64 total(const Ids& v) const {
        u64 t = 0;
        for (auto& x : v)
            for (u32 i = x.first; i < x.second; i++)
                t += docs[i];
        return t;
    }
    // the events of shapes with lists in stripes: every thread has stripes of its own, so they write to o at once
    void add_striped(const std::vector<u32>& big, EvSet& o, int T) const {
        const u64 k = (h->ndocs + STRIPE - 1) / STRIPE;
        par(T, k, [&](size_t z, int) {
            u64* w = &o.w[z * (STRIPE / 64)];
            bool full = false;
            for (u32 i : big) {
                const u8* b = data + at[i];
                const u32* e = (const u32*)b;
                const u8 *p = b + e[z], *q = b + e[z + 1];
                if (p == q)
                    continue;
                if (e[z + 1] - e[z] >= MAP) {
                    const u64* m = (const u64*)p;
                    for (u64 j = 0; j < std::min(STRIPE / 64, o.w.size() - z * (STRIPE / 64)); j++)
                        w[j] |= m[j];
                } else
                    each(p, q, docs[i], [&](u32 x) { w[x >> 6] |= 1ULL << (x & 63); });
                full = true;
            }
            if (full)
                for (u64 b = z * (STRIPE / 4096); b < std::min(o.zones(), (z + 1) * (STRIPE / 4096)); b++)
                    o.z[b] |= nonzero(&o.w[b * 64]) != 0;
        });
    }
    // adds the events of these shapes to o. Short lists: with several threads each fills a set of its own, and the
    // sets are joined zone by zone
    void events(const Ids& v, EvSet& o, int T) const {
        std::vector<u32> big, few;
        u64 sum = 0;
        for (auto& x : v)
            for (u32 i = x.first; i < x.second; i++)
                if (docs[i] > MANY)
                    big.push_back(i);
                else {
                    few.push_back(i);
                    sum += docs[i];
                }
        if (!big.empty())
            add_striped(big, o, T);
        const auto add = [&](size_t a, size_t e, EvSet& s) {
            for (size_t j = a; j < e; j++) {
                if (j + 4 < e)
                    hint(data + at[few[j + 4]]);
                const u8* p = data + at[few[j]];
                u32 x = 0;
                for (u32 k = docs[few[j]]; k; k--) {
                    x += get(p);
                    s.add(x);
                }
            }
        };
        if (T < 2 || sum < 100000) {
            add(0, few.size(), o);
            return;
        }
        std::vector<EvSet::P> own(T);
        par(T, (few.size() + 255) / 256, [&](size_t j, int who) {
            if (!own[who])
                own[who] = EvSet::get(h->ndocs);
            add(j * 256, std::min(few.size(), j * 256 + 256), *own[who]);
        });
        par(T, (o.zones() + 63) / 64, [&](size_t j, int) {
            for (auto& s : own)
                if (s)
                    for (u64 b = j * 64; b < std::min(o.zones(), j * 64 + 64); b++)
                        if (s->z[b]) {
                            o.z[b] = 1;
                            for (int i = 0; i < 64; i += 8)
                                _mm512_storeu_si512(&o.w[b * 64 + i],
                                                    _mm512_or_si512(_mm512_loadu_si512(&o.w[b * 64 + i]),
                                                                    _mm512_loadu_si512(&s->w[b * 64 + i])));
                        }
        });
    }
    // f(event) for the distances in [p, q)
    template <class F> static inline void each(const u8* p, const u8* q, u32, F f) {
        u32 x = 0;
        while (p < q) {
            x += get(p);
            if (p > q)
                break;
            f(x);
        }
    }
};
}  // namespace ilogs_search
