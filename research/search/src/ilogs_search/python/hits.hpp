// What search() shows of the events found: id, the fields of their metadata, the text (read and decoded when it is
// first asked for) and a piece of it around the match. Included by py.cpp
#pragma once
#include "query.hpp"
#include <Python.h>
namespace ilogs_search {
// ---- bytes to str as bytes.decode("utf-8", "replace") does, 64 bytes at a time where they are ASCII
static PyObject* to_str(const u8* p, size_t n) {
    size_t i = 0;
    {
        PyObject* o = PyUnicode_New((Py_ssize_t)n, 127);
        if (!o || !n)
            return o;
        u8* d = (u8*)PyUnicode_DATA(o);
        for (; i < n; i += 64) {
            const size_t l = n - i;
            const __mmask64 in = l >= 64 ? ~0ULL : (1ULL << l) - 1;
            const __m512i v = _mm512_maskz_loadu_epi8(in, p + i);
            if (_mm512_movepi8_mask(v))
                break;
            _mm512_mask_storeu_epi8(d + i, in, v);
            if (!(i & 4095))
                hint(p + i + 8192);
        }
        if (i >= n)
            return o;
        Py_DECREF(o);
    }
    size_t more = 0;
    bool two = false, four = false;
    const __m512i C4 = _mm512_set1_epi8((char)0xC4), F0 = _mm512_set1_epi8((char)0xF0),
                  C0 = _mm512_set1_epi8((char)0xC0);
    for (size_t j = i; j < n; j += 64) {
        const size_t l = n - j;
        const __mmask64 in = l >= 64 ? ~0ULL : (1ULL << l) - 1;
        const __m512i v = _mm512_maskz_loadu_epi8(in, p + j);
        const u64 h = _mm512_movepi8_mask(v);
        if (!h)
            continue;
        more += __builtin_popcountll(h & _mm512_cmplt_epu8_mask(v, C0));
        two |= _mm512_cmpge_epu8_mask(v, C4) != 0;
        four |= _mm512_cmpge_epu8_mask(v, F0) != 0;
    }
    PyObject* o = PyUnicode_New((Py_ssize_t)(n - more), four ? 0x10FFFF : two ? 0xFFFF : 0xFF);
    if (!o)
        return o;
    const auto fill = [&](auto* d) {
        size_t j = 0, k = 0;
        const auto wide = [&](__m512i v) {
            if constexpr (sizeof(*d) == 1)
                _mm512_storeu_si512(d + k, v);
            else if constexpr (sizeof(*d) == 2) {
                _mm512_storeu_si512(d + k, _mm512_cvtepu8_epi16(_mm512_castsi512_si256(v)));
                _mm512_storeu_si512(d + k + 32, _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(v, 1)));
            } else {
                _mm512_storeu_si512(d + k, _mm512_cvtepu8_epi32(_mm512_castsi512_si128(v)));
                _mm512_storeu_si512(d + k + 16, _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(v, 1)));
                _mm512_storeu_si512(d + k + 32, _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(v, 2)));
                _mm512_storeu_si512(d + k + 48, _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(v, 3)));
            }
        };
        while (j < n) {
            if (j + 64 <= n) {
                const __m512i v = _mm512_loadu_si512(p + j);
                if (!_mm512_movepi8_mask(v)) {
                    wide(v);
                    j += 64;
                    k += 64;
                    continue;
                }
            }
            for (const size_t e = std::min(n, j + 64); j < e;) {
                const u32 a = p[j];
                if (a < 0x80) {
                    d[k++] = a;
                    j++;
                    continue;
                }
                const int m = a >= 0xF0 ? 3 : a >= 0xE0 ? 2 : 1;
                if (a < 0xC2 || a > 0xF4 || j + m >= n)
                    return false;
                u32 c = a & (0x3F >> m);
                for (int q = 1; q <= m; q++) {
                    const u32 b = p[j + q];
                    if ((b & 0xC0) != 0x80)
                        return false;
                    c = c << 6 | (b & 0x3F);
                }
                if ((m == 2 && (c < 0x800 || (c >= 0xD800 && c < 0xE000))) || (m == 3 && (c < 0x10000 || c > 0x10FFFF)))
                    return false;
                d[k++] = c;
                j += m + 1;
            }
        }
        return k == n - more;
    };
    if (four  ? fill((Py_UCS4*)PyUnicode_DATA(o))
        : two ? fill((Py_UCS2*)PyUnicode_DATA(o))
              : fill((Py_UCS1*)PyUnicode_DATA(o)))
        return o;
    Py_DECREF(o);
    return PyUnicode_DecodeUTF8((const char*)p, (Py_ssize_t)n, "replace");
}
// the text of event d of a segment, as Runner::text
static const u8* event_text(const Shard& s, u64 d, u64& len, std::string& own) {
    const u64 a = s.doc_start[d] + 1,
              e = d + 1 < s.h.ndocs ? s.doc_start[d + 1] : s.text.end() - (s.text.end() == s.h.n ? 1 : 0);
    len = e - a;
    const auto& B = s.text.base;
    if (!s.text.z) {
        const size_t j = s.text.part_of(a);
        if (e <= B[j + 1])
            return s.text.addr(a);
    }
    own.clear();
    s.text.copy(a, len, own);
    return (const u8*)own.data();
}

// ---- where the match is
struct Seg {
    const Shard* s;
    std::shared_ptr<Rx> rx;
    const std::vector<u32>* odd;
    std::string one;
};  // the expression as the query had it on a segment, but not for these events; one: it is a plain string
struct Find {
    std::vector<Seg> seg;
    struct Own : Rx {
        const u64* C;
        Own(const std::string& p, const u64* C) : Rx(p, C, true), C(C) {}
    };
    std::vector<std::shared_ptr<Own>> own;
    bool icase = false;
    Strs any;
    std::string prog;
    std::string regex;
    std::shared_ptr<Regex> re;
    std::shared_ptr<Fuzzy> fz;  // the expression, or the string with typos, or the first strings asked for
    std::vector<std::pair<const Shard*, std::vector<Needle>>> nd;
    const Rx* rx = nullptr;
    std::unique_ptr<RxNfa> bw;
    std::unique_ptr<RxDfa> df, db;
    std::unique_ptr<RxGaps> gf, gb;  // the same two for repeats with a large count, where they make many states
    static void with_gaps(RxDfa& D, std::unique_ptr<RxGaps>& g, const RxTree& T, bool back) {
        g.reset(new RxGaps());
        g->prepare(T, back);
        if (g->on)
            D.gaps = g.get();
        D.many = g->on && switches().gaps == 2;
    }
    std::unique_ptr<Regex::Th> th;
    static size_t next_any_case(const Needle& N, const u8* p, size_t n) {
        const auto& x = N.x;
        const size_t m = x.size();
        if (!m || m > n)
            return n;
        const size_t e = n - m + 1;
        const auto lo = [](u8 c) {
            return (u8)(c >= 'A' && c <= 'Z' ? c + 32 : c);
        };
        const auto up = [](u8 c) {
            return (u8)(c >= 'a' && c <= 'z' ? c - 32 : c);
        };
        const __m512i A = _mm512_set1_epi8((char)lo(x[N.a])), A2 = _mm512_set1_epi8((char)up(x[N.a])),
                      B = _mm512_set1_epi8((char)lo(x[N.b])), B2 = _mm512_set1_epi8((char)up(x[N.b]));
        for (size_t i = 0; i < e; i += 64) {
            const size_t l = e - i;
            const __mmask64 in = l >= 64 ? ~0ULL : (1ULL << l) - 1;
            const __m512i v = _mm512_maskz_loadu_epi8(in, p + i + N.a);
            __mmask64 k = in & (_mm512_cmpeq_epi8_mask(v, A) | _mm512_cmpeq_epi8_mask(v, A2));
            if (!k)
                continue;
            const __m512i w = _mm512_maskz_loadu_epi8(in, p + i + N.b);
            k &= _mm512_cmpeq_epi8_mask(w, B) | _mm512_cmpeq_epi8_mask(w, B2);
            for (; k; k &= k - 1) {
                const size_t at = i + __builtin_ctzll(k);
                size_t j = 0;
                while (j < m && lo(p[at + j]) == lo((u8)x[j]))
                    j++;
                if (j == m)
                    return at;
            }
        }
        return n;
    }
    // the first match to end: [a, b). false: none known (no condition on the text)
    bool place(const Shard& s, u64 d, const u8* p, size_t n, size_t& a, size_t& b) {
        const std::string* one = nullptr;
        if (!prog.empty()) {
            const Rx* x = nullptr;
            for (auto& g : seg)
                if (g.s == &s && !(g.odd && std::binary_search(g.odd->begin(), g.odd->end(), (u32)d))) {
                    if (g.one.empty())
                        x = g.rx.get();
                    else
                        one = &g.one;
                }
            if (!x && !one) {
                for (auto& o : own)
                    if (o->C == s.h.C)
                        x = o.get();
                if (!x) {
                    own.push_back(std::make_shared<Own>(prog, s.h.C));
                    x = own.back().get();
                }
            }
            if (x && x != rx) {
                rx = x;
                df.reset();
                db.reset();
                bw.reset();
                if (rx && rx->ok && rx->fw)
                    with_gaps(*(df = std::make_unique<RxDfa>(*rx->fw)), gf, rx->T, false);
                if (df && !looks(rx->T, rx->T.root)) {
                    try {
                        bw = Rx::backward(rx->T, s.h.C);
                        with_gaps(*(db = std::make_unique<RxDfa>(*bw)), gb, rx->T, true);
                    } catch (const std::length_error&) {
                    }
                }
            }
            if (rx && !one && rx->ok && !rx->far) {
                if (rx->any || rx->never)
                    return false;
                if (rx->one) {
                    a = 0;
                    b = n > 0;
                    return n > 0;
                }
                const u64 e = df->end(p, n);
                if (e == ~0ULL)
                    return false;
                b = e;
                if (db) {
                    a = back(p, e, n);
                    if (sides())
                        inner(p, n, a, b);
                    return true;
                }
            }
        }
        if (!regex.empty() && !one) {
            if (!re)
                re = std::make_shared<Regex>(regex, icase, prog);
            if (!th)
                th.reset(new Regex::Th(*re));
            size_t o[2];
            if (!re->test(p, n, *th, o))
                return false;
            a = o[0];
            b = o[1];
            return true;
        }
        if (fz) {
            if (!fz->in(p, n))
                return false;
            const size_t w = 4 * (fz->p.size() + fz->k) + 1024, step = w - fz->p.size() - fz->k;
            size_t x = 0;
            while (x + w < n && !fz->in(p + x, w))
                x += step;  // the stretch, then its shortest beginning with a match, and the shortest end of that
            const size_t e = std::min(n, x + w);
            size_t lo = 0, hi = e - x;
            while (lo + 1 < hi) {
                const size_t m = (lo + hi) / 2;
                if (fz->in(p + x, m))
                    hi = m;
                else
                    lo = m;
            }
            b = x + hi;
            lo = 0;
            size_t z = hi;
            while (lo + 1 < z) {
                const size_t m = (lo + z) / 2;
                if (fz->in(p + x + m, hi - m))
                    lo = m;
                else
                    z = m;
            }
            a = x + lo;
            return true;
        }
        if (any.empty() && !one)
            return false;
        const std::vector<Needle>* v = nullptr;
        for (auto& y : nd)
            if (y.first == &s)
                v = &y.second;
        if (!v) {
            std::vector<Needle> w;
            for (auto& x : one ? Strs{*one} : any) {
                std::string y = x;
                while (!y.empty() && (u8)y[0] == 0xFF)
                    y.erase(0, 1);
                while (!y.empty() && ((u8)y.back() == 0xFF || (u8)y.back() == 0xFA))
                    y.pop_back();
                if (!y.empty())
                    w.push_back(Needle(y, s.h.C));
            }
            nd.emplace_back(&s, std::move(w));
            v = &nd.back().second;
        }
        for (size_t c = 0; c < n; c += 4096) {
            size_t lim = n;
            bool hit = false;
            for (auto& x : *v) {
                const size_t m = std::min({n, c + 4095 + x.x.size(), lim + x.x.size()}),
                             at = c + (icase ? next_any_case(x, p + c, m - c) : x.next(p + c, m - c, 0));
                if (at < m && (!hit || at < a)) {
                    hit = true;
                    a = at;
                    b = at + x.x.size();
                    lim = at;
                }
            }
            if (hit)
                return true;
        }  // a stretch at a time: some of many strings may not be in the event
        return false;
    }
    // The automata take the text next to a match (lookarounds, which ^ $ \b as typed have too) as part of it: a, b
    // without that. Not compiled to machine code, which takes longer than these few bytes
    bool sides() const {
        return regex.find("(?=") != regex.npos || regex.find("(?!") != regex.npos || regex.find("(?<") != regex.npos;
    }
    void inner(const u8* p, size_t n, size_t& a, size_t& b) {
        if (!re)
            re = std::make_shared<Regex>(regex, icase, prog);
        const Pcre& P = Pcre::get();
        if (!md) {
            md.reset(P.mdata(re->code, nullptr));
            mc.reset(P.mctx(nullptr));
        }
        P.offset(mc.get(), b);
        P.limit(mc.get(), (u32)std::max<size_t>(1, std::min<size_t>(20000, 20000000 / (b - a + 1))));
        re->prepare(re->sliced, re->jit_sliced, Regex::OFFSET_LIMIT);  // only this form knows the limit set above
        if (P.match(re->sliced, p, n, a, 0, md.get(), mc.get()) < 0)
            return;
        const size_t* o = P.ends(md.get());
        if (o[0] > b)
            return;
        a = o[0];
        b = std::max(a, std::min(b, o[1]));
    }
    struct Md {
        void operator()(void* x) const { Pcre::get().md_free(x); }
    };
    struct Mc {
        void operator()(void* x) const { Pcre::get().mc_free(x); }
    };
    std::unique_ptr<void, Md> md;
    std::unique_ptr<void, Mc> mc;
    static bool looks(const RxTree& T, int n) {
        const auto& x = T.t[n];
        if (x.k == RxTree::BEHIND || x.k == RxTree::AHEAD)
            return true;
        for (int c : x.v)
            if (looks(T, c))
                return true;
        return false;
    }
    // where the shortest match that ends at e begins
    size_t back(const u8* p, size_t e, size_t n) {
        RxDfa& d = *db;
        const RxNfa& N = d.N;
        const auto loop = [&] {
            RxGaps::Run r;
            return d.gaps->start(r, p, e, n);
        };
        if (d.gaps && d.many)
            return loop();
        if (d.full())
            d.clear();
        u32 s = d.first(e < n ? N.kind(p[e]) : RxNfa::EDGE) & ~RxDfa::FAST;
        size_t i = e;
        for (;;) {
            if (d.gaps && d.st.size() > RxDfa::MANY) {
                d.many = true;
                return loop();
            }
            if (d.full())
                s = d.alone(s);
            const u32 t = d.to(s, i ? N.cls[p[i - 1]] : N.W);
            if (t == RxDfa::MATCH)
                return i;
            if (t == RxDfa::NO || !i)
                return e;
            s = t & ~RxDfa::FAST;
            i--;
        }
    }
};

// ---- a line of metadata: {.., "metadata": {"source": "..", "session": "..", "line": 1}}
struct Meta {
    struct F {
        const char* k;
        u32 nk;
        const char* v;
        u32 nv;
        bool num;
    };
    F f[16];
    int n = 0;
    bool odd = false;  // odd: json.loads reads it
    void read(const char* p, const char* e) {
        n = 0;
        odd = true;
        const auto ws = [&] {
            while (p < e && (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r'))
                p++;
        };
        const auto str = [&](const char*& a, u32& l) {
            if (p >= e || *p != '"')
                return false;
            a = ++p;
            while (p < e && *p != '"') {
                if (*p == '\\' || (u8)*p < 32)
                    return false;
                p++;
            }
            if (p >= e)
                return false;
            l = (u32)(p++ - a);
            return true;
        };
        const auto obj = [&](auto& self, bool in) -> bool {
            ws();
            if (p >= e || *p++ != '{')
                return false;
            ws();
            if (p < e && *p == '}') {
                p++;
                return true;
            }
            for (;;) {
                F x{};
                ws();
                if (!str(x.k, x.nk))
                    return false;
                ws();
                if (p >= e || *p++ != ':')
                    return false;
                ws();
                if (p >= e)
                    return false;
                if (!in && x.nk == 8 && !memcmp(x.k, "metadata", 8))
                    return self(self, true);
                if (*p == '"') {
                    if (!str(x.v, x.nv))
                        return false;
                } else {
                    x.v = p;
                    x.num = true;
                    if (*p == '-')
                        p++;
                    const char* d = p;
                    while (p < e && *p >= '0' && *p <= '9')
                        p++;
                    if (p == d || p - d > 18 || (*d == '0' && p - d > 1))
                        return false;
                    x.nv = (u32)(p - x.v);
                }
                ws();
                if (p >= e)
                    return false;
                if (*p != ',' && *p != '}')
                    return false;
                if (in) {
                    if (n == 16)
                        return false;
                    f[n++] = x;
                }
                if (*p++ == '}')
                    return in;
            }
        };
        odd = !obj(obj, false);
    }
};
struct Shown {
    u64 d = 0;
    const Shard* s = nullptr;
    std::shared_ptr<Shard> own;
    u64 id = 0, at = 0;  // at: of its metadata
    const char *m = nullptr, *me = nullptr;
    std::string mb, tb;
    Meta meta;
    std::string cut;
    size_t a = 0, b = 0;
    bool hit = false;
};  // a, b: the match in cut
// everything that needs no Python; width: of the pieces, 0: none. All the first cache misses of the events overlap
static void show(std::vector<Shown>& v, Find* F, size_t width) {
    for (auto& x : v) {
        hint(x.s->doc_start + x.d);
        if (!x.s->meta_runs)
            hint(x.s->meta_start.address(x.d));
    }
    for (auto& x : v) {
        x.at = x.s->meta_runs ? x.s->meta_runs.at[x.s->meta_runs.run_of(x.d)] : x.s->meta_of(x.d).first;
        if (const ZBlocks* z = x.s->meta.z)
            hint(z->off + x.at / z->B);
    }
    for (auto& x : v) {
        const Shard& s = *x.s;
        if (const ZBlocks* z = s.meta.z)
            for (u64 b = x.at / z->B, a = z->off[b]; a < z->off[b + 1] && a < z->off[b] + 512; a += 64)
                hint(z->data.p + a);
        if (!s.meta.z)
            for (u64 i = 0; i < 192; i += 64)
                if (x.at + i < s.meta_start[x.d + 1])
                    hint(s.meta.addr(x.at + i));
        if (g_on_disk && !s.text.z && s.text.parts.size() == 1)  // the texts are read as a rule, one after another
            hint_pages(s.text.addr(s.doc_start[x.d]),
                       std::min<u64>(1 << 16, (x.d + 1 < s.h.ndocs ? s.doc_start[x.d + 1] : s.h.n) - s.doc_start[x.d]));
        if (width && !s.text.z)
            for (u64 i = 0; i < 512; i += 64)
                if (s.doc_start[x.d] + i < s.text.end())
                    hint(s.text.addr(s.doc_start[x.d] + i));
    }
    for (size_t j = 0; j < v.size(); j++) {
        Shown& x = v[j];
        const Shard& s = *x.s;
        if (const u64 e = s.meta.z ? 0 : s.meta_of(x.d).second; e && e <= s.meta.base[s.meta.part_of(x.at) + 1]) {
            x.m = (const char*)s.meta.addr(x.at);
            x.me = x.m + (e - x.at);
        } else {
            s.meta_line(x.d, x.mb);
            x.m = x.mb.data();
            x.me = x.m + x.mb.size();
        }
        x.meta.read(x.m, x.me);
        if (!width)
            continue;
        u64 n;
        const u8* p = event_text(s, x.d, n, x.tb);
        size_t f = 0, g = 0;
        x.hit = F && F->place(s, x.d, p, n, f, g);
        const size_t l = std::min<size_t>(g - f, width), room = width - l;
        size_t lo = f > room / 2 ? f - room / 2 : 0, hi = std::min<size_t>(n, lo + width);
        lo = hi - std::min<size_t>(hi, width) < lo ? hi - std::min<size_t>(hi, width) : lo;
        for (int k = 0; k < 3 && lo && (p[lo] & 0xC0) == 0x80; k++)
            lo--;
        for (int k = 0; k < 3 && hi < n && (p[hi] & 0xC0) == 0x80; k++)
            hi++;
        x.cut.assign((const char*)p + lo, hi - lo);
        x.a = f - lo;
        x.b = std::min(g, hi) - lo;
    }
}

// ---- the hits in Python: a dict whose "text" is a Later until someone looks at it
struct Later {
    PyObject_HEAD std::shared_ptr<Shard> s;
    u64 d;
};
static PyTypeObject* later_type;
static PyTypeObject* hit_type;
static PyObject *K_text, *K_id, *K_score, *K_snippet, *K_match, *K_metadata, *K_loads;
static PyObject* later_text(PyObject* o) {
    Later* l = (Later*)o;
    try {
        std::string own;
        u64 n;
        const u8* p = event_text(*l->s, l->d, n, own);
        hint_pages(p, n);
        PyObject* t = to_str(p, n);
        try {
            g_disk.settle();
        } catch (...) {
            Py_XDECREF(t);
            throw;
        }
        return t;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}
static PyObject* later_new(const std::shared_ptr<Shard>& s, u64 d) {
    Later* l = PyObject_New(Later, later_type);
    if (!l)
        return nullptr;
    new (&l->s) std::shared_ptr<Shard>(s);
    l->d = d;
    return (PyObject*)l;
}
static void later_free(PyObject* o) {
    PyTypeObject* t = Py_TYPE(o);
    ((Later*)o)->s.~shared_ptr();
    PyObject_Free(o);
    Py_DECREF(t);
}
// reads the text if that has not happened. false: an error is set
static bool filled(PyObject* h) {
    PyObject* t = PyDict_GetItemWithError(h, K_text);
    if (!t)
        return !PyErr_Occurred();
    if (Py_TYPE(t) != later_type)
        return true;
    Py_INCREF(t);
    PyObject* x = later_text(t);
    Py_DECREF(t);
    if (!x)
        return false;
    const int r = PyDict_SetItem(h, K_text, x);
    Py_DECREF(x);
    return !r;
}
static PyObject* hit_get(PyObject* h, PyObject* k) {
    PyObject* v = PyDict_GetItemWithError(h, k);
    if (v && Py_TYPE(v) != later_type) {
        Py_INCREF(v);
        return v;
    }
    if (v && !filled(h))
        return nullptr;
    return PyDict_Type.tp_as_mapping->mp_subscript(h, k);
}
static PyObject* hit_iter(PyObject* h) {
    return PyDict_Type.tp_iter(h);
}  // of its own, so that {**hit} and dict(hit) ask for the values instead of copying the table
static PyObject* hit_repr(PyObject* h) {
    return filled(h) ? PyDict_Type.tp_repr(h) : nullptr;
}
static PyObject* hit_cmp(PyObject* a, PyObject* b, int op) {
    if (Py_TYPE(b) == hit_type && !filled(b))
        return nullptr;
    return filled(a) ? PyDict_Type.tp_richcompare(a, b, op) : nullptr;
}
template <const char* const* NAME> static PyObject* hit_call(PyObject* h, PyObject* args, PyObject* kw) {
    if (!filled(h))
        return nullptr;
    PyObject* f = PyObject_GetAttrString((PyObject*)&PyDict_Type, *NAME);
    if (!f)
        return nullptr;
    const Py_ssize_t n = PyTuple_GET_SIZE(args);
    PyObject* a = PyTuple_New(n + 1);
    if (!a) {
        Py_DECREF(f);
        return nullptr;
    }
    Py_INCREF(h);
    PyTuple_SET_ITEM(a, 0, h);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject* x = PyTuple_GET_ITEM(args, i);
        Py_INCREF(x);
        PyTuple_SET_ITEM(a, i + 1, x);
    }
    PyObject* r = PyObject_Call(f, a, kw);
    Py_DECREF(a);
    Py_DECREF(f);
    return r;
}
static PyObject* hit_reduce(PyObject* h, PyObject*) {
    if (!filled(h))
        return nullptr;
    PyObject* d = PyDict_New();
    if (!d)
        return nullptr;
    if (PyDict_Update(d, h)) {
        Py_DECREF(d);
        return nullptr;
    }
    return Py_BuildValue("(O(N))", (PyObject*)&PyDict_Type, d);
}  // copies and pickles are plain dicts
#define HIT(n) static const char* const N_##n = #n;
HIT(get)
HIT(items)
HIT(values)
HIT(pop)
HIT(popitem)
HIT(setdefault)
HIT(copy)
#undef HIT
#define HIT(n) {#n, (PyCFunction)(void*)hit_call<&N_##n>, METH_VARARGS | METH_KEYWORDS, nullptr}
static PyMethodDef HIT_METHODS[] = {HIT(get),
                                    HIT(items),
                                    HIT(values),
                                    HIT(pop),
                                    HIT(popitem),
                                    HIT(setdefault),
                                    HIT(copy),
                                    {"__reduce_ex__", hit_reduce, METH_O, nullptr},
                                    {nullptr, nullptr, 0, nullptr}};
#undef HIT
static bool hit_types(PyObject* m) {
    static PyType_Slot a[] = {{Py_tp_dealloc, (void*)later_free},
                              {Py_tp_str, (void*)later_text},
                              {Py_tp_doc, (void*)"The text of an event that has not been read yet: str(x)"},
                              {0, nullptr}};
    static PyType_Spec A = {"ilogs_search.Later", sizeof(Later), 0,
                            Py_TPFLAGS_DEFAULT | Py_TPFLAGS_DISALLOW_INSTANTIATION, a};
    static PyType_Slot b[] = {{Py_mp_subscript, (void*)hit_get},
                              {Py_tp_iter, (void*)hit_iter},
                              {Py_tp_repr, (void*)hit_repr},
                              {Py_tp_richcompare, (void*)hit_cmp},
                              {Py_tp_hash, (void*)PyObject_HashNotImplemented},
                              {Py_tp_methods, HIT_METHODS},
                              {Py_tp_doc, (void*)"A dict; the text of the event is read when it is first asked for"},
                              {0, nullptr}};
    static PyType_Spec B = {"ilogs_search.Hit", 0, 0, Py_TPFLAGS_DEFAULT, b};
    later_type = (PyTypeObject*)PyType_FromSpec(&A);
    PyObject* base = PyTuple_Pack(1, (PyObject*)&PyDict_Type);
    hit_type = base ? (PyTypeObject*)PyType_FromSpecWithBases(&B, base) : nullptr;
    Py_XDECREF(base);
    if (!later_type || !hit_type)
        return false;
    K_text = PyUnicode_InternFromString("text");
    K_id = PyUnicode_InternFromString("id");
    K_score = PyUnicode_InternFromString("score");
    K_snippet = PyUnicode_InternFromString("snippet");
    K_match = PyUnicode_InternFromString("match");
    K_metadata = PyUnicode_InternFromString("metadata");
    PyObject* j = PyImport_ImportModule("json");
    K_loads = j ? PyObject_GetAttrString(j, "loads") : nullptr;
    Py_XDECREF(j);
    return K_loads && !PyModule_AddObjectRef(m, "Hit", (PyObject*)hit_type) &&
           !PyModule_AddObjectRef(m, "Later", (PyObject*)later_type);
}
static bool put(PyObject* h, PyObject* k, PyObject* v) {
    if (!v)
        return false;
    const int r = PyDict_SetItem(h, k, v);
    Py_DECREF(v);
    return !r;
}
static PyObject* field_name(const char* k, u32 n) {
    static std::vector<std::pair<std::string, PyObject*>> seen;
    for (auto& x : seen)
        if (x.first.size() == n && !memcmp(x.first.data(), k, n)) {
            Py_INCREF(x.second);
            return x.second;
        }
    PyObject* o = PyUnicode_DecodeUTF8(k, n, nullptr);
    if (o && seen.size() < 32) {
        PyUnicode_InternInPlace(&o);
        Py_INCREF(o);
        seen.push_back({std::string(k, n), o});
    }
    return o;
}
// after an error of Python: if the pages that were read are damaged, that is the error
static void say_damage() {
    try {
        g_disk.settle();
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
    }
}
// score: null, or a new reference; first: right after the id, as rank() has it
static PyObject* hit_of(const Shown& x, PyObject* score, bool first, bool cut) {
    PyObject* h = PyObject_CallNoArgs((PyObject*)hit_type);
    if (!h) {
        Py_XDECREF(score);
        return nullptr;
    }
    bool ok = put(h, K_id, PyLong_FromUnsignedLongLong(x.id));
    if (score && first) {
        ok = ok && PyDict_SetItem(h, K_score, score) == 0;
    }
    if (!x.meta.odd)
        for (int i = 0; ok && i < x.meta.n; i++) {
            const auto& f = x.meta.f[i];
            PyObject* k = field_name(f.k, f.nk);
            if (!k) {
                ok = false;
                break;
            }
            PyObject* v = f.num ? PyLong_FromLongLong(strtoll(std::string(f.v, f.nv).c_str(), nullptr, 10))
                                : PyUnicode_DecodeUTF8(f.v, f.nv, nullptr);
            ok = put(h, k, v);
            Py_DECREF(k);
        }
    else if (ok) {
        PyObject* l = PyBytes_FromStringAndSize(x.m, x.me - x.m);
        PyObject* j = l ? PyObject_CallOneArg(K_loads, l) : nullptr;
        PyObject* d = j ? PyObject_GetItem(j, K_metadata) : nullptr;
        ok = d && !PyDict_Update(h, d);
        Py_XDECREF(l);
        Py_XDECREF(j);
        Py_XDECREF(d);
        if (!ok)
            say_damage();
    }
    ok = ok && put(h, K_text, later_new(x.own, x.d));
    if (cut && ok) {
        const u8* p = (const u8*)x.cut.data();
        PyObject* t = to_str(p, x.cut.size());
        PyObject* at = nullptr;
        if (t && !x.hit) {
            at = Py_None;
            Py_INCREF(at);
        } else if (t && PyUnicode_IS_ASCII(t))
            at = Py_BuildValue("(nn)", (Py_ssize_t)x.a, (Py_ssize_t)x.b);
        else if (t) {
            PyObject* u = to_str(p, x.a);
            PyObject* w = to_str(p, x.b);
            if (u && w)
                at = Py_BuildValue("(nn)", PyUnicode_GET_LENGTH(u), PyUnicode_GET_LENGTH(w));
            Py_XDECREF(u);
            Py_XDECREF(w);
        }
        ok = put(h, K_snippet, t) && put(h, K_match, at);
    }
    if (score && !first)
        ok = ok && PyDict_SetItem(h, K_score, score) == 0;
    Py_XDECREF(score);
    if (!ok) {
        Py_DECREF(h);
        return nullptr;
    }
    return h;
}
}  // namespace ilogs_search
