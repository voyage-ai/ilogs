// The arguments of Search.search and Search.raw (search.py), read from Python objects into an Ask.
#pragma once
#include "python/totals.hpp"

namespace ilogs_search {

// ask(show, text, any, none, regex, where, limit, count, by, step, ignore_case, threads, rank, fuzzy, typos, typed,
// prepare, snippet): raw() (show false) or search() of search.py in one call, or None when an argument is of a rare
// kind that only search.py understands. prepare: _where() of search.py, for filters not seen before
struct Args {
    Ask a;
    Find find;
    TablePlan plan;
    bool one = false;
};  // one: a single string without conditions
static bool str_arg(PyObject* o, std::string& s, bool& py) {
    Py_ssize_t n;
    if (PyUnicode_Check(o)) {
        const char* p = PyUnicode_AsUTF8AndSize(o, &n);
        if (!p) {
            PyErr_Clear();
            py = true;
            return false;
        }
        s.assign(p, n);
        return true;
    }
    char* b;
    if (!PyBytes_Check(o) || PyBytes_AsStringAndSize(o, &b, &n)) {
        PyErr_Clear();
        py = true;
        return false;
    }
    s.assign(b, n);
    return true;
}
static bool int_arg(PyObject* o, long long& x, bool& py) {
    x = PyLong_Check(o) ? PyLong_AsLongLong(o) : -1;
    if (x < 0) {
        PyErr_Clear();
        py = true;
        return false;
    }
    return true;
}
template <class F> static bool each_arg(PyObject* o, bool& py, F f) {
    if (!PyList_Check(o) && !PyTuple_Check(o)) {
        py = true;
        return false;
    }
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(o);
    for (Py_ssize_t i = 0; i < n; i++)
        if (!f(PySequence_Fast_GET_ITEM(o, i)))
            return false;
    return true;
}
static bool key_of(PyObject* o, std::string& k) {  // different filters have different keys; false: not kept
    const auto num = [&](char t, const void* p) {
        k += t;
        k.append((const char*)p, 8);
    };
    if (PyUnicode_Check(o)) {
        Py_ssize_t n;
        const char* p = PyUnicode_AsUTF8AndSize(o, &n);
        if (!p) {
            PyErr_Clear();
            return false;
        }
        const u64 l = n;
        num('s', &l);
        k.append(p, n);
        return true;
    }
    if (PyLong_CheckExact(o)) {
        int over;
        const long long x = PyLong_AsLongLongAndOverflow(o, &over);
        num('i', &x);
        return !over;
    }
    if (PyFloat_CheckExact(o)) {
        const double x = PyFloat_AS_DOUBLE(o);
        num('f', &x);
        return true;
    }
    if (!PyList_Check(o) && !PyTuple_Check(o))
        return false;
    const u64 n = PySequence_Fast_GET_SIZE(o);
    num('l', &n);
    if (k.size() > 4096)
        return false;
    for (u64 i = 0; i < n; i++)
        if (!key_of(PySequence_Fast_GET_ITEM(o, i), k))
            return false;
    return true;
}
// false: search.py does it (py), or an error is set
static bool read_args(const Index& ix, PyObject* const* v, Args& r, bool& py) {
    Ask& a = r.a;
    long long x;
    const bool typed = PyObject_IsTrue(v[14]) == 1;
    std::string s;
    const auto forms = [&](PyObject* o, Strs& to) {
        if (!str_arg(o, s, py))
            return false;
        if (s.find('\xff') != std::string::npos || s.find('\xfa') != std::string::npos) {
            py = true;
            return false;
        } /* the separators of events: in none */
        if (!typed) {
            to.push_back(s);
            return true;
        }
        if (!Front::forms(s, to)) {
            py = true;
            return false;
        }
        return true;
    };
    if (PyUnicode_Check(v[0]) || PyBytes_Check(v[0])) {
        a.all.emplace_back();
        if (!forms(v[0], a.all.back()))
            return false;
    } else if (!each_arg(v[0], py, [&](PyObject* o) {
                   a.all.emplace_back();
                   return forms(o, a.all.back());
               }))
        return false;
    {
        Strs any;
        if (!each_arg(v[1], py, [&](PyObject* o) { return forms(o, any); }))
            return false;
        if (PySequence_Fast_GET_SIZE(v[1]))
            a.all.push_back(std::move(any));
    }
    if (PyUnicode_Check(v[2]) || PyBytes_Check(v[2])) {
        if (!forms(v[2], a.none))
            return false;
    } else if (!each_arg(v[2], py, [&](PyObject* o) { return forms(o, a.none); }))
        return false;
    a.icase = PyObject_IsTrue(v[9]) == 1;
    if (!int_arg(v[5], x, py))
        return false;
    a.k = x;
    a.count = PyObject_IsTrue(v[6]) == 1;
    if (!str_arg(v[7], a.group, py) || !int_arg(v[8], x, py) || !x) {
        py = true;
        return false;
    }
    a.per = x;
    if (!int_arg(v[10], x, py))
        return false;
    a.T = (int)std::min(x, 1024LL);
    if (!str_arg(v[11], a.rank, py) || !str_arg(v[12], a.fuzzy, py) || !int_arg(v[13], x, py))
        return false;
    a.typos = (int)std::min(x, 1LL << 20);
    if (!a.fuzzy.empty() && a.icase) {
        py = true;
        return false;
    }  // refused there
    if (v[3] != Py_None) {
        if (switches().rx == 4 || !str_arg(v[3], a.re, py) || !Front::regex(a.re, typed, a.icase, a.prog, &a.as_text)) {
            py = true;
            return false;
        }
        a.regex = true;
        a.implied = a.all.empty();
    }
    r.one = v[4] == Py_None && !a.regex && a.all.size() == 1 && a.all[0].size() == 1 && a.none.empty() && !a.icase &&
            a.group.empty() && a.rank.empty() && a.fuzzy.empty() && PySequence_Fast_GET_SIZE(v[1]) == 0;
    const bool tables = !ix.covered.empty() && (a.count || !a.group.empty());
    if (v[4] != Py_None) {
        if (!key_of(v[4], a.key))
            a.key.clear();
        py::object w;
        ix.ask_listed(a);
        const auto prepared = [&] {
            if (!w)
                w = py::reinterpret_steal<py::object>(PyObject_CallOneArg(v[15], v[4]));
            return (bool)w;
        };
        if (tables) {
            if (!prepared())
                return false;
            ix.plan_tables(a, w, r.plan);
        }
        if (!r.plan.on || a.k)
            a.filt = ix.filters.take(a.key);
        if (!a.filt && (!r.plan.on || a.k)) {
            if (!prepared())
                return false;
            a.filt = ix.filts(w, "", a.share);
        } else if (a.filt && std::find(a.filt->made.begin(), a.filt->made.end(), 0) != a.filt->made.end()) {
            if (!prepared())
                return false;
            ix.fill(*a.filt, w, a.share);
        }
    } else if (tables)
        ix.plan_tables(a, py::none(), r.plan);
    Find& f = r.find;
    f.icase = a.icase;
    if (a.regex) {
        f.regex = a.re;
        f.prog = a.prog;
    } else if (!a.fuzzy.empty())
        f.fz = std::make_shared<Fuzzy>(a.fuzzy, a.typos);
    else if (!a.all.empty())
        f.any = a.all[0];
    return true;
}

}  // namespace ilogs_search
