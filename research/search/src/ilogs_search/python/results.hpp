// The answer of a query as Python objects: the hits (hits.hpp) or the raw lists.
#pragma once
#include "python/args.hpp"
#include "python/queries.hpp"

namespace ilogs_search {

// For the methods of an index: compares the pages that a call read from a disk before Python gets its answer
struct Settled {
    ~Settled() noexcept(false) {
        if (!std::uncaught_exceptions())
            g_disk.settle();
    }
};
struct [[gnu::visibility("hidden")]] SettledAlone {  // the same for one that needs no GIL
    py::gil_scoped_release g;
    Settled s;
};
// A class or module of Python whose functions all do that
template <class To> struct Checked {
    To to;
    template <class... A> Checked& def(const char* name, A&&... a) {
        constexpr bool own = (std::is_same_v<std::decay_t<A>, py::call_guard<SettledAlone>> || ...);
        if constexpr (own)
            to.def(name, std::forward<A>(a)...);
        else
            to.def(name, std::forward<A>(a)..., py::call_guard<Settled>());
        return *this;
    }
    template <class F> Checked& def_property_readonly(const char* name, F&& f) {
        to.def_property_readonly(name, std::forward<F>(f));
        return *this;
    }
};

static bool shown(const Index& ix, const std::vector<u64>& top, std::vector<Shown>& v) {
    v.resize(top.size());
    for (size_t j = 0; j < top.size(); j++) {
        size_t i = ix.shards.size() - 1;
        if (top[j] >= ix.doc_base[i] + ix.shards[i]->h.ndocs)
            return false;
        while (ix.doc_base[i] > top[j])
            i--;
        Shown& x = v[j];
        x.id = top[j];
        x.d = top[j] - ix.doc_base[i];
        x.s = ix.shards[i];
        x.own = ix.own[i];
    }
    return true;
}
static PyObject* list_of(const std::vector<Shown>& v, bool cut, bool first,
                         const std::function<PyObject*(size_t)>& score) {
    PyObject* l = PyList_New(v.size());
    for (size_t j = 0; l && j < v.size(); j++) {
        PyObject* c = score(j);
        PyObject* h = !c && PyErr_Occurred() ? nullptr : hit_of(v[j], c, first, cut);
        if (!h) {
            Py_DECREF(l);
            return nullptr;
        }
        PyList_SET_ITEM(l, j, h);
    }
    return l;
}
// search(): {"events", "hits", "plan"}
static PyObject* hits_result(const Answer& x, const std::vector<Shown>& v, bool cut, const std::string& rank) {
    static const char* const P[] = {"prompt_injection", "jailbreak",          "phishing", "cyber",        "toxicity",
                                    "psych_safety",     "high_stakes_advice", "pii",      "sexual_minors"};
    bool prob = false;
    for (auto* p : P)
        prob |= rank == p;  // SCORES of search.py
    PyObject* l = list_of(v, cut, false, [&](size_t j) -> PyObject* {
        if (j >= x.sc.size())
            return nullptr;
        if (!prob)
            return PyLong_FromUnsignedLongLong(x.sc[j]);
        PyObject* f = PyFloat_FromDouble(1 / (1 + std::exp(8 - (double)x.sc[j] * 16 / 255)));
        PyObject* r = f ? PyObject_CallMethod(f, "__round__", "i", 4) : nullptr;
        Py_XDECREF(f);
        return r;
    });
    if (!l)
        return nullptr;
    PyObject* n = x.docs >= 0 ? PyLong_FromLongLong(x.docs) : Py_NewRef(Py_None);
    PyObject* r =
        Py_BuildValue("{s:N,s:N,s:s#}", "events", n, "hits", l, "plan", x.plan.data(), (Py_ssize_t)x.plan.size());
    if (r && x.gave_up) {
        PyObject* g = PyLong_FromUnsignedLongLong(x.gave_up);
        if (!g || PyDict_SetItemString(r, "regex_gave_up", g)) {
            Py_XDECREF(g);
            Py_DECREF(r);
            return nullptr;
        }
        Py_DECREF(g);
    }
    return r;
}
// an answer (a dict) with "regex_as_text": True when the expression of the query was searched as plain text, or with
// "regex_as_grep": GREP of rxparse.py
static PyObject* marked(PyObject* r, const Ask& a) {
    if (!r || !a.how)
        return r;
    static PyObject* grep = [] {
        PyObject *m = PyImport_ImportModule("rxparse"), *s = m ? PyObject_GetAttrString(m, "GREP") : nullptr;
        Py_XDECREF(m);
        return s;
    }();
    PyObject* said = a.how == 1 ? Py_True : grep;
    if (!said || PyDict_SetItemString(r, a.how == 1 ? "regex_as_text" : "regex_as_grep", said)) {
        Py_DECREF(r);
        return nullptr;
    }
    return r;
}
static PyObject* raw_result(const Index& ix, Ask& a, Answer& x) {
    if (!a.group.empty())
        return ix.result(a, x).release().ptr();
    if (a.filt)
        ix.filters.give(a.key, std::move(a.filt));
    const auto list = [](const std::vector<u64>& v) {
        PyObject* l = PyList_New(v.size());
        for (size_t i = 0; l && i < v.size(); i++)
            PyList_SET_ITEM(l, i, PyLong_FromUnsignedLongLong(v[i]));
        return l;
    };
    return Py_BuildValue("{s:N,s:L,s:N,s:s#,s:K}", "scores", list(x.sc), "events", x.docs, "top", list(x.top), "plan",
                         x.plan.data(), (Py_ssize_t)x.plan.size(), "regex_gave_up", (unsigned long long)x.gave_up);
}
static void answer(const Index& ix, Args& r, Answer& x, std::vector<Shown>* v, size_t width) {
    if (r.plan.on)
        ix.run_tables(r.a, r.plan, x);
    else if (!(r.one && ix.text(r.a.all[0][0], r.a.k, r.a.count, x.docs, x.top, x.plan, r.a.share))) {
        x = Answer();
        if (r.a.share) {  // text() may have begun
            r.a.share->done = 0;
            r.a.share->begun.clear();
            r.a.share->left.clear();
        }
        ix.run(r.a, x);
    }
    if (v) {
        r.find.re = x.re;
        r.find.seg = std::move(x.seg);
        shown(ix, x.top, *v);
        show(*v, &r.find, width);
    }
    g_disk.settle();
}

}  // namespace ilogs_search
