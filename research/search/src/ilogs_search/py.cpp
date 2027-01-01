// The Python module ilogs_search: ilogs_search.Index(path, ram) over one segment (a folder with hdr.bin) or a folder of
// segments (shard_*), searched together. search.py is the API on top of it.
#define PY_SSIZE_T_CLEAN
#include "python/args.hpp"
#include "python/filters.hpp"
#include "python/index.hpp"
#include "python/catalogs.hpp"
#include "python/queries.hpp"
#include "python/results.hpp"
#include "core/ends.hpp"
#include "python/sessions.hpp"
#include "audit/python.hpp"  // module ilogs_search.audit: the audit tools
#include "python/strings.hpp"
#include "python/work.hpp"
using namespace ilogs_search;

// Methods called for every query, without the argument handling of pybind11 (about 0.2 us)
static const Index& self_of(PyObject* o) {
    return *(const Index*)((py::detail::instance*)o)->simple_value_holder[0];
}
static PyObject* fast_count(PyObject* self, PyObject* q) {
    char* p;
    Py_ssize_t n;
    if (PyBytes_AsStringAndSize(q, &p, &n))
        return nullptr;
    try {
        u64 c;
        const Index& x = self_of(self);
        // (a few looks take less time than letting other threads of Python run meanwhile)
        if (x.shards.size() != 1 || !count_at_once(*x.shards[0], (const u8*)p, (size_t)n, c)) {
            const std::string s(p, n);
            py::gil_scoped_release g;
            c = x.count_il(s);
        }
        g_disk.settle();
        return PyLong_FromUnsignedLongLong(c);
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, g_disk.why(e.what()).c_str());
        return nullptr;
    }
}
// text(string, k, count): the answer of raw() for a string alone, or None: ask query()
static PyObject* fast_text(PyObject* self, PyObject* const* a, Py_ssize_t na) {
    char* p;
    Py_ssize_t n;
    if (na != 3) {
        PyErr_SetString(PyExc_TypeError, "text(string, k, count)");
        return nullptr;
    }
    if (PyBytes_AsStringAndSize(a[0], &p, &n))
        return nullptr;
    const size_t k = PyLong_AsSize_t(a[1]);
    if (k == (size_t)-1 && PyErr_Occurred())
        return nullptr;
    const int count = PyObject_IsTrue(a[2]);
    static thread_local std::vector<u64> top;
    static thread_local std::string plan;
    long long docs;
    bool ok;
    const std::string s(p, n);
    try {
        py::gil_scoped_release g;
        ok = self_of(self).text(s, k, count, docs, top, plan);
        g_disk.settle();
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, g_disk.why(e.what()).c_str());
        return nullptr;
    }
    if (!ok)
        Py_RETURN_NONE;
    PyObject* l = PyList_New(top.size());
    if (!l)
        return nullptr;
    for (size_t i = 0; i < top.size(); i++)
        PyList_SET_ITEM(l, i, PyLong_FromUnsignedLongLong(top[i]));
    return Py_BuildValue("{s:[],s:L,s:N,s:s#,s:i}", "scores", "events", docs, "top", l, "plan", plan.data(),
                         (Py_ssize_t)plan.size(), "regex_gave_up", 0);
}
extern "C" void GOMP_critical_start(void);
extern "C" void GOMP_critical_end(void);  // the lock of `omp critical`
static void after_fork() {
    GOMP_critical_end();
    Lock::give_back_all();
}
static PyObject* fast_ask(PyObject* self, PyObject* const* a, Py_ssize_t na) {
    if (na < 18 || na > 20) {
        PyErr_SetString(PyExc_TypeError, "ask: 18 to 20 arguments");
        return nullptr;
    }
    const Index& ix = self_of(self);
    const bool hits = a[0] == Py_True;
    try {
        Args r;
        bool py = false;
        if (na == 20 && a[19] != Py_None)
            r.a.share = py::cast<Share*>(py::handle(a[19]));
        if (!read_args(ix, a + 1, r, py)) {
            if (!py)
                return nullptr;
            Py_RETURN_NONE;
        }
        size_t width = 0;
        if (a[17] != Py_None) {
            width = PyLong_AsSize_t(a[17]);
            if (PyErr_Occurred())
                return nullptr;
        }
        if (na >= 19) {
            r.a.least = PyLong_AsUnsignedLongLong(a[18]);
            if (PyErr_Occurred())
                return nullptr;
        }
        Answer x;
        std::vector<Shown> v;
        {
            py::gil_scoped_release g;
            answer(ix, r, x, hits ? &v : nullptr, width);
        }
        if (!hits)
            return marked(raw_result(ix, r.a, x), r.a);
        PyObject* o = marked(hits_result(x, v, width, r.a.rank), r.a);
        if (r.a.filt)
            ix.filters.give(r.a.key, std::move(r.a.filt));
        return o;
    } catch (py::error_already_set& e) {
        e.restore();
        return nullptr;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, g_disk.why(e.what()).c_str());
        return nullptr;
    }
}
// asks([arguments of ask, ..], threads): many queries at the same time, one thread each; the results in the same order,
// None: ask search.py
static PyObject* fast_asks(PyObject* self, PyObject* const* a, Py_ssize_t na) {
    if (na != 2 || !PyList_Check(a[0])) {
        PyErr_SetString(PyExc_TypeError, "asks(list of tuples, threads)");
        return nullptr;
    }
    const Index& ix = self_of(self);
    const size_t n = PyList_GET_SIZE(a[0]);
    const long T = PyLong_AsLong(a[1]);
    if (T == -1 && PyErr_Occurred())
        return nullptr;
    try {
        struct One {
            Args r;
            Answer x;
            std::vector<Shown> v;
            bool py = false, hits = false;
            size_t width = 0;
            std::string bad;
        };
        std::vector<One> q(n);
        for (size_t i = 0; i < n; i++) {
            PyObject* t = PyList_GET_ITEM(a[0], i);
            if (!PyTuple_Check(t) || PyTuple_GET_SIZE(t) != 18) {
                PyErr_SetString(PyExc_TypeError, "ask: 18 arguments");
                return nullptr;
            }
            PyObject* const* w = &PyTuple_GET_ITEM(t, 0);
            One& o = q[i];
            o.hits = w[0] == Py_True;
            if (w[17] != Py_None) {
                o.width = PyLong_AsSize_t(w[17]);
                if (PyErr_Occurred())
                    return nullptr;
            }
            if (!read_args(ix, w + 1, o.r, o.py) && !o.py)
                return nullptr;
        }
        {
            py::gil_scoped_release g;
            par((int)std::max(1L, T), n, [&](size_t i, int) {
                One& o = q[i];
                if (o.py)
                    return;
                o.r.a.T = 1;
                try {
                    answer(ix, o.r, o.x, o.hits ? &o.v : nullptr, o.width);
                } catch (const std::exception& e) {
                    o.bad = g_disk.why(e.what());
                    if (o.bad.empty())
                        o.bad = "error";
                }
            });
        }
        PyObject* l = PyList_New(n);
        for (size_t i = 0; l && i < n; i++) {
            One& o = q[i];
            PyObject* y = nullptr;
            if (!o.bad.empty())
                PyErr_SetString(PyExc_RuntimeError, o.bad.c_str());
            else
                y = o.py     ? Py_NewRef(Py_None)
                    : o.hits ? marked(hits_result(o.x, o.v, o.width, o.r.a.rank), o.r.a)
                             : marked(raw_result(ix, o.r.a, o.x), o.r.a);
            if (o.r.a.filt)
                ix.filters.give(o.r.a.key, std::move(o.r.a.filt));
            if (!y) {
                Py_DECREF(l);
                return nullptr;
            }
            PyList_SET_ITEM(l, i, y);
        }
        return l;
    } catch (py::error_already_set& e) {
        e.restore();
        return nullptr;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, g_disk.why(e.what()).c_str());
        return nullptr;
    }
}
static PyMethodDef FAST[] = {{"count_il", (PyCFunction)fast_count, METH_O, nullptr},
                             {"text", (PyCFunction)(void*)fast_text, METH_FASTCALL, nullptr},
                             {"ask", (PyCFunction)(void*)fast_ask, METH_FASTCALL, nullptr},
                             {"asks", (PyCFunction)(void*)fast_asks, METH_FASTCALL, nullptr}};
// functions of the module for the tests and for timing
static void bind_helpers(py::module_& m) {
    m.def("last_seconds", []() {
        return g_params.last_seconds;
    });  // engine time of the last count_many / count_batch, without conversions
    m.def("forget_pages", []() { g_disk.forget(); });  // after the files of an index were dropped from memory
    // of every file on a disk: (path, pages this process has read, those compared in the last seconds). Tests
    m.def("disk_pages", []() { return g_disk.pages(); });
    m.def("ht_count", [](const Index& x, py::bytes q) {  // a common string: count, or -1 (tests)
        std::string s = q;
        u64 c;
        return x.shards.at(0)->record_of((const u8*)s.data(), s.size(), c) != Listing::NO_RECORD ? (long long)c : -1LL;
    });
    // a string in listed.bin: (listed?, its rows or those that it can only be in, events, the newest events that are
    // stored or None); None: not a string that is looked up there. Tests
    m.def("listed", [](const Index& x, py::bytes q) -> py::object {
        const std::string b = q;
        const Shard& s = *x.shards.at(0);
        if (!s.listed || !Listing::fits((const u8*)b.data(), b.size()))
            return py::none();
        const Listing::Hit h = s.listed.find((const u8*)b.data(), b.size());
        py::object top = py::none();
        if (h.record != Listing::NO_RECORD) {
            EvRec local;
            const EvRec& r = *s.tree.at(h.record, local);
            top = py::cast(std::vector<u32>(r.top, std::find(r.top, r.top + 10, ~0u)));
        }
        return py::make_tuple(h.found, h.lo, h.hi, h.docs, top);
    });
    m.def("find_rows", [](const Index& x, py::bytes q) {
        const std::string b = q;
        return x.shards.at(0)->find((const u8*)b.data(), b.size());
    });
    // the last lookup in the anchor table: (0 none, 1 answered, 2 too many candidates; candidates). Tests
    m.def("last_lookup", []() {
        auto r = py::make_tuple(g_params.last_state, g_params.last_candidates);
        g_params.last_state = 0;
        g_params.last_candidates = 0;
        return r;
    });
    m.def(
        "set_param",
        [](const std::string& k, uint64_t v) {
            if (k == "early_delay")
                g_params.early_delay = (uint32_t)v;
            else if (k == "snip_scan")
                g_params.snip_scan = v;
            else if (k == "ht")
                g_params.tree = (uint32_t)v;
            else if (k == "an_few")
                g_params.anchor_few = (uint32_t)v;
            else if (k == "seg_threads")
                g_params.segment_threads = (uint32_t)v;
            else if (k == "ev_threads")
                g_params.event_threads = (uint32_t)v;
            else if (k == "ev_plan")
                g_params.event_plan = (uint32_t)v;
            else if (k == "q8")
                g_params.q8 = (uint32_t)v;
            else
                throw std::invalid_argument("unknown parameter " + k);
        },
        "name"_a, "value"_a);
    m.def("front", [](const std::string& p, bool typed, bool icase) -> py::object {
        std::string q = p, prog;
        if (!Front::regex(q, typed, icase, prog))
            return py::none();
        return py::make_tuple(py::bytes(q), py::bytes(prog));
    });  // for tests/test_front.py, as the next three
    m.def("forms", [](const std::string& q) -> py::object {
        Strs v;
        if (!Front::forms(q, v))
            return py::none();
        py::list l;
        for (auto& x : v)
            l.append(py::bytes(x));
        return l;
    });
    m.def("to_str", [](const py::bytes& b) {
        char* p;
        Py_ssize_t n;
        PyBytes_AsStringAndSize(b.ptr(), &p, &n);
        PyObject* o = to_str((const u8*)p, n);
        if (!o)
            throw py::error_already_set();
        return py::reinterpret_steal<py::object>(o);
    });
    m.def("meta", [](const std::string& s) -> py::object {
        Meta x;
        x.read(s.data(), s.data() + s.size());
        if (x.odd)
            return py::none();
        py::list l;
        for (int i = 0; i < x.n; i++)
            l.append(py::make_tuple(py::bytes(x.f[i].k, x.f[i].nk), py::bytes(x.f[i].v, x.f[i].nv), x.f[i].num));
        return l;
    });
}

typedef Checked<py::class_<Index, std::shared_ptr<Index>>> IndexClass;
// plain strings: their places, numbers and events
static void bind_strings(IndexClass& cls) {
    cls.def("find",
            [](const Index& x, py::bytes q) {
                std::string s = q;
                py::gil_scoped_release g;
                return x.find(s);
            })
        .def("count",
             [](const Index& x, py::bytes q) {
                 std::string s = q;
                 py::gil_scoped_release g;
                 return x.count(s);
             })
        .def("snippet", &Index::snippet)
        .def("count_fast",
             [](const Index& x, py::bytes q) {
                 std::string s = q;
                 py::gil_scoped_release g;
                 return x.count_fast(s);
             })
        .def(
            "snippets",
            [](const Index& x, py::bytes q, size_t k, u64 ctx) {
                std::string s = q;
                std::pair<u64, std::vector<std::pair<size_t, Shard::Snip>>> r;
                {
                    py::gil_scoped_release g;
                    r = x.snippets(s, k, ctx);
                }
                py::list l;
                for (auto& [i, sn] : r.second)
                    l.append(
                        py::make_tuple(x.doc_base[i] + sn.doc, py::bytes(sn.text), sn.needle_off, py::bytes(sn.meta)));
                return py::make_tuple(r.first, l);
            },
            "q"_a, "k"_a, "ctx"_a)
        .def("locate", &Index::locate, py::call_guard<SettledAlone>())
        .def(
            "count_batch",
            [](const Index& x, std::vector<std::string> qs, int threads, int G, int B) {
                py::gil_scoped_release g;
                return x.count_batch(qs, std::clamp(threads, 1, 4 * omp_get_num_procs()), std::max(1, G),
                                     std::max(1, B));
            },
            "qs"_a, "threads"_a, "G"_a = 16, "B"_a = 256)
        .def("count_many",
             [](const Index& x, std::vector<std::string> qs, int threads) {
                 py::gil_scoped_release g;
                 return x.count_many(qs, std::clamp(threads, 1, 4 * omp_get_num_procs()));
             })
        .def("count_many_il",
             [](const Index& x, std::vector<std::string> qs, int threads, int G) {
                 py::gil_scoped_release g;
                 return x.count_many_il(qs, std::clamp(threads, 1, 4 * omp_get_num_procs()), std::max(1, G));
             })
        .def("events",
             [](const Index& x, py::bytes q, u64 most, size_t k) {
                 std::string s = q;
                 py::gil_scoped_release g;
                 return x.events(s, most, k);
             })
        .def("events_any", [](const Index& x, std::vector<std::string> qs, u64 most, size_t k) {
            py::gil_scoped_release g;
            return x.events_any(qs, most, k);
        });
}

// queries with conditions, ranking by words, numbers per value
static void bind_queries(IndexClass& cls) {
    cls.def("query", &Index::query, "all"_a, "none"_a, "regex"_a, "icase"_a, "implied"_a, "filter"_a, "k"_a, "count"_a,
            "group"_a, "per"_a, "threads"_a, "rank"_a = "", "fuzzy"_a = "", "typos"_a = 0, "prog"_a = "", "least"_a = 0,
            "share"_a = nullptr)
        .def("query_events", &Index::query_events, "all"_a, "none"_a, "regex"_a, "icase"_a, "implied"_a, "filter"_a,
             "threads"_a, "fuzzy"_a = "", "typos"_a = 0, "prog"_a = "", "limit"_a = 0)
        .def("words", &Index::words, "words"_a, "weight"_a, "exact"_a, "all"_a, "none"_a, "filter"_a, "k"_a,
             "threads"_a, "idf"_a = std::vector<double>(), "floor"_a = -1., "share"_a = nullptr)
        .def("terms", &Index::terms, "events"_a, "most"_a)
        // the hits for events found in another way. scores: one for each, or none. first: the score comes right after
        // the id. text, regex, fuzzy: what a snippet shows
        .def(
            "hits",
            [](const Index& x, const std::vector<u64>& top, const py::list& scores, bool first, size_t width,
               const Strs& any, const std::string& regex, const std::string& prog, bool icase, const std::string& fuzzy,
               int typos) {
                std::vector<Shown> v;
                if (!shown(x, top, v))
                    throw std::runtime_error("no such event");
                Find f;
                f.icase = icase;
                f.any = any;
                f.regex = regex;
                f.prog = prog;
                if (!fuzzy.empty())
                    f.fz = std::make_shared<Fuzzy>(fuzzy, typos);
                {
                    py::gil_scoped_release g;
                    show(v, &f, width);
                }
                PyObject* l = list_of(v, width, first, [&](size_t j) -> PyObject* {
                    return j < scores.size() ? py::object(scores[j]).release().ptr() : nullptr;
                });
                if (!l)
                    throw py::error_already_set();
                return py::reinterpret_steal<py::object>(l);
            },
            "top"_a, "scores"_a, "first"_a = false, "width"_a = 0, "any"_a = Strs(), "regex"_a = "", "prog"_a = "",
            "icase"_a = false, "fuzzy"_a = "", "typos"_a = 1);
}

// the segment of event d
static size_t segment_with(const Index& x, u64 d) {
    const size_t i = x.segment_at(d);
    if (d - x.doc_base[i] >= x.shards[i]->h.ndocs)
        throw std::out_of_range("there is no event " + std::to_string(d));
    return i;
}
// the text and metadata of events, and the segments of an index
static void bind_text(IndexClass& cls) {
    cls.def("files", &Index::files)
        .def("text_slice", &Index::text_slice)
        .def("doc_text",
             [](const Index& x, u64 d) {
                 const size_t i = segment_with(x, d);
                 Runner r(*x.shards[i], *x.cols[i], Query());
                 Runner::Th t;
                 u64 n;
                 const u8* p = r.text(d - x.doc_base[i], n, t);
                 hint_pages(p, n);  // so that they are compared: text() leaves that to its callers
                 return py::bytes((const char*)p, n);
             })
        .def("with_segments", &Index::with, "keep"_a, "dirs"_a, "ram"_a = true, py::call_guard<SettledAlone>())
        .def("with_ranks", &Index::with_ranks, "files"_a, "ram"_a = true, py::call_guard<SettledAlone>())
        .def("with_routes", &Index::with_routes, "files"_a, "ram"_a = true, py::call_guard<SettledAlone>())
        .def("expand",
             [](const Index& x, const Strs& sets, u64 most, size_t keep) -> py::object {
                 std::set<std::string> u;
                 bool ok = true;
                 {
                     py::gil_scoped_release g;
                     for (auto* s : x.shards) {
                         Strs o;
                         if (!expand_sets(*s, sets, most, keep, o)) {
                             ok = false;
                             break;
                         }
                         u.insert(o.begin(), o.end());
                     }
                 }
                 if (!ok || u.size() > keep)
                     return py::none();
                 py::list l;
                 for (auto& y : u)
                     l.append(py::bytes(y));
                 return l;
             })
        .def("without", &Index::without, "events"_a, py::call_guard<SettledAlone>())
        // tables of numbers (python/totals.hpp); tables: (file, first segment, segments) of those in use
        .def("with_tables", &Index::with_tables, "files"_a, "ram"_a = true, py::call_guard<SettledAlone>())
        .def_property_readonly("tables",
                               [](const Index& x) {
                                   std::vector<std::tuple<std::string, size_t, u64>> v;
                                   for (auto& c : x.covered)
                                       v.push_back({c.table->path, c.from, c.table->h->nseg});
                                   return v;
                               })
        .def_property_readonly("dirs",
                               [](const Index& x) {
                                   std::vector<std::string> v;
                                   for (auto* s : x.shards)
                                       v.push_back(s->dir);
                                   return v;
                               })
        .def("ndocs",
             [](const Index& x) {
                 u64 n = 0;
                 for (auto* s : x.shards)
                     n += s->h.ndocs;
                 return n;
             })
        .def("meta_line",
             [](const Index& x, u64 d) {
                 const size_t i = segment_with(x, d);
                 const Shard& s = *x.shards[i];
                 d -= x.doc_base[i];
                 std::string m;
                 const auto [a, e] = s.meta_of(d);
                 s.meta.copy(a, e - a, m);
                 return py::bytes(m);
             })
        .def("shard_n", [](const Index& x, size_t s) { return x.shards.at(s)->h.n; })
        .def_property_readonly("n", &Index::n)
        .def_property_readonly("mean", &Index::mean)
        .def_property_readonly("scored", &Index::scored)
        .def_property_readonly("num_shards", &Index::num_shards)
        .def_property_readonly("contents", &Index::contents)
        .def_property_readonly("copy_marks", &Index::copy_marks);
}

PYBIND11_MODULE(ilogs_search, m) {
    g_disk.wanted = true;
    explain_bus_errors();
    // a forked process has none of the threads of OpenMP and would wait for them forever: they end before a fork and
    // start again with the next query. No lock is held by another thread meanwhile
    pthread_atfork(
        [] {
            Lock::hold_all();
            omp_pause_resource_all(omp_pause_hard);
            GOMP_critical_start();
        },
        after_fork, after_fork);
    bind_helpers(m);
    if (!hit_types(m.ptr()))
        throw py::error_already_set();
    // segments: how many the index has; of them [first, end) of each pair; seconds: from now; piece: of every segment
    py::class_<Share>(m, "Share")
        .def(py::init([](size_t segments, const std::vector<std::pair<u32, u32>>& mine, double seconds,
                         std::vector<u32> piece) {
                 Share x;
                 x.mine.assign(segments, 0);
                 for (auto [a, e] : mine)
                     for (; a < e; a++)
                         x.mine.at(a) = 1;
                 x.until = now() + seconds;
                 x.piece = std::move(piece);
                 return x;
             }),
             "segments"_a, "mine"_a, "seconds"_a, "piece"_a = std::vector<u32>())
        .def_readonly("left", &Share::left);
    py::class_<Index, std::shared_ptr<Index>> cls(m, "Index");
    cls.def(py::init<const std::string&, bool>(), py::call_guard<py::gil_scoped_release>());
    cls.def_static("joined", &Index::joined, "indexes"_a);
    IndexClass checked{cls};
    bind_strings(checked);
    bind_queries(checked);
    bind_text(checked);
    bind_sessions(checked);
    bind_catalogs(m);
    bind_work(m);
    ilogs_search::audit::bind(m);
    m.attr("LOST_SECONDS") = serve::Server::LOST / 1e9;
    // answers searches for this machine until the process is ended: serve.hpp, serve.py
    m.def(
        "serve",
        [](u32 me, const std::vector<std::pair<std::string, u16>>& where, std::vector<std::vector<u32>> owners,
           std::string token, int listening, int control, int threads, size_t cpus, serve::Board& board) {
            std::vector<sockaddr_in> v;
            for (auto& [host, port] : where) {
                sockaddr_in a{};
                a.sin_family = AF_INET;
                a.sin_port = htons(port);
                if (inet_pton(AF_INET, host.c_str(), &a.sin_addr) != 1)
                    throw std::invalid_argument("not an IPv4 address: " + host);
                v.push_back(a);
            }
            py::gil_scoped_release g;
            serve::Server::serve(me, v, std::move(owners), token, listening, control, threads, cpus, board);
        },
        "me"_a, "machines"_a, "owners"_a, "token"_a, "listening"_a, "control"_a, "threads"_a, "cpus"_a, "board"_a);
    for (auto& f : FAST) {
        PyObject* d = PyDescr_NewMethod((PyTypeObject*)cls.ptr(), &f);
        if (!d)
            throw py::error_already_set();
        cls.attr(f.ml_name) = py::reinterpret_steal<py::object>(d);
    }
}
