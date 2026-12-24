// The filter of a query as Python passes it (["And", [f, ...]], ["Or", [f, ...]], ["Not", f], [field, op, value])
// to the filters of every segment.
#pragma once
#include "python/index.hpp"

namespace ilogs_search {

inline Filt Index::filter(size_t i, const py::handle& h) const {
    const Shard& s = *shards[i];
    const Cols& C = *cols[i];
    Filt f;
    const py::sequence q = py::reinterpret_borrow<py::sequence>(h);
    const std::string a = py::cast<std::string>(q[0]);
    if (a == "And" || a == "Or") {
        f.k = a == "And" ? Filt::AND : Filt::OR;
        for (auto x : py::reinterpret_borrow<py::sequence>(q[1]))
            f.sub.push_back(filter(i, x));
        if (f.k == Filt::AND)
            for (size_t x = 0; x < f.sub.size(); x++)
                for (size_t y = f.sub.size(); y-- > x + 1;) {
                    Filt &g = f.sub[x], &h = f.sub[y];
                    if (g.k != Filt::RANGE || h.k != Filt::RANGE || g.col != h.col)
                        continue;
                    g.lo = std::max(g.lo, h.lo);
                    g.hi = std::min(g.hi, h.hi);
                    g.est = std::min(g.est, h.est);
                    for (auto& [nm, k] : C.c)
                        if (&k == g.col)
                            g.est = std::min(g.est, C.share(nm, g.lo, g.hi));
                    f.sub.erase(f.sub.begin() + y);
                }  // from .. to: one range
        return f;
    }
    if (a == "Not") {
        f.k = Filt::NOT;
        f.sub.push_back(filter(i, q[1]));
        return f;
    }
    const std::string op = py::cast<std::string>(q[1]);
    const py::object v = q[2];
    if (op == "NotEq" || op == "NotIn") {
        f.k = Filt::NOT;
        f.sub.push_back(filter(i, py::make_tuple(a, op == "NotEq" ? "Eq" : "In", v)));
        return f;
    }
    const Col* c = nullptr;
    if (a != "bytes") {
        auto it = C.c.find(a);
        if (it == C.c.end() && elsewhere(a)) {
            f.k = Filt::RANGE;
            f.len = true;
            f.D = s.doc_start;
            f.nd = s.h.ndocs;
            f.end = s.h.n - 1;
            f.lo = 1;
            f.hi = 0;
            f.est = 0;
            return f;
        } /* added events without scores: none passes */
        if (it == C.c.end())
            throw std::runtime_error("no field " + a + (C.n ? "" : " (index without fields: run fields.py)"));
        c = &it->second;
        f.zone = &C.zone.at(a);
    }
    f.col = c;
    if (c && !c->values.empty()) {
        if (op != "Eq" && op != "In")
            throw std::runtime_error(op + " needs a number, " + a + " is a name");
        f.k = Filt::SET;
        f.lut.assign(c->values.size(), 0);
        std::vector<std::string> vs;
        if (op == "Eq")
            vs.push_back(py::cast<std::string>(v));
        else
            vs = py::cast<std::vector<std::string>>(v);
        u64 n = 0;
        bool ses = a == "session";
        if (ses) {
            f.d0 = ~0ULL;
            f.d1 = 0;
        }
        for (auto& x : vs) {
            auto it = c->code.find(x);
            if (it == c->code.end() || f.lut[it->second])
                continue;
            const u32 k = it->second;
            f.lut[k] = 1;
            f.codes.push_back(k);
            f.zmask |= 1ULL << (k & 63);
            n += c->count[k];
            if (a == "tool") {
                auto e = C.extra.find(k);
                if (e != C.extra.end())
                    f.also.insert(f.also.end(), e->second.begin(), e->second.end());
            }
            if (ses) {
                f.d0 = std::min<u64>(f.d0, C.ses[k].first);
                f.d1 = std::max<u64>(f.d1, C.ses[k].second);
            }
        }
        if (ses && f.d1 <= f.d0)
            f.d0 = f.d1 = 0;
        std::sort(f.also.begin(), f.also.end());
        f.est = (double)(n + f.also.size()) / std::max<u64>(1, C.n);
    } else {
        f.k = Filt::RANGE;
        f.len = !c;
        f.runs = C.runs.get();
        f.list = c && C.runs ? C.runs->list(*c) : nullptr;
        f.D = s.doc_start;
        f.nd = s.h.ndocs;
        f.end = s.h.n - 1;
        const long long x = op == "In" ? 0 : py::cast<long long>(v);
        if (op == "Eq")
            f.lo = f.hi = x;
        else if (op == "Lt") {
            f.hi = x - 1;
            if (x <= 0) {
                f.lo = 1;
                f.hi = 0;
            }
        } else if (op == "Lte") {
            f.hi = x;
            if (x < 0) {
                f.lo = 1;
                f.hi = 0;
            }
        } else if (op == "Gt")
            f.lo = x < 0 ? 0 : x + 1;
        else if (op == "Gte")
            f.lo = std::max(0LL, x);
        else
            throw std::runtime_error("unknown operator " + op);
        if (c) {
            u64 z = 0, nz = 0;
            for (size_t b = 0; b < f.zone->size(); b += f.zone->size() / 1024 + 1) {
                const auto& x = (*f.zone)[b];
                nz++;
                z += x.second >= f.lo && x.first <= f.hi;
            }
            f.est = std::min((double)z / std::max<u64>(1, nz), C.share(a, f.lo, f.hi));
        } else
            f.est = 0.5;
    }
    return f;
}

// the values of a field as Python strings: made once, as a query may count for 100,000 sessions. Needs the GIL
inline const std::vector<PyObject*>& Index::names(const Col& c) {
    typedef std::vector<PyObject*> V;
    if (!c.names) {
        auto v = std::make_unique<V>();
        for (auto& x : c.values) {
            PyObject* o = PyUnicode_DecodeUTF8(x.data(), (Py_ssize_t)x.size(), "replace");
            if (!o)
                throw py::error_already_set();
            PyObject_Hash(o);
            v->push_back(o);
        }
        c.names = std::shared_ptr<void>(v.release(), [](void* p) {
            if (Py_IsInitialized()) {
                const PyGILState_STATE g = PyGILState_Ensure();
                for (PyObject* o : *(V*)p)
                    Py_DECREF(o);
                PyGILState_Release(g);
            }
            delete (V*)p;
        });
    }
    return *(const V*)c.names.get();
}

// the filter on every segment, from the kept ones or compiled now (needs the GIL)
inline std::unique_ptr<std::vector<Filt>> Index::filts(const py::handle& h, const std::string& key) const {
    if (h.is_none())
        return nullptr;
    auto v = filters.take(key);
    if (v)
        return v;
    v.reset(new std::vector<Filt>());
    for (size_t i = 0; i < shards.size(); i++) {
        v->push_back(filter(i, h));
        v->back().finish(shards[i]->h.ndocs);
    }
    return v;
}

}  // namespace ilogs_search
