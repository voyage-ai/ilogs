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
    // added events without scores: none passes, whatever the comparison
    const bool no_number = a != "bytes" && !C.c.count(a) && elsewhere(a) && !unnamed(i, a);
    if (!no_number && (op == "NotEq" || op == "NotIn")) {
        f.k = Filt::NOT;
        f.sub.push_back(filter(i, py::make_tuple(a, op == "NotEq" ? "Eq" : "In", v)));
        return f;
    }
    const Col* c = nullptr;
    if (a != "bytes") {
        auto it = C.c.find(a);
        if (unnamed(i, a)) {
            if (op != "Eq" && op != "In")
                throw std::runtime_error(op + " needs a number, " + a + " is a name");
            const Strs names = op == "Eq" ? Strs{py::cast<std::string>(v)} : py::cast<Strs>(v);
            f.k = std::count(names.begin(), names.end(), "") ? Filt::AND : Filt::OR;  // of nothing: all, or none
            f.est = f.k == Filt::AND;
            return f;
        }
        if (no_number) {
            f.k = Filt::RANGE;
            f.len = true;
            f.D = s.doc_start;
            f.nd = s.h.ndocs;
            f.end = s.h.n - 1;
            f.lo = 1;
            f.hi = 0;
            f.est = 0;
            return f;
        }
        if (it == C.c.end())
            throw std::runtime_error("no field " + a + (C.n ? "" : " (index without fields: run fields.py)"));
        c = &it->second;
        f.zone = &C.zone.at(a);
    }
    f.col = c;
    if (c && C.runs)
        if (const auto x = C.runs->far.find(c); x != C.runs->far.end())
            f.far = &x->second;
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
            const u32 k = c->values.find(x);
            if (k == Names::NONE || f.lut[k])
                continue;
            f.lut[k] = 1;
            f.codes.push_back(k);
            if (ses)
                hint(&C.ses[k]);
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
        if (c) {
            f.ask_zones();
            if (const auto x = C.some.find(a); x != C.some.end())
                hint_pages(x->second.data(), x->second.size() * sizeof(u32));
        }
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
        for (const std::string_view x : c.values) {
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

// A filter for the bits of the segments (index/catalog.hpp). kind(field): 0 no segment has it, 1 a field, 2 a
// classifier. What is not known there, or wrong (filter() says so), refuses nothing
template <class F> static Where where_of(const py::handle& h, F kind) {
    Where w;
    const py::sequence q = py::reinterpret_borrow<py::sequence>(h);
    const std::string a = py::cast<std::string>(q[0]);
    if (a == "And" || a == "Or") {
        w.k = a == "And" ? Where::AND : Where::OR;
        for (auto x : py::reinterpret_borrow<py::sequence>(q[1])) {
            Where y = where_of(x, kind);
            // from .. and to ..: only together do they name the hours or days that the segment must have
            const auto same = std::find_if(w.sub.begin(), w.sub.end(), [&](const Where& z) {
                return w.k == Where::AND && y.k == Where::TIME && z.k == y.k;
            });
            if (same == w.sub.end())
                w.sub.push_back(std::move(y));
            else {
                same->lo = std::max(same->lo, y.lo);
                same->hi = std::min(same->hi, y.hi);
            }
        }
        return w;
    }
    if (a == "Not" || !kind(a))
        return w;
    const std::string op = py::cast<std::string>(q[1]);
    const py::object v = q[2];
    w.field = a;
    // The bits of a segment without the field do not say that its events have the name "": no segment is refused then
    if (op == "Eq" && py::isinstance<py::str>(v)) {
        const std::string x = py::cast<std::string>(v);
        if (x.empty())
            return w;
        w.k = Where::VALUE;
        w.values = {Key::value(a, x)};
    } else if (op == "In") {
        const Strs names = py::cast<Strs>(v);
        if (std::count(names.begin(), names.end(), ""))
            return w;
        w.k = Where::VALUE;
        for (auto& x : names)
            w.values.push_back(Key::value(a, x));
    } else if (py::isinstance<py::int_>(v)) {
        const long long x = py::cast<long long>(v);
        if (op == "Eq" && x >= 0)
            w.lo = w.hi = x;
        else if (op == "Lt" && x > 0)
            w.hi = x - 1;
        else if (op == "Lte" && x >= 0)
            w.hi = x;
        else if (op == "Gt")
            w.lo = x < 0 ? 0 : x + 1;
        else if (op == "Gte")
            w.lo = std::max(0LL, x);
        else
            return w;
        if (a == "time" || kind(a) == 2)
            w.k = a == "time" ? Where::TIME : Where::SCORE;
    }
    return w;
}
inline Where Index::where(const py::handle& h) const {
    return where_of(h, [&](const std::string& a) {
        int k = 0;
        for (auto& p : parts)
            k = std::max(k, p.bits->kind(a));
        return k;
    });
}

// the filter on every segment, from the kept ones or compiled now (needs the GIL). The newest segment always gets it,
// so that a wrong one is reported; the others only if an event of theirs can pass
inline std::unique_ptr<Filts> Index::filts(const py::handle& h, const std::string& key, const Share* share) const {
    if (h.is_none())
        return nullptr;
    auto v = filters.take(key);
    if (!v)
        v.reset(new Filts());
    fill(*v, h, share);
    return v;
}
// compiles it for the segments of the share that have none yet
inline void Index::fill(Filts& v, const py::handle& h, const Share* share) const {
    const size_t n = shards.size();
    const bool fresh = v.made.empty();
    if (fresh) {
        v.made.assign(n, 0);
        v.resize(n);
    }
    std::vector<size_t> todo;
    for (size_t i = 0; i < n; i++)
        if (!v.made[i] && (!share || share->has(i)))
            todo.push_back(i);
    if (todo.empty())
        return;
    std::vector<bool> no(shards.size());
    if (shards.size() > 1 && !parts.empty()) {
        if (fresh)
            v.where = where(h);
        std::vector<u64> may;
        for (auto& p : parts) {
            may.assign(p.bits->words, ~0ULL);
            v.where.keep(*p.bits, may.data());
            for (size_t j = 0; j < p.bits->h->segments; j++)
                no[p.first + j] = !(may[j >> 6] >> (j & 63) & 1);
        }
    }
    for (size_t i : todo) {
        v.made[i] = 1;
        if (no[i] && i != todo.back()) {
            v[i].k = Filt::OR;  // of nothing: no event passes
            v[i].d1 = 0;
            v[i].est = 0;
            continue;
        }
        v[i] = filter(i, h);
        v[i].finish(shards[i]->h.ndocs);
    }
}

}  // namespace ilogs_search
