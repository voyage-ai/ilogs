// Python bindings of sessions.hpp, as methods of Index. Included by py.cpp after Index
#pragma once
#include <pybind11/numpy.h>
#include "python/index.hpp"

namespace ilogs_search {

template <class T> static py::array_t<T> array_of(const std::vector<T>& v) {
    return py::array_t<T>(v.size(), v.data());
}

// the segment of an event, and the event's number in it
static std::pair<size_t, u64> segment_of(const Index& x, u64 event) {
    size_t i = x.shards.size();
    while (i && x.doc_base[i - 1] > event)
        i--;
    if (!i || event - x.doc_base[i - 1] >= x.shards[i - 1]->h.ndocs)
        throw std::out_of_range("no such event");
    return {i - 1, event - x.doc_base[i - 1]};
}

static const CallTable& calls_of(const Index& x, size_t segment) {
    const SessionFiles* t = x.cols[segment]->session_files.get();
    if (!t || !t->calls)
        throw std::runtime_error("a segment has no calls.bin: python ilogs_search/builders/sessions.py SEGMENT makes it");
    return t->calls;
}

// the calls of the events first .. last - 1 as arrays; event numbers of the index, result -1: not in the log
static py::dict calls_between(const Index& x, u64 first, u64 last) {
    std::vector<u64> event, hash;
    std::vector<long long> result;
    std::vector<u8> failed;
    for (size_t i = 0; i < x.shards.size(); i++) {
        const u64 base = x.doc_base[i], n = x.shards[i]->h.ndocs;
        if (last <= base || first >= base + n || first >= last)
            continue;
        calls_of(x, i).each(std::max(first, base) - base, std::min(last - base, n), [&](const CallTable::Call& c) {
            event.push_back(base + c.event);
            hash.push_back(c.hash);
            result.push_back(c.result == NO_EVENT ? -1 : (long long)(base + c.result));
            failed.push_back(c.failed);
        });
    }
    return py::dict("event"_a = array_of(event), "hash"_a = array_of(hash), "result"_a = array_of(result),
                    "failed"_a = array_of(failed));
}

// per session how many of its events are deleted. The other numbers of the table are those of the log and still count
// them
static std::vector<u64> deleted_events(const Index& x, const AllSessions& all) {
    std::vector<u64> out(all.rows.size());
    std::unordered_map<std::string_view, size_t> place;
    for (size_t s = 0; s < x.shards.size(); s++) {
        if (!x.dead[s])
            continue;
        if (place.empty())
            for (size_t i = 0; i < all.names.size(); i++)
                place.emplace(all.names[i], i);
        const Col& session = x.cols[s]->c.at("session");
        for (u32 d : x.dead[s]->list)
            out[place.at(session.values[session.at(d)])]++;
    }
    return out;
}

static py::object sessions_table(const Index& x) {
    AllSessions all;
    for (size_t i = 0; i < x.shards.size(); i++)
        if (!all.add(*x.cols[i], x.doc_base[i]))
            return py::none();
    py::dict out;
    out["session"] = all.names;
    const size_t n = all.rows.size();
    const auto column = [&](const char* name, u64 SessionRow::* member, bool event) {
        if (!event) {
            py::array_t<u64> v(n);
            u64* to = v.mutable_data();
#pragma omp parallel for schedule(static) num_threads(n < 4096 ? 1 : 8)
            for (size_t i = 0; i < n; i++)
                to[i] = all.rows[i].*member;
            out[name] = v;
            return;
        }
        py::array_t<long long> v(n);  // SessionRow::NONE is -1 here
        long long* to = v.mutable_data();
#pragma omp parallel for schedule(static) num_threads(n < 4096 ? 1 : 8)
        for (size_t i = 0; i < n; i++)
            to[i] = (long long)(all.rows[i].*member);
        out[name] = v;
    };
    for (const auto& f : SessionTable::FIELDS)
        column(f.name, f.member, f.event);
    column("agents", &SessionRow::agents, false);
    column("spawn_event", &SessionRow::spawn_event, true);
    out["deleted"] = array_of(deleted_events(x, all));
    for (size_t f = 0; f < AllSessions::WHO.size(); f++) {
        out[AllSessions::WHO[f]] = array_of(all.who[f]);
        out[(std::string(AllSessions::WHO[f]) + "_values").c_str()] = all.who_values[f];
    }
    return out;
}

template <class C> static void bind_sessions(C& cls) {
    cls.def("call_hash",
            [](const Index& x, u64 event) {
                const auto [i, d] = segment_of(x, event);
                return calls_of(x, i).hash(d);
            })
        .def("calls", calls_between, "first"_a, "last"_a)
        .def("calls_of_result",
             [](const Index& x, u64 event) {  // the events whose calls have their result in this event
                 const auto [i, d] = segment_of(x, event);
                 std::vector<u64> out;
                 calls_of(x, i).calls_of_result(d, [&, base = x.doc_base[i]](u32 call) { out.push_back(base + call); });
                 return out;
             })
        .def("sessions_table", sessions_table)
        .def("parent",
             [](const Index& x, u64 event) -> py::object {  // the event that this one names as its parent, or None
                 const auto [i, d] = segment_of(x, event);
                 const u32 p = calls_of(x, i).parent_of(d);
                 if (p == NO_EVENT)
                     return py::none();
                 return py::int_(x.doc_base[i] + p);
             })
        .def("children",
             [](const Index& x, u64 event) {  // the events that name this one as their parent
                 const auto [i, d] = segment_of(x, event);
                 std::vector<u64> out;
                 calls_of(x, i).children_of(d, [&, base = x.doc_base[i]](u32 child) { out.push_back(base + child); });
                 return out;
             })
        // the parent an event names if that is not the event before it, else None
        .def("far_parent", [](const Index& x, u64 event) -> py::object {
            const auto [i, d] = segment_of(x, event);
            const u32 p = calls_of(x, i).far_parent(d);
            if (p == NO_EVENT)
                return py::none();
            return py::int_(x.doc_base[i] + p);
        });
}

}  // namespace ilogs_search
