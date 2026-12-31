// The audit tools for Python: module ilogs_search.audit. Included by py.cpp behind Index, Ask and read_args, which it
// uses to run a query exactly as a search does. Every function computes without the GIL and builds Python objects at
// the end.
#pragma once
#include "audit/events.hpp"
#include "audit/group.hpp"
#include "audit/kinds.hpp"
#include "audit/near.hpp"
#include "audit/outline.hpp"
#include "audit/sessions.hpp"
#include "audit/show.hpp"
#include "audit/contrast.hpp"
#include "audit/links.hpp"
#include "audit/across.hpp"
#include "audit/patterns.hpp"
#include <optional>
#include <pybind11/numpy.h>
namespace ilogs_search::audit {
using Ids = py::array_t<u64, py::array::c_style | py::array::forcecast>;

// Made once per index: a survey asks for it some thousand times, and an index can have as many segments.
inline const Segments& segments_of(const Index& ix) {
    return ix.segments_made.get<Segments>([&] {
        auto segments = std::make_shared<Segments>();
        for (size_t i = 0; i < ix.shards.size(); i++) {
            const Shard& shard = *ix.shards[i];
            segments->list.push_back(make_segment(shard, *ix.cols[i], ix.dead[i].get(), ix.doc_base[i]));
            segments->size = ix.doc_base[i] + shard.h.ndocs;
        }
        return segments;
    });
}
inline const SessionPlaces& places_of(const Index& ix) {
    return ix.places_made.get<SessionPlaces>([&] { return ix.session_places.get<SessionPlaces>(ix.cols); });
}

// Runs the query for its newest `limit` events and their exact number (limit NONE: all of them).
// `find`: what a snippet of its events shows (as search() keeps it).
inline std::shared_ptr<EventSet> run_query(const Index& ix, Ask& ask, const Find& find, u64 limit,
                                           const std::string& via = "") {
    if (!ask.rank.empty() || !ask.group.empty())
        throw std::runtime_error("a query for the audit tools has no rank and no by");
    ask.group = via;
    u64 size = 0;
    for (const Shard* s : ix.shards)
        size += s->h.ndocs;
    ask.k = std::min(limit, size);
    ask.count = true;
    // all events: the plan of a count that keeps every event, not the plan for the newest few (Index::every)
    ask.every = via.empty() && limit >= size;
    Answer answer;
    ix.run(ask, answer);
    auto set = std::make_shared<EventSet>();
    set->ids.assign(answer.top.rbegin(), answer.top.rend());  // newest first -> ascending
    if (!std::is_sorted(set->ids.begin(), set->ids.end()))
        std::sort(set->ids.begin(), set->ids.end());
    set->total = answer.docs < 0 ? set->ids.size() : (u64)answer.docs;
    set->plan = answer.plan;
    set->gave_up = answer.gave_up;
    auto match = std::make_shared<MatchSpec>();
    match->ignore_case = find.icase;
    match->any = find.any;
    match->program = find.prog;
    match->regex = find.regex;
    match->fuzzy = find.fz;
    match->compiled = answer.re;
    match->per_segment = std::move(answer.seg);
    match->hold = std::move(answer.hold);
    if (match->regex.empty() && ask.regex)
        match->regex = ask.re;
    // Also the check of the expression: a search that needs no event to be read never compiles it, and would answer 0.
    if (!match->compiled && !match->regex.empty())
        match->compiled = std::make_shared<Regex>(match->regex, match->ignore_case);
    set->match = match;
    return set;
}

inline py::object ids_view(const std::shared_ptr<EventSet>& set) {
    py::array_t<u64> view(set->ids.size(), set->ids.data(), py::cast(set));  // shares the memory of the set
    py::detail::array_proxy(view.ptr())->flags &= ~py::detail::npy_api::NPY_ARRAY_WRITEABLE_;
    return view;
}

template <class Get> py::array_t<u64> column_of(size_t n, Get get) {
    py::array_t<u64> out(n);
    u64* p = out.mutable_data();
    for (size_t i = 0; i < n; i++)
        p[i] = get(i);
    return out;
}

inline py::object text_of_view(std::string_view v) {
    return py::reinterpret_steal<py::object>(to_str((const u8*)v.data(), v.size()));
}

inline std::vector<u64> ids_of(const Ids& array) {
    return std::vector<u64>(array.data(), array.data() + array.size());
}

inline py::dict group_result(const GroupResult& r) {
    py::dict d;
    const auto& rows = r.rows;
    d["events"] = r.events;
    d["groups"] = r.groups;
    if (r.named) {
        py::list names;
        for (const auto& n : r.names)
            names.append(text_of_view(n));
        d["keys"] = names;
    } else {
        d["keys"] = column_of(rows.size(), [&](size_t i) { return r.numbers[i]; });
    }
    d["count"] = column_of(rows.size(), [&](size_t i) { return rows[i].events; });
    d["first"] = column_of(rows.size(), [&](size_t i) { return rows[i].first; });
    d["last"] = column_of(rows.size(), [&](size_t i) { return rows[i].last; });
    d["earliest"] = column_of(rows.size(), [&](size_t i) { return rows[i].earliest.event; });
    d["earliest_time"] = column_of(rows.size(), [&](size_t i) { return rows[i].earliest.time; });
    d["latest"] = column_of(rows.size(), [&](size_t i) { return rows[i].latest.event; });
    d["latest_time"] = column_of(rows.size(), [&](size_t i) { return rows[i].latest.time; });
    d["said"] = column_of(rows.size(), [&](size_t i) { return rows[i].said.event; });
    d["said_time"] = column_of(rows.size(), [&](size_t i) { return rows[i].said.time; });
    d["said_count"] = column_of(rows.size(), [&](size_t i) { return rows[i].said_events; });
    d["seen"] = column_of(rows.size(), [&](size_t i) { return rows[i].seen.event; });
    d["seen_time"] = column_of(rows.size(), [&](size_t i) { return rows[i].seen.time; });
    d["seen_count"] = column_of(rows.size(), [&](size_t i) { return rows[i].seen_events; });
    return d;
}

inline py::dict shown_dict(const Shown& s, Show show) {
    py::dict d;
    d["event"] = s.event;
    d["time"] = s.time;
    d["bytes"] = s.bytes;
    d["at"] = s.at;
    d["error"] = s.error;
    d["session"] = text_of_view(s.session);
    d["role"] = text_of_view(s.role);
    d["tool"] = text_of_view(s.tool);
    d["source"] = text_of_view(s.source);
    if (show != Show::FIELDS)
        d["text"] = text_of_view(s.text);
    if (show == Show::SNIPPET || show == Show::LINE || show == Show::RAW)
        d["matched"] = s.matched;
    return d;
}

inline py::list counted_list(const std::vector<Counted>& v) {
    py::list l;
    for (const Counted& c : v)
        l.append(py::make_tuple(text_of_view(c.name), c.events));
    return l;
}

inline py::dict outline_result(const Outline& o) {
    py::dict d;
    d["session"] = text_of_view(o.session);
    d["source"] = text_of_view(o.source);
    d["first"] = o.first;
    d["last"] = o.last;
    d["events"] = o.all.events;
    d["errors"] = o.all.errors;
    d["bytes"] = o.all.bytes;
    d["time_from"] = o.all.time_from;
    d["time_to"] = o.all.time_to;
    d["roles"] = counted_list(o.roles);
    d["tools"] = counted_list(o.tools);
    d["error_tools"] = counted_list(o.error_tools);
    d["per_event"] = o.per_event;
    py::list lines;
    for (const OutlineLine& line : o.lines) {
        py::dict l = shown_dict(line.start, Show::GIST);
        l["first"] = line.first;
        l["last"] = line.last;
        l["events"] = line.events;
        l["errors"] = line.errors;
        l["seconds"] = line.seconds;
        l["tools"] = counted_list(line.tools);
        lines.append(l);
    }
    d["lines"] = lines;
    return d;
}

inline py::dict table_result(const ScannedSessions& t) {
    py::dict d;
    const auto& rows = t.rows;
    py::list names;
    py::list sources;
    for (const ScannedSession& r : rows) {
        names.append(text_of_view(r.name));
        sources.append(text_of_view(r.source));
    }
    d["session"] = names;
    d["source"] = sources;
    d["has_calls"] = t.has_calls;
    d["first"] = column_of(rows.size(), [&](size_t i) { return rows[i].first; });
    d["last"] = column_of(rows.size(), [&](size_t i) { return rows[i].last; });
    d["events"] = column_of(rows.size(), [&](size_t i) { return rows[i].events; });
    d["errors"] = column_of(rows.size(), [&](size_t i) { return rows[i].errors; });
    d["calls"] = column_of(rows.size(), [&](size_t i) { return rows[i].calls; });
    d["bytes"] = column_of(rows.size(), [&](size_t i) { return rows[i].bytes; });
    d["time_from"] = column_of(rows.size(), [&](size_t i) { return rows[i].time_from; });
    d["time_to"] = column_of(rows.size(), [&](size_t i) { return rows[i].time_to; });
    d["longest_repeat"] = column_of(rows.size(), [&](size_t i) { return rows[i].longest_repeat; });
    return d;
}

inline GroupOrder order_of(const std::string& name) {
    if (name == "count")
        return GroupOrder::COUNT;
    if (name == "first")
        return GroupOrder::FIRST;
    if (name == "key")
        return GroupOrder::KEY;
    throw std::runtime_error("order: count, first or key");
}

inline Show show_of(const std::string& name) {
    if (name == "fields")
        return Show::FIELDS;
    if (name == "gist")
        return Show::GIST;
    if (name == "snippet")
        return Show::SNIPPET;
    if (name == "line")
        return Show::LINE;
    if (name == "text")
        return Show::TEXT;
    if (name == "raw")
        return Show::RAW;
    throw std::runtime_error("show: fields, gist, snippet, line, text or raw");
}

// events(index, (text, any, none, regex, where, limit, count, by, step, ignore_case, threads, rank, fuzzy, typos,
// typed, prepare)): all events of a query as the arguments of Search.search() describe it; None when search.py must
// prepare it.
inline py::object events_from_arguments(const Index& ix, const py::tuple& arguments, u64 limit,
                                        const std::string& via) {
    if (arguments.size() != 16)
        throw std::runtime_error("events: 16 arguments");
    PyObject* const* v = &PyTuple_GET_ITEM(arguments.ptr(), 0);
    Args args;
    bool python = false;
    if (!read_args(ix, v, args, python)) {
        if (!python)
            throw py::error_already_set();
        return py::none();
    }
    std::shared_ptr<EventSet> set;
    {
        py::gil_scoped_release release;
        set = run_query(ix, args.a, args.find, limit, via);
    }
    if (args.a.filt)
        ix.filters.give(args.a.key, std::move(args.a.filt));
    return py::cast(set);
}

// The same for a query that search.py prepared (the arguments of Index.query, and what a snippet shows).
inline std::shared_ptr<EventSet> events_prepared(const Index& ix, const std::vector<Strs>& all, const Strs& none,
                                                 const py::object& regex, bool ignore_case, bool implied,
                                                 const py::object& filter, int threads, const std::string& fuzzy,
                                                 int typos, const std::string& program, const Strs& show_any,
                                                 u64 limit) {
    Ask ask;
    Find find;
    ask.all = all;
    ask.none = none;
    if (!regex.is_none()) {
        ask.regex = true;
        ask.re = py::cast<std::string>(regex);
        find.regex = ask.re;
        find.prog = program;
    }
    ask.icase = find.icase = ignore_case;
    ask.implied = implied;
    ask.filt = ix.filts(filter, "");
    ask.T = threads;
    ask.fuzzy = fuzzy;
    ask.typos = typos;
    ask.prog = program;
    if (!fuzzy.empty())
        find.fz = std::make_shared<Fuzzy>(fuzzy, typos);
    find.any = show_any;
    py::gil_scoped_release release;
    return run_query(ix, ask, find, limit);
}

}  // namespace ilogs_search::audit
#include "audit/pattern_bindings.hpp"  // needs the helpers above
namespace ilogs_search::audit {

inline void bind(py::module_& m) {
    Checked<py::module_> a{
        m.def_submodule("audit", "sequences, groups, outlines and rendering over the events of an index")};
    py::class_<EventSet, std::shared_ptr<EventSet>>(a.to, "Events", py::dynamic_attr(),
                                                    "The events of a query: ascending numbers, kept in C++")
        .def("__len__", [](const EventSet& s) { return s.ids.size(); })
        .def_readonly("plan", &EventSet::plan)
        .def_readonly("total", &EventSet::total)
        .def_readonly("gave_up", &EventSet::gave_up)
        .def_property_readonly("ids", [](const std::shared_ptr<EventSet>& s) { return ids_view(s); });
    a.def("events", &events_from_arguments, py::arg("index"), py::arg("arguments"), py::arg("limit"),
          py::arg("via") = "");
    a.def("events_prepared", &events_prepared);
    a.def("events_of", [](const Index& ix, const Ids& ids) {
        std::vector<u64> v = ids_of(ids);
        py::gil_scoped_release release;
        return checked_set(segments_of(ix), std::move(v));
    });
    // Some events of a set as a set of their own, which still knows what the query looked for in the text.
    a.def("some_of", [](const EventSet& set, const Ids& ids) {
        auto some = std::make_shared<EventSet>(set);
        some->ids = ids_of(ids);
        some->total = some->ids.size();
        return some;
    });
    // Events that match an expression, as a set that knows it: for several expressions, each searched on its own.
    a.def("matched_by", [](const Ids& ids, const std::string& regex, bool ignore_case, u64 gave_up) {
        auto match = std::make_shared<MatchSpec>();
        match->ignore_case = ignore_case;
        match->regex = regex;
        match->compiled = std::make_shared<Regex>(regex, ignore_case);
        auto set = std::make_shared<EventSet>();
        set->ids = ids_of(ids);
        set->total = set->ids.size();
        set->plan = "several expressions";
        set->gave_up = gave_up;
        set->match = match;
        return set;
    });
    // The events of a set that pass a filter, as a set that still knows its query.
    a.def("passing", [](const Index& ix, const EventSet& set, const py::object& where) {
        const std::unique_ptr<Filts> tests = ix.filts(where, "");
        auto some = std::make_shared<EventSet>(set);
        py::gil_scoped_release release;
        some->ids.clear();
        const Segments& segments = segments_of(ix);
        for_each_segment(segments, set.ids, [&](const Segment& s, size_t from, size_t to) {
            const Filt& filter = (*tests)[&s - segments.list.data()];
            for (size_t i = from; i < to; i++) {
                const u64 d = set.ids[i] - s.base;
                if (d >= filter.d0 && d < filter.d1 && filter.test(d))
                    some->ids.push_back(set.ids[i]);
            }
        });
        some->total = some->ids.size();
        return some;
    });
    // The first `most` events of a set for each of some values of a named field: a list per value, in their order.
    a.def("examples", [](const Index& ix, const EventSet& set, const std::string& field,
                         const std::vector<std::string>& values, size_t most) {
        std::vector<std::vector<u64>> found(values.size());
        {
            py::gil_scoped_release release;
            const Segments& segments = segments_of(ix);
            size_t open = most ? values.size() : 0;
            for_each_segment(segments, set.ids, [&](const Segment& s, size_t from, size_t to) {
                const Col* col = column(*s.cols, field.c_str());
                std::unordered_map<u32, size_t> place;  // code of a value in this segment -> its place in the list
                for (size_t v = 0; v < values.size(); v++) {
                    const u32 code = col ? code_of(col, values[v]) : values[v].empty() ? 0 : Names::NONE;
                    if (code != Names::NONE && found[v].size() < most)
                        place[code] = v;
                }
                for (size_t i = from; i < to && open && !place.empty(); i++) {
                    const auto at = place.find(col ? col->at(set.ids[i] - s.base) : 0);
                    if (at == place.end())
                        continue;
                    found[at->second].push_back(set.ids[i]);
                    if (found[at->second].size() == most) {
                        place.erase(at);
                        open--;
                    }
                }
            });
        }
        return found;
    });
    // An expression on plain text, for what a script or a tool has taken out of an event. lines(texts, width): the line
    // around the first match in each, None where there is none.
    py::class_<Regex, std::shared_ptr<Regex>>(a.to, "Expression")
        .def(py::init(
            [](const std::string& regex, bool ignore_case) { return std::make_shared<Regex>(regex, ignore_case); }))
        .def("lines", [](const Regex& regex, const std::vector<std::string>& texts, size_t width) {
            std::vector<std::optional<std::string>> out(texts.size());
            py::gil_scoped_release release;
            Regex::Th scratch(regex);
            for (size_t i = 0; i < texts.size(); i++) {
                size_t place[2];
                if (regex.test((const u8*)texts[i].data(), texts[i].size(), scratch, place))
                    out[i] = line_around(texts[i], place[0], place[1], width, false);
            }
            return out;
        });
    a.def("size", [](const Index& ix) { return segments_of(ix).size; });
    a.def("segments", [](const Index& ix) {  // (folder, first event, events) of every segment: where call.bin belongs
        py::list out;
        for (size_t i = 0; i < ix.shards.size(); i++)
            out.append(py::make_tuple(ix.shards[i]->dir, ix.doc_base[i], ix.shards[i]->h.ndocs));
        return out;
    });
    a.def("serials", [](const Index& ix) {  // of the segments: another number for each that this process opened
        return column_of(ix.cols.size(), [&](size_t i) { return ix.cols[i]->serial; });
    });
    a.def("has_calls", [](const Index& ix) {
        for (const Segment& s : segments_of(ix).list) {
            if (!s.calls)
                return false;
        }
        return true;
    });
    a.def("group", [](const Index& ix, const EventSet& set, const std::string& kind, const std::string& field, u64 step,
                      const std::string& order, size_t limit, int threads) {
        GroupKey key;
        key.kind = kind == "call" ? GroupKey::CALL : kind == "number" ? GroupKey::NUMBER : GroupKey::NAMED;
        key.field = field;
        key.step = std::max<u64>(1, step);
        GroupResult result;
        {
            py::gil_scoped_release release;
            result = group(segments_of(ix), set, key, order_of(order), limit, threads);
        }
        return group_result(result);
    });
    a.def("field_kind", [](const Index& ix, const std::string& field) -> std::string {
        for (const auto& cols : ix.cols) {
            const Col* col = column(*cols, field.c_str());
            if (col)
                return col->values.empty() ? "number" : "named";
        }
        return "";
    });
    a.def("fields", [](const Index& ix) {
        std::set<std::string> names;
        for (const auto& cols : ix.cols) {
            for (const auto& [name, col] : cols->c)
                names.insert(name);
        }
        return std::vector<std::string>(names.begin(), names.end());
    });
    a.def("stretches", [](const Index& ix, const EventSet& set, size_t limit) {
        StretchResult result;
        {
            py::gil_scoped_release release;
            result = stretches(segments_of(ix), set, limit);
        }
        py::dict d;
        d["events"] = result.events;
        d["untimed"] = result.untimed;
        d["tied"] = result.tied;
        d["stretches"] = result.stretches;
        d["sessions"] = result.sessions;
        py::list rows;
        for (const Stretch& s : result.rows)
            rows.append(py::make_tuple(text_of_view(s.session), s.events, s.from.event, s.from.time, s.to.event,
                                       s.to.time, s.tied));
        d["rows"] = rows;
        return d;
    });
    a.def("kinds", [](const Index& ix, const EventSet& set, const std::string& by, int capture, bool exact,
                      size_t exact_limit, size_t sample, size_t limit, size_t width, int threads) {
        KindOptions options;
        options.by = by == "match"     ? KindOptions::MATCH
                     : by == "capture" ? KindOptions::CAPTURE
                     : by == "line"    ? KindOptions::LINE
                                       : KindOptions::KIND;
        options.capture = capture;
        options.exact = exact;
        options.exact_limit = exact_limit;
        options.sample = sample;
        options.limit = limit;
        options.width = width;
        options.threads = threads;
        KindResult result;
        {
            py::gil_scoped_release release;
            result = kinds(segments_of(ix), set, options);
        }
        py::dict d;
        d["events"] = result.events;
        d["looked_at"] = result.looked_at;
        d["kinds"] = result.kinds;
        d["exact"] = result.exact;
        py::list rows;
        for (const KindRow& r : result.rows)
            rows.append(py::make_tuple(text_of_view(r.text), r.events, r.example));
        d["rows"] = rows;
        return d;
    });
    a.def("near", [](const Index& ix, const std::shared_ptr<EventSet>& set_a, const py::object& b,
                     const std::string& order, u64 within, u64 seconds, bool absent, int threads) {
        NearOptions options;
        if (order != "after" && order != "before" && order != "any")
            throw std::runtime_error("order: after, before or any");
        options.order = order == "before" ? NearOptions::BEFORE
                        : order == "any"  ? NearOptions::ANY
                                          : NearOptions::AFTER;
        options.within = within;
        options.seconds = seconds;
        options.absent = absent;
        options.threads = threads;
        const bool is_set = py::isinstance<EventSet>(b);
        std::unique_ptr<Filts> tests = is_set ? nullptr : ix.filts(b, "");  // b: a filter as search() takes it
        const EventSet* set_b = is_set ? b.cast<const EventSet*>() : nullptr;
        NearResult result;
        auto kept = std::make_shared<EventSet>();
        {
            py::gil_scoped_release release;
            const Segments& segments = segments_of(ix);
            const SessionPlaces& places = places_of(ix);
            result = set_b ? near_set(segments, places, *set_a, *set_b, options)
                           : near_filter(segments, places, *set_a, *tests, options);
            kept->ids = std::move(result.a);
            kept->total = kept->ids.size();
            kept->plan = set_a->plan;
            kept->match = set_a->match;
        }
        const auto& partners = result.b;
        return py::make_tuple(kept, column_of(partners.size(), [&](size_t i) { return partners[i]; }), result.of);
    });
    a.def("show", [](const Index& ix, const Ids& ids, const py::object& found_by, const std::string& show, size_t width,
                     int threads) {
        const std::vector<u64> events = ids_of(ids);
        const EventSet* set = found_by.is_none() ? nullptr : found_by.cast<const EventSet*>();
        ShowOptions options;
        options.show = show_of(show);
        options.width = width;
        options.threads = threads;
        std::vector<Shown> shown;
        {
            py::gil_scoped_release release;
            shown = show_events(segments_of(ix), events, set ? set->match.get() : nullptr, options);
        }
        py::list out;
        for (const Shown& s : shown)
            out.append(shown_dict(s, options.show));
        return out;
    });
    a.def("pick", [](const Index& ix, const EventSet& set, bool oldest, u64 per_session, size_t offset, size_t limit) {
        std::vector<u64> v;
        {
            py::gil_scoped_release release;
            v = pick(segments_of(ix), set.ids, oldest, per_session, offset, limit);
        }
        return column_of(v.size(), [&](size_t i) { return v[i]; });
    });
    a.def("neighbors", [](const Index& ix, u64 event, u64 before, u64 after) {
        const std::vector<u64> v = neighbors(segments_of(ix), places_of(ix), event, before, after);
        return column_of(v.size(), [&](size_t i) { return v[i]; });
    });
    a.def("session_ranges", [](const Index& ix, const std::string& name) {
        py::list out;  // (first event, last + 1) in every segment that has events of the session
        const Segments& segments = segments_of(ix);
        places_of(ix).each(name, [&](const SessionPlaces::At& at) {
            const Segment& s = segments.list[at.segment];
            const auto [first, end] = s.cols->ses[at.code];
            out.append(py::make_tuple(s.base + first, s.base + end));
        });
        return out;
    });
    a.def("mixed_stretches", [](const Index& ix, const std::shared_ptr<EventSet>& scope) {
        const auto v = mixed_stretches(segments_of(ix), scope ? &scope->ids : nullptr);
        return py::make_tuple(column_of(v.size(), [&](size_t i) { return v[i].first; }),
                              column_of(v.size(), [&](size_t i) { return v[i].second; }));
    });
    a.def("session_range_of", [](const Index& ix, u64 event) -> py::tuple {
        const Segments& segments = segments_of(ix);
        const Segment& s = segments.of(event);  // in all segments
        const u32 code = s.session_of(event - s.base);
        if (!code)
            return py::make_tuple(event, event + 1);
        SessionPlaces::At first{(u32)(&s - segments.list.data()), code}, last = first;
        const SessionPlaces& places = places_of(ix);
        if (const auto* const all = places.of(s.session->values[code]))
            first = all->front(), last = all->back();
        const Segment &a = segments.list[first.segment], &e = segments.list[last.segment];
        return py::make_tuple(a.base + a.cols->ses[first.code].first, e.base + e.cols->ses[last.code].second);
    });
    a.def("outline",
          [](const Index& ix, u64 first, u64 last, size_t max_lines, size_t width, int threads, const Ids& skip) {
              Outline result;
              const std::vector<u64> left_out = ids_of(skip);
              {
                  py::gil_scoped_release release;
                  const Segments& segments = segments_of(ix);
                  if (last < first || last >= segments.size)
                      throw std::runtime_error("a range of events goes from an event to a later one");
                  result = outline(segments, first, last, max_lines, width, threads, left_out);
              }
              return outline_result(result);
          });
    a.def("session_table", [](const Index& ix, int threads) {
        ScannedSessions table;
        {
            py::gil_scoped_release release;
            table = session_table(segments_of(ix), threads);
        }
        return table_result(table);
    });
    a.def("links", [](const Index& ix, u64 event) -> py::object {
        const Segments& segments = segments_of(ix);
        const Segment& s = segments.of(event);
        if (!s.calls)
            return py::none();  // no calls.bin: the caller looks for call ids in the text instead
        const Links found = links(s, event - s.base);
        py::dict d;
        py::list results;
        for (const auto& [result, failed] : found.results)
            results.append(py::make_tuple(result, failed));
        d["results"] = results;
        d["open"] = found.open;
        d["calls"] = found.calls;
        d["parent"] = found.parent;
        return d;
    });
    // The calls of sessions in several segments (across.hpp)
    py::class_<AcrossCalls, std::shared_ptr<AcrossCalls>> across(a.to, "AcrossCalls");
    across.def(py::init<>());
    Checked<decltype(across)&>{across}  // joins what is new in the index. False: a segment has no session files
        .def("update",
             [](AcrossCalls& x, const Index& ix) {
                 py::gil_scoped_release release;
                 return x.update(ix, segments_of(ix), places_of(ix));
             })
        // sessions with so many failed calls one after another, see there
        .def("failed_rows",
             [](const AcrossCalls& x, const Index& ix, const std::vector<u64>& skip, u64 least, int threads) {
                 py::gil_scoped_release release;
                 return x.failed_rows(segments_of(ix), places_of(ix), skip, least, threads);
             })
        // for those of the names that are in several segments: (places of the linked ones, {name: a number for each},
        // how many are not linked)
        .def("table",
             [](const AcrossCalls& x, const Index& ix, const std::vector<std::string>& names) {
                 const Segments& segments = segments_of(ix);
                 const SessionPlaces& places = places_of(ix);
                 std::vector<u64> at;
                 std::vector<AcrossSession::Numbers> rows;
                 u64 left = 0;
                 for (size_t i = 0; i < names.size(); i++) {
                     if (const AcrossSession* const s = x.of(segments, places, names[i])) {
                         at.push_back(i);
                         rows.push_back(s->numbers());
                     } else {
                         left += places.of(names[i]) != nullptr;
                     }
                 }
                 py::dict d;
                 using N = AcrossSession::Numbers;
                 const std::pair<const char*, u64 N::*> columns[] = {
                     {"calls", &N::calls},
                     {"failed", &N::failed},
                     {"open", &N::open},
                     {"distinct", &N::distinct},
                     {"top_same", &N::top_same},
                     {"longest_repeat", &N::longest_repeat},
                     {"repeat_event", &N::repeat_event},
                     {"failed_repeat", &N::failed_repeat},
                     {"failed_event", &N::failed_event},
                 };
                 for (const auto& [name, member] : columns)
                     d[name] = column_of(rows.size(), [&, member = member](size_t i) { return rows[i].*member; });
                 return py::make_tuple(column_of(at.size(), [&](size_t i) { return at[i]; }), d, left);
             })
        // the calls of these sessions, as Index.calls has them, with the place of the session; and which places these
        // are: those linked over their segments
        .def("calls",
             [](const AcrossCalls& x, const Index& ix, const std::vector<std::string>& names) {
                 const Segments& segments = segments_of(ix);
                 const SessionPlaces& places = places_of(ix);
                 std::vector<std::pair<const AcrossSession::Call*, u64>> out;
                 std::vector<u64> linked;
                 for (size_t i = 0; i < names.size(); i++) {
                     const AcrossSession* const s = x.of(segments, places, names[i]);
                     if (!s)
                         continue;
                     linked.push_back(i);
                     for (const auto& c : s->calls)
                         out.push_back({&c, i});
                 }
                 py::dict d;
                 d["event"] = column_of(out.size(), [&](size_t i) { return out[i].first->event; });
                 d["result"] = column_of(out.size(), [&](size_t i) { return out[i].first->result; });
                 d["failed"] = column_of(out.size(), [&](size_t i) { return (u64)out[i].first->failed; });
                 d["session"] = column_of(out.size(), [&](size_t i) { return out[i].second; });
                 return py::make_tuple(d, column_of(linked.size(), [&](size_t i) { return linked[i]; }));
             })
        // as the function links, without the parent; None: the session is in one segment, or not linked
        .def("links", [](const AcrossCalls& x, const Index& ix, const std::string& name, u64 event) -> py::object {
            const AcrossSession* const s = x.of(segments_of(ix), places_of(ix), name);
            if (!s)
                return py::none();
            py::list results, calls;
            u64 open = 0;
            auto c = std::lower_bound(s->calls.begin(), s->calls.end(), event,
                                      [](const AcrossSession::Call& a, u64 e) { return a.event < e; });
            for (; c != s->calls.end() && c->event == event; c++) {
                if (c->result == NONE)
                    open++;
                else
                    results.append(py::make_tuple(c->result, (bool)c->failed));
            }
            u64 before = NONE;
            for (const auto& other : s->calls) {
                if (other.event > event)
                    break;
                if (other.result == event && other.event != event && other.event != before)
                    calls.append(before = other.event);
            }
            py::dict d;
            d["results"] = results;
            d["open"] = open;
            d["calls"] = calls;
            return d;
        });
    a.def("by_time", [](const Index& ix, const EventSet& set, size_t offset, size_t limit) {
        std::vector<Timed>
            page;  // a page of the events in order of time: (events, is the order of each unknown, untimed)
        u64 untimed = 0;
        {
            py::gil_scoped_release release;
            page = page_in_order_of_time(segments_of(ix), set.ids, offset, limit, untimed);
        }
        return py::make_tuple(column_of(page.size(), [&](size_t i) { return page[i].event; }),
                              column_of(page.size(), [&](size_t i) { return (u64)page[i].tied; }), untimed);
    });
    a.def("times", [](const Index& ix, const Ids& events) {  // seconds since 1970 of some events, 0: the log has none
        const Segments& segments = segments_of(ix);
        return column_of((size_t)events.size(), [&](size_t i) {
            const Segment& s = segments.of(events.data()[i]);
            return s.time_of(events.data()[i] - s.base);
        });
    });
    a.def("values_at", [](const Index& ix, const std::string& field, const Ids& events) {
        const Segments& segments =
            segments_of(ix);  // the value of a named field at some events ("" where there is none)
        py::list out;
        for (ssize_t i = 0; i < events.size(); i++) {
            const Segment& s = segments.of(events.data()[i]);
            const Col* col = column(*s.cols, field.c_str());
            out.append(text_of_view(col && !col->values.empty() ? value_at(col, events.data()[i] - s.base)
                                                                : std::string_view()));
        }
        return out;
    });
    // the place of the session of every event in a list of names; -1: it is not there
    a.def("session_places", [](const Index& ix, const Ids& events, const std::vector<std::string>& names) {
        const Segments& segments = segments_of(ix);
        std::unordered_map<std::string_view, long long> of;
        for (size_t i = 0; i < names.size(); i++)
            of.emplace(names[i], (long long)i);
        std::vector<std::vector<long long>> known(segments.list.size());  // per segment and code; -2: not looked up yet
        return column_of(events.size(), [&](size_t i) {
            const size_t at = segments.index_of(events.data()[i]);
            const Segment& s = segments.list[at];
            const u32 code = s.session_of(events.data()[i] - s.base);
            if (!code)
                return (u64)-1;
            auto& v = known[at];
            if (v.empty())
                v.assign(s.session->values.size(), -2);
            if (v[code] == -2) {
                const auto x = of.find(s.session->values[code]);
                v[code] = x == of.end() ? -1 : x->second;
            }
            return (u64)v[code];
        });
    });
    a.def("contrast",
          [](const Index& ix, const EventSet& set_a, const EventSet& set_b, size_t sample, size_t limit, int threads) {
              ContrastOptions options;
              options.sample = sample;
              options.limit = limit;
              options.threads = threads;
              ContrastResult result;
              {
                  py::gil_scoped_release release;
                  result = contrast(segments_of(ix), set_a, set_b, options);
              }
              const auto terms = [](const std::vector<ContrastTerm>& v) {
                  py::list out;
                  for (const ContrastTerm& t : v)
                      out.append(py::make_tuple(text_of_view(t.text), t.in_a, t.in_b, t.score));
                  return out;
              };
              py::dict d;
              d["events_a"] = result.events_a;
              d["events_b"] = result.events_b;
              d["looked_a"] = result.looked_a;
              d["looked_b"] = result.looked_b;
              d["more_in_a"] = terms(result.more_in_a);
              d["more_in_b"] = terms(result.more_in_b);
              return d;
          });
    a.def("stored_sessions", [](const Index& ix) -> py::object {  // the table of sess.bin; None: a segment has none
        AllSessions all;
        std::vector<std::string_view> sources;
        bool whole = true;
        {
            py::gil_scoped_release release;
            for (size_t i = 0; whole && i < ix.shards.size(); i++)
                whole = all.add(*ix.cols[i], ix.doc_base[i]);
            const Segments& segments = segments_of(ix);
            for (const ilogs_search::SessionRow& r : all.rows) {
                const Segment* s = r.first == ilogs_search::SessionRow::NONE ? nullptr : &segments.of(r.first);
                sources.push_back(s ? value_at(s->source, r.first - s->base) : std::string_view());
            }
        }
        if (!whole)
            return py::none();
        py::dict d;
        py::list names;
        py::list source;
        for (size_t i = 0; i < all.rows.size(); i++) {
            names.append(text_of_view(all.names[i]));
            source.append(text_of_view(sources[i]));
        }
        d["session"] = names;
        d["source"] = source;
        for (const auto& f : ilogs_search::SessionTable::FIELDS)
            d[f.name] = column_of(all.rows.size(), [&](size_t i) { return all.rows[i].*f.member; });
        d["agents"] = column_of(all.rows.size(), [&](size_t i) { return all.rows[i].agents; });
        d["spawn_event"] = column_of(all.rows.size(), [&](size_t i) { return all.rows[i].spawn_event; });
        if (std::any_of(ix.dead.begin(), ix.dead.end(), [](const auto& dead) { return bool(dead); })) {
            const std::vector<u64> deleted = deleted_events(ix, all);  // the table itself still counts them
            d["deleted"] = column_of(deleted.size(), [&](size_t i) { return deleted[i]; });
        }
        for (size_t f = 0; f < AllSessions::WHO.size(); f++) {
            d[AllSessions::WHO[f]] = column_of(all.rows.size(), [&](size_t i) { return all.who[f][i]; });
            py::list values;
            for (const std::string& v : all.who_values[f])
                values.append(text_of_view(v));
            d[(std::string(AllSessions::WHO[f]) + "_values").c_str()] = values;
        }
        return d;
    });
    a.def("check_regex", [](const std::string& regex) {  // throws what is wrong with it; a search may answer 0 instead
        Regex compiled(regex, false);
    });
    a.def("rendered", [](const py::bytes& event) {  // for tests: one event as read() shows it
        const std::string text = event;
        return py::bytes(rendered(text));
    });
    a.def("gist", [](const py::bytes& event, size_t width) {
        const std::string text = event;
        return py::bytes(gist_of(text, width));
    });
    bind_patterns(a);
}
}  // namespace ilogs_search::audit
