// Python bindings of audit/patterns.hpp, as functions of the module ilogs_search.audit. Included by audit/python.hpp.
#pragma once
#include "audit/patterns.hpp"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
namespace ilogs_search::audit {

inline std::shared_ptr<PatternView> view_of(const Index& ix) {
    auto view = PatternView::of(ix);
    if (!view)
        throw std::runtime_error(
            "a segment has no patterns.bin: ilogs_search/build/ilogs_patterns SEGMENT THREADS makes it");
    return view;
}

// a set of events from Python, or null for None (all events of the index)
inline std::shared_ptr<EventSet> set_or_all(const py::object& set) {
    return set.is_none() ? nullptr : py::cast<std::shared_ptr<EventSet>>(set);
}

inline RuleSide side_of(const PatternView& view, const py::object& ids, bool finer, int failed, bool calls) {
    RuleSide side;
    if (!ids.is_none())
        side.patterns = view.bits(py::cast<std::vector<u32>>(ids), finer);
    side.failed = failed;
    side.calls = calls;
    return side;
}

// Which events make a call or failed. Audit calls mark_calls first; else each segment stands by itself
inline const CallMarks& marks_of(const Index& ix) {
    if (const auto* const x = ix.marks_linked.made_already<CallMarks>())
        return *x;
    return ix.marks_alone.get<CallMarks>(
        [&] { return std::make_shared<CallMarks>(segments_of(ix), nullptr, nullptr); });
}

template <class T, class Get> py::array_t<T> array_from(size_t n, Get get) {
    py::array_t<T> out(n);
    T* p = out.mutable_data();
    for (size_t i = 0; i < n; i++)
        p[i] = get(i);
    return out;
}

inline void bind_patterns(Checked<py::module_>& a) {
    using namespace pybind11::literals;
    // None: a segment has no patterns.bin
    a.def("pattern_info", [](const Index& ix) -> py::object {
        const auto view = PatternView::of(ix);
        if (!view)
            return py::none();
        return py::dict("patterns"_a = view->patterns, "numbers"_a = view->numbers(), "sessions"_a = view->sessions,
                        "segments"_a = view->files.size());
    });
    // the patterns whose text holds every piece
    a.def("pattern_ids", [](const Index& ix, const std::vector<std::string>& pieces) {
        const std::vector<u32> ids = view_of(ix)->with_text(pieces);
        return array_from<u32>(ids.size(), [&](size_t i) { return ids[i]; });
    });
    // the table of some patterns: text, total (events with it or a finer one), events, level, parent, frame, first,
    // last, example. Numbers of the log: deleted events still count
    a.def("pattern_rows", [](const Index& ix, const std::vector<u32>& ids) {
        const auto view = view_of(ix);
        const PatternView& v = *view;
        py::list texts;
        for (u32 id : ids) {
            if (id >= v.numbers())
                throw std::runtime_error("no such pattern: p" + std::to_string(id));
            texts.append(text_of_view(v.text_of(id)));
        }
        const size_t n = ids.size();
        return py::dict("text"_a = texts, "total"_a = array_from<u32>(n, [&](size_t i) { return v.total[ids[i]]; }),
                        "events"_a = array_from<u32>(n, [&](size_t i) { return v.own[ids[i]]; }),
                        "level"_a = array_from<u8>(n, [&](size_t i) { return v.level[ids[i]]; }),
                        "parent"_a = array_from<u32>(n, [&](size_t i) { return v.parent[ids[i]]; }),
                        "frame"_a = array_from<u32>(n, [&](size_t i) { return v.frame[ids[i]]; }),
                        "first"_a = array_from<u64>(n, [&](size_t i) { return v.first[ids[i]]; }),
                        "last"_a = array_from<u64>(n, [&](size_t i) { return v.last[ids[i]]; }),
                        "example"_a = array_from<u64>(n, [&](size_t i) { return v.example[ids[i]]; }));
    });
    // totals of all patterns at once, for scores against the rest of the index
    a.def("pattern_totals", [](const Index& ix) {
        const auto view = view_of(ix);
        return array_from<u32>(view->patterns, [&](size_t i) { return view->total[i]; });
    });
    // the patterns of a set of events (None: all) at a level with their events there, first and last
    a.def("pattern_counts", [](const Index& ix, const py::object& set, int level, bool failed, int threads) {
        const auto view = view_of(ix);
        const auto events = set_or_all(set);
        std::vector<PatternCount> counts;
        {
            py::gil_scoped_release release;
            counts =
                view->counts(segments_of(ix), events.get(), level, failed ? &marks_of(ix).failed : nullptr, threads);
        }
        const size_t n = counts.size();
        return py::dict("id"_a = array_from<u32>(n, [&](size_t i) { return counts[i].id; }),
                        "events"_a = array_from<u32>(n, [&](size_t i) { return counts[i].events; }),
                        "first"_a = array_from<u64>(n, [&](size_t i) { return counts[i].first; }),
                        "last"_a = array_from<u64>(n, [&](size_t i) { return counts[i].last; }));
    });
    // the events of patterns (with `finer`: and of the patterns below them) in a set (None: the index), as a set
    a.def("pattern_events",
          [](const Index& ix, const std::vector<u32>& ids, bool finer, const py::object& set, int threads) {
              const auto view = view_of(ix);
              const auto events = set_or_all(set);
              py::gil_scoped_release release;
              return view->events_of(segments_of(ix), *view->bits(ids, finer), events.get(), threads);
          });
    // the pattern of some events, and whether each failed
    a.def("pattern_at", [](const Index& ix, const Ids& events) {
        const auto view = view_of(ix);
        const Segments& segments = segments_of(ix);
        const auto e = events.unchecked<1>();
        return array_from<u32>(e.shape(0), [&](size_t i) { return view->pattern_of(segments, e(i)); });
    });
    // With the calls of sessions in several segments (null: a segment has no session files), once per index; how many
    // of these sessions are not linked
    a.def("mark_calls", [](const Index& ix, const std::shared_ptr<AcrossCalls>& known) {
        py::gil_scoped_release release;
        return ix.marks_linked
            .get<CallMarks>([&] { return std::make_shared<CallMarks>(segments_of(ix), &places_of(ix), known.get()); })
            .left;
    });
    a.def("failed_at", [](const Index& ix, const Ids& events) {
        const Segments& segments = segments_of(ix);
        const std::vector<u64>& failed = marks_of(ix).failed;
        const auto e = events.unchecked<1>();
        return array_from<u8>(e.shape(0), [&](size_t i) {
            if (e(i) >= segments.size)
                throw std::runtime_error("no such event");
            return (u8)PatternView::bit(failed, e(i));
        });
    });
    // what the sessions of a set share: patterns that some lack, and patterns that at most `few` have
    a.def("pattern_shared", [](const Index& ix, const py::object& set, int level, double share, u32 few, u32 least) {
        const auto view = view_of(ix);
        const auto events = set_or_all(set);
        std::vector<SharedPattern> rows;
        u32 of = 0;
        {
            py::gil_scoped_release release;
            rows = view->shared(segments_of(ix), events.get(), level, share, few, least, of);
        }
        const size_t n = rows.size();
        return py::dict("sessions"_a = of, "id"_a = array_from<u32>(n, [&](size_t i) { return rows[i].id; }),
                        "have"_a = array_from<u32>(n, [&](size_t i) { return rows[i].have; }),
                        "events"_a = array_from<u32>(n, [&](size_t i) { return rows[i].events; }),
                        "event"_a = array_from<u64>(n, [&](size_t i) { return rows[i].event; }),
                        "lacking"_a = array_from<u8>(n, [&](size_t i) { return (u8)rows[i].lacking; }));
    });
    // kind: "no_after" (A with no B after it in its session, within `within` events, 0: to the end) or "after_failed"
    // (A although the last B before it in its session failed). A side: pattern numbers or None for any, whether finer
    // patterns count, failed (-1 any, 0 no, 1 yes), calls only. set: the events looked at, None: all.
    a.def("pattern_rule", [](const Index& ix, const std::string& kind, const py::object& a_ids, bool a_finer,
                             int a_failed, bool a_calls, const py::object& b_ids, bool b_finer, int b_failed,
                             bool b_calls, u64 within, const py::object& set, u64 limit, int threads) {
        const auto view = view_of(ix);
        if (kind != "no_after" && kind != "after_failed")
            throw std::runtime_error("rule: no_after or after_failed");
        const RuleSide side_a = side_of(*view, a_ids, a_finer, a_failed, a_calls);
        const RuleSide side_b = side_of(*view, b_ids, b_finer, b_failed, b_calls);
        const auto events = set_or_all(set);
        std::vector<RuleHit> hits;
        u64 total = 0;
        u64 sessions = 0;
        {
            py::gil_scoped_release release;
            const bool asks = kind == "after_failed" || a_failed >= 0 || b_failed >= 0 || a_calls || b_calls;
            const auto rule = kind == "no_after" ? PatternView::Rule::NO_AFTER : PatternView::Rule::AFTER_FAILED;
            hits = view->rule(segments_of(ix), rule, side_a, side_b, within, events.get(), limit, total, sessions,
                              threads, asks ? &marks_of(ix) : nullptr);
        }
        return py::dict("total"_a = total, "sessions"_a = sessions,
                        "a"_a = array_from<u64>(hits.size(), [&](size_t i) { return hits[i].a; }),
                        "b"_a = array_from<u64>(hits.size(), [&](size_t i) { return hits[i].b; }));
    });
    // the next coarser pattern of every pattern (0xFFFFFFFF: a frame)
    a.def("pattern_parents", [](const Index& ix) {
        const auto view = view_of(ix);
        return array_from<u32>(view->numbers(), [&](size_t i) { return view->parent[i]; });
    });
    // the first event of every session number of the view (NONE: it has none that is not deleted)
    a.def("pattern_sessions", [](const Index& ix) {
        const auto view = view_of(ix);
        const Segments& segments = segments_of(ix);
        std::vector<u64> first(view->sessions, NONE);
        for (size_t i = 0; i < segments.list.size(); i++) {
            const Segment& s = segments.list[i];
            for (u64 d = 0; d < s.size; d++) {
                const u32 number = view->session[i][s.session_of(d)];
                if (first[number] == NONE && s.session_of(d) && !s.deleted(d))
                    first[number] = s.base + d;
            }
        }
        return array_from<u64>(first.size(), [&](size_t i) { return first[i]; });
    });
    // The events of the index by unit: unit[session number] says to which unit a session belongs (0xFFFFFFFF: none).
    // Returns the events ordered by unit and then by number, and where each unit starts in them.
    a.def("pattern_units",
          [](const Index& ix, const py::array_t<u32, py::array::c_style | py::array::forcecast>& unit) {
              const auto view = view_of(ix);
              const Segments& segments = segments_of(ix);
              if ((u64)unit.size() != view->sessions)
                  throw std::runtime_error("pattern_units: one unit per session number");
              const u32* of = unit.data();
              u64 units = 0;
              for (u64 i = 0; i < view->sessions; i++)
                  units = of[i] == NO_PATTERN ? units : std::max<u64>(units, (u64)of[i] + 1);
              py::array_t<u64> starts(units + 1);
              u64* start = starts.mutable_data();
              std::fill(start, start + units + 1, 0);
              const auto each = [&](auto&& f) {
                  for (size_t i = 0; i < segments.list.size(); i++) {
                      const Segment& s = segments.list[i];
                      for (u64 d = 0; d < s.size; d++) {
                          const u32 code = s.session_of(d);
                          if (code && !s.deleted(d) && of[view->session[i][code]] != NO_PATTERN)
                              f(of[view->session[i][code]], s.base + d);
                      }
                  }
              };
              each([&](u32 u, u64) { start[u + 1]++; });
              for (u64 u = 0; u < units; u++)
                  start[u + 1] += start[u];
              py::array_t<u64> events(start[units]);
              u64* out = events.mutable_data();
              std::vector<u64> next(start, start + units);
              each([&](u32 u, u64 event) { out[next[u]++] = event; });
              return py::make_tuple(events, starts);
          });
    // for tests: the four patterns of one event as (texts, hashes), made as the builder makes them; names: agents
    a.def("pattern_texts", [](const py::bytes& event, const std::vector<std::string>& names) {
        Vocabulary vocabulary;
        for (const std::string& name : names)
            vocabulary.names.insert(pattern_hash(name));
        PatternOptions options;
        options.vocabulary = &vocabulary;
        PatternMaker maker(options);
        EventPatterns made;
        maker.make(std::string(event), made);
        py::list texts;
        py::list numbers;
        for (int level = 0; level < PATTERN_LEVELS; level++) {
            texts.append(py::bytes(made.text[level]));
            numbers.append(made.hash[level]);
        }
        return py::make_tuple(texts, numbers);
    });
}
}  // namespace ilogs_search::audit
