// Sessions that go on in later segments: swarms add their logs all the time, so a session is often in several.
#pragma once
#include "audit/segments.hpp"
#include <algorithm>
#include <memory>
#include <unordered_map>
namespace ilogs_search::audit {
// The sessions with events in several segments, and where: (segment, code of the name there), the oldest segment first.
// Made when it is first asked for, and again when the index has other segments.
struct SessionPlaces {
    struct At {
        u32 segment, code;
    };
    std::unordered_map<std::string_view, std::vector<At>> all;
    std::unordered_map<std::string_view, At> first;  // of every session

    explicit SessionPlaces(const std::vector<std::shared_ptr<Cols>>& cols) {
        for (u32 i = 0; i < cols.size(); i++) {
            const Col* const c = column(*cols[i], "session");
            for (u32 k = 1; c && k < c->values.size(); k++) {
                if (cols[i]->ses[k].first >= cols[i]->ses[k].second)
                    continue;
                const auto [x, fresh] = first.emplace(c->values[k], At{i, k});
                if (fresh)
                    continue;
                auto& v = all[x->first];
                if (v.empty())
                    v.push_back(x->second);
                v.push_back({i, k});
            }
        }
    }
    // every place of a session, f(At)
    template <class F> void each(std::string_view name, F f) const {
        if (const auto* const v = of(name)) {
            for (const At& at : *v)
                f(at);
        } else if (const auto x = first.find(name); x != first.end()) {
            f(x->second);
        }
    }
    const std::vector<At>* of(std::string_view name) const {
        const auto x = all.find(name);
        return x == all.end() ? nullptr : &x->second;
    }
    // where the session `code` of segment i goes on in this direction (+1, -1); null: nowhere
    const At* next(const Segments& segments, size_t i, u32 code, int direction) const {
        const auto* const v = of(segments.list[i].session->values[code]);
        if (!v)
            return nullptr;
        const auto x = std::lower_bound(v->begin(), v->end(), i, [](const At& p, size_t k) { return p.segment < k; });
        if (direction > 0)
            return x + 1 < v->end() ? &x[1] : nullptr;
        return x > v->begin() ? &x[-1] : nullptr;
    }
};

// The stretches of the log as (first event, last + 1), ascending. A stretch is made of sessions that overlap inside a
// segment, one with the next: they were written at the same time, so its order tells which event came first. Between
// two stretches the order can be that of files, and tells nothing. scope (null: all events): only the sessions of these
// events make a stretch.
inline std::vector<std::pair<u64, u64>> mixed_stretches(const Segments& segments, const std::vector<u64>* scope) {
    std::vector<std::pair<u64, u64>> out;
    size_t in_scope = 0;
    for (const Segment& s : segments.list) {
        if (!s.session)
            continue;
        const auto& all = s.cols->ses;
        std::vector<bool> wanted(all.size(), !scope);
        for (; scope && in_scope < scope->size() && (*scope)[in_scope] < s.base + s.size; in_scope++)
            wanted[s.session_of((*scope)[in_scope] - s.base)] = true;
        std::vector<std::pair<u64, u64>> ranges;
        for (size_t code = 1; code < all.size(); code++)
            if (wanted[code] && all[code].first < all[code].second)
                ranges.push_back({s.base + all[code].first, s.base + all[code].second});
        std::sort(ranges.begin(), ranges.end());
        const size_t before = out.size();
        for (const auto& [first, end] : ranges) {
            if (out.size() == before || first >= out.back().second)
                out.push_back({first, end});
            else
                out.back().second = std::max(out.back().second, end);
        }
    }
    return out;
}
}  // namespace ilogs_search::audit
