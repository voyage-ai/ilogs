// Catalogs: the bits of many segments alone (index/catalog.hpp), for the machine that receives a query and sends it to
// those that hold the segments. It opens none of them.
#pragma once
#include "python/filters.hpp"
#include "python/queries.hpp"

namespace ilogs_search {

struct Catalogs {
    std::vector<Part> parts;
    size_t segments = 0;
    Catalogs(const std::vector<std::string>& files, bool ram) {
        for (auto& f : files) {
            auto bits = std::make_shared<Catalog>();
            if (!bits->open(f, ram))
                throw std::runtime_error("no bits of segments in " + f);
            parts.push_back({bits, segments});
            segments += bits->h->segments;
        }
    }
    // The segments that a query has to ask, in the order in which to ask them: the newest first; with `rank` those with
    // the highest possible value first. And that value for each: a search for the best k can end when the k-th is
    // higher than the next one
    void route(const Ask& a, const Where& w, std::vector<u32>& left, std::vector<u64>& most) const {
        Sieved x;
        sieve(a, &w, x);
        for (size_t p = parts.size(); p-- > 0;)
            if (!x.empty())
                x.fetch(*parts[p].bits);
        std::vector<u64> may, top;
        std::vector<std::pair<u64, u32>> best;
        for (size_t p = parts.size(); p-- > 0;) {
            const Catalog& c = *parts[p].bits;
            may.assign(c.words, ~0ULL);
            if (const u64 n = c.h->segments & 63)
                may[c.h->segments >> 6] = (1ULL << n) - 1;
            for (size_t i = (c.h->segments + 63) / 64; i < c.words; i++)
                may[i] = 0;
            w.keep(c, may.data());
            if (!x.empty())
                x.keep(c, may.data());
            if (!a.rank.empty()) {
                top.assign(64 * c.words, ~0ULL);
                Where::tops(c, a.rank, top);
                w.lower(c, a.rank, may.data(), top);
            }
            for (size_t i = c.words; i-- > 0;)
                for (u64 y = may[i]; y;) {
                    const int b = 63 - __builtin_clzll(y);
                    y ^= 1ULL << b;
                    const u32 s = (u32)(parts[p].first + 64 * i + b);
                    if (a.rank.empty())
                        left.push_back(s);
                    else
                        best.push_back({top[64 * i + b], s});
                }
        }
        std::sort(best.rbegin(), best.rend());
        for (auto& y : best) {
            left.push_back(y.second);
            most.push_back(y.first);
        }
    }
};

static void bind_catalogs(py::module_& m) {
    py::class_<Catalogs>(m, "Catalogs")
        .def(py::init<const std::vector<std::string>&, bool>(), "files"_a, "ram"_a = true)
        .def_readonly("segments", &Catalogs::segments)
        // arguments as Index.query; seconds: of the search in the bits, without what Python passes and gets
        .def(
            "route",
            [](const Catalogs& x, const std::vector<Strs>& all, bool regex, bool icase, bool implied,
               const py::object& filt, const std::string& rank, const std::string& fuzzy, int typos,
               const std::string& prog) {
                Ask a;
                a.all = all;
                a.regex = regex;
                a.icase = icase;
                a.implied = implied;
                a.rank = rank;
                a.fuzzy = fuzzy;
                a.typos = typos;
                a.prog = prog;
                Where w;
                if (!filt.is_none())
                    w = where_of(filt, [&](const std::string& name) {
                        int k = 0;
                        for (auto& p : x.parts)
                            k = std::max(k, p.bits->kind(name));
                        return k;
                    });
                std::vector<u32> left;
                std::vector<u64> most;
                double t;
                {
                    py::gil_scoped_release g;
                    t = now();
                    x.route(a, w, left, most);
                    t = now() - t;
                }
                return py::make_tuple(py::array_t<u32>(left.size(), left.data()),
                                      py::array_t<u64>(most.size(), most.data()), t);
            },
            "all"_a, "regex"_a = false, "icase"_a = false, "implied"_a = false, "filter"_a = py::none(), "rank"_a = "",
            "fuzzy"_a = "", "typos"_a = 0, "prog"_a = "");
}

}  // namespace ilogs_search
