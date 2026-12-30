// Counts from the tables of groups of segments (query/totals.hpp): which segments each table covers, which queries it
// answers, and how its numbers, those of the other segments and the deleted events come together.
//
// A table answers a count, or numbers per value of a field of the classes or per day, of one string or of no string,
// under a filter on the fields of the classes or on time when the filter lets through whole days (or, together with
// other fields, all or none of the time of the table). All other queries, strings that are not in the table and
// segments without a table take the way of query().
#pragma once
#include "python/index.hpp"
#include <unordered_set>

namespace ilogs_search {

// How a query reads one table. where: the test of every class (pass), or the seconds that pass (lo, hi)
struct TableRead {
    const u8* rec = nullptr;        // the record of the string; null: the segments of the table are asked
    bool days = false;              // the numbers per day are read, else those per class
    std::unique_ptr<Passing> pass;  // null: every class passes
    u64 lo = 0, hi = ~0ULL;
    bool passes(u32 k) const { return !pass || pass->ok[k]; }
};
struct TablePlan {
    bool on = false;
    std::string text;
    std::vector<TableRead> read;                // per Index::covered
    std::vector<std::unique_ptr<Filts>> filts;  // of the segments that are asked: per covered, then rest
};

// The one string that all events of the query and no others hold ("" for all events). False: there is no such string
inline bool Index::one_string(const Ask& a, std::string& x) {
    x.clear();
    if (!a.none.empty() || !a.fuzzy.empty() || !a.rank.empty() || a.every)
        return false;
    if (a.regex) {
        static const std::vector<u64> all_bytes = [] {
            std::vector<u64> c(257);
            for (int i = 0; i < 257; i++)
                c[i] = i;
            return c;
        }();
        if (!a.all.empty() || a.prog.empty())
            return false;
        try {
            RxTree t;
            t.open(a.prog, all_bytes.data(), true);
            return Rx::plain(t, x);
        } catch (const std::exception&) {
            return false;
        }
    }
    for (auto& group : a.all) {
        const std::string* s = nullptr;  // the string of the group that all its others hold
        for (auto& y : group)
            if (!s || y.size() < s->size())
                s = &y;
        if (!s || std::any_of(group.begin(), group.end(), [&](auto& y) { return y.find(*s) == y.npos; }))
            return false;
        if (s->find(x) != s->npos)
            x = *s;
        else if (x.find(*s) == x.npos)
            return false;
    }
    if (a.icase)
        for (char c : x)
            if (isalpha((u8)c))
                return false;
    return true;
}

// The classes of a table that pass a filter; false: it depends on more than the class
inline bool Index::table_classes(const Totals& t, const py::handle& where, std::vector<u8>& ok) {
    const auto q = py::reinterpret_borrow<py::sequence>(where);
    const std::string a = py::cast<std::string>(q[0]);
    const u32 n = (u32)t.h->nclass;
    if (a == "And" || a == "Or") {
        ok.assign(n, a == "And");
        std::vector<u8> v;
        for (auto x : py::reinterpret_borrow<py::sequence>(q[1])) {
            if (!table_classes(t, x, v))
                return false;
            for (u32 c = 0; c < n; c++)
                ok[c] = a == "And" ? ok[c] & v[c] : ok[c] | v[c];
        }
        return true;
    }
    const auto opposite = [&] {
        for (auto& x : ok)
            x ^= 1;
        return true;
    };
    if (a == "Not")
        return table_classes(t, q[1], ok) && opposite();
    u64 lo = 0, hi = ~0ULL;
    if (table_times(where, lo, hi)) {
        const bool none = hi < t.h->tmin || lo > t.h->tmax || lo > hi;
        ok.assign(n, !none);
        return none || (lo <= t.h->tmin && hi >= t.h->tmax);
    }
    const std::string op = py::cast<std::string>(q[1]);
    const int f = Counts::field(a);
    if (f < 0 || (op != "Eq" && op != "NotEq" && op != "In" && op != "NotIn"))
        return false;
    std::vector<std::string> v;
    if (op == "Eq" || op == "NotEq")
        v.push_back(py::cast<std::string>(q[2]));
    else
        v = py::cast<std::vector<std::string>>(q[2]);
    std::vector<u8> in(t.names[f].size());
    for (size_t i = 0; i < in.size(); i++)
        in[i] = std::find(v.begin(), v.end(), t.names[f][i]) != v.end();
    ok.resize(n);
    for (u32 c = 0; c < n; c++) {
        ok[c] = in[t.cl[c].code[f]];
        for (u32 j = 0; f == 4 && j < t.cl[c].n; j++)
            ok[c] |= in[t.extra[t.cl[c].from + j]];
    }
    return op[0] != 'N' || opposite();
}

// A filter that only says from when to when: narrows [lo, hi]. False: it says something else
inline bool Index::table_times(const py::handle& where, u64& lo, u64& hi) {
    const auto q = py::reinterpret_borrow<py::sequence>(where);
    const std::string a = py::cast<std::string>(q[0]);
    if (a == "And") {
        for (auto x : py::reinterpret_borrow<py::sequence>(q[1]))
            if (!table_times(x, lo, hi))
                return false;
        return true;
    }
    if (a != "time")
        return false;
    const std::string op = py::cast<std::string>(q[1]);
    if (op != "Gt" && op != "Gte" && op != "Lt" && op != "Lte")
        return false;
    const long long x = py::cast<long long>(q[2]);
    if (x < 1)
        return false;
    if (op[0] == 'G')
        lo = std::max<u64>(lo, x + (op == "Gt"));
    else
        hi = std::min<u64>(hi, x - (op == "Lt"));
    return true;
}

// Makes the plan of a query over the tables; needs the GIL. False: no table helps
inline bool Index::plan_tables(const Ask& a, const py::handle& where, TablePlan& p) const {
    if (covered.empty() || !(a.count || !a.group.empty()) || !one_string(a, p.text))
        return false;
    const bool per_day = a.group == "time" && a.per % Totals::DAY == 0;
    if (!a.group.empty() && !per_day && (a.per != 1 || Counts::field(a.group) < 0))
        return false;
    for (auto& c : covered) {
        p.read.emplace_back();
        TableRead& r = p.read.back();
        const Totals& t = *c.table;
        const u8* rec = c.usable ? t.find(p.text) : nullptr;
        if (!rec)
            continue;
        r.days = per_day;
        if (!where.is_none()) {
            try {
                if (!per_day && !(r.pass = c.passing.take(a.key))) {
                    r.pass.reset(new Passing());
                    r.pass->by_class = table_classes(t, where, r.pass->ok);
                }
                if (per_day || !r.pass->by_class) {
                    c.passing.give(a.key, std::move(r.pass));
                    r.pass = nullptr;
                    if ((!a.group.empty() && !per_day) || !table_times(where, r.lo, r.hi))
                        continue;
                    // whole days: the day of an end must be all in or all out
                    const auto whole = [&](u64 x) {
                        if (x < t.h->tmin || x > t.h->tmax)
                            return true;
                        const u64 d = x / Totals::DAY;
                        if (!d)  // events without a time are at 0
                            return !t.h->early;
                        return t.day_from(d) >= r.lo && t.day_to(d) <= r.hi;
                    };
                    if (r.lo > r.hi || !whole(r.lo) || !whole(r.hi))
                        continue;
                    r.days = true;
                }
            } catch (const std::exception&) {
                return false;  // a filter that is not valid: query() says so
            }
        }
        r.rec = rec;
        p.on = true;
    }
    if (!p.on)
        return false;
    for (size_t i = 0; i <= covered.size(); i++) {
        const Index* x = i < covered.size() ? (p.read[i].rec ? nullptr : covered[i].part.get()) : rest.get();
        p.filts.push_back(x ? x->filts(where, a.key) : nullptr);
    }
    return true;
}

inline void Index::read_table(const Covered& c, const TableRead& r, const Ask& a, const std::string& text,
                              Answer& x) const {
    const Totals& t = *c.table;
    const int f = a.group.empty() || r.days ? -1 : Counts::field(a.group);
    std::vector<long long> per(f < 0 ? 0 : t.names[f].size());
    std::map<u64, long long> days;
    long long sum = 0;
    const auto on_class = [&](u32 k, long long e) {
        if (r.days || !r.passes(k))
            return;
        sum += e;
        if (f >= 0)
            per[t.cl[k].code[f]] += e;
    };
    const auto on_day = [&](u32 d, long long e) {
        if (!r.days || (d ? t.day_from(d) < r.lo || t.day_from(d) > r.hi : r.lo > 0))
            return;
        sum += e;
        if (!a.group.empty())
            days[d * Totals::DAY / a.per] += e;
    };
    const bool all = text.empty() && a.group.empty() && r.pass;  // the filter alone: the same number every time
    if (all && r.pass->events >= 0) {
        x.docs += r.pass->events;
        return;
    }
    if (a.group.empty() && !r.pass && !r.days)
        sum = (long long)Totals::events(r.rec);
    else if (r.days)
        Totals::each(r.rec, on_class, on_day);
    else
        Totals::each_class(r.rec, on_class);
    if (!c.gone.empty()) {
        const Needle w(text, c.part->shards[0]->h.C);
        Runner::Th th;
        const Query q;
        for (auto& g : c.gone) {
            if (!r.days && !r.passes(g.cls))
                continue;
            if (!text.empty()) {
                const Runner run(*c.part->shards[g.segment], *c.part->cols[g.segment], q);
                u64 n;
                const u8* p = run.text(g.event, n, th);
                if (!Runner::has(p, n, w))
                    continue;
            }
            on_class(g.cls, -1);  // one of the two does nothing
            on_day(g.day, -1);
        }
    }
    if (all)
        r.pass->events = sum;
    x.docs += sum;
    for (size_t i = 0; i < per.size(); i++)
        if (per[i])
            x.gv.push_back({t.names[f][i], (u64)per[i]});
    for (auto& [d, e] : days)
        if (e)
            x.gn[d * a.per] += (u64)e;
}

// The answer of a query with a plan over the tables
inline void Index::run_tables(Ask& a, TablePlan& p, Answer& ans) const {
    const size_t k = a.k;
    if (k) {  // the newest events do not need the numbers
        const std::string group = std::move(a.group);
        a.group.clear();
        a.count = false;
        run(a, ans);
        a.group = group;
    }
    auto filt = std::move(a.filt);
    a.k = 0;
    a.count = true;
    Answer sum;
    std::string plan = ans.plan;
    for (size_t i = 0; i <= covered.size(); i++) {
        if (i < covered.size() && p.read[i].rec) {
            read_table(covered[i], p.read[i], a, p.text, sum);
            covered[i].passing.give(a.key, std::move(p.read[i].pass));
            plan += (plan.empty() ? "" : ";") + std::string("table");
            continue;
        }
        const Index* part = i < covered.size() ? covered[i].part.get() : rest.get();
        if (!part)
            continue;
        a.filt = std::move(p.filts[i]);
        Answer x;
        part->run(a, x);
        if (a.filt)
            part->filters.give(a.key, std::move(a.filt));
        plan += (plan.empty() ? "" : ";") + x.plan;
        sum.docs += x.docs;
        for (auto& [v, n] : x.gn)
            sum.gn[v] += n;
        sum.gv.insert(sum.gv.end(), x.gv.begin(), x.gv.end());
        for (auto& [code, n] : x.one)
            if (x.col->values.empty())
                sum.gn[code * a.per] += n;
            else
                sum.gv.push_back({x.col->values[code], n});
    }
    a.k = k;
    a.filt = std::move(filt);
    ans.gn = std::move(sum.gn);
    ans.docs = sum.docs;
    ans.plan = plan;
    if (covered.size() == 1 && !rest) {  // one table: every value once
        ans.gv = std::move(sum.gv);
        return;
    }
    std::unordered_map<std::string_view, size_t> place;
    for (auto& x : sum.gv) {
        const auto [i, fresh] = place.emplace(x.first, ans.gv.size());
        if (fresh)
            ans.gv.push_back(x);
        else
            ans.gv[i->second].second += x.second;
    }
}

// ---- which segments the tables cover

// the segments `keep` of this index, without tables
inline std::shared_ptr<Index> Index::pick(const std::vector<size_t>& keep) const {
    auto o = std::make_shared<Index>(*this);
    o->tables.clear();
    o->covered.clear();
    o->rest = nullptr;
    o->pattern_view.set(nullptr);
    const auto take = [&](auto& v) {
        std::decay_t<decltype(v)> w;
        for (size_t i : keep)
            if (i < v.size())
                w.push_back(v[i]);
        v = std::move(w);
    };
    o->odd.resize(shards.size());
    o->tiny.resize(shards.size());
    take(o->odd);
    take(o->tiny);
    take(o->shards);
    take(o->own);
    take(o->dead);
    take(o->cols);
    take(o->lists);
    take(o->grams);
    take(o->sets);
    take(o->marks);
    // the bits of many segments in one file stay only if all of them do, side by side; else those segments are asked
    o->parts.clear();
    o->ranks.clear();  // counts do not need them
    for (auto& p : parts) {
        const size_t at = std::lower_bound(keep.begin(), keep.end(), p.first) - keep.begin(), m = p.end() - p.first;
        if (at + m <= keep.size() && keep[at] == p.first && keep[at + m - 1] == p.end() - 1)
            o->parts.push_back({p.bits, at});
    }
    o->doc_base.clear();
    u64 n = 0;
    for (auto* s : o->shards) {
        o->doc_base.push_back(n);
        n += s->h.ndocs;
    }
    return o;
}

// the class and day of every deleted event of the segments of a table, whose numbers still have them
inline void Index::find_gone(Covered& c) {
    const Totals& t = *c.table;
    // every count reads those that pass the filter (0.3 us each): with more, asking the segments is as fast
    const size_t most = std::max<size_t>(1000, 16 * t.h->nseg);
    size_t n = 0;
    for (auto& d : c.part->dead)
        n += d ? d->list.size() : 0;
    c.usable = n <= most;
    if (!n || !c.usable)
        return;
    std::unordered_map<std::string, u32> code[5];
    for (int f = 0; f < 5; f++)
        for (auto& x : t.names[f])
            code[f].emplace(x, (u32)code[f].size());
    std::map<std::vector<u32>, u32> id;
    for (u32 i = 0; i < t.h->nclass; i++) {
        std::vector<u32> key(t.cl[i].code, t.cl[i].code + 5);
        key.insert(key.end(), t.extra + t.cl[i].from, t.extra + t.cl[i].from + t.cl[i].n);
        id.emplace(key, i);
    }
    for (u32 i = 0; i < c.part->dead.size(); i++) {
        if (!c.part->dead[i])
            continue;
        const Dead& dead = *c.part->dead[i];
        const Cols& C = *c.part->cols[i];
        std::map<u32, std::vector<u32>> more;  // further tools, in the order of further_tools()
        const Col& tool = C.c.at("tool");
        for (auto& [k, l] : C.extra)
            for (u32 d : l)
                if (dead.has(d)) {
                    auto& v = more[d];
                    const u32 x = code[4].at(std::string(tool.values[k]));
                    if (std::find(v.begin(), v.end(), x) == v.end())
                        v.push_back(x);
                }
        for (u32 d : dead.list) {
            std::vector<u32> key;
            for (int f = 0; f < 5; f++) {
                const Col& x = C.c.at(Counts::FIELDS[f]);
                key.push_back(code[f].at(std::string(x.values[x.at(d)])));
            }
            if (const auto x = more.find(d); x != more.end())
                key.insert(key.end(), x->second.begin(), x->second.end());
            c.gone.push_back({i, d, id.at(key), (u32)(C.c.at("time").at(d) / Totals::DAY)});
        }
    }
}

// finds the segments of every table in this index
inline void Index::arrange() {
    covered.clear();
    rest = nullptr;
    std::vector<size_t> left;
    for (size_t i = 0; i < shards.size();) {
        const std::shared_ptr<Totals>* best = nullptr;
        for (auto& t : tables)
            if (t->h->nseg <= shards.size() - i && std::equal(t->seg, t->seg + t->h->nseg, marks.begin() + i) &&
                (!best || t->h->nseg > (*best)->h->nseg))
                best = &t;
        if (!best) {
            left.push_back(i++);
            continue;
        }
        Covered c;
        c.table = *best;
        c.from = i;
        std::vector<size_t> v;
        for (u64 j = 0; j < c.table->h->nseg; j++)
            v.push_back(i++);
        c.part = pick(v);
        find_gone(c);
        covered.push_back(std::move(c));
    }
    if (!covered.empty() && !left.empty())
        rest = pick(left);
}

inline std::shared_ptr<Index> Index::with_tables(const std::vector<std::string>& files, bool ram) const {
    auto o = std::make_shared<Index>(*this);
    o->tables.clear();
    for (auto& f : files) {
        o->tables.push_back(std::make_shared<Totals>());
        o->tables.back()->open(f, ram);
    }
    o->arrange();
    // segment_mark has only the lengths of the names: others, as of a log that was added again with another name after
    // a merge, can have the same. Such a table is not used, as one that has no segment here
    const auto fits = [](const Covered& c) {
        for (int f = 0; f < 5; f++) {
            const auto& all = c.table->names[f];
            const std::unordered_set<std::string_view> known(all.begin(), all.end());
            for (auto& C : c.part->cols)
                if (const auto x = C->c.find(Counts::FIELDS[f]); x != C->c.end())
                    for (const std::string_view name : x->second.values)
                        if (!known.count(name))
                            return false;
        }
        return true;
    };
    if (!std::all_of(o->covered.begin(), o->covered.end(), fits)) {
        o->tables.clear();
        o->arrange();
    }
    return o;
}

}  // namespace ilogs_search
