#pragma once
#include "core/switches.hpp"
#include "query/edits.hpp"
#include "query/runner.hpp"

namespace ilogs_search {

// Strings with typos: the strings within k edits that occur are listed (fuzzy.hpp), which leaves a search for one of
// several strings; when that takes long (short strings), the newest events that share enough 3-byte pieces are compared
// in turns with it, and when few rows hold a piece of the string, those
inline void run_typos(const Shard& s, const Cols& C, Query q, const Grams* G, const Sets* E, Out& o) {
    q.re_implies =
        false;  // the strings found here are one more clause, of which an expression next to them knows nothing
    const u64 few = switches().typo_rows, most = switches().typo_steps;  // tests: 0 steps: never list
    const Col* gc = q.group.empty() ? nullptr : &C.c.at(q.group);
    const bool all = q.count || gc, newest = !all && q.rank.empty() && q.k;
    const std::shared_ptr<Fuzzy> fz = std::make_shared<Fuzzy>(*q.fz);
    q.fz = fz;
    fz->pc.clear();
    std::vector<Variants::Hit> hits;
    u64 total = 0;  // rows of them
    const auto put_hit = [&](const std::string& x, u64 lo, u64 hi) {
        hits.push_back({x, lo, hi});
        total += hi - lo;
    };
    // Many strings, as for a run of spaces, take long to list, and new events are likely to hold one of them: the
    // newest events first, for a tenth of that time, if it is enough for q.k matches (an event takes 50 ns or more)
    u64 from = q.f.d1;
    bool found = false;
    const auto first_newest = [&](double seconds, u64 rows) {
        const double b = seconds / 10;
        if (!newest || !G || !G->h || b < cost::TYPO_NEWEST_S || rows * b * 2e7 < q.k * (double)s.h.ndocs)
            return false;
        const size_t half = fz->p.size() / 2;
        fz->pc = {Needle(fz->p.substr(0, half), s.h.C), Needle(fz->p.substr(half), s.h.C)};
        return found = Runner(s, C, q, G).typos_first(o, from, b);
    };
    const bool edited = C.typos && *C.typos && !g_on_disk && !switches().typo_way && q.f.d0 < q.f.d1 &&
                        each_edited(s, *C.typos, fz->p, fz->k, put_hit, first_newest);
    if (found) {
        o.plan = "pieces";
        return;
    }
    std::unique_ptr<Variants> way;
    if (!edited) {
        way.reset(new Variants(s, *fz, C.typos.get()));
        for (auto& x : way->pieces)
            fz->pc.push_back(Needle(x, s.h.C));
    }
    if (q.f.d1 <= q.f.d0 || (way && way->none)) {
        o.docs = 0;
        o.plan = "no match";
        return;
    }
    Runner::Th t;
    // every event that a row of R leads to (of: the strings with these rows, and the string has to be compared at each
    // place)
    const u64 many = s.row_events && !switches().typo_rows_set && q.all.empty() && q.none.empty() && !q.re
                         ? (q.rank.empty() ? 200000 : 20000)
                         : few;  // rows whose events are read, when those need no look at the text
    typedef std::vector<std::pair<u64, u64>> Rs;
    constexpr u64 SORTED = 10000;  // so many events are sorted faster than marked in a bitmap of all
    const auto docs = [&](const Rs& R, const Strs* of) {
        std::vector<u64> r, d;
        if (s.row_events && !of) {
            u64 n = 0;
            for (auto& x : R)
                n += x.second - x.first;
            if (n <= SORTED) {
                std::vector<u32> v;
                s.docs_of(R.data(), R.size(), v);
                newest_first(v);
                d.assign(v.begin(), v.end());
                return d;
            }
            const EvSet::P e = EvSet::get(s.h.ndocs);
            Sets::fill(s, R, *e, q.T);
            for (u64 z = e->zones(); z-- > 0;)
                if (e->z[z])
                    for (u64 i = z * 64 + 64; i-- > z * 64;)
                        for (u64 y = e->w[i]; y; y &= ~(1ULL << (63 - __builtin_clzll(y))))
                            d.push_back(64 * i + 63 - __builtin_clzll(y));
            return d;
        }
        for (size_t i = 0; i < R.size(); i++) {
            if (of) {
                std::vector<u64> p;
                s.places((const u8*)(*of)[i].data(), (*of)[i].size(), R[i].first, R[i].second, p, q.T);
                r.insert(r.end(), p.begin(), p.end());
            } else
                for (u64 x = R[i].first; x < R[i].second; x++)
                    r.push_back(x);
        }
        const int U = (int)std::min<size_t>(q.T, (r.size() + 511) / 512);
        std::vector<std::vector<u64>> part(std::max(U, 1));
        par(U, U, [&](size_t u, int) {
            const std::vector<u64> a(r.begin() + r.size() * u / U, r.begin() + r.size() * (u + 1) / U);
            std::string y;
            if (!of) {
                std::vector<u32> p;
                s.docs_of(a, p);
                part[u].assign(p.begin(), p.end());
                return;
            }
            for (u64 x : a) {
                const u64 d = s.doc_of(x);
                {
                    const u64 w = fz->p.size() + fz->k, b = std::max(s.doc_start[d] + 1, x > w ? x - w : 0),
                              e = std::min(d + 1 < s.h.ndocs ? s.doc_start[d + 1] : s.h.n - 1, x + w);
                    y.clear();
                    s.text.copy(b, e - b, y);
                    if (!fz->near((const u8*)y.data(), y.size()))
                        continue;
                }
                part[u].push_back(d);
            }
        });
        for (auto& x : part)
            d.insert(d.end(), x.begin(), x.end());
        std::sort(d.begin(), d.end(), std::greater<u64>());
        d.erase(std::unique(d.begin(), d.end()), d.end());
        return d;
    };
    // a count and nothing else to test: the events of the rows are counted where they are marked
    const auto counted = [&](const Rs& R, const char* plan) {
        if (!all || gc || q.k || !q.rank.empty() || !s.row_events || !q.all.empty() || !q.none.empty() || q.re ||
            q.fz || q.f.k != Filt::ALL || q.f.dead)
            return false;
        u64 rows = 0;
        for (auto& x : R)
            rows += x.second - x.first;
        if (rows <= SORTED)
            return false;
        const EvSet::P e = EvSet::get(s.h.ndocs);
        Sets::fill(s, R, *e, q.T, q.f.d0, q.f.d1);
        long long c = 0;
        for (u64 z = 0; z < e->zones(); z++)
            if (e->z[z])
                for (int i = 0; i < 64; i++)
                    c += __builtin_popcountll(e->w[z * 64 + i]);
        o.docs = c;
        o.plan = plan;
        return true;
    };
    const auto finish = [&](const std::vector<u64>& d, const char* plan) {
        const Runner W(s, C, q, G);
        long long c = 0;
        o.plan = plan;
        std::vector<std::pair<u64, u64>> best;
        for (u64 x : d)
            if (W.ok(x, -1, t)) {
                c++;
                if (!q.rank.empty()) {
                    best.push_back({C.c.at(q.rank).at(x), x});
                    continue;
                }
                if (o.top.size() < q.k)
                    o.top.push_back(x);
                if (gc)
                    o.groups[gc->at(x) / q.per]++;
                if (newest && o.top.size() >= q.k)
                    return;
            }
        o.docs = c;
        std::sort(best.rbegin(), best.rend());
        if (best.size() > q.k)
            best.resize(q.k);
        for (auto& x : best) {
            o.top.push_back(x.second);
            o.score.push_back(x.first);
        }
    };
    const bool tr = switches().trace;
    double tr0 = tr ? now() : 0;
    const auto TR = [&](const char* what, u64 x) {
        if (tr) {
            const double y = now();
            fprintf(stderr, "%s %.3f ms (%lu), ", what, (y - tr0) * 1e3, x);
            tr0 = y;
        }
    };
    bool listed = edited || way->run(std::min<u64>(most, way->rows <= few ? 500 + 8 * way->rows : 1000), q.T);
    if (tr && way)
        fprintf(stderr, "[%lu rows of pieces, left %d] ", way->rows, way->left);
    TR(listed ? "listed" : "not listed", way ? way->W.steps : 0);
    if (!listed && way->rows <= few) {
        Rs R;
        for (auto& x : way->pieces) {
            u64 lo = 0, hi = s.h.n;
            for (size_t i = x.size(); i-- > 0 && lo < hi;)
                s.bstep((u8)x[i], lo, hi);
            R.push_back({lo, hi});
        }
        q.fz = nullptr;
        const Strs of(way->pieces.begin(), way->pieces.end());
        finish(docs(R, &of), "rare pieces");
        return;
    }
    if (!listed) {
        const Runner W(s, C, q, G);
        const bool lists = newest && G && G->h;
        double b = 1e-4;  // seconds for the lists, a tenth of the time of the states so far; an event takes 50 ns or
                          // more there, so they are left out while the pieces are too rare for 10 matches
        for (u64 n = 2000;; n *= 2, b *= 2) {
            if (lists && (!most || way->rows * b * 2e7 > 10. * s.h.ndocs) && W.typos_first(o, from, most ? b : 1e9)) {
                o.plan = "pieces";
                return;
            }
            if ((listed = way->run(std::min(n, most), q.T)) || n >= most)
                break;
        }
        TR(listed ? "listed later" : "not listed", way->W.steps);
    }
    q.f.d1 = from;
    const std::vector<u64> first = o.top;
    q.k -= std::min(q.k, first.size());
    Strs c;
    Rs R, R2;
    o.top.clear();
    std::string plan = first.empty() ? "" : "pieces+";
    if (listed) {
        q.fz = nullptr;
        if (way) {
            hits.swap(way->hits);
            total = way->total;
        }
        if (hits.empty()) {
            o.top = first;
            o.docs = first.empty() ? 0 : -1;
            o.plan = plan + "no match";
            return;
        }
        for (auto& x : hits) {
            c.push_back(x.x);
            R.push_back({x.lo, x.hi});
        }
        const auto put = [&] {
            o.top.insert(o.top.begin(), first.begin(), first.end());
            if (!first.empty())
                o.docs = -1;
        };
        TR("strings", hits.size());
        if (total <= few) {
            if (counted(R, "rare")) {
                TR("counted", (u64)o.docs);
                return;
            }
            const std::vector<u64> d = docs(R, nullptr);
            TR("events", d.size());
            finish(d, "rare");
            TR("finish", 0);
            put();
            return;
        }
        // the newest 10 events are stored with every common string; those of the others are all found
        u64 hor = 0, rare = 0;
        std::vector<u64> d;
        std::vector<const EvRec*> rec(c.size(), nullptr);
        std::vector<u32> numbers(c.size(), Listing::NO_RECORD);
        std::vector<EvRec> decoded(c.size());
        s.records_of(
            c.size(), [&](size_t i) { return std::make_pair(&c[i], R[i].second - R[i].first); },
            [&](size_t i, u32 number) {
                numbers[i] = number;
                s.tree.ask_record(number);
            });
        for (size_t i = 0; i < c.size(); i++) {
            if (numbers[i] != Listing::NO_RECORD)
                rec[i] = s.tree.at(numbers[i], decoded[i]);
            if (rec[i] && rec[i] != &decoded[i]) {
                also_read(rec[i]);
                also_read((const u8*)(rec[i] + 1) - 1);
            }
            if (!rec[i]) {
                R2.push_back(R[i]);
                rare += R[i].second - R[i].first;
            }
        }
        TR("stored", rare);
        if (newest && rare <= std::max(2 * few, many)) {
            d = docs(R2, nullptr);
            TR("events", d.size());
            for (auto r : rec)
                if (r) {
                    for (int m = 0; m < 10 && r->top[m] != ~0u; m++)
                        d.push_back(r->top[m]);
                    if (r->docs > 10)
                        hor = std::max<u64>(hor, r->top[9]);
                }
            std::sort(d.begin(), d.end(), std::greater<u64>());
            d.erase(std::unique(d.begin(), d.end()), d.end());
            const Runner W(s, C, q, G);
            std::vector<u64> got;
            for (u64 x : d)
                if (x >= hor && got.size() < q.k && W.ok(x, -1, t))
                    got.push_back(x);
            q.k -= got.size();
            q.f.d1 = std::min(q.f.d1, hor);
            o.top = first;
            o.top.insert(o.top.end(), got.begin(), got.end());
            o.plan = plan + "stored";
            TR("test", got.size());
            if (!q.k || q.f.d1 <= q.f.d0)
                return;
            Out o2;
            q.all.push_back(c);
            Runner(s, C, q, G, E).run(o2);
            o.top.insert(o.top.end(), o2.top.begin(), o2.top.end());
            o.plan += "+" + o2.plan;
            return;
        }
        if (total <= many) {
            if (counted(R, "rare")) {
                TR("counted", (u64)o.docs);
                return;
            }
            const std::vector<u64> d = docs(R, nullptr);
            TR("events", d.size());
            finish(d, "rare");
            TR("finish", 0);
            put();
            return;
        }
        q.all.push_back(c);
    } else
        q.all.push_back(way->pieces);
    Runner(s, C, q, G, E).run(o);
    o.plan = plan + o.plan;
    if (!first.empty()) {
        o.docs = -1;
        o.top.insert(o.top.begin(), first.begin(), first.end());
    }
}

}  // namespace ilogs_search
