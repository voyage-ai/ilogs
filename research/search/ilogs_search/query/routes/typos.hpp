#pragma once
#include "core/switches.hpp"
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
    Variants V(s, *fz, C.typos.get());
    for (auto& x : V.pieces)
        fz->pc.push_back(Needle(x, s.h.C));
    if (V.none || q.f.d1 <= q.f.d0) {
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
    const auto docs = [&](const Rs& R, const Strs* of) {
        std::vector<u64> r, d;
        if (s.row_events && !of) {
            u64 n = 0;
            for (auto& x : R)
                n += x.second - x.first;
            if (n <= 2000) {
                std::vector<u32> v;
                s.docs_of(R.data(), R.size(), v);
                std::sort(v.begin(), v.end(), std::greater<u32>());
                d.assign(v.begin(), std::unique(v.begin(), v.end()));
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
        if (rows <= 2000)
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
    bool listed = V.run(std::min<u64>(most, V.rows <= few ? 500 + 8 * V.rows : 1000), q.T);
    if (tr)
        fprintf(stderr, "[%lu rows of pieces, left %d] ", V.rows, V.left);
    TR(listed ? "listed" : "not listed", V.W.steps);
    u64 from = q.f.d1;
    if (!listed && V.rows <= few) {
        Rs R;
        for (auto& x : V.pieces) {
            u64 lo = 0, hi = s.h.n;
            for (size_t i = x.size(); i-- > 0 && lo < hi;)
                s.bstep((u8)x[i], lo, hi);
            R.push_back({lo, hi});
        }
        q.fz = nullptr;
        const Strs of(V.pieces.begin(), V.pieces.end());
        finish(docs(R, &of), "rare pieces");
        return;
    }
    if (!listed) {
        const Runner W(s, C, q, G);
        const bool lists = newest && G && G->h;
        double b = 1e-4;  // seconds for the lists, a tenth of the time of the states so far; an event takes 50 ns or
                          // more there, so they are left out while the pieces are too rare for 10 matches
        for (u64 n = 2000;; n *= 2, b *= 2) {
            if (lists && (!most || V.rows * b * 2e7 > 10. * s.h.ndocs) && W.typos_first(o, from, most ? b : 1e9)) {
                o.plan = "pieces";
                return;
            }
            if ((listed = V.run(std::min(n, most), q.T)) || n >= most)
                break;
        }
        TR(listed ? "listed later" : "not listed", V.W.steps);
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
        if (V.hits.empty()) {
            o.top = first;
            o.docs = first.empty() ? 0 : -1;
            o.plan = plan + "no match";
            return;
        }
        for (auto& x : V.hits) {
            c.push_back(x.x);
            R.push_back({x.lo, x.hi});
        }
        const auto put = [&] {
            o.top.insert(o.top.begin(), first.begin(), first.end());
            if (!first.empty())
                o.docs = -1;
        };
        TR("strings", V.hits.size());
        if (V.total <= few) {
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
        std::vector<const EvRec*> rec;
        for (size_t i = 0; i < c.size(); i++) {
            u64 n;
            const EvRec* r = s.ht_events((const u8*)c[i].data(), c[i].size(), n);
            rec.push_back(r);
            if (!r) {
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
        if (V.total <= many) {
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
        q.all.push_back(V.pieces);
    Runner(s, C, q, G, E).run(o);
    o.plan = plan + o.plan;
    if (!first.empty()) {
        o.docs = -1;
        o.top.insert(o.top.begin(), first.begin(), first.end());
    }
}

}  // namespace ilogs_search
