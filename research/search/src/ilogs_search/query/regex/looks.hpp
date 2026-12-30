// Expressions with lookaheads as conditions on whole events (Rx::split), so that the index answers them: (?=.*A)(?=.*B)
// is "both strings", ^(?!.*A).*B is "B without A". Included at the end of query.hpp
#pragma once
#include "core/switches.hpp"
#include "index/shard.hpp"
#include "index/fields.hpp"
#include "query/ask.hpp"
#include "query/runner.hpp"
namespace ilogs_search {
struct Looks {
    const Shard& s;
    const Cols& C;
    const Query& q;
    const Grams* G;
    const Sets* E;
    int deep = 0;
    Out one(const Query& w) const {
        Out o;
        Runner(s, C, w, G, E).run(o);
        return o;
    }
    // a query with the strings `all` and without those of `none` instead of the expression, or with the expression n
    // alone (n >= 0)
    Query plain(const std::vector<Strs>& all, const Strs& none, int n) const {
        Query w = q;
        w.all.clear();
        for (int i = 0; i < (int)q.all.size(); i++)
            if (i != q.own)
                w.all.push_back(q.all[i]);
        w.all.insert(w.all.end(), all.begin(), all.end());
        w.none.insert(w.none.end(), none.begin(), none.end());
        w.own = -1;
        w.rx = nullptr;
        w.re_implies = false;
        if (n < 0) {
            w.re = nullptr;
            return w;
        }
        w.rx = std::make_shared<Rx>(*q.rx, q.rx->T, n, s.h.C);
        if (!w.rx->ok) {
            w.rx = nullptr;
            return w;
        }
        w.rx->back = w.rx->fw && !w.rx->wide(w.rx->T.root);
        w.re_implies = w.all.empty();
        if (Strs p; !w.rx->never && !w.rx->one && !w.rx->any && rx_pieces(s, w.rx->T, p)) {
            w.own = (int)w.all.size();
            w.all.push_back(p);
        }
        return w;
    }
    // two queries that have no event in common
    void both(Out& o, const Query& a, Query b) const {
        Looks{s, C, a, G, E, deep + 1}.run(o);
        if (!q.count && q.group.empty() && o.top.size() >= q.k) {
            if (!q.k)
                return;
            b.f.d0 = std::max(b.f.d0, o.top.back() + 1);
        }
        if (b.f.d0 >= b.f.d1)
            return;
        const Out r = one(b);
        o.docs = o.docs < 0 || r.docs < 0 ? -1 : o.docs + r.docs;
        for (auto& g : r.groups)
            o.groups[g.first] += g.second;
        std::vector<u64> t;
        std::merge(o.top.begin(), o.top.end(), r.top.begin(), r.top.end(), std::back_inserter(t), std::greater<u64>());
        if (t.size() > q.k)
            t.resize(q.k);
        o.top.swap(t);
        o.plan += " and " + r.plan;
    }
    void run(Out& o) const {
        if (!q.re || !q.rx || !q.rx->far || q.rx->never || q.rx->any || q.rx->one || off() || deep > 16) {
            Runner(s, C, q, G, E).run(o);
            return;
        }
        const auto x = std::make_shared<Rx>(*q.rx, q.rx->T, q.rx->T.root, s.h.C);
        auto S = x->split();
        std::vector<Strs> all;
        Strs none, v;
        int left = -1;
        bool good = S.exact;
        const Strs never{"\xff\xfe\xff"};
        Query base = q;
        base.rx = x;
        const Looks z{s, C, base, G, E, deep};
        if (good) {
            for (int n : S.no) {
                if (!x->plain_sets(x->T, n) || !x->strings(s, x->T, n, false, v)) {
                    good = false;
                    break;
                }
                none.insert(none.end(), v.begin(), v.end());
            }
            for (int n : S.yes) {
                if (!good)
                    break;
                if (x->T.is_never(n)) {
                    o.docs = 0;
                    o.plan = "no match";
                    return;
                }
                if (x->plain_sets(x->T, n) && x->strings(s, x->T, n, true, v))
                    all.push_back(v.empty() ? never : v);
                else if (left < 0)
                    left = n;
                else
                    good = false;
            }
            if (left >= 0 && all.empty() && none.empty() && x->T.looks(left) >= x->T.looks(x->T.root))
                good = false;  // nothing gained
            if (good) {
                Query w = z.plain(all, none, left);
                if (left < 0 || w.rx) {
                    if (w.rx && w.rx->any)
                        w = z.plain(all, none, -1);
                    Looks{s, C, w, G, E, deep + 1}.run(o);
                    return;
                }
            }
        }
        // more strings that must be there
        Query w = q;
        for (auto& m : {S.must, S.exact ? S.yes : std::vector<int>()})
            for (int n : m) {
                Rx p(*x, x->T, n, s.h.C);
                if (p.never || p.any || p.one || !rx_pieces(s, p.T, v) || v.empty() ||
                    std::find(w.all.begin(), w.all.end(), v) != w.all.end())
                    continue;
                w.all.push_back(v);
                w.re_implies = false;
            }
        if (q.rank.empty()) {
            Rx y(*x, x->T, x->T.root, s.h.C);
            Strs no;
            const int n = y.without(s, no);
            if (n >= 0) {
                const bool str = y.plain_sets(y.T, n) && y.strings(s, y.T, n, true, v);
                base.rx = std::make_shared<Rx>(std::move(y));
                Query a = str ? z.plain({v.empty() ? never : v}, no, -1) : z.plain({}, no, n);
                if (a.rx || str) {
                    if (a.rx && a.rx->any)
                        a = z.plain({}, no, -1);
                    if (no.empty()) {
                        Looks{s, C, a, G, E, deep + 1}.run(o);
                        return;
                    }
                    w.all.push_back(no);
                    w.re_implies = false;
                    both(o, a, w);
                    return;
                }
            }
        }
        Runner(s, C, w, G, E).run(o);
    }
    static bool off() {
        const bool v = switches().rx == 5;
        return v;
    }  // tests: the automaton alone
};
}  // namespace ilogs_search
