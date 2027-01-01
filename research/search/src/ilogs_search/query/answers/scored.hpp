// Runner, the events with the highest score of a classifier or number field first.
#pragma once
#include "core/costs.hpp"
#include "core/switches.hpp"
#include "query/runner.hpp"
#include "query/routes/lists.hpp"
#include "query/answers/counts.hpp"

namespace ilogs_search {

template <class V> inline void Runner::add_group(V& g, u64 d, const Col& c) const {
    const u64 x = c.at(d) / q.per;
    if (x < g.size())
        g[x]++;
}

// how many of these events, the highest value first, reach q.least
inline u64 Runner::useful(const Col& c, const u32* events, u64 count) const {
    if (!q.least)
        return count;
    return std::partition_point(events, events + count, [&](u32 d) { return c.at(d) >= q.least; }) - events;
}

inline bool Runner::scored(Out& o, const Col& c, double most, BestAt* at) const {
    BestAt once;
    if (!at)
        at = &once;
    at->over = true;  // unless the time is used up
    const BestOf* x = C.tops ? C.tops->find(q.rank) : nullptr;
    if (!x)
        return false;
    std::unique_ptr<Gate> fine;
    const Grams& B = C.tops->g;
    const u32* ev = C.best.at(q.rank).data();
    const u64 listed = x->o1 - x->o0, last = useful(c, ev, listed);  // events from `last` on are below q.least
    const bool whole = listed == n || last < listed;                 // no event of use is missing in the list
    const bool any = q.f.k == Filt::ALL && !q.f.dead && !q.f.d0 && q.f.d1 >= n;
    o.plan = "best lists";
    if (q.all.empty() && q.none.empty() && !q.re && !q.fz) {
        std::vector<const Col*> use;
        if (!any)
            fields(q.f, use);
        for (u64 i = 0; i < last && o.top.size() < q.k; i++) {
            const u64 d = ev[i];
            if (i + 32 < last)
                for (const Col* y : use)
                    hint(y->p + (u64)ev[i + 32] * y->w);
            if (any || (d >= q.f.d0 && d < q.f.d1 && q.f.test(d))) {
                o.top.push_back(d);
                o.score.push_back(c.at(d));
            }
        }
        return o.top.size() >= q.k || whole;
    }
    if (!at->gate) {
        at->gate.reset(new Gate(lists(&B)));
        at->zone = x->z0;
        Gate& g = *at->gate;
        if (q.fz)
            g.fuzzy(*q.fz);
        if (!g.on || g.rx.never || (q.fz && !g.fz))
            return false;
        for (auto& y : g.all)
            if (y.v.empty())
                return false;
    }
    Gate& g = *at->gate;
    std::vector<u64>&top = at->found.top, &score = at->found.score;
    const double end = now() + most;
    std::vector<Cand> v;
    for (u64& z = at->zone; z < x->z1 && B.first[z] - x->o0 < last && top.size() < q.k; z++, at->read = 0) {
        if (now() > end) {
            at->over = false;
            return false;
        }
        g.rank_width = B.h->magic == GR_RANKED ? ranked_part(B.first[z] - x->o0, B.h->part) : 0;
        Gate::Map m;
        const u64* S = B.starts + z * GW;
        memcpy(m.data(), S, sizeof m);
        if (!g.zone(z, m.data()))
            continue;
        v.clear();
        u64 a = B.first[z] - x->o0;
        if (C.tops->slot && B.first[z] - x->o0 >= GR_FINE_RANKS) {
            const u64 end = std::min<u64>(B.first[z + 1] - x->o0, last);
            const u16* const slots = C.tops->slot + x->o0;
            const auto ones = _mm512_set1_epi32(1), low = _mm512_set1_epi32(31);
            for (; a < end; a += 16) {
                const __mmask16 valid = (1u << std::min<u64>(16, end - a)) - 1;
                const auto positions = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(valid, slots + a));
                const auto bit = _mm512_sllv_epi32(ones, _mm512_and_si512(positions, low));
                const auto words = _mm512_i32gather_epi32(_mm512_srli_epi32(positions, 5), m.data(), 4);
                for (u32 mask = valid & _mm512_test_epi32_mask(bit, words); mask; mask &= mask - 1) {
                    const u64 y = a + __builtin_ctz(mask), d = ev[y];
                    if (any || (d >= q.f.d0 && d < q.f.d1 && q.f.test(d)))
                        v.push_back({d, slots[y]});
                }
            }
        } else
            for (u32 w = 0; w < GW; w++) {
                for (u64 y = m[w]; y; y &= y - 1) {
                    const int i = __builtin_ctzll(y);
                    const u64 y0 = a + __builtin_popcountll(S[w] & ((1ULL << i) - 1));
                    if (y0 >= last)
                        break;
                    const u64 d = ev[y0];
                    if (any || (d >= q.f.d0 && d < q.f.d1 && q.f.test(d)))
                        v.push_back({d, (u32)(64 * w + i)});
                }
                a += __builtin_popcountll(S[w]);
            }
        v.erase(v.begin(), v.begin() + at->read);
        const auto take = [&](u64 d) {
            top.push_back(d);
            score.push_back(c.at(d));
            return top.size() < q.k;
        };
        if (at == &once) {
            // A coarse zone can take longer to verify than the alternative
            // row plan. Honour that budget while checking the candidates.
            // Only a private, single-pass BestAt may be discarded here.
            const bool bounded = !switches().plan_forced && !q.re && !q.fz && drv == 0 && c.w == 1 && q.k <= 64 &&
                                 q.all.size() == 1 && q.none.empty() && q.f.k == Filt::ALL && !q.f.dead;
            // Check long candidates of a coarse rank zone against the finer
            // text index. Its postings localize a match to a small part.
            if (G && G->h && !v.empty() && !q.re && !q.fz && q.all.size() == 1 && q.all.front().size() == 1 &&
                q.none.empty() && q.all.front().front().size() >= 6 && g.rank_width >= 32768) {
                for (size_t i = 0; i < v.size(); ++i) {
                    if (i + 16 < v.size())
                        hint(s.doc_start + v[i + 16].d);
                    if (bounded && i % 8 == 7 && now() > end) {
                        at->over = false;
                        return false;
                    }
                    const auto d = v[i].d;
                    const u64 length = (d + 1 < n ? s.doc_start[d + 1] : s.h.n) - s.doc_start[d];
                    bool yes;
                    if (length >= 32768) {
                        if (!fine)
                            fine.reset(new Gate(lists(G)));
                        const u64 z2 = G->zone_of(d);
                        const u32 u = Gate::start(G->starts + z2 * GW, d - G->first[z2]);
                        yes = fine->on ? fine->event(z2, u) && gate_ok(*fine, {d, u}, -1, false, at->t)
                                       : gate_ok(g, v[i], -1, false, at->t);
                    } else
                        yes = gate_ok(g, v[i], -1, false, at->t);
                    if (yes && !take(d))
                        break;
                }
                continue;
            }
            const size_t used = check(g, v, -1, false, at->t, bounded ? end : 1e300, take);
            if (used < v.size() && top.size() < q.k) {
                at->over = false;
                return false;
            }
            continue;
        }
        // a few at a time: an event that is too long for this turn waits for a later one
        for (std::vector<Cand> part; !v.empty() && top.size() < q.k; v.erase(v.begin(), v.begin() + part.size())) {
            part.clear();
            for (size_t i = 0;
                 i < std::min<size_t>(v.size(), 16) &&
                 ((v[i].d + 1 < n ? s.doc_start[v[i].d + 1] : s.h.n) - s.doc_start[v[i].d]) * 1e-9 < 4 * most;
                 i++)
                part.push_back(v[i]);
            const size_t k = part.empty() ? 0 : check(g, part, -1, false, at->t, end, take);
            if (top.size() < q.k && (part.empty() || k < part.size())) {
                at->read += k;
                at->over = false;
                return false;
            }
            at->read += k;
        }
    }
    o.top = top;
    o.score = score;
    return top.size() >= q.k || whole;
}

// the events that meet the filter: from those in the order of a field, or by zones of 4096. false: more than `most`
// zones may have some
inline bool Runner::filtered(std::vector<u32>& v, u64 most) const {
    v.clear();
    const Filt* r = nullptr;
    if (q.f.k == Filt::RANGE)
        r = &q.f;
    if (q.f.k == Filt::AND)
        for (auto& x : q.f.sub)
            if (x.k == Filt::RANGE && !x.len && (!r || x.est < r->est))
                r = &x;
    if (r && !r->len && r->est < 0.02)
        for (auto& [nm, y] : C.by)
            if (r->col == &C.c.at(nm)) {
                const Col& c = *r->col;
                const auto a = std::partition_point(y.begin(), y.end(), [&](u32 d) { return c.at(d) < r->lo; }),
                           b = r->lo > r->hi
                                   ? a
                                   : std::partition_point(a, y.end(), [&](u32 d) { return c.at(d) <= r->hi; });
                const bool only = r == &q.f && !q.f.dead;
                std::vector<const Col*> use;
                if (!only)
                    fields(q.f, use);
                for (auto i = a; i < b; i++) {
                    if (i + 32 < b)
                        for (const Col* x : use)
                            hint(x->p + (u64)i[32] * x->w);
                    if (*i >= q.f.d0 && *i < q.f.d1 && (only || q.f.test(*i)))
                        v.push_back(*i);
                }
                return true;
            }
    std::vector<u32> z;
    for (u64 b = q.f.d0 / Cols::Z; b <= (q.f.d1 - 1) / Cols::Z; b++)
        if (q.f.zone_may(b)) {
            if (z.size() >= most)
                return false;
            z.push_back((u32)b);
        }
    const int U = z.size() < 500 ? 1 : q.T;
    std::vector<std::vector<u32>> part(U);
    const auto go = [&](size_t i, std::vector<u32>& o) {
        const u64 a = z[i] * Cols::Z;
        u64 m[64];
        memset(m, 255, sizeof m);
        if (a + Cols::Z > n)
            for (u64 d = n; d < a + Cols::Z; d++)
                m[(d - a) >> 6] &= ~(1ULL << (d & 63));
        if (!q.f.mask(z[i], m))
            return;
        for (int w = 0; w < 64; w++)
            for (u64 x = m[w]; x; x &= x - 1) {
                const u64 d = a + 64 * w + __builtin_ctzll(x);
                if (d >= q.f.d0 && d < q.f.d1)
                    o.push_back((u32)d);
            }
    };
    part.resize(4 * U);
    par(U, part.size(), [&](size_t p, int) {
        for (size_t i = z.size() * p / part.size(); i < z.size() * (p + 1) / part.size(); i++)
            go(i, part[p]);
    });  // in the order of the events
    for (auto& p : part)
        v.insert(v.end(), p.begin(), p.end());
    return true;
}

// the k highest of these events that meet the conditions; skip: a clause known to hold, tested: the filter does.
// The text is read, for as long as finding all events of another string would take; those are found then. false:
// that would take more than `most` seconds
inline bool Runner::best_of(Out& o, Falling& f, int skip, bool tested, double most) const {
    struct Rest {
        const Strs* c;
        bool no;
        double cost = 0;
        std::vector<std::pair<u64, u64>> R;
        std::vector<Sets::Lazy> m;
        EvSet::P own;
        bool known = true;
    };
    std::vector<Rest> w;
    const bool any = tested || (q.f.k == Filt::ALL && !q.f.dead);
    std::vector<Strs> no;
    for (auto& x : q.none)
        no.push_back({x});
    const auto add = [&](const Strs& c, bool no) {
        Rest x;
        x.c = &c;
        x.no = no;
        for (auto& y : c) {
            u64 lo, hi;
            if (y.empty()) {
                x.known = false;
                break;
            }
            if (no && y.find_first_of("\xff\xfa") != std::string::npos)
                continue;
            if (!rows(y, lo, hi))
                continue;
            if (E->h)
                if (const StTop* m = E->stored(lo, hi)) {
                    x.m.emplace_back(E->view(m->set), n);
                    continue;
                }
            x.R.push_back({lo, hi});
            x.cost += (hi - lo) * 6e-9 / std::min(q.T, 8);
        }
        if (!s.row_events)
            x.cost *= 30;
        x.known &= s.row_events || E->h;
        w.push_back(std::move(x));
    };
    for (int i = 0; i < (int)q.all.size(); i++)
        if (i != skip && !(q.re && q.re_implies))
            add(q.all[i], false);
    for (auto& x : no)
        add(x, true);
    std::sort(w.begin(), w.end(), [](const Rest& a, const Rest& b) { return a.cost < b.cost; });
    size_t have = 0;
    while (have < w.size() && w[have].known && w[have].R.empty())
        have++;
    const bool text = (q.re && skip != ROWS) || q.fz;
    Th t;
    Gate g;
    const u64 far =
        switches().plan_forced ? 0 : 16384; /* longer events are looked up in the lists before they are read */
    if (have < w.size() || text)
        g = lists();
    u64 last = ~0ULL;
    double t0 = now();
    u32 tries = 0;
    const auto more = [&] {
        return have < w.size() || text;
    };
    const auto sets = [&](u64 d, size_t i0) {
        for (size_t i = i0; i < have; i++) {
            bool in = w[i].own && w[i].own->has(d);
            for (auto& m : w[i].m)
                in = in || m.has(d);
            if (in == w[i].no)
                return false;
        }
        return true;
    };
    size_t was = 0;
    const auto good = [&](u64 d) {
        if (!sets(d, was))
            return false;
        if (!more())
            return true;
        tries++;
        if (g.on && s.doc_start[std::min(d + 1, n - 1)] - s.doc_start[d] > far) {
            const u64 z = G->zone_of(d);
            const u32 u = Gate::start(G->starts + z * GW, d - G->first[z]);
            return g.event(z, u) && gate_ok(g, {d, u}, skip == ROWS ? ROWS : -1, false, t);
        }
        return text_ok(d, skip, t);
    };
    std::vector<const Col*> use;
    if (!any)
        fields(q.f, use);
    const std::vector<u64>& v = f.o;
    const auto cut = [&](std::vector<u64>& x) {
        was = have;
        if (any && !have)
            return;
        size_t m = 0;
        for (size_t i = 0; i < x.size(); i++) {
            if (i + 24 < x.size())
                for (const Col* y : use)
                    hint(y->p + (x[i + 24] & 0xFFFFFFFF) * y->w);
            const u64 d = (u32)x[i];
            x[m] = x[i];
            m += (any || q.f.test(d)) && sets(d, 0);
        }
        x.resize(m);
    };  // before the sort
    for (size_t m = 2 * q.k + 32; o.top.size() < q.k && f.next(m, cut); m *= 4) {
        const size_t e = v.size();
        for (size_t i = 0; i < e && o.top.size() < q.k; i++) {
            if (v[i] == last)
                continue;
            last = v[i];
            const u64 d = (u32)last;
            if (last >> 32 < q.least)
                return true;
            if (more()) {
                if (i + 12 < e)
                    hint(&s.doc_start[(u32)v[i + 12]]);
                if (i + 4 < e && !s.text.z) {
                    const u8* p = s.text.addr(s.doc_start[(u32)v[i + 4]]);
                    for (int l = 0; l < 6; l++)
                        hint(p + 64 * l);
                }
            }
            if (good(d)) {
                o.top.push_back(d);
                o.score.push_back(last >> 32);
            }
            if (tries >= 16 && have < w.size() && w[have].known) {
                tries = 0;
                if (now() - t0 > w[have].cost) {
                    if (w[have].cost > most) {
                        o.top.clear();
                        o.score.clear();
                        return false;
                    }
                    w[have].own = EvSet::get(n);
                    Sets::fill(s, w[have].R, *w[have].own, q.T);
                    have++;
                    t0 = now();
                }
            }
        }
    }
    return true;
}

// the same from the rows of the driving clause, all of them
inline bool Runner::scored_rows(Out& o, const Col& c, double most) const {
    const std::vector<std::pair<u64, u64>> R = ranges();
    std::vector<u32> p, x;
    u64 rows = 0;
    for (auto& y : R)
        rows += y.second - y.first;
    o.plan = "rank rare";
    const int U = rows > 100000 ? q.T : 1;
    if (R.size() == 1)
        s.docs_of(R[0].first, R[0].second, p, U);
    else
        for (auto& y : R) {
            s.docs_of(y.first, y.second, x, U);
            p.insert(p.end(), x.begin(), x.end());
        }
    // For a single positive clause the rows prove the text match. Keep
    // the top k distinct (score, event) pairs as we go. Once evicted, a
    // pair can never beat the rising threshold, even if another row has it.
    if (C.tops && p.size() >= 1024 && drv == 0 && c.w == 1 && q.k && q.k <= 64 && q.all.size() == 1 && q.none.empty() &&
        !q.re && !q.fz && q.f.k == Filt::ALL && !q.f.dead) {
        std::array<u64, 65> winners;
        u64 bar = 0;
        size_t have = 0;
        const u64 lo = q.f.d0, hi = std::min<u64>(q.f.d1, n);
        u32 prev = ~0U;
        for (size_t j = 0; j < p.size(); ++j) {
            if (j + 48 < p.size() && p[j + 48] < n)
                hint(c.p + p[j + 48]);
            const u32 d = p[j];
            if (d == prev || d < lo || d >= hi)
                continue;
            prev = d;
            const u64 score = c.p[d], value = (score << 32) | d;
            if (score < q.least || (have == q.k && value <= bar))
                continue;
            const auto end = winners.begin() + have;
            const auto pos = std::lower_bound(winners.begin(), end, value, std::greater<u64>());
            if (pos != end && *pos == value)
                continue;
            std::copy_backward(pos, end, end + 1);
            *pos = value;
            if (have < q.k)
                ++have;
            bar = winners[have - 1];
        }
        for (size_t i = 0; i < have; ++i) {
            o.top.push_back((u32)winners[i]);
            o.score.push_back(winners[i] >> 32);
        }
        return true;
    }
    size_t m = 0;
    u32 last = ~0u;
    const u32 a = (u32)q.f.d0, b = (u32)std::min<u64>(q.f.d1, ~0u);
    for (size_t i = 0; i < p.size(); i++) {
        const u32 d = p[i];
        p[m] = d;
        m += (d != last) & (d >= a) & (d < b);
        last = d;
    }
    p.resize(m);
    Falling f(c, std::move(p));
    return best_of(o, f, drv, false, most);
}

// or from the events that meet the filter
inline bool Runner::scored_filter(Out& o, const Col& c, u64 zones, double most) const {
    std::vector<u32> p;
    if (!filtered(p, zones))
        return false;
    o.plan = "rank fields";
    Falling f(c, std::move(p));
    return best_of(o, f, -1, true, most);
}

// the k events with the highest value of a number field (newest first among equals) that meet all conditions: 4096
// events at a time, highest maximum first
// the best (score, event) pairs into the answer, the highest first, at most q.k of them
inline void Runner::give_best(Out& o, std::vector<std::pair<u64, u64>>& best) const {
    std::sort(best.rbegin(), best.rend());
    if (best.size() > q.k)
        best.resize(q.k);
    for (auto& x : best) {
        o.top.push_back(x.second);
        o.score.push_back(x.first);
    }
}

// the highest scores of all events, in their order, while matches are frequent enough among them. false: not enough
inline bool Runner::ranked_best(Out& o, const Col& c) {
    const Array<u32>& B = C.best.at(q.rank);
    const bool words = !q.all.empty() || !q.none.empty() || q.re || q.fz;
    const double t1 = now() + (words ? cost::SCORE_BEST_WORDS_S : cost::SCORE_BEST_S);
    if (drv < 0 || total > 20 * q.k * (n / C.most() + 1) / 10) {
        Th t;
        size_t i = 0;
        const u64 last = useful(c, B.data(), B.size());
        for (; i < last && o.top.size() < q.k; i++) {
            if (words && i % 16 == 15 && now() > t1)
                break;
            if (i + 8 < B.size())
                hint(&s.doc_start[B[i + 8]]);
            if (ok(B[i], -1, t)) {
                o.top.push_back(B[i]);
                o.score.push_back(c.at(B[i]));
            }
        }
        o.plan = "best";
        if (o.top.size() >= q.k || (i == last && (i == n || last < B.size())))
            return true;
        o.top.clear();
        o.score.clear();
    }
    return false;
}

// the highest scores of the exact set of matches
inline void Runner::ranked_exact(Out& o, const Col& c) {
    const auto& z = C.zone.at(q.rank);
    typedef std::pair<u64, u64> P;
    std::vector<std::vector<P>> own(std::max(1, q.T));
    std::atomic<u64> bar{q.least};
    const auto worse = std::greater<P>();
    const auto take = [&](u64 b, const u64* m, int who) {
        auto& h = own[who];
        const u64 lim = bar.load(std::memory_order_relaxed);
        if (z[b].second < lim)
            return;
        for (int i = 0; i < 64; i++)
            for (u64 x = m[i]; x; x &= x - 1) {
                const u64 d = b * Cols::Z + 64 * i + __builtin_ctzll(x), v = c.at(d);
                if (v < lim)
                    continue;
                const P y{v, d};
                if (h.size() < q.k) {
                    h.push_back(y);
                    std::push_heap(h.begin(), h.end(), worse);
                } else if (y > h.front()) {
                    std::pop_heap(h.begin(), h.end(), worse);
                    h.back() = y;
                    std::push_heap(h.begin(), h.end(), worse);
                }
            }
        if (h.size() >= q.k) {
            u64 b = bar.load();
            while (h.front().first > b && !bar.compare_exchange_weak(b, h.front().first)) {
            }
        }
    };
    Query r = q;
    r.k = 0;
    r.rank.clear();
    r.count = true;
    Out x;
    Runner(s, C, r, G, E).by_sets(x, nullptr, 0, nullptr, [&](EvSet& a, std::string&) { zones(&a, false, q.T, take); });
    std::vector<P> best;
    for (auto& h : own)
        best.insert(best.end(), h.begin(), h.end());
    give_best(o, best);
    o.plan = "rank exact" + x.plan;
}

// through the lists: the highest score of a candidate in every zone, then the zones from the highest. ex: the time
// of the exact set. false: few of the candidates match, so the exact set takes less
inline bool Runner::ranked_lists(Out& o, const Col& c, const Gate& gate, double ex) {
    typedef std::pair<u64, u64> P;
    const u64 z0 = G->zone_of(q.f.d0), z1 = G->zone_of(q.f.d1 - 1);
    std::vector<std::pair<u32, u32>> ord(z1 - z0 + 1);
    std::vector<P> best;
    std::atomic<size_t> nx{0};
    std::atomic<u64> bar{q.least};
    const int T = q.T;
    const bool sure = gate.sure();
    o.plan = "rank lists";
    const double late = now() + 1e-3 + 2 * ex;
    std::atomic<bool> cut{false};  // late: few of the candidates match, so the exact set takes less
    std::atomic<u64> zx{z0};
    parallel(threads_for((z1 - z0 + 1) * 1e-6, T), [&](int) {
        Gate g = gate;
        std::vector<Cand> v;
        for (u64 a; (a = zx.fetch_add(16)) <= z1;)
            for (u64 z = a; z <= std::min(z1, a + 15); z++) {
                u32 m = 0;
                if (cands(g, z, 0, n, v))
                    for (auto& x : v)
                        m = std::max(m, c.at(x.d) + 1);
                ord[z - z0] = {m, (u32)z};
            }
    });
    std::sort(ord.rbegin(), ord.rend());
    while (!ord.empty() && !ord.back().first)
        ord.pop_back();
    std::mutex mu;
    parallel((int)std::min<size_t>(T, ord.size()), [&](int) {
        Gate g = gate;
        std::vector<Cand> v;
        Th t;
        std::vector<P> h;
        std::vector<std::pair<u64, size_t>> w;
        for (size_t i; (i = nx++) < ord.size();) {
            if (!ord[i].first || ord[i].first - 1 < bar.load() || cut)
                break;
            if (now() > late) {
                cut = true;
                break;
            }
            cands(g, ord[i].second, 0, n, v);
            w.clear();
            const u64 b0 = bar.load();
            for (size_t j = 0; j < v.size(); j++)
                if (c.at(v[j].d) >= b0)
                    w.push_back({(u64)c.at(v[j].d) << 32 | v[j].d, j});
            std::sort(w.rbegin(), w.rend());
            for (auto& x : w) {
                const P y{x.first >> 32, v[x.second].d};
                if (y.first < bar.load() || (h.size() >= q.k && y < h.back()))
                    break;
                if (now() > late) {
                    cut = true;
                    break;
                }
                if (!gate_ok(g, v[x.second], -1, sure, t))
                    continue;
                h.insert(std::upper_bound(h.begin(), h.end(), y, std::greater<P>()), y);
                if (h.size() > q.k)
                    h.pop_back();
                if (h.size() == q.k) {
                    u64 b = bar.load();
                    while (h.back().first > b && !bar.compare_exchange_weak(b, h.back().first)) {
                    }
                }
            }
        }
        std::lock_guard<std::mutex> l(mu);
        best.insert(best.end(), h.begin(), h.end());
    });
    if (cut)
        return false;
    give_best(o, best);
    return true;
}

// few matches: only those, from the highest score
inline void Runner::ranked_rare(Out& o, const Col& c, const std::vector<u64>& cand) {
    typedef std::pair<u64, u64> P;
    std::vector<P> best;
    Th t;
    std::vector<P> v;
    for (u64 d : cand)
        if (d >= q.f.d0 && d < q.f.d1)
            v.push_back({c.at(d), d});
    std::sort(v.rbegin(), v.rend());
    for (auto& x : v) {
        if (best.size() >= q.k || x.first < q.least)
            break;
        if (ok(x.second, drv, t))
            best.push_back(x);
    }
    o.plan = "rank rare";
    give_best(o, best);
}

// every event that passes the filter, zone by zone from the zone with the highest score
inline void Runner::ranked_zones(Out& o, const Col& c) {
    typedef std::pair<u64, u64> P;
    const auto& z = C.zone.at(q.rank);
    std::vector<P> ord, best;
    auto worse = std::greater<P>();
    const auto put = [&](std::vector<P>& h, P x) {
        if (h.size() < q.k) {
            h.push_back(x);
            std::push_heap(h.begin(), h.end(), worse);
        } else if (x > h.front()) {
            std::pop_heap(h.begin(), h.end(), worse);
            h.back() = x;
            std::push_heap(h.begin(), h.end(), worse);
        }
    };
    for (u64 b = q.f.d0 / 4096; b <= (q.f.d1 - 1) / 4096; b++)
        if (q.f.zone_may(b))
            ord.push_back({z[b].second, b});
    std::sort(ord.rbegin(), ord.rend());
    o.plan = "rank zones";
    std::atomic<size_t> nx{0};
    std::atomic<u64> bar{q.least};
    const int T = q.T;
    std::mutex mu;
    parallel((int)std::min<size_t>(T, ord.size()), [&](int) {
        Th t;
        std::vector<P> h, v;
        for (size_t i; (i = nx++) < ord.size();) {
            const u64 lim = bar.load();
            if (ord[i].first < lim)
                break;
            v.clear();
            for (u64 d = std::max(q.f.d0, ord[i].second * 4096); d < std::min(q.f.d1, ord[i].second * 4096 + 4096);
                 d++) {
                const u64 x = c.at(d);
                if (x >= lim && q.f.test(d))
                    v.push_back({x, d});
            }
            std::sort(v.rbegin(), v.rend());
            for (auto& x : v) {
                if (h.size() >= q.k && x < h.front())
                    break;
                if (text_ok(x.second, -1, t))
                    put(h, x);
            }
            if (h.size() >= q.k) {
                u64 b = bar.load();
                while (h.front().first > b && !bar.compare_exchange_weak(b, h.front().first)) {
                }
            }
        }
        std::lock_guard<std::mutex> l(mu);
        for (auto& x : h)
            put(best, x);
    });
    give_best(o, best);
}

inline void Runner::ranked(Out& o) {
    const Col& c = C.c.at(q.rank);
    if (q.f.d1 <= q.f.d0) {
        o.docs = 0;
        return;
    }
    // by cost: the best events in the order of their scores, through their own lists; all rows of the driving
    // clause; all events that meet the filter; below: the lists of all events
    const int force = switches().plan;
    const double share = std::max(1e-12, std::min(q.f.est, (double)(q.f.d1 - q.f.d0) / n));
    double need = q.k / std::max(1e-12, std::min<double>(drv >= 0 ? total : n, n) * share) *
                  n;  // need: how many of the best events to look at until k are found, when scores and
                      // conditions have nothing to do with each other
    const int U = std::min(q.T, 8);
    const double tests =
        q.f.k == Filt::ALL ? 0 : cost::SCORE_FILTER_TEST_S * std::min<double>(total, q.k / std::max(1e-12, q.f.est));
    double tr = drv < 0 ? 1e300
                        : total * (s.row_events ? cost::SCORE_ROW_S : cost::SCORE_ROW_WALK_S) /
                                  (total > cost::SCORE_ROWS_SHARED ? U : 1) +
                              tests,
           tl = (q.f.d1 - q.f.d0) * cost::SCORE_ZONE_EVENT_S / U,
           tf = q.f.k == Filt::ALL
                    ? 1e300
                    : share * n * cost::SCORE_PASSING_S +
                          (q.f.k == Filt::RANGE && !q.f.len
                               ? 0
                               : cost::SCORE_FILTER_ZONE_S * std::min<double>(C.n / Cols::Z, share * n) / U) +
                          (drv < 0 ? 0
                                   : std::min(cost::SCORE_TEXT_S * q.k * n / std::max<u64>(1, total),
                                              cost::SCORE_FILTER_ROW_S * total));
    const auto bl = C.best.find(q.rank);
    if (q.least && bl != C.best.end()) {
        const u64 all = bl->second.size(), last = useful(c, bl->second.data(), all);
        if (last < all) {
            if (!last) {
                o.docs = 0;
                o.plan = "none better";
                return;
            }
            need = std::min(need, (double)last);
        }
    }
    const bool own = bl != C.best.end() && C.tops && !C.tops->of.empty();
    const auto wipe = [&] {
        o.top.clear();
        o.score.clear();
    };
    if (q.re && q.rx && q.rx->fw && !q.fz && (rx_few() || (!force && !few_pass())) && !(rx_off() & 1) &&
        rx_ranked(o, c, bl != C.best.end() && need < 2 * bl->second.size()))
        return;
    if (own &&
        (force ? force == 1
               : need < 2 * bl->second.size() &&
                     need * (drv < 0 ? cost::SCORE_BEST_EVENT_S : cost::SCORE_BEST_EVENT_ROWS_S) < std::min(tr, tf))) {
        if (scored(o, c, force ? 1e300 : std::max(std::min(tr, tf), cost::SCORE_BEST_LEAST_S)))
            return;
        wipe();
    }
    if (q.rx && tr > cost::SCORE_RX_ROWS_S) {
        // (a step: half a microsecond; not longer than reading the events that pass the filter)
        rx_drive(std::min(cost::SCORE_RX_DRIVE_STEPS, (u64)(rx_reading(passing()) * 2e6) + 1000));
        if (drv == ROWS) {
            if (!total) {
                o.docs = 0;
                return;
            }
            tr = total * (s.row_events ? cost::SCORE_ROW_S : cost::SCORE_ROW_WALK_S) /
                 (total > cost::SCORE_ROWS_SHARED ? U : 1);
        }
    }  // all matches of the expression
    if (force ? force == 2 && q.f.k != Filt::ALL : tf < std::min(tr, tl)) {
        if (scored_filter(o, c, force ? ~0ULL : (u64)(std::min(tr, tl) / cost::SCORE_FILTER_ZONE_S) + 64,
                          force ? 1e300 : tl))
            return;
        wipe();
    }
    if (drv >= 0 && (force ? force < 3 : tr < tl)) {
        if (scored_rows(o, c, force ? 1e300 : tl))
            return;
        wipe();
    }
    Gate gate = this->lists();
    if (gate.rx.never) {
        o.docs = 0;
        return;
    }
    const bool lists = gate.on && (total > cost::SCORE_LISTS_ROWS || drv < 0 || force);
    if (!lists && C.best.count(q.rank) && ranked_best(o, c))
        return;
    const double ex = (!force || exact_only()) && !(drv < 0 && q.none.empty()) &&
                              !(drv >= 0 && total <= cost::SCORE_RARE_ROWS && !lists)
                          ? exact_cost(q.T)
                          : 1e300;
    if (ex < 1e299 && (!lists || ex == 0)) {
        ranked_exact(o, c);
        return;
    }
    if (lists) {
        if (!ranked_lists(o, c, gate, ex))
            ranked_exact(o, c);
        return;
    }
    if (drv >= 0 && total <= cost::SCORE_RARE_ROWS)
        ranked_rare(o, c, locate_docs());
    else
        ranked_zones(o, c);
}

// newest events with a string within some typos of q.fz (q.all: without its pieces), through the lists only. false:
// not enough of them in the time given; from: where to go on
inline bool Runner::typos_first(Out& o, u64& from, double budget) const {
    if (!G || !G->h || q.f.d1 <= q.f.d0)
        return false;
    Gate g(s, *G, q.all, q.none);
    g.fuzzy(*q.fz);
    if (!g.fz)
        return false;
    const double e = now() + budget;
    return gated(g, from, o.top, 1, budget / 8) || gated(g, from, o.top, q.T, e - now());
}

}  // namespace ilogs_search
