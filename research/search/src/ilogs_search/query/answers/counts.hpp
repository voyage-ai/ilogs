// Runner, exact numbers of events and numbers per value of a field: from the sets of events of frequent strings
// (sets.bin), the numbers per class (counts.bin), or by reading.
#pragma once
#include "core/switches.hpp"
#include "query/runner.hpp"
#include "query/routes/lists.hpp"
#include "query/answers/numbers.hpp"

namespace ilogs_search {

// the newest events from the events of the rows and the lists, in turns with growing budgets, so that the time
// stays within a small factor of the better one The rest of the newest events from the exact sets of events of all
// conditions (by_sets). Its time hardly depends on where the matches are, so it ends the turns when they have taken
// as long as it would: exact_cost: seconds, about. For strings that nearly always or hardly ever occur together,
// filters that few events of a string pass, old dates
inline bool Runner::exact_only() {
    const int v = switches().exact;
    return v == 1;
}

// tests: 1: at once, 0: never
inline bool Runner::exact_never() {
    const int v = switches().exact;
    return v == 0;
}

// (fitted to 274 queries on 36 million events: 16 threads take a third of the time of one)
inline double Runner::exact_cost(int T) const {
    if (!E->h || q.re || q.fz || exact_never())
        return 1e300;
    if (exact_only())
        return 0;
    const double share = in_range();  // a filter may leave a part of the segment, and only that is looked at
    double c = 0;
    const auto add = [&](const Strs& x) {
        for (auto& r : ranges(x))
            c += E->cost(r.first, r.second, (bool)s.row_events, share);
    };
    for (auto& x : q.all)
        add(x);
    for (auto& x : q.none)
        add({x});
    return std::max(10 * cost::LOOKUP_S, share * (T > 1 ? 1.5e-3 : 2e-4)) +
           .6 * (c + share * n * 2e-10 * (1 + q.all.size() + q.none.size())) / (1 + .15 * (std::min(T, 16) - 1));
}

inline void Runner::exact(Out& o, u64 from) const {
    Query r = q;
    r.f.d1 = std::min(r.f.d1, from);
    r.k = q.k - o.top.size();
    r.count = false;
    r.group.clear();
    Out x;
    if (r.f.d1 > r.f.d0)
        Runner(s, C, r, G, E).by_sets(x, nullptr, 0);
    o.top.insert(o.top.end(), x.top.begin(), x.top.end());
    o.plan += "+exact" + x.plan;
}

// ---- exact counts from the sets of events (sets.hpp) and the numbers per class (counts.hpp)
inline void Runner::fields(const Filt& f, std::vector<const Col*>& o) {
    if (f.col)
        o.push_back(f.col);
    for (auto& s : f.sub)
        fields(s, o);
}

// f(zone, bits, thread) for the zones of a, or without it for all, where the filter leaves events (filter: it is
// applied to a)
template <class F> inline void Runner::zones(EvSet* a, bool filter, int T, F f, const Col* gc) const {
    std::vector<const Col*> use;
    if (a) {
        if (filter)
            fields(q.f, use);
        if (gc)
            use.push_back(gc);
    }  // fetched ahead for the events of a
    std::vector<u32> v;
    if (q.f.d1 <= q.f.d0 && filter) {
        if (a)
            a->clear();
        return;
    }
    const u64 z0 = filter ? q.f.d0 / Cols::Z : 0, z1 = filter ? (q.f.d1 - 1) / Cols::Z : (n - 1) / Cols::Z;
    const bool test = filter && (q.f.k != Filt::ALL || q.f.dead);
    if (a) {
        a->each([&](u64 b) { v.push_back((u32)b); });
    } else
        for (u64 b = z0; b <= z1; b++)
            if (!test || q.f.zone_may(b))
                v.push_back((u32)b);
    if (g_on_disk && test)
        for (const u32 b : v)
            q.f.ask_zone(b);
    par(v.size() < 512 ? 1 : T, (v.size() + 63) / 64, [&](size_t job, int who) {
        for (size_t i = job * 64; i < std::min(v.size(), job * 64 + 64); i++) {
            if (a && i + 6 < v.size()) {
                const u64 p = v[i + 6], *m = &a->w[p * 64];
                if (!use.empty())
                    for (u64 y = nonzero(m); y; y &= y - 1) {
                        const u64 d = p * Cols::Z + 64 * __builtin_ctzll(y);
                        const int j = __builtin_ctzll(m[__builtin_ctzll(y)]);
                        for (const Col* c : use)
                            hint(c->p + (d + j) * c->w);
                    }
                else
                    hint(m);
            }
            const u64 b = v[i];
            u64 own[64];
            u64* m = own;
            if (a)
                m = &a->w[b * 64];
            else
                memset(own, 255, sizeof own);
            bool any = b >= z0 && b <= z1;
            if (any && filter && (b == z0 || b == z1))
                for (u64 j = 0; j < 64; j++) {
                    const u64 d = b * Cols::Z + 64 * j;
                    if (d + 64 <= q.f.d0 || d >= q.f.d1)
                        m[j] = 0;
                    else {
                        if (d < q.f.d0)
                            m[j] &= ~0ULL << (q.f.d0 - d);
                        if (d + 64 > q.f.d1)
                            m[j] &= ~0ULL >> (d + 64 - q.f.d1);
                    }
                }
            if (any && test)
                any = nonzero(m) && q.f.mask(b, m);
            if (!any) {
                if (a) {
                    memset(m, 0, 512);
                    a->z[b] = 0;
                }
                continue;
            }
            f(b, m, who);
        }
    });
}

// The events that meet all conditions of those that are ready and the filter, zone by zone: they go into a (if it
// has zones, only those of them), are counted, and with g counted per value of gc. last: a is not needed later
inline u64 Runner::zones(const std::vector<Op*>& ops, EvSet::P& a, bool filter, bool last, const Col* gc,
                         std::vector<Nums>* g) const {
    const Filt& f = q.f;
    const u64 z0 = filter ? f.d0 / Cols::Z : 0, z1 = filter ? (f.d1 - 1) / Cols::Z : (n - 1) / Cols::Z;
    const bool test = filter && (f.k != Filt::ALL || f.dead), old = (bool)a;
    std::vector<u32> v;
    if (f.d1 <= f.d0)
        return 0;
    std::vector<const Op*> yes, no;
    size_t views = 0;
    for (auto* o : ops) {
        (o->no ? no : yes).push_back(o);
        views += o->v.size();
        for (auto& y : o->v)
            y.ask_counts();
    }
    const EvSet* in = old ? a.get() : nullptr;
    for (auto* o : yes)
        if (!in && o->v.empty())
            in = o->s.get();
    // the filter leaves so few zones that it is faster to look each of them up in the sets
    std::vector<u32> passed;
    const size_t FEW = (z1 - z0 + 1) / (2 * Sets::PER);
    for (u64 b = z0; b <= z1 && !in && test && passed.size() <= FEW; b++)
        if (f.zone_may(b))
            passed.push_back((u32)b);
    const bool few = !in && test && passed.size() <= FEW;
    std::vector<u64> none;  // the zones with events of a condition that must not hold, if they are known
    const auto put = [&](u64 b) {
        for (auto* o : yes)
            if (!o->may(b))
                return;
        v.push_back((u32)b);
    };
    if (in) {
        for (u64 b = in->next(z0, z1 + 1); b <= z1; b = in->next(b + 1, z1 + 1))
            if (!test || f.zone_may(b))
                put(b);
    } else if (few) {
        for (u32 b : passed)
            put(b);
    } else {  // the zones of all conditions at once, from their sets
        const size_t W = z1 / 64 + 1;
        std::vector<u64> all(W, ~0ULL), w((n - 1) / Cols::Z / 64 + 2);
        none.assign(w.size(), 0);
        for (auto* o : ops) {
            if (!o->no)
                std::fill(w.begin(), w.end(), 0);
            std::vector<u64>& to = o->no ? none : w;
            for (auto& y : o->v)
                y.zones(z0, z1 + 1, to.data());
            if (o->s)
                o->s->each([&](u64 b) { to[b / 64] |= 1ULL << b % 64; });
            for (size_t i = 0; i < W && !o->no; i++)
                all[i] &= w[i];
        }
        for (u64 i = z0 / 64; i < W; i++)
            for (u64 x = all[i]; x; x &= x - 1)
                if (const u64 b = 64 * i + __builtin_ctzll(x); b >= z0 && b <= z1 && (!test || f.zone_may(b)))
                    v.push_back((u32)b);
    }
    if (old) {
        u64 k = 0;
        std::vector<u32> out;
        a->each([&](u64 b) {
            while (k < v.size() && v[k] < b)
                k++;
            if (k >= v.size() || v[k] != b) {
                memset(&a->w[b * 64], 0, 512);
                a->z[b] = 0;
            }
        });
    }
    const Slots S = g ? slots(*gc) : Slots();
    if (S.shared)
        (*g)[0].assign(g->back().size(), 0);
    if (!old && !last)
        a = EvSet::get(n);
    // Only numbers are wanted, of one condition: a zone where one of its strings occurs, and none that must not, needs
    // no events. -1: not such a zone
    const bool plain = !old && last && !g && yes.size() == 1;
    const auto alone = [&](u64 b) -> int {
        if (yes[0]->s && yes[0]->s->z[b])
            return -1;
        u32 c = 0;
        for (auto& y : yes[0]->v)
            if (const u32 k = y.count(b)) {
                if (c)
                    return -1;
                c = k;
            }
        if (!none.empty() ? none[b / 64] >> b % 64 & 1
                          : std::any_of(no.begin(), no.end(), [&](const Op* o) { return o->may(b); }))
            return -1;
        return !filter || (f.zone_all(b) && b * Cols::Z >= f.d0 && b * Cols::Z + Cols::Z <= f.d1) ? (int)c : -1;
    };
    std::vector<int> found;  // alone(b) of each zone of v, on a disk
    if (g_on_disk && views) {
        std::vector<u8> want(z1 + 1, 0);
        for (const u32 b : v) {
            if (plain)
                found.push_back(alone(b));
            want[b] = !plain || found.back() < 0;
        }
        for (auto* o : ops)
            for (auto& y : o->v)
                y.ask(z0, z1 + 1, [&](u64 b) { return want[b]; });
    }
    std::vector<const Col*> use;
    if (in) {
        if (test)
            fields(f, use);
        if (g && (!S.l || (S.time && S.per % Runs::HOUR)))
            use.push_back(gc);
    }
    if (g_on_disk && test)
        for (size_t i = 0; i < v.size(); i++)
            if (found.empty() || found[i] < 0)
                f.ask_zone(v[i]);
    std::atomic<u64> left{0};
    constexpr size_t AHEAD = 4, JOB = 64;
    par(v.size() * (views + 1) < 512 ? 1 : q.T, (v.size() + JOB - 1) / JOB, [&](size_t job, int who) {
        static thread_local std::vector<Sets::View::At> ring;
        if (ring.size() < views * 8)
            ring.resize(views * 8);
        u64 sum = 0;
        int known[8];
        const size_t e = std::min(v.size(), job * JOB + JOB);
        const auto look = [&](size_t i) {
            if (i >= e)
                return;
            const u64 b = v[i];
            if (plain && (known[i & 7] = found.empty() ? alone(b) : found[i]) >= 0)
                return;
            Sets::View::At* at = &ring[(i & 7) * views];
            for (auto* o : ops) {
                for (auto& y : o->v)
                    y.find(b, *at++);
                if (o->s && o->s.get() != in)
                    hint(&o->s->w[b * 64]);
            }
            if (in) {
                const u64* m = &in->w[b * 64];
                if (use.empty())
                    hint(m);
                else
                    for (u64 y = nonzero(m); y; y &= y - 1) {
                        const u64 d = b * Cols::Z + 64 * __builtin_ctzll(y);
                        const int j = __builtin_ctzll(m[__builtin_ctzll(y)]);
                        for (const Col* c : use)
                            hint(c->p + (d + j) * c->w);
                    }
            }
        };
        for (size_t i = job * JOB; i < std::min(e, job * JOB + AHEAD); i++)
            look(i);
        for (size_t i = job * JOB; i < e; i++) {
            look(i + AHEAD);
            const u64 b = v[i], lo = b * Cols::Z;
            if (plain && known[i & 7] >= 0) {
                sum += known[i & 7];
                continue;
            }
            alignas(64) u64 own[64], t[64];
            u64* m = own;
            bool any = true, full = !old;
            if (old) {
                m = &a->w[b * 64];
            }
            const Sets::View::At* at = &ring[(i & 7) * views];
            for (auto* o : ops) {
                if (!any)
                    break;
                u64* w = full && !o->no ? m : t;
                bool have = false;
                for (auto& y : o->v) {
                    const auto& p = *at++;
                    if (!p.n)
                        continue;
                    if (!have) {
                        y.get(p, b, w);
                        have = true;
                    } else
                        y.add(p, b, w);
                }
                if (o->s && o->s->z[b]) {
                    const u64* x = &o->s->w[b * 64];
                    if (!have) {
                        memcpy(w, x, 512);
                        have = true;
                    } else
                        for (int j = 0; j < 64; j++)
                            w[j] |= x[j];
                }
                if (o->no) {
                    if (!have)
                        continue;
                    if (full) {
                        every(b, m);
                        full = false;
                    }
                    for (int j = 0; j < 64; j++)
                        m[j] &= ~t[j];
                } else if (!have) {
                    any = false;
                    break;
                } else if (full) {
                    full = false;
                    continue;
                } else
                    for (int j = 0; j < 64; j++)
                        m[j] &= t[j];
                any = nonzero(m);
            }
            if (any && full)
                every(b, m);
            if (any && filter && (b == z0 || b == z1))
                for (u64 j = 0; j < 64; j++) {
                    const u64 d = lo + 64 * j;
                    if (d + 64 <= f.d0 || d >= f.d1)
                        m[j] = 0;
                    else {
                        if (d < f.d0)
                            m[j] &= ~0ULL << (f.d0 - d);
                        if (d + 64 > f.d1)
                            m[j] &= ~0ULL >> (d + 64 - f.d1);
                    }
                }
            if (any && test && !f.zone_all(b))
                any = f.mask(b, m);
            const u32 k = any ? ones(m) : 0;
            if (old) {
                if (!k) {
                    memset(m, 0, 512);
                    a->z[b] = 0;
                }
            } else if (!last && k) {
                memcpy(&a->w[b * 64], m, 512);
                a->z[b] = 1;
            }
            if (!k)
                continue;
            sum += k;
            if (g) {
                Nums& h = (*g)[S.shared ? 0 : who];
                if (h.empty())
                    h.assign(g->back().size(), 0);
                add_groups(h, b, m, *gc, S);
            }
        }
        left.fetch_add(sum, std::memory_order_relaxed);
    });
    return left;
}

// all events of a zone
inline void Runner::every(u64 b, u64* m) const {
    memset(m, 255, 512);
    if (b * 4096 + 4096 > n)
        for (u64 i = 0; i < 64; i++) {
            const u64 d = b * 4096 + 64 * i;
            m[i] = d + 64 <= n ? ~0ULL : d >= n ? 0 : ~0ULL >> (64 - (n & 63));
        }
}

inline Runner::Slots Runner::slots(const Col& c) const {
    Slots s;
    s.per = q.per;
    s.l = C.runs ? C.runs->list(c) : nullptr;
    if (s.l && c.values.empty()) {
        s.time = true;
        s.lo = s.l->lo / q.per;
    }
    s.shared = s.l && !s.time && q.T > 1;
    return s;
}

// events of a zone per value of a field
inline void Runner::add_groups(Nums& g, u64 b, const u64* m, const Col& c, const Slots& S) const {
    const u64 a = b * Cols::Z;
    if (S.l) {
        const Runs::List& l = *S.l;
        const u32 k = Runs::stretches(l, b);
        const auto all = [&](auto f) {
            for (u64 y = nonzero(m); y; y &= y - 1) {
                const int i = __builtin_ctzll(y);
                for (u64 x = m[i]; x; x &= x - 1)
                    f(c.at(a + 64 * i + __builtin_ctzll(x)));
            }
        };
        const bool few = k >= 32 && k >= 4 * ones(m);  // few events in many stretches
        if (!S.time) {
            const auto put = [&](u64 v, u64 e) {
                if (S.shared)
                    __atomic_fetch_add(&g[v], (long long)e, __ATOMIC_RELAXED);
                else
                    g[v] += e;
            };
            if (few || S.per != 1)
                all([&](u64 v) { put(v / S.per, 1); });
            else
                Runs::each(l, b, m, put);
            return;
        }
        u64 t[64], none = 0;
        for (int i = 0; i < 64; i++) {
            t[i] = m[i] & (b * 64 + i < l.some.size() ? l.some[b * 64 + i] : 0);
            none += __builtin_popcountll(m[i] ^ t[i]);
        }
        g[0] += none;
        if (few || S.per % Runs::HOUR) {
            u64 at = 0, from = 1, k = 0;
            const u32* p = (const u32*)c.p + a;  // neighbors mostly are of the same group
            for (int i = 0; i < 64; i++)
                for (u64 x = t[i]; x; x &= x - 1) {
                    const u64 v = p[64 * i + __builtin_ctzll(x)];
                    if (v - from >= S.per || !k) {
                        g[at] += k;
                        k = 0;
                        at = S.at(v);
                        from = v / S.per * S.per;
                    }
                    k++;
                }
            g[at] += k;
            return;
        }
        const u64 per = S.per / Runs::HOUR;
        Runs::each(l, b, t, [&](u32 v, u64 e) { g[v / per - S.lo + 1] += e; });
        return;
    }
    if (c.values.empty() && q.per >> 32 == 0) {
        const auto& z = C.zone.at(q.group)[b];
        const u32 per = (u32)q.per;
        if (z.first / per == z.second / per) {
            g[z.first / per] += ones(m);
            return;
        }
        for (int i = 0; i < 64; i++)
            for (u64 x = m[i]; x; x &= x - 1)
                g[c.at(a + 64 * i + __builtin_ctzll(x)) / per]++;
        return;
    }
    if (q.per != 1 || c.w > 2) {
        for (u64 y = nonzero(m); y; y &= y - 1) {
            const int i = __builtin_ctzll(y);
            for (u64 x = m[i]; x; x &= x - 1)
                add_group(g, a + 64 * i + __builtin_ctzll(x), c);
        }
        return;
    }
    const u64 some = nonzero(m);
    u32 left = ones(m);
    if (left <= 200) {
        for (u64 y = some; y; y &= y - 1) {
            const int i = __builtin_ctzll(y);
            for (u64 x = m[i]; x; x &= x - 1)
                g[c.at(a + 64 * i + __builtin_ctzll(x))]++;
        }
        return;
    }
    u64 r[64];
    memcpy(r, m, sizeof r);
    int at = 0;
    const u64 lim = std::min<u64>(Cols::Z, n - a);
    while (left > 200 && lim == Cols::Z) {
        while (!r[at])
            at++;
        const u32 v = c.at(a + 64 * at + __builtin_ctzll(r[at]));
        u32 k = 0;  // one value at a time while many events are left
        for (int i = at; i < 64; i++) {
            if (!r[i])
                continue;
            const u8* p = c.p + (a + 64 * i) * c.w;
            const u64 y =
                r[i] &
                (c.w == 1
                     ? _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p), _mm512_set1_epi8((char)v))
                     : (u64)_mm512_cmpeq_epi16_mask(_mm512_loadu_si512(p), _mm512_set1_epi16((short)v)) |
                           (u64)_mm512_cmpeq_epi16_mask(_mm512_loadu_si512(p + 64), _mm512_set1_epi16((short)v)) << 32);
            k += __builtin_popcountll(y);
            r[i] ^= y;
        }
        g[v] += k;
        left -= k;
        if (k < 40)
            break;
    }
    for (int i = at; i < 64; i++)
        for (u64 x = r[i]; x; x &= x - 1)
            g[c.at(a + 64 * i + __builtin_ctzll(x))]++;
}

// number of events that pass a test of one field, or its opposite, from the numbers per value; deleted ones
// included
inline bool Runner::known(const Filt& f, u64& c) const {
    if (f.k == Filt::NOT) {
        if (!known(f.sub[0], c))
            return false;
        c = n - c;
        return true;
    }
    if (f.k == Filt::ALL) {
        c = n;
        return true;
    }
    if (f.k != Filt::SET || f.col->count.empty())
        return false;
    c = 0;
    for (u32 x : f.codes)
        c += f.col->count[x];
    u32 last = ~0u;
    for (u32 d : f.also) {
        if (d != last && !f.lut[f.col->at(d)])
            c++;
        last = d;
    }
    return true;
}

inline Runner::Op Runner::op(bool no, const Strs& x) const {
    Op o;
    o.no = no;
    for (size_t i = 0; i < x.size(); i++) {
        bool in = false;
        if (x.size() <= 64)
            for (size_t j = 0; j < x.size() && !in; j++)
                in = j != i && (x[j].size() < x[i].size() || (j < i && x[j] == x[i])) &&
                     x[i].find(x[j]) != std::string::npos;
        if (in)
            continue;
        u64 lo, hi;
        if (!rows(x[i], lo, hi))
            continue;
        o.x.push_back(x[i]);
        const StTop* const t = E->stored(lo, hi);
        o.cost += Sets::cost(t, hi - lo, (bool)s.row_events, in_range());
        if (t)
            o.v.push_back(E->view(t->set));
        else
            o.R.push_back({lo, hi});
    }
    if (o.x.size() == 1 && C.counts && C.counts->h) {
        u64 c;
        const u32 number = s.record_of((const u8*)o.x[0].data(), o.x[0].size(), c);
        o.list = number == Listing::NO_RECORD ? nullptr : C.counts->list(s.tree.direct(number));
    }
    return o;
}

// given: only of these events, which pass the filter
// events that meet all conditions and the filter: their number and those per value of gc. keep: also the events.
// force: tests (ILOGS_PLAN)
inline Runner::Nums Runner::meet(std::vector<Op>& ops, const Col* gc, u64 gn, int force, std::string& plan,
                                 EvSet::P* keep, EvSet::P given) const {
    Nums o(gn + 1, 0);
    std::vector<Op*> now_, wait;
    const Filt& f = q.f;
    for (auto& x : ops) {
        if (x.x.empty()) {
            if (x.no)
                continue;
            return o;
        }
        (x.ready() ? now_ : wait).push_back(&x);
    }
    const bool trace = switches().trace;
    double tr = trace ? now() : 0;
    const auto TR = [&](const char* w, u64 x) {
        if (trace) {
            const double y = now();
            fprintf(stderr, "%s %.3f ms (%lu), ", w, (y - tr) * 1e3, x);
            tr = now();
        }
    };
    const auto better = [](const Op* a, const Op* b) {
        return a->no != b->no ? a->no < b->no : a->cost < b->cost;
    };
    std::sort(wait.begin(), wait.end(), better);
    std::sort(now_.begin(), now_.end(), better);
    if (f.d1 <= f.d0)
        return o;
    plan += "|sets";
    std::vector<Nums> g;
    if (gc) {
        g.resize(q.T + 1);
        g.back().assign(gn, 0);
    }
    const auto fill = [&](Op* x, const EvSet* only) {
        x->s = EvSet::get(n);
        E->fill(s, x->R, *x->s, q.T, f.d0, f.d1, only);
        if (trace) {
            u64 r = 0, top = 0;
            for (auto& y : x->R) {
                r += y.second - y.first;
                top = std::max(top, y.second - y.first);
            }
            fprintf(stderr, "[rows %lu largest %lu len %zu list %d] ", r, top, x->x[0].size(), x->list != nullptr);
        }
        TR("rows", x->R.size());
        now_.push_back(x);
        wait.erase(std::find(wait.begin(), wait.end(), x));
        std::sort(now_.begin(), now_.end(), better);
    };
    const auto reading = [&](double k, double bytes) {
        return k * (bytes > 8000 && G && G->h ? 2e-6 : 5e-7 + 1e-10 * bytes);
    };
    if (!given && !wait.empty() && !wait[0]->no && force != 6) {
        const u64 end = f.d1 < n ? s.doc_start[f.d1] : s.h.n;
        const double few = std::min<double>(f.est * n, (double)(f.d1 - f.d0)),
                     bytes = (double)(end - (f.d0 ? s.doc_start[f.d0] : 0)) / (f.d1 - f.d0);
        if (now_.empty() || now_[0]->no ? force || reading(few, bytes) + 1e-6 > wait[0]->cost
                                        : wait[0]->cost < now_[0]->cost)
            fill(wait[0], nullptr);
    }  // else the filter leaves few events: from those
    if (!given && !force && wait.size() == 1 && now_.size() == 1 && !now_[0]->no) {
        double k = 0;
        for (auto& y : now_[0]->v)
            k = std::max<double>(k, y.docs);
        for (auto& y : now_[0]->R)
            k = std::max(k, (y.second - y.first) / 4.0);
        if (reading(k * std::min(1.0, 2 * f.est), 1000) > 2 * wait[0]->cost)
            fill(wait[0], now_[0]->v.empty() ? now_[0]->s.get() : nullptr);
    }  // too many events to read them: both at once
    EvSet::P a = std::move(given);
    bool filter = !a;
    u64 left;
    for (;;) {
        const bool last = wait.empty() && !keep;
        // a filter on fields costs more than the sets
        if (last && !a && !gc && !now_.empty() && !now_[0]->no && !g_on_disk && !switches().plan_forced &&
            (!filter || (f.k == Filt::ALL && !f.dead)))
            left = number(now_, filter);
        else
            left = zones(now_, a, filter, last, gc, wait.empty() && gc ? &g : nullptr);
        TR("zones", left);
        filter = false;
        now_.clear();
        if (wait.empty() || !left)
            break;
        // what is left of the events is read when that takes less time than the events of the next string
        double len = 0;
        std::vector<u64> some;
        const u64 Z = a->zones(), step = std::max<u64>(1, Z / 64);
        for (u64 b0 = 0; b0 < Z; b0 += step)
            if (const u64 e = std::min(Z, b0 + step), b = a->next(b0, e); b < e) {
                int j = 0;
                while (!a->w[b * 64 + j])
                    j++;
                const u64 d = b * 4096 + 64 * j + __builtin_ctzll(a->w[b * 64 + j]);
                hint(&s.doc_start[d]);
                some.push_back(d);
            }
        for (u64 d : some)
            len += (double)((d + 1 < n ? s.doc_start[d + 1] : s.h.n) - s.doc_start[d]);
        len /= std::max<u64>(1, some.size());
        if (force == 3 || force == 6 || (!force && reading((double)left, len) > wait[0]->cost)) {
            fill(wait[0], a.get());
            continue;
        }
        read(*a, wait, force == 5 || (!force && len > 8000), plan);
        TR("text", left);
        wait.clear();
    }
    o[0] = left;
    if (gc)
        for (size_t i = 0; i < g.size() - 1; i++)
            for (size_t j = 0; j < g[i].size(); j++)
                o[j + 1] += g[i][j];
    if (keep)
        *keep = std::move(a);
    return o;
}

// keeps the events of a that meet the conditions, from their text. parts: only the parts of them that may hold the
// strings
inline void Runner::read(EvSet& a, const std::vector<Op*>& ops, bool parts, std::string& plan) const {
    std::vector<u32> d;
    for (u64 e = a.zones(), b = a.next(0, e); b < e; b = a.next(b + 1, e))
        for (u64 y = nonzero(&a.w[b * 64]); y; y &= y - 1) {
            const u64 j = b * 64 + __builtin_ctzll(y);
            for (u64 x = a.w[j]; x; x &= x - 1)
                d.push_back((u32)(j * 64 + __builtin_ctzll(x)));
        }
    // on a disk more threads, as each waits most of the time
    const int U = d.size() < 32 ? 1 : g_on_disk ? std::max(q.T, 16) : q.T;
    Query rest;
    for (auto* x : ops) {
        if (!x->no)
            rest.all.push_back(x->x);
        else
            for (auto& y : x->x) {
                rest.none.push_back(y);
                parts &= y.find_first_of("\xff\xfa") == std::string::npos;
            }
    }
    rest.f.finish(n);
    if (parts && G && G->h) {
        const Runner r(s, C, rest, G);
        const Gate gate(s, *G, rest.all, rest.none);
        if (gate.on || rest.all.empty()) {
            std::vector<u32> zs;
            for (u32 x : d)
                if (zs.empty() || x >= G->first[zs.back() + 1])
                    zs.push_back((u32)G->zone_of(x));
            std::vector<std::vector<u32>> good(zs.size());
            const u64* bits = a.w.data();
            const bool sure = gate.sure();
            struct Own {
                std::unique_ptr<Gate> g;
                Th t;
                std::vector<Cand> c;
            };
            std::vector<Own> own(U);
            par(U, zs.size(), [&](size_t j, int who) {
                Own& w = own[who];
                if (!w.g)
                    w.g.reset(new Gate(gate));
                if (r.cands(*w.g, zs[j], 0, n, w.c, bits))
                    r.check(*w.g, w.c, -1, sure, w.t, 1e300, [&](u64 x) {
                        good[j].push_back((u32)x);
                        return true;
                    });
            });
            a.clear();
            for (auto& y : good)
                for (u32 x : y)
                    a.add(x);
            plan += "+parts";
            return;
        }
    }
    struct Test {
        bool no;
        std::vector<Needle> x;
    };
    std::vector<Test> ts;
    for (auto* x : ops) {
        ts.push_back({x->no, {}});
        for (auto& y : x->x)
            ts.back().x.push_back(needle(y));
    }
    std::vector<u8> bad(d.size());
    std::vector<Th> ths(U);
    par(U, (d.size() + 15) / 16, [&](size_t i, int who) {
        ask(d, i * 16, i * 16 + 16, -1, d);
        for (size_t j = i * 16; j < std::min(d.size(), i * 16 + 16); j++) {
            if (j + 16 < d.size())
                hint(&s.doc_start[d[j + 16]]);
            if (j + 6 < d.size() && !s.text.z) {
                const u64 p = s.doc_start[d[j + 6]] + 1;
                const auto& B = s.text.base;
                const size_t y = s.text.part_of(p);
                if (p + 640 <= B[y + 1])
                    for (int l = 0; l < 10; l++)
                        hint(s.text.addr(p) + 64 * l);
            }
            u64 len;
            const u8* p = text(d[j], len, ths[who]);
            hint_pages(p, len);
            for (auto& t : ts) {
                bool any = false;
                for (auto& x : t.x)
                    if (has(p, len, x)) {
                        any = true;
                        break;
                    }
                if (any == t.no) {
                    bad[j] = 1;
                    break;
                }
            }
        }
    });
    for (size_t j = 0; j < d.size(); j++)
        if (bad[j])
            a.w[d[j] >> 6] &= ~(1ULL << (d[j] & 63));
    plan += "+read";
}

inline bool Runner::by_class(const Col* gc, ByClass& k) const {
    const Counts* N = C.counts.get();
    if (!N || !N->h || !Counts::about(q.f, C) || (gc && (q.per != 1 || Counts::field(q.group) < 0)) ||
        (q.f.dead && q.f.dead->list.size() > 2000))
        return false;
    Filt f = q.f;
    f.dead = nullptr;
    N->test(f, C, k.ok);
    if (gc) {
        const int i = Counts::field(q.group);
        for (u32 c = 0; c < k.ok.size(); c++)
            k.of.push_back(N->cl[c].code[i]);
    }
    return true;
}

inline void Runner::add_class(const ByClass& k, const Op* x, long long sign, const Col* gc, Nums& o) const {
    const Counts& N = *C.counts;
    u64 sum = 0;
    const auto f = [&](u32 c, u64 e) {
        if (!k.ok[c])
            return;
        sum += e;
        if (gc)
            o[1 + k.of[c]] += sign * (long long)e;
    };
    if (x)
        Counts::each(x->list, f);
    else
        N.each_total(f);
    if (q.f.dead) {
        Th t;
        std::vector<Needle> w;
        if (x)
            w.push_back(needle(x->x[0]));
        Filt g = q.f;
        g.dead = nullptr;
        for (u32 d : q.f.dead->list) {
            if (!g.test(d))
                continue;
            if (x) {
                u64 len;
                const u8* p = text(d, len, t);
                if (!has(p, len, w[0]))
                    continue;
            }
            sum--;
            if (gc)
                o[1 + gc->at(d)] -= sign;
        }
    }
    o[0] += sign * (long long)sum;
}

// Numbers of events that need the whole text index or the events of a frequent string are taken from the numbers
// per class: a without b: those of a less those with both; one of several: those of the most frequent and the
// others without it
inline Runner::Nums Runner::tally(std::vector<Op>& ops, const Col* gc, u64 gn, const ByClass& k, int force,
                                  std::string& plan) const {
    Nums o(gn + 1, 0);
    std::vector<Op> v;
    Op no;
    no.no = true;
    int yes = 0;
    for (auto& x : ops)
        if (!x.no) {
            if (x.x.empty())
                return o;
            yes++;
            v.push_back(std::move(x));
        } else {
            no.x.insert(no.x.end(), x.x.begin(), x.x.end());
            no.v.insert(no.v.end(), x.v.begin(), x.v.end());
            no.R.insert(no.R.end(), x.R.begin(), x.R.end());
            no.cost += x.cost;
            no.list = x.list;
        }
    if (no.x.size() != 1)
        no.list = nullptr;
    const bool some = !no.x.empty();
    const auto less = [&](const Nums& y) {
        for (size_t i = 0; i < o.size(); i++)
            o[i] -= y[i];
    };
    if (yes > 1 || (yes && some && !v[0].list)) {
        if (some)
            v.push_back(std::move(no));
        return meet(v, gc, gn, force, plan);
    }
    if (!yes) {
        add_class(k, nullptr, 1, gc, o);
        plan += "|all";
        if (some) {
            no.no = false;
            v.push_back(std::move(no));
            less(tally(v, gc, gn, k, force, plan));
        }
        return o;
    }
    if (v[0].list) {
        add_class(k, &v[0], 1, gc, o);
        plan += "|classes";
        if (some) {
            no.no = false;
            v.push_back(std::move(no));
            less(meet(v, gc, gn, force, plan));
        }
        return o;
    }
    if (v[0].x.size() > 1) {
        Op big;  // the string with the most rows of those that have a list
        std::vector<std::pair<u64, size_t>> by;
        for (size_t i = 0; i < v[0].x.size(); i++) {
            u64 lo, hi;
            if (rows(v[0].x[i], lo, hi) && hi - lo >= 4096)
                by.push_back({hi - lo, i});
        }
        std::sort(by.rbegin(), by.rend());
        for (size_t i = 0; i < by.size() && !big.list; i++)
            big = op(true, {v[0].x[by[i].second]});
        if (big.list) {
            Strs x;
            for (auto& y : v[0].x)
                if (y != big.x[0])
                    x.push_back(y);
            add_class(k, &big, 1, gc, o);
            plan += "|classes";
            std::vector<Op> w;
            w.push_back(op(false, x));
            w.push_back(std::move(big));
            const Nums y = meet(w, gc, gn, force, plan);
            for (size_t i = 0; i < o.size(); i++)
                o[i] += y[i];
            return o;
        }
    }
    return meet(v, gc, gn, force, plan);
}

// given: starts from these events (all those that can meet the regular expression), which pass the filter;
// last(set, plan) takes out those that do not meet it
inline void Runner::by_sets(Out& o, const Col* gc, int force, EvSet::P given,
                            const std::function<void(EvSet&, std::string&)>& last) const {
    if (!given && q.all.empty() && q.none.empty() && !gc && !q.k && !force &&
        (!q.f.dead || q.f.dead->list.size() < 100000)) {
        Filt f = q.f;
        f.dead = nullptr;
        u64 c;
        if (known(f, c)) {
            if (q.f.dead)
                for (u32 d : q.f.dead->list)
                    c -= f.test(d);
            o.docs = c;
            o.plan += "|numbers";
            return;
        }
    }
    o.docs = 0;
    std::vector<Op> v;
    for (int i = 0; i < (int)q.all.size(); i++) {
        const Strs& c = q.all[i];
        if (given && (q.re_implies || i == q.own))
            continue;
        bool any = false;
        for (auto& x : c)
            any |= x.empty();
        if (any)
            continue;
        v.push_back(op(false, c));
        if (v.back().x.empty())
            return;
    }
    Strs no;
    for (auto& x : q.none) {
        if (x.empty())
            return;
        if (x.find_first_of("\xff\xfa") == std::string::npos)
            no.push_back(x);
    }
    if (!no.empty()) {
        v.push_back(op(true, no));
        if (v.back().x.empty())
            v.pop_back();
    }
    const Col* const wide = gc && groups_of(*gc) > Tally::most ? gc : nullptr;
    if (wide)
        gc = nullptr;  // many groups: counted at the end, from the events
    const u64 gn = gc ? groups_of(*gc) : 0;
    ByClass k;
    const int in = force > 6 ? force - 4 : force;
    Nums t;
    EvSet::P a;
    if (!given && !last && !q.k && !wide && (!force || force > 6) && by_class(gc, k))
        t = tally(v, gc, gn, k, in, o.plan);
    else
        t = meet(v, last ? nullptr : gc, last ? 0 : gn, in, o.plan, q.k || last || wide ? &a : nullptr,
                 std::move(given));  // tests: 3 to 6: without the numbers per class, 7, 8: with them
    if (last) {
        t.assign(gn + 1, 0);
        if (a) {
            last(*a, o.plan);
            std::vector<Op> none;
            EvSet::P e = std::move(a);
            t = meet(none, gc, gn, in, o.plan, q.k || wide ? &a : nullptr, std::move(e));
        }
    }
    if (wide && a) {
        std::vector<std::unique_ptr<Tally>> per(std::max(1, q.T));
        zones(
            a.get(), false, q.T,
            [&](u64 b, const u64* m, int who) {
                auto& g = per[who];
                if (!g)
                    g.reset(new Tally(~0ULL));
                for (int i = 0; i < 64; i++)
                    for (u64 x = m[i]; x; x &= x - 1)
                        add_group(*g, b * Cols::Z + 64 * i + __builtin_ctzll(x), *wide);
            },
            wide);
        Tally::merge(per, o.groups);
    }
    o.docs = t[0];
    if (gc) {
        const Slots S = slots(*gc);
        for (u64 i = 0; i < gn; i++)
            if (t[i + 1])
                o.groups[S.value(i)] += t[i + 1];
    }
    if (!q.k)
        return;
    o.top.clear();
    if (best) {
        if (a)
            rx_take(*a);
        return;
    }
    if (a)
        for (u64 b = a->zones(); o.top.size() < q.k && (b = a->before(b)) != ~0ULL;)
            for (int i = 63; i >= 0; i--)
                for (u64 x = a->w[b * 64 + i]; x && o.top.size() < q.k;) {
                    const int j = 63 - __builtin_clzll(x);
                    x ^= 1ULL << j;
                    o.top.push_back(b * 4096 + 64 * i + j);
                }
}

}  // namespace ilogs_search
