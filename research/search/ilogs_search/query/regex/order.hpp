// Runner, strings that must follow each other inside an event: the pieces of an alternative of an expression, checked
// on sets of events.
#pragma once
#include "core/switches.hpp"
#include "query/runner.hpp"
#include "query/routes/lists.hpp"

namespace ilogs_search {

inline bool Runner::segments(const RxAlts& A, const RxAlts::Alt& a, std::vector<Seg>& o) const {
    for (auto& [x, gap] : a.segs) {
        Seg y;
        y.gap = gap;
        A.name(x, y.name);
        y.rx = std::make_shared<Rx>(*q.rx, A.T, x, s.h.C);
        if (!y.rx->fw || y.rx->behind)
            return false;
        y.lit = std::make_shared<RxLit>();
        if (!y.lit->open(y.rx->T, y.rx->T.root, s.h.C))
            y.lit = nullptr;
        RxGate r;
        r.open(*G, y.rx->T, 0, y.rx->pairs);
        y.g = Gate(s, *G, {}, {});
        if (r.never || (r.on && r.rest.empty())) {
            y.g.on = true;
            y.g.rx = std::move(r);
        }
        o.push_back(std::move(y));
    }
    return !o.empty();
}

inline std::vector<u32> Runner::list(const EvSet& a) {
    std::vector<u32> d;
    for (u64 b = 0; b < a.zones(); b++)
        if (a.z[b])
            for (u64 j = b * 64; j < b * 64 + 64; j++)
                for (u64 y = a.w[j]; y; y &= y - 1)
                    d.push_back((u32)(j * 64 + __builtin_ctzll(y)));
    return d;
}

inline std::vector<u32> Runner::gather(Work& w) {
    std::vector<u32> o;
    for (auto& x : w.own) {
        o.insert(o.end(), x.good.begin(), x.good.end());
        x.good.clear();
    }
    std::sort(o.begin(), o.end());
    return o;
}

// zones of the lists and the first event in each
inline std::vector<std::pair<u32, u32>> Runner::zones_of(const std::vector<u32>& d) const {
    std::vector<std::pair<u32, u32>> zs;
    for (size_t i = 0; i < d.size(); i++)
        if (!i || d[i] >= G->first[zs.back().first + 1])
            zs.push_back({(u32)G->zone_of(d[i]), (u32)i});
    return zs;
}

// A.*A is known from the number of rows of A in an event, without its text: takes those that match out of a, which
// it returns, and those that do not. Not when there are many more rows than events
inline EvSet::P Runner::repeats(const std::vector<Seg>& segs, EvSet& a) const {
    std::vector<BSet> v, w;
    if (!s.row_events || segs.size() < 2)
        return nullptr;
    for (size_t i = 0; i < segs.size(); i++) {
        if (segs[i].gap)
            return nullptr;
        auto& x = i ? w : v;
        x.clear();
        if (!RxFixed::flat(segs[i].rx->T, segs[i].rx->T.root, x) || (i && !(v == w)))
            return nullptr;
    }
    RxCover c;
    try {
        c.run(s, segs[0].rx->T, segs[0].rx->T.root, 4000, 1, q.T);
    } catch (const std::length_error&) {
        return nullptr;
    }
    if (!rx_few() && c.ny + c.nr > 40 * size(a))
        return nullptr;
    if (!c.rest.empty())
        c.follow(s, [&](u32 d) { return a.has(d); }, q.T);
    const u32 need = (u32)segs.size(), sure = (need - 1) * (RxFixed::overlaps(v) + 1) + 1;
    if (sure > 255)
        return nullptr;
    EvSet::P y = EvSet::get(n);  // fewer rows than sure: they may overlap
    const bool trace = switches().trace;
    if (trace)
        fprintf(stderr, "repeats (%lu rows), ", c.ny);
    rows_per_event(s, merged(c.yes), a, q.T, [&](u64 z, const u8* k) {
        u64 any = 0;
        for (u64 i = 0; i < 64; i++) {
            const __m512i r = _mm512_loadu_si512(k + 64 * i);
            u64& b = a.w[z * 64 + i];
            const u64 g = b & _mm512_cmpge_epu8_mask(r, _mm512_set1_epi8((char)sure));
            y->w[z * 64 + i] = g;
            any |= g;
            b &= ~g & _mm512_cmpge_epu8_mask(r, _mm512_set1_epi8((char)need));
        }
        y->z[z] = any != 0;
    });
    return y;
}

// out(d) for the events of zone z whose parts are in m that hold the pieces in this order; sure: pieces (bits) that
// all of these events hold
template <class F>
inline void Runner::walk(const std::vector<Seg>& segs, Work& W, int who, u64 z, u64* m, u32 sure, F out) const {
    const u64* st = G->starts + z * GW;
    const bool raw = !s.text.z;
    auto& o = W.own[who];
    if (!o.f) {
        o.f.reset(new RxWalk);
        o.f->tally = W.tally;
        for (auto& x : segs) {
            o.g.push_back(x.g);
            o.f->add(x.rx->T, *x.rx->fw, x.gap, x.lit);
        }
    }
    for (auto& g : o.g) {
        g.st = st;
        if (g.on && !g.zone(z, m))
            return;
    }
    auto& c = o.c;
    c.clear();
    {
        u64 d = G->first[z];
        for (u32 w = 0; w < GW; d += __builtin_popcountll(st[w++]))
            for (u64 x = m[w]; x; x &= x - 1)
                c.push_back({d + __builtin_popcountll(st[w] & ((x & -x) - 1)), (u32)(64 * w + __builtin_ctzll(x))});
    }
    RxWalk& f = *o.f;
    f.sure = sure;
    const size_t k = c.size();
    if (raw)
        for (size_t i = 0; i < std::min<size_t>(k, 24); i++)
            __builtin_prefetch(&s.doc_start[c[i].d]);
    const auto spans = [&](size_t i, u32 y, u64 len) -> const RxGate::Spans& {
        auto& x = f.at[y];
        if (!o.g[y].on)
            x.assign(1, {0, len});
        else
            o.g[y].rx.spans(c[i].d, c[i].u, o.g[y].end(c[i].u), len, G->h->part, x);
        return x;
    };
    // the text of the events ahead: where it is, the parts to read first, and their first bytes into the cache
    const auto& B = s.text.base;
    size_t b = 0;
    const u32 K = (u32)segs.size();
    const bool pair = f.pair();
    const auto ahead = [&](size_t i) {
        auto& x = f.next[i % RxWalk::AHEAD];
        const u64 d = c[i].d, a = s.doc_start[d] + 1;
        x.p = nullptr;
        if (d + 1 >= n)
            return;
        x.len = s.doc_start[d + 1] - a;
        if (a < B[b] || a >= B[b + 1])
            b = std::upper_bound(B.begin(), B.end(), a) - B.begin() - 1;
        if (a + x.len > B[b + 1])
            return;
        x.p = s.text.addr(a);
        const bool back = f.back();
        x.one = pair && o.g[0].end(c[i].u) == c[i].u + 1;
        u64 p = 0, z = x.len;
        if (!x.one) {
            x.y = back ? K - 1 : 0;
            spans(i, x.y, x.len);
            x.at.swap(f.at[x.y]);
            const auto& S = x.at;
            if (S.empty())
                return;
            p = back ? S.back().first : S[0].first;
            z = back ? S.back().second : S[0].second;
        }
        u64 e = z;
        if (back)
            p = std::max(p, z > f.pre ? z - f.pre : 0);
        else
            e = std::min(z, p + f.pre);
        if (p < e)
            for (const u8* y = (const u8*)((u64)(x.p + p) & ~63ULL); y < x.p + e; y += 64)
                __builtin_prefetch(y);
    };
    if (raw)
        for (size_t i = 0; i < std::min<size_t>(k, 6); i++)
            ahead(i);
    for (size_t i = 0; i < k; i++) {
        if (raw) {
            if (i + 24 < k)
                __builtin_prefetch(&s.doc_start[c[i + 24].d]);
            if (i + 6 < k)
                ahead(i + 6);
        }
        auto& x = f.next[i % RxWalk::AHEAD];
        const bool have = raw && x.p;
        u64 len = x.len;
        const u8* p = have ? x.p : text(c[i].d, len, o.t);
        const auto where = [&](u32 y) -> const RxGate::Spans& {
            return have && y == x.y ? x.at : spans(i, y, len);
        };
        f.choose();
        if (have && x.one ? f.one(p, len) : f.back() ? f.backward(p, len, where) : f.forward(p, len, where))
            out(c[i].d);
    }
}

inline std::vector<u32> Runner::in_order(const std::vector<Seg>& segs, const std::vector<u32>& d, Work& W,
                                         u32 sure) const {
    for (auto& x : segs)
        if (x.g.rx.never)
            return {};
    const auto zs = zones_of(d);
    const int U = d.size() < 16 ? 1 : q.T;
    if (W.own.size() < (size_t)U)
        W.own.resize(U);
    par(U, zs.size(), [&](size_t j, int who) {
        auto& o = W.own[who];
        const u64 z = zs[j].first, *st = G->starts + z * GW;
        const size_t i0 = zs[j].second, i1 = j + 1 < zs.size() ? zs[j + 1].second : d.size();
        Gate::Map m{};
        u64 at = G->first[z];
        u32 w = 0;
        for (size_t i = i0; i < i1; i++) {
            for (u32 k; d[i] >= at + (k = __builtin_popcountll(st[w])); w++)
                at += k;
            m[w] |= _pdep_u64(1ULL << (d[i] - at), st[w]);
        }
        walk(segs, W, who, z, m.data(), sure, [&](u64 x) { o.good.push_back((u32)x); });
    });
    return gather(W);
}

// f(zone, thread, put) for the zones of the lists with events of a; put(event), in ascending order, adds one to o
template <class F> inline void Runner::put_zones(const EvSet& a, EvSet& o, int T, F f) const {
    std::vector<u32> v;
    for (u64 z = 0; z < G->h->nz; z++) {
        const u64 x = G->first[z], e = G->first[z + 1];
        bool any = false;
        for (u64 b = x / EvSet::Z; x < e && b <= (e - 1) / EvSet::Z && !any; b++)
            any = a.z[b];
        if (any)
            v.push_back((u32)z);
    }
    if (v.size() > 256)
        for (size_t i = 0; i < 32; i++)
            std::swap(
                v[i],
                v[i * (v.size() / 32)]);  // events of all ages first: what is learned on them holds for the others
    par(T, v.size(), [&](size_t j, int who) {
        u64 at = ~0ULL, w = 0;
        const auto end = [&] {
            if (w) {
                __atomic_fetch_or(&o.w[at], w, __ATOMIC_RELAXED);
                __atomic_store_n(&o.z[at / 64], (u8)1, __ATOMIC_RELAXED);
            }
        };
        f((u64)v[j], who, [&](u64 d) {
            if (d >> 6 != at) {
                end();
                at = d >> 6;
                w = 0;
            }
            w |= 1ULL << (d & 63);
            return true;
        });
        end();
    });
}

inline void Runner::in_order(const std::vector<Seg>& segs, const EvSet& a, Work& W, u32 sure, EvSet& out) const {
    for (auto& x : segs)
        if (x.g.rx.never)
            return;
    const int T = q.T;
    if (W.own.size() < (size_t)T)
        W.own.resize(T);
    put_zones(a, out, T, [&](u64 z, int who, auto put) {
        const u64 *st = G->starts + z * GW, d0 = G->first[z];
        Gate::Map m;
        u64 any = 0, c = 0;
        for (u32 w = 0; w < GW; w++) {
            const u64 d = d0 + c;
            const u32 k = d & 63;
            u64 x = a.w[d >> 6] >> k;
            if (k)
                x |= a.w[(d >> 6) + 1] << (64 - k);
            any |= m[w] = _pdep_u64(x, st[w]);
            c += __builtin_popcountll(st[w]);
        }
        if (any)
            walk(segs, W, who, z, m.data(), sure, put);
    });
}

// those that meet the alternatives in P.open (none: the whole expression)
inline void Runner::make(Work& W) const {
    if (!W.made) {
        W.made = true;
        Query& r = W.r;
        r.re = q.re;
        r.rx = q.rx;
        if (!P.open.empty()) {
            r.rx = std::make_shared<Rx>(*q.rx, P.A.T, P.A.T.alt(P.open), s.h.C);
            if (!r.rx->ok)
                r.rx = q.rx;
        }
        r.re_implies = true;
        r.count = true;
        r.f.finish(n);
        W.R.reset(new Runner(s, C, r, G));
        RxGate x;
        if (G && G->h && r.rx->fw)
            x.open(*G, r.rx->T, r.rx->behind, r.rx->pairs);
        W.gate = Gate(s, G ? *G : NOGRAMS, {}, {});
        if (x.never || (x.on && x.rest.empty())) {
            W.gate.on = true;
            W.gate.rx = std::move(x);
        }
    }
}

inline std::vector<u32> Runner::holds(const std::vector<u32>& d, Work& W) const {
    make(W);
    if (W.gate.rx.never)
        return {};
    const int U = d.size() < 16 ? 1 : q.T;
    if (W.own.size() < (size_t)U)
        W.own.resize(U);
    const Runner& R = *W.R;
    if (W.gate.on) {
        const auto zs = zones_of(d);
        EvSet::P b = EvSet::get(n);
        for (u32 x : d)
            b->add(x);
        const u64* bits = b->w.data();
        par(U, zs.size(), [&](size_t j, int who) {
            auto& w = W.own[who];
            if (w.g.empty())
                w.g.push_back(W.gate);
            if (R.cands(w.g[0], zs[j].first, 0, n, w.c, bits))
                R.check(w.g[0], w.c, -1, true, w.t, 1e300, [&](u64 x) {
                    w.good.push_back((u32)x);
                    return true;
                });
        });
        for (u32 x : d) {
            b->w[x >> 6] = 0;
            b->z[x >> 12] = 0;
        }
    } else
        par(U, (d.size() + 7) / 8, [&](size_t i, int who) {
            for (size_t j = i * 8; j < std::min(d.size(), i * 8 + 8); j++) {
                if (j + 8 < d.size())
                    __builtin_prefetch(&s.doc_start[d[j + 8]]);
                if (R.text_ok(d[j], -1, W.own[who].t))
                    W.own[who].good.push_back(d[j]);
            }
        });
    return gather(W);
}

inline void Runner::holds(const EvSet& a, Work& W, EvSet& out) const {
    make(W);
    if (W.gate.rx.never)
        return;
    const int T = q.T;
    if (W.own.size() < (size_t)T)
        W.own.resize(T);
    const Runner& R = *W.R;
    if (!W.gate.on || s.text.z) {
        for (u32 x : holds(list(a), W))
            out.add(x);
        return;
    }
    const RxNfa& N = *R.q.rx->fw;
    const auto& B = s.text.base;
    put_zones(a, out, T, [&](u64 z, int who, auto put) {
        auto& w = W.own[who];
        if (w.g.empty()) {
            w.g.push_back(W.gate);
            w.next.resize(8);
        }
        auto& g = w.g[0];
        if (!w.t.dfa)
            w.t.dfa = Shared<RxDfa>::take(R.dfas, T, N);
        auto& c = w.c;
        if (!R.cands(g, z, 0, n, c, a.w.data()))
            return;
        std::reverse(c.begin(), c.end());
        const size_t k = c.size();
        size_t b = 0;
        const auto ahead = [&](size_t i) {
            auto& x = w.next[i % 8];
            const u64 d = c[i].d, e = s.doc_start[d] + 1;
            x.p = nullptr;
            if (d + 1 >= n)
                return;
            x.len = s.doc_start[d + 1] - e;
            if (e < B[b] || e >= B[b + 1])
                b = std::upper_bound(B.begin(), B.end(), e) - B.begin() - 1;
            if (e + x.len > B[b + 1])
                return;
            x.p = s.text.addr(e);
            g.rx.spans(d, c[i].u, g.end(c[i].u), x.len, G->h->part, x.at, &x.to);
            if (x.at.empty())
                return;
            const u8 *y = (const u8*)((u64)(x.p + x.at[0].first) & ~63ULL),
                     *q = x.p + std::min(x.at[0].second, x.at[0].first + 768);
            for (; y < q; y += 64)
                __builtin_prefetch(y);
        };
        for (size_t i = 0; i < std::min<size_t>(k, 24); i++)
            __builtin_prefetch(&s.doc_start[c[i].d]);
        for (size_t i = 0; i < std::min<size_t>(k, 6); i++)
            ahead(i);
        for (size_t i = 0; i < k; i++) {
            if (i + 24 < k)
                __builtin_prefetch(&s.doc_start[c[i + 24].d]);
            if (i + 6 < k)
                ahead(i + 6);
            auto& x = w.next[i % 8];
            bool ok = false;
            if (!x.p)
                ok = R.text_ok(c[i].d, -1, w.t);
            else
                for (auto& y : x.at)
                    if (R.rx_run(*w.t.dfa, x.p, y.first, y.second, x.len, x.to, w.t.seen)) {
                        ok = true;
                        break;
                    }
            if (ok)
                put(c[i].d);
        }
    });
}

}  // namespace ilogs_search
