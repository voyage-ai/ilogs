// Runner::number: how many events meet all conditions, when only that is wanted and the sets of all strings are at hand
// (stored, or made from their rows). Zones where only one string occurs give the number from their directory. In the
// others the events of the last string are not made: its events among those of the strings before are counted
// (ZoneSets::hits), and a union is the sum of what each string adds.
#pragma once
#include "index/zone_sets.hpp"
#include "query/runner.hpp"

namespace ilogs_search {

// One string of a condition in a zone: its stored set, or bits
struct ZonePart {
    const Sets::View::At* at = nullptr;
    const u64* w = nullptr;
    u32 n = 0;  // events
};

// The numbers of one zone from its parts. One per thread
struct ZoneSum {
    alignas(64) u64 u[64], t[64], none[64] = {};  // none: zeros, given back as such
    Places a, b;
    u32 all = 4096;
    static constexpr u32 FOLLOW = 24;  // so many places are followed through the steps of a set one by one

    u32 hits(const ZonePart& x, const u64* m, u64* room) {
        return x.w ? ones_of_both(x.w, m) : ZoneSets::hits(*x.at, all, m, b, room);
    }
    void get(const ZonePart& x, u64* m) const {
        if (x.w)
            memcpy(m, x.w, 512);
        else
            ZoneSets::bits(*x.at, 0, all, m);
    }
    // the events of both
    u32 both(const ZonePart* x, const ZonePart* y) {
        if (x->n == all || y->n == all)
            return x->n == all ? y->n : x->n;
        if (y->w)
            std::swap(x, y);
        if (x->w && !y->w && x->n <= FOLLOW) {
            u32 k = 0;
            for (u64 g = nonzero(x->w); g; g &= g - 1) {
                const u32 i = __builtin_ctzll(g);
                for (u64 z = x->w[i]; z; z &= z - 1)
                    a.p[k++] = (u16)(64 * i + __builtin_ctzll(z));
            }
            if (const u64* m = stored_bits(*y))
                return probe(a.p, k, m);
            return ZoneSets::hits_of(a.p, k, *y->at, all, b);
        }
        if (x->w)
            return hits(*y, x->w, t);
        const bool lx = ZoneSets::as_list(*x->at, all), ly = ZoneSets::as_list(*y->at, all);
        if (ly && (!lx || y->n < x->n))
            std::swap(x, y);
        if ((lx || ly) && ZoneSets::places(*x->at, a)) {
            if (lx && ly && ZoneSets::places(*y->at, b)) {  // the shorter one as bits
                const Places &few = a.n < b.n ? a : b, &more = a.n < b.n ? b : a;
                for (u32 i = 0; i < few.n; i++)
                    none[few.p[i] >> 6] |= 1ULL << (few.p[i] & 63);
                const u32 h = probe(more.p, more.n, none);
                for (u32 i = 0; i < few.n; i++)
                    none[few.p[i] >> 6] = 0;
                return h;
            }
            if (const u64* m = stored_bits(*y))
                return probe(a.p, a.n, m);
            if (a.n <= FOLLOW)
                return ZoneSets::hits_of(a.p, a.n, *y->at, all, b);
            get(*y, u);
            return probe(a.p, a.n, u);
        }
        // the bits of the one that would have to be made anyway
        if (stored_bits(*y))
            std::swap(x, y);
        if (const u64* m = stored_bits(*x))
            return hits(*y, m, t);
        if (steps(*x) < steps(*y))
            std::swap(x, y);
        get(*x, u);
        return hits(*y, u, t);
    }
    // adds the events of x to u; returns how many are new
    u32 add(const ZonePart& x, bool last) {
        if (last)
            return x.n - hits(x, u, t);
        // event by event only if they are few or their bits take several steps
        if (!x.w && ZoneSets::as_list(*x.at, all) && (x.at->n > 1 || x.n <= Sets::SHORT) &&
            ZoneSets::places(*x.at, a)) {
            u32 have = 0;
            for (u32 i = 0; i < a.n; i++) {
                u64& w = u[a.p[i] >> 6];
                const u32 j = a.p[i] & 63;
                have += w >> j & 1;
                w |= 1ULL << j;
            }
            return a.n - have;
        }
        const u64* m = bits_of(x, t);
        __m512i c = _mm512_setzero_si512();
        for (int i = 0; i < 64; i += 8) {
            const __m512i p = _mm512_loadu_si512(m + i), q = _mm512_load_si512(u + i);
            c = _mm512_add_epi64(c, _mm512_popcnt_epi64(_mm512_andnot_si512(q, p)));
            _mm512_store_si512(u + i, _mm512_or_si512(p, q));
        }
        return (u32)_mm512_reduce_add_epi64(c);
    }
    const u64* bits_of(const ZonePart& x, u64* room) const {
        if (x.w)
            return x.w;
        if (const u64* m = stored_bits(x))
            return m;
        get(x, room);
        return room;
    }
    // events that are in one of x[0, nx) and in none of y[0, ny); the order of x changes
    u32 one_of(ZonePart* x, u32 nx, const ZonePart* y, u32 ny) {
        if (nx == 1 && !ny)
            return x[0].n;
        if (nx == 1 && ny == 1)
            return x[0].n - both(x, y);
        for (u32 i = 1; i < nx; i++)  // the most events first: their number is known
            for (u32 j = i; j && x[j].n > x[j - 1].n; j--)
                std::swap(x[j], x[j - 1]);
        if (nx == 2 && !ny)
            return x[0].n + x[1].n - both(x, x + 1);
        u32 i = 0, c = 0;
        if (ny) {
            get(y[0], u);
            for (u32 j = 1; j < ny; j++)
                add(y[j], false);
        } else {
            get(x[0], u);
            c = x[0].n;
            i = 1;
        }
        for (; i < nx; i++)
            c += add(x[i], i + 1 == nx);
        return c;
    }

private:
    const u64* stored_bits(const ZonePart& x) const {
        const Sets::View::At& a = *x.at;
        const u32 c = a.e[0] & 8191;
        return a.n == 1 && std::min(c, all - c) > Sets::FEW ? (const u64*)a.p[0] : nullptr;
    }
    static int steps(const ZonePart& x) { return x.at->n; }
};

// Several conditions that must hold, or a filter: the bits of a zone. false: none are left
inline bool Runner::zone_bits(ZoneSum& S, const std::vector<std::vector<ZonePart>>& P, size_t yes, u64* m) const {
    alignas(64) u64 o[64];
    for (size_t i = 0; i < P.size(); i++) {
        if (P[i].empty())
            continue;  // of those that must not occur: an op that must has a part in every zone that is looked at
        const u64* x;
        if (P[i].size() == 1)
            x = S.bits_of(P[i][0], o);
        else {
            S.get(P[i][0], S.u);
            for (size_t j = 1; j < P[i].size(); j++)
                S.add(P[i][j], false);
            x = S.u;
        }
        for (int j = 0; j < 64; j += 8) {
            const __m512i a = _mm512_loadu_si512(x + j), b = _mm512_loadu_si512(m + j);
            _mm512_storeu_si512(m + j, i < yes ? _mm512_and_si512(a, b) : _mm512_andnot_si512(a, b));
        }
        if (!nonzero(m))
            return false;
    }
    return true;
}

// The number of events that meet ops; filter: only those of [d0, d1) (a filter on fields is not for this)
inline u64 Runner::number(const std::vector<Op*>& ops, bool filter) const {
    const Filt& f = q.f;
    if (f.d1 <= f.d0)
        return 0;
    const u64 nz = (n + Cols::Z - 1) / Cols::Z, z0 = filter ? f.d0 / Cols::Z : 0,
              z1 = filter ? (f.d1 - 1) / Cols::Z : nz - 1, words = nz / 64 + 1;
    std::vector<const Op*> order;  // those that must hold first
    size_t yes = 0, views = 0;
    for (int no = 0; no < 2; no++)
        for (auto* o : ops)
            if (o->no == no) {
                order.push_back(o);
                yes += !no;
                views += o->v.size();
            }
    // the zones where every condition can hold
    std::vector<u64> may(words + 1, 0), one(words + 1);
    std::fill(may.begin() + (z0 >> 6), may.begin() + (z1 >> 6) + 1, ~0ULL);
    may[z0 >> 6] &= ~0ULL << (z0 & 63);
    may[z1 >> 6] &= ~0ULL >> (63 - (z1 & 63));
    for (size_t i = 0; i < yes; i++) {
        std::fill(one.begin(), one.end(), 0);
        for (auto& y : order[i]->v)
            y.zones(z0, z1 + 1, one.data());
        if (order[i]->s) {
            const u8* z = order[i]->s->z.data();
            for (u64 b = 0; b < nz; b += 64) {
                const __mmask64 in = nz - b >= 64 ? ~0ULL : (1ULL << (nz - b)) - 1;
                const __m512i x = _mm512_maskz_loadu_epi8(in, z + b);
                one[b >> 6] |= _mm512_test_epi8_mask(x, x);
            }
        }
        for (u64 w = 0; w < words; w++)
            may[w] &= one[w];
    }
    std::vector<u32> v;
    size_t k = 0;
    for (u64 x : may)
        k += __builtin_popcountll(x);
    v.reserve(k);
    for (u64 w = 0; w < words; w++)
        for (u64 x = may[w]; x; x &= x - 1)
            v.push_back((u32)(64 * w + __builtin_ctzll(x)));
    std::atomic<u64> left{0};
    constexpr size_t AHEAD = 4;
    const size_t work = v.size() * (views + 1);
    const int T = work < cost::ZONES_ONE_THREAD ? 1 : (int)std::min<size_t>(q.T, 1 + work / cost::ZONES_PER_THREAD);
    const size_t JOB = T > 1 ? 128 : std::max<size_t>(1, v.size());
    par(T, (v.size() + JOB - 1) / JOB, [&](size_t job, int) {
        std::vector<ZoneAt> at;
        at.reserve(views);
        for (auto* o : order)
            for (auto& y : o->v)
                at.emplace_back(y);
        std::vector<Sets::View::At> ring(views * 8);
        std::vector<std::vector<ZonePart>> P(order.size());
        ZoneSum S;
        u64 sum = 0;
        const size_t e = std::min(v.size(), job * JOB + JOB);
        const auto look = [&](size_t i) {
            if (i >= e)
                return;
            Sets::View::At* a = &ring[(i & 7) * views];
            for (auto& y : at)
                y.find(v[i], *a++);
            for (auto* o : order)
                if (o->s && o->s->z[v[i]])
                    for (int j = 0; j < 64; j += 8)
                        hint(&o->s->w[v[i] * 64 + j]);
        };
        for (size_t i = job * JOB; i < std::min(e, job * JOB + AHEAD); i++)
            look(i);
        for (size_t i = job * JOB; i < e; i++) {
            look(i + AHEAD);
            const u64 b = v[i];
            S.all = (u32)std::min<u64>(Cols::Z, n - b * Cols::Z);
            const Sets::View::At* a = &ring[(i & 7) * views];
            for (size_t j = 0; j < order.size(); j++) {
                P[j].clear();
                for (size_t y = 0; y < order[j]->v.size(); y++, a++)
                    if (const u32 c = ZoneSets::count(*a))
                        P[j].push_back({a, nullptr, c});
                if (order[j]->s && order[j]->s->z[b]) {
                    const u64* w = &order[j]->s->w[b * 64];
                    P[j].push_back({nullptr, w, ones(w)});
                }
            }
            const bool whole = !filter || (b * Cols::Z >= f.d0 && b * Cols::Z + S.all <= f.d1);
            if (whole && yes == 1 && order.size() <= 2) {
                const bool no = order.size() == 2;
                sum += S.one_of(P[0].data(), (u32)P[0].size(), no ? P[1].data() : nullptr, no ? (u32)P[1].size() : 0);
                continue;
            }
            if (whole && yes == 2 && P[0].size() == 1 && P[1].size() == 1 && (order.size() == 2 || P[2].empty()) &&
                order.size() <= 3) {
                sum += S.both(&P[0][0], &P[1][0]);
                continue;
            }
            alignas(64) u64 m[64];
            every(b, m);
            if (!whole)
                within(b, f.d0, f.d1, m);
            if (zone_bits(S, P, yes, m))
                sum += ones(m);
        }
        left.fetch_add(sum, std::memory_order_relaxed);
    });
    return left;
}

// clears the bits of zone b that are not of events [lo, hi)
inline void Runner::within(u64 b, u64 lo, u64 hi, u64* m) {
    for (u64 j = 0; j < 64; j++) {
        const u64 d = b * Cols::Z + 64 * j;
        if (d + 64 <= lo || d >= hi) {
            m[j] = 0;
            continue;
        }
        if (d < lo)
            m[j] &= ~0ULL << (lo - d);
        if (d + 64 > hi)
            m[j] &= ~0ULL >> (d + 64 - hi);
    }
}

}  // namespace ilogs_search
