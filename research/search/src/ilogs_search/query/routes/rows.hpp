// Runner, the route through the rows of the strings: their events from rows.bin or by locating, the newest first
// by reading back (back) or from the rows (from_rows), and the newest events by fields alone.
#pragma once
#include "query/runner.hpp"

namespace ilogs_search {

inline bool Runner::rows(const std::string& x, u64& lo, u64& hi) const {
    if (q.rows)
        if (const auto i = q.rows->find(x); i != q.rows->end()) {
            lo = i->second.first;
            hi = i->second.second;
            return lo < hi;
        }
    std::tie(lo, hi) = s.find((const u8*)x.data(), x.size());
    return lo < hi;
}

// The rows of several strings into q.rows, those that are not there yet: their searches take turns, so that their
// waits for memory overlap. numbers: gets the records of those that listed.bin has, if it is in memory
inline void Runner::look_up(const Strs& x, std::vector<std::pair<const std::string*, u32>>* numbers) const {
    if (!q.rows || x.size() < 2)
        return;
    std::vector<const std::string*> v;
    for (auto& y : x)
        if (!y.empty() && !q.rows->count(y))
            v.push_back(&y);
    const auto drop = [&] {  // those that are known now
        v.erase(std::remove(v.begin(), v.end(), nullptr), v.end());
    };
    const auto fits = [&](const std::string* y) {
        return s.listed && Listing::fits((const u8*)y->data(), y->size());
    };
    if (s.starts && !g_on_disk) {  // the common ones
        s.listed_of(
            v.size(), [&](size_t i) { return std::make_pair((const u8*)v[i]->data(), fits(v[i]) ? v[i]->size() : 0); },
            false,
            [&](size_t i, const Listing::Hit& x) {
                q.rows->emplace(*v[i], std::make_pair(x.lo, x.hi));
                if (numbers)
                    numbers->push_back({v[i], x.record});
                v[i] = nullptr;
            });
        drop();
    } else if (s.listed) {  // and those that listed.bin tells to be nowhere
        std::vector<Listing::Coded> code;
        std::vector<Listing::End> at;
        std::vector<size_t> of;
        for (size_t i = 0; i < v.size(); i++)
            if (fits(v[i])) {
                const u8* const p = (const u8*)v[i]->data();
                if (g_on_disk)
                    s.listed.ask(p, v[i]->size());
                code.emplace_back(*s.listed.h, p, (u32)v[i]->size());
                of.push_back(i);
            }
        for (auto& c : code)
            at.emplace_back(c, 0);
        if (!at.empty())
            s.listed.look(at.data(), (u32)at.size());
        for (size_t i = 0; i < at.size(); i++) {
            Listing::Hit x = at[i].hit;
            if (!x.found)
                Listing::around(at[i].page, at[i].at, x);
            const std::string*& y = v[of[i]];
            if (x.found || x.lo >= x.hi) {
                q.rows->emplace(*y, x.found ? std::make_pair(x.lo, x.hi) : std::pair<u64, u64>(0, 0));
                y = nullptr;
            }
        }
        drop();
    }
    size_t i = 0;
    run_tasks(
        16, false,
        [&](Task& t) {
            if (i >= v.size())
                return false;
            t = Task{&s, (const u8*)v[i]->data(), (u32)v[i]->size(), false, 0, 0, i};
            i++;
            return true;
        },
        [&](const Task& t) { q.rows->emplace(*v[t.out], std::make_pair(t.lo, t.hi)); });
}

// of string i of the driving clause
inline bool Runner::rows(int i, u64& lo, u64& hi) const {
    const One& g = got[i];
    if (g.H.hi > g.H.lo) {
        lo = g.H.lo;
        hi = g.H.hi;
        return true;
    }
    if (!g.H.direct && !g.common())
        return false;
    return rows(D()[i], lo, hi);
}

// documents of the driving clause, all of them, sorted from the newest; or else in any order and with repeats
inline std::vector<u64> Runner::locate_docs(bool in_order) const {
    std::vector<u64> d;
    std::vector<u32> p;
    if (drv == ROWS) {
        s.docs_bag(found.data(), found.size(), p);
        d.assign(p.begin(), p.end());
    } else {
        std::vector<Shard::Span> rows_of;  // read together, as the waits then overlap
        for (size_t i = 0; i < D().size(); i++)
            if (occ[i]) {
                Shard::Hits tmp;
                const bool unknown = got[i].common() && got[i].H.lo == got[i].H.hi;  // only the tree answered
                if (unknown)
                    rows((int)i, tmp.lo, tmp.hi);
                const Shard::Hits& H = unknown ? tmp : got[i].H;
                if (H.direct) {
                    s.docs_of(H, d);
                    continue;
                }
                rows_of.push_back({H.lo, H.hi});
            }
        if (!rows_of.empty()) {
            s.docs_bag(rows_of.data(), rows_of.size(), p);
            d.insert(d.end(), p.begin(), p.end());
        }
    }
    if (in_order)
        newest_first(d);
    return d;
}

// newest matches before document `from`: reading events back, checking the fields first. false: budget (bytes of
// text, or fields at 16 bytes each) used up
// On a disk: the texts of the events a + i whose bits i are in the words before in[to], from the last one down, about
// `most` bytes. Returns the word from which on they are asked for
inline u32 Runner::ask_words(u64 a, const u64* in, u32 to, u64 most) const {
    if (s.text.z || s.text.parts.size() != 1)
        return 0;
    Round r;
    const u32 w = most > LONG_READ ? 0 : to - 1;
    u64 bytes = 0;
    for (u32 i = w; i < to; i++)
        for (u64 x = in[i]; x; x &= x - 1)
            r.add(&s.doc_start[a + 64 * i + __builtin_ctzll(x)], 16);
    r.send();
    while (to > w && bytes < most) {
        to--;
        for (u64 x = in[to]; x; x &= x - 1) {
            const u64 d = a + 64 * to + __builtin_ctzll(x), at = s.doc_start[d],
                      len = std::min((d + 1 < n ? s.doc_start[d + 1] : s.h.n) - at, LONG_READ);
            r.add(s.text.addr(at), len);
            bytes += len;
        }
    }
    r.send();
    return to;
}
inline bool Runner::back(u64& from, std::vector<u64>& out, int most, double budget) const {
    double used = 0;
    const u64 stop = q.f.d0;
    if (C.n && q.all.empty() && q.none.empty() && !q.re && !q.fz) {  // only fields: 4096 events at once
        for (u64 z = from > stop ? (from - 1) / Cols::Z + 1 : 0; z-- > stop / Cols::Z && out.size() < q.k;) {
            if (!q.f.zone_may(z))
                continue;
            u64 m[64];
            every(z, m);
            if (!q.f.mask(z, m))
                continue;
            for (int i = 63; i >= 0; i--)
                for (u64 x = m[i]; x && out.size() < q.k;) {
                    const int j = 63 - __builtin_clzll(x);
                    x ^= 1ULL << j;
                    const u64 d = z * Cols::Z + 64 * i + j;
                    if (d < from && d >= stop && d < q.f.d1)
                        out.push_back(d);
                }
        }
        from = stop;
        return true;
    }
    const double t0 = g_on_disk ? now() : 0;
    while (from > stop && out.size() < q.k) {
        if (g_on_disk)  // the budget is meant for texts in memory: the time counts too
            used = std::max(used, (now() - t0) / cost::BACK_BYTE_S * most);
        if (used > budget)
            return false;
        const int T = used > 1e5 ? most : 1;  // threads only after about 50 us
        const int pieces = T == 1       ? 1
                           : used > 1e6 ? 8 * T
                                        : T;  // small pieces, so that no thread waits long for the last one
        std::vector<u64> cut{from};
        for (int i = 0; i < pieces && cut.back() > stop; i++) {
            u64 e = cut.back(), z = (e - 1) / Cols::Z;
            if (C.n)
                while (z * Cols::Z > stop && !q.f.zone_may(z))
                    z--;
            e = std::min(e, (z + 1) * Cols::Z);
            if (e != cut.back()) {
                if (cut.size() > 1)
                    break;
                from = e;
                cut[0] = e;
            }
            cut.push_back(std::max(stop, e > 1024 ? std::max(z * Cols::Z, e - 1024) : 0));
        }
        const int m = (int)cut.size() - 1;
        std::vector<std::vector<u64>> hit(m);
        std::vector<double> u(m, 0);
        parallel_for(T, m, 1, [&](int i, int, int) {
            Th t;
            const u64 a = cut[i + 1], e = std::min(cut[i], q.f.d1);
            u[i] = (cut[i] - a) / 16;
            u64 in[66];
            if (e <= a || !q.f.bits(a, (u32)(e - a), in))
                return;
            u32 asked = (u32)(e - a + 63) / 64;  // on a disk: the texts from this word on, more the further it goes
            for (u32 w = asked; w-- > 0;) {
                if (g_on_disk && w < asked && in[w])
                    asked = ask_words(a, in, w + 1, std::clamp<u64>(used, LONG_READ, 16 * LONG_READ));
                for (u64 x = in[w]; x;) {
                    const int j = 63 - __builtin_clzll(x);
                    x ^= 1ULL << j;
                    const u64 d = a + 64 * w + j;
                    u[i] += 216 + (d + 1 < n ? s.doc_start[d + 1] : s.text.end()) - s.doc_start[d];
                    if (text_ok(d, -1, t)) {
                        hit[i].push_back(d);
                        if (T == 1 && out.size() + hit[i].size() >= q.k)
                            return;
                    }
                }
            }
        });
        for (int i = 0; i < m; i++) {
            used += u[i] / std::min(m, T);
            for (u64 d : hit[i])
                if (out.size() < q.k)
                    out.push_back(d);
        }
        from = cut.back();
    }
    return true;
}

// the newest events before `from` that pass the filter, when there is no other condition: up to 4096 at once
inline void Runner::newest_fields(u64 from, std::vector<u64>& out, const size_t most) const {
    constexpr u64 Z = Cols::Z;
    const u64 lo = q.f.d0;
    from = std::min(from, q.f.d1);
    const double t0 = now();
    const auto down = [&](u64 z) {
        if (C.n)
            while (z * Z > lo && !q.f.zone_may(z))
                z--;
        return z;
    };
    const auto take = [&](u64 a, u64 e, std::vector<u64>& o, size_t k) {
        u64 m[66];
        if (!q.f.bits(a, (u32)(e - a), m))
            return;
        for (u32 w = (u32)(e - a + 63) / 64; w-- > 0;)
            for (u64 x = m[w]; x;) {
                if (o.size() >= k)
                    return;
                const int j = 63 - __builtin_clzll(x);
                x ^= 1ULL << j;
                o.push_back(a + 64 * w + j);
            }
    };
    for (u64 w = 128, turn = 1; from > lo && out.size() < most; w = std::min(4 * w, Z), turn++) {
        const u64 z = down((from - 1) / Z), e = std::min(from, (z + 1) * Z);
        from = std::max({lo, z * Z, e > w ? (e - w) / 64 * 64 : 0});
        if (from < e)
            take(from, e, out, most);
        if (q.T > 1 && turn % 32 == 0 && now() - t0 > 2e-4)
            break;
    }
    for (size_t jobs = q.T; from > lo && out.size() < most;
         jobs = std::min<size_t>(4 * jobs, 1024)) {  // many threads, once it takes long: 16 zones each
        std::vector<u32> v;
        while (from > lo && v.size() < 16 * jobs) {
            const u64 z = down((from - 1) / Z);
            v.push_back((u32)z);
            from = std::max(lo, z * Z);
        }
        const size_t nj = (v.size() + 15) / 16, want = most - out.size();
        std::vector<std::vector<u64>> hit(nj);
        const u64 top = out.empty() ? q.f.d1 : out.back();
        par(q.T, nj, [&](size_t i, int) {
            for (size_t j = i * 16; j < std::min(v.size(), i * 16 + 16); j++) {
                const u64 a = std::max(lo, v[j] * Z), e = std::min(top, (v[j] + 1) * Z);
                if (a < e)
                    take(a, e, hit[i], want);
            }
        });
        for (auto& h : hit)
            for (u64 d : h)
                if (out.size() < most)
                    out.push_back(d);
    }
}

inline bool Runner::from_rows(Rows& S, const std::vector<std::pair<u64, u64>>& R, u64 from, std::vector<u64>& out,
                              int T, double budget) const {
    if (!s.newest.of64)
        return false;  // no mx.bin
    typedef Rows::It It;
    auto& h = S.h;
    auto &found = S.found, &seen = S.seen;
    size_t& batch = S.batch;
    const double t0 = now();
    const size_t want = q.k - out.size();
    if (!S.begun) {
        u64 blocks = 0;
        for (auto& x : R)
            blocks += (x.second - x.first) / 4096;
        if (blocks * 1e-8 + R.size() * 2e-7 > budget)
            return false;
        S.begun = true;
        batch = 4 * T;
        for (u32 i = 0; i < R.size(); i++)
            for (u64 b = R[i].first / 64; b * 64 < R[i].second;) {
                if (b % 64 == 0 && b * 64 >= R[i].first && (b + 64) * 64 <= R[i].second) {
                    h.push_back({s.newest.of4096[b / 64], 2, b / 64, i});
                    b += 64;
                } else {
                    h.push_back({s.newest.of64[b], 1, b, i});
                    b++;
                }
            }
        std::make_heap(h.begin(), h.end());
    } else {
        found.erase(found.begin(), std::partition_point(found.begin(), found.end(), [&](u64 d) { return d >= from; }));
        if (found.size() > want)
            found.resize(want);
    }
    std::vector<Shard::Span> r;
    const double rate = s.row_events ? 3e6 : 3e4;
    const size_t few = s.row_events ? 16384 : 128;  // 64 rows: 30 us, or less than 0.3 with rows.bin
    while (!h.empty()) {
        const u64 bar = std::max<u64>(found.size() >= want ? found[want - 1] + 1 : 0, q.f.d0);
        if (h.front().m < bar)
            break;
        const double left = budget - (now() - t0);
        if (left < 0)
            return false;
        r.clear();
        size_t nb = 0;
        const size_t most = std::min<size_t>(batch, (size_t)std::max(4.0, std::min(1e6, left * rate * T)));
        while (!h.empty() && nb < most && h.front().m >= bar) {
            const It x = h.front();
            std::pop_heap(h.begin(), h.end());
            h.pop_back();
            if (x.lev == 2) {
                for (u64 b = x.b * 64; b < x.b * 64 + 64; b++) {
                    h.push_back({s.newest.of64[b], 1, b, x.r});
                    std::push_heap(h.begin(), h.end());
                }
                continue;
            }
            r.push_back({std::max(R[x.r].first, x.b * 64), std::min(R[x.r].second, x.b * 64 + 64)});
            nb++;
        }
        if (r.empty())
            break;
        std::sort(r.begin(), r.end());
        const int U = (int)std::min<size_t>(T, (r.size() * 64 + few - 1) / few);
        std::vector<std::vector<u64>> part(U);
        par(U, U, [&](size_t u, int) {
            std::vector<u32> p;
            const size_t a = r.size() * u / U;
            s.docs_bag(&r[a], r.size() * (u + 1) / U - a, p);
            for (u64 d : p)
                if (d < from && d >= bar)
                    part[u].push_back(d);
        });
        std::vector<u64> c;
        for (auto& p : part)
            c.insert(c.end(), p.begin(), p.end());
        std::sort(c.begin(), c.end(), std::greater<u64>());
        c.erase(std::unique(c.begin(), c.end()), c.end());
        std::vector<u64> fresh;
        std::set_difference(c.begin(), c.end(), seen.begin(), seen.end(), std::back_inserter(fresh),
                            std::greater<u64>());
        std::vector<u8> good(fresh.size(), 0);
        parallel_for(fresh.size() > 256 ? T : 1, fresh.size(), 64, [&](size_t a, size_t e, int) {
            Th t;
            ask(fresh, a, e, drv);
            for (size_t i = a; i < e; i++)
                good[i] = ok(fresh[i], drv, t);
        });
        const size_t k0 = seen.size();
        seen.insert(seen.end(), fresh.begin(), fresh.end());
        std::inplace_merge(seen.begin(), seen.begin() + k0, seen.end(), std::greater<u64>());
        for (size_t i = 0; i < fresh.size(); i++)
            if (good[i])
                found.push_back(fresh[i]);
        std::sort(found.begin(), found.end(), std::greater<u64>());
        if (found.size() > want)
            found.resize(want);
        batch = std::min<size_t>(batch * 2, 4096);
    }
    out.insert(out.end(), found.begin(), found.end());
    return true;
}

}  // namespace ilogs_search
