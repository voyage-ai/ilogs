// Pieces that must follow each other (A.*B), without the text. Logs repeat themselves: in many events the bytes from
// an A to a B are the same, or the event begins (ends) with the same bytes. A few of the candidates are read, the
// strings that prove most of them are looked up in the index, and the events in the rows of these need no reading.
#pragma once
#include <unordered_map>
#include "query/regex/literals.hpp"
#include "query/runner.hpp"
namespace ilogs_search {

// The strings in an event that prove that it holds the pieces in order, with 0xFF for its start and end
struct RxProofs {
    static constexpr u64 MOST = 256;     // bytes of a string: longer ones are seldom repeated
    static constexpr size_t MANY = 64;   // strings of an event
    std::vector<const RxLit*> l;
    std::vector<u64> gap;  // least number of bytes before a piece
    bool first, last;      // every event that is asked about holds the first / last piece

    // from a place of the first piece to one of the last, with nothing left out
    // read: bytes from the start of the event to the end of the first such place, and from its end to the start of
    // the last one: what it takes to see that the event matches
    template <class F> void between(const u8* p, u64 n, u64* read, F f) const {
        const size_t K = l.size();
        size_t many = 0;
        for (u64 from = 0; many < MANY;) {
            u64 at = from;  // the first end of all pieces, one after the other,
            for (size_t k = 0; k < K; k++) {
                at = l[k]->first(p, at + (k ? gap[k] : 0), n, n);
                if (at == ~0ULL)
                    return;
                at += l[k]->n;
            }
            const u64 e = at;  // and the last start before it
            at = e - l[K - 1]->n;
            for (size_t k = K - 1; k-- > 0;)
                at = l[k]->last(p, from, at - gap[k + 1], n);
            if (!from)
                read[0] = e;
            read[1] = n - at;
            from = at + 1;
            // the byte beside a border is part of the string
            const bool x = l[0]->pre, y = l[K - 1]->post;
            if (e - at + x + y > MOST)
                continue;
            std::string z;
            if (x)
                z += at ? (char)p[at - 1] : '\xFF';
            z.append((const char*)p + at, e - at);
            if (y)
                z += e < n ? (char)p[e] : '\xFF';
            f(std::move(z));
            many++;
        }
    }
    // The shortest beginning (back: end) that holds all pieces but the last (first) one, which cannot be there before
    // their end: so it comes after them, as it is in the event. 0: there is none
    u64 end(const u8* p, u64 n, bool back) const {
        const size_t K = l.size();
        const u64 m = std::min(n, MOST);
        const auto fits = [&](const RxLit& x, u64 j, u64 i) {
            return back ? x.s[x.n - 1 - j].has(p[n - 1 - i]) : x.s[j].has(p[i]);
        };
        u64 at = 0;
        for (size_t k = 0; k + 1 < K; k++) {
            const RxLit& x = *l[back ? K - 1 - k : k];
            const char here = back ? x.post : x.pre, there = back ? x.pre : x.post;
            if (gap[k] || gap[k + 1] || there || (here && here != (back ? 'Z' : 'A')))
                return 0;
            for (;; at++) {
                if (at + x.n > m || (here && at))
                    return 0;
                u64 j = 0;
                while (j < x.n && fits(x, j, at + j))
                    j++;
                if (j == x.n)
                    break;
            }
            at += x.n;
        }
        const RxLit& x = *l[back ? 0 : K - 1];  // its borders do not matter: they only leave out places
        u64 need = at;
        for (u64 i = 0; i < at; i++) {
            u64 j = 0;
            while (j < x.n && i + j < m && fits(x, j, i + j))
                j++;
            if (j == x.n || i + j >= m)
                return 0;
            need = std::max(need, i + j + 1);
        }
        return need;
    }
    template <class F> void each(const u8* p, u64 n, u64* read, F f) const {
        read[0] = read[1] = n;
        between(p, n, read, f);
        if (const u64 m = last ? end(p, n, false) : 0)
            f('\xFF' + std::string((const char*)p, m));
        if (const u64 m = first ? end(p, n, true) : 0)
            f(std::string((const char*)p + n - m, m) + '\xFF');
    }
};

// takes events out of a that are known to match so, and returns them
inline EvSet::P Runner::by_strings(const std::vector<Seg>& segs, EvSet& a, u32 sure) const {
    const u64 PER = switches().small ? 8 : 256;  // one of so many events is read,
    constexpr u64 MOST = 2048;                  // at most so many
    constexpr u32 TRY = 8;                // one of so many of these is read first
    constexpr u64 LONG = 1 << 16;         // bytes that are read of one
    constexpr u32 LEAST = 3;              // events that a string is found in
    constexpr double WORTH = .1;          // of the time of reading has to be saved
    const size_t K = segs.size();
    const u64 events = size(a);
    if (K < 2 || !E || !s.row_events || events < (switches().small ? 8 : 64) * PER)
        return nullptr;
    RxProofs X;
    for (auto& x : segs) {
        if (!x.lit)
            return nullptr;
        X.l.push_back(x.lit.get());
        X.gap.push_back(x.gap);
    }
    X.first = sure & 1;
    X.last = K <= 32 && sure >> (K - 1) & 1;
    // events from all over a
    std::vector<u32> zs, d;
    for (u64 z = 0; z < a.zones(); z++)
        if (a.z[z])
            zs.push_back((u32)z);
    const size_t want = std::min(events / PER, MOST), rounds = (want + zs.size() - 1) / zs.size(),
                 per = std::min(zs.size(), want);
    for (size_t i = 0; i < per; i++) {
        const u64 z = zs[i * zs.size() / per];
        for (size_t k = 0; k < rounds; k++) {
            const u64 from = i * 29 + k * 64 / rounds;
            for (u64 j = 0; j < 64; j++) {
                const u64 at = z * 64 + (from + j) % 64;
                if (a.w[at]) {
                    d.push_back((u32)(64 * at + __builtin_ctzll(a.w[at])));
                    break;
                }
            }
        }
    }
    struct Known {
        std::vector<u32> in;  // events of d
        double rows = -1;     // seconds
        std::pair<u64, u64> r;
    };
    typedef std::unordered_map<std::string, Known> Map;
    const size_t T = std::max<int>(1, q.T);
    std::vector<Map> found(T);  // by hash, one of each thread
    std::vector<double> takes(d.size());  // to read the event, seconds
    std::vector<std::array<u64, 2>> read(d.size());
    u64 sum[2] = {};
    double all = 0, saved = 0;
    const double t0 = now();
    const auto put = [](Map& m, std::string&& x, u32 i) {
        auto& v = m[std::move(x)].in;
        if (v.empty() || v.back() != i)
            v.push_back(i);
    };
    const auto look = [&](const std::vector<u32>& ids) {  // ascending
        std::vector<std::vector<std::vector<std::pair<std::string, u32>>>> got(T);  // of each part, by hash
        par(q.T, T, [&](size_t k, int) {
            Th t;
            got[k].resize(T);
            const size_t end = ids.size() * (k + 1) / T;
            for (size_t j = ids.size() * k / T; j < end; j++) {
                if (j + 8 < end && !s.text.z)
                    hint(s.text.addr(s.doc_start[d[ids[j + 8]]]));
                const u32 i = ids[j];
                u64 len;
                const u8* p = text(d[i], len, t);
                X.each(p, std::min(len, LONG), read[i].data(), [&](std::string x) {
                    if (T == 1)
                        put(found[0], std::move(x), i);
                    else {
                        auto& g = got[k][std::hash<std::string>()(x) % T];
                        g.push_back({std::move(x), i});
                    }
                });
            }
        });
        if (T > 1)
            par(q.T, T, [&](size_t h, int) {
                for (auto& g : got)  // the parts in their order: the events of a string stay ascending
                    for (auto& [x, i] : g[h])
                        put(found[h], std::move(x), i);
            });
        for (const u32 i : ids)
            for (int k = 0; k < 2; k++)
                sum[k] += read[i][k];
    };
    std::vector<u32> some, others;
    for (u32 i = 0; i < d.size(); i++)
        (i % TRY ? others : some).push_back(i);
    look(some);
    // nothing is there more than once: more events will not show much either
    std::vector<u8> twice(d.size());
    for (auto& m : found)
        for (auto& x : m)
            for (const u32 i : x.second.in)
                twice[i] |= x.second.in.size() > 1;
    u64 same = 0;
    for (u32 i = 0; i < d.size(); i += TRY)
        same += twice[i] ? read[i][sum[1] < sum[0]] : 0;
    if (same < WORTH * std::min(sum[0], sum[1]))
        return nullptr;
    look(others);
    for (size_t i = 0; i < d.size(); i++)  // all are read from the same end
        all += takes[i] = cost::ORDER_EVENT_S + read[i][sum[1] < sum[0]] * cost::ORDER_BYTE_S;
    const double t1 = now();
    // always the string that saves most. What one saves only gets less as others are taken, so the first of the heap is
    // looked at anew and goes back if it is not the best any more
    const double each = (double)events / std::max<size_t>(1, d.size());
    typedef std::pair<const std::string, Known> Item;
    std::vector<std::pair<double, Item*>> v;
    const auto saves = [&](const Known& x) {
        double t = 0;
        for (const u32 e : x.in)
            t += takes[e] * each;
        return t - std::max(0., x.rows);
    };
    for (auto& m : found)
        for (auto& x : m)
            if (x.second.in.size() >= LEAST)
                v.push_back({saves(x.second), &x});
    std::make_heap(v.begin(), v.end());
    Rs rows;
    const size_t strings = v.size();
    while (!v.empty() && v[0].first > 0) {
        std::pop_heap(v.begin(), v.end());
        const auto [before, item] = v.back();
        Known& x = item->second;
        if (x.rows < 0) {
            x.r = s.find((const u8*)item->first.data(), item->first.size());
            x.rows = (x.r.second - x.r.first) * cost::ROW_READ_S;
        }
        const double t = saves(x);
        if (t < before) {
            v.back().first = t;
            std::push_heap(v.begin(), v.end());
            continue;
        }
        v.pop_back();
        rows.push_back(x.r);
        saved += t;
        for (const u32 e : x.in)
            takes[e] = 0;
    }
    if (switches().trace)
        fprintf(stderr, "strings (%zu of %zu, saving %.1f of %.1f ms, %.2f + %.2f ms), ", rows.size(), strings,
                saved * 1e3, all * each * 1e3, (t1 - t0) * 1e3, (now() - t1) * 1e3);
    if (rows.empty() || saved < WORTH * all * each)
        return nullptr;
    const double t2 = now();
    EvSet::P y = EvSet::get(n);
    E->events(s, merged(rows), *y, q.T, a.z.data());
    par(q.T, (a.zones() + 255) / 256, [&](size_t k, int) {
        for (u64 z = k * 256; z < std::min(a.zones(), k * 256 + 256); z++) {
            if (!y->z[z])
                continue;
            u64 left = 0, any = 0;
            for (u64 i = z * 64; i < z * 64 + 64; i++) {
                u64& g = y->w[i];
                any |= g &= a.z[z] ? a.w[i] : 0;
                left |= a.w[i] &= ~g;
            }
            if (!left)
                a.z[z] = 0;
            y->z[z] = any != 0;
        }
    });
    if (switches().trace) {
        u64 nr = 0;
        for (auto& x : rows)
            nr += x.second - x.first;
        fprintf(stderr, "sets %.2f ms (%lu rows, %lu events of %lu), ", (now() - t2) * 1e3, nr, size(*y), events);
    }
    return y;
}
}  // namespace ilogs_search
