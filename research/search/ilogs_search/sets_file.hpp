// sets.bin (index/sets.hpp) from the events of the frequent strings, which the pass over the rows found
#pragma once
#include "builders.hpp"
#include "zones.hpp"

namespace ilogs_search {

// a frequent string: its rows [lo, hi) and the rows [lo1, hi1) of the string without its first byte
struct SetString {
    u64 lo, hi, lo1, hi1;
};
// How the strings lie in each other
struct Nesting {
    std::vector<int> up;   // the smallest string around it, or -1
    std::vector<int> suf;  // the string without its first byte, if that is frequent too, or -1
};

static Nesting nest(const std::vector<SetString>& v) {
    const size_t m = v.size();
    Nesting out;
    out.up.assign(m, -1);
    out.suf.assign(m, -1);
    std::vector<int> st;
    for (size_t i = 0; i < m; i++) {
        while (!st.empty() && v[st.back()].hi <= v[i].lo)
            st.pop_back();
        if (!st.empty())
            out.up[i] = st.back();
        st.push_back((int)i);
        const auto e = std::lower_bound(v.begin(), v.end(), v[i], [&](const SetString& a, const SetString& b) {
            return a.lo != b.lo1 ? a.lo < b.lo1 : a.hi > b.hi1;
        });
        if (e != v.end() && e->lo == v[i].lo1 && e->hi == v[i].hi1)
            out.suf[i] = (int)(e - v.begin());
    }
    return out;
}

// From the frequent strings to sets.bin, step by step; the members are what one step leaves for the next.
struct SetBuilder {
    const Shard& s;
    const int threads;
    const u64 n, N, nz, nd;    // rows, events, zones of 4096 events, directory entries per set
    std::vector<SetString> v;  // the strings
    size_t m = 0;
    Nesting nesting;
    std::vector<RawSet> raw;  // the events of every string, from the pass over the rows
    std::vector<int> to;      // the first string with the same events (itself if none before)
    std::vector<int> ord;     // the strings that stand for a set, most events first
    std::vector<u32> num;     // string -> its place in ord
    std::vector<int> ref;     // the string whose set its set is stored against, or -1
    std::vector<int> deep;    // steps from its set to one stored on its own

    SetBuilder(const Shard& s, int threads)
        : s(s), threads(threads), n(s.h.n), N(s.h.ndocs), nz((N + 4095) / 4096), nd((nz + Sets::PER - 1) / Sets::PER) {}

    // strings with the same events share a set; the sets are numbered with the most events first
    void number_sets() {
        to.resize(m);
        std::vector<std::pair<u64, int>> k(m);
        for (size_t i = 0; i < m; i++)
            k[i] = {raw[i]->hash, (int)i};
        std::sort(k.begin(), k.end());
        for (size_t i = 0; i < m; i++) {
            const int b = k[i].second, a = i && k[i].first == k[i - 1].first ? to[k[i - 1].second] : b;
            to[b] =
                a != b && (raw[a] == raw[b] || (raw[a]->size == raw[b]->size && !memcmp(raw[a]->c, raw[b]->c, nz * 2) &&
                                                !memcmp(raw[a]->d, raw[b]->d, raw[a]->size)))
                    ? a
                    : b;
        }
        for (size_t i = 0; i < m; i++)
            if (to[i] == (int)i)
                ord.push_back((int)i);
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return raw[a]->docs > raw[b]->docs; });
        num.resize(m);
        for (size_t i = 0; i < ord.size(); i++)
            num[ord[i]] = (u32)i;
    }

    // bytes of set i if it is stored against set t
    double bytes_against(int i, int t) const {
        const uint16_t *a = raw[i]->c, *p = raw[t]->c;
        u64 b = 0;
        for (u64 z = 0; z < nz; z++) {
            const int c = a[z], P = p[z], f = std::min(c, 4096 - c), r = (int)Sets::raw_bytes(f, 4096),
                      l = (3 * (P - c) + 1) / 2, x = (P + 7) / 8, e = std::min(r, std::min(l, x));
            b += c ? e : 0;
        }
        return (double)b;
    }

    // The sets that set i may refer to, to o: those of the shorter strings inside its string, the nearest first, that
    // `ok` lets pass; no more are looked for once there are `most`. q: the strings seen; seen: per string, for which i
    // last (a long run of one byte has thousands of strings in each other)
    template <class F>
    void nearest_sets(int i, size_t most, F ok, std::vector<int>& seen, std::vector<int>& q,
                      std::vector<int>& o) const {
        const std::vector<int>& up = nesting.up;
        const std::vector<int>& suf = nesting.suf;
        q.assign(1, i);
        seen[i] = i;
        o.clear();
        for (size_t k = 0; k < q.size() && o.size() < most; k++)
            for (int y : {up[q[k]], suf[q[k]]})
                if (y >= 0 && seen[y] != i) {
                    seen[y] = i;
                    q.push_back(y);
                    if (const int t = to[y];
                        t != i && ok(t) && raw[t]->docs > raw[i]->docs && std::find(o.begin(), o.end(), t) == o.end())
                        o.push_back(t);
                }
    }

    // Which set to refer to: the shorter strings inside it, a few steps away; a step has to save 40% to 65% of the
    // bytes, as it takes about 0.1 us per zone. A set can only refer to one that is not DEPTH steps deep itself, which
    // is known when the sets with more events are done: so the sets are taken in turn. What takes the time, the bytes
    // against each set that it may refer to, is counted before, for all sets at once and without that rule; the few
    // pairs that the rule adds are counted in the turn of the set.
    void choose_references() {
        ref.assign(m, -1);
        deep.assign(m, 0);
        std::vector<std::vector<std::pair<int, double>>> counted(m);
#pragma omp parallel
        {
            std::vector<int> seen(m, -1), q, o;
#pragma omp for schedule(dynamic, 64)
            for (size_t j = 0; j < ord.size(); j++) {
                const int i = ord[j];
                nearest_sets(i, 32, [](int) { return true; }, seen, q, o);
                for (int t : o)
                    counted[i].push_back({t, bytes_against(i, t)});
            }
        }
        std::vector<int> seen(m, -1), q, o;  // o: the sets that may be referred to
        for (int i : ord) {
            nearest_sets(i, 24, [&](int t) { return deep[t] < (int)Sets::DEPTH; }, seen, q, o);
            double best = (double)raw[i]->size;
            for (size_t k = 0; k < o.size(); k++) {
                const auto c = std::find_if(counted[i].begin(), counted[i].end(),
                                            [&](const std::pair<int, double>& x) { return x.first == o[k]; });
                const double b = c != counted[i].end() ? c->second : bytes_against(i, o[k]);  // bytes against o[k]
                if (const double x = b * (1.7 + 0.6 * deep[o[k]]); x < best) {
                    best = x;
                    ref[i] = o[k];
                }
            }
            if (ref[i] >= 0)
                deep[i] = deep[ref[i]] + 1;
            std::vector<std::pair<int, double>>().swap(counted[i]);
        }
    }

    // zone z of q, whose bytes start at `at`, as bits w
    void zone_bits(const Raw& q, u64 at, u64 z, u64* w) const {
        u8 t[600] = {};
        memcpy(t, &q.d[at], Sets::raw_bytes(q.c[z], events_of(z, N)));
        Sets::raw(t, q.c[z], events_of(z, N), w);
    }

    // The events mx of a zone to b, stored as `kind` (LESS or BITS) in `size` bytes; my: the same zone of the set
    // referred to, which must hold all of mx. Returns the number of faults.
    static u64 put_zone(u32 kind, u32 size, const u64* mx, u64* my, u32 all, std::vector<u8>& b) {
        u64 bad = 0;
        const size_t b0 = b.size();
        for (int q = 0; q < 64; q++)
            bad += (mx[q] & ~my[q]) != 0;
        if (kind == Sets::LESS) {  // the places of the events that the other set has and this one has not
            for (int q = 0; q < 64; q++)
                my[q] &= ~mx[q];
            b.resize(b0 + size + 64);
            b.resize(put_places(my, 0, all, &b[b0]) - &b[0]);
        } else {  // one bit per event of the other set
            u64 at = 0;
            b.resize(b0 + size + 16, 0);
            for (int q = 0; q < 64; q++)
                if (my[q]) {
                    const u64 t = _pext_u64(mx[q], my[q]);
                    u8* w = &b[b0 + (at >> 3)];
                    u64 u;
                    memcpy(&u, w, 8);
                    u |= t << (at & 7);
                    memcpy(w, &u, 8);
                    if (at & 7)
                        w[8] |= (u8)(t >> (64 - (at & 7)));
                    at += __builtin_popcountll(my[q]);
                }
            b.resize(b0 + size);
        }
        return bad + (b.size() != b0 + size);
    }

    // the set of string i as it is stored: its bytes to b, its directory d (empty); every zone in its smallest form.
    // Returns the number of faults.
    u64 encode(int i, std::vector<u8>& b, StDir* d) const {
        const int r = ref[i];
        const Raw &x = *raw[i], *y = r < 0 ? nullptr : raw[r].get();
        const size_t b0 = b.size();
        u64 ax = 0, ay = 0, mx[64], my[64], bad = 0;
        for (u64 z = 0; z < nz; z++) {
            StDir& g = d[z / Sets::PER];
            if (z % Sets::PER == 0)
                g.at = (u32)(b.size() - b0);
            const u32 all = events_of(z, N), c = x.c[z], P = y ? y->c[z] : 0;
            const u32 lx = Sets::raw_bytes(c, all), ly = Sets::raw_bytes(P, all);
            const u64 px = ax, py = ay;
            ax += lx;
            ay += ly;
            if (!c)
                continue;
            if (P == c) {  // the same events, and so the same bytes
                bad += lx && memcmp(&x.d[px], &y->d[py], lx) != 0;
                g.e[z % Sets::PER] = (uint16_t)(c | Sets::SAME << 13);
                continue;
            }
            u32 kind = Sets::RAW, size = lx;
            if (y)
                for (u32 q : {Sets::LESS, Sets::BITS})
                    if (const u32 l = Sets::bytes(c | q << 13, P, all); l < size) {
                        size = l;
                        kind = q;
                    }
            g.e[z % Sets::PER] = (uint16_t)(c | kind << 13);
            if (kind == Sets::RAW) {
                b.insert(b.end(), &x.d[px], &x.d[px + lx]);
                continue;
            }
            zone_bits(x, px, z, mx);
            zone_bits(*y, py, z, my);
            bad += put_zone(kind, size, mx, my, all, b);
        }
        if ((b.size() - b0) >> 32)
            bad++;
        return bad;
    }

    // sets.bin: header, strings, sets, their directories, their bytes. Returns the size of the file.
    u64 write(const std::string& out, u64 depth[8]) const {
        const size_t K = ord.size();
        FilePieces to_file(out, 0);
        const auto line = [](u64 x) {
            return (x + 63) / 64 * 64;
        };
        StHeader h{ST_MAGIC, n, N, m, K, 0, 0, 0, 0};
        h.at_sets = line(sizeof h + m * sizeof(StTop));
        h.at_dir = line(h.at_sets + K * sizeof(StSet));
        h.at_data = line(h.at_dir + K * nd * sizeof(StDir));
        std::vector<StTop> top(m);
        std::vector<StSet> st(K);
        for (size_t i = 0; i < m; i++)
            top[i] = {v[i].lo, v[i].hi, num[to[i]], raw[i]->docs};
        u64 e = 0, bad = 0;
        constexpr size_t SOME = 64;  // sets that are encoded and written together
#pragma omp parallel reduction(+ : bad)
        {
            std::vector<u8> o;
            std::vector<StDir> dr;
#pragma omp for ordered schedule(dynamic, 1)
            for (size_t a = 0; a < K; a += SOME) {
                const size_t b = std::min(K, a + SOME);
                o.clear();
                dr.assign((b - a) * nd, StDir{});
                for (size_t j = a; j < b; j++) {
                    const int i = ord[j];
                    st[j] = {o.size(), ref[i] < 0 ? Sets::NOREF : num[ref[i]], raw[i]->docs};
                    bad += encode(i, o, &dr[(j - a) * nd]);
                }
                u64 at;
#pragma omp ordered
                {
                    at = e;
                    e += o.size();
                }
                for (size_t j = a; j < b; j++)
                    st[j].at += at;
                to_file.put(dr.data(), dr.size() * sizeof(StDir), h.at_dir + a * nd * sizeof(StDir));
                to_file.put(o.data(), o.size(), h.at_data + at);
            }
        }
        for (int i : ord)
            depth[deep[i]]++;
        if (bad)
            throw std::runtime_error(std::to_string(bad) + " wrong zones");
        const char pad[640] = {};  // readers may load a little past the last set
        to_file.put(pad, 640, h.at_data + e);
        h.bytes = h.at_data + e + 640;
        to_file.put(top.data(), m * sizeof(StTop), sizeof h);
        to_file.put(st.data(), K * sizeof(StSet), h.at_sets);
        to_file.put(&h, sizeof h, 0);
        to_file.close();
        return h.bytes;
    }
};

// raw: the events of the strings v, in the same order
static inline void write_sets(const std::string& f, const Shard& s, std::vector<SetString> v, std::vector<RawSet> raw,
                              int threads) {
    const double t0 = now();
    SetBuilder b(s, threads);
    b.v = std::move(v);
    b.raw = std::move(raw);
    b.m = b.v.size();
    b.nesting = nest(b.v);
    b.number_sets();
    b.choose_references();
    const double t1 = now();
    u64 depth[8] = {};
    const u64 bytes = b.write(f, depth);
    printf("{\"set_bytes\": %lu, \"strings\": %zu, \"sets\": %zu, \"steps\": [%lu, %lu, %lu, %lu], \"choose_s\": %.1f, "
           "\"write_s\": %.1f}\n",
           bytes, b.m, b.ord.size(), depth[0], depth[1], depth[2], depth[3], t1 - t0, now() - t1);
}

}  // namespace ilogs_search
