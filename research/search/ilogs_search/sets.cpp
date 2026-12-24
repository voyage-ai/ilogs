// ilogs_sets SHARD THREADS [check]: writes sets.bin (sets.hpp) from the events of the rows (rows.bin); needs ht.bin.
// check: compares sets with the index. ilogs_sets test: the zones of a set, written and read back.
// Options: SET_TOP (strings with at least 1 / SET_TOP of the rows get a set, 200000)
#include "index/sets.hpp"
#include "events.hpp"
#include <fcntl.h>
using namespace ilogs_search;

struct Options {
    u64 top = option("SET_TOP", 200000);
};

typedef std::vector<std::pair<u64, u64>> Rows;
// a frequent string: its rows [lo, hi) and the rows [lo1, hi1) of the string without its first byte
struct Node {
    u64 lo, hi, lo1, hi1;
};
// the events of a string while the file is made: number per zone, then the zones as in Sets::RAW
struct Raw {
    std::vector<uint16_t> c;
    std::vector<u8> d;
    u32 docs = 0;
};
// events in zone z (4096, fewer in the last)
static u32 events_of(u64 z, u64 N) {
    return (u32)std::min<u64>(4096, N - z * 4096);
}
// the set bits of a zone (of its complement if flip) as 12-bit numbers
static void put_places(const u64* m, u64 flip, u32 all, std::vector<u8>& o) {
    u32 have = 0, bits = 0;
    for (int i = 0; i < 64; i++) {
        u64 y = m[i] ^ flip;
        if (flip && all < 64u * i + 64)
            y &= all <= 64u * i ? 0 : ~0ULL >> (64 - (all & 63));
        for (; y; y &= y - 1) {
            have |= (u32)(64 * i + __builtin_ctzll(y)) << bits;
            for (bits += 12; bits >= 8; bits -= 8, have >>= 8)
                o.push_back((u8)have);
        }
    }
    if (bits)
        o.push_back((u8)have);
}
// the same as how many there are in each 256 events, then a byte each (sets.hpp, mark_bytes)
static void put_bytes(const u64* m, u64 flip, u32 all, std::vector<u8>& o) {
    const size_t at = o.size();
    o.resize(at + 16, 0);
    int full = -1;
    for (int g = 0; g < 16; g++) {
        u64 y[4];
        u32 k = 0;
        for (int j = 0; j < 4; j++) {
            const int i = 4 * g + j;
            y[j] = m[i] ^ flip;
            if (flip && all < 64u * i + 64)
                y[j] &= all <= 64u * i ? 0 : ~0ULL >> (64 - (all & 63));
            k += __builtin_popcountll(y[j]);
        }
        if (k == 256) {
            full = g;
            continue;
        }
        o[at + g] = (u8)k;
        for (int j = 0; j < 4; j++)
            for (; y[j]; y[j] &= y[j] - 1)
                o.push_back((u8)(64 * j + __builtin_ctzll(y[j])));
    }
    if (full >= 0) {
        o.push_back((u8)full);
        o.resize(o.size() + 255, 0);
    }
}
// a zone on its own: 512 bytes, or the places of the few events in it or missing from it
static void put_raw(const u64* m, u32 c, u32 all, std::vector<u8>& o) {
    const u32 k = std::min(c, all - c);
    if (k > Sets::FEW)
        o.insert(o.end(), (const u8*)m, (const u8*)m + 512);
    else
        (k > Sets::SHORT ? put_bytes : put_places)(m, c <= all - c ? 0 : ~0ULL, all, o);
}

// the events of rows R as bits of w
static void mark_events(const Shard& s, const Rows& R, u64* w) {
    std::vector<u32> d;
    for (auto& x : R)
        for (u64 a = x.first; a < x.second; a += 16384) {
            s.docs_of(a, std::min(x.second, a + 16384), d);
            for (u32 e : d)
                w[e >> 6] |= 1ULL << (e & 63);
        }
}

// `sample` strings of sets.bin against the events of their rows; returns how many differ
static u64 check_sets(const Shard& s, const std::string& dir, int sample) {
    const u64 nz = (s.h.ndocs + 4095) / 4096;
    Sets S;
    S.open(dir, false, s);
    u64 bad = 0;
    const u64 K = std::min<u64>(S.h->ntop, sample > 1 ? sample : 600);
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : bad)
    for (u64 i = 0; i < K; i++) {
        const StTop& x = S.top[i * S.h->ntop / K];
        std::vector<u64> w(nz * 64, 0);
        mark_events(s, {{x.lo, x.hi}}, w.data());
        const Sets::View v = S.view(x.set);
        u64 c = 0, wrong = 0, m[64];
        for (u64 z = 0; z < nz; z++) {
            Sets::View::At a;
            v.find(z, a);
            v.get(a, z, m);
            wrong += memcmp(m, &w[z * 64], 512) != 0 || ones(m) != v.count(z);
            c += v.count(z);
        }
        bad += wrong || c != x.docs || c != v.docs;
    }
    printf("%lu of %lu frequent strings checked, %lu wrong\n", K, S.h->ntop, bad);
    return bad;
}

// the strings of ht.bin with at least min_rows rows, by rows, a string before those inside it
static std::vector<Node> frequent_strings(const Shard& s, u64 min_rows) {
    const u64 n = s.h.n;
    std::vector<Node> v;
    if (s.tree.header) {
#pragma omp parallel for schedule(dynamic, 65536)
        for (u64 i = 0; i < s.tree.header->nslots; i++) {
            const HtSlot& z = s.tree.slots[i];
            if (!z.a || (((z.a & 255) << 28) | (z.b >> 36)) < min_rows)
                continue;
            std::string t;
            s.text.copy(z.b & ((1ULL << 36) - 1), (z.a >> 21) & 8191, t);
            Node x{0, n, 0, n};
            for (size_t k = t.size(); k-- > 0 && x.lo < x.hi;) {
                x.lo1 = x.lo;
                x.hi1 = x.hi;
                s.bstep((u8)t[k], x.lo, x.hi);
            }
            if (t.find_first_of("\xff\xfa", 1) != std::string::npos)
                x.lo1 = x.hi1 = 0;  // the rest lies in the next event
#pragma omp critical
            v.push_back(x);
        }
    }
    std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.lo != b.lo ? a.lo < b.lo : a.hi > b.hi; });
    v.erase(std::unique(v.begin(), v.end(), [](auto& a, auto& b) { return a.lo == b.lo && a.hi == b.hi; }), v.end());
    return v;
}

// How the strings lie in each other. The rows of a longer string are inside those of a string it starts with, so
// every row is read once: for the innermost string that has it.
struct Nesting {
    std::vector<int> up;    // the smallest string around it, or -1
    std::vector<int> suf;   // the string without its first byte, if that is frequent too, or -1
    std::vector<Rows> own;  // its rows that no string inside it has
    std::vector<u64> big;   // strings with more than 2^25 rows of their own
};

static Nesting nest(const std::vector<Node>& v) {
    const size_t m = v.size();
    Nesting out;
    out.up.assign(m, -1);
    out.suf.assign(m, -1);
    out.own.resize(m);
    std::vector<std::vector<int>> sub(m);
    std::vector<int> st;
    for (size_t i = 0; i < m; i++) {
        while (!st.empty() && v[st.back()].hi <= v[i].lo)
            st.pop_back();
        if (!st.empty())
            sub[out.up[i] = st.back()].push_back((int)i);
        st.push_back((int)i);
        const auto e = std::lower_bound(v.begin(), v.end(), v[i], [&](const Node& a, const Node& b) {
            return a.lo != b.lo1 ? a.lo < b.lo1 : a.hi > b.hi1;
        });
        if (e != v.end() && e->lo == v[i].lo1 && e->hi == v[i].hi1)
            out.suf[i] = (int)(e - v.begin());
    }
    for (size_t i = 0; i < m; i++) {
        u64 at = v[i].lo, c = 0;
        const auto gap = [&](u64 e) {
            if (at < e) {
                out.own[i].push_back({at, e});
                c += e - at;
            }
        };
        for (int k : sub[i]) {
            gap(v[k].lo);
            at = v[k].hi;
        }
        gap(v[i].hi);
        if (c > (1 << 25))
            out.big.push_back(i);
    }
    return out;
}

// From the frequent strings to sets.bin, step by step; the members are what one step leaves for the next.
struct SetBuilder {
    const Shard& s;
    const int threads;
    const u64 n, N, nz, nd;  // rows, events, zones of 4096 events, directory entries per set
    std::vector<Node> v;     // the strings
    size_t m = 0;
    Nesting nesting;
    std::vector<Raw> raw;   // the events of every string
    std::vector<int> to;    // the first string with the same events (itself if none before)
    std::vector<int> ord;   // the strings that stand for a set, most events first
    std::vector<u32> num;   // string -> its place in ord
    std::vector<int> ref;   // the string whose set its set is stored against, or -1
    std::vector<int> deep;  // steps from its set to one stored on its own

    SetBuilder(const Shard& s, int threads)
        : s(s), threads(threads), n(s.h.n), N(s.h.ndocs), nz((N + 4095) / 4096), nd((nz + Sets::PER - 1) / Sets::PER) {}

    // bits w of all events as a Raw
    void pack(const u64* w, Raw& o) const {
        o.c.assign(nz, 0);
        o.docs = 0;
        o.d.clear();
        for (u64 z = 0; z < nz; z++)
            if (const u32 c = ones(w + z * 64)) {
                o.c[z] = (uint16_t)c;
                o.docs += c;
                put_raw(w + z * 64, c, events_of(z, N), o.d);
            }
        o.d.shrink_to_fit();
    }

    // the events of r into bits w
    void add(const Raw& r, u64* w) const {
        u64 at = 0, x[64];
        for (u64 z = 0; z < nz; z++)
            if (const u32 c = r.c[z]) {
                const u32 b = Sets::raw_bytes(c, events_of(z, N));
                u8 t[600] = {};
                memcpy(t, &r.d[at], b);
                Sets::raw(t, c, events_of(z, N), x);
                at += b;
                for (int i = 0; i < 64; i++)
                    w[z * 64 + i] |= x[i];
            }
    }

    // The events of every string: those of its own rows and of the strings inside it. Strings with very many rows of
    // their own first, one at a time with all threads; then each thread takes a string whose inner strings are done.
    void collect_events() {
        const std::vector<int>& up = nesting.up;
        std::vector<Rows>& own = nesting.own;
        raw.resize(m);
        std::vector<Raw> first(m);
        for (u64 i : nesting.big) {
            auto o = EvSet::get(N);
            Sets::fill(s, own[i], *o, threads);
            pack(o->w.data(), first[i]);
            own[i].clear();
            o->clear(threads);
        }
        std::vector<std::atomic<int>> wait(m);
        std::vector<std::vector<int>> sub(m);
        for (size_t i = 0; i < m; i++)
            wait[i] = 0;
        for (size_t i = 0; i < m; i++)
            if (up[i] >= 0) {
                wait[up[i]]++;
                sub[up[i]].push_back((int)i);
            }
        std::vector<int> ready;
        for (size_t i = 0; i < m; i++)
            if (!wait[i])
                ready.push_back((int)i);
        std::atomic<size_t> left{m};
        std::mutex mu;
#pragma omp parallel
        {
            std::vector<u64> w(nz * 64);
            while (left) {
                int i = -1;
                {
                    std::lock_guard<std::mutex> l(mu);
                    if (!ready.empty()) {
                        i = ready.back();
                        ready.pop_back();
                    }
                }
                if (i < 0) {
                    usleep(100);
                    continue;
                }
                std::fill(w.begin(), w.end(), 0);
                mark_events(s, own[i], w.data());
                if (!first[i].c.empty()) {
                    add(first[i], w.data());
                    first[i] = Raw();
                }
                for (int k : sub[i])
                    add(raw[k], w.data());
                pack(w.data(), raw[i]);
                if (up[i] >= 0 && --wait[up[i]] == 0) {
                    std::lock_guard<std::mutex> l(mu);
                    ready.push_back(up[i]);
                }
                left--;
            }
        }
    }

    // strings with the same events share a set; the sets are numbered with the most events first
    void number_sets() {
        to.resize(m);
        std::vector<std::pair<u64, int>> k(m);
#pragma omp parallel for schedule(dynamic, 16)
        for (size_t i = 0; i < m; i++) {
            u64 h = raw[i].docs;
            for (u64 z = 0; z + 4 <= nz; z += 4) {
                u64 x;
                memcpy(&x, &raw[i].c[z], 8);
                h = ht_mix(h, x);
            }
            for (size_t j = 0; j + 8 <= raw[i].d.size(); j += 8) {
                u64 x;
                memcpy(&x, &raw[i].d[j], 8);
                h = ht_mix(h, x);
            }
            k[i] = {h, (int)i};
        }
        std::sort(k.begin(), k.end());
        for (size_t i = 0; i < m; i++) {
            const int b = k[i].second, a = i && k[i].first == k[i - 1].first ? to[k[i - 1].second] : b;
            to[b] = a != b && raw[a].c == raw[b].c && raw[a].d == raw[b].d ? a : b;
        }
        for (size_t i = 0; i < m; i++)
            if (to[i] == (int)i)
                ord.push_back((int)i);
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return raw[a].docs > raw[b].docs; });
        num.resize(m);
        for (size_t i = 0; i < ord.size(); i++)
            num[ord[i]] = (u32)i;
    }

    // bytes of set i if it is stored against set t
    double bytes_against(int i, int t) const {
        const uint16_t *a = raw[i].c.data(), *p = raw[t].c.data();
        u64 b = 0;
        for (u64 z = 0; z < nz; z++) {
            const int c = a[z], P = p[z], f = std::min(c, 4096 - c), r = (int)Sets::raw_bytes(f, 4096),
                      l = (3 * (P - c) + 1) / 2, x = (P + 7) / 8, e = std::min(r, std::min(l, x));
            b += c ? e : 0;
        }
        return (double)b;
    }

    // The sets that set i may refer to, to o: those of the shorter strings inside its string, the nearest first, that
    // `ok` lets pass; no more are looked for once there are `most`. q: the strings seen
    template <class F> void nearest_sets(int i, size_t most, F ok, std::vector<int>& q, std::vector<int>& o) const {
        const std::vector<int>& up = nesting.up;
        const std::vector<int>& suf = nesting.suf;
        q.assign(1, i);
        o.clear();
        for (size_t k = 0; k < q.size() && o.size() < most; k++)
            for (int y : {up[q[k]], suf[q[k]]})
                if (y >= 0 && std::find(q.begin(), q.end(), y) == q.end()) {
                    q.push_back(y);
                    if (const int t = to[y];
                        t != i && ok(t) && raw[t].docs > raw[i].docs && std::find(o.begin(), o.end(), t) == o.end())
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
            std::vector<int> q, o;
#pragma omp for schedule(dynamic, 64)
            for (size_t j = 0; j < ord.size(); j++) {
                const int i = ord[j];
                nearest_sets(i, 32, [](int) { return true; }, q, o);
                for (int t : o)
                    counted[i].push_back({t, bytes_against(i, t)});
            }
        }
        std::vector<int> q, o;  // q: strings seen; o: the sets that may be referred to
        for (int i : ord) {
            nearest_sets(i, 24, [&](int t) { return deep[t] < (int)Sets::DEPTH; }, q, o);
            double best = (double)raw[i].d.size();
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

    // zone z of q, whose bytes start at `at`, as bits w; moves `at` on
    void zone_bits(const Raw& q, u64& at, u64 z, u64* w) const {
        u8 t[600] = {};
        const u32 l = Sets::raw_bytes(q.c[z], events_of(z, N));
        if (l)
            memcpy(t, &q.d[at], l);
        at += l;
        Sets::raw(t, q.c[z], events_of(z, N), w);
    }

    // The events mx (c of them) of a zone to b, stored as `kind` in `size` bytes; my: the same zone of the set
    // referred to, which must hold all of mx. Returns the number of faults.
    static u64 put_zone(u32 kind, u32 size, const u64* mx, u64* my, u32 c, u32 all, std::vector<u8>& b) {
        u64 bad = 0;
        const size_t b0 = b.size();
        if (kind != Sets::RAW)
            for (int q = 0; q < 64; q++)
                if (mx[q] & ~my[q])
                    bad++;
        if (kind == Sets::RAW)
            put_raw(mx, c, all, b);
        else if (kind == Sets::LESS) {  // the places of the events that the other set has and this one has not
            for (int q = 0; q < 64; q++)
                my[q] &= ~mx[q];
            put_places(my, 0, all, b);
        } else if (kind == Sets::BITS) {  // one bit per event of the other set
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
        if (b.size() != b0 + size)
            bad++;
        return bad;
    }

    // the set of string i as it is stored: bytes b and directory d; every zone in the smallest of its forms.
    // Returns the number of faults.
    u64 encode(int i, std::vector<u8>& b, std::vector<StDir>& d) const {
        const int r = ref[i];
        const Raw &x = raw[i], *y = r < 0 ? nullptr : &raw[r];
        d.assign(nd, StDir{});
        u64 ax = 0, ay = 0, mx[64], my[64], bad = 0;
        for (u64 z = 0; z < nz; z++) {
            StDir& g = d[z / Sets::PER];
            if (z % Sets::PER == 0)
                g.at = (u32)b.size();
            const u32 all = events_of(z, N), c = x.c[z], P = y ? y->c[z] : 0;
            zone_bits(x, ax, z, mx);
            if (y)
                zone_bits(*y, ay, z, my);
            if (!c)
                continue;
            u32 kind = Sets::RAW, size = Sets::raw_bytes(c, all);
            if (y) {
                if (P == c) {
                    kind = Sets::SAME;
                    size = 0;
                } else
                    for (u32 q : {Sets::LESS, Sets::BITS})
                        if (const u32 l = Sets::bytes(c | q << 13, P, all); l < size) {
                            size = l;
                            kind = q;
                        }
            }
            g.e[z % Sets::PER] = (uint16_t)(c | kind << 13);
            bad += put_zone(kind, size, mx, my, c, all, b);
        }
        if (b.size() >> 32)
            bad++;
        return bad;
    }

    // sets.bin: header, strings, sets, their directories, their bytes. Returns the size of the file.
    u64 write(const std::string& out, u64 depth[8]) const {
        const size_t K = ord.size();
        const int fd = open((out + ".tmp").c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (fd < 0)
            throw std::runtime_error("cannot write " + out);
        const auto put = [&](const void* p, u64 k, u64 o) {
            while (k) {
                const ssize_t w = pwrite(fd, p, std::min<u64>(k, 1 << 30), o);
                if (w <= 0) {
                    perror("write");
                    exit(1);
                }
                p = (const u8*)p + w;
                k -= w;
                o += w;
            }
        };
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
            top[i] = {v[i].lo, v[i].hi, num[to[i]], raw[i].docs};
        u64 e = 0;
        std::atomic<u64> bad{0};
        for (size_t a = 0; a < K; a += 1024) {  // 1024 sets are encoded at a time, then written in order
            const size_t k = std::min<size_t>(1024, K - a);
            std::vector<std::vector<u8>> o(k);
            std::vector<std::vector<StDir>> dr(k);
#pragma omp parallel for schedule(dynamic, 1)
            for (size_t j = 0; j < k; j++)
                bad += encode(ord[a + j], o[j], dr[j]);
            for (size_t j = 0; j < k; j++) {
                const int i = ord[a + j];
                st[a + j] = {e, ref[i] < 0 ? Sets::NOREF : num[ref[i]], raw[i].docs};
                depth[deep[i]]++;
                put(dr[j].data(), nd * sizeof(StDir), h.at_dir + (a + j) * nd * sizeof(StDir));
                put(o[j].data(), o[j].size(), h.at_data + e);
                e += o[j].size();
            }
        }
        if (bad)
            throw std::runtime_error(std::to_string(bad.load()) + " wrong zones");
        const char pad[640] = {};  // readers may load a little past the last set
        put(pad, 640, h.at_data + e);
        h.bytes = h.at_data + e + 640;
        put(top.data(), m * sizeof(StTop), sizeof h);
        put(st.data(), K * sizeof(StSet), h.at_sets);
        put(&h, sizeof h, 0);
        if (close(fd) || rename((out + ".tmp").c_str(), out.c_str())) {
            perror("rename");
            exit(1);
        }
        return h.bytes;
    }
};

// ilogs_sets test: zones of every kind of number of events are written and read back; returns how many differ
static u64 test_zones() {
    u64 bad = 0, n = 0, seed = 88172645463325252ULL;
    const auto rnd = [&] {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return seed;
    };
    for (u32 all : {4096u, 4095u, 3000u, 257u, 64u, 1u})
        for (u32 round = 0; round < 3000; round++) {
            u64 m[64] = {}, back[64];
            const u32 want = round < 600 ? round : (u32)(rnd() % (all + 1)), kind = round % 5;
            for (u32 i = 0; i < want; i++)
                if (const u64 x = rnd() % all; kind < 3 || x >> 8 != 2)
                    m[x >> 6] |= 1ULL << (x & 63);
            if (kind >= 3 && all > 1024)  // all events of one stretch of 256
                for (int i = 8; i < 12; i++)
                    m[i] = ~0ULL;
            if (kind == 2 || kind == 4)  // the other events instead
                for (u32 i = 0; i < all; i++)
                    m[i >> 6] ^= 1ULL << (i & 63);
            const u32 c = ones(m);
            std::vector<u8> o;
            put_raw(m, c, all, o);
            bad += o.size() != Sets::raw_bytes(c, all);
            o.resize(o.size() + 64, 0xA5);
            Sets::raw(o.data(), c, all, back);
            bad += memcmp(m, back, 512) != 0;
            n++;
        }
    printf("%lu zones written and read back, %lu wrong\n", n, bad);
    return bad;
}

int main(int argc, char** argv) {
    if (argc == 2 && !strcmp(argv[1], "test"))
        return test_zones() != 0;
    if (argc < 3)
        return 1;
    const std::string dir = argv[1];
    const int threads = atoi(argv[2]);
    const Options opt;
    omp_set_num_threads(threads);
    const double t0 = now();
    Shard s;
    s.open(dir, false);
    if (argc > 3)
        return check_sets(s, dir, atoi(argv[3])) != 0;

    SetBuilder b(s, threads);
    b.v = frequent_strings(s, std::max<u64>(s.h.n / opt.top, 1024));
    b.m = b.v.size();
    const double t1 = now();
    b.nesting = nest(b.v);
    b.collect_events();
    const double t2 = now();
    b.number_sets();
    b.choose_references();
    const double t3 = now();
    u64 depth[8] = {};
    u64 bytes;
    try {
        bytes = b.write(dir + "/sets.bin", depth);
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    printf(
        "{\"set_bytes\": %lu, \"strings\": %zu, \"sets\": %zu, \"steps\": [%lu, %lu, %lu, %lu], \"tree_s\": %.1f, \"events_s\": %.1f, \"choose_s\": %.1f, \"seconds\": %.1f}\n",
        bytes, b.m, b.ord.size(), depth[0], depth[1], depth[2], depth[3], t1 - t0, t2 - t1, t3 - t2, now() - t0);
}
