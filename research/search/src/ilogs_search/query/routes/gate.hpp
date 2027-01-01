// Candidate events from the lists of 3 bytes (included by query.hpp)
#pragma once
#include <array>
#include "core/types.hpp"
#include "index/grams.hpp"
#include "query/ask.hpp"
namespace ilogs_search {
// Events of a zone that can meet the conditions on the text, from the lists of 3 bytes (grams.hpp). A string whose
// candidates are as many as the events stored for it has no wrong ones. Bitmaps are over the parts of the zone; that of
// an event is its first part. Strings are looked up by at most OVER bytes, which lie in one part. A copy per thread
struct Gate {
    typedef std::array<u64, GW> Map;
    struct Str {
        std::vector<Grams::Cur> c;
        std::string x;
        Needle nd;
        bool exact = false, plain = true, seen = false;
        u64 rare = ~0ULL, got = 0;
        std::vector<u32> keys;
        Map m;
    };  // m: the parts of this zone that may hold it (valid if seen)
    struct Clause {
        int id;
        std::vector<Str> v;
        bool exact() const {
            for (auto& x : v)
                if (!x.exact)
                    return false;
            return true;
        }
    };
    const Grams* G = nullptr;
    std::vector<Clause> all;
    std::vector<Str> none;
    double strings = 0;
    bool on = false, proved = false, rest = false;
    u64 rank_width = 0;
    u64 part() const { return rank_width ? rank_width : G->h->part; }
    const u64* st = nullptr;
    RxGate rx;  // rest: a condition that is not in the lists; st: parts of this zone that start an event
    static Str make(const Shard& s, const Grams& G, const std::string& x, size_t most) {
        Str o;
        o.x = x;
        std::string y = x;
        if (!y.empty() && (u8)y[0] == 0xFF) {
            y.erase(0, 1);
            o.plain = false;
        }
        if (!y.empty() && ((u8)y.back() == 0xFF || (u8)y.back() == 0xFA)) {
            y.pop_back();
            o.plain = false;
        }
        if (o.plain)
            o.nd = Needle(x, s.h.C);
        std::vector<std::pair<u32, u32>> k;
        const auto keys = [&] {
            k.clear();
            for (size_t i = 0; i + 3 <= y.size(); i++) {
                const u32 g = gkey((const u8*)y.data() + i);
                k.push_back({G.k[g].df, g});
            }
        };
        keys();
        if (y.size() > OVER) {
            const size_t r = std::min_element(k.begin(), k.end()) - k.begin(),
                         a = std::min(r > OVER / 2 ? r - OVER / 2 : 0, y.size() - OVER);
            y = y.substr(a, OVER);
            keys();
        }
        std::sort(k.begin(), k.end());
        k.erase(std::unique(k.begin(), k.end()), k.end());
        if (k.size() > most)
            k.resize(most);
        if (!k.empty())
            o.rare = k[0].first;
        for (auto& a : k) {
            o.keys.push_back(a.second);
            if (a.first)
                o.c.push_back(G.cur(a.second));
        }
        return o;
    }
    Gate() {}
    Gate(const Shard& s, const Grams& G, const std::vector<Strs>& A, const Strs& N) : G(&G) {
        if (!G.h)
            return;
        for (int i = 0; i < (int)A.size(); i++) {
            const Strs& c = A[i];
            if (c.empty() || c.size() > 4096) {
                rest = true;
                continue;
            }
            std::vector<Str> v;
            bool good = true;
            for (auto& x : c) {
                Str y = make(s, G, x, c.size() <= 2 ? 12 : c.size() <= 16 ? 8 : 5);
                if (y.rare == ~0ULL) {
                    good = false;
                    break;
                }
                if (y.rare)
                    v.push_back(std::move(y));
            }
            if (good && v.size() <= 512) {
                strings += v.size();
                all.push_back({i, std::move(v)});
                on = true;
            } else
                rest = true;
        }
        const auto w = [](const Clause& v) {
            u64 t = 0;
            for (auto& x : v.v)
                t += x.rare;
            return t;
        };
        std::sort(all.begin(), all.end(), [&](const Clause& a, const Clause& b) { return w(a) < w(b); });
        for (auto& c : all)
            std::stable_sort(c.v.begin(), c.v.end(), [](const Str& a, const Str& b) {
                return a.keys < b.keys;
            });  // spellings that differ in case only have the same lists: read once
        for (auto& x : N) {
            none.push_back(make(s, G, x, 12));
            if (none.back().rare == ~0ULL)
                rest = true;
        }
    }
    // typos: each one changes at most 3 of the 3-byte pieces, so a part with a match holds all but 3 k of any pieces of
    // the string (the rarest are used)
    const Fuzzy* fz = nullptr;
    std::vector<Grams::Cur> fc;
    u32 need = 0;
    Map fm;
    void fuzzy(const Fuzzy& f) {
        if (!G || !G->h || f.p.size() + f.k > OVER || (int)f.p.size() - 2 <= 3 * f.k)
            return;
        std::vector<std::pair<u32, u32>> v;
        for (size_t i = 0; i + 3 <= f.p.size(); i++) {
            const u32 g = gkey((const u8*)f.p.data() + i);
            v.push_back({G->k[g].df, g});
        }
        std::sort(v.begin(), v.end());
        if (v.size() > 3 * (size_t)f.k + 8)
            v.resize(3 * f.k + 8);
        need = (u32)v.size() - 3 * f.k;
        for (auto& x : v)
            if (x.first)
                fc.push_back(G->cur(x.second));
        fz = &f;
        on = true;
    }
    bool shared(u64 z, const u64* lim) {  // the parts among lim that hold at least `need` pieces: 512 counters of 5
                                          // bits at a time, which start at 32 - need
        alignas(64) u64 pl[5][GW], over[GW] = {};
        for (int b = 0; b < 5; b++)
            memset(pl[b], (32 - need) >> b & 1 ? 255 : 0, sizeof pl[b]);
        for (auto& c : fc) {
            u32 b;
            const u8* p = Grams::at(c, z, b);
            if (!b)
                continue;
            alignas(64) u64 m[GW] = {};
            Grams::set(p, b, m);
            for (u32 i = 0; i < GW; i += 8) {
                __m512i x = _mm512_load_si512(m + i);
                for (int q = 0; q < 5; q++) {
                    const __m512i a = _mm512_load_si512(pl[q] + i);
                    _mm512_store_si512(pl[q] + i, _mm512_xor_si512(a, x));
                    x = _mm512_and_si512(a, x);
                }
                _mm512_store_si512(over + i, _mm512_or_si512(_mm512_load_si512(over + i), x));
            }
        }
        if (G->alias) {
            memcpy(fm.data(), lim, sizeof fm);
            return G->logical(z, over, fm.data());
        }
        u64 any = 0;
        for (u32 i = 0; i < GW; i++)
            any |= fm[i] = over[i] & lim[i];
        return any;
    }
    bool fuzzy_in(const u8* p, u64 len, u32 u, u32 z) const {
        u32 n;
        u64 step;
        gparts(len, part(), n, step);
        for (u32 v = u; v < z && v < u + n; v++)
            if (fm[v >> 6] >> (v & 63) & 1) {
                const u64 a = (v - u) * step, e = v - u + 1 == n ? len : std::min(len, a + step + OVER);
                if (fz->in(p + a, e - a))
                    return true;
            }
        return false;
    }
    static u32 left(const u64* m) {
        u32 n = 0;
        for (u32 i = 0; i < GW; i++)
            n += __builtin_popcountll(m[i]);
        return n;
    }
    // the parts of zone z, among those in m, that hold all keys of s
    bool one(Str& s, u64 z, u64* out) const {
        Map phys;
        if (G->alias)
            phys.fill(~0ULL);
        u64* m = G->alias ? phys.data() : out;
        for (auto& c : s.c) {
            u32 b;
            const u8* p = Grams::at(c, z, b);
            if (!b || !Grams::cut(p, b, m))
                return false;
        }
        return !G->alias || G->logical(z, m, out);
    }
    // on a disk: what zone(z) reads, in two rounds
    void ask(u64 z) const {
        const auto each = [&](auto f) {
            for (auto& c : all)
                for (auto& x : c.v)
                    for (auto& y : x.c)
                        f(y);
        };
        each([&](const Grams::Cur& c) { G->ask(c, z); });
        each([&](const Grams::Cur& c) { Grams::ask_data(c, z); });
    }
    // 64 parts at a time. In a word, the parts of an event are a field that ends at a bit of H: adding ones to its
    // lower bits carries into the last one if any is set
    void to_events(const u64* m, u64* e) const {
        int lw = 0, lb = 0;
        for (int w = 0; w < (int)GW; w++) {
            e[w] = 0;
            const u64 S = st[w], x = m[w];
            if (x) {
                const u64 F = S | 1, H = (F >> 1) | (1ULL << 63);
                u64 r = _pext_u64((((x & ~H) + ~H) | x) & H, H);
                if (!(S & 1)) {
                    if (r & 1)
                        e[lw] |= 1ULL << lb;
                    r &= ~1ULL;
                }
                e[w] |= _pdep_u64(r, F);
            }
            if (S) {
                lw = w;
                lb = 63 - __builtin_clzll(S);
            }
        }
    }
    static u32 start(const u64* st, u64 i) {
        u32 w = 0;
        for (u32 c; i >= (c = __builtin_popcountll(st[w])); w++)
            i -= c;
        return 64 * w + __builtin_ctzll(_pdep_u64(1ULL << i, st[w]));
    }  // the first part of event i of a zone
    // the same as zone() for one event, of at most 64 parts, that starts at part u; then its text can be checked
    bool event(u64 z, u32 u) {
        st = G->starts + z * GW;
        const u32 n = end(u) - u;
        if (n > 64 || fz) {
            Map m{};
            m[u >> 6] = 1ULL << (u & 63);
            return zone(z, m.data());
        }
        const auto look = [&](Str& s) {
            u64 x = n >= 64 ? ~0ULL : (1ULL << n) - 1;
            for (auto& c : s.c) {
                u32 b;
                const u8* p = Grams::at(c, z, b);
                if (!b || !(x &= G->event_some(p, b, z, u, n))) {
                    x = 0;
                    break;
                }
            }
            s.seen = x;
            if (x) {
                const u32 w = u >> 6, k = u & 63;
                s.m[w] = x << k;
                if (w + 1 < GW)
                    s.m[w + 1] = k ? x >> (64 - k) : 0;
            }
            return x != 0;
        };
        for (auto& C : all) {
            bool any = false;
            for (auto& s : C.v)
                any |= look(s);
            if (!any)
                return false;
        }
        if (rx.on) {
            bool any = false;
            const u32 w = u >> 6, k = u & 63;
            for (auto& y : rx.w) {
                y.on = true;
                for (auto& g : y.g) {
                    u64 x = n >= 64 ? ~0ULL : (1ULL << n) - 1;
                    for (auto& f : g.c) {
                        u64 o = 0;
                        for (auto& c : f) {
                            u32 b;
                            const u8* p = Grams::at(c, z, b);
                            if (b)
                                o |= G->event_some(p, b, z, u, n);
                        }
                        if (!(x &= o))
                            break;
                    }
                    if (!x) {
                        y.on = false;
                        break;
                    }
                    g.m[w] = x << k;
                    if (w + 1 < GW)
                        g.m[w + 1] = k ? x >> (64 - k) : 0;
                }
                any |= y.on;
            }
            if (!any)
                return false;
        }
        for (auto& s : none)
            if (s.rare != ~0ULL)
                look(s);
        return true;
    }
    u32 end(u32 u) const {
        u32 w = ++u >> 6;
        if (w >= GW)
            return GZ;
        u64 a = st[w] & (~0ULL << (u & 63));
        while (!a && ++w < GW)
            a = st[w];
        return a ? 64 * w + __builtin_ctzll(a) : GZ;
    }  // one past the parts of the event that starts at part u
    void to_parts(const u64* e, u64* m)
        const {  // on for the parts after a start in e, off after another start: a running xor of the changes
        u64 on = 0;
        for (u32 w = 0; w < GW; w++) {
            const u64 S = st[w];
            if (S == ~0ULL) {
                m[w] = e[w];
                on = e[w] >> 63;
                continue;
            }
            const u64 F = S | 1;
            u64 v = _pext_u64(e[w] | (S & 1 ? 0 : on), F);
            v ^= v << 1;
            const u64 t = _pdep_u64(v, F);
            m[w] = (u64)_mm_cvtsi128_si64(
                _mm_clmulepi64_si128(_mm_set_epi64x(0, (long long)t), _mm_set1_epi8((char)0xFF), 0));
            on = m[w] >> 63;
        }
    }
    // m: events to look at (their first parts), then those left; false: none. parts: all parts of the events in m, when
    // known; plus: events that match the expression in another way
    bool zone(u64 z, u64* m, int skip = -1, const u64* parts = nullptr, const u64* plus = nullptr) {
        st = G->starts + z * GW;
        for (auto& C : all)
            if (C.id != skip) {
                Map lim;
                if (parts)
                    memcpy(lim.data(), parts, sizeof lim), parts = nullptr;
                else
                    to_parts(m, lim.data());
                Map acc{};
                const Str* prev = nullptr;
                bool any = false;
                for (auto& s : C.v) {
                    if (prev && prev->keys == s.keys) {
                        s.seen = prev->seen;
                        if (s.seen)
                            s.m = prev->m;
                    } else {
                        s.m = lim;
                        s.seen = one(s, z, s.m.data());
                        if (s.seen) {
                            any = true;
                            for (u32 i = 0; i < GW; i++)
                                acc[i] |= s.m[i];
                        }
                    }
                    prev = &s;
                }
                if (!any)
                    return false;
                to_events(acc.data(), m);
            }
        if (fz) {
            Map lim;
            to_parts(m, lim.data());
            if (!shared(z, lim.data()))
                return false;
            to_events(fm.data(), m);
        }
        if (rx.on && skip < 1 << 20) {
            Map lim, acc{}, e, one;
            to_parts(m, lim.data());
            bool any = false;
            for (auto& x : rx.w) {
                x.on = false;
                bool all = true;
                for (size_t i = 0; i < x.g.size() && all; i++) {
                    Map all_bits;
                    if (G->alias)
                        all_bits.fill(~0ULL);
                    if (!RxGate::parts(x.g[i], z, G->alias ? all_bits : lim)) {
                        all = false;
                        break;
                    }
                    if (G->alias) {
                        auto bits = x.g[i].m;
                        x.g[i].m = lim;
                        if (!G->logical(z, bits.data(), x.g[i].m.data())) {
                            all = false;
                            break;
                        }
                    }
                    to_events(x.g[i].m.data(), e.data());
                    if (!i)
                        one = e;
                    else {
                        u64 a = 0;
                        for (u32 k = 0; k < GW; k++)
                            a |= one[k] &= e[k];
                        all = a;
                    }
                }
                if (!all)
                    continue;
                x.on = any = true;
                for (u32 k = 0; k < GW; k++)
                    acc[k] |= one[k];
            }
            if (plus)
                for (u32 k = 0; k < GW; k++)
                    any |= (acc[k] |= plus[k] & m[k]) != 0;
            if (!any)
                return false;
            memcpy(m, acc.data(), sizeof acc);
        }  // plus: events that match in another way
        for (auto& s : none)
            if (s.rare != ~0ULL) {
                to_parts(m, s.m.data());
                s.seen = s.rare && one(s, z, s.m.data());
                if (s.seen && s.exact) {
                    Map e;
                    to_events(s.m.data(), e.data());
                    u64 any = 0;
                    for (u32 i = 0; i < GW; i++)
                        any |= m[i] &= ~e[i];
                    if (!any)
                        return false;
                }
            }
        return true;
    }
    // is string s in the event at p with len bytes, whose first part is u and last part before z? Only the parts that
    // can hold it are read
    bool in(const Str& s, const u8* p, u64 len, u32 u, u32 z) const {
        if (!s.seen)
            return false;
        if (!s.plain) {
            for (u32 v = u; v < z; v++)
                if (s.m[v >> 6] >> (v & 63) & 1)
                    return true;
            return false;
        }
        if (z == u + 1)
            return (s.m[u >> 6] >> (u & 63) & 1) && (hint_pages(p, len), s.nd.in(p, len));
        u32 n;
        u64 step;
        gparts(len, part(), n, step);
        const u64 x = s.x.size() > OVER ? s.x.size() : 0;
        for (u32 v = u; v < z && v < u + n; v++)
            if (s.m[v >> 6] >> (v & 63) & 1) {
                const u64 i = v - u, a = i * step > x ? i * step - x : 0,
                          e = i + 1 == n ? len : std::min(len, i * step + step + OVER + x);
                hint_pages(p + a, e - a);
                if (s.nd.in(p + a, e - a))
                    return true;
            }
        return false;
    }
    // counts the events every string may be in (reads its lists once)
    void prove(const Shard& s, int T) {
        if (proved)
            return;
        proved = true;
        std::vector<Str*> v;
        for (auto& c : all)
            for (auto& x : c.v)
                v.push_back(&x);
        for (auto& x : none)
            if (x.rare != ~0ULL)
                v.push_back(&x);
        if (v.size() > 24)
            return;
        const u64 nz = G->h->nz;
        for (Str* x : v) {
            u64 c;
            EvRec local;
            const EvRec* r =
                x->plain && x->x.size() >= 3 ? s.ht_events((const u8*)x->x.data(), x->x.size(), c, local) : nullptr;
            std::atomic<u64> got{0};
            std::atomic<u64> nx{0};
            parallel(T, [&](int) {
                Str y = *x;
                Gate g;
                u64 mine = 0;
                for (u64 a; (a = nx.fetch_add(32)) < nz;)
                    for (u64 i = a; i < std::min(nz, a + 32); i++) {
                        const u64 z = nz - 1 - i;
                        Map m, e;
                        m.fill(~0ULL);
                        if (!one(y, z, m.data()))
                            continue;
                        g.st = G->starts + z * GW;
                        g.to_events(m.data(), e.data());
                        mine += left(e.data());
                    }
                got += mine;
            });
            x->got = got;
            x->exact = r && got == r->docs;
        }
    }
    bool sure(int skip = -1) const {
        for (auto& c : all)
            if (c.id != skip && !c.exact())
                return false;
        for (auto& x : none)
            if (!x.exact)
                return false;
        return !rest;
    }  // no string needs the text
};
// The lists of 3 bytes over the best events of every classifier (Cols::best), in the order of their scores (best.bin,
// optional, ilogs_grams .. best): a zone holds the next best events, so the first zones with enough matches have the
// answer. Then at GrHeader::x: events of the segment, number of classifiers, a BestOf for each: its zones and events
// here, and a hash of those
struct BestOf {
    char name[48];
    u64 z0, z1, o0, o1, hash;
};
struct Best {
    Grams g;
    // A logical rank keeps its score and event. Only its first physical
    // part within the containing zone can be shared with another rank.
    const u16* slot = nullptr;
    std::vector<BestOf> of;
    static std::vector<u32> events(const Cols& C, std::vector<BestOf>& of) {
        std::vector<u32> v;
        for (auto& [nm, b] : C.best) {
            BestOf x{};
            snprintf(x.name, sizeof x.name, "%s", nm.c_str());
            x.o0 = v.size();
            x.hash = ht_hash((const u8*)b.data(), b.size() * 4);
            v.insert(v.end(), b.begin(), b.end());
            x.o1 = v.size();
            of.push_back(x);
        }
        return v;
    }
    void open(const std::string& dir, bool ram, const Cols& C, u64 n) {
        if (access((dir + "/best.bin").c_str(), F_OK) || C.best.empty())
            return;
        std::vector<BestOf> w;
        const u64 N = events(C, w).size();
        g.open(dir, ram, N, "/best.bin");
        const u64* x = (const u64*)(g.r.p + g.h->x);
        of.assign((const BestOf*)(x + 2), (const BestOf*)(x + 2) + x[1]);
        if (g.h->magic == GR_RANKED)
            slot = (const u16*)g.r.held(g.h->x + 16 + of.size() * sizeof(BestOf), N * sizeof(u16));
        bool same = x[0] == n && of.size() == w.size();
        for (size_t i = 0; same && i < w.size(); i++)
            same = !strcmp(of[i].name, w[i].name) && of[i].hash == w[i].hash;
        if (!same)
            throw std::runtime_error("best.bin does not belong to the scores of " + dir);
    }
    const BestOf* find(const std::string& nm) const {
        for (auto& x : of)
            if (nm == x.name)
                return &x;
        return nullptr;
    }
};
struct Cand {
    u64 d;
    u32 u;
};  // an event and its first part in the zone
}  // namespace ilogs_search
