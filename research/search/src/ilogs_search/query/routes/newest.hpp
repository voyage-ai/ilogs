// The newest events that can meet all conditions, from the lists of 3 bytes (included by query.hpp): zones in batches,
// so that memory is fetched ahead, and work only where parts are left
#pragma once
#include "core/switches.hpp"
#include <vector>
#include "core/types.hpp"
#include <memory>
#include <mutex>
#include "index/rows.hpp"
#include "query/filter.hpp"
#include "query/routes/gate.hpp"
namespace ilogs_search {
// Events as a bitmap, and which zones of 4096 have one. Kept for the next query and given back empty, so a small set
// costs little
struct Marks {
    std::vector<u64> w;
    std::vector<u8> z;
    u64 count = 0;
    void add(u64 d) {
        w[d >> 6] |= 1ULL << (d & 63);
        z[d >> 12] = 1;
    }
    void add_shared(u64 d) {
        const u64 m = 1ULL << (d & 63);
        if (!(__atomic_load_n(&w[d >> 6], __ATOMIC_RELAXED) & m))
            __atomic_fetch_or(&w[d >> 6], m, __ATOMIC_RELAXED);
        if (!__atomic_load_n(&z[d >> 12], __ATOMIC_RELAXED))
            __atomic_store_n(&z[d >> 12], (u8)1, __ATOMIC_RELAXED);
    }
    bool has(u64 d) const { return w[d >> 6] >> (d & 63) & 1; }
    bool may(u64 a, u64 e) const {
        for (u64 b = a >> 12; b <= (e - 1) >> 12; b++)
            if (z[b])
                return true;
        return false;
    }  // any in [a, e), by zones
    static std::vector<std::unique_ptr<Marks>>& pool() {
        static std::vector<std::unique_ptr<Marks>> v;
        return v;
    }
    static Lock& lock() {
        static Lock m;
        return m;
    }
    struct Back {
        void operator()(Marks* s) const {
            for (size_t b = 0; b < s->z.size(); b++)
                if (s->z[b]) {
                    memset(&s->w[b * 64], 0, 512);
                    s->z[b] = 0;
                }
            std::lock_guard<Lock> g(lock());
            pool().emplace_back(s);
        }
    };
    typedef std::unique_ptr<Marks, Back> P;
    static void warm(u64 n, int k) {
        std::vector<P> v;
        while (k--)
            v.push_back(get(n));
    }  // so that no query waits for new memory
    static P get(u64 n) {
        Marks* s = nullptr;
        {
            std::lock_guard<Lock> g(lock());
            auto& v = pool();
            if (!v.empty()) {
                s = v.back().release();
                v.pop_back();
            }
        }
        if (!s)
            s = new Marks;
        const u64 k = (n + 4095) / 4096;
        if (s->z.size() < k) {
            s->w.resize(k * 64 + 1, 0);
            s->z.resize(k, 0);
        }
        return P(s);
    }
};
typedef std::vector<std::pair<u64, u64>> Ranges;
// The newest k different events among those offered; lo: only events from here on are of use
struct Top {
    size_t k;
    u64 lo;
    std::vector<u32> v;
    Top(size_t k, u64 lo) : k(k), lo(lo) {}
    void add(u32 d) {
        if (k > 64) {
            v.push_back(d);
            if (v.size() >= 2 * k + 1024)
                trim();
            return;
        }
        size_t i = v.size();
        while (i && v[i - 1] < d)
            i--;
        if (i && v[i - 1] == d)
            return;
        v.insert(v.begin() + i, d);
        if (v.size() > k)
            v.pop_back();
        if (v.size() == k)
            lo = std::max<u64>(lo, (u64)v.back() + 1);
    }
    void trim() {
        std::sort(v.begin(), v.end(), std::greater<u32>());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        if (v.size() > k)
            v.resize(k);
        if (v.size() == k)
            lo = std::max<u64>(lo, (u64)v.back() + 1);
    }
};
// The newest events on the rows of some strings that pass the filter, from the events of the rows (rows.hpp), no text.
// Of a stretch of events [cut, from) first the newest event of every 64 rows, of which most that are wanted are found;
// then only the 64 rows whose newest event is newer than the last one wanted
struct Direct {
    const RowTab& E;
    const Filt& f;
    MxValues X1;
    const u32* X2;
    struct Mem {
        std::vector<u32> buf;
        std::vector<std::pair<u32, u64>> todo;
    };
    static Mem& mem() {
        static thread_local Mem m;
        return m;
    }
    Ranges ends, mid;
    std::vector<u32> few;
    std::vector<u32>& buf;
    std::vector<std::pair<u32, u64>>& todo;
    u64 rows = 0, blocks = 0, from = 0;
    Direct(const RowTab& E, const Filt& f, MxValues X1, const u32* X2, const Ranges& R, int T)
        : E(E), f(f), X1(X1), X2(X2), buf(mem().buf), todo(mem().todo), T(T) {
        easy(f);
        for (auto& r : R) {
            rows += r.second - r.first;
            const u64 a = (r.first + 63) / 64, e = r.second / 64;
            if (a + 64 >= e) {
                ends.push_back(r);
                continue;
            }
            if (r.first < a * 64)
                ends.push_back({r.first, a * 64});
            if (e * 64 < r.second)
                ends.push_back({e * 64, r.second});
            mid.push_back({a, e});
            blocks += e - a;
        }
        for (size_t i = 0; i < ends.size();) {
            Ranges v;
            u64 m = 0;
            while (i < ends.size() && v.size() < 64) {
                v.push_back(ends[i]);
                m += ends[i].second - ends[i].first;
                i++;
            }
            const size_t a = few.size();
            few.resize(a + m + 8);
            E.bag(v.data(), v.size(), few.data() + a);
            few.resize(a + m);
        }
    }
    const int T;
    int team(size_t blocks) const {
        const bool small = switches().small;
        return (int)std::min<size_t>(T, 1 + blocks / (small ? 2 : 700));
    }  // a thread for 100 us of work
    static constexpr double OPEN = 1.7e-7;  // seconds for 64 rows, about
    double open() const {
        return OPEN * (bm || col || f.k == Filt::ALL ? 1 : 5);
    }  // a filter that may() cannot look up: every event is tested
    double cost() const { return blocks * open(); }
    std::vector<u32> some;
    double each =
        0;  // the newest event of a sample of the blocks of 64 rows, newest first; how many blocks each stands for
    void sample() {
        const u64 st = std::max<u64>(1, blocks / 1024);
        u64 left = 0;
        if (g_on_disk)
            for (auto& r : mid) {
                for (left = r.first + left * 16; left + 16 <= r.second; left += 16 * st)
                    hint_pages(X1 + left, 16 * sizeof(MxCode));
                left = (left - r.second) / 16 % st;
            }
        left = 0;
        for (auto& r : mid) {
            u64 a = r.first + left * 16;
            for (; a + 16 <= r.second; a += 16 * st) {
                const size_t i = some.size();
                some.resize(i + 16);
                _mm512_storeu_si512(some.data() + i, X1.get(a));
            }
            left = (a - r.second) / 16 % st;
            if (some.size() > 8192)
                break;
        }
        each = some.empty() ? 0 : (double)blocks / some.size();
    }
    // The sample is put in order only as far as it is read: a search over many segments takes one in each, and
    // mostly looks at its first few. some[0, sorted) are its newest, newest first
    size_t sorted = 0;
    void order(size_t m) {
        if (m <= sorted)
            return;
        if (m > some.size() / 16) {  // much of it: all the rest at once
            std::sort(some.begin() + sorted, some.end(), std::greater<u32>());
            sorted = some.size();
            return;
        }
        std::partial_sort(some.begin() + sorted, some.begin() + m, some.end(), std::greater<u32>());
        sorted = m;
    }
    u32 nth(size_t i) {
        if (i >= sorted)
            order(std::max(i + 1, 2 * sorted));
        return some[i];
    }
    size_t newer(u64 x) const {  // how many of the sample are at least x
        size_t c = 0;
        for (u32 y : some)
            c += y >= x;
        return c;
    }
    // of 16 events those that may pass: one condition of the filter that all must meet, looked up at once
    const u64* bm = nullptr;
    const u8* col = nullptr;
    int wide = 4;
    u32 least = 0, most = ~0u;
    void easy(const Filt& x) {
        if (bm)
            return;
        if (x.k == Filt::AND)
            for (auto& s : x.sub)
                easy(s);
        else if (x.k == Filt::SET) {
            if (x.one)
                bm = x.one;
            else if (x.codes.size() == 1 && x.also.empty())
                col = x.col->p, wide = x.col->w, least = most = x.codes[0];
        } else if (x.k == Filt::RANGE && !x.len && x.col->w == 4)
            col = x.col->p, wide = 4, least = (u32)std::min<u64>(x.lo, ~0u), most = (u32)std::min<u64>(x.hi, ~0u);
    }
    __mmask16 may(__m512i x, __mmask16 m) const {
        if (bm)
            return _mm512_mask_test_epi32_mask(
                m, _mm512_mask_i32gather_epi32(x, m, _mm512_srli_epi32(x, 5), bm, 4),
                _mm512_sllv_epi32(_mm512_set1_epi32(1), _mm512_and_si512(x, _mm512_set1_epi32(31))));
        if (col) {
            const __m512i v =
                wide == 4   ? _mm512_mask_i32gather_epi32(x, m, x, col, 4)
                : wide == 2 ? _mm512_and_si512(_mm512_mask_i32gather_epi32(x, m, x, col, 2), _mm512_set1_epi32(0xFFFF))
                            : _mm512_and_si512(_mm512_mask_i32gather_epi32(x, m, x, col, 1), _mm512_set1_epi32(255));
            return _mm512_mask_cmple_epu32_mask(_mm512_mask_cmpge_epu32_mask(m, v, _mm512_set1_epi32((int)least)), v,
                                                _mm512_set1_epi32((int)most));
        }
        return m;
    }
    void take(Top& t, u32* gone, const u32* d, size_t n) const {
        alignas(64) u32 o[16];
        const __m512i F = _mm512_set1_epi32((int)from);
        for (size_t i = 0; i < n; i += 16) {
            if (g_on_disk && i % 1024 == 0)
                for (size_t j = i; j < std::min(n, i + 1024); j++)
                    if (d[j] >= t.lo && d[j] < from)
                        f.ask(d[j]);
            const __mmask16 in = n - i >= 16 ? 0xFFFF : (1u << (n - i)) - 1;
            const __m512i x = _mm512_maskz_loadu_epi32(in, d + i);
            __mmask16 m =
                _mm512_mask_cmpge_epu32_mask(_mm512_mask_cmplt_epu32_mask(in, x, F), x, _mm512_set1_epi32((int)t.lo));
            if (!m || !(m = may(x, m)))
                continue;
            _mm512_store_si512(o, _mm512_maskz_compress_epi32(m, x));
            const int c = __builtin_popcount(m);
            for (int j = 0; j < c; j++)
                if (o[j] >= t.lo) {
                    u32& g = gone[o[j] & 255];
                    if (g == o[j])
                        continue;
                    g = o[j];
                    if (f.test(o[j]))
                        t.add(o[j]);
                }
        }
    }
    // seconds to collect the events of [cut, ..), about; and the oldest cut below upto that takes at most b seconds.
    // Events from `marked` on are collected already (more): only the blocks between count
    static constexpr double SET = 3.5e-7;
    u64 marked = ~0ULL;
    double cost(u64 cut) {
        if (some.empty())
            sample();
        if (marked == ~0ULL)
            return few.size() * 2e-9 + blocks * 2e-10 + (newer(cut) + (each > 1.5)) * each * SET;
        if (cut >= marked)
            return 0;
        return blocks * 2e-10 + (newer(cut) - newer(marked) + (each > 1.5)) * each * SET;
    }
    u64 reach(u64 upto, u64 d0, double b) {
        if (marked == ~0ULL) {
            if (few.size() * 2e-9 + blocks * SET <= b)
                return d0;
            if (some.empty())
                sample();
            const size_t i = (size_t)(std::max(0.0, b - blocks * 2e-10) / SET / each);
            return i < 2                                  ? upto
                   : i >= some.size()                     ? d0
                   : std::max<u64>(d0, nth(i) + 1) < upto ? std::max<u64>(d0, nth(i) + 1)
                                                          : upto;
        }
        if (marked <= d0)
            return d0;
        if (some.empty())
            sample();
        if (each <= 0)
            return d0;
        const size_t c = newer(marked);
        if ((blocks - std::min<double>(blocks, c * each)) * SET + blocks * 2e-10 <= b)
            return d0;
        const size_t i = c + (size_t)(std::max(0.0, b - blocks * 2e-10) / SET / each);
        const u64 r = i >= some.size() ? d0 : std::max<u64>(d0, nth(i) + 1);
        return std::min(std::min(r, marked), upto);  // what is marked costs nothing more
    }
    // Filter encoded blocks in one comparison and decode only survivors.
    void blocks_from(u64 cut, u64 below = ~0ull) {
        todo.clear();
        constexpr u32 width = sizeof(MxCode);
        if (cut > X1.last || below <= cut)
            return;
        const u32 end = X1.code((u32)cut);
        const u32 begin = below > X1.last ? 0u : X1.code((u32)below) + 1;
        if (end < begin)
            return;
        const auto top = width == 1 ? _mm512_set1_epi8((u8)end) : _mm512_set1_epi16((uint16_t)end);
        const auto bottom = width == 1 ? _mm512_set1_epi8((u8)begin) : _mm512_set1_epi16((uint16_t)begin);
        if (g_on_disk)
            for (auto& r : mid)
                for (u64 b = r.first / 64; b * 64 < r.second; b++)
                    if (X2[b] >= cut)
                        hint_pages(X1 + b * 64, width * 64);
        constexpr u64 pack = 64 / width;

        alignas(64) MxCode tmp[pack];
        for (auto& r : mid) {
            for (u64 a = r.first, e = r.second; a < e;) {
                if (a % 64 == 0 && a + 64 <= e && X2[a / 64] < cut) {
                    a += 64;
                    continue;
                }
                const u64 z = std::min(e, a + 64 - a % 64);
                for (; a < z; a += pack) {
                    const u64 valid = _bzhi_u64(~0ull, z - a);
                    const auto p = X1 + a;
                    __m512i x;
                    u64 matches;
                    if constexpr (width == 1) {
                        x = _mm512_maskz_loadu_epi8(valid, p);
                        matches = _mm512_mask_cmple_epu8_mask(valid, x, top);
                        if (begin)
                            matches = _mm512_mask_cmpge_epu8_mask(matches, x, bottom);
                    } else {
                        x = _mm512_maskz_loadu_epi16(valid, p);
                        matches = _mm512_mask_cmple_epu16_mask(valid, x, top);
                        if (begin)
                            matches = _mm512_mask_cmpge_epu16_mask(matches, x, bottom);
                    }
                    if (!matches)
                        continue;
                    _mm512_store_si512(tmp, x);
                    for (; matches; matches &= matches - 1) {
                        const u32 i = __builtin_ctzll(matches);
                        todo.push_back({X1.bound(tmp[i]), a + i});
                    }
                }
                a = z;
            }
        }
    }
    // m gets the events of [cut, upto). A later call, with a lower cut and no higher upto, only reads the 64 rows
    // whose newest event is below the last cut: the older events of the rows read so far wait in `older`
    std::vector<u32> older;
    size_t opened = 0;  // 64 rows read by the last call
    void more(u64 cut, u64 upto, Marks& m) {
        if (cut >= marked)
            return;
        const bool first = marked == ~0ULL;
        blocks_from(cut, marked);
        marked = cut;
        opened = todo.size();
        const int U = team(3 * todo.size());  // setting bits takes longer than looking for the newest
        const auto put = [&](const u32* d, size_t n, std::vector<u32>& rest) {
            u32 last = ~0u;
            for (size_t i = 0; i < n; i++) {
                const u32 x = d[i];
                if (x == last)
                    continue;
                last = x;
                if (x < cut)
                    rest.push_back(x);
                else if (x < upto) {
                    if (U > 1)
                        m.add_shared(x);
                    else
                        m.add(x);
                }
            }
        };
        {
            std::vector<u32> was;
            was.swap(older);
            older.reserve(was.size());
            put(was.data(), was.size(), older);
        }
        if (first)
            put(few.data(), few.size(), older);
        std::atomic<size_t> nx{0};
        std::mutex mx;
        const size_t G = g_on_disk ? 256 : 64;  // at a time: all are needed, so on a disk many reads overlap
        parallel(U, [&](int) {
            std::vector<u32> o(64 * G + 8), rest;
            std::pair<u64, u64> v[256];
            for (size_t a; (a = nx.fetch_add(G)) < todo.size();) {
                const int c = (int)std::min(G, todo.size() - a);
                int m = 0;  // blocks that follow each other in one go: they share lines of rows.bin
                for (int i = 0; i < c; i++) {
                    const u64 at = todo[a + i].second * 64;
                    if (m && v[m - 1].second == at)
                        v[m - 1].second += 64;
                    else
                        v[m++] = {at, at + 64};
                }
                E.bag(v, m, o.data());
                put(o.data(), 64 * c, U > 1 ? rest : older);
            }
            if (U > 1 && !rest.empty()) {
                std::lock_guard<std::mutex> l(mx);
                older.insert(older.end(), rest.begin(), rest.end());
            }
        });
    }
    // the newest k of [cut, from) to out
    void window(u64 cut, u64 upto, size_t k, std::vector<u64>& out) {
        from = upto;
        Top t(k, cut);
        u32 gone[256];
        memset(gone, 255, sizeof gone);
        take(t, gone, few.data(), few.size());
        blocks_from(t.lo);
        buf.resize(std::max<size_t>(buf.size(), todo.size()));
        // Below this point the bound might name an event outside the block.
        const u32 certain = X1.certain_begin();
        size_t valid = 0;
        for (const auto& item : todo)
            if (item.first >= certain)
                buf[valid++] = item.first;
        take(t, gone, buf.data(), valid);
        if (t.v.size() >= k) {
            todo.erase(std::remove_if(todo.begin(), todo.end(), [&](auto& x) { return x.first < t.lo; }), todo.end());
            if (todo.size() < 4096)
                std::sort(todo.rbegin(), todo.rend());
        }
        const int U = team(todo.size());
        std::atomic<size_t> nx{0};
        std::atomic<u64> lo{t.lo};
        std::mutex mx;
        parallel(U, [&](int) {
            Top me = Top(k, lo.load());
            std::vector<u32> o(64 * 64 + 8);
            std::pair<u64, u64> v[64];
            u32 seen[256];
            memcpy(seen, gone, sizeof seen);
            for (size_t a; (a = nx.fetch_add(32)) < todo.size();) {
                me.lo = std::max(me.lo, lo.load(std::memory_order_relaxed));
                int c = 0;
                for (size_t i = a; i < std::min(todo.size(), a + 32); i++)
                    if (todo[i].first >= me.lo) {
                        const u64 b = todo[i].second * 64;
                        v[c++] = {b, b + 64};
                    }
                if (!c)
                    continue;
                E.bag(v, c, o.data());
                take(me, seen, o.data(), 64 * c);
                u64 x = lo.load(std::memory_order_relaxed);
                while (me.lo > x && !lo.compare_exchange_weak(x, me.lo)) {
                }
            }
            std::lock_guard<std::mutex> l(mx);
            for (u32 d : me.v)
                t.v.push_back(d);
        });
        t.trim();
        out.insert(out.end(), t.v.begin(), t.v.end());
    }
    // the tables (near.hpp) of the rarest condition of the filter that has them for all its values
    static bool values(const Filt& f, std::vector<NearCol>& N, u64& count) {
        if (f.k == Filt::AND) {
            bool any = false;
            for (auto& x : f.sub)
                any |= values(x, N, count);
            return any;
        }
        if (f.k != Filt::SET || f.codes.empty() || f.codes.size() > 4)
            return false;
        u64 c = 0;
        for (u32 i : f.codes) {
            if (i >= f.col->near.size() || !f.col->near[i])
                return false;
            c += f.col->count[i];
        }
        if (!N.empty() && c >= count)
            return false;
        N.clear();
        for (u32 i : f.codes)
            N.push_back(f.col->near[i]);
        count = c;
        return true;
    }
    static bool worth(const Ranges& R) {
        u64 b = 0;
        for (auto& r : R)
            b += (r.second - r.first) / Near::BL;
        return b >= 4 * R.size() && b;
    }
    // the newest k events before upto that pass, from tables of the newest event with a value in every 1024 rows.
    // false: b seconds used up; upto: all from there on are in out
    bool near(const Ranges& R, const std::vector<NearCol>& N, u64 n1, u64& upto, size_t k, double b,
              std::vector<u64>& out) {
        const double end = now() + b;
        from = upto;
        Top t(k, f.d0);
        u32 gone[256];
        memset(gone, 255, sizeof gone);
        constexpr u64 BL = Near::BL, L2 = Near::L2;
        typedef std::pair<u32, u64> It;
        std::vector<It> v, up;
        Ranges loose, full;
        const auto best = [&](u64 i) {  // of group i
            u32 x = 0;
            for (auto& p : N)
                x = std::max(x, p.top[i]);
            return x;
        };
        // the tables are of the very values that the filter asks for: their events need no test
        const bool sure = f.k == Filt::SET && !f.dead;
        const auto offer = [&](u32 x) {
            if (x <= from && x > t.lo) {
                u32& g = gone[(x - 1) & 255];
                if (g != x - 1) {
                    g = x - 1;
                    if (sure || f.test(x - 1))
                        t.add(x - 1);
                }
            }
        };
        const auto see = [&](u64 a, u64 e) {  // blocks [a, e)
            while (a < e) {
                const u64 g = a / L2, z = std::min(e, (g + 1) * L2);
                const u64 in = (z - a == 64 ? ~0ULL : ((1ULL << (z - a)) - 1) << (a % L2));
                a = z;
                if (N.size() == 1) {
                    const NearGroup& y = N[0].g[g];
                    if (y.top <= t.lo)
                        continue;
                    u64 m = y.has & in;
                    const u8* const p = y.data(N[0].e);
                    for (u32 i = m ? __builtin_popcountll(y.has & ((m & -m) - 1)) : 0; m; m &= m - 1) {
                        const u32 x = y.get(p, i++);
                        if (x > t.lo) {
                            offer(x);
                            v.push_back({x, g * L2 + __builtin_ctzll(m)});
                        }
                    }
                    continue;
                }
                u32 w[64];
                u64 any = 0;
                for (auto& c : N) {
                    const NearGroup& y = c.g[g];
                    if (y.top <= t.lo)
                        continue;
                    u64 m = y.has & in;
                    const u8* const p = y.data(c.e);
                    for (u32 i = m ? __builtin_popcountll(y.has & ((m & -m) - 1)) : 0; m; m &= m - 1) {
                        const int j = __builtin_ctzll(m);
                        const u32 x = y.get(p, i++);
                        w[j] = any >> j & 1 ? std::max(w[j], x) : x;
                        any |= 1ULL << j;
                    }
                }
                for (; any; any &= any - 1) {
                    const int j = __builtin_ctzll(any);
                    if (w[j] > t.lo) {
                        offer(w[j]);
                        v.push_back({w[j], g * L2 + j});
                    }
                }
            }
        };
        for (auto& r : R) {
            const u64 a = (r.first + BL - 1) / BL, e = r.second / BL;
            if (a >= e) {
                loose.push_back(r);
                continue;
            }
            if (r.first < a * BL)
                loose.push_back({r.first, a * BL});
            if (e * BL < r.second)
                loose.push_back({e * BL, r.second});
            full.push_back({a, e});
        }
        // on a disk: groups [a, e) of all tables, then their numbers
        const auto soon = [&](u64 a, u64 e) {
            for (auto& c : N)
                hint_pages(c.g + a, (e - a) * sizeof(NearGroup));
        };
        const auto numbers = [&](u64 i) {
            for (auto& c : N)
                if (c.g[i].top > t.lo)
                    hint_pages(c.g[i].data(c.e), c.g[i].bytes());
        };
        if (g_on_disk) {
            const auto both = [&](auto f) {
                for (auto& r : full) {
                    f(r.first / L2);
                    f((r.second - 1) / L2);
                }
            };
            for (auto& r : full)
                for (auto& c : N)
                    hint_pages(c.top + r.first / L2, (r.second / L2 - r.first / L2) * 4);
            both([&](u64 i) { soon(i, i + 1); });
            both(numbers);
        }
        for (auto& r : full) {
            const u64 a = (r.first + L2 - 1) / L2, e = r.second / L2;
            if (a >= e) {
                see(r.first, r.second);
                continue;
            }
            see(r.first, a * L2);
            see(e * L2, r.second);
            for (u64 i = a; i < e; i++) {
                const u32 x = best(i);
                if (x > t.lo) {
                    offer(x);
                    up.push_back({x, i});
                }
            }
        }
        {
            u32 i = 0;
            if (g_on_disk)  // the newest first, so that few groups are read, 16 at a time
                std::sort(up.rbegin(), up.rend());
            for (auto& x : up) {
                if (g_on_disk && i % 16 == 0 && x.first > t.lo) {
                    const size_t z = std::min<size_t>(up.size(), i + 16);
                    for (size_t j = i; j < z; j++)
                        soon(up[j].second, up[j].second + 1);
                    for (size_t j = i; j < z; j++)
                        numbers(up[j].second);
                }
                if (++i % 64 == 0 && now() > end)
                    return false;
                if (x.first > t.lo)
                    see(x.second * L2, x.second * L2 + L2);
            }
        }  // many rows and nothing found: no time for all of them
        std::vector<u32> o(64 * 64 + 8);
        std::pair<u64, u64> w[64];
        int c = 0;
        u64 total = 0;
        const auto flush = [&] {
            u64 m = 0;
            for (int i = 0; i < c; i++)
                m += w[i].second - w[i].first;
            if (c) {
                E.bag(w, c, o.data());
                take(t, gone, o.data(), m);
            }
            c = 0;
            total = 0;
        };
        const auto open = [&](u64 a, u64 e) {
            while (a < e) {
                const u64 z = std::min(e, a / 64 * 64 + 64);
                if (X1[a / 64] >= t.lo) {
                    if (total + z - a > 64 * 64)
                        flush();
                    if (c && w[c - 1].second == a)
                        w[c - 1].second = z;
                    else
                        w[c++] = {a, z};
                    total += z - a;
                    if (c == 64)
                        flush();
                }
                a = z;
            }
        };
        for (auto& r : loose)
            hint_pages(X1 + r.first / 64, ((r.second - 1) / 64 - r.first / 64 + 1) * sizeof(MxCode));
        for (const auto& r : loose) {
            for (const auto& c : N) {
                if (r.first < r.second) {
                    hint(c.g + r.first / (BL * L2));
                    hint(c.g + (r.second - 1) / (BL * L2));
                }
            }
        }
        for (const auto& r : loose)
            for (u64 a = r.first; a < r.second;) {
                const u64 b = std::min(r.second, (a / BL + 1) * BL);
                bool possible = false;
                for (const auto& x : N) {
                    if (x.at(a / BL) > t.lo) {
                        possible = true;
                        break;
                    }
                }
                if (possible)
                    open(a, b);
                a = b;
            }
        flush();
        v.erase(std::remove_if(v.begin(), v.end(), [&](const It& x) { return x.first <= t.lo; }), v.end());
        const auto less = [](const It& a, const It& b) {
            return a.first < b.first;
        };
        std::make_heap(v.begin(), v.end(), less);
        bool all = true;
        for (u32 i = 0; !v.empty() && v.front().first > t.lo; i++) {
            if (i % 8 == 7 && now() > end) {
                upto = std::min<u64>(upto, v.front().first);
                all = false;
                break;
            }
            u64 a[8];
            int na = 0;
            do {  // on a disk several blocks at a time
                hint(X1 + (a[na++] = v.front().second * BL) / 64);
                std::pop_heap(v.begin(), v.end(), less);
                v.pop_back();
            } while (g_on_disk && na < 8 && !v.empty() && v.front().first > t.lo);
            for (int j = 0; j < na; j++)
                open(a[j], a[j] + BL);
            flush();
        }
        t.trim();
        for (u32 d : t.v)
            if (all || d >= upto)
                out.push_back(d);
        if (all)
            upto = f.d0;
        return all || out.size() >= k;
    }
};
struct Scan {
    typedef Gate::Map Map;
    static constexpr int B = 32;
    struct Set {
        const Marks* m;
        bool out;
    };  // events that must, or must not, be in it
    struct Slot {
        u64 z, a, e;
        const u64* st;
        bool live, full, one;
        Map m, lim;
        u32 groups;
    };  // a zone: its events [a, e), the parts that start one; full: no event left out yet; one: every event is one
        // part; m: the first parts of the events left, lim: all their parts, groups of 256 parts with one
    struct Line {
        std::vector<Map> m;
        std::vector<u8> seen;
        std::vector<u16> gr;
    };  // of a string: its parts per slot
    const Grams& G;
    const Filt& f;
    const bool fields, any, early;
    std::vector<Set> sets;
    std::vector<char> have, haven;
    int most;
    struct Mem {
        Slot s[B];
        std::pair<const u8*, u32> at[B];
        Map acc[B];
        std::vector<Line> all, none;
    };
    Mem* w = nullptr;
    static Mem& mem() {
        static thread_local std::unique_ptr<Mem> m(new Mem);
        return *m;
    }  // of a thread, kept: new memory costs more than the work
    void begin(const Gate& g) {
        w = &mem();
        size_t j = 0;
        for (auto& c : g.all)
            j += c.v.size();
        if (w->all.size() < j)
            w->all.resize(j);
        if (w->none.size() < g.none.size())
            w->none.resize(g.none.size());
        for (int o = 0; o < 2; o++) {
            auto& v = o ? w->none : w->all;
            for (size_t i = 0; i < (o ? g.none.size() : j); i++)
                if ((int)v[i].m.size() < most) {
                    v[i].m.resize(most);
                    v[i].seen.resize(most);
                    v[i].gr.resize(most);
                }
        }
    }
    // have, haven: clauses and strings that must not occur whose events are among the sets
    Scan(const Gate& g, const Filt& f, bool fields, std::vector<Set> sets = {}, std::vector<char> have = {},
         std::vector<char> haven = {})
        : G(*g.G), f(f), fields(fields), any(f.k == Filt::ALL && !f.dead && sets.empty()),
          early(f.est < 0.05 || std::any_of(
                                    sets.begin(), sets.end(), [](const Set& s) { return !s.out; })),
          sets(std::move(sets)), have(std::move(have)), haven(std::move(haven)) {
        size_t j = 0;
        for (auto& c : g.all)
            j += c.v.size();
        const size_t k = j + g.none.size();
        most = k <= 8 ? B : k <= 32 ? 8 : k <= 128 ? 4 : 1;
    }
    static u32 count(const u64* m) {
        u64 c = 0;
        for (u32 i = 0; i < GW; i++)
            c += __builtin_popcountll(m[i]);
        return (u32)c;
    }
    static u32 rank(const u64* st, u32 u) {
        u64 c = 0;
        const u32 w = u >> 6;
        for (u32 i = 0; i < w; i++)
            c += __builtin_popcountll(st[i]);
        return (u32)c + __builtin_popcountll(st[w] & ((1ULL << (u & 63)) - 1));
    }  // events of the zone before the one that starts at part u
    static u32 groups(const u64* m) {
        u32 r = 0;
        for (int g = 0; g < 16; g++)
            r |= (u32)((m[4 * g] | m[4 * g + 1] | m[4 * g + 2] | m[4 * g + 3]) != 0) << g;
        return r;
    }
    // keeps in m only the parts in a container. gr: groups of m that are not empty, before and after
    static u32 cut(const u8* p, u32 b, u64* m, u32 gr) {
        u32 r = 0;
        const auto keep = [&](int g, __m256i t) {
            const __m256i x = _mm256_and_si256(t, _mm256_loadu_si256((const __m256i*)(m + 4 * g)));
            _mm256_storeu_si256((__m256i*)(m + 4 * g), x);
            r |= (u32)!_mm256_testz_si256(x, x) << g;
        };
        if (Grams::form(b) == Grams::ALL) {
            for (; gr; gr &= gr - 1) {
                const int g = __builtin_ctz(gr);
                keep(g, _mm256_loadu_si256((const __m256i*)(p + 32 * g)));
            }
            return r;
        }
        u64 t[GW];
        if (Grams::form(b) != Grams::FEW)
            Grams::spread(p, b, [&](u32 i, __m512i x) { _mm512_storeu_si512(t + 8 * i, x); });
        else {
            for (u32 x = gr; x; x &= x - 1) {
                const int g = __builtin_ctz(x);
                _mm256_storeu_si256((__m256i*)(t + 4 * g), _mm256_setzero_si256());
            }
            alignas(32) u16 v[16];
            __m256i x;
            const u32 n = Grams::few(p, b, x);
            _mm256_store_si256((__m256i*)v, x);
            for (u32 i = 0; i < n; i++)
                if (gr >> (v[i] >> 8) & 1)
                    t[v[i] >> 6] |= 1ULL << (v[i] & 63);
        }
        for (; gr; gr &= gr - 1) {
            const int g = __builtin_ctz(gr);
            keep(g, _mm256_loadu_si256((const __m256i*)(t + 4 * g)));
        }
        return r;
    }
    void to_parts(Gate& g, Slot& x) const {  // lim, from m
        if (x.full)
            x.lim.fill(~0ULL);
        else if (x.one)
            x.lim = x.m;
        else if (count(x.m.data()) > 48) {
            g.st = x.st;
            g.to_parts(x.m.data(), x.lim.data());
        } else {
            x.lim.fill(0);
            for (u32 w = 0; w < GW; w++)
                for (u64 b = x.m[w]; b; b &= b - 1) {
                    const u32 u = 64 * w + __builtin_ctzll(b);
                    u32 v = w;
                    u64 y = x.st[w] & (b & -b ? ~((b & -b) | ((b & -b) - 1)) : 0);
                    while (!y && ++v < GW)
                        y = x.st[v];
                    const u32 e = y ? 64 * v + __builtin_ctzll(y) : GZ;
                    for (u32 q = u; q < e; q = (q | 63) + 1) {
                        const u32 r = std::min(e, (q | 63) + 1);
                        x.lim[q >> 6] |= (~0ULL >> (64 - (r - q))) << (q & 63);
                    }
                }
        }
        x.groups = x.full ? 0xFFFF : groups(x.lim.data());
    }
    void to_events(Gate& g, Slot& x, const Map& p) const {  // m, from parts
        x.full = false;
        if (x.one)
            x.m = p;
        else if (count(p.data()) > 64) {
            g.st = x.st;
            g.to_events(p.data(), x.m.data());
        } else {
            x.m.fill(0);
            for (u32 w = 0; w < GW; w++)
                for (u64 b = p[w]; b; b &= b - 1) {
                    int v = (int)w;
                    u64 y = x.st[w] & ((b & -b) | ((b & -b) - 1));
                    while (!y)
                        y = x.st[--v];
                    x.m[v] |= 1ULL << (63 - __builtin_clzll(y));
                }
        }
    }
    // the parts among lim that hold all keys of x, for every live slot
    void keys(Gate::Str& x, Line& l, int k) {
        auto& s = w->s;
        auto& at = w->at;
        int left = 0;
        bool first = true;
        for (int i = 0; i < k; i++) {
            l.seen[i] = s[i].live;
            if (s[i].live) {
                if (G.alias) {
                    l.m[i].fill(~0ULL);
                    l.gr[i] = 0xFFFF;
                } else {
                    l.m[i] = s[i].lim;
                    l.gr[i] = (u16)s[i].groups;
                }
                left++;
            }
        }
        if (g_on_disk)
            for (auto& c : x.c)
                for (int i = 0; i < k; i++)
                    if (l.seen[i])
                        G.ask(c, s[i].z);
        if (g_on_disk)
            for (auto& c : x.c)
                for (int i = 0; i < k; i++)
                    if (l.seen[i])
                        Grams::ask_data(c, s[i].z);
        for (auto& c : x.c) {
            if (!left)
                break;
            for (int i = 0; i < k; i++)
                if (l.seen[i]) {
                    u32 b;
                    const u8* p = Grams::at(c, s[i].z, b);
                    at[i] = {p, b};
                    for (u32 o = 0; o < Grams::size(b); o += 64)
                        hint(p + o);
                    if (b)
                        hint(p + Grams::size(b) - 1);
                }
            for (int i = 0; i < k; i++)
                if (l.seen[i]) {
                    const u8* p = at[i].first;
                    const u32 b = at[i].second;
                    u32 r = 0;
                    if (b) {
                        if (first && s[i].full && Grams::form(b) != Grams::ALL) {
                            l.m[i].fill(0);
                            Grams::set(p, b, l.m[i].data());
                            r = groups(l.m[i].data());
                        } else
                            r = cut(p, b, l.m[i].data(), l.gr[i]);
                    }
                    l.gr[i] = (u16)r;
                    if (!r)
                        l.seen[i] = 0, left--;
                }
            first = false;
        }
        if (G.alias)
            for (int i = 0; i < k; ++i)
                if (l.seen[i]) {
                    const auto phys = l.m[i];
                    l.m[i] = s[i].lim;
                    l.seen[i] = G.logical(s[i].z, phys.data(), l.m[i].data());
                }
    }
    bool may(Gate& g, u64 z, u64 lo) const {  // quickly: can the zone hold an event from lo on?
        const u64 a = std::max<u64>(G.first[z], lo), e = std::min<u64>(G.first[z + 1], f.d1);
        if (e <= a)
            return false;
        for (auto& s : sets)
            if (!s.out && !s.m->may(a, e))
                return false;
        if (fields) {
            bool m = false;
            for (u64 b = a / Cols::Z; b <= (e - 1) / Cols::Z; b++)
                m |= f.zone_may(b);
            if (!m)
                return false;
        }
        for (auto& C : g.all) {
            if (C.v.size() > 1 || (C.id < (int)have.size() && have[C.id]))
                continue;
            if (C.v.empty())
                return false;
            int t = 0;
            for (auto& c : C.v[0].c) {
                if (!c.z || ++t > 3)
                    break;
                u32 b;
                if (!Grams::at(c, z, b))
                    return false;
            }
        }
        return true;
    }
    bool pass(u64 d) const {
        for (auto& s : sets)
            if (s.m->has(d) == s.out)
                return false;
        return f.test(d);
    }
    bool filter(Gate& g, Slot& x, u64 l, u64 h) const {  // takes the events in [l, h) that pass out of m
        if (!x.full && count(x.m.data()) <= 8) {
            u64 any = 0;
            for (u32 w = 0; w < GW; w++)
                for (u64 b = x.m[w]; b; b &= b - 1) {
                    const u64 d = x.a + rank(x.st, 64 * w + __builtin_ctzll(b));
                    if (d >= l && d < h && pass(d))
                        any = 1;
                    else
                        x.m[w] ^= b & -b;
                }
            return any;
        }
        u64 ev[GW + 2] = {};
        if (!f.bits(x.a, (u32)(x.e - x.a), ev))
            return false;
        for (auto& s : sets) {
            const u64 y = s.out ? ~0ULL : 0;
            const u64* b = s.m->w.data() + (x.a >> 6);
            const u32 r = x.a & 63, W = (u32)(x.e - x.a + 63) / 64;
            for (u32 w = 0; w < W; w++)
                ev[w] &= (r ? b[w] >> r | b[w + 1] << (64 - r) : b[w]) ^ y;
        }
        for (u32 w = 0; w < GW; w++) {
            const u64 d = x.a + 64 * w;
            if (d >= h || d + 64 <= l) {
                ev[w] = 0;
                continue;
            }
            if (d < l)
                ev[w] &= ~0ULL << (l - d);
            if (d + 64 > h)
                ev[w] &= ~0ULL >> (d + 64 - h);
        }
        u64 any = 0;
        if (!x.full && count(x.m.data()) <= 24) {
            for (u32 w = 0; w < GW; w++)
                for (u64 b = x.m[w]; b; b &= b - 1) {
                    const u32 r = rank(x.st, 64 * w + __builtin_ctzll(b));
                    if (ev[r >> 6] >> (r & 63) & 1)
                        any = 1;
                    else
                        x.m[w] ^= b & -b;
                }
            return any;
        }
        u32 c = 0;
        const u64* in = x.full ? x.st : x.m.data();
        for (u32 w = 0; w < GW; w++) {
            const u32 q = c >> 6, r = c & 63;
            any |= x.m[w] = in[w] & _pdep_u64(r ? ev[q] >> r | ev[q + 1] << (64 - r) : ev[q], x.st[w]);
            c += __builtin_popcountll(x.st[w]);
        }
        x.full = false;
        return any;
    }
    // k zones in descending order: the events in [lo, hi) left in every slot
    void run(Gate& g, const u64* zs, int k, u64 lo, u64 hi) {
        begin(g);
        auto& s = w->s;
        auto& all = w->all;
        auto& none = w->none;
        auto& acc = w->acc;
        int live = 0;
        u8 late[B];
        const auto drop = [&](Slot& x) {
            x.live = false;
            live--;
        };
        for (int i = 0; i < k; i++)
            for (u32 o = 0; o < GW; o += 8)
                hint(G.starts + zs[i] * GW + o);
        for (int i = 0; i < k; i++) {
            Slot& x = s[i];
            x.z = zs[i];
            x.a = G.first[x.z];
            x.e = G.first[x.z + 1];
            x.st = G.starts + x.z * GW;
            x.live = false;
            const u64 l = std::max({lo, x.a, f.d0}), h = std::min({hi, x.e, f.d1});
            if (h <= l)
                continue;
            x.full = true;
            x.one = x.e - x.a == GZ;
            const bool whole = any && l == x.a && h == x.e;
            late[i] = !whole && !early && !g.all.empty();
            if (!whole && !late[i] && !filter(g, x, l, h))
                continue;
            if (late[i])
                f.fetch(x.a);
            x.live = true;
            live++;
        }
        size_t j = 0;
        for (auto& C : g.all) {
            const size_t j0 = j;
            j += C.v.size();
            if ((C.id < (int)have.size() && have[C.id]) || !live)
                continue;
            for (int i = 0; i < k; i++)
                if (s[i].live)
                    to_parts(g, s[i]);
            for (size_t v = 0; v < C.v.size(); v++) {
                if (v && C.v[v].keys == C.v[v - 1].keys) {
                    all[j0 + v] = all[j0 + v - 1];
                    continue;
                }
                keys(C.v[v], all[j0 + v], k);
            }
            for (int i = 0; i < k; i++)
                if (s[i].live) {
                    Slot& x = s[i];
                    const Map* p = nullptr;
                    int c = 0;
                    for (size_t v = 0; v < C.v.size(); v++) {
                        const Line& l = all[j0 + v];
                        if (!l.seen[i])
                            continue;
                        if (!c++)
                            p = &l.m[i];
                        else {
                            if (c == 2) {
                                acc[i] = *p;
                                p = &acc[i];
                            }
                            for (u32 w = 0; w < GW; w++)
                                acc[i][w] |= l.m[i][w];
                        }
                    }
                    if (!c) {
                        drop(x);
                        continue;
                    }
                    to_events(g, x, *p);
                    if (late[i]) {
                        late[i] = 0;
                        if (!filter(g, x, std::max({lo, x.a, f.d0}), std::min({hi, x.e, f.d1})))
                            drop(x);
                    }
                }
        }
        for (int i = 0; i < k; i++)
            if (s[i].live) {
                Slot& x = s[i];
                if (late[i] && !filter(g, x, std::max({lo, x.a, f.d0}), std::min({hi, x.e, f.d1}))) {
                    drop(x);
                    continue;
                }
                if (x.full)
                    memcpy(x.m.data(), x.st, sizeof(Map));
                x.full = false;
            }
        for (size_t v = 0; v < g.none.size(); v++) {
            auto& x = g.none[v];
            Line& l = none[v];
            if (x.rare == ~0ULL)
                continue;
            if (!x.rare || !live || (v < haven.size() && haven[v])) {
                std::fill(l.seen.begin(), l.seen.end(), 0);
                continue;
            }
            for (int i = 0; i < k; i++)
                if (s[i].live)
                    to_parts(g, s[i]);
            keys(x, l, k);
            if (x.exact)
                for (int i = 0; i < k; i++)
                    if (s[i].live && l.seen[i]) {
                        Map e;
                        g.st = s[i].st;
                        g.to_events(l.m[i].data(), e.data());
                        u64 any = 0;
                        for (u32 w = 0; w < GW; w++)
                            any |= s[i].m[w] &= ~e[w];
                        if (!any)
                            drop(s[i]);
                    }
        }
    }
    // the events left in slot i, newest first; the gate is set to its zone
    void out(Gate& g, int i, std::vector<Cand>& v) {
        v.clear();
        const Slot& x = w->s[i];
        if (!x.live)
            return;
        const auto &all = w->all, &none = w->none;
        g.st = x.st;
        size_t j = 0;
        const auto put = [&](Gate::Str& y, const Line& l) {
            y.seen = l.seen[i];
            if (y.seen)
                y.m = l.m[i];
        };
        for (auto& C : g.all)
            for (auto& y : C.v)
                put(y, all[j++]);
        for (j = 0; j < g.none.size(); j++)
            put(g.none[j], none[j]);
        for (int w = GW - 1; w >= 0; w--)
            for (u64 b = x.m[w]; b;) {
                const int q = 63 - __builtin_clzll(b);
                b ^= 1ULL << q;
                const u32 u = 64 * w + q;
                v.push_back({x.a + rank(x.st, u), u});
            }
    }
};
}  // namespace ilogs_search
