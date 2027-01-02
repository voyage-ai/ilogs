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
    const u64 n, N, nz, nb;    // rows, events, zones of 4096 events, blocks of zones
    std::vector<SetString> v;  // the strings
    size_t m = 0;
    Nesting nesting;
    std::vector<RawSet> raw;  // the events of every string, from the pass over the rows
    std::vector<int> to;      // the first string with the same events (itself if none before)
    std::vector<int> ord;     // the strings that stand for a set, most events first
    std::vector<u32> num;     // string -> its place in ord
    std::vector<int> ref;     // the string whose set its set is stored against, or -1
    std::vector<int> deep;    // steps from its set to one stored on its own

    SetBuilder(const Shard& s, int threads) : s(s), threads(threads), n(s.h.n), N(s.h.ndocs), nz((N + 4095) / 4096),
          nb((nz + Block::SOME - 1) / Block::SOME) {}

    // strings with the same events share a set; the sets are numbered with the most events first
    void number_sets() {
        to.resize(m);
        std::vector<std::pair<u64, int>> k(m);
        for (size_t i = 0; i < m; i++)
            k[i] = {raw[i]->hash, (int)i};
        std::sort(k.begin(), k.end());
        std::vector<u8> same(m, 0);  // the same events as the string before it in k
#pragma omp parallel for schedule(dynamic, 64)
        for (size_t i = 1; i < m; i++) {
            const Raw &x = *raw[k[i - 1].second], &y = *raw[k[i].second];
            same[i] = k[i].first == k[i - 1].first &&
                      (&x == &y || !memcmp(x.b, y.b, nb * 8));
        }
        for (size_t i = 0; i < m; i++)
            to[k[i].second] = same[i] ? to[k[i - 1].second] : k[i].second;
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
        const auto all = [](int x) {
            return _mm512_set1_epi16((short)x);
        };
        auto acc = _mm512_setzero_si512();
        for (u64 q = 0; q < nb; q++) {
            const Block *const x = raw[i]->b[q], *const y = raw[t]->b[q];
            if (!x || x == y)  // no byte
                continue;
            const __m512i c = _mm512_loadu_si512(x->c), P = y ? _mm512_loadu_si512(y->c) : _mm512_setzero_si512();
            const __m256i none = _mm256_setzero_si256();
            const __m512i r = _mm512_inserti64x4(_mm512_castsi256_si512(Sets::sizes(_mm512_castsi512_si256(c), none)),
                                                 Sets::sizes(_mm512_extracti64x4_epi64(c, 1), none), 1);
            // as the places that go (3 bytes for two), and with a bit per event of the other
            const __m512i go = _mm512_sub_epi16(P, c), go3 = _mm512_add_epi16(go, _mm512_slli_epi16(go, 1)),
                          l = _mm512_srli_epi16(_mm512_add_epi16(go3, all(1)), 1),
                          bits = _mm512_srli_epi16(_mm512_add_epi16(P, all(7)), 3);
            const __m512i e = _mm512_maskz_min_epu16(_mm512_test_epi16_mask(c, c), r, _mm512_min_epu16(l, bits));
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(e, all(1)));
        }
        return (double)(u32)_mm512_reduce_add_epi32(acc);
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
        // References change the representation, never the event set. Bound work
        // even if many neighboring nodes point to the same candidate lists.
        constexpr size_t stop = 96;
        for (size_t k = 0; k < q.size() && k < stop && o.size() < most; k++)
            for (int y : {up[q[k]], suf[q[k]]})
                if (y >= 0 && seen[y] != i) {
                    seen[y] = i;
                    q.push_back(y);
                    if (const int t = to[y];
                        t != i && ok(t) && raw[t]->docs > raw[i]->docs && std::find(o.begin(), o.end(), t) == o.end())
                        o.push_back(t);
                }
    }

    // A stored set may refer only to a superset, and the height of a
    // chain is at most DEPTH. Greedy selection uses cheap parents until
    // the budget is gone, leaving many children with expensive choices.
    // Assign a level to each set and only allow edges to lower levels.
    // For fixed levels the cheapest edges can be chosen independently.
    // Moving one level changes only the set's own edges and the edges
    // of its possible users. Price these from the two cheapest choices.
    void choose_references() {
        static_assert(Sets::DEPTH == 3);
        constexpr u32 NONE = UINT32_MAX, MAX = 28;
        struct Edge {
            u32 set, bytes;
        };
        struct Node {
            u32 own, n = 0, level = 0;
            Edge e[MAX + 1];  // nearest_sets may finish with two candidates
        };
        struct Choice {
            u32 target, bytes, next;
        };
        const u32 k = (u32)ord.size();
        std::vector<Node> nodes(k);
#pragma omp parallel
        {
            std::vector<int> seen(m, -1), q, candidates;
#pragma omp for schedule(dynamic, 64)
            for (u32 j = 0; j < k; j++) {
                const int i = ord[j];
                auto& x = nodes[j];
                x.own = (u32)raw[i]->size;
                nearest_sets(i, MAX, [](int) { return true; }, seen, q, candidates);
                for (int t : candidates) {
                    const u32 b = (u32)bytes_against(i, t);
                    if (b < x.own)
                        x.e[x.n++] = {num[t], b};
                }
            }
        }
        // Start at the existing greedy depth. A reference to a larger
        // set always points backwards in this order.
        std::vector<u64> begin(k + 1, 0);
        for (u32 j = 0; j < k; j++) {
            auto& x = nodes[j];
            u64 initial = 10ULL * x.own;
            for (u32 r = 0; r < x.n; r++) {
                const auto a = x.e[r];
                if (a.set >= j)
                    throw std::runtime_error("non-decreasing set reference");
                begin[a.set + 1]++;
                const u32 d = nodes[a.set].level;
                const u64 cost = (u64)a.bytes * (17 + 6 * d);
                if (d < Sets::DEPTH && cost < initial) {
                    initial = cost;
                    x.level = d + 1;
                }
            }
        }
        for (u32 j = 0; j < k; j++)
            begin[j + 1] += begin[j];
        std::vector<Edge> users(begin[k]);
        std::vector<u64> cursor = begin;
        std::vector<Choice> best(k);
        const auto refresh = [&](u32 j) {
            const auto& x = nodes[j];
            Choice b{NONE, x.own, x.own};
            for (u32 r = 0; r < x.n; r++) {
                const auto a = x.e[r];
                if (nodes[a.set].level >= x.level)
                    continue;
                if (a.bytes < b.bytes)
                    b = {a.set, a.bytes, b.bytes};
                else
                    b.next = std::min(b.next, a.bytes);
            }
            best[j] = b;
        };
        for (u32 j = 0; j < k; j++) {
            const auto& x = nodes[j];
            for (u32 r = 0; r < x.n; r++) {
                const auto a = x.e[r];
                users[cursor[a.set]++] = {j, a.bytes};
            }
            refresh(j);
        }
        // Charge a fraction of standalone bytes for extra decoding work.
        // First visit smaller sets, then propagate improvements back down.
        constexpr int price[4] = {0, 8, 11, 13};
        for (int pass = 0; pass < 2; pass++)
            for (u32 i = 0; i < k; i++) {
                const u32 j = pass ? i : k - 1 - i;
                auto& x = nodes[j];
                u32 own[4] = {x.own, x.own, x.own, x.own};
                for (u32 r = 0; r < x.n; r++) {
                    const auto a = x.e[r];
                    const u32 d = nodes[a.set].level + 1;
                    if (d <= Sets::DEPTH)
                        own[d] = std::min(own[d], a.bytes);
                }
                int64_t cost[4];
                for (u32 d = 0; d <= Sets::DEPTH; d++) {
                    if (d)
                        own[d] = std::min(own[d], own[d - 1]);
                    cost[d] = 100LL * own[d] + (int64_t)price[d] * x.own;
                }
                for (u64 t = begin[j]; t < begin[j + 1]; t++) {
                    const auto u = users[t];
                    const Choice b = best[u.set];
                    const u32 alternative = b.target == j ? b.next : b.bytes;
                    if (u.bytes < alternative)
                        for (u32 d = 0; d < nodes[u.set].level; d++)
                            cost[d] -= 100LL * (alternative - u.bytes);
                }
                const u32 before = x.level;
                x.level = (u32)(std::min_element(cost, cost + 4) - cost);
                if (x.level == before)
                    continue;
                refresh(j);
                for (u64 t = begin[j]; t < begin[j + 1]; t++) {
                    const u32 y = users[t].set;
                    if ((x.level < nodes[y].level) != (before < nodes[y].level))
                        refresh(y);
                }
            }
        ref.assign(m, -1);
        deep.assign(m, 0);
        for (u32 j = 0; j < k; j++)
            if (const u32 t = best[j].target; t != NONE) {
                const int i = ord[j];
                ref[i] = ord[t];
                deep[i] = deep[ref[i]] + 1;
                if (deep[i] > (int)nodes[j].level)
                    throw std::runtime_error("too many set references");
            }
    }

    // the numbers of the zones of entry q of set i, from zone q * PER on
    __m256i counts(int i, u64 q) const {
        static_assert(Sets::PER <= 16 && Block::SOME % Sets::PER == 0);
        const Block* const x = raw[i]->b[q * Sets::PER / Block::SOME];
        return x ? _mm256_maskz_loadu_epi16((1u << Sets::PER) - 1, x->c + q * Sets::PER % Block::SOME)
                 : _mm256_setzero_si256();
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

    // the zones of entry q of set i have events
    bool any(int i, u64 q) const {
        const auto active = counts(i, q);
        return _mm256_test_epi16_mask(active, active);
    }

    // the set of string i as it is stored: its bytes to b, its directory to d (empty); every zone in its smallest form.
    // Returns the number of faults.
    struct Blocks {
        struct Slot {
            u32 at;
            uint16_t bytes, batch;
        };
        std::vector<Slot> slots;
        uint16_t batch = 0;
        void start() {
            if (!++batch) {
                slots.clear();
                ++batch;
            }
        }
        void offer(std::vector<u8>& b, u32 len, uint16_t& code) {
            if (len < 12 || b.size() > UINT32_MAX)
                return;
            const u32 at = (u32)b.size() - len;
            if (slots.empty())
                slots.resize(1 << 18);
            u64 a, z;
            memcpy(&a, &b[at], 8);
            memcpy(&z, &b[at + len - 8], 8);
            const u64 h = _mm_crc32_u64(_mm_crc32_u64(len, a), z);
            Slot& s = slots[h & (slots.size() - 1)];
            if (s.batch == batch && s.bytes == len && !memcmp(&b[s.at], &b[at], len)) {
                const u32 back = at - s.at;
                memcpy(&b[at], &back, 4);
                code |= 32768;
                b.resize(at + 4);
            } else {
                s = {at, (uint16_t)len, batch};
            }
        }
    };
    u64 encode(int i, std::vector<u8>& b, u8* d, Blocks& blocks) const {
        StSome* const some = (StSome*)d;
        StDir *g = nullptr, *next = (StDir*)(d + Sets::some_bytes(nz));
        const int r = ref[i];
        const Raw &x = *raw[i], *y = r < 0 ? nullptr : raw[r].get();
        const size_t b0 = b.size();
        const u8 *ax = nullptr, *ay = nullptr;  // where the next zones of both are
        const Block *bx = nullptr, *by = nullptr;
        u64 mx[64], my[64], bad = 0;
        for (u64 z = 0; z < nz; z++) {
            if (z % Block::SOME == 0) {
                bx = x.b[z / Block::SOME];
                by = y ? y->b[z / Block::SOME] : nullptr;
                ax = bx ? bx->d : nullptr;
                ay = by ? by->d : nullptr;
            }
            if (const u64 q = z / Sets::PER; z % Sets::PER == 0) {
                if (q % 64 == 0)
                    some[q / 64].at = (u32)(next - (StDir*)(d + Sets::some_bytes(nz)));
                if (any(i, q)) {
                    some[q / 64].has |= 1ULL << (q % 64);
                    g = next++;
                    g->at = (u32)(b.size() - b0);
                } else if (z + Sets::PER < nz) {
                    // Empty directory line. Account for the parent with one vector.
                    if (by) {
                        const auto v = counts(r, q);
                        if (_mm256_test_epi16_mask(v, v)) {
                            const auto bytes = Sets::sizes(v, _mm256_setzero_si256());
                            const auto pairs = _mm256_madd_epi16(bytes, _mm256_set1_epi16(1));
                            ay += _mm512_reduce_add_epi32(_mm512_zextsi256_si512(pairs));
                        }
                    }
                    z += Sets::PER - 1;
                    continue;
                }
            }
            const u32 all = events_of(z, N), c = bx ? bx->c[z % Block::SOME] : 0,
                      P = by ? by->c[z % Block::SOME] : 0;
            const u32 lx = Sets::raw_bytes(c, all), ly = Sets::raw_bytes(P, all);
            const u8 *const px = ax, *const py = ay;
            ax += lx;
            ay += ly;
            if (!c)
                continue;
            if (P == c) {  // the same events, and so the same bytes
                bad += px != py && memcmp(px, py, lx) != 0;
                g->e[z % Sets::PER] = (uint16_t)(c | Sets::SAME << 13);
                continue;
            }
            u32 kind = Sets::RAW, size = lx;
            if (y)
                for (u32 q : {Sets::LESS, Sets::BITS})
                    if (const u32 l = Sets::bytes(c | q << 13, P, all); l < size) {
                        size = l;
                        kind = q;
                    }
            g->e[z % Sets::PER] = (uint16_t)(c | kind << 13);
            if (kind == Sets::RAW) {
                b.insert(b.end(), px, px + lx);
                continue;
            }
            // blocks have 64 bytes of extra space, more than the largest speculative load here
            Sets::raw(px, c, all, mx);
            Sets::raw(py, P, all, my);
            const size_t before = b.size();
            bad += put_zone(kind, size, mx, my, all, b);
            if (b.size() == before + size)
                blocks.offer(b, size, g->e[z % Sets::PER]);
        }
        if ((b.size() - b0) >> 32)
            bad++;
        return bad;
    }

    // The number of entries, their masks and the count widths are
    // known before encoding the residuals.
    void layout(int i, StSet& s) const {
        u64 len = Sets::mask_bytes(nz);
        for (u64 z = 0; z < nz; z += Sets::PER) {
            const auto v = counts(i, z / Sets::PER);
            const u32 n = __builtin_popcount(_mm256_test_epi16_mask(v, v));
            const bool tiny = !_mm256_cmpgt_epu16_mask(v, _mm256_set1_epi16(31));
            s.ndir += n != 0;
            len += n ? 4 + n * (tiny ? 1 : 2) : 0;
        }
        if (len <= UINT32_MAX && Sets::dir_bytes(s.ndir, (u32)len) <= 24ULL * s.ndir)
            s.pad = (u32)len;
    }
    u64 pack_directory(const u8* src, u8* dest, const StSet& s) const {
        const u64 bytes = Sets::mask_bytes(nz);
        const StSome* some = (const StSome*)src;
        const StDir* in = (const StDir*)(src + Sets::some_bytes(nz));
        u64* bitmap = (u64*)dest;
        for (u64 i = 0; i < bytes / 8; i++)
            bitmap[i] = some[i].has;
        auto* line = (u16*)(dest + bytes);
        u8* o = dest + bytes + 4ULL * s.ndir;
        u32 prev = 0;
        for (u32 i = 0; i < s.ndir; i++) {
            const auto v = _mm256_maskz_loadu_epi16((1u << Sets::PER) - 1, in[i].e);
            const auto count = _mm256_and_si256(v, _mm256_set1_epi16(8191));
            const u16 mask = _mm256_test_epi16_mask(v, v);
            const u32 n = __builtin_popcount(mask);
            const bool tiny = !_mm256_cmpgt_epu16_mask(count, _mm256_set1_epi16(31));
            if (!mask || in[i].at - prev > 512 * Sets::PER)
                return 1;
            *line++ = mask | (tiny ? 16384 : 0);
            *line++ = (u16)(in[i].at - prev);
            prev = in[i].at;
            if (tiny) {
                const auto cell = _mm256_or_si256(count, _mm256_srli_epi16(v, 8));
                _mm_mask_compressstoreu_epi8(o, mask, _mm256_cvtepi16_epi8(cell));
                o += n;
            } else {
                _mm256_mask_compressstoreu_epi16(o, mask, v);
                o += 2 * n;
            }
        }
        return o != dest + s.pad;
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
        std::vector<StTop> top(m);
        std::vector<StSet> st(K, StSet{});
#pragma omp parallel for schedule(dynamic, 64)
        for (size_t j = 0; j < K; j++)
            layout(ord[j], st[j]);
        u64 dirs = 0;
        for (auto& x : st) {
            x.dir = dirs;
            dirs += (x.pad ? 0 : Sets::some_bytes(nz)) + Sets::dir_bytes(x.ndir, x.pad);
        }
        h.at_data = line(h.at_dir + dirs);
        for (size_t i = 0; i < m; i++)
            top[i] = {v[i].lo, v[i].hi, num[to[i]], raw[i]->docs};
        u64 e = 0, bad = 0;
        constexpr size_t SOME = 64;  // sets that are encoded and written together
        // A bounded ring lets workers advance past large batches. The
        // writer keeps offsets, record order and reuse groups identical.
        struct Batch {
            sem_t ready;
            std::vector<u8> data, directory;
            Batch() {
                if (sem_init(&ready, 0, 0))
                    throw std::runtime_error("set batch setup");
            }
            ~Batch() { sem_destroy(&ready); }
        };
        const size_t batches = (K + SOME - 1) / SOME;
        const size_t window = std::max(threads, std::min(2 * threads, 64));
        const size_t slots = std::max<size_t>(1, std::min(batches, window));
        std::vector<Batch> ring(slots);
        sem_t room;
        if (sem_init(&room, 0, slots))
            throw std::runtime_error("set batches");
        const auto wait = [](sem_t& x) {
            while (sem_wait(&x))
                if (errno != EINTR)
                    throw std::runtime_error("waiting for set batch");
        };
        auto writer = std::async(std::launch::async, [&] {
            for (size_t k = 0; k < batches; k++) {
                auto& job = ring[k % slots];
                wait(job.ready);
                const size_t a = k * SOME;
                for (size_t j = a; j < std::min(K, a + SOME); j++)
                    st[j].at += e;
                to_file.put(job.directory.data(), job.directory.size(), h.at_dir + st[a].dir);
                to_file.put(job.data.data(), job.data.size(), h.at_data + e);
                e += job.data.size();
                sem_post(&room);
            }
        });
        std::atomic<size_t> next{0};
#pragma omp parallel reduction(+ : bad) num_threads(std::max(1, threads - 1))
        {
            std::vector<u8> temp;
            Blocks blocks;
            for (;;) {
                // Reserve before assigning the next index. Thus the writer
                // can always drain the oldest job, even with a full ring.
                wait(room);
                const size_t k = next.fetch_add(1, std::memory_order_relaxed);
                if (k >= batches) {
                    sem_post(&room);
                    break;
                }
                auto& job = ring[k % slots];
                auto& o = job.data;
                auto& dr = job.directory;
                const size_t a = k * SOME;
                const size_t b = std::min(K, a + SOME);
                o.clear();
                blocks.start();
                const u64 d0 = st[a].dir;
                dr.assign((b < K ? st[b].dir : dirs) - d0, 0);
                for (size_t j = a; j < b; j++) {
                    const int i = ord[j];
                    st[j].at = o.size();
                    st[j].ref = ref[i] < 0 ? Sets::NOREF : num[ref[i]];
                    st[j].docs = raw[i]->docs;
                    u8* dest = &dr[st[j].dir - d0];
                    if (st[j].pad) {
                        temp.assign(Sets::some_bytes(nz) + st[j].ndir * sizeof(StDir), 0);
                        bad += encode(i, o, temp.data(), blocks);
                        bad += pack_directory(temp.data(), dest, st[j]);
                    } else
                        bad += encode(i, o, dest, blocks);
                }
                sem_post(&job.ready);
            }
        }
        writer.get();
        sem_destroy(&room);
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
