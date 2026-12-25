// Events per node of the heavy-string tree (ilogs_heavy ... write; ev.bin): distinct documents, distinct groups (the
// "session" field of the metadata) and the newest 10 documents of the rows of every node. N: nodes sorted by first row,
// parents before children; par: parent (~0: none).
#pragma once
#include "builders.hpp"
#include <mutex>
#include <parallel/algorithm>
namespace ilogs_search {
// document of every row, by LF walks between the sampled positions (all of them, so every row is visited once)
static std::vector<uint32_t> row_docs(const Shard& s, int T) {
    const u64 n = s.h.n, U = s.h.s, unit = s.h.samp_unit;
    if (s.h.samp_mode != 1)
        throw std::runtime_error("events: needs text-order samples");
    std::vector<uint32_t> da(n);
    std::vector<u64> isa((n - 1) / U + 1);
#pragma omp parallel for schedule(static) num_threads(T)
    for (u64 b = 0; b < (n >> 8) + 1; b++)
        for (u64 r = b << 8; r < std::min(n, (b + 1) << 8); r++) {
            u64 sl;
            if (s.sampled(r, sl))
                isa[get_sample(s.samp.p + sl * s.h.sb, s.h.sb) * unit / U] = r;
        }
    const int G = 48;
    // walk from row r of position p down to position stop (inclusive)
#pragma omp parallel for schedule(dynamic, 64) num_threads(T)
    for (u64 c = 0; c < (isa.size() + G - 1) / G; c++) {
        u64 row[G], pos[G], stop[G];
        uint32_t doc[G];
        int k = 0;
        for (u64 j = c * G; j < std::min<u64>(isa.size(), (c + 1) * G); j++) {
            row[k] = isa[j];
            pos[k] = j * U;
            stop[k] = j ? (j - 1) * U + 1 : 0;
            doc[k] = (uint32_t)s.doc_of(pos[k]);
            k++;
        }
        for (int i = 0; i < k; i++)
            da[row[i]] = doc[i];
        for (u64 step = 1; step < U; step++) {
            u8 ch[G];
            bool on[G];
            for (int i = 0; i < k; i++) {
                on[i] = pos[i] > stop[i];
                if (on[i] && s.h.arity == 1)
                    __builtin_prefetch(s.bwt.pointers + (row[i] >> s.bwt.block_shift));
            }
            if (s.h.arity == 1) {
                for (int i = 0; i < k; i++)
                    if (on[i])
                        s.bwt.fetch_block(row[i]);
                for (int i = 0; i < k; i++)
                    if (on[i]) {
                        ch[i] = s.bwt.sym(row[i]);
                        __builtin_prefetch(s.bwt.supers + (row[i] / RSB) * 256 + ch[i]);
                    }
                for (int i = 0; i < k; i++)
                    if (on[i]) {
                        row[i] = s.h.C[ch[i]] + s.bwt.rank(ch[i], row[i]);
                        __builtin_prefetch(&da[row[i]], 1);
                    }
            } else
                for (int i = 0; i < k; i++)
                    if (on[i])
                        row[i] = s.lf(row[i]);
            for (int i = 0; i < k; i++)
                if (on[i]) {
                    pos[i]--;
                    while (pos[i] < s.doc_start[doc[i]])
                        doc[i]--;
                    da[row[i]] = doc[i];
                }
        }
    }
    {  // positions after the last sample: from the terminator (the only 0xFA) back
        const u64 last = (isa.size() - 1) * U;
        u64 r = s.h.C[0xFA], p = n - 1;
        if (s.h.C[0xFB] - s.h.C[0xFA] != 1)
            throw std::runtime_error("events: terminator is not unique");
        while (p > last) {
            da[r] = (uint32_t)s.doc_of(std::min(p, n - 2));
            r = s.lf(r);
            p--;
        }
    }
    return da;
}
// group number of every document: equal values of "session": "..." in the metadata line get one number
static std::vector<uint32_t> doc_groups(const Shard& s, int T, const std::string& key, u64& ng) {
    const u64 nd = s.h.ndocs;
    std::vector<u64> h(nd);
    const std::string k = "\"" + key + "\"";
#pragma omp parallel for schedule(static) num_threads(T)
    for (u64 d = 0; d < nd; d++) {
        std::string m;
        s.meta.copy(s.meta_start[d], s.meta_start[d + 1] - s.meta_start[d], m);
        size_t a = m.find(k);
        u64 v = d | 1ULL << 63;  // without the field: a group of its own
        if (a != std::string::npos && (a = m.find('"', m.find(':', a + k.size()))) != std::string::npos) {
            const size_t e = m.find('"', a + 1);
            v = ht_hash((const u8*)m.data() + a + 1, (uint32_t)(e - a - 1)) >> 1;
        }
        h[d] = v;
    }
    std::vector<u64> u(h);
    __gnu_parallel::sort(u.begin(), u.end());
    u.erase(std::unique(u.begin(), u.end()), u.end());
    ng = u.size();
    std::vector<uint32_t> g(nd);
#pragma omp parallel for schedule(static) num_threads(T)
    for (u64 d = 0; d < nd; d++)
        g[d] = (uint32_t)(std::lower_bound(u.begin(), u.end(), h[d]) - u.begin());
    return g;
}
struct Top {
    uint32_t v[10];
    int n = 0;
    void add(uint32_t x) {
        if (n == 10 && x <= v[9])
            return;
        int i = n;
        while (i > 0 && v[i - 1] < x)
            i--;
        if (i > 0 && v[i - 1] == x)
            return;
        if (n < 10)
            n++;
        for (int j = n - 1; j > i; j--)
            v[j] = v[j - 1];
        v[i] = x;
    }
    void add(const Top& o) {
        for (int i = 0; i < o.n; i++)
            add(o.v[i]);
    }
};

// the documents of the rows: the file left by ilogs_build2 (ILOGS_DA_DIR; removed after use unless ILOGS_DA_KEEP is
// set), else computed from the index
struct RowDocs {
    std::vector<uint32_t> own;
    const uint32_t* p = nullptr;
    u64 n = 0;
    std::string file;
    uint32_t operator[](u64 i) const { return p[i]; }
    RowDocs(const Shard& s, int T) : n(s.h.n) {
        if (const char* dd = getenv("ILOGS_DA_DIR")) {
            file = da_name(dd, s.dir);
            const int fd = open(file.c_str(), O_RDONLY);
            struct stat st;
            if (fd >= 0 && !fstat(fd, &st) && (u64)st.st_size == n * 4) {
                void* m = mmap(nullptr, n * 4, PROT_READ, MAP_SHARED, fd, 0);
                if (m != MAP_FAILED)
                    p = (const uint32_t*)m;
            }
            if (fd >= 0)
                close(fd);
        }
        if (!p) {
            own = row_docs(s, T);
            p = own.data();
            fprintf(stderr, "events: rows to documents computed from the index\n");
        }
    }
    ~RowDocs() {
        if (own.empty() && p) {
            munmap((void*)p, n * 4);
            if (!getenv("ILOGS_DA_KEEP"))
                unlink(file.c_str());
        }
    }
};
// mx.bin from the documents of the rows
template <class DA> static u64 write_newest(const Shard& s, const DA& da, int T) {
    MxHeader h;
    h.n = s.h.n;
    h.n1 = (h.n + 63) / 64;
    h.n2 = (h.n1 + 63) / 64;
    std::vector<uint32_t> x(h.n1 + h.n2, 0);
#pragma omp parallel for schedule(static) num_threads(T)
    for (u64 b = 0; b < h.n1; b++) {
        uint32_t m = 0;
        for (u64 r = b * 64; r < std::min<u64>(h.n, b * 64 + 64); r++)
            m = std::max(m, da[r]);
        x[b] = m;
    }
    for (u64 b = 0; b < h.n1; b++) {
        uint32_t& m = x[h.n1 + b / 64];
        m = std::max(m, x[b]);
    }
    const std::string fn = s.dir + "/mx.bin";
    FILE* f = fopen((fn + ".tmp").c_str(), "wb");
    const bool ok = f && fwrite(&h, sizeof(h), 1, f) == 1 && fwrite(x.data(), 4, x.size(), f) == x.size();
    if (!f || fclose(f) || !ok)
        throw std::runtime_error("write mx.bin failed");
    rename((fn + ".tmp").c_str(), fn.c_str());
    return sizeof(h) + x.size() * 4;
}
template <class Node>
static std::vector<EvRec> node_events(const Shard& s, const std::vector<Node>& N, const std::vector<uint32_t>& par,
                                      int T, const std::string& key) {
    const u64 n = s.h.n, m = N.size();
    const double t0 = now();
    const uint32_t NO = ~0u;
    const RowDocs da(s, T);
    write_newest(s, da, T);
    const double t1 = now();
    u64 ng;
    const std::vector<uint32_t> gr = doc_groups(s, T, key, ng);
    const int C = (int)std::max<u64>(T, (n >> 31) + 1);  // stretches of the rows, below 2^32 rows each
    const auto from = [&](int c) {
        return c == C ? n : n / C * c;
    };
    std::vector<EvRec> rec(m);
    std::vector<uint32_t> dup[2] = {std::vector<uint32_t>(m, 0), std::vector<uint32_t>(m, 0)};
    const u64 nv[2] = {s.h.ndocs, ng};
    std::vector<std::vector<std::pair<uint32_t, Top>>> part(C);
    // per stretch and document or group: its first and last row there (+ 1 - the first row of the stretch; 0: none)
    std::vector<std::vector<uint32_t>> fst[2], lst[2];
    for (int k = 0; k < 2; k++) {
        fst[k].resize(C);
        lst[k].resize(C);
    }
    auto chain = [&](u64 a) {  // nodes that hold row a and start before it, outermost first
        std::vector<uint32_t> st;
        u64 lo = 0, hi = m;
        while (lo < hi) {
            const u64 c = (lo + hi) / 2;
            if (N[c].lo < a)
                lo = c + 1;
            else
                hi = c;
        }
        if (!lo)
            return st;
        for (uint32_t x = (uint32_t)(lo - 1); x != NO; x = par[x])
            if (N[x].hi > a)
                st.push_back(x);
        std::reverse(st.begin(), st.end());
        return st;
    };
    // the innermost of the nodes st (their first rows: lo) that holds row prev too
    auto lca = [&](const std::vector<uint32_t>& st, const std::vector<u64>& lo, u64 prev) {
        const size_t a = std::upper_bound(lo.begin(), lo.end(), prev) - lo.begin();
        return a ? st[a - 1] : NO;
    };
    auto first_rows = [&](const std::vector<uint32_t>& st) {
        std::vector<u64> lo;
        for (uint32_t x : st)
            lo.push_back(N[x].lo);
        return lo;
    };
#pragma omp parallel for schedule(static, 1) num_threads(C)
    for (int c = 0; c < C; c++) {
        const u64 A = from(c), B = from(c + 1);
        for (int k = 0; k < 2; k++) {
            fst[k][c].assign(nv[k], 0);
            lst[k][c].assign(nv[k], 0);
        }
        std::vector<uint32_t> st = chain(A);
        std::vector<u64> lo_of = first_rows(st);
        std::vector<Top> acc(st.size());
        u64 nx = 0;
        {
            u64 lo = 0, hi = m;
            while (lo < hi) {
                const u64 x = (lo + hi) / 2;
                if (N[x].lo < A)
                    lo = x + 1;
                else
                    hi = x;
            }
            nx = lo;
        }
        auto close = [&]() {
            const uint32_t x = st.back();
            if (N[x].lo >= A && N[x].hi <= B) {
                for (int i = 0; i < 10; i++)
                    rec[x].top[i] = i < acc.back().n ? acc.back().v[i] : NO;
            } else
                part[c].push_back({x, acc.back()});
            if (acc.size() > 1)
                acc[acc.size() - 2].add(acc.back());
            st.pop_back();
            lo_of.pop_back();
            acc.pop_back();
        };
        for (u64 r = A; r < B; r++) {
            if (r + 32 < B) {  // every row reads the places of its document and group
                const uint32_t far = da[r + 32], near = da[r + 16];
                __builtin_prefetch(&gr[far]);
                __builtin_prefetch(&lst[0][c][far], 1);
                __builtin_prefetch(&lst[1][c][gr[near]], 1);
            }
            while (!st.empty() && N[st.back()].hi <= r)
                close();
            while (nx < m && N[nx].lo == r) {
                st.push_back((uint32_t)nx++);
                lo_of.push_back(r);
                acc.emplace_back();
            }
            const uint32_t d = da[r];
            if (!st.empty())
                acc.back().add(d);
            const uint32_t id[2] = {d, gr[d]};
            for (int k = 0; k < 2; k++) {
                uint32_t& l = lst[k][c][id[k]];
                if (!l)
                    fst[k][c][id[k]] = (uint32_t)(r - A + 1);
                else if (!st.empty()) {
                    const uint32_t x = lca(st, lo_of, A + l - 1);
                    if (x != NO)
                        __atomic_fetch_add(&dup[k][x], 1, __ATOMIC_RELAXED);
                }
                l = (uint32_t)(r - A + 1);
            }
        }
        while (!st.empty())
            close();
    }
    for (int k = 0; k < 2; k++) {  // same document or group in two chunks: the pair (last row before, first row after)
        std::vector<std::vector<std::pair<u64, u64>>> pr(C);
        std::vector<std::mutex> mu(C);
        const u64 part_of = 1 << 16;
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
        for (u64 a = 0; a < nv[k]; a += part_of) {
            const u64 e = std::min(nv[k], a + part_of);
            std::vector<u64> prev(e - a, ~0ULL);
            std::vector<std::pair<u64, u64>> o;
            for (int c = 0; c < C; c++) {
                o.clear();
                for (u64 x = a; x < e; x++)
                    if (fst[k][c][x]) {
                        if (prev[x - a] != ~0ULL)
                            o.push_back({from(c) + fst[k][c][x] - 1, prev[x - a]});
                        prev[x - a] = from(c) + lst[k][c][x] - 1;
                    }
                std::lock_guard<std::mutex> g(mu[c]);
                pr[c].insert(pr[c].end(), o.begin(), o.end());
            }
        }
        for (int c = 0; c < C; c++) {
            std::vector<uint32_t>().swap(fst[k][c]);
            std::vector<uint32_t>().swap(lst[k][c]);
        }
#pragma omp parallel for schedule(static, 1) num_threads(C)
        for (int c = 1; c < C; c++) {
            std::sort(pr[c].begin(), pr[c].end());
            std::vector<uint32_t> st = chain(from(c));
            std::vector<u64> lo_of = first_rows(st);
            u64 nx = 0;
            {
                u64 lo = 0, hi = m;
                while (lo < hi) {
                    const u64 x = (lo + hi) / 2;
                    if (N[x].lo < from(c))
                        lo = x + 1;
                    else
                        hi = x;
                }
                nx = lo;
            }
            for (auto& p : pr[c]) {
                while (nx < m && N[nx].lo <= p.first) {
                    while (!st.empty() && N[st.back()].hi <= N[nx].lo) {
                        st.pop_back();
                        lo_of.pop_back();
                    }
                    lo_of.push_back(N[nx].lo);
                    st.push_back((uint32_t)nx++);
                }
                while (!st.empty() && N[st.back()].hi <= p.first) {
                    st.pop_back();
                    lo_of.pop_back();
                }
                const uint32_t x = lca(st, lo_of, p.second);
                if (x != NO)
                    __atomic_fetch_add(&dup[k][x], 1, __ATOMIC_RELAXED);
            }
        }
    }
    std::vector<std::pair<uint32_t, Top>> all;
    for (auto& v : part)
        all.insert(all.end(), v.begin(), v.end());
    std::sort(all.begin(), all.end(), [](auto& a, auto& b) { return a.first < b.first; });
    for (size_t i = 0; i < all.size();) {
        Top t;
        size_t j = i;
        for (; j < all.size() && all[j].first == all[i].first; j++)
            t.add(all[j].second);
        for (int q = 0; q < 10; q++)
            rec[all[i].first].top[q] = q < t.n ? t.v[q] : NO;
        i = j;
    }
    std::vector<u64> sum(m);
    for (int k = 0; k < 2; k++) {
        for (u64 i = 0; i < m; i++)
            sum[i] = dup[k][i];
        for (u64 i = m; i-- > 0;) {
            if (par[i] != NO)
                sum[par[i]] += sum[i];
            (k ? rec[i].groups : rec[i].docs) = (uint32_t)(N[i].hi - N[i].lo - sum[i]);
        }
    }
    fprintf(stderr, "events: rows to documents %.1f s, groups %llu, all %.1f s\n", t1 - t0, (unsigned long long)ng,
            now() - t0);
    return rec;
}
// Strings that always occur together have the same record: each different record is kept once, in order of first use.
// slot: the record of every slot of ht.bin
static void unique_records(std::vector<EvRec>& rec, std::vector<uint32_t>& slot, int T) {
    static_assert(sizeof(EvRec) == 48);
    const u64 n = rec.size();
    if (!n)
        return;
    struct K {
        u64 h;
        uint32_t i;
    };
    std::vector<K> k(n);
    std::vector<uint32_t> to(n);
#pragma omp parallel for schedule(static) num_threads(T)
    for (u64 i = 0; i < n; i++) {
        u64 w[6], h = 0;
        memcpy(w, &rec[i], 48);
        for (u64 x : w)
            h = ht_mix(h, x);
        k[i] = {h, (uint32_t)i};
    }
    __gnu_parallel::sort(k.begin(), k.end(), [](const K& a, const K& b) { return a.h != b.h ? a.h < b.h : a.i < b.i; });
    std::vector<u64> st;
    for (u64 i = 0; i < n; i++)
        if (!i || k[i].h != k[i - 1].h)
            st.push_back(i);
    st.push_back(n);
    const size_t groups = st.size() - 1;
#pragma omp parallel for schedule(dynamic, 4096) num_threads(T)
    for (size_t g = 0; g < groups; g++)
        for (u64 i = st[g]; i < st[g + 1]; i++) {
            const uint32_t a = k[st[g]].i, b = k[i].i;
            to[b] = memcmp(&rec[a], &rec[b], 48) ? b : a;
        }  // equal hashes, different records: both stay
    uint32_t m = 0;
    for (u64 i = 0; i < n; i++)
        if (to[i] == i) {
            rec[m] = rec[i];
            to[i] = m++;
        } else
            to[i] = to[to[i]];  // the first copy comes earlier and has its new place
    rec.resize(m);
#pragma omp parallel for schedule(static) num_threads(T)
    for (u64 i = 0; i < slot.size(); i++)
        slot[i] = to[slot[i]];
}
static bool write_events(const std::string& fn, u64 nnodes, const std::vector<EvRec>& rec,
                         const std::vector<uint32_t>& slot) {
    EvHeader h;
    h.nslots = slot.size();
    h.nnodes = nnodes;
    h.pad[0] = rec.size();
    const uint32_t zero = 0;
    FILE* e = fopen((fn + ".tmp").c_str(), "wb");
    const bool ok = e && fwrite(&h, sizeof(h), 1, e) == 1 && fwrite(slot.data(), 4, slot.size(), e) == slot.size() &&
                    (slot.size() % 2 == 0 || fwrite(&zero, 4, 1, e) == 1) &&
                    fwrite(rec.data(), sizeof(EvRec), rec.size(), e) == rec.size();
    if (!e || fclose(e) || !ok)
        return false;
    return !rename((fn + ".tmp").c_str(), fn.c_str());
}
}  // namespace ilogs_search
