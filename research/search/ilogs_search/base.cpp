// ilogs_base KIND SHARD THREADS QUERIES OUT [MAXQ]     KIND: scan | trigram | sa
// Baselines written for the comparison, on the raw text and document starts of an ilogs shard, everything in RAM. For
// each query (u32 length + bytes in QUERIES): number of matching documents (and of occurrences for sa) and the newest
// 10, then the newest 10 alone with early stop where the design allows it.
//  scan    : no index; memmem over the text on THREADS threads
//  trigram : for every 3-byte string the list of documents that hold it (delta coded, 128 per block, first id per
//  block); a query intersects its four
//            shortest lists and searches the text of the documents left; one thread. The design of Google Code Search,
//            zoekt, pg_trgm and turbopuffer's globs
//  sa      : full suffix array (5 bytes per text byte) searched by bisection between the ranges of 3-byte prefixes; one
//  thread
// Prints one JSON line about the build; OUT gets one line per query.
#include "builders.hpp"
#include "libsais64.h"
using namespace ilogs_search;
struct Txt {
    std::vector<u8> t;
    const u64* D;
    u64 nd, n;
    const u8* doc(u64 d) const { return &t[D[d] + 1]; }
    u64 len(u64 d) const { return (d + 1 < nd ? D[d + 1] : n) - D[d] - 1; }
    u64 of(u64 p) const { return (u64)(std::upper_bound(D, D + nd, p) - D) - 1; }
};
struct Res {
    u64 occ = 0, docs = 0;
    std::vector<u64> top;
};
static void push(std::vector<u64>& top, u64 d) {
    if (top.size() < 10)
        top.push_back(d);
}
static u32 tri(const u8* p) {
    return (u32)p[0] << 16 | (u32)p[1] << 8 | p[2];
}
static const u64 N3 = 1 << 24;  // 3-byte strings

static void load_text(const Shard& s, Txt& x, std::vector<u64>& starts) {
    x.n = s.text.end();
    x.nd = s.h.ndocs;
    x.t.resize(x.n + 64);
    starts.assign(s.doc_start, s.doc_start + x.nd);
    x.D = starts.data();
#pragma omp parallel for schedule(static)
    for (u64 a = 0; a < x.n; a += 1 << 24) {
        std::string o;
        s.text.copy(a, 1 << 24, o);
        memcpy(&x.t[a], o.data(), o.size());
    }
}

static bool read_queries(const char* path, std::vector<std::string>& Q) {
    FILE* f = fopen(path, "rb");
    u32 l;
    while (fread(&l, 4, 1, f) == 1) {
        std::string q(l, 0);
        if (l && fread(&q[0], 1, l, f) != l)
            return false;
        Q.push_back(q);
    }
    fclose(f);
    return true;
}

// no index: memmem over the text, the newest part first, on all threads
static Res scan(const Txt& x, const std::string& q, bool stop, int T) {
    Res r;
    const u64 G = std::max<u64>(1, x.nd / (T * 16));
    const u64 ng = (x.nd + G - 1) / G;
    std::vector<std::vector<u64>> hit(ng);
    std::vector<u64> n(ng, 0);
    std::atomic<u64> got{0};
#pragma omp parallel for schedule(dynamic, 1)
    for (u64 gi = 0; gi < ng; gi++) {
        const u64 g = ng - 1 - gi;
        if (stop && got >= 10)
            continue;
        const u64 a = g * G, b = std::min(x.nd, a + G);
        const u8 *p = x.doc(a), *e = x.doc(b - 1) + x.len(b - 1);
        auto& h = hit[g];
        while (p < e) {
            const u8* m = (const u8*)memmem(p, e - p, q.data(), q.size());
            if (!m)
                break;
            const u64 d = x.of(m - x.t.data());
            if (m + q.size() <= x.doc(d) + x.len(d)) {
                n[g]++;
                h.push_back(d);
            }
            p = d + 1 < x.nd ? x.doc(d + 1) : e;
        }
        got += h.size();
    }
    for (u64 g = ng; g-- > 0;) {
        r.docs += n[g];
        for (size_t i = hit[g].size(); i-- > 0;)
            push(r.top, hit[g][i]);
    }
    return r;
}

// For every 3-byte string the list of documents that hold it: delta coded in blocks of 128 with the first id of
// every block apart.
struct Trigrams {
    std::vector<u64> blk;    // per 3-byte string: its first block
    std::vector<u32> cnt;    // per 3-byte string: its documents
    std::vector<u32> first;  // per block: its first document
    std::vector<u64> bpos;   // per block: where its bytes start in enc
    std::vector<u8> enc;

    u64 bytes() const {
        return enc.size() + first.size() * (4 + 5) + N3 * 4;  // a block start needs 5 bytes
    }

    // the lists as plain ids: list g is ids[off[g], off[g + 1]). Each thread has a stretch of the documents and
    // reads it twice: to count, then to fill.
    void collect(const Txt& x, int C, std::vector<u64>& off, std::vector<u32>& ids) {
        std::vector<std::vector<u32>> c(C, std::vector<u32>(N3, 0));
        std::vector<u64> cut(C + 1);
        for (int i = 0; i <= C; i++)
            cut[i] = i == C ? x.nd : x.of(x.n / C * i);
        auto each = [&](int i, auto f) {  // f(g, d) once for every 3-byte string g of every document d of stretch i
            std::vector<u64> bit(N3 / 64, 0);
            std::vector<u32> got;
            for (u64 d = cut[i]; d < cut[i + 1]; d++) {
                const u8* p = x.doc(d);
                const u64 L = x.len(d);
                got.clear();
                for (u64 j = 0; j + 3 <= L; j++) {
                    const u32 g = tri(p + j);
                    if (!(bit[g >> 6] >> (g & 63) & 1)) {
                        bit[g >> 6] |= 1ULL << (g & 63);
                        got.push_back(g);
                    }
                }
                for (u32 g : got) {
                    bit[g >> 6] = 0;
                    f(g, (u32)d);
                }
            }
        };
#pragma omp parallel for schedule(static, 1)
        for (int i = 0; i < C; i++)
            each(i, [&](u32 g, u32) { c[i][g]++; });
        off.assign(N3 + 1, 0);
        cnt.assign(N3, 0);
        std::vector<std::vector<u64>> at(C, std::vector<u64>(N3));
        u64 z = 0;
        for (u64 g = 0; g < N3; g++) {
            off[g] = z;
            for (int i = 0; i < C; i++) {
                at[i][g] = z;
                z += c[i][g];
                cnt[g] += c[i][g];
            }
        }
        off[N3] = z;
        ids.resize(off[N3]);
#pragma omp parallel for schedule(static, 1)
        for (int i = 0; i < C; i++)
            each(i, [&](u32 g, u32 d) { ids[at[i][g]++] = d; });
    }

    void build(const Txt& x, int threads) {
        std::vector<u64> off;
        std::vector<u32> ids;
        collect(x, threads, off, ids);
        blk.assign(N3 + 1, 0);
        for (u64 g = 0; g < N3; g++)
            blk[g + 1] = blk[g] + (cnt[g] + 127) / 128;
        first.assign(blk[N3], 0);
        std::vector<u32> sz(blk[N3], 0);
        std::vector<std::vector<u8>> part(4096);
#pragma omp parallel for schedule(dynamic, 1)
        for (u64 k = 0; k < 4096; k++)
            for (u64 g = k * (N3 / 4096); g < (k + 1) * (N3 / 4096); g++)
                for (u64 b = 0; b * 128 < cnt[g]; b++) {
                    const size_t z = part[k].size();
                    u32 pr = ids[off[g] + b * 128];
                    first[blk[g] + b] = pr;
                    for (u64 j = b * 128 + 1; j < std::min<u64>(cnt[g], (b + 1) * 128); j++) {
                        u32 v = ids[off[g] + j] - pr;
                        pr = ids[off[g] + j];
                        while (v >= 128) {
                            part[k].push_back((u8)(v | 128));
                            v >>= 7;
                        }
                        part[k].push_back((u8)v);
                    }
                    sz[blk[g] + b] = (u32)(part[k].size() - z);
                }
        bpos.assign(blk[N3] + 1, 0);
        for (u64 i = 0; i < blk[N3]; i++)
            bpos[i + 1] = bpos[i] + sz[i];
        enc.resize(bpos[blk[N3]]);
#pragma omp parallel for schedule(dynamic, 1)
        for (u64 k = 0; k < 4096; k++)
            if (!part[k].empty())
                memcpy(&enc[bpos[blk[k * (N3 / 4096)]]], part[k].data(), part[k].size());
    }

    // block b of list g to o; returns how many
    u32 decode(u32 g, u64 b, u32* o) const {
        const u64 i = blk[g] + b;
        u32 k = 0, v = first[i];
        o[k++] = v;
        const u8 *p = enc.data() + bpos[i], *e = enc.data() + bpos[i + 1];
        while (p < e) {
            u32 d = 0;
            int sh = 0;
            while (*p & 128) {
                d |= (u32)(*p++ & 127) << sh;
                sh += 7;
            }
            d |= (u32)*p++ << sh;
            v += d;
            o[k++] = v;
        }
        return k;
    }

    // a list with its block that was decoded last
    struct Cur {
        u32 g;
        u64 b = ~0ULL;
        u32 n = 0, buf[128];
    };
    bool in(Cur& c, u32 d) const {
        const u32 *f = &first[blk[c.g]], *e = &first[blk[c.g]] + (blk[c.g + 1] - blk[c.g]);
        const u32* it = std::upper_bound(f, e, d);
        if (it == f)
            return false;
        const u64 b = (u64)(it - f) - 1;
        if (b != c.b) {
            c.b = b;
            c.n = decode(c.g, b, c.buf);
        }
        return std::binary_search(c.buf, c.buf + c.n, d);
    }

    // the documents of the shortest list, newest first, that the three next shortest lists hold too and whose text
    // has q
    Res search(const Txt& x, const std::string& q, bool stop) const {
        Res r;
        std::vector<u32> g;
        for (size_t i = 0; i + 3 <= q.size(); i++)
            g.push_back(tri((const u8*)q.data() + i));
        std::sort(g.begin(), g.end());
        g.erase(std::unique(g.begin(), g.end()), g.end());
        std::sort(g.begin(), g.end(), [&](u32 a, u32 b) { return cnt[a] < cnt[b]; });
        if (!cnt[g[0]])
            return r;
        if (g.size() > 4)
            g.resize(4);
        std::vector<Cur> c(g.size());
        for (size_t i = 0; i < g.size(); i++)
            c[i].g = g[i];
        u32 o[128];
        for (u64 b = blk[g[0] + 1] - blk[g[0]]; b-- > 0;) {
            const u32 k = decode(g[0], b, o);
            for (u32 j = k; j-- > 0;) {
                bool ok = true;
                for (size_t i = 1; ok && i < c.size(); i++)
                    ok = in(c[i], o[j]);
                if (ok && memmem(x.doc(o[j]), x.len(o[j]), q.data(), q.size()) != nullptr) {
                    r.docs++;
                    push(r.top, o[j]);
                    if (stop && r.top.size() == 10)
                        return r;
                }
            }
        }
        return r;
    }
};

// The full suffix array, 5 bytes per text byte, with the range of every 3-byte prefix.
struct SuffixArray {
    std::vector<u8> SA;
    std::vector<u64> S3;

    bool build(const Txt& x, int threads) {
        std::vector<int64_t> sa(x.n);
        if (libsais64_omp(x.t.data(), sa.data(), (int64_t)x.n, 0, nullptr, threads))
            return false;
        SA.resize(x.n * 5 + 8);
#pragma omp parallel for schedule(static, 1 << 20)
        for (u64 i = 0; i < x.n; i++)
            for (int k = 0; k < 5; k++)
                SA[i * 5 + k] = (u8)((u64)sa[i] >> (8 * k));
        S3.assign(N3 + 1, 0);
        std::vector<u64> f(N3 + 1, 0);
#pragma omp parallel for schedule(static, 1 << 20)
        for (u64 i = 0; i < x.n; i++) {
            const u32 g = (u32)x.t[i] << 16 | (i + 1 < x.n ? (u32)x.t[i + 1] << 8 : 0) | (i + 2 < x.n ? x.t[i + 2] : 0);
#pragma omp atomic
            f[g]++;
        }
        u64 z = 0;
        for (u64 g = 0; g < N3; g++) {
            S3[g] = z;
            z += f[g];
        }
        S3[N3] = z;
        return true;
    }

    u64 at(u64 i) const {
        u64 v = 0;
        memcpy(&v, &SA[i * 5], 5);
        return v;
    }

    // the suffixes that start with q, as a range of the array: two bisections within the range of its first 3 bytes
    std::pair<u64, u64> rows(const Txt& x, const std::string& q) const {
        u64 lo = 0, hi = x.n;
        const size_t m = q.size();
        if (m >= 3) {
            const u32 g = tri((const u8*)q.data());
            lo = S3[g];
            hi = S3[g + 1];
        }
        auto cmp = [&](u64 i) {
            const u64 p = at(i);
            const size_t l = std::min<u64>(m, x.n - p);
            const int v = memcmp(&x.t[p], q.data(), l);
            return v ? v : l < m ? -1 : 0;
        };
        u64 a = lo, b = hi;
        while (a < b) {
            const u64 c = a + (b - a) / 2;
            if (cmp(c) < 0)
                a = c + 1;
            else
                b = c;
        }
        const u64 L = a;
        b = hi;
        while (a < b) {
            const u64 c = a + (b - a) / 2;
            if (cmp(c) <= 0)
                a = c + 1;
            else
                b = c;
        }
        return {L, a};
    }

    // all occurrences, then their documents, newest first, each once
    Res search(const Txt& x, const std::string& q) const {
        Res r;
        const auto [L, a] = rows(x, q);
        r.occ = a - L;
        if (r.occ > 20000000) {
            r.docs = ~0ULL;
            return r;
        }
        std::vector<u64> d;
        d.reserve(r.occ);
        for (u64 i = L; i < a; i++)
            d.push_back(at(i));
        for (u64& v : d)
            v = x.of(v);
        std::sort(d.begin(), d.end(), std::greater<u64>());
        d.erase(std::unique(d.begin(), d.end()), d.end());
        r.docs = d.size();
        for (u64 v : d)
            push(r.top, v);
        return r;
    }
};

int main(int argc, char** argv) {
    if (argc < 6)
        return 1;
    const std::string kind = argv[1];
    const int T = atoi(argv[3]);
    omp_set_num_threads(T);
    Shard s;
    s.open(argv[2], false);
    Txt x;
    std::vector<u64> starts;
    load_text(s, x, starts);
    std::vector<std::string> Q;
    if (!read_queries(argv[4], Q))
        return 1;
    if (argc > 6)
        Q.resize(std::min<size_t>(Q.size(), atoi(argv[6])));

    const double t0 = now();
    u64 bytes = x.n + x.nd * 8;
    Trigrams trigrams;
    SuffixArray suffixes;
    if (kind == "trigram") {
        trigrams.build(x, T);
        bytes += trigrams.bytes();
    } else if (kind == "sa") {
        if (!suffixes.build(x, T))
            return 1;
        bytes += x.n * 5 + N3 * 8;
    }
    printf("{\"kind\": \"%s\", \"build_s\": %.1f, \"bytes\": %llu, \"docs\": %llu}\n", kind.c_str(), now() - t0,
           (unsigned long long)bytes, (unsigned long long)x.nd);
    fflush(stdout);

    const auto run = [&](const std::string& q, bool stop) {
        if (kind == "scan" || (kind == "trigram" && q.size() < 3))
            return scan(x, q, stop, T);
        if (kind == "trigram")
            return trigrams.search(x, q, stop);
        return suffixes.search(x, q);
    };
    // per query: all events, then the newest 10 alone (scan, trigram) or the number of occurrences alone (sa)
    FILE* f = fopen(argv[5], "w");
    for (const auto& q : Q) {
        double t = now();
        const Res r = run(q, false);
        const double e1 = now() - t;
        double e2 = -1, e0 = -1;
        if (kind != "sa") {
            t = now();
            const Res y = run(q, true);
            e2 = now() - t;
            if (kind == "trigram" && y.top != r.top) {
                fprintf(stderr, "newest differ\n");
                return 1;
            }
        } else {
            t = now();
            const auto range = suffixes.rows(x, q);
            volatile u64 z = range.second - range.first;
            (void)z;
            e0 = now() - t;
        }
        fprintf(
            f,
            "{\"events\": %lld, \"occ\": %llu, \"events_s\": %.9f, \"newest_s\": %.9f, \"count_s\": %.9f, \"top\": [",
            (long long)r.docs, (unsigned long long)r.occ, e1, e2, e0);
        for (size_t i = 0; i < r.top.size(); i++)
            fprintf(f, "%s%llu", i ? ", " : "", (unsigned long long)r.top[i]);
        fprintf(f, "]}\n");
    }
    fclose(f);
}
