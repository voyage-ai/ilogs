// fsx_sizes SHARD THREADS: what the parts of an index could shrink to, measured on its own data (one JSON line per result).
//  bwt : random 1 MB windows of the BWT cut into blocks of S symbols, each with its own code: bits per symbol of a 16- / 4-ary / binary
//        Huffman-shaped tree and the mean number of levels (reads) per symbol, order-0 entropy, share of one-symbol blocks, runs
//  text: random blocks of B bytes compressed alone by zstd with a trained dictionary: ratio and decode time per block
//  dedup: content-defined chunks (gear hash) of about A bytes over the whole text, and whole documents: share of bytes kept
#include "fsx.hpp"
#include "zdict.h"
#include <parallel/algorithm>
#include <random>
#include <cmath>
using namespace fsx;

static u64 XXH(const u8* p, u64 n) {  // 64-bit hash of n bytes (collisions among 1e9 chunks would shift the result by < 1e-8)
    u64 h = n * 0x9E3779B97F4A7C15ULL;
    for (; n >= 8; p += 8, n -= 8) { u64 w; memcpy(&w, p, 8); h = ht_mix(h, w); }
    u64 w = 0; memcpy(&w, p, n);
    return ht_mix(h, w);
}
static double kary(std::vector<u64> f, int k) {  // total levels over all symbols of a k-ary Huffman tree
    if (f.size() < 2) return 0;
    std::priority_queue<u64, std::vector<u64>, std::greater<u64>> q(f.begin(), f.end());
    while ((q.size() - 1) % (k - 1)) q.push(0);
    double t = 0;
    while (q.size() > 1) { u64 s = 0; for (int i = 0; i < k; i++) { s += q.top(); q.pop(); } t += (double)s; q.push(s); }
    return t;
}
int main(int argc, char** argv) {
    if (argc < 3) return 1;
    const int threads = atoi(argv[2]);
    omp_set_num_threads(threads);
    Shard s; s.open(argv[1], true);
    const u64 n = s.h.n, W = 1 << 20;
    auto sym = [&](u64 i) { int nd = 0; for (;;) { u64 g; i = digit_rank16(s.L16 + s.h.nodes[nd].off, i, g); const int c = s.h.child16[nd][g]; if (c < 0) return (u8)(-c - 1); nd = c; } };
    if (s.h.arity == 16 && n > 2 * W) {
        const int M = 1024; const size_t S[] = {1024, 4096, 16384, 65536, 262144, 1048576}; const int NS = 6;
        double l16[NS] = {}, l4[NS] = {}, l2[NS] = {}, h0[NS] = {}, one[NS] = {}, dist[NS] = {}, runs = 0, gam = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : l16, l4, l2, h0, one, dist, runs, gam)
        for (int m = 0; m < M; m++) {
            std::mt19937_64 r(m); const u64 a = r() % (n - W);
            std::vector<u8> b(W);
            for (u64 i = 0; i < W; i++) b[i] = sym(a + i);
            u64 st = 0;
            for (u64 i = 1; i <= W; i++) if (i == W || b[i] != b[i - 1]) { runs++; gam += 2 * (63 - __builtin_clzll(i - st)) + 1; st = i; }
            for (int k = 0; k < NS; k++)
                for (u64 o = 0; o < W; o += S[k]) {
                    u64 f[256] = {}; for (u64 i = o; i < o + S[k]; i++) f[b[i]]++;
                    std::vector<u64> v; for (u64 x : f) if (x) { v.push_back(x); h0[k] -= x * std::log2((double)x / S[k]); }
                    one[k] += v.size() == 1; dist[k] += v.size();
                    l16[k] += kary(v, 16); l4[k] += kary(v, 4); l2[k] += kary(v, 2);
                }
        }
        const double T = (double)M * W;
        for (int k = 0; k < NS; k++) { const double nb = T / S[k];
            printf("{\"bwt_block\": %zu, \"entropy_bits\": %.3f, \"bits16\": %.3f, \"levels16\": %.3f, \"bits4\": %.3f, \"levels4\": %.3f, \"bits2\": %.3f, \"one_symbol_blocks\": %.3f, \"distinct\": %.1f}\n",
                   S[k], h0[k] / T, 4 * l16[k] / T, l16[k] / T, 2 * l4[k] / T, l4[k] / T, l2[k] / T, one[k] / nb, dist[k] / nb); }
        printf("{\"bwt_runs_per_symbol\": %.4f, \"run_length_gamma_bits_per_symbol\": %.3f}\n", runs / T, gam / T);
    }
    const u64 N = s.text.end();
    for (size_t DK : {(size_t)0, (size_t)112 << 10, (size_t)1 << 20, (size_t)8 << 20}) {
        std::string dict;
        if (DK) {  // trained for the small one; larger ones: 1 KB samples from all over the text (raw content)
            std::mt19937_64 r(99); std::string smp; std::vector<size_t> len;
            const size_t want = DK <= (112 << 10) ? DK * 100 : DK;
            while (smp.size() < want) { std::string t; s.text.copy(r() % (N - 4096), DK <= (112 << 10) ? 4096 : 1024, t); smp += t; len.push_back(t.size()); }
            if (DK <= (112 << 10)) { dict.resize(DK); size_t z = ZDICT_trainFromBuffer(&dict[0], DK, smp.data(), len.data(), len.size()); if (ZDICT_isError(z)) dict.clear(); else dict.resize(z); }
            else dict = smp;
        }
        for (size_t B : {(size_t)1024, (size_t)4096, (size_t)16384, (size_t)65536}) for (int lev : {3, 19}) {
            const int M = 4000; double c = 0, dt = 0;
            ZSTD_CDict* cd = dict.empty() ? nullptr : ZSTD_createCDict(dict.data(), dict.size(), lev);
            ZSTD_DDict* dd = dict.empty() ? nullptr : ZSTD_createDDict(dict.data(), dict.size());
            std::vector<std::string> out(M);
#pragma omp parallel reduction(+ : c)
            {
                ZSTD_CCtx* x = ZSTD_createCCtx();
#pragma omp for schedule(dynamic, 16)
                for (int m = 0; m < M; m++) {
                    std::mt19937_64 r(m + 7); std::string t; s.text.copy(r() % (N - B), B, t);
                    std::string o(ZSTD_compressBound(B), 0);
                    const size_t z = cd ? ZSTD_compress_usingCDict(x, &o[0], o.size(), t.data(), B, cd) : ZSTD_compressCCtx(x, &o[0], o.size(), t.data(), B, lev);
                    o.resize(z); c += z; out[m] = o;
                }
                ZSTD_freeCCtx(x);
            }
            ZSTD_DCtx* d = ZSTD_createDCtx(); std::string t(B, 0);
            const double t0 = now();
            for (auto& o : out) dd ? ZSTD_decompress_usingDDict(d, &t[0], B, o.data(), o.size(), dd) : ZSTD_decompressDCtx(d, &t[0], B, o.data(), o.size());
            dt = now() - t0;
            printf("{\"text_block\": %zu, \"level\": %d, \"dict_kb\": %zu, \"ratio\": %.2f, \"decode_us\": %.2f}\n", B, lev, dict.size() >> 10, (double)M * B / c, dt / M * 1e6);
            fflush(stdout); ZSTD_freeDCtx(d); if (cd) ZSTD_freeCDict(cd); if (dd) ZSTD_freeDDict(dd);
        }
    }
    u64 gear[256]; { std::mt19937_64 r(5); for (u64& g : gear) g = r(); }
    for (int A : {0, 128, 512, 2048}) {  // 0: whole documents
        std::vector<std::vector<std::pair<u64, uint32_t>>> per(threads);
#pragma omp parallel for schedule(dynamic, 64)
        for (u64 d = 0; d < s.h.ndocs; d++) {
            auto& o = per[omp_get_thread_num()];
            const u64 a = s.D[d], e = d + 1 < s.h.ndocs ? s.D[d + 1] : N;
            std::string tmp; const u8* p;
            { const auto& Bs = s.text.base; const size_t pi = std::upper_bound(Bs.begin(), Bs.end(), a) - Bs.begin() - 1;
              if (e <= Bs[pi + 1]) p = s.text.addr(a); else { s.text.copy(a, e - a, tmp); p = (const u8*)tmp.data(); } }
            u64 st = 0, g = 0; const u64 L = e - a;
            for (u64 i = 0; i < L; i++) {
                g = (g << 1) + gear[p[i]];
                if (i + 1 == L || (A && ((i - st >= (u64)A / 4 && !(g >> (64 - __builtin_ctz(A)))) || i - st >= (u64)A * 8))) {
                    o.push_back({XXH(p + st, i + 1 - st), (uint32_t)(i + 1 - st)}); st = i + 1;
                }
            }
        }
        std::vector<std::pair<u64, uint32_t>> v; for (auto& o : per) { v.insert(v.end(), o.begin(), o.end()); o.clear(); o.shrink_to_fit(); }
        __gnu_parallel::sort(v.begin(), v.end());
        u64 ub = 0, un = 0, tb = 0;
        for (size_t i = 0; i < v.size(); i++) { tb += v[i].second; if (!i || v[i] != v[i - 1]) { ub += v[i].second; un++; } }
        printf("{\"dedup_chunk\": %d, \"chunks\": %zu, \"distinct_chunks\": %llu, \"bytes_kept\": %.4f, \"mean_bytes\": %.0f}\n", A, v.size(), (unsigned long long)un, (double)ub / tb, (double)tb / v.size());
        fflush(stdout);
    }
}
