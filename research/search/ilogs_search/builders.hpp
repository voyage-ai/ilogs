#pragma once
#include "index/strings.hpp"

namespace ilogs_search {

// an option of a builder program, from the environment; each program reads its options where its main starts
static inline u64 option(const char* name, u64 otherwise) {
    const char* v = getenv(name);
    return v ? strtoull(v, nullptr, 10) : otherwise;
}

struct Timer {
    double t = now();
    void step(const char* name) {
        double u = now();
        printf("[step] %s: %.3f s\n", name, u - t);
        fflush(stdout);
        t = u;
    }
};

static inline std::string da_name(const std::string& dir, const std::string& index) {  // see build2 save_docs
    char* r = realpath(index.c_str(), nullptr);
    std::string x = r ? r : index;
    free(r);
    for (char& c : x)
        if (c == '/')
            c = '_';
    return dir + "/ilogs_da" + x;
}

// run-length BWT of B[0, n): codes set so that a backward-search step is two "levels" (Shard::level); bytes = size of
// wt.bin
static inline u8* build_rl(const u8* B, u64 n, const u64 freq[256], Header& h, int threads, u64& bytes) {
    h.arity = 1;
    h.nnodes = 1;
    for (int c = 0; c < 256; c++) {
        h.code_len[c] = freq[c] ? 2 : 0;
        h.code[c] = c;
    }
    const u64 RBL = getenv("ILOGS_RL_ROWS") ? strtoull(getenv("ILOGS_RL_ROWS"), nullptr, 10) : 1024;
    if (RBL != 1024 && RBL != 2048) {
        fprintf(stderr, "ILOGS_RL_ROWS: 1024 or 2048\n");
        abort();
    }
    const u64 ns = rl_supers(n), nb = rl_blocks(n, RBL);
    std::vector<u64> st(ns * 256, 0);
    std::vector<uint32_t> sz(nb, 0);
    std::vector<std::string> out(ns);
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads)
    for (u64 k = 0; k < ns; k++) {
        const u64 a = k * RSB, e = std::min(n, a + RSB);
        u64 f[256] = {};
        for (u64 i = a; i < e; i++)
            f[B[i]]++;
        uint32_t loc[256], nl = 0;
        for (int c = 0; c < 256; c++)
            loc[c] = f[c] ? nl++ : 255;
        if (nl > 255) {
            fprintf(stderr, "all 256 byte values within 65536 rows\n");
            abort();
        }
        for (int c = 0; c < 256; c++)
            st[k * 256 + c] = f[c] << 8 | loc[c];
        std::vector<uint16_t> cnt(nl, 0);
        std::string& o = out[k];
        for (u64 b = k * (RSB / RBL); b < std::min(nb, (k + 1) * (RSB / RBL)); b++) {
            const u64 x = b * RBL, y = std::min(n, x + RBL);
            std::string hd, ln;
            for (u64 i = x; i < y;) {
                u64 j = i + 1;
                while (j < y && B[j] == B[i] && j - i < 256)
                    j++;
                hd += (char)B[i];
                ln += (char)(j - i - 1);
                i = j;
            }
            const size_t s0 = o.size();
            const bool raw = 2 * hd.size() >= y - x && y > x;
            const uint16_t w[2] = {raw ? (uint16_t)0xFFFF : (uint16_t)hd.size(), (uint16_t)nl};
            o.append((const char*)w, 4);
            o.append((const char*)cnt.data(), 2 * nl);
            if (raw)
                o.append((const char*)B + x, y - x);
            else {
                o += hd;
                o += ln;
            }
            for (u64 i = x; i < y; i++)
                cnt[loc[B[i]]]++;
            while (o.size() % 16)
                o += '\0';
            sz[b] = (uint32_t)((o.size() - s0) / 16);
        }
    }
    u64 acc[256] = {};
    for (u64 k = 0; k < ns; k++)
        for (int c = 0; c < 256; c++) {
            u64& e = st[k * 256 + c];
            const u64 f = e >> 8;
            e = acc[c] << 8 | (e & 255);
            acc[c] += f;
        }
    u64 tot = 0;
    std::vector<uint32_t> bp(nb);
    for (u64 b = 0; b < nb; b++) {
        if (tot >> 32) {
            fprintf(stderr, "run-length BWT over 64 GB\n");
            abort();
        }
        bp[b] = (uint32_t)tot;
        tot += sz[b];
    }
    const u64 o1 = ns * 256 * 8, o2 = o1 + (nb * 4 + 15) / 16 * 16;
    bytes = o2 + tot * 16 + 512;  // readers may load a little past the last block
    u8* p = big_alloc(bytes);
    memcpy(p, st.data(), o1);
    memcpy(p + o1, bp.data(), nb * 4);
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads)
    for (u64 k = 0; k < ns; k++)
        if (!out[k].empty())
            memcpy(p + o2 + (u64)bp[k * (RSB / RBL)] * 16, out[k].data(), out[k].size());
    h.nlines = RBL;
    return p;
}

}  // namespace ilogs_search
