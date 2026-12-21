// fsx_build OUT_DIR THREADS SAMPLE PREP_PREFIX...
// Builds one shard from prepared chunks (PREFIX.text / .doff / .meta / .moff, written by fsx/prepare.py) in the given order.
// Prints "[step] name: seconds" lines and "text_bytes N".
#include "fsx.hpp"
#include "libsais.h"
#include "libsais64.h"

using namespace fsx;

int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: fsx_build OUT_DIR THREADS SAMPLE PREFIX...\n"); return 1; }
    std::string out = argv[1];
    int threads = atoi(argv[2]);
    u64 s = strtoull(argv[3], nullptr, 10);
    std::vector<std::string> pre(argv + 4, argv + argc);
    mkdir(out.c_str(), 0755);
    Timer tm, total;
    omp_set_num_threads(threads);

    // ---- read chunks
    const size_t K = pre.size();
    std::vector<u64> tsz(K), dn(K), msz(K), tbase(K + 1, 0), dbase(K + 1, 0), mbase(K + 1, 0);
    for (size_t k = 0; k < K; k++) {
        tsz[k] = file_size(pre[k] + ".text");
        dn[k] = file_size(pre[k] + ".doff") / 8;
        msz[k] = file_size(pre[k] + ".meta");
        tbase[k + 1] = tbase[k] + tsz[k];
        dbase[k + 1] = dbase[k] + dn[k];
        mbase[k + 1] = mbase[k] + msz[k];
    }
    const u64 n = tbase[K] + 1;  // + sentinel
    const u64 ndocs = dbase[K];
    u8* T = big_alloc(n);
    u64* D = (u64*)big_alloc(ndocs * 8);
    u8* Mt = big_alloc(mbase[K]);
    u64* Mo = (u64*)big_alloc((ndocs + 1) * 8);
    int inner = std::max(1, threads / (int)std::min<size_t>(K, threads));
#pragma omp parallel for schedule(dynamic, 1) num_threads(std::min<int>(K, threads))
    for (size_t k = 0; k < K; k++) {
        pread_all(pre[k] + ".text", T + tbase[k], tsz[k], inner);
        pread_all(pre[k] + ".doff", (u8*)(D + dbase[k]), dn[k] * 8, 1);
        pread_all(pre[k] + ".meta", Mt + mbase[k], msz[k], 1);
        pread_all(pre[k] + ".moff", (u8*)(Mo + dbase[k]), dn[k] * 8, 1);
        for (u64 j = 0; j < dn[k]; j++) { D[dbase[k] + j] += tbase[k]; Mo[dbase[k] + j] += mbase[k]; }
    }
    Mo[ndocs] = mbase[K];
    T[n - 1] = 0xFA;
    printf("text_bytes %llu docs %llu chunks %zu\n", (unsigned long long)n, (unsigned long long)ndocs, K);
    tm.step("read chunks");

    Header* hp = new Header();
    Header& h = *hp;
    h.n = n; h.s = s; h.ndocs = ndocs;
    h.sb = 1;
    while ((1ULL << (8 * h.sb)) <= n) h.sb++;

    // ---- suffix array, BWT, samples
    u64 freq[256] = {};
    u8* B = big_alloc(n);
    const u64 ns = (n - 1) / s + 1;
    u8* S = big_alloc(ns * h.sb);
    if (n < (1ULL << 31) - 16) {
        int32_t* SA = (int32_t*)big_alloc(n * 4);
        int32_t f32[256];
        if (libsais_omp(T, SA, (int32_t)n, 0, f32, threads) != 0) { fprintf(stderr, "libsais failed\n"); return 1; }
        for (int c = 0; c < 256; c++) freq[c] = f32[c];
        tm.step("suffix array (libsais, 32-bit)");
#pragma omp parallel for schedule(static)
        for (u64 i = 0; i < n; i++) { u64 p = (u64)SA[i]; B[i] = T[p ? p - 1 : n - 1]; }
#pragma omp parallel for schedule(static)
        for (u64 k = 0; k < ns; k++) put_sample(S + k * h.sb, (u64)SA[k * s], h.sb);
        big_free(SA, n * 4);
    } else {
        int64_t* SA = (int64_t*)big_alloc(n * 8);
        int64_t f64[256];
        if (libsais64_omp(T, SA, (int64_t)n, 0, f64, threads) != 0) { fprintf(stderr, "libsais64 failed\n"); return 1; }
        for (int c = 0; c < 256; c++) freq[c] = f64[c];
        tm.step("suffix array (libsais64)");
#pragma omp parallel for schedule(static)
        for (u64 i = 0; i < n; i++) { u64 p = (u64)SA[i]; B[i] = T[p ? p - 1 : n - 1]; }
#pragma omp parallel for schedule(static)
        for (u64 k = 0; k < ns; k++) put_sample(S + k * h.sb, (u64)SA[k * s], h.sb);
        big_free(SA, n * 8);
    }
    tm.step("BWT + SA samples");

    // ---- C array, Huffman wavelet tree
    for (int c = 0; c < 256; c++) h.C[c + 1] = h.C[c] + freq[c];
    huffman_shape(freq, h);
    Line* L = build_wt(B, n, h, threads);
    big_free(B, n);
    tm.step("wavelet tree");

    // ---- write
    FILE* f = fopen((out + "/hdr.bin").c_str(), "wb");
    fwrite(&h, sizeof(h), 1, f);
    fclose(f);
    pwrite_all(out + "/wt.bin", L, h.nlines * sizeof(Line), threads);
    pwrite_all(out + "/samp.bin", S, ns * h.sb, threads);
    pwrite_all(out + "/text.bin", T, n, threads);
    pwrite_all(out + "/doff.bin", D, ndocs * 8, threads);
    pwrite_all(out + "/meta.bin", Mt, mbase[K], threads);
    pwrite_all(out + "/moff.bin", Mo, (ndocs + 1) * 8, threads);
    tm.step("write");
    total.step("total");
    double bits = 0;
    for (int c = 0; c < 256; c++) bits += (double)freq[c] * h.code_len[c];
    printf("huffman_bits_per_byte %.4f wt_bytes %llu samp_bytes %llu\n", bits / n,
           (unsigned long long)(h.nlines * sizeof(Line)), (unsigned long long)(ns * h.sb));
    return 0;
}
