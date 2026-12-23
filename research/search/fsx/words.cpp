// fsx_words SHARD THREADS [MIN]: writes words.bin (words.hpp)
#include "words.hpp"
#include <parallel/algorithm>
using namespace fsx;
int main(int argc, char** argv) {
    if (argc < 3) return 1;
    if (!getenv("MALLOC_ARENA_MAX")) {  // the lists grow in half a million small arrays: keep freed memory instead of returning it page by page (129 s -> 28 s on 50 GB). Read by malloc at start
        setenv("MALLOC_ARENA_MAX", "512", 1); setenv("MALLOC_MMAP_THRESHOLD_", "17179869184", 1); setenv("MALLOC_TRIM_THRESHOLD_", "17179869184", 1); setenv("MALLOC_TOP_PAD_", "67108864", 1); execv("/proc/self/exe", argv); }
    setenv("FSX_RAW_TEXT", "1", 1); const std::string dir = argv[1]; const int T = atoi(argv[2]); const u32 MIN = argc > 3 ? atoi(argv[3]) : 64; omp_set_num_threads(T); const double t0 = now();
    Shard s; s.open(dir, false); const u64 N = s.h.ndocs; const double mean = (double)s.h.n / N; constexpr int B = 4096;  // buckets by the high bits of the hash
    struct P { u64 h; u32 doc; u8 fac; }; struct Q { u64 h; u32 doc; u32 fac; };
    std::vector<std::vector<std::vector<Q>>> part(T, std::vector<std::vector<Q>>(B)); std::atomic<u64> nx{0};
#pragma omp parallel num_threads(T)
    { auto& me = part[omp_get_thread_num()]; std::string own; std::vector<std::pair<u64, u32>> v; u8 low[64];
      for (u64 g; (g = nx.fetch_add(4096)) < N;) for (u64 d = g; d < std::min(N, g + 4096); d++) { const u64 a = s.D[d] + 1, e = d + 1 < N ? s.D[d + 1] : s.h.n - 1; own.clear(); s.text.copy(a, e - a, own); const u8* p = (const u8*)own.data(); v.clear();
          each_word(p, e - a, [&](u64 o, u32 n) { for (u32 i = 0; i < n; i++) low[i] = p[o + i] >= 'A' && p[o + i] <= 'Z' ? p[o + i] | 32 : p[o + i]; v.push_back({whash(low, n), 1}); });
          std::sort(v.begin(), v.end()); for (size_t i = 0; i < v.size();) { size_t j = i; while (j < v.size() && v[j].first == v[i].first) j++; me[v[i].first >> 52].push_back({v[i].first, (u32)d, wfactor(j - i, e - a, mean)}); i = j; } } }
    const double t1 = now(); struct L { std::vector<WdWord> w; std::vector<WdBlock> b; std::vector<u8> d; std::vector<u32> ex; u64 post = 0, all = 0; }; std::vector<L> out(B);
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
    for (int k = 0; k < B; k++) { std::vector<Q> v; { size_t n = 0; for (auto& p : part) n += p[k].size(); v.reserve(n); for (auto& p : part) { v.insert(v.end(), p[k].begin(), p[k].end()); std::vector<Q>().swap(p[k]); } } std::sort(v.begin(), v.end(), [](const Q& a, const Q& b) { return a.h != b.h ? a.h < b.h : a.doc < b.doc; }); L& o = out[k]; o.all = v.size();
        for (size_t i = 0; i < v.size();) { size_t j = i; while (j < v.size() && v[j].h == v[i].h) j++; if (j - i >= MIN) { o.w.push_back({v[i].h, o.b.size(), (u32)(j - i), 0}); o.ex.push_back(v[i].doc); o.post += j - i;
                for (size_t a = i; a < j; a += WBLK) { const u32 n = (u32)std::min<size_t>(WBLK, j - a); u32 m = 0, f = 0; for (u32 x = 1; x < n; x++) m = std::max(m, v[a + x].doc - v[a + x - 1].doc - 1); for (u32 x = 0; x < n; x++) f = std::max(f, v[a + x].fac); const u32 z = m ? 32 - __builtin_clz(m) : 0; WdBlock b; b.first = v[a].doc; b.last = v[a + n - 1].doc; b.at = o.d.size(); b.bits = z; b.most = f; o.b.push_back(b);
                    const size_t at = o.d.size(), nb = ((u64)(n - 1) * z + 7) / 8; o.d.resize(at + nb + n + 8, 0); for (u32 x = 1; x < n; x++) { const u64 bit = (u64)(x - 1) * z; u64 y; memcpy(&y, &o.d[at + (bit >> 3)], 8); y |= (u64)(v[a + x].doc - v[a + x - 1].doc - 1) << (bit & 7); memcpy(&o.d[at + (bit >> 3)], &y, 8); } std::fill(o.d.begin() + at + nb, o.d.end(), 0); for (u32 x = 0; x < n; x++) o.d[at + nb + x] = (u8)v[a + x].fac; o.d.resize(at + nb + n); } }
            i = j; } }
    // the text of each word, from one of its events
    std::vector<std::vector<std::string>> tx(B);
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
    for (int k = 0; k < B; k++) { tx[k].resize(out[k].w.size()); std::string own; for (size_t i = 0; i < out[k].w.size(); i++) { const u64 d = out[k].ex[i], a = s.D[d] + 1, e = d + 1 < N ? s.D[d + 1] : s.h.n - 1; own.clear(); s.text.copy(a, e - a, own); for (char& c : own) if (c >= 'A' && c <= 'Z') c |= 32; each_word((const u8*)own.data(), own.size(), [&](u64 o, u32 n) { if (tx[k][i].empty() && whash((const u8*)own.data() + o, n) == out[k].w[i].h) tx[k][i] = own.substr(o, n); }); } }
    WdHeader h; h.min = MIN; h.ndocs = N; u64 post = 0, all = 0; for (int k = 0; k < B; k++) { L& o = out[k]; for (size_t i = 0; i < o.w.size(); i++) { o.w[i].block += h.nblocks; o.w[i].text = (u32)h.texts; h.texts += tx[k][i].size() + 1; } for (auto& b : o.b) b.at += h.data; h.nwords += o.w.size(); h.nblocks += o.b.size(); h.data += o.d.size(); post += o.post; all += o.all; }
    const std::string fn = dir + "/words.bin"; FILE* f = fopen((fn + ".tmp").c_str(), "wb"); bool ok = f; auto w = [&](const void* p, size_t n) { ok = ok && (!n || fwrite(p, 1, n, f) == n); }; w(&h, sizeof(h)); for (auto& o : out) w(o.w.data(), o.w.size() * sizeof(WdWord)); for (auto& t : tx) for (auto& x : t) { const u8 n = (u8)x.size(); w(&n, 1); w(x.data(), n); }
    const char z[16] = {}; w(z, (16 - h.texts % 16) % 16); for (auto& o : out) w(o.b.data(), o.b.size() * sizeof(WdBlock)); for (auto& o : out) w(o.d.data(), o.d.size()); w(z, 16); const u64 bytes = f ? ftell(f) : 0; if (!f || fclose(f) || !ok) { fprintf(stderr, "write failed\n"); return 1; } rename((fn + ".tmp").c_str(), fn.c_str());
    printf("{\"words\": %llu, \"events_of_words\": %llu, \"events_of_all_words\": %llu, \"bytes\": %llu, \"read_s\": %.1f, \"seconds\": %.1f}\n", (unsigned long long)h.nwords, (unsigned long long)post, (unsigned long long)all, (unsigned long long)bytes, t1 - t0, now() - t0);
}
