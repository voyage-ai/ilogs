// fsx_tdict SHARD THREADS [ROUNDS] [SAMPLE_MB] [SEEDS] [REFS]
// Writes text.tc (TextCodes): the text as 2-byte codes of a dictionary of 65,536 strings of up to 128 bytes chosen for this shard.
// Candidates: strings of the heavy-string tree (ht.bin: every string with >= T occurrences, with its exact count and a position), most
// bytes saved over the whole text first; REFS = 1: blocks that occur earlier in the text become pointers; and joins of the pairs of codes seen most often. Every round codes a fresh random sample of the
// text, drops the entries that save least and lets new candidates in. Blocks are then coded with the fewest codes possible.
#include "fsx.hpp"
#include <parallel/algorithm>
#include <random>
#include <unordered_map>
#include <unordered_set>
using namespace fsx;
constexpr size_t KMAX = 65535, MAXL = 128, PIECE = 65536;

static u64 mx(u64 x) { x *= 0x9E3779B97F4A7C15ULL; return x ^ (x >> 29); }
struct Dict {
    std::vector<std::string> s;
    std::vector<std::pair<u64, uint32_t>> sh;  // strings of 2..7 bytes: value | length << 56 -> id; open addressing
    std::vector<uint32_t> head, nxt; std::vector<u64> pre;  // 8+ bytes: chains by the first 8 bytes, longest first
    uint32_t lens = 0;
    void index() {
        sh.assign(1 << 18, {0, 0}); head.assign(1 << 18, ~0u); nxt.assign(s.size(), ~0u); pre.assign(s.size(), 0); lens = 0;
        std::vector<uint32_t> o;
        for (uint32_t i = 0; i < s.size(); i++) {
            const size_t L = s[i].size();
            if (L >= 8) { o.push_back(i); memcpy(&pre[i], s[i].data(), 8); continue; }
            if (L < 2) continue;
            u64 v = 0; memcpy(&v, s[i].data(), L); v |= (u64)L << 56; lens |= 1u << L;
            u64 h = mx(v) >> 46; while (sh[h].first) h = (h + 1) & (sh.size() - 1);
            sh[h] = {v, i};
        }
        std::sort(o.begin(), o.end(), [&](uint32_t a, uint32_t b) { return s[a].size() < s[b].size(); });
        for (uint32_t i : o) { const u64 h = mx(pre[i]) >> 46; nxt[i] = head[h]; head[h] = i; }
    }
    template <class F> inline void each(const u8* p, size_t left, F f) const {  // every entry that matches at p, longest first; f returns false to stop
        u64 v = 0; memcpy(&v, p, std::min<size_t>(8, left));
        if (left >= 8) for (uint32_t i = head[mx(v) >> 46]; i != ~0u; i = nxt[i])
            if (pre[i] == v && s[i].size() <= left && !memcmp(s[i].data() + 8, p + 8, s[i].size() - 8) && !f(i, s[i].size())) return;
        for (int L = (int)std::min<size_t>(7, left); L > 1; L--) if (lens >> L & 1) {
            const u64 w = (v & ((1ULL << (8 * L)) - 1)) | (u64)L << 56;
            for (u64 h = mx(w) >> 46; sh[h].first; h = (h + 1) & (sh.size() - 1)) if (sh[h].first == w) { if (!f(sh[h].second, L)) return; break; }
        }
        f(p[0], 1);
    }
    // fewest codes for p[0, n), n <= TCB
    uint32_t block(const u8* p, uint32_t n, uint16_t* out) const {
        uint16_t cost[TCB + 1], pick[TCB];
        cost[n] = 0;
        for (int i = (int)n - 1; i >= 0; i--) { cost[i] = 60000; each(p + i, n - i, [&](uint32_t id, size_t L) { const uint16_t c = cost[i + L] + 1; if (c < cost[i]) { cost[i] = c; pick[i] = (uint16_t)id; } return true; }); }
        uint32_t k = 0;
        for (uint32_t i = 0; i < n; i += (uint32_t)s[pick[i]].size()) out[k++] = pick[i];
        return k;
    }
};
int main(int argc, char** argv) {
    setenv("FSX_RAW_TEXT", "1", 1);  // build from the raw text even when a coded copy exists
    if (argc < 3) return 1;
    const std::string dir = argv[1];
    const int threads = atoi(argv[2]), ROUNDS = argc > 3 ? atoi(argv[3]) : 24;
    const size_t SAMPLE = (size_t)(argc > 4 ? atoi(argv[4]) : 256) << 20; const bool seeds = argc > 5 ? atoi(argv[5]) : 1, refs = argc > 6 ? atoi(argv[6]) : 1;
    omp_set_num_threads(threads);
    unlink((dir + "/text.tc").c_str());
    Shard s; s.open(dir, false);
    const u64 n = s.text.end(); const double t0 = now();
    // candidates from the heavy-string tree
    std::vector<std::string> cand;
    if (seeds && s.HT) {
        struct C { double g; u64 pos; uint32_t len; };
        std::vector<std::vector<C>> per(threads);
        double cut = 0;
        for (int pass = 0; pass < 2; pass++) {  // pass 0: a cut that leaves about 4M candidates; pass 1: collect them
            std::vector<double> smp;
#pragma omp parallel
            {
                std::vector<double> my; auto& o = per[omp_get_thread_num()];
#pragma omp for schedule(static)
                for (u64 i = 0; i < s.HT->nslots; i++) {
                    const u64 a = s.HS[i].a; if (!a) continue;
                    const uint32_t L = std::min<uint32_t>((a >> 21) & 8191, MAXL); if (L < 3) continue;
                    const double g = (double)(((a & 255) << 28) | (s.HS[i].b >> 36)) * (L - 2);
                    if (!pass) { if (i % 64 == 0) my.push_back(g); } else if (g >= cut) o.push_back({g, s.HS[i].b & ((1ULL << 36) - 1), L});
                }
#pragma omp critical
                smp.insert(smp.end(), my.begin(), my.end());
            }
            if (!pass) { const size_t k = std::min<size_t>(smp.size(), 4000000 / 64); if (k && k < smp.size()) { std::nth_element(smp.begin(), smp.begin() + k, smp.end(), std::greater<double>()); cut = smp[k]; } }
        }
        std::vector<C> all; for (auto& o : per) all.insert(all.end(), o.begin(), o.end());
        __gnu_parallel::sort(all.begin(), all.end(), [](const C& a, const C& b) { return a.g != b.g ? a.g > b.g : a.pos != b.pos ? a.pos < b.pos : a.len > b.len; });
        std::vector<std::string> str(all.size());
#pragma omp parallel for schedule(dynamic, 256)
        for (size_t i = 0; i < all.size(); i++) s.text.copy(all[i].pos, all[i].len, str[i]);
        std::unordered_set<std::string> seen;  // drop repeats, and strings that are a better candidate less its first or last byte
        for (auto& x : str) { if (seen.count(x)) continue; seen.insert(x); if (x.size() > 3) { seen.insert(x.substr(1)); seen.insert(x.substr(0, x.size() - 1)); } cand.push_back(std::move(x)); }
    }
    const double t1 = now();
    Dict d; for (int i = 0; i < 256; i++) d.s.push_back(std::string(1, (char)i)); d.index();
    size_t cx = 0; std::vector<u8> txt(SAMPLE); const size_t np = SAMPLE / PIECE;
    for (int r = 0; r < ROUNDS; r++) {
        std::vector<u64> use(d.s.size(), 0); const int P = 256;
        std::vector<std::vector<std::vector<uint32_t>>> keys(threads, std::vector<std::vector<uint32_t>>(P));
        u64 ncode = 0;
#pragma omp parallel reduction(+ : ncode)
        {
            std::vector<u64> u(d.s.size(), 0); auto& q = keys[omp_get_thread_num()]; std::string t;
#pragma omp for schedule(dynamic, 8)
            for (size_t i = 0; i < np; i++) {
                std::mt19937_64 g(r * 1000003ULL + i); t.clear(); s.text.copy(n > PIECE ? g() % (n - PIECE) : 0, PIECE, t);
                const u8* p = (const u8*)t.data(); uint32_t prev = ~0u;
                for (size_t a = 0; a < t.size();) {
                    uint32_t x = 0; size_t L = 1; d.each(p + a, t.size() - a, [&](uint32_t id, size_t l) { x = id; L = l; return false; });
                    u[x]++; ncode++; if (prev != ~0u && d.s[prev].size() + L <= MAXL) { const uint32_t k = prev << 16 | x; q[mx(k) >> 56].push_back(k); }
                    prev = x; a += L;
                }
            }
#pragma omp critical
            for (size_t i = 0; i < use.size(); i++) use[i] += u[i];
        }
        struct N { double g; std::string s; };
        std::vector<std::vector<std::pair<uint32_t, uint32_t>>> top(P);
#pragma omp parallel for schedule(dynamic, 1)
        for (int k = 0; k < P; k++) { std::vector<uint32_t> v; for (auto& q : keys) v.insert(v.end(), q[k].begin(), q[k].end()); std::sort(v.begin(), v.end());
            for (size_t i = 0; i < v.size();) { size_t j = i; while (j < v.size() && v[j] == v[i]) j++; if (j - i >= 6) top[k].push_back({(uint32_t)(j - i), v[i]}); i = j; } }
        std::vector<std::pair<uint32_t, uint32_t>> pr; for (auto& x : top) pr.insert(pr.end(), x.begin(), x.end());
        __gnu_parallel::sort(pr.begin(), pr.end(), std::greater<std::pair<uint32_t, uint32_t>>());
        // keep by codes saved (an entry of L bytes replaces about one code fewer per use than its two halves), then new candidates
        std::vector<uint32_t> o; for (uint32_t i = 256; i < d.s.size(); i++) if (use[i] > 1) o.push_back(i);
        std::sort(o.begin(), o.end(), [&](uint32_t a, uint32_t b) { return use[a] * (d.s[a].size() - 1) > use[b] * (d.s[b].size() - 1); });
        const bool last = r + 1 == ROUNDS;
        const size_t add = last ? KMAX / 64 : r < ROUNDS * 2 / 3 ? KMAX / 3 : KMAX / 8, keep = std::min(o.size(), KMAX - 256 - add);
        std::vector<std::string> ns(d.s.begin(), d.s.begin() + 256); std::unordered_set<std::string> in;
        for (size_t i = 0; i < keep; i++) { ns.push_back(d.s[o[i]]); in.insert(d.s[o[i]]); }
        const size_t room = std::min(KMAX, ns.size() + add); size_t a = 0;
        const size_t from_tree = !last && cx < cand.size() ? (room - ns.size()) / 2 : 0;
        for (; a < from_tree && cx < cand.size(); cx++) if (in.insert(cand[cx]).second) { ns.push_back(cand[cx]); a++; }
        for (size_t i = 0; i < pr.size() && ns.size() < room; i++) { std::string x = d.s[pr[i].second >> 16] + d.s[pr[i].second & 65535]; if (in.insert(x).second) ns.push_back(x); }
        if (r % 4 == 3 || last) { fprintf(stderr, "round %d: %zu entries, %.3f bytes per code before this round's change, %zu of %zu tree strings tried, %.0f s\n", r + 1, d.s.size(), (double)np * PIECE / ncode, cx, cand.size(), now() - t0); }
        d.s = ns; d.index();
    }
    const double t2 = now();
    const u64 nb = (n + TCB - 1) / TCB, nl = nb / TCL + 1, G = 64;  // groups of 64 lines
    // earlier copies: windows of 32 bytes ending where a rolling hash hits (1 in 32 positions) are sorted by content; every later one points to
    // the first; a block one of whose windows has a first copy is compared there in full
    constexpr u64 NO = ~0ULL; u64 nref = 0;
    std::vector<u64> ref(refs ? nb : 0, NO);
    if (refs) {
        uint32_t gear[256]; { std::mt19937 g(5); for (auto& x : gear) x = g(); }
        const u64 CH = 1 << 22, nc = (n + CH - 1) / CH;
        typedef std::pair<u64, u64> PP;
        std::vector<std::vector<PP>> per(nc);
#pragma omp parallel for schedule(dynamic, 1)
        for (u64 c = 0; c < nc; c++) {
            const u64 a = c * CH, st = a >= 32 ? a - 32 : 0; std::string t; s.text.copy(st, CH + (a - st), t); uint32_t g = 0;
            for (u64 i = 0; i < t.size(); i++) { g = (g << 1) + gear[(u8)t[i]]; if (st + i >= a && i >= 31 && !(g >> 27)) per[c].push_back({ht_hash((const u8*)t.data() + i - 31, 32), st + i - 31}); }
        }
        std::vector<PP> v; { u64 z = 0; std::vector<u64> o; for (auto& x : per) { o.push_back(z); z += x.size(); } v.resize(z);
#pragma omp parallel for schedule(dynamic, 1)
          for (u64 c = 0; c < nc; c++) { std::copy(per[c].begin(), per[c].end(), v.begin() + o[c]); std::vector<PP>().swap(per[c]); } }
        __gnu_parallel::sort(v.begin(), v.end());
        u64 w = 0;
        PP f{0, NO};  // first window with the current content
        for (u64 i = 0; i < v.size(); i++) { const PP x = v[i]; if (f.second == NO || x.first != f.first) f = x; else v[w++] = {x.second, f.second}; }
        v.resize(w);  // (window, first window with the same content)
        __gnu_parallel::sort(v.begin(), v.end());
#pragma omp parallel for schedule(dynamic, 4096)
        for (u64 b = 1; b < n / TCB; b++) {
            const u64 p = b * TCB; std::string x, y; int tries = 0; u64 lastp = NO;
            for (auto it = std::lower_bound(v.begin(), v.end(), PP{p, 0}); it != v.end() && it->first + 32 <= p + TCB && tries < 4; ++it) {
                if (it->second < it->first - p) continue;
                const u64 q = it->second - (it->first - p); if (q == lastp || q + TCB > p) continue;
                lastp = q; tries++; x.clear(); y.clear(); s.text.copy(p, TCB, x); s.text.copy(q, TCB, y);
                if (x == y) { ref[b] = q; break; }
            }
        }
        std::vector<PP>().swap(v);
        for (u64 b = 1; b < nb; b++) if (ref[b] != NO) {  // in order: the source must be coded in full; through sources that are pointers themselves
            const u64 q = ref[b], x = q % TCB, b1 = q / TCB, b2 = x ? b1 + 1 : b1;
            if (ref[b1] != NO && ref[b2] != NO && (b1 == b2 || ref[b2] == ref[b1] + TCB)) ref[b] = ref[b1] + x;
            else if (ref[b1] != NO || ref[b2] != NO) ref[b] = NO;
            nref += ref[b] != NO;
        }
    }
    const double t3 = now();
    std::vector<std::vector<uint16_t>> out(nl / G + 1);
    std::vector<TcLine> ln(nl, TcLine{});
#pragma omp parallel for schedule(dynamic, 1)
    for (u64 g = 0; g < out.size(); g++) {
        const u64 b0 = g * G * TCL, b1 = std::min(nb, (g + 1) * G * TCL); if (b0 >= b1) continue;
        std::string t; s.text.copy(b0 * TCB, (b1 - b0) * TCB, t); auto& o = out[g]; o.reserve(t.size() / 3);
        for (u64 b = b0; b < b1; b++) {
            TcLine& l = ln[b / TCL]; if (b % TCL == 0) l.first = o.size();
            l.d[b % TCL] = (uint16_t)(o.size() - l.first);
            uint16_t c[TCB]; const u64 a = (b - b0) * TCB;
            if (refs && ref[b] != NO) { const u64 q = ref[b]; for (uint16_t x : {TC_REF, (uint16_t)q, (uint16_t)(q >> 16), (uint16_t)(q >> 32)}) o.push_back(x); continue; }
            const uint32_t k = d.block((const u8*)t.data() + a, (uint32_t)std::min<u64>(TCB, t.size() - a), c);
            o.insert(o.end(), c, c + k);
        }
    }
    u64 tot = 0; for (u64 g = 0; g < out.size(); g++) { for (u64 l = g * G; l < std::min(nl, (g + 1) * G); l++) ln[l].first += tot; tot += out[g].size(); }
    TcHeader h; h.n = n; h.entries = d.s.size(); h.ncodes = tot; std::vector<uint32_t> en; std::string pool;
    for (auto& x : d.s) { en.push_back((uint32_t)pool.size()); en.push_back((uint32_t)x.size()); pool += x; h.maxlen = std::max<u64>(h.maxlen, x.size()); }
    h.pool = pool.size();
    const std::string fn = dir + "/text.tc", z(64, '\0'); FILE* f = fopen((fn + ".tmp").c_str(), "wb"); if (!f) return 1;
    bool ok = true; auto w = [&](const void* p, size_t b) { if (b) ok &= fwrite(p, 1, b, f) == b; };
    w(&h, sizeof(h)); w(en.data(), en.size() * 4); w(z.data(), TextCodes::up(sizeof(h) + h.entries * 8) - sizeof(h) - h.entries * 8);
    const u64 at = TextCodes::up(sizeof(h) + h.entries * 8); w(pool.data(), pool.size()); w(z.data(), 64); w(z.data(), TextCodes::up(at + h.pool + 64) - at - h.pool - 64);
    w(ln.data(), nl * sizeof(TcLine)); for (auto& o : out) w(o.data(), o.size() * 2); w(z.data(), 64);
    const u64 bytes = ftell(f); ok &= fclose(f) == 0; if (!ok) { fprintf(stderr, "write failed\n"); return 1; }
    TextCodes tc; tc.open(fn + ".tmp", false); u64 bad = 0;  // every byte is decoded and compared before the file is used
#pragma omp parallel for schedule(dynamic, 64) reduction(+ : bad)
    for (u64 a = 0; a < n; a += 1 << 20) { std::string x, y; tc.copy(a, 1 << 20, x); s.text.copy(a, 1 << 20, y); bad += x != y; }
    if (bad) { fprintf(stderr, "%llu MB decode wrongly\n", (unsigned long long)bad); return 1; }
    rename((fn + ".tmp").c_str(), fn.c_str());
    size_t lg = 0; for (auto& x : d.s) lg += x.size() > 16;
    printf("{\"text_bytes\": %llu, \"coded_bytes\": %llu, \"ratio\": %.3f, \"entries_over_16_bytes\": %zu, \"dictionary_kb\": %zu, \"tree_strings\": %zu, \"blocks\": %llu, \"pointer_blocks\": %llu, \"copies_s\": %.1f, \"candidates_s\": %.1f, \"rounds_s\": %.1f, \"code_and_check_s\": %.1f, \"seconds\": %.1f}\n",
           (unsigned long long)n, (unsigned long long)bytes, (double)n / bytes, lg, (pool.size() + en.size() * 4) >> 10, cand.size(), (unsigned long long)nb, (unsigned long long)nref, t3 - t2, t1 - t0, t2 - t1, now() - t3, now() - t0);
}
