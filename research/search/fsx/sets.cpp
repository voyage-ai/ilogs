// fsx_sets SHARD THREADS [check]: writes sets.bin (sets.hpp) from the events of the rows (rows.bin); needs ht.bin. check: compares sets with the index. SET_TOP: strings with at least 1 / SET_TOP of the rows
#include "sets.hpp"
#include "events.hpp"
#include <fcntl.h>
using namespace fsx;
// the events of a string while the file is made: number per zone, then the zones as in Sets::RAW
struct Raw { std::vector<uint16_t> c; std::vector<u8> d; u32 docs = 0; };
static u32 events_of(u64 z, u64 N) { return (u32)std::min<u64>(4096, N - z * 4096); }
static void put_places(const u64* m, u64 flip, u32 all, std::vector<u8>& o) { u32 have = 0, bits = 0; for (int i = 0; i < 64; i++) { u64 y = m[i] ^ flip; if (flip && all < 64u * i + 64) y &= all <= 64u * i ? 0 : ~0ULL >> (64 - (all & 63)); for (; y; y &= y - 1) { have |= (u32)(64 * i + __builtin_ctzll(y)) << bits; for (bits += 12; bits >= 8; bits -= 8, have >>= 8) o.push_back((u8)have); } } if (bits) o.push_back((u8)have); }
static void put_raw(const u64* m, u32 c, u32 all, std::vector<u8>& o) { const u32 k = std::min(c, all - c); if (k > Sets::FEW) o.insert(o.end(), (const u8*)m, (const u8*)m + 512); else put_places(m, c <= all - c ? 0 : ~0ULL, all, o); }
int main(int argc, char** argv) {
    if (argc < 3) return 1;
    setenv("FSX_RAW_TEXT", "1", 1); const std::string dir = argv[1]; const int T = atoi(argv[2]); omp_set_num_threads(T); const double t0 = now(); Shard s; s.open(dir, false); const u64 n = s.h.n, N = s.h.ndocs, nw = (N + 63) / 64, nz = (N + 4095) / 4096, nd = (nz + Sets::PER - 1) / Sets::PER;
    typedef std::vector<std::pair<u64, u64>> Rows; const auto docs = [&](const Rows& R, u64* w) { std::vector<u32> d; for (auto& x : R) for (u64 a = x.first; a < x.second; a += 16384) { s.docs_of(a, std::min(x.second, a + 16384), d); for (u32 e : d) w[e >> 6] |= 1ULL << (e & 63); } };
    if (argc > 3) { Sets S; S.open(dir, false, s); u64 bad = 0; const u64 K = std::min<u64>(S.h->ntop, atoi(argv[3]) > 1 ? atoi(argv[3]) : 600); std::vector<u64> kinds(4 * 5, 0);
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : bad)
        for (u64 i = 0; i < K; i++) { const StTop& x = S.top[i * S.h->ntop / K]; std::vector<u64> w(nz * 64, 0); docs({{x.lo, x.hi}}, w.data()); const Sets::View v = S.view(x.set); u64 c = 0, wrong = 0, m[64]; for (u64 z = 0; z < nz; z++) { Sets::View::At a; v.find(z, a); v.get(a, z, m); wrong += memcmp(m, &w[z * 64], 512) != 0 || ones(m) != v.count(z); c += v.count(z); } bad += wrong || c != x.docs || c != v.docs; }
        printf("%lu of %lu frequent strings checked, %lu wrong\n", K, S.h->ntop, bad); return bad != 0; }
    const u64 TOP = std::max<u64>(n / (getenv("SET_TOP") ? atoll(getenv("SET_TOP")) : 200000), 1024); struct Node { u64 lo, hi, lo1, hi1; }; std::vector<Node> v;  // lo1, hi1: rows of the string without its first byte
    if (s.HT) {
#pragma omp parallel for schedule(dynamic, 65536)
        for (u64 i = 0; i < s.HT->nslots; i++) { const HtSlot& z = s.HS[i]; if (!z.a || (((z.a & 255) << 28) | (z.b >> 36)) < TOP) continue; std::string t; s.text.copy(z.b & ((1ULL << 36) - 1), (z.a >> 21) & 8191, t); Node x{0, n, 0, n}; for (size_t k = t.size(); k-- > 0 && x.lo < x.hi;) { x.lo1 = x.lo; x.hi1 = x.hi; s.bstep((u8)t[k], x.lo, x.hi); } if (t.find_first_of("\xff\xfa", 1) != std::string::npos) x.lo1 = x.hi1 = 0;  // the rest lies in the next event
#pragma omp critical
            v.push_back(x); } }
    std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.lo != b.lo ? a.lo < b.lo : a.hi > b.hi; }); v.erase(std::unique(v.begin(), v.end(), [](auto& a, auto& b) { return a.lo == b.lo && a.hi == b.hi; }), v.end()); const size_t m = v.size(); const double t1 = now();
    std::vector<int> up(m, -1), suf(m, -1); std::vector<Rows> own(m); std::vector<u64> big; { std::vector<std::vector<int>> sub(m); std::vector<int> st;  // longer strings lie inside shorter ones: every row is read once
        for (size_t i = 0; i < m; i++) { while (!st.empty() && v[st.back()].hi <= v[i].lo) st.pop_back(); if (!st.empty()) sub[up[i] = st.back()].push_back((int)i); st.push_back((int)i); const auto e = std::lower_bound(v.begin(), v.end(), v[i], [&](const Node& a, const Node& b) { return a.lo != b.lo1 ? a.lo < b.lo1 : a.hi > b.hi1; }); if (e != v.end() && e->lo == v[i].lo1 && e->hi == v[i].hi1) suf[i] = (int)(e - v.begin()); }
        for (size_t i = 0; i < m; i++) { u64 at = v[i].lo, c = 0; const auto gap = [&](u64 e) { if (at < e) { own[i].push_back({at, e}); c += e - at; } }; for (int k : sub[i]) { gap(v[k].lo); at = v[k].hi; } gap(v[i].hi); if (c > (1 << 25)) big.push_back(i); } }
    // the events of every string, longer ones first
    std::vector<Raw> raw(m); const auto pack = [&](const u64* w, Raw& o) { o.c.assign(nz, 0); o.docs = 0; o.d.clear(); for (u64 z = 0; z < nz; z++) if (const u32 c = ones(w + z * 64)) { o.c[z] = (uint16_t)c; o.docs += c; put_raw(w + z * 64, c, events_of(z, N), o.d); } o.d.shrink_to_fit(); };
    const auto add = [&](const Raw& r, u64* w) { u64 at = 0, x[64]; std::vector<u8> pad; for (u64 z = 0; z < nz; z++) if (const u32 c = r.c[z]) { const u32 b = Sets::raw_bytes(c, events_of(z, N)); u8 t[600] = {}; memcpy(t, &r.d[at], b); Sets::raw(t, c, events_of(z, N), x); at += b; for (int i = 0; i < 64; i++) w[z * 64 + i] |= x[i]; } };
    std::vector<Raw> first(m); for (u64 i : big) { auto o = EvSet::get(N); Sets::fill(s, own[i], *o, T); pack(o->w.data(), first[i]); own[i].clear(); o->clear(T); }
    {   std::vector<std::atomic<int>> wait(m); std::vector<std::vector<int>> sub(m); for (size_t i = 0; i < m; i++) wait[i] = 0; for (size_t i = 0; i < m; i++) if (up[i] >= 0) { wait[up[i]]++; sub[up[i]].push_back((int)i); } std::vector<int> ready; for (size_t i = 0; i < m; i++) if (!wait[i]) ready.push_back((int)i); std::atomic<size_t> left{m}; std::mutex mu;
#pragma omp parallel
        { std::vector<u64> w(nz * 64); while (left) { int i = -1; { std::lock_guard<std::mutex> l(mu); if (!ready.empty()) { i = ready.back(); ready.pop_back(); } } if (i < 0) { usleep(100); continue; }
              std::fill(w.begin(), w.end(), 0); docs(own[i], w.data()); if (!first[i].c.empty()) { add(first[i], w.data()); first[i] = Raw(); } for (int k : sub[i]) add(raw[k], w.data()); pack(w.data(), raw[i]); if (up[i] >= 0 && --wait[up[i]] == 0) { std::lock_guard<std::mutex> l(mu); ready.push_back(up[i]); } left--; } } }
    const double t2 = now(); std::vector<int> to(m); { std::vector<std::pair<u64, int>> k(m);
#pragma omp parallel for schedule(dynamic, 16)
        for (size_t i = 0; i < m; i++) { u64 h = raw[i].docs; for (u64 z = 0; z + 4 <= nz; z += 4) { u64 x; memcpy(&x, &raw[i].c[z], 8); h = ht_mix(h, x); } for (size_t j = 0; j + 8 <= raw[i].d.size(); j += 8) { u64 x; memcpy(&x, &raw[i].d[j], 8); h = ht_mix(h, x); } k[i] = {h, (int)i}; }
        std::sort(k.begin(), k.end()); for (size_t i = 0; i < m; i++) { const int b = k[i].second, a = i && k[i].first == k[i - 1].first ? to[k[i - 1].second] : b; to[b] = a != b && raw[a].c == raw[b].c && raw[a].d == raw[b].d ? a : b; } }
    std::vector<int> ord; for (size_t i = 0; i < m; i++) if (to[i] == (int)i) ord.push_back((int)i); std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return raw[a].docs > raw[b].docs; }); const size_t K = ord.size(); std::vector<u32> num(m); for (size_t i = 0; i < K; i++) num[ord[i]] = (u32)i;
    // which set to refer to: the shorter strings inside it, a few steps away; a step has to save 40% to 65% of the bytes, as it takes about 0.1 us per zone
    std::vector<int> ref(m, -1), deep(m, 0);
    for (int i : ord) { std::vector<int> q{i}, o; for (size_t k = 0; k < q.size() && o.size() < 24; k++) for (int y : {up[q[k]], suf[q[k]]}) if (y >= 0 && std::find(q.begin(), q.end(), y) == q.end()) { q.push_back(y); if (const int t = to[y]; t != i && deep[t] < (int)Sets::DEPTH && raw[t].docs > raw[i].docs && std::find(o.begin(), o.end(), t) == o.end()) o.push_back(t); }
        std::vector<double> b(o.size()); const uint16_t* a = raw[i].c.data();
#pragma omp parallel for schedule(static) if (nz > 1000)
        for (size_t k = 0; k < o.size(); k++) { const uint16_t* p = raw[o[k]].c.data(); u64 t = 0; for (u64 z = 0; z < nz; z++) { const int c = a[z], P = p[z], f = std::min(c, 4096 - c), r = f > (int)Sets::FEW ? 512 : (3 * f + 1) / 2, l = (3 * (P - c) + 1) / 2, x = (P + 7) / 8, e = std::min(r, std::min(l, x)); t += c ? e : 0; } b[k] = (double)t; }
        double best = (double)raw[i].d.size(); for (size_t k = 0; k < o.size(); k++) if (const double x = b[k] * (1.7 + 0.6 * deep[o[k]]); x < best) { best = x; ref[i] = o[k]; } if (ref[i] >= 0) deep[i] = deep[ref[i]] + 1; }
    const double t3 = now(); const std::string out = dir + "/sets.bin"; const int fd = open((out + ".tmp").c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644); if (fd < 0) throw std::runtime_error("cannot write " + out);
    const auto put = [&](const void* p, u64 k, u64 o) { while (k) { const ssize_t w = pwrite(fd, p, std::min<u64>(k, 1 << 30), o); if (w <= 0) { perror("write"); exit(1); } p = (const u8*)p + w; k -= w; o += w; } }; const auto line = [](u64 x) { return (x + 63) / 64 * 64; };
    StHeader h{ST_MAGIC, n, N, m, K, 0, 0, 0, 0}; h.at_sets = line(sizeof h + m * sizeof(StTop)); h.at_dir = line(h.at_sets + K * sizeof(StSet)); h.at_data = line(h.at_dir + K * nd * sizeof(StDir)); std::vector<StTop> top(m); std::vector<StSet> st(K); for (size_t i = 0; i < m; i++) top[i] = {v[i].lo, v[i].hi, num[to[i]], raw[i].docs}; u64 e = 0; std::atomic<u64> bad{0}; u64 depth[8] = {};
    for (size_t a = 0; a < K; a += 1024) { const size_t k = std::min<size_t>(1024, K - a); std::vector<std::vector<u8>> o(k); std::vector<std::vector<StDir>> dr(k);
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t j = 0; j < k; j++) { const int i = ord[a + j], r = ref[i]; const Raw &x = raw[i], *y = r < 0 ? nullptr : &raw[r]; auto& b = o[j]; auto& d = dr[j]; d.assign(nd, StDir{}); u64 ax = 0, ay = 0, mx[64], my[64]; const auto get = [&](const Raw& q, u64& at, u64 z, u64* w) { u8 t[600] = {}; const u32 l = Sets::raw_bytes(q.c[z], events_of(z, N)); if (l) memcpy(t, &q.d[at], l); at += l; Sets::raw(t, q.c[z], events_of(z, N), w); };
            for (u64 z = 0; z < nz; z++) { StDir& g = d[z / Sets::PER]; if (z % Sets::PER == 0) g.at = (u32)b.size(); const u32 all = events_of(z, N), c = x.c[z], P = y ? y->c[z] : 0; get(x, ax, z, mx); if (y) get(*y, ay, z, my); if (!c) continue; u32 kind = Sets::RAW, size = Sets::raw_bytes(c, all); if (y) { if (P == c) { kind = Sets::SAME; size = 0; } else for (u32 q : {Sets::LESS, Sets::BITS}) if (const u32 l = Sets::bytes(c | q << 13, P, all); l < size) { size = l; kind = q; } }
                g.e[z % Sets::PER] = (uint16_t)(c | kind << 13); const size_t b0 = b.size(); if (kind != Sets::RAW) for (int q = 0; q < 64; q++) if (mx[q] & ~my[q]) bad++;
                if (kind == Sets::RAW) put_raw(mx, c, all, b); else if (kind == Sets::LESS) { for (int q = 0; q < 64; q++) my[q] &= ~mx[q]; put_places(my, 0, all, b); }
                else if (kind == Sets::BITS) { u64 at = 0; b.resize(b0 + size + 16, 0); for (int q = 0; q < 64; q++) if (my[q]) { const u64 t = _pext_u64(mx[q], my[q]); u8* w = &b[b0 + (at >> 3)]; u64 u; memcpy(&u, w, 8); u |= t << (at & 7); memcpy(w, &u, 8); if (at & 7) w[8] |= (u8)(t >> (64 - (at & 7))); at += __builtin_popcountll(my[q]); } b.resize(b0 + size); }
                if (b.size() != b0 + size) bad++; } if (b.size() >> 32) bad++; }
        for (size_t j = 0; j < k; j++) { const int i = ord[a + j]; st[a + j] = {e, ref[i] < 0 ? Sets::NOREF : num[ref[i]], raw[i].docs}; depth[deep[i]]++; put(dr[j].data(), nd * sizeof(StDir), h.at_dir + (a + j) * nd * sizeof(StDir)); put(o[j].data(), o[j].size(), h.at_data + e); e += o[j].size(); } }
    if (bad) { fprintf(stderr, "%lu wrong zones\n", bad.load()); return 1; } const char pad[640] = {}; put(pad, 640, h.at_data + e); h.bytes = h.at_data + e + 640; put(top.data(), m * sizeof(StTop), sizeof h); put(st.data(), K * sizeof(StSet), h.at_sets); put(&h, sizeof h, 0); if (close(fd) || rename((out + ".tmp").c_str(), out.c_str())) { perror("rename"); return 1; }
    printf("{\"set_bytes\": %lu, \"strings\": %zu, \"sets\": %zu, \"steps\": [%lu, %lu, %lu, %lu], \"tree_s\": %.1f, \"events_s\": %.1f, \"choose_s\": %.1f, \"seconds\": %.1f}\n", h.bytes, m, K, depth[0], depth[1], depth[2], depth[3], t1 - t0, t2 - t1, t3 - t2, now() - t0);
}
