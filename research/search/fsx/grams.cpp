// fsx_grams SHARD THREADS [check | best | best check] (PART: bytes per part, 4096): writes grams.bin (grams.hpp); check: compares some zones of it with the text; best: writes best.bin,
// the same lists over the best events of every classifier, in the order of their scores (struct Best in gate.hpp)
#include "query.hpp"
#include <fcntl.h>
using namespace fsx;
// the distinct keys of every part of event d: f(part, keys)
struct Reader { const Shard& s; const std::vector<u32>& ev; const u64 part; std::string own; std::vector<u64> seen; std::vector<u32> keys; Reader(const Shard& s, const std::vector<u32>& ev, u64 part) : s(s), ev(ev), part(part), seen(GKEYS / 64) {}
    u64 len(u64 d) const { return (d + 1 < s.h.ndocs ? s.D[d + 1] : s.h.n - 1) - s.D[d] - 1; }
    template <class F> void of(u64 d, F f) { if (!ev.empty()) d = ev[d]; const u64 L = len(d); u32 n; u64 step; gparts(L, part, n, step); own.clear(); s.text.copy(s.D[d] + 1, L, own); const u8* p = (const u8*)own.data();
        for (u32 i = 0; i < n; i++) { const u64 e = i + 1 == n ? L : i * step + step + OVER; keys.clear(); for (u64 j = i * step; j + 3 <= e; j++) { const u32 k = gkey(p + j); if (!(seen[k >> 6] >> (k & 63) & 1)) { seen[k >> 6] |= 1ULL << (k & 63); keys.push_back(k); } } for (u32 k : keys) seen[k >> 6] = 0; f(i, keys); } } };
int main(int argc, char** argv) {
    if (argc < 3) return 1;
    setenv("FSX_RAW_TEXT", "1", 1); const std::string dir = argv[1]; const int T = atoi(argv[2]); omp_set_num_threads(T); Shard s; s.open(dir, false); const bool best = argc > 3 && !strcmp(argv[3], "best"), check = argc > 3 && !strcmp(argv[argc - 1], "check"); std::vector<u32> ev; std::vector<BestOf> of; if (best) { Cols c; c.open(dir, false, s.h.ndocs); ev = Best::events(c, of); if (ev.empty()) { printf("no scores\n"); return 0; } } const u64 N = best ? ev.size() : s.h.ndocs; const char* name = best ? "/best.bin" : "/grams.bin"; const double t0 = now(); const u64 PART = getenv("PART") ? atoll(getenv("PART")) : 4096;
    std::vector<u32> first; std::vector<u64> starts; { Reader r(s, ev, PART); u32 at = GZ; size_t c = 0; for (u64 d = 0; d < N; d++) { u32 n; u64 st; gparts(r.len(best ? ev[d] : d), PART, n, st); const bool turn = c < of.size() && of[c].o0 == d; if (turn) { of[c].z0 = first.size(); if (c) of[c - 1].z1 = first.size(); c++; } if (at + n > GZ || turn) { first.push_back((u32)d); starts.resize(starts.size() + GW, 0); at = 0; } starts[starts.size() - GW + (at >> 6)] |= 1ULL << (at & 63); at += n; } }
    const u64 nz = first.size(); if (best) of.back().z1 = nz; first.push_back((u32)N); if (nz > 65535) throw std::runtime_error("too many events for one segment");
    if (check) { Grams g; g.open(dir, false, N, name); u64 bad = 0, n = 0; const int S = (int)std::min<u64>(nz, 128);
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : bad, n)
        for (int i = 0; i < S; i++) { const u64 z = i == S - 1 ? nz - 1 : nz * i / S; Reader r(s, ev, g.h->part); std::vector<std::vector<u32>> want(GKEYS); bad += g.h->part == PART && (first[z] != g.first[z] || memcmp(&starts[z * GW], g.starts + z * GW, GW * 8)); u32 at = 0, last = 0; for (u64 d = first[z]; d < first[z + 1]; d++, at += last + 1) r.of(d, [&](u32 i, const std::vector<u32>& keys) { last = i; for (u32 k : keys) want[k].push_back(at + i); });
            for (u32 k = 0; k < GKEYS; k++) { u64 m[GW] = {}; if (g.k[k].df) { auto c = g.cur(k); u32 b; const u8* p = Grams::at(c, z, b); if (b) Grams::set(p, b, m); } u64 c = 0; for (u64 x : m) c += __builtin_popcountll(x); bad += c != want[k].size(); for (u32 d : want[k]) bad += !(m[d >> 6] >> (d & 63) & 1); n += c; } }
        printf("%d zones, %lu entries checked, %lu wrong\n", S, n, bad); return bad != 0; }
    struct Z { std::vector<u32> key, off; std::vector<u8> d; }; std::vector<Z> zs(nz); std::vector<std::vector<u32>> df(T);  // off: in units of 2 bytes
#pragma omp parallel num_threads(T)
    { Reader r(s, ev, PART); auto& my = df[omp_get_thread_num()]; my.assign(GKEYS, 0); std::vector<u32> cnt(GKEYS + 1), at(GKEYS + 1); std::vector<std::pair<u32, u16>> v; std::vector<u16> docs;
#pragma omp for schedule(dynamic, 1)
      for (u64 z = 0; z < nz; z++) { v.clear(); std::fill(cnt.begin(), cnt.end(), 0); u32 base = 0, last = 0; for (u64 d = first[z]; d < first[z + 1]; d++, base += last + 1) r.of(d, [&](u32 i, const std::vector<u32>& keys) { last = i; for (u32 k : keys) { v.push_back({k, (u16)(base + i)}); cnt[k]++; } });
          u32 t = 0, nk = 0; for (u32 k = 0; k < GKEYS; k++) { at[k] = t; t += cnt[k]; nk += cnt[k] > 0; } docs.resize(t); for (auto& x : v) docs[at[x.first]++] = x.second;  // at: now the end of each key
          Z& o = zs[z]; o.key.reserve(nk); o.off.reserve(nk + 1); std::vector<u8> d; d.reserve(t + t / 2);
          for (u32 k = 0; k < GKEYS; k++) if (const u32 n = cnt[k]) { my[k] += n; const u16* q = &docs[at[k] - n]; o.key.push_back(k); o.off.push_back((u32)(d.size() / 2)); u32 g[16] = {}, most = 0; for (u32 i = 0; i < n; i++) most = std::max(most, ++g[q[i] >> 8]);
              if (n <= 16) d.insert(d.end(), (const u8*)q, (const u8*)(q + n)); else if (n + 16 < 511 && most < 256) { for (u32 x : g) d.push_back((u8)x); for (u32 i = 0; i < n; i++) d.push_back((u8)q[i]); if (n & 1) d.push_back(0); } else { u64 m[GW] = {}; for (u32 i = 0; i < n; i++) m[q[i] >> 6] |= 1ULL << (q[i] & 63); d.insert(d.end(), (const u8*)m, (const u8*)(m + GW)); } }
          o.off.push_back((u32)(d.size() / 2)); o.d.assign(d.begin(), d.end()); } }
    const double t1 = now(); std::vector<GrKey> K(GKEYS); std::vector<u32> nzk(GKEYS, 0); std::vector<u64> by(GKEYS, 0); for (auto& z : zs) for (size_t i = 0; i < z.key.size(); i++) { nzk[z.key[i]]++; by[z.key[i]] += 2 * (z.off[i + 1] - z.off[i]); }
    u64 at = sizeof(GrHeader) + GKEYS * sizeof(GrKey); const u64 at_first = at; at += (first.size() * 4 + 63) / 64 * 64; const u64 at_start = at; at += starts.size() * 8; for (u32 k = 0; k < GKEYS; k++) { u32 c = 0; for (auto& x : df) c += x[k]; const bool dense = (u64)nzk[k] * 3 > nz * 2; K[k] = {at, c, dense ? DENSE : nzk[k]}; if (!c) continue; at += (dense ? 4 * (nz + 1) : 4 * ((u64)nzk[k] + 1) + 4 * ((nzk[k] + 1) / 2)) + (by[k] + 3) / 4 * 4; }
    const u64 at_of = at; at += best ? 16 + of.size() * sizeof(BestOf) : 0; const std::string out = dir + name; const int fd = open((out + ".tmp").c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644); if (fd < 0 || ftruncate(fd, at)) throw std::runtime_error("cannot write " + out); const auto put = [&](const void* p, u64 n, u64 o) { while (n) { const ssize_t w = pwrite(fd, p, std::min<u64>(n, 1 << 30), o); if (w <= 0) { perror("write"); exit(1); } p = (const u8*)p + w; n -= w; o += w; } };
    const GrHeader h{GR_MAGIC, N, nz, at, PART, at_first, at_start, best ? at_of : 0}; if (best) { const u64 x[2] = {s.h.ndocs, of.size()}; put(x, 16, at_of); put(of.data(), of.size() * sizeof(BestOf), at_of + 16); } put(first.data(), first.size() * 4, at_first); put(starts.data(), starts.size() * 8, at_start); put(&h, sizeof h, 0); put(K.data(), GKEYS * sizeof(GrKey), sizeof h);
    // ranges of keys with about 32 MB each, written one by one
    std::vector<u32> cut{0}; for (u32 k = 0; k < GKEYS; k++) if (K[k].at - K[cut.back()].at > (32u << 20)) cut.push_back(k); cut.push_back(GKEYS);
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
    for (size_t c = 0; c < cut.size() - 1; c++) { const u32 a = cut[c], b = cut[c + 1]; const u64 base = K[a].at, end = b < GKEYS ? K[b].at : at_of; if (end == base) continue; std::vector<u8> o(end - base, 0); std::vector<u32> n(b - a, 0), pos(b - a, 0), last(b - a, 0);
        const auto dir_bytes = [&](u32 k) { return K[k].zones == DENSE ? 4 * (nz + 1) : 4 * ((u64)K[k].zones + 1) + 4 * ((K[k].zones + 1) / 2); };
        for (u64 z = 0; z < nz; z++) { const Z& x = zs[z]; for (size_t i = std::lower_bound(x.key.begin(), x.key.end(), a) - x.key.begin(); i < x.key.size() && x.key[i] < b; i++) { const u32 k = x.key[i], j = k - a, len = x.off[i + 1] - x.off[i]; u8* q = &o[K[k].at - base]; u32* f = (u32*)q;
                if (K[k].zones == DENSE) { while (last[j] <= z) f[last[j]++] = pos[j]; } else { f[n[j]] = pos[j]; ((u16*)(f + K[k].zones + 1))[n[j]] = (u16)z; } memcpy(q + dir_bytes(k) + 2 * (u64)pos[j], &x.d[2 * (u64)x.off[i]], 2 * len); n[j]++; pos[j] += len; } }
        for (u32 k = a; k < b; k++) if (K[k].df) { u32* f = (u32*)&o[K[k].at - base]; if (K[k].zones == DENSE) while (last[k - a] <= nz) f[last[k - a]++] = pos[k - a]; else f[n[k - a]] = pos[k - a]; }
        put(o.data(), o.size(), base); }
    if (close(fd) || rename((out + ".tmp").c_str(), out.c_str())) { perror("rename"); return 1; }
    printf("parts of %lu bytes, %lu zones, ", PART, nz); printf("grams %.2f GB, %.3fx, %.1f s (read %.1f)\n", at / 1e9, (double)at / s.h.n, now() - t0, t1 - t0);
}
