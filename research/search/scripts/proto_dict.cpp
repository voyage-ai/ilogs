// Prototype: text as 2-byte codes of a dictionary of 65,536 strings (first 256 = the single bytes). The dictionary grows by joining the pairs of
// codes that follow each other most often and dropping the codes used least; parsing takes the longest entry. Trained on the even 4 MB windows of a
// sample, measured on the odd ones: ratio and time to decode a random 128-byte block.   proto_dict SAMPLE MAXLEN [ROUNDS]
#include <vector>
#include <string>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <chrono>
#include <random>
#include <algorithm>
#include <unordered_map>
#include <omp.h>
typedef uint8_t u8; typedef uint64_t u64; using clk = std::chrono::steady_clock;
static u64 mix(u64 x) { x *= 0x9E3779B97F4A7C15ULL; return x ^ (x >> 32); }
struct Dict {
    std::vector<std::string> s;
    std::unordered_map<u64, uint32_t> sh[8];                       // strings of 2..7 bytes by value
    std::vector<uint32_t> head; std::vector<uint32_t> nxt; u64 m;  // strings of 8+ bytes: chains by first 8 bytes, longest first
    void index() {
        for (auto& h : sh) h.clear();
        m = (1 << 18) - 1; head.assign(m + 1, ~0u); nxt.assign(s.size(), ~0u);
        std::vector<uint32_t> o; for (uint32_t i = 0; i < s.size(); i++) { if (s[i].size() >= 8) o.push_back(i); else if (s[i].size() > 1) { u64 v = 0; memcpy(&v, s[i].data(), s[i].size()); sh[s[i].size()][v] = i; } }
        std::sort(o.begin(), o.end(), [&](uint32_t a, uint32_t b) { return s[a].size() < s[b].size(); });
        for (uint32_t i : o) { u64 v; memcpy(&v, s[i].data(), 8); u64 h = mix(v) & m; nxt[i] = head[h]; head[h] = i; }
    }
    uint32_t match(const u8* p, size_t left) const {
        u64 v = 0; memcpy(&v, p, std::min<size_t>(8, left));
        if (left >= 8) for (uint32_t i = head[mix(v) & m]; i != ~0u; i = nxt[i]) if (s[i].size() <= left && !memcmp(s[i].data(), p, s[i].size())) return i;
        for (int L = (int)std::min<size_t>(7, left); L > 1; L--) { auto it = sh[L].find(v & ((1ULL << (8 * L)) - 1)); if (it != sh[L].end()) return it->second; }
        return p[0];
    }
};
int main(int c, char** v) {
    const size_t W = 4 << 20, B = 128, K = 65536; const size_t MAXL = atoi(v[2]); const int ROUNDS = c > 3 ? atoi(v[3]) : 24;
    std::vector<u8> t(256u << 20); FILE* f = fopen(v[1], "rb"); size_t n = fread(t.data(), 1, t.size(), f); fclose(f);
    std::vector<const u8*> tr, te; const size_t R = 65536;
    for (size_t w = 0; w * W < n; w++) for (size_t a = 0; a < W; a += R) (w % 2 ? te : tr).push_back(&t[w * W + a]);
    Dict d; for (int i = 0; i < 256; i++) d.s.push_back(std::string(1, (char)i)); d.index();
    auto measure = [&](const std::vector<const u8*>& S, size_t blk) { u64 k = 0;
#pragma omp parallel for schedule(dynamic, 8) reduction(+ : k)
        for (size_t i = 0; i < S.size(); i += 4) for (size_t b = 0; b < R; b += blk) for (size_t p = 0; p < blk; k++) p += d.s[d.match(S[i] + b + p, blk - p)].size();
        return (double)((S.size() + 3) / 4) * R / (2.0 * k); };
    for (int r = 0; r < ROUNDS; r++) {
        std::vector<u64> use(d.s.size(), 0); std::unordered_map<uint32_t, uint32_t> pc;
        const int T = omp_get_max_threads(), P = 64; std::vector<std::vector<std::unordered_map<uint32_t, uint32_t>>> part(T, std::vector<std::unordered_map<uint32_t, uint32_t>>(P)); std::vector<std::vector<u64>> us(T, std::vector<u64>(d.s.size(), 0));
#pragma omp parallel for schedule(dynamic, 8)
        for (size_t i = 0; i < tr.size(); i++) { auto& q = part[omp_get_thread_num()]; auto& u = us[omp_get_thread_num()]; uint32_t prev = ~0u;
            for (size_t p = 0; p < R;) { uint32_t x = d.match(tr[i] + p, R - p); u[x]++; if (prev != ~0u && d.s[prev].size() + d.s[x].size() <= MAXL) { uint32_t key = prev << 16 | x; q[mix(key) >> 5 & (P - 1)][key]++; } prev = x; p += d.s[x].size(); } }
        std::vector<std::vector<std::pair<uint32_t, uint32_t>>> top(P);
#pragma omp parallel for schedule(dynamic, 1)
        for (int k = 0; k < P; k++) { auto& a = part[0][k]; for (int x = 1; x < T; x++) for (auto& e : part[x][k]) a[e.first] += e.second; for (auto& e : a) if (e.second >= 8) top[k].push_back({e.second, e.first}); }
        for (auto& u : us) for (size_t i = 0; i < use.size(); i++) use[i] += u[i];
        std::vector<std::pair<uint32_t, uint32_t>> pairs; for (auto& x : top) pairs.insert(pairs.end(), x.begin(), x.end());
        std::sort(pairs.rbegin(), pairs.rend());
        const bool last = r + 1 == ROUNDS;  // the last round only drops and refills
        const size_t add = std::min<size_t>(pairs.size(), last ? K / 16 : std::max<size_t>(2000, d.s.size() / 3));
        std::vector<uint32_t> o; for (uint32_t i = 256; i < d.s.size(); i++) o.push_back(i);
        std::sort(o.begin(), o.end(), [&](uint32_t a, uint32_t b) { return use[a] * (d.s[a].size() - 1) > use[b] * (d.s[b].size() - 1); });
        std::vector<std::string> ns(d.s.begin(), d.s.begin() + 256); std::unordered_map<std::string, int> seen;
        const size_t keep = std::min(o.size(), K - 256 - add); for (size_t i = 0; i < keep; i++) if (use[o[i]]) { ns.push_back(d.s[o[i]]); seen[d.s[o[i]]] = 1; }
        for (size_t i = 0; i < pairs.size() && ns.size() < std::min(K, keep + 256 + add); i++) { std::string s = d.s[pairs[i].second >> 16] + d.s[pairs[i].second & 65535]; if (!seen.count(s)) { seen[s] = 1; ns.push_back(s); } }
        d.s = ns; d.index();
        if (r % 8 == 7 || last) { printf("  round %2d entries %6zu ratio train %.2f held-out %.2f\n", r + 1, d.s.size(), measure(tr, R), measure(te, R)); fflush(stdout); }
    }
    size_t pool = 0, lng = 0; for (auto& s : d.s) { pool += s.size(); lng += s.size() > 16; }
    // decode: 8-byte entry (offset, length) + string pool; always copy 16 bytes, more only for long entries
    std::vector<u8> po(pool + 64); std::vector<std::pair<uint32_t, uint32_t>> en(d.s.size()); { size_t a = 0; for (size_t i = 0; i < d.s.size(); i++) { memcpy(&po[a], d.s[i].data(), d.s[i].size()); en[i] = {(uint32_t)a, (uint32_t)d.s[i].size()}; a += d.s[i].size(); } }
    std::vector<uint16_t> code; std::vector<uint32_t> off;
    for (size_t i = 0; i < te.size(); i++) for (size_t b = 0; b < R; b += B) { off.push_back(code.size()); for (size_t p = 0; p < B;) { uint32_t x = d.match(te[i] + b + p, B - p); code.push_back(x); p += d.s[x].size(); } } off.push_back(code.size());
    auto dec = [&](size_t k, u8* o) { u8* s = o; for (uint32_t j = off[k]; j < off[k + 1]; j++) { auto e = en[code[j]]; memcpy(o, &po[e.first], 16); if (e.second > 16) memcpy(o + 16, &po[e.first + 16], e.second - 16); o += e.second; } return o - s; };
    u8 buf[512]; for (size_t k = 0; k + 1 < off.size(); k += 7) if (dec(k, buf) != B || memcmp(buf, te[k / (R / B)] + k % (R / B) * B, B)) { puts("BAD"); return 1; }
    std::mt19937_64 rr(1); const int Q = 3000000; std::vector<uint32_t> q(Q); for (auto& x : q) x = rr() % (off.size() - 1); volatile size_t z = 0; auto t0 = clk::now(); for (uint32_t k : q) z += dec(k, buf);
    printf("max length %zu: %zu entries over 16 bytes, table %zu KB; blocks of 128 B: ratio %.2f, with 2-byte offsets %.2f; random block decode %.0f ns\n", MAXL, lng, (pool + en.size() * 8) >> 10, (double)te.size() * R / (2.0 * code.size()), (double)te.size() * R / (2.0 * code.size() + 2.0 * off.size()), std::chrono::duration<double>(clk::now() - t0).count() / Q * 1e9);
}
