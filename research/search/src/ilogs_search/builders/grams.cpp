// ilogs_grams SHARD THREADS [check | best | best check]: writes grams.bin (grams.hpp); check: compares some zones of it
// with the text; best: writes best.bin, the same lists over the best events of every classifier, in the order of
// their scores (struct Best in gate.hpp).
// Options: PART (bytes per part of an event, 4096)
#include "query.hpp"
#include "builders.hpp"
#include <fcntl.h>
using namespace ilogs_search;

struct Options {
    u64 part = option("PART", 4096);
};

// gkey of the 3 bytes at every place of p[0, n), 64 at a time; 64 bytes after p + n and k + n are touched
static void all_keys(const u8* p, u64 n, u8* cls, u32* k) {
    const __m512i low = _mm512_loadu_si512(GMAP.c), high = _mm512_loadu_si512(GMAP.c + 64), rare = _mm512_set1_epi8(63);
    static_assert(GMAP.c[128] == 63 && GMAP.c[255] == 63);
    for (u64 i = 0; i < n + 2; i += 64) {
        const __m512i x = _mm512_loadu_si512(p + i);
        _mm512_storeu_si512(cls + i,
                            _mm512_mask_mov_epi8(_mm512_permutex2var_epi8(low, x, high), _mm512_movepi8_mask(x), rare));
    }
    const auto wide = [&](u64 i) {
        return _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(cls + i)));
    };
    for (u64 i = 0; i < n; i += 16)
        _mm512_storeu_si512(
            k + i, _mm512_or_si512(_mm512_or_si512(_mm512_slli_epi32(wide(i), 12), _mm512_slli_epi32(wide(i + 1), 6)),
                                   wide(i + 2)));
}

// the distinct keys of every part of event d: f(part, keys, how many)
struct Reader {
    const Shard& s;
    const std::vector<u32>& ev;
    const u64 part;
    std::string own, cls;
    std::vector<u8> seen;  // per key the last part that had it, as a number from 1 to 255
    std::vector<u32> all, keys;
    u8 turn = 0;
    Reader(const Shard& s, const std::vector<u32>& ev, u64 part) : s(s), ev(ev), part(part), seen(GKEYS) {}
    u64 len(u64 d) const { return (d + 1 < s.h.ndocs ? s.doc_start[d + 1] : s.h.n - 1) - s.doc_start[d] - 1; }
    template <class F> void of(u64 d, F f) {
        if (!ev.empty())
            d = ev[d];
        const u64 L = len(d);
        u32 n;
        u64 step;
        gparts(L, part, n, step);
        own.clear();
        s.text.copy(s.doc_start[d] + 1, L, own);
        own.append(128, '\0');
        const u64 places = L < 3 ? 0 : L - 2;
        for (u32 i = 0; i < n; i++) {
            const u64 e = std::min(places, i + 1 == n ? L : i * step + step + OVER - 2), a = std::min(i * step, e);
            // the keys of one part at a time: those of a whole event of 100 MB took 1 GB, for each thread
            if (keys.size() < e - a + 1) {
                keys.resize(2 * (e - a) + 1);
                all.resize(2 * (e - a) + 64);
                cls.resize(2 * (e - a) + 256);
            }
            all_keys((const u8*)own.data() + a, e - a, (u8*)cls.data(), all.data());
            if (!++turn) {
                std::fill(seen.begin(), seen.end(), 0);
                turn = 1;
            }
            u32 m = 0;
            for (u64 j = a; j < e; j++) {
                const u32 k = all[j - a];
                keys[m] = k;
                m += seen[k] != turn;
                seen[k] = turn;
            }
            f(i, keys.data(), m);
        }
    }
};

// the lists of one zone: its keys in order, where the list of each starts in d (units of 2 bytes, and in the bits
// from FORM on the form), and the lists
struct ZoneLists {
    static constexpr u32 FORM = 28, AT = (1u << FORM) - 1;
    std::vector<u32> key, off;
    std::vector<u8> d;
};

// the n parts q of a zone that have a key, in the smallest form (grams.hpp); of two forms of the same size the one that
// is read faster
static Grams::Form put_list(const u16* q, u32 n, std::vector<u8>& d) {
    const size_t at = d.size();
    if (n <= 16) {
        d.resize(at + (3 * n + 3) / 4 * 2, 0);
        for (u32 i = 0; i < (d.size() - at) * 2 / 3; i++) {
            const u32 v = (u32)q[std::min(i, n - 1)] << (i & 1) * 4;
            d[at + (i * 12 >> 3)] |= (u8)v;
            d[at + (i * 12 >> 3) + 1] |= (u8)(v >> 8);
        }
        return Grams::FEW;
    }
    u64 m[GW] = {}, k[8] = {};
    for (u32 i = 0; i < n; i++) {
        m[q[i] >> 6] |= 1ULL << (q[i] & 63);
        k[q[i] >> 9] |= 1ULL << (q[i] >> 3 & 63);
    }
    u32 some = 0;
    for (u64 x : k)
        some += __builtin_popcountll(x);
    const __m512i which = _mm512_loadu_si512(k);
    const u64 top = _mm512_test_epi8_mask(which, which);
    const u32 tops = 8 + (u32)__builtin_popcountll(top);
    // forms of the same size: the first of these
    const std::pair<Grams::Form, u32> all[] = {{Grams::ALL, 512},
                                               {Grams::BYTES, tops + some},
                                               {Grams::WORDS, 8 + WordPlaces::bytes(n)},
                                               {Grams::PLACES, tops + BytePlaces::bytes(n)}};
    auto best = all[0];
    for (auto& x : all)
        if ((x.second + 1) / 2 < (best.second + 1) / 2)
            best = x;
    d.resize(at + 512 + 64, 0);
    u8* o = &d[at];
    const auto put = [&](const void* from) {  // the bytes that are not 0 of 64
        const __m512i x = _mm512_loadu_si512(from);
        const __mmask64 some = _mm512_test_epi8_mask(x, x);
        const u32 n = (u32)__builtin_popcountll(some);
        _mm512_mask_storeu_epi8(o, _bzhi_u64(~0ULL, n), _mm512_maskz_compress_epi8(some, x));
        o += n;
    };
    if (best.first == Grams::ALL)
        memcpy(o, m, 512);
    else if (best.first == Grams::WORDS) {
        const u64 w = WordPlaces::which(m);
        memcpy(o, &w, 8);
        WordPlaces::put(m, w, o + 8);
    } else {
        memcpy(o, &top, 8);
        o += 8;
        put(k);
        if (best.first == Grams::PLACES)
            BytePlaces::put(m, n, o);
        else
            for (u32 i = 0; i < GW; i += 8)
                put(m + i);
    }
    d.resize(at + (best.second + 1) / 2 * 2);
    return best.first;
}

struct GramsBuilder {
    const Shard& s;
    const int T;
    const u64 PART;
    const bool best;
    std::vector<u32> ev;      // best: the events in the order of the file, else empty (all events in their order)
    std::vector<BestOf> of;   // best: the classifiers with their ranges of events and zones
    u64 N = 0;                // events in the file
    std::vector<u32> first;   // first event of every zone
    std::vector<u64> starts;  // per zone: a bit for the first part of every event
    u64 nz = 0;
    std::vector<ZoneLists> zs;
    std::vector<std::vector<u32>> df;  // per thread, per key: its parts
    std::vector<GrKey> K;
    u64 at_first = 0, at_start = 0, at_of = 0, bytes = 0;

    GramsBuilder(const Shard& s, int threads, const Options& opt, bool best)
        : s(s), T(threads), PART(opt.part), best(best) {}

    // zones: events in order, as many as have GZ parts together; a classifier starts a new zone
    void cut_zones() {
        Reader r(s, ev, PART);
        u32 at = GZ;
        size_t c = 0;
        // the parts of the next events are looked up by all threads, as their places in memory lie far apart (best)
        constexpr u64 SOME = 1 << 20;
        std::vector<std::pair<u32, u64>> parts(std::min(N, SOME));
        for (u64 d = 0; d < N; d++) {
            if (d % SOME == 0) {
                const u64 m = std::min(SOME, N - d);
#pragma omp parallel for schedule(static)
                for (u64 i = 0; i < m; i++)
                    gparts(r.len(best ? ev[d + i] : d + i), PART, parts[i].first, parts[i].second);
            }
            const auto [n, st] = parts[d % SOME];
            const bool turn = c < of.size() && of[c].o0 == d;
            if (turn) {
                of[c].z0 = first.size();
                if (c)
                    of[c - 1].z1 = first.size();
                c++;
            }
            if (at + n > GZ || turn) {
                first.push_back((u32)d);
                starts.resize(starts.size() + GW, 0);
                at = 0;
            }
            starts[starts.size() - GW + (at >> 6)] |= 1ULL << (at & 63);
            at += n;
        }
        nz = first.size();
        if (best)
            of.back().z1 = nz;
        first.push_back((u32)N);
    }

    // 128 zones of the file `name` against the text; returns how many entries are wrong
    u64 check(const std::string& dir, const char* name) const {
        Grams g;
        g.open(dir, false, N, name);
        u64 bad = 0, n = 0;
        const int S = (int)std::min<u64>(nz, 128);
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : bad, n)
        for (int i = 0; i < S; i++) {
            const u64 z = i == S - 1 ? nz - 1 : nz * i / S;
            Reader r(s, ev, g.h->part);
            std::vector<std::vector<u32>> want(GKEYS);
            bad += g.h->part == PART && (first[z] != g.first[z] || memcmp(&starts[z * GW], g.starts + z * GW, GW * 8));
            u32 at = 0, last = 0;
            for (u64 d = first[z]; d < first[z + 1]; d++, at += last + 1)
                r.of(d, [&](u32 i, const u32* keys, u32 m) {
                    last = i;
                    for (u32 j = 0; j < m; j++)
                        want[keys[j]].push_back(at + i);
                });
            for (u32 k = 0; k < GKEYS; k++) {
                u64 m[GW] = {};
                if (g.k[k].df) {
                    auto c = g.cur(k);
                    u32 b;
                    const u8* p = Grams::at(c, z, b);
                    if (b)
                        Grams::set(p, b, m);
                }
                u64 c = 0;
                for (u64 x : m)
                    c += __builtin_popcountll(x);
                bad += c != want[k].size();
                for (u32 d : want[k])
                    bad += !(m[d >> 6] >> (d & 63) & 1);
                n += c;
            }
        }
        printf("%d zones, %lu entries checked, %lu wrong\n", S, n, bad);
        return bad;
    }

    // every zone is read once: (key, part) pairs, sorted by counting, first by the high half of the key and then every
    // such group by the low half, so that both stay in the cache; then one list per key
    void read_zones() {
        constexpr u32 HALF = 512;
        static_assert(HALF * HALF == GKEYS);
        zs.resize(nz);
        df.resize(T);
#pragma omp parallel num_threads(T)
        {
            Reader r(s, ev, PART);
            auto& my = df[omp_get_thread_num()];
            my.assign(GKEYS, 0);
            // per high half, a pair for each of its keys in each part of the zone. That is room for the most that there
            // can be: addresses, of which only what is used takes memory
            constexpr u64 MOST = (u64)GZ * HALF, ROOM = HALF * MOST * sizeof(u32);
            u32* const pairs =
                (u32*)mmap(nullptr, ROOM, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (pairs == MAP_FAILED)
                throw std::runtime_error("grams: no memory");
            Items<u16> docs;
            std::vector<u8> d;
#pragma omp for schedule(dynamic, 1)
            for (u64 z = 0; z < nz; z++) {
                u32 base = 0, last = 0, n_of[HALF] = {};
                for (u64 d = first[z]; d < first[z + 1]; d++, base += last + 1)
                    r.of(d, [&](u32 i, const u32* keys, u32 m) {
                        last = i;
                        for (u32 j = 0; j < m; j++) {
                            const u32 h = keys[j] / HALF;
                            pairs[h * MOST + n_of[h]++] = (keys[j] % HALF) << 16 | (base + i);
                        }
                    });
                ZoneLists& o = zs[z];
                d.clear();
                for (u32 h = 0; h < HALF; h++) {
                    const u32* const p = pairs + h * MOST;
                    const u32 many = n_of[h];
                    u32 at[HALF + 1] = {};
                    for (u32 i = 0; i < many; i++)
                        at[(p[i] >> 16) + 1]++;
                    for (u32 k = 0; k < HALF; k++)
                        at[k + 1] += at[k];
                    docs.resize(many);
                    for (u32 i = 0; i < many; i++)
                        docs[at[p[i] >> 16]++] = (u16)p[i];  // at: now the end of each key
                    for (u32 k = 0, i = 0; k < HALF; i = at[k++])
                        if (const u32 n = at[k] - i) {
                            my[h * HALF + k] += n;
                            o.key.push_back(h * HALF + k);
                            const u32 at = (u32)(d.size() / 2);
                            o.off.push_back(at | (u32)put_list(&docs[i], n, d) << ZoneLists::FORM);
                        }
                }
                o.off.push_back((u32)(d.size() / 2));
                o.key.shrink_to_fit();
                o.off.shrink_to_fit();
                o.d.assign(d.begin(), d.end());
            }
            munmap(pairs, ROOM);
        }
    }

    // bytes of the directory of key k: the places of its lists in all zones (a key in most zones), or in those that
    // have one, with their numbers
    u64 dir_bytes(u32 k) const {
        return K[k].zones == DENSE ? sizeof(GrPlaces) * GrPlaces::lines(nz)
                                   : sizeof(GrPlaces) * GrPlaces::lines(K[k].zones) +
                                         Grams::Numbers::bytes(K[k].zones, Grams::wide(nz));
    }

    // where every key and every other part of the file starts
    void lay_out() {
        K.resize(GKEYS);
        std::vector<u32> nzk(GKEYS, 0);  // zones per key
        std::vector<u64> by(GKEYS, 0);   // bytes of its lists
        for (auto& z : zs)
            for (size_t i = 0; i < z.key.size(); i++) {
                nzk[z.key[i]]++;
                by[z.key[i]] += 2 * ((z.off[i + 1] & ZoneLists::AT) - (z.off[i] & ZoneLists::AT));
            }
        u64 at = sizeof(GrHeader) + GKEYS * sizeof(GrKey);
        at_first = at;
        at += (first.size() * 4 + 63) / 64 * 64;
        at_start = at;
        at += starts.size() * 8;
        for (u32 k = 0; k < GKEYS; k++) {
            u32 c = 0;
            for (auto& x : df)
                c += x[k];
            const bool dense = (u64)nzk[k] * 3 > nz * 2;
            K[k] = {at, c, dense ? DENSE : nzk[k]};
            if (by[k] / 2 >> 32)
                throw std::runtime_error("grams: too many zones");
            if (!c)
                continue;
            at += dir_bytes(k) + (by[k] + 3) / 4 * 4;
        }
        at_of = at;
        at += best ? 16 + of.size() * sizeof(BestOf) : 0;
        bytes = at + 64;  // Grams::spread may read past the last list
    }

    // keys [a, b) as they are in the file: per key its directory, then its lists of all zones in order
    std::vector<u8> key_range(u32 a, u32 b) const {
        const u64 base = K[a].at, end = b < GKEYS ? K[b].at : at_of;
        std::vector<u8> o(end - base, 0);
        if (end == base)
            return o;
        std::vector<u32> n(b - a, 0),
            pos(b - a, 0);  // per key: its zones so far (dense: all zones), where their lists end
        const auto list = [&](u32 k, u32 units, u32 form) {  // of the next zone; form: 0 if it has none
            GrPlaces& l = ((GrPlaces*)&o[K[k].at - base])[n[k - a] / GrPlaces::PER];
            const u32 i = n[k - a]++ % GrPlaces::PER;
            if (!i)
                l.base = pos[k - a];
            l.at[i] = (u16)(pos[k - a] - l.base) | (u16)(form << GrPlaces::FORM);
            pos[k - a] += units;
            l.at[i + 1] = (u16)(pos[k - a] - l.base);
        };
        for (u64 z = 0; z < nz; z++) {
            const ZoneLists& x = zs[z];
            for (size_t i = std::lower_bound(x.key.begin(), x.key.end(), a) - x.key.begin();
                 i < x.key.size() && x.key[i] < b; i++) {
                const u32 k = x.key[i], j = k - a, from = x.off[i] & ZoneLists::AT,
                          units = (x.off[i + 1] & ZoneLists::AT) - from;
                u8* q = &o[K[k].at - base];
                if (K[k].zones == DENSE) {
                    while (n[j] < z)
                        list(k, 0, 0);
                } else {
                    u8* const numbers = q + sizeof(GrPlaces) * GrPlaces::lines(K[k].zones);
                    if (Grams::wide(nz))
                        ((u32*)numbers)[n[j]] = (u32)z;
                    else
                        ((u16*)numbers)[n[j]] = (u16)z;
                }
                memcpy(q + dir_bytes(k) + 2 * (u64)pos[j], &x.d[2 * (u64)from], 2 * units);
                list(k, units, x.off[i] >> ZoneLists::FORM);
            }
        }
        for (u32 k = a; k < b; k++)
            while (K[k].df && K[k].zones == DENSE && n[k - a] < nz)
                list(k, 0, 0);
        return o;
    }

    void write(const std::string& out) const {
        const FilePieces file(out, bytes);
        const auto put = [&](const void* p, u64 n, u64 o) {
            file.put(p, n, o);
        };
        const GrHeader h{GR_MAGIC, N, nz, bytes, PART, at_first, at_start, best ? at_of : 0};
        if (best) {
            const u64 x[2] = {s.h.ndocs, of.size()};
            put(x, 16, at_of);
            put(of.data(), of.size() * sizeof(BestOf), at_of + 16);
        }
        put(first.data(), first.size() * 4, at_first);
        put(starts.data(), starts.size() * 8, at_start);
        put(&h, sizeof h, 0);
        put(K.data(), GKEYS * sizeof(GrKey), sizeof h);
        // ranges of keys with about 32 MB each, written one by one
        std::vector<u32> cut{0};
        for (u32 k = 0; k < GKEYS; k++)
            if (K[k].at - K[cut.back()].at > (32u << 20))
                cut.push_back(k);
        cut.push_back(GKEYS);
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
        for (size_t c = 0; c < cut.size() - 1; c++) {
            const std::vector<u8> o = key_range(cut[c], cut[c + 1]);
            if (!o.empty())
                put(o.data(), o.size(), K[cut[c]].at);
        }
        file.close();
    }
};

int main(int argc, char** argv) {
    if (argc < 3)
        return 1;
    const std::string dir = argv[1];
    const int T = atoi(argv[2]);
    const Options opt;
    omp_set_num_threads(T);
    Shard s;
    s.open(dir, false);
    const bool best = argc > 3 && !strcmp(argv[3], "best"), check = argc > 3 && !strcmp(argv[argc - 1], "check");
    GramsBuilder b(s, T, opt, best);
    if (best) {
        Cols c;
        c.open(dir, false, s.h.ndocs);
        b.ev = Best::events(c, b.of);
        if (b.ev.empty()) {
            printf("no scores\n");
            return 0;
        }
    }
    b.N = best ? b.ev.size() : s.h.ndocs;
    const char* name = best ? "/best.bin" : "/grams.bin";
    const double t0 = now();
    b.cut_zones();
    if (check)
        return b.check(dir, name) != 0;
    b.read_zones();
    const double t1 = now();
    b.lay_out();
    b.write(dir + name);
    printf("parts of %lu bytes, %lu zones, ", opt.part, b.nz);
    printf("grams %.2f GB, %.3fx, %.1f s (read %.1f)\n", b.bytes / 1e9, (double)b.bytes / s.h.n, now() - t0, t1 - t0);
}
