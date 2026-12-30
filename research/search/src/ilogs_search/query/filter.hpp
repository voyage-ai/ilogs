// The filter of a query: And, Or and Not over tests of one field (Filt), and the deleted events (Dead). A filter
// answers per event (test), per zone of 4096 events (zone_may, zone_all) and as bits (mask, bits).
#pragma once
#include "index/fields.hpp"
#include "index/runs.hpp"
#include "query/scratch.hpp"

namespace ilogs_search {

struct Dead {
    std::vector<u64> bits;
    std::vector<u32> list;
    bool has(u64 d) const { return bits[d >> 6] >> (d & 63) & 1; }
};  // deleted events of a segment
struct Filt {
    const Dead* dead = nullptr;  // only on the outermost filter
    enum K { ALL, AND, OR, NOT, SET, RANGE } k = ALL;
    std::vector<Filt> sub;
    const Col* col = nullptr;
    const Array<std::pair<u64, u64>>* zone = nullptr;
    std::vector<u8> lut;
    u64 zmask = 0, lo = 0, hi = ~0ULL;
    std::vector<u32> also;
    bool len = false;
    const Runs* runs = nullptr;
    const Runs::List* list = nullptr;
    const Array<Runs::Far>* far = nullptr;
    const u64* D = nullptr;
    u64 nd = 0, end = 0;
    u64 d0 = 0, d1 = ~0ULL;
    double est = 1;
    std::vector<u32> codes /* those of lut */;
    const u64* one = nullptr;
    bool test(u64 d) const {
        if (dead && dead->has(d))
            return false;
        switch (k) {
        case ALL:
            return true;
        case AND:
            for (auto& s : sub)
                if (!s.test(d))
                    return false;
            return true;
        case OR:
            for (auto& s : sub)
                if (s.test(d))
                    return true;
            return false;
        case NOT:
            return !sub[0].test(d);
        case SET:
            return (one ? one[d >> 6] >> (d & 63) & 1 : lut[col->at(d)]) ||
                   (!also.empty() && std::binary_search(also.begin(), also.end(), (u32)d));
        default: {
            const u64 x = len ? (d + 1 < nd ? D[d + 1] : end) - D[d] - 1 : col->at(d);
            return x >= lo && x <= hi;
        }
        }
    }
    // on a disk: what test(d) reads
    void ask(u64 d) const {
        if (k == RANGE)
            hint(len ? (const void*)(D + d) : (const void*)(col->p + d * col->w));
        else if (k == SET)
            hint(one ? (const void*)(one + d / 64) : (const void*)(col->p + d * col->w));
        for (auto& s : sub)
            s.ask(d);
    }
    // on a disk, in one round: what tells which zones can hold a match (zone_may, narrow) and the stretches of a zone.
    // A filter is kept between searches, so each search that comes to its zones asks
    void ask_zones() const {
        for (auto& s : sub)
            s.ask_zones();
        const auto all = [](const auto& x) {
            hint_pages(x.data(), x.size() * sizeof(x[0]));
        };
        if (k != RANGE || len)
            return;
        all(*zone);
        if (far)
            all(*far);
        if (list) {
            all(list->first);
            all(list->low);
        }
    }
    // on a disk: what mask(b) reads
    void ask_zone(u64 b) const {
        for (auto& s : sub)
            s.ask_zone(b);
        if ((k != SET && k != RANGE) || len)
            return;
        if (k == RANGE && list && Runs::stretches(*list, b) < 256) {
            const u32 i = list->first[b];
            hint(&list->at[i]);
            hint(&list->val[i]);
            hint(&list->some[b * 64]);
        } else if (nd > b * Cols::Z)
            hint_pages(col->p + b * Cols::Z * col->w, std::min<u64>(nd - b * Cols::Z, Cols::Z) * col->w);
    }
    bool zone_may(u64 b) const {  // can the 4096 documents of zone b hold a match?
        switch (k) {
        case AND:
            for (auto& s : sub)
                if (!s.zone_may(b))
                    return false;
            return true;
        case OR:
            for (auto& s : sub)
                if (s.zone_may(b))
                    return true;
            return false;
        case SET:
            return (*zone)[b].first & zmask;
        case RANGE:
            return len ? !runs || runs->may(b, lo, hi)
                       : ((*zone)[b].second >= lo && (lo && list ? list->low[b] : (*zone)[b].first) <= hi);
        default:
            return true;
        }
    }
    bool far_may(u64 g) const {  // the same for the 64 zones from 64 * g on
        switch (k) {
        case AND:
            for (auto& s : sub)
                if (!s.far_may(g))
                    return false;
            return true;
        case OR:
            for (auto& s : sub)
                if (s.far_may(g))
                    return true;
            return false;
        case SET:
            return !far || (*far)[g].a & zmask;
        case RANGE:
            return !far || ((*far)[g].c >= lo && (lo ? (*far)[g].b : (*far)[g].a) <= hi);
        default:
            return true;
        }
    }
    bool zone_all(u64 b) const {  // do all of them match? false: not known
        if (dead)
            return false;
        switch (k) {
        case ALL:
            return true;
        case AND:
            for (auto& s : sub)
                if (!s.zone_all(b))
                    return false;
            return true;
        case OR:
            for (auto& s : sub)
                if (s.zone_all(b))
                    return true;
            return false;
        case NOT:
            return !sub[0].zone_may(b);
        case RANGE:
            return len ? runs && runs->all(b, lo, hi) : (*zone)[b].first >= lo && (*zone)[b].second <= hi;
        default:
            return false;
        }
    }
    // the 4096 documents of zone b at once: keeps in m those that match. false: none left
    bool mask(u64 b, u64* m) const {
        constexpr int W = Cols::Z / 64;
        const u64 a = b * Cols::Z;
        const auto any = [&] {
            u64 x = 0;
            for (int i = 0; i < W; i++)
                x |= m[i];
            return x != 0;
        };
        const auto each = [&](auto f) {
            for (int i = 0; i < W; i++)
                for (u64 x = m[i]; x; x &= x - 1) {
                    const int j = __builtin_ctzll(x);
                    if (!f(a + 64 * i + j))
                        m[i] &= ~(1ULL << j);
                }
        };
        if (dead)
            for (int i = 0; i < W && a / 64 + i < dead->bits.size(); i++)
                m[i] &= ~dead->bits[a / 64 + i];
        switch (k) {
        case ALL:
            break;
        case AND:
            for (auto& s : sub)
                if (!s.mask(b, m))
                    return false;
            return true;
        case OR: {
            u64 o[W] = {}, t[W];
            for (auto& s : sub)
                if (s.zone_may(b)) {
                    memcpy(t, m, sizeof t);
                    if (s.mask(b, t))
                        for (int i = 0; i < W; i++)
                            o[i] |= t[i];
                }
            memcpy(m, o, sizeof o);
            break;
        }
        case NOT: {
            u64 t[W];
            memcpy(t, m, sizeof t);
            if (sub[0].zone_may(b) && sub[0].mask(b, t))
                for (int i = 0; i < W; i++)
                    m[i] &= ~t[i];
            break;
        }
        case SET: {
            if (!zone_may(b)) {
                memset(m, 0, W * 8);
                return false;
            }
            u64 o[W] = {};
            const size_t nc = codes.size();
            const int w = col->w;
            const u8* p = col->p + a * w;
            const u64 lim = nd > a ? std::min<u64>(nd - a, Cols::Z) : 0;  // nd: documents
            hint_pages(p, lim * w);
            if (nc * w <= 32)
                for (u64 i = 0; i < lim; i += 64) {
                    const u64 have = std::min<u64>(64, lim - i);
                    const __mmask64 in = have == 64 ? ~0ULL : (1ULL << have) - 1;
                    u64 x = 0;
                    if (!m[i / 64])
                        continue;
                    if (w == 1) {
                        const __m512i v = _mm512_maskz_loadu_epi8(in, p + i);
                        for (u32 c : codes)
                            x |= _mm512_mask_cmpeq_epi8_mask(in, v, _mm512_set1_epi8((char)c));
                    } else if (w == 2)
                        for (int h = 0; h < 2; h++) {
                            const __mmask32 y = (u32)(in >> 32 * h);
                            const __m512i v = _mm512_maskz_loadu_epi16(y, p + 2 * (i + 32 * h));
                            for (u32 c : codes)
                                x |= (u64)_mm512_mask_cmpeq_epi16_mask(y, v, _mm512_set1_epi16((short)c)) << 32 * h;
                        }
                    else
                        for (int h = 0; h < 4; h++) {
                            const __mmask16 y = (u16)(in >> 16 * h);
                            const __m512i v = _mm512_maskz_loadu_epi32(y, p + 4 * (i + 16 * h));
                            for (u32 c : codes)
                                x |= (u64)_mm512_mask_cmpeq_epi32_mask(y, v, _mm512_set1_epi32((int)c)) << 16 * h;
                        }
                    o[i / 64] = x;
                }
            else
                for (int i = 0; i < W; i++)
                    for (u64 x = m[i]; x; x &= x - 1) {
                        const int j = __builtin_ctzll(x);
                        o[i] |= (u64)(lut[col->at(a + 64 * i + j)] != 0) << j;
                    }
            for (auto e = std::lower_bound(also.begin(), also.end(), (u32)a); e != also.end() && *e < a + Cols::Z; e++)
                o[(*e - a) >> 6] |= 1ULL << (*e & 63);
            for (int i = 0; i < W; i++)
                m[i] &= o[i];
            break;
        }
        default:
            if (!zone_may(b)) {
                memset(m, 0, W * 8);
                return false;
            }
            if (len) {
                if (runs && runs->all(b, lo, hi))
                    break;
                if (runs && a + Cols::Z < nd) {
                    const Runs::Range r(*runs, lo, hi);
                    u16 e[Cols::Z];
                    u32 k = 0;
                    for (int i = 0; i < W; i++)
                        if (m[i]) {
                            const __m512i v = _mm512_loadu_si512(&runs->len[a + 64 * i]);
                            const u64 y = r.yes(v);
                            u64 z = m[i] & r.may(v) & ~y;
                            m[i] &= y;
                            for (; z; z &= z - 1)
                                hint(D + a + (e[k++] = (u16)(64 * i + __builtin_ctzll(z))));
                        }
                    for (u32 j = 0; j < k; j++)
                        m[e[j] >> 6] |= (u64)test_len(a + e[j]) << (e[j] & 63);
                    break;
                }
                if (a + Cols::Z < nd) {
                    const __m512i one = _mm512_set1_epi64(1), l = _mm512_set1_epi64((long long)lo),
                                  h = _mm512_set1_epi64((long long)hi);
                    for (int i = 0; i < W; i++)
                        if (m[i]) {
                            const u64* p = D + a + 64 * i;
                            u64 y = 0;
                            for (int j = 0; j < 64; j += 8) {
                                const __m512i v = _mm512_sub_epi64(
                                    _mm512_sub_epi64(_mm512_loadu_si512(p + j + 1), _mm512_loadu_si512(p + j)), one);
                                y |= (u64)_mm512_mask_cmple_epu64_mask(_mm512_cmpge_epu64_mask(v, l), v, h) << j;
                            }
                            m[i] &= y;
                        }
                    break;
                }
                each([&](u64 d) {
                    const u64 x = (d + 1 < nd ? D[d + 1] : end) - D[d] - 1;
                    return x >= lo && x <= hi;
                });
                break;
            }
            if ((*zone)[b].first >= lo && (*zone)[b].second <= hi)
                break;
            if (list && Runs::stretches(*list, b) < 256) {
                Runs::range(*list, b, m, lo, hi, (const u32*)col->p);
                break;
            }
            hint_pages(col->p + a * col->w, (nd > a ? std::min<u64>(nd - a, Cols::Z) : 0) * col->w);
            if (col->w == 4) {
                const u64 lim = nd > a ? std::min<u64>(nd - a, Cols::Z) : 0;
                const __m512i l = _mm512_set1_epi32((int)(u32)std::min<u64>(lo, ~0u)),
                              h = _mm512_set1_epi32((int)(u32)std::min<u64>(hi, ~0u));
                if (lo > ~0u) {
                    memset(m, 0, W * 8);
                    return false;
                }
                for (u64 i = 0; i < lim; i += 16) {
                    u64& x = m[i / 64];
                    const u32 y = x >> (i & 63) & 0xFFFF;
                    if (!y)
                        continue;
                    const __m512i v = _mm512_maskz_loadu_epi32((__mmask16)y, col->p + 4 * (a + i));
                    x &= ~((u64)(y & (u32) ~(_mm512_mask_cmpge_epu32_mask((__mmask16)y, v, l) &
                                             _mm512_mask_cmple_epu32_mask((__mmask16)y, v, h)))
                           << (i & 63));
                }
            } else {
                const int w = col->w;
                const u64 lim = nd > a ? std::min<u64>(nd - a, Cols::Z) : 0, top = w == 1 ? 255 : 65535;
                if (lo > top) {
                    memset(m, 0, W * 8);
                    return false;
                }
                const u8* p = col->p + a * w;
                const u32 l = (u32)lo, h = (u32)std::min(hi, top);
                for (u64 i = 0; i < lim; i += 64) {
                    u64& x = m[i / 64];
                    if (!x)
                        continue;
                    if (w == 1) {
                        const __m512i v = _mm512_maskz_loadu_epi8(x, p + i);
                        x &= _mm512_cmpge_epu8_mask(v, _mm512_set1_epi8((char)l)) &
                             _mm512_cmple_epu8_mask(v, _mm512_set1_epi8((char)h));
                    } else
                        for (int y = 0; y < 2; y++) {
                            const __mmask32 in = (u32)(x >> 32 * y);
                            const __m512i v = _mm512_maskz_loadu_epi16(in, p + 2 * (i + 32 * y));
                            x &= ~((u64)(in & ~(_mm512_cmpge_epu16_mask(v, _mm512_set1_epi16((short)l)) &
                                                _mm512_cmple_epu16_mask(v, _mm512_set1_epi16((short)h))))
                                   << 32 * y);
                        }
                }
            }
        }
        return any();
    }
    // the events a .. a + n - 1 (at most 4096) that pass, as bits of o ((n + 63) / 64 words, and one more may be
    // written); false: none
    bool bits(u64 a, u32 n, u64* o) const {
        const u32 W = (n + 63) / 64;
        const auto last = [&] {
            if (n & 63)
                o[W - 1] &= ~0ULL >> (64 - n % 64);
        };
        const auto from = [&](const u64* b, u32 i) {
            const u64 q = (a >> 6) + i;
            const u32 r = a & 63;
            return r ? b[q] >> r | b[q + 1] << (64 - r) : b[q];
        };
        switch (k) {
        case ALL:
            for (u32 i = 0; i < W; i++)
                o[i] = ~0ULL;
            break;
        case AND: {
            bool first = true;
            for (auto& s : sub) {
                if (first) {
                    if (!s.bits(a, n, o))
                        return false;
                    first = false;
                    continue;
                }
                u32 c = 0;
                for (u32 i = 0; i < W; i++)
                    c += __builtin_popcountll(o[i]);
                if (!c)
                    return false;
                if (c <= 8) {
                    for (u32 i = 0; i < W; i++)
                        for (u64 x = o[i]; x; x &= x - 1)
                            if (!s.test(a + 64 * i + __builtin_ctzll(x)))
                                o[i] &= ~(x & -x);
                    continue;
                }
                u64 t[66];
                if (!s.bits(a, n, t))
                    return false;
                for (u32 i = 0; i < W; i++)
                    o[i] &= t[i];
            }
            if (first)
                for (u32 i = 0; i < W; i++)
                    o[i] = ~0ULL;
            break;
        }
        case OR:
            for (u32 i = 0; i < W; i++)
                o[i] = 0;
            for (auto& s : sub) {
                u64 t[66];
                if (s.bits(a, n, t))
                    for (u32 i = 0; i < W; i++)
                        o[i] |= t[i];
            }
            break;
        case NOT: {
            u64 t[66];
            if (!sub[0].bits(a, n, t))
                memset(t, 0, sizeof t);
            for (u32 i = 0; i < W; i++)
                o[i] = ~t[i];
            break;
        }
        case SET:
            for (u32 i = 0; i < W; i++)
                o[i] = 0;
            if (col->bm.empty() || codes.size() > 16)
                hint_pages(col->p + a * col->w, (u64)n * col->w);
            if (!col->bm.empty() && codes.size() <= 16)
                for (u32 c : codes) {
                    if (!col->bm[c].empty()) {
                        const u64* b = col->bm[c].data();
                        for (u32 i = 0; i < W; i++)
                            o[i] |= from(b, i);
                    } else {
                        const auto& l = col->ls[c];
                        for (auto x = std::lower_bound(l.begin(), l.end(), (u32)a); x != l.end() && *x < a + n; ++x)
                            o[(*x - a) >> 6] |= 1ULL << ((*x - a) & 63);
                    }
                }
            else if (codes.size() == 1 && col->w == 4)
                each<u32>((const u32*)col->p + a, n, o, [&](u32 x) { return x == codes[0]; });
            else
                for (u32 i = 0; i < n; i++)
                    o[i >> 6] |= (u64)lut[col->at(a + i)] << (i & 63);
            if (!also.empty())
                for (auto x = std::lower_bound(also.begin(), also.end(), (u32)a); x != also.end() && *x < a + n; ++x)
                    o[(*x - a) >> 6] |= 1ULL << ((*x - a) & 63);
            break;
        default:
            if (zone) {
                bool some = false, full = true;
                for (u64 b = a / 4096; b <= (a + n - 1) / 4096; b++) {
                    const auto& z = (*zone)[b];
                    some |= z.second >= lo && z.first <= hi;
                    full &= z.first >= lo && z.second <= hi;
                }
                if (!some)
                    return false;
                if (full) {
                    for (u32 i = 0; i < W; i++)
                        o[i] = ~0ULL;
                    break;
                }
            }
            if (len && runs) {
                const Runs::Range r(*runs, lo, hi);
                for (u32 i = 0; i < W; i++) {
                    const u32 k = std::min(64u, n - 64 * i);
                    const u64 in = k == 64 ? ~0ULL : (1ULL << k) - 1;
                    const __m512i v = _mm512_loadu_si512(&runs->len[a + 64 * i]);
                    u64 y = r.yes(v) & in;
                    for (u64 z = r.may(v) & in & ~y; z; z &= z - 1)
                        y |= (u64)test_len(a + 64 * i + __builtin_ctzll(z)) << __builtin_ctzll(z);
                    o[i] = y;
                }
            } else if (len)
                for (u32 i = 0; i < W; i++)
                    o[i] = lens(a + 64 * i);
            else {
                const u64 L = lo, H = hi;
                hint_pages(col->p + a * col->w, (u64)n * col->w);
                const auto in = [L, H](u64 x) {
                    return x >= L && x <= H;
                };
                if (col->w == 4) {
                    const u32 l = (u32)std::min<u64>(L, ~0u), h = (u32)std::min<u64>(H, ~0u);
                    if (L > ~0u) {
                        for (u32 i = 0; i < W; i++)
                            o[i] = 0;
                    } else
                        each<u32>((const u32*)col->p + a, n, o, [l, h](u32 x) { return (x >= l) & (x <= h); });
                } else if (col->w == 1)
                    each<u8>(col->p + a, n, o, in);
                else
                    each<uint16_t>((const uint16_t*)col->p + a, n, o, in);
            }
        }
        last();
        if (dead)
            for (u32 i = 0; i < W; i++)
                o[i] &= ~from(dead->bits.data(), i);
        u64 any = 0;
        for (u32 i = 0; i < W; i++)
            any |= o[i];
        return any;
    }
    void fetch(u64 a) const {
        if (k == SET) {
            if (!col->bm.empty() && codes.size() <= 16)
                for (u32 c : codes)
                    if (!col->bm[c].empty())
                        for (u32 o = 0; o <= 64; o += 8)
                            hint(&col->bm[c][(a >> 6) + o]);
        } else
            for (auto& s : sub)
                s.fetch(a);
    }  // prefetch only: may point behind the end
    template <class V, class F> static void each(const V* p, u32 n, u64* o, F f) {
        for (u32 i = 0; i < n; i += 64) {
            u8 b[64];
            const u32 m = std::min(64u, n - i);
            if (m == 64)
                for (u32 j = 0; j < 64; j++)
                    b[j] = f(p[i + j]);
            else {
                memset(b, 0, 64);
                for (u32 j = 0; j < m; j++)
                    b[j] = f(p[i + j]);
            }
            o[i >> 6] = _mm512_test_epi8_mask(_mm512_loadu_si512(b), _mm512_loadu_si512(b));
        }
    }
    u64 lens(u64 d) const {  // of 64 events from d on (none behind the last one), those whose length is right
        if (d + 65 > nd) {
            u64 x = 0;
            for (u64 j = d; j < std::min(nd, d + 64); j++)
                x |= (u64)test_len(j) << (j - d);
            return x;
        }
        u64 x = 0;
        const __m512i L = _mm512_set1_epi64((long long)lo), H = _mm512_set1_epi64((long long)hi),
                      one = _mm512_set1_epi64(1);
        for (int j = 0; j < 64; j += 8) {
            const __m512i v = _mm512_sub_epi64(
                _mm512_sub_epi64(_mm512_loadu_si512(D + d + j + 1), _mm512_loadu_si512(D + d + j)), one);
            x |= (u64)_mm512_mask_cmple_epu64_mask(_mm512_cmpge_epu64_mask(v, L), v, H) << j;
        }
        return x;
    }
    bool test_len(u64 d) const {
        const u64 x = (d + 1 < nd ? D[d + 1] : end) - D[d] - 1;
        return x >= lo && x <= hi;
    }
    // the zones [a, e) up to the last one that can hold a match; a: there is none
    u64 upto(u64 a, u64 e) const {
        constexpr u64 F = Runs::FAR;
        while (a < e && !zone_may(e - 1))
            e = far_may((e - 1) / F) ? e - 1 : std::max(a, (e - 1) / F * F);
        return e;
    }
    // [d0, d1) from the first to the last zone that can hold a match. A segment without one (all its events are older
    // than the time asked for) is left out before anything else is looked up. A range that is hardly smaller stays: to
    // test events against it would cost more than it saves
    void narrow() {
        if (k == ALL || k == NOT || d1 <= d0)
            return;
        constexpr u64 Z = Cols::Z, F = Runs::FAR;
        u64 a = d0 / Z;
        const u64 e = upto(a, (d1 + Z - 1) / Z);
        while (a < e && !zone_may(a))
            a = far_may(a / F) ? a + 1 : std::min(e, (a / F + 1) * F);
        if (a >= e)
            d0 = d1 = 0;
        else if (2 * (e - a) * Z <= d1 - d0) {
            d0 = std::max(d0, a * Z);
            d1 = std::min(d1, e * Z);
        }
    }
    void finish(u64 n) {  // documents that can match lie in [d0, d1); est: guess of the share of all that does
        join(n);
        narrow();
    }
    void join(u64 n) {
        d1 = std::min(d1, n);
        for (auto& s : sub)
            s.join(n);
        if (k == SET) {
            nd = n;
            one = codes.size() == 1 && !col->bm.empty() && !col->bm[codes[0]].empty() ? col->bm[codes[0]].data()
                                                                                      : nullptr;
        }
        if (k == AND) {
            for (auto& s : sub) {
                d0 = std::max(d0, s.d0);
                d1 = std::min(d1, s.d1);
                est = std::min(est, s.est);
            }
            if (d1 < d0)
                d1 = d0;
        }
        if (k == OR && !sub.empty()) {
            d0 = n;
            d1 = 0;
            est = 0;
            for (auto& s : sub) {
                d0 = std::min(d0, s.d0);
                d1 = std::max(d1, s.d1);
                est += s.est;
            }
            est = std::min(est, 1.0);
            if (d1 < d0)
                d1 = d0;
        }
        if (k == NOT)
            est = 1 - sub[0].est;
    }
};

}  // namespace ilogs_search
