// The event of every row of the text index (rows.bin, optional): the events of a range of rows are read directly
// instead of walking from each row to a sampled position. Neighboring rows with the same byte before them stay
// neighbors after a step back in the text and belong to the same events, so most rows need no number of their own: rows
// in short runs of the BWT (and those that start with some chosen 4 bytes, so that no walk is long) have their events
// in one packed list E, in order; the others are pieces of up to 384 rows that point at consecutive entries of E. Per
// 384 rows one variable-length line (at most 64 bytes): where its stretches (of own entries, or pieces) start and which
// are own, and its first entry and piece; the few lines with more stretches than fit have two bitmaps elsewhere.
// Whatever the pieces are, the builder compares every row with its event, so the table is exact.
#pragma once
#include "core/array.hpp"
#include "index/bwt.hpp"
#include "core/files.hpp"

namespace ilogs_search {
constexpr u64 RT_MAGIC = 0x3373776f72676c69ULL;  // "ilgrows3"
struct RtHeader {
    u64 magic = RT_MAGIC, n = 0, ndocs = 0, ne = 0, np = 0, w = 0, lines = 0, over = 0;
    u64 packed_size = 0, reserved[7] = {};
};  // then the lines, the bitmaps of the lines with too many stretches, pw bits per piece, w bits per entry
constexpr u32 RT_LR = 384, RT_LW = RT_LR / 64, RT_K = 47;
struct RtLine {
    u8 e[5], p[5], low, k;
    u8 at[RT_K - 1], own[6];
};  // k stretches, or 255: at starts with the number of its bitmaps. Stretch 0 starts at row 0, stretch i at at[i - 1],
    // from stretch low on + 256; own: a bit per stretch
struct RtBits {
    u64 own[RT_LW], st[RT_LW];
};  // which rows have own entries, where pieces start
static_assert(sizeof(RtLine) == 64 && sizeof(RtHeader) == 128);
struct RowTab {
    static constexpr u32 LR = RT_LR;
    static constexpr u64 M40 = (1ULL << 40) - 1;
    Region r;
    const RtHeader* h = nullptr;

    // Per eight lines: the base in eight-byte units and eight four-bit lengths. A zero length
    // means that the events come from a backward step instead of a stored line.
    const u64* positions = nullptr;
    const u8* packed = nullptr;
    static u64 at_lines(const RtHeader& h) { return sizeof(RtHeader) + ((h.lines / 8 + 1) * 8 + 63) / 64 * 64; }
    static u64 at_maps(const RtHeader& h) { return at_lines(h) + (h.packed_size + 63) / 64 * 64; }
    static u32 line_size(const RtLine& x) {
        if (!x.k)
            return 0;
        if (x.k == 255)
            return 24;
        return (11 + x.k + ((x.k + 7) >> 3) + 7) & ~7u;
    }
    static inline u64 prefix(u64 descriptor, u32 shift) {
        const u32 x = _bzhi_u32((u32)(descriptor >> 32), shift);
        // Sum the preceding nibbles in two operations. No byte sum exceeds 64.
        const u32 pairs = (x & 0x0f0f0f0fu) + ((x >> 4) & 0x0f0f0f0fu);
        return ((u64)(u32)descriptor + ((pairs * 0x01010101u) >> 24)) * 8;
    }
    u64 offset(u64 i) const { return prefix(positions[i >> 3], (i & 7) * 4); }
    const RtLine* line(u64 i) const {
        const u64 t = positions[i >> 3];
        const u32 shift = (i & 7) * 4;
        if (!((t >> (32 + shift)) & 15))
            return nullptr;
        return (const RtLine*)(packed + prefix(t, shift));
    }
    static inline u64 piece_start(const RtLine* x) { return get5(x->p); }

    const RtBits* O = nullptr;
    const u8 *P = nullptr, *E = nullptr;
    u32 w = 0, pw = 0;
    u64 pm = 0;
    // On a disk, from open.bin: the first piece of every PER lines, so that the pieces of a row can be asked for
    // together with its line, which says where exactly they are
    static constexpr u64 PER = 256;
    Array<u64> first_piece;
    Array<u64> first_pieces() const {
        std::vector<u64> v;
        for (u64 i = 0; i < h->lines; i += PER)
            v.push_back(offset(i) == h->packed_size ? h->np : piece_start((const RtLine*)(packed + offset(i))));
        v.push_back(h->np);
        return Array<u64>(std::move(v));
    }
    // asks for lines [a, e) and their pieces
    void ask_lines(u64 a, u64 e) const {
        if (offset(e) > offset(a))
            hint_pages(packed + offset(a), offset(e) - offset(a) + 64);
        if (first_piece.empty())
            return;
        const u64 p = first_piece[a / PER] * pw >> 3, z = first_piece[(e - 1) / PER + 1] * pw >> 3;
        hint_pages(P + p, z - p + 8);
        all_asked();
    }
    static u32 bits(u64 n) { return n < 2 ? 1 : 64 - __builtin_clzll(n - 1); }  // of a number below n
    static u64 get5(const u8* p) {
        u64 v;
        memcpy(&v, p, 8);
        return v & M40;
    }
    static u64 at_p(const RtHeader& h) { return at_maps(h) + (h.over * sizeof(RtBits) + 63) / 64 * 64; }
    static u64 at_e(const RtHeader& h) { return at_p(h) + ((h.np * bits(h.ne) + 7) / 8 + 8 + 63) / 64 * 64; }
    static u64 bytes(const RtHeader& h) { return at_e(h) + (h.ne * h.w + 7) / 8 + 64; }
    void set(const u8* p) {
        h = (const RtHeader*)p;
        positions = (const u64*)(p + sizeof(RtHeader));
        packed = p + at_lines(*h);
        O = (const RtBits*)(p + at_maps(*h));
        P = p + at_p(*h);
        E = p + at_e(*h);
        w = (u32)h->w;
        pw = bits(h->ne);
        pm = (1ULL << pw) - 1;
    }
    void open(const std::string& f, bool ram, u64 n, u64 ndocs) {
        if (access(f.c_str(), F_OK))
            return;
        r.open_file(f, ram);
        const RtHeader* x = (const RtHeader*)r.p;
        if (r.n < sizeof(RtHeader) || x->magic != RT_MAGIC || x->n != n || x->ndocs != ndocs || r.n < bytes(*x))
            throw std::runtime_error(Region::unfit(f));
        set(r.p);
        h = (const RtHeader*)r.held(0, sizeof(RtHeader));
        positions = (const u64*)r.held(sizeof(RtHeader), (h->lines / 8 + 1) * 8);
    }
    explicit operator bool() const { return h; }
    u64 piece(u64 i) const {
        u64 v;
        memcpy(&v, P + (i * pw >> 3), 8);
        return v >> (i * pw & 7) & pm;
    }
    void pf(u64 e, u32 n) const {
        const u8 *a = E + (e * w >> 3), *z = E + ((e + n) * w >> 3);
        if (g_on_disk)
            hint_pages(a, z - a + 64);  // copy reads whole vectors
        for (; a < z; a += 64)
            hint(a);
        hint(z);
    }
    // entries [e, e + n) to o (which has room for 7 more)
    static inline __m512i unpack16(const u8* base, u64 b, u32 w) {
        // The 16 packed fields touch at most 51 source bytes when w<=25.
        const __m512i lanes = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        const __m512i pos = _mm512_add_epi32(_mm512_mullo_epi32(lanes, _mm512_set1_epi32(w)), _mm512_set1_epi32(b & 7));
        const __m512i permute = _mm512_add_epi8(
            _mm512_shuffle_epi8(_mm512_srli_epi32(pos, 3), _mm512_set4_epi32(0x0c0c0c0c, 0x08080808, 0x04040404, 0)),
            _mm512_set1_epi32(0x03020100));
        const __m512i source = _mm512_loadu_si512(base + (b >> 3));
        const __m512i shifted =
            _mm512_srlv_epi32(_mm512_permutexvar_epi8(permute, source), _mm512_and_si512(pos, _mm512_set1_epi32(7)));
        return _mm512_and_si512(shifted, _mm512_set1_epi32((1u << w) - 1));
    }
    void copy(u64 e, u32 n, u32* o) const {
        if (n == 1) {
            u64 bits;
            memcpy(&bits, E + ((e * w) >> 3), 8);
            *o = (u32)((bits >> (e * w & 7)) & ((1ULL << w) - 1));
            return;
        }
        if (w <= 25) {
            for (; n;) {
                const u32 m = std::min(n, 16u);
                _mm512_mask_storeu_epi32(o, (1u << m) - 1, unpack16(E, e * w, w));
                e += m;
                o += m;
                n -= m;
            }
            return;
        }
        const __m512i M = _mm512_set1_epi64((1ULL << w) - 1),
                      W = _mm512_mullo_epi64(_mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0), _mm512_set1_epi64(w));
        for (u64 b = e * w; (int)n > 0;
             n -= std::min(n, 8u), o += 8, b += 8 * w) {  // 8 values of up to 32 bits: each lies in 5 bytes
            const __m512i B = _mm512_add_epi64(W, _mm512_set1_epi64(b & 7)), V = _mm512_loadu_si512(E + (b >> 3)),
                          Y = _mm512_srli_epi64(B, 3);
            const __m512i X = _mm512_add_epi8(_mm512_shuffle_epi8(Y, _mm512_set4_epi32(0x08080808, 0x08080808, 0, 0)),
                                              _mm512_set1_epi64(0x0706050403020100LL));
            _mm256_storeu_si256(
                (__m256i*)o,
                _mm512_cvtepi64_epi32(_mm512_and_si512(
                    _mm512_srlv_epi64(_mm512_permutexvar_epi8(X, V), _mm512_and_si512(B, _mm512_set1_epi64(7))), M)));
        }
    }
    struct Seg {
        u64 at;
        u32 n, own;
    };
    // stretches of rows [a, b) of a line: own entries, or parts of pieces (at: number of the piece, then + rows skipped
    // << 40)
    size_t segs(const RtLine& x, u32 a, u32 b, Seg* s) const {
        if (x.k == 255)
            return segs(O[get5(x.at)], get5(x.e), get5(x.p), a, b, s);
        size_t n = 0;
        u64 e = get5(x.e), p = get5(x.p), own = 0;
        memcpy(&own, (const u8*)&x + 11 + x.k, 6);
        u32 from = 0;
        for (u32 i = 0; from < b; i++, own >>= 1) {
            const u32 to = i + 1 >= x.k ? LR : x.at[i] + (i + 1 >= x.low ? 256u : 0u);
            if (to > a) {
                const u32 lo = std::max(a, from), hi = std::min(b, to);
                if (own & 1)
                    s[n++] = {e + lo - from, hi - lo, 1};
                else
                    s[n++] = {p | (u64)(lo - from) << 40, hi - lo, 0};
            }
            if (own & 1)
                e += to - from;
            else
                p++;
            from = to;
        }
        return n;
    }
    size_t segs(const RtBits& x, u64 e, u64 p, u32 a, u32 b, Seg* s) const {
        size_t k = 0;
        u32 from = 0;  // from: row where the last piece started
        for (u32 j = 0; j < RT_LW && 64 * j < b; j++) {
            const u64 o = x.own[j], prev = j ? x.own[j - 1] >> 63 : 0;
            u64 cut = x.st[j] | (o & ~(o << 1 | prev));
            const u32 lo = std::max(a, 64 * j), hi = std::min(b, 64 * j + 64);
            if (lo < hi) {
                const u32 z = lo - 64 * j;
                const u64 below = (1ULL << z) - 1, upto = below | 1ULL << z;
                u64 e1 = e + __builtin_popcountll(o & below), p1 = p + __builtin_popcountll(x.st[j] & upto);
                const u64 sb = x.st[j] & upto;
                u32 f1 = sb ? 64 * j + 63 - __builtin_clzll(sb) : from;
                u32 i = lo;
                u64 c = cut & ~upto;
                while (i < hi) {
                    const bool own = o >> (i & 63) & 1;
                    const u32 nx = std::min<u32>(hi, c ? 64 * j + __builtin_ctzll(c) : 64 * j + 64);
                    c &= c - 1;
                    if (own) {
                        s[k++] = {e1, nx - i, 1};
                        e1 += nx - i;
                    } else
                        s[k++] = {(p1 - 1) | (u64)(i - f1) << 40, nx - i, 0};
                    i = nx;
                    if (i < hi && (x.st[j] >> (i & 63) & 1)) {
                        p1++;
                        f1 = i;
                    }
                }
            }
            e += __builtin_popcountll(o);
            p += __builtin_popcountll(x.st[j]);
            if (x.st[j])
                from = 64 * j + 63 - __builtin_clzll(x.st[j]);
        }
        return k;
    }

    RunLengthBwt bw;
    u64 first[256];
    void bind(const RunLengthBwt& b, const u64* c) {
        bw = b;
        memcpy(first, c, sizeof(first));
    }
    // Each byte group of the old interval becomes a contiguous range after LF.
    // Recover each group once and scatter back to original order.
    static constexpr u32 SPAN = 16 * LR, MAX_STEPS = 6;
    [[gnu::noinline]] void recover(u64 start, u32 n, u32* out, u32 depth) const {
        if (!bw.supers || n > SPAN || depth >= MAX_STEPS)
            throw std::runtime_error("invalid skipped line");
        struct Span {
            u64 first, second;
        };
        static thread_local std::vector<Seg> buffers[MAX_STEPS];
        auto& scratch = buffers[depth];
        if (scratch.empty())
            scratch.resize(17 * (LR + 1));
        Span intervals[256];
        if (n <= 5) {
            for (u32 j = 0; j < n; j++) {
                u64 r;
                u8 c = bw.sym_in(start + j, r);
                u64 row = first[c] + bw.head(c, start + j) + r;
                intervals[j] = {row, row + 1};
            }
            docs<17>(intervals, n, out, scratch.data(), depth + 1);
            return;
        }
        u32 count[256] = {}, prev[256] = {}, before[256], distinct = 0;
        u8 alphabet[256], bytes[SPAN];
        const u64 end = start + n;
        const u64 base = start & ~(bw.block_rows - 1);
        for (u64 a = base; a < end; a += bw.block_rows) {
            const u8* p = bw.block_runs(a);
            const u32 nr = RunLengthBwt::runs_of(p);
            const u8* h = p + 4 + 2 * ((const uint16_t*)p)[1];
            const u64 z = std::min(end, a + bw.block_rows);
            if (nr == 0xffff) {
                u64 j = a;
                for (; j < start; j++)
                    prev[h[j - a]]++;
                memcpy(bytes + (j - start), h + (j - a), z - j);
            } else {
                RunLengthBwt::Lengths tmp;
                const u8* lens = tmp.get(p, h, nr);
                u64 i = a;
                for (u32 j = 0; j < nr && i < z; j++) {
                    const u64 next = std::min(z, i + lens[j] + 1);
                    if (i < start)
                        prev[h[j]] += (u32)(std::min(next, start) - i);
                    if (next > start) {
                        const u64 pos = std::max(start, i);
                        memset(bytes + (pos - start), h[j], next - pos);
                    }
                    i = next;
                }
                if (i != z)
                    throw std::runtime_error("short skipped run");
            }
        }
        for (u32 i = 0; i < n; i++)
            if (!count[bytes[i]]++)
                alphabet[distinct++] = bytes[i];
        u32 k = 0;
        for (u32 j = 0; j < distinct; j++) {
            const u8 c = alphabet[j];
            u64 pos = first[c] + bw.prefix(c, base) + prev[c];
            intervals[j] = {pos, pos + count[c]};
            before[c] = k;
            k += count[c];
        }
        u32 values[SPAN + 8];
        docs<17>(intervals, distinct, values, scratch.data(), depth + 1);
        for (u32 i = 0; i < n; i++)
            out[i] = values[before[bytes[i]]++];
    }
    // events of the rows of n ranges, in this order; out has room for 7 more. Reads of several lines overlap: of 16 in
    // memory, of 1024 on a disk, as each round of lines waits two to four times
    template <class R> void docs(const R* v, size_t n, u32* out) const {
        if (g_on_disk) {
            static thread_local std::vector<Seg> s(1024 * (LR + 1));
            docs<1024>(v, n, out, s.data());
        } else {
            Seg s[16 * (LR + 1)];
            docs<16>(v, n, out, s);
        }
    }
    template <u32 G, class R> void docs(const R* v, size_t n, u32* out, Seg* s, u32 depth = 0) const {
        if (!g_on_disk && n == 1 && v[0].first < v[0].second && v[0].second - v[0].first <= 12) {
            const u64 a = v[0].first, b = v[0].second, l = a / LR;
            if ((b - 1) / LR == l) {
                const RtLine* x = line(l);
                if (!x)
                    return recover(a, (u32)(b - a), out, depth);
                const size_t m = segs(*x, a - l * LR, b - l * LR, s);
                for (size_t j = 0; j < m; j++) {
                    const u64 e = s[j].own ? s[j].at : piece(s[j].at & M40) + (s[j].at >> 40);
                    copy(e, s[j].n, out);
                    out += s[j].n;
                }
                return;
            }
        }

        size_t i = 0;
        u64 a = n ? v[0].first : 0, a2 = a;
        size_t i2 = 0;
        const auto ahead = [&](u32 k) {
            while (k-- && i2 < n) {
                if (const auto* x = line(a2 / LR)) {
                    hint(x);
                    hint((const u8*)x + 63);
                }
                a2 = (a2 / LR + 1) * LR;
                if (a2 >= v[i2].second) {
                    if (++i2 < n)
                        a2 = v[i2].first;
                }
            }
        };
        ahead(2 * G);
        if (g_on_disk) {
            u32 lines = 0;
            for (size_t j = 0; j < n && lines < G; j++)
                if (v[j].first < v[j].second) {
                    const u64 l = v[j].first / LR, z = std::min((v[j].second - 1) / LR + 1, l + G);
                    ask_lines(l, z);
                    lines += (u32)(z - l);
                }
        }
        while (i < n) {
            size_t k = 0;
            ahead(G);
            {
                u64 y = a;
                size_t j = i;
                for (u32 g = 0; g < G && j < n; g++) {
                    if (const RtLine* p = line(y / LR)) {
                        also_read(p);
                        also_read((const u8*)p + 63);
                        if (p->k == 255) {
                            const RtBits* o = O + get5(p->at);
                            hint(o);
                            hint((const u8*)o + 64);
                            hint((const u8*)(o + 1) - 1);
                        }
                    }
                    y = (y / LR + 1) * LR;
                    if (y >= v[j].second && ++j < n)
                        y = v[j].first;
                }
            }
            for (u32 g = 0; g < G && i < n; g++) {
                const u64 l = a / LR, z = std::min(v[i].second, (l + 1) * LR);
                if (a < z) {
                    const RtLine* x = line(l);
                    if (G > 16 && x && x->k == 255) {
                        const RtBits* o = O + get5(x->at);
                        also_read(o);
                        also_read((const u8*)(o + 1) - 1);
                    }
                    const size_t k0 = k;
                    if (!x) {
                        if (k && s[k - 1].own == 2 && s[k - 1].at + s[k - 1].n == a && z - s[k - 1].at <= SPAN)
                            s[k - 1].n += (u32)(z - a);
                        else
                            s[k++] = {a, (u32)(z - a), 2};
                    } else
                        k += segs(*x, (u32)(a - l * LR), (u32)(z - l * LR), s + k);
                    for (size_t y = k0; y < k; y++)
                        if (s[y].own == 2)
                            continue;
                        else if (s[y].own)
                            pf(s[y].at, s[y].n);
                        else
                            hint(P + ((s[y].at & M40) * pw >> 3));
                }
                a = z;
                if (a >= v[i].second) {
                    if (++i < n)
                        a = v[i].first;
                }
            }
            all_asked();
            for (size_t y = 0; y < k; y++)
                if (!s[y].own) {
                    also_read(P + ((s[y].at & M40) * pw >> 3));
                    also_read(P + ((s[y].at & M40) * pw >> 3) + 7);
                    s[y].at = piece(s[y].at & M40) + (s[y].at >> 40);
                    pf(s[y].at, s[y].n);
                }
            all_asked();
            for (size_t y = 0; y < k; y++) {
                if (s[y].own == 2) {
                    recover(s[y].at, s[y].n, out, depth);
                    out += s[y].n;
                    continue;
                }
                if (G > 16 && s[y].n) {  // the numbers of events that are not there would be used as places
                    also_read(E + (s[y].at * w >> 3));
                    also_read(E + ((s[y].at + s[y].n) * w >> 3));
                }
                copy(s[y].at, s[y].n, out);
                out += s[y].n;
            }
        }
    }
    // on a disk: what docs() of rows [lo, lo + n) reads first
    void ask(u64 lo, u64 n) const { ask_lines(lo / LR, (lo + n - 1) / LR + 1); }

    // Emit each LF image as an interval, preserving the full multiset of IDs.
    template <class F> void bag_lf(u64 lo, u64 hi, F emit) const {
        const u64 block = bw.block_rows;
        const auto scan = [&](u64 base, u64 to, u32* counts) {
            const u8* p = bw.block_runs(base);
            const u32 nr = RunLengthBwt::runs_of(p);
            const u8* h = p + 4 + 2 * ((const uint16_t*)p)[1];
            if (nr == 0xffff) {
                for (u64 j = 0; j < to - base; j++)
                    counts[h[j]]++;
            } else {
                RunLengthBwt::Lengths tmp;
                const u8* len = tmp.get(p, h, nr);
                u64 i = base;
                for (u32 j = 0; i < to && j < nr; j++) {
                    const u64 next = std::min(to, i + len[j] + 1);
                    counts[h[j]] += (u32)(next - i);
                    i = next;
                }
                if (i != to)
                    throw std::runtime_error("short LF slice");
            }
        };
        const u64 a = lo & ~(block - 1), z = hi & ~(block - 1);
        u32 before[256] = {};
        if (a < lo)
            scan(a, lo, before);
        // For a small slice collect only the symbols present, visiting its runs.
        if (hi - lo < 2 * block || hi == h->n) {
            u32 count[256] = {}, distinct = 0;
            u8 keys[256];
            const auto put = [&](u8 c, u32 n) {
                if (!count[c])
                    keys[distinct++] = c;
                count[c] += n;
            };
            for (u64 start = a; start < hi; start += block) {
                const u64 end = std::min(hi, start + block);
                const u8* p = bw.block_runs(start);
                const u32 nr = RunLengthBwt::runs_of(p);
                const u8* data = p + 4 + 2 * ((const uint16_t*)p)[1];
                if (nr == 0xffff) {
                    for (u64 i = std::max(start, lo); i < end; i++)
                        put(data[i - start], 1);
                } else {
                    RunLengthBwt::Lengths tmp;
                    const u8* len = tmp.get(p, data, nr);
                    u32 off = 0;
                    u32 j = start < lo ? RunLengthBwt::find_run(len, nr, (u32)(lo - start), off) : 0;
                    u64 i = start + off;
                    for (; i < end && j < nr; j++) {
                        const u64 next = std::min(end, i + len[j] + 1);
                        if (next > lo)
                            put(data[j], (u32)(next - std::max(i, lo)));
                        i = next;
                    }
                    if (i != end)
                        throw std::runtime_error("short LF range");
                }
            }
            for (u32 j = 0; j < distinct; j++) {
                const u8 c = keys[j];
                const u64 p = first[c] + bw.prefix(c, a) + before[c];
                emit(p, p + count[c]);
            }
            return;
        }
        u32 after[256] = {};
        if (z < hi)
            scan(z, hi, after);
        const u64* A = bw.supers + (a / RSB) * 256;
        const u64* B = bw.supers + (z / RSB) * 256;
        also_read(A);
        also_read(A + 255);
        if (A != B) {
            also_read(B);
            also_read(B + 255);
        }
        const u8* left = bw.block_runs(a);
        const u8* right = bw.block_runs(z);
        const auto prefix = [](const u8* p, u64 descriptor) {
            return (descriptor >> 24) + ((descriptor & 255) == 255 ? 0 : RunLengthBwt::local(p, descriptor));
        };
        for (u32 c = 0; c < 250; c++)
            if (first[c] < first[c + 1]) {
                const u64 p = first[c] + prefix(left, A[c]) + before[c];
                const u64 q = first[c] + prefix(right, B[c]) + after[c];
                if (p < q)
                    emit(p, q);
            }
    }

    template <class F> void wave_lf(u64 lo, u64 hi, F emit) const {
        if (hi - lo <= 64 && (lo & (bw.block_rows - 1)) + hi - lo <= bw.block_rows) {
            const u8* b = bw.block_runs(lo);
            const u32 nr = RunLengthBwt::runs_of(b), offset = lo & (bw.block_rows - 1);
            const u8* h = b + 4 + 2 * ((const uint16_t*)b)[1];
            if (nr != 0xffff) {
                RunLengthBwt::Lengths tmp;
                const u8* lengths = tmp.get(b, h, nr);
                u32 at = 0;
                const u32 k = RunLengthBwt::find_run(lengths, nr, offset, at);
                if (k < nr && offset + hi - lo <= at + lengths[k] + 1) {
                    const u8 c = h[k];
                    const u64 x =
                        first[c] + bw.head(c, lo) + RunLengthBwt::count_runs(h, lengths, k, c) + (offset - at);
                    return emit(x, x + hi - lo);
                }
            } else if (hi == lo + 1) {
                const u8 c = h[offset];
                const u64 x = first[c] + bw.head(c, lo) + RunLengthBwt::count_raw(h, offset, c);
                return emit(x, x + 1);
            }
            if (hi - lo <= 5) {
                for (u64 j = lo; j < hi; j++) {
                    u64 r;
                    const u8 c = bw.sym_in(j, r);
                    const u64 row = first[c] + bw.head(c, j) + r;
                    emit(row, row + 1);
                }
                return;
            }
        }
        bag_lf(lo, hi, emit);
    }
    template <class R> void bag(const R* v, size_t n, u32* out) const {
        if (n == 0)
            return;
        if (n == 1 && v[0].second - v[0].first < 8)
            return docs(v, n, out);
        using Q = std::vector<std::pair<u64, u64>>;
        static thread_local Q ready, current, next;
        ready.clear();
        current.clear();
        next.clear();
        u64 expected = 0, produced = 0;
        const auto flush = [&]() {
            if (ready.empty())
                return;
            docs(ready.data(), ready.size(), out);
            for (auto& r : ready)
                out += r.second - r.first;
            ready.clear();
        };
        const auto split = [&](Q& pending, u64 lo, u64 hi) {
            for (u64 a = lo; a < hi;) {
                const bool omit = !line(a / LR);
                u64 b = std::min(hi, (a / LR + 1) * LR);
                while (b < hi && omit == (!line(b / LR)))
                    b = std::min(hi, b + LR);
                Q& queue = omit ? pending : ready;
                if (!queue.empty() && queue.back().second == a)
                    queue.back().second = b;
                else
                    queue.push_back({a, b});
                if (!omit) {
                    produced += b - a;
                    if (produced > expected)
                        throw std::runtime_error("extra LF rows");
                    if (ready.size() >= 512)
                        flush();
                } else {
                    bw.fetch_counts(32, a);
                    if (b - a > bw.block_rows)
                        bw.fetch_counts(32, b - 1);
                }
                a = b;
            }
        };
        for (size_t i = 0; i < n; i++) {
            expected += v[i].second - v[i].first;
            split(current, v[i].first, v[i].second);
        }
        for (u32 depth = 0; !current.empty(); depth++) {
            if (depth >= MAX_STEPS || !bw.supers)
                throw std::runtime_error("invalid breadth-first LF");
            {
                for (size_t i = 0; i < std::min<size_t>(8, current.size()); i++)
                    bw.fetch_block(current[i].first);
            }
            for (size_t i = 0; i < current.size(); i++) {
                if (i + 8 < current.size())
                    bw.fetch_block(current[i + 8].first);
                const auto& r = current[i];
                wave_lf(r.first, r.second, [&](u64 a, u64 b) { split(next, a, b); });
            }
            current.swap(next);
            next.clear();
        }
        if (produced != expected)
            throw std::runtime_error("missing LF rows");
        flush();
    }
    void docs(u64 lo, u64 hi, u32* out) const {
        const std::pair<u64, u64> x{lo, hi};
        docs(&x, 1, out);
    }
};
}  // namespace ilogs_search
