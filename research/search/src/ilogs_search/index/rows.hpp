// The event of every row of the text index (rows.bin, optional): the events of a range of rows are read directly
// instead of walking from each row to a sampled position. Neighboring rows with the same byte before them stay
// neighbors after a step back in the text and belong to the same events, so most rows need no number of their own: rows
// in short runs of the BWT (and those that start with some chosen 4 bytes, so that no walk is long) have their events
// in one packed list E, in order; the others are pieces of up to 384 rows that point at consecutive entries of E. Per
// 384 rows one variable-length line (at most 64 bytes): where its stretches (of own entries, or pieces) start and which
// are own, and its first entry and piece; the few lines with more stretches than fit have two bitmaps elsewhere.
// A line that needs only an event address or an inverse-LF range uses an eight-byte handle. Other lines
// can be omitted if a backward step reaches stored records. An inverse-LF range always terminates in
// ordinary lines or direct event handles, so it never requires a recursive lookup.
#pragma once
#include "core/array.hpp"
#include "index/bwt.hpp"
#include "core/files.hpp"

namespace ilogs_search {
constexpr u64 RT_MAGIC = 0x4173776f72676c69ULL;  // "ilgrowsA"
struct RtHeader {
    u64 magic = RT_MAGIC, n = 0, ndocs = 0, ne = 0, np = 0, w = 0, lines = 0, over = 0;
    // With dict_slots != 0, event_bytes includes an eight-ID dictionary,
    // raw_ids packed IDs (including all piece targets), then inline lines.
    // Nonzero palette_bytes puts a descriptor per 64 IDs between the
    // dictionary and the compressed raw data. Piece addresses remain ordinals.
    u64 packed_size = 0, dict_slots = 0, event_bytes = 0, raw_ids = 0, palette_bytes = 0, reserved[3] = {};
};  // then the lines, the bitmaps of the lines with too many stretches, pw bits per piece, w bits per entry
constexpr u32 RT_LR = 384, RT_LW = RT_LR / 64, RT_K = 47;
struct RtLine {
    // Temporary builder markers. All three serialize as eight-byte handles without a k field.
    static constexpr u8 OWN = 252, PIECE = 253, ALIAS = 254;
    u8 e[5], p[5], low, k;
    u8 at[RT_K - 1], own[6];
};  // k stretches, or 255: at starts with the number of its bitmaps. Stretch 0 starts at row 0, stretch i at at[i - 1],
    // from stretch low on + 256; own: a bit per stretch
struct RtBits {
    u64 own[RT_LW], st[RT_LW];
};  // which rows have own entries, where pieces start
static_assert(sizeof(RtLine) == 64 && sizeof(RtHeader) == 128);
struct RowTab {
    // All accesses below span at most one page in length. Ask or verify both
    // endpoint pages only when the range straddles a page boundary.
    static void check_ends(const void* a, const void* b) {
        if (__builtin_expect(g_on_disk, 0)) {
            also_read(a);
            if ((u64)a / Disk::PAGE != (u64)b / Disk::PAGE)
                also_read(b);
        }
    }
    static void hint_ends(const void* a, const void* b) {
        hint(a);
        __builtin_prefetch(b);
        if (__builtin_expect(g_on_disk, 0) && (u64)a / Disk::PAGE != (u64)b / Disk::PAGE)
            g_disk.page(b);
    }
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
        if (x.k >= RtLine::OWN && x.k <= RtLine::ALIAS)
            return 8;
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
        const u32 units = (t >> (32 + shift)) & 15;
        if (!units)
            return nullptr;
        const u64 off = prefix(t, shift);
        if (units > 8 || off + 8 * units > h->packed_size)
            throw std::runtime_error("invalid packed row offset");
        return (const RtLine*)(packed + off);
    }
    // A raw ordinal fits in 36 bits and an inline address has bit 39 set. The unused
    // pattern 01 in bits 39:38 identifies a short record before looking at any later bytes.
    // A direct handle stores a 36-bit raw event ordinal. Inline lines retain their usual layout.
    // An alias stores the initial row, 11 bits of extra span and either a BWT byte or
    // BREAK + length of the first run. Contiguous aliases need only the initial row.
    static constexpr u64 ROW_MASK = (1ull << 36) - 1, TAG = 1ull << 38, DIRECT = 1ull << 63;
    static constexpr u32 MAX_SPAN = 2048, BREAK = 512;
    static_assert(MAX_SPAN - LR < (1u << 11) && LR < BREAK);
    static bool tagged(const RtLine& x) { return (x.e[4] & 0xc0) == 0x40; }
    static u64 handle(const RtLine& x) {
        u64 v;
        memcpy(&v, &x, 8);
        return v;
    }
    static u64 direct_handle(u64 base) { return DIRECT | TAG | base; }
    static u64 alias_handle(u64 row, u64 gap = 0, u64 info = 0) { return TAG | row | (gap << 40) | (info << 51); }
    static u32 gap(u64 v) { return (v >> 40) & 2047; }
    struct Alias {
        u64 row;
        u32 gap, info;
    };
    Alias alias(u64 v) const {
        const u64 row = v & ROW_MASK;
        const u32 extra = gap(v), info = v >> 51;
        if ((v & (3ull << 36)) || extra > MAX_SPAN - LR || row + LR + extra > h->n ||
            (!extra ? info != 0 : info >= 0xFA && (info <= BREAK || info >= BREAK + LR)))
            throw std::runtime_error("invalid row alias");
        return {row, extra, info};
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
        // Short records never consume a piece. Find the next ordinary record once
        // even if an entire group consists of omitted lines and short records.
        u64 j = 0;
        for (u64 i = 0; i < h->lines; i += PER) {
            j = std::max(i, j);
            for (; j < h->lines; j++)
                if (const auto* x = line(j)) {
                    also_read(x);
                    if (!tagged(*x)) {
                        also_read((const u8*)x + 12);
                        break;
                    }
                }
            v.push_back(j == h->lines ? h->np : piece_start(line(j)));
        }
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
    static u64 at_e(const RtHeader& h) {
        return at_p(h) + ((h.np * bits(h.dict_slots ? h.raw_ids : h.ne) + 7) / 8 + 8 + 63) / 64 * 64;
    }
    static u64 bytes(const RtHeader& h) { return at_e(h) + (h.dict_slots ? h.event_bytes : (h.ne * h.w + 7) / 8) + 64; }
    // A raw line stores the ordinal of its first ID. An inline line
    // stores a byte offset with the top bit set in its five-byte field.
    // In a Seg shift this by nine to leave room for an ordinal up to 383.
    static constexpr u64 COLD = 1ull << 39, INLINE = COLD << 9;
    const u32* dict = nullptr;
    u32 split = 0, cw = 0;
    // The final HOT tuples hold the most frequent codes, including
    // literals expanded to eight copies. Use a subindex modulo eight
    // to cover literal runs up to 16 without a second dictionary load.
    static constexpr u32 HW = 10, HOT = 1u << HW;
    u32 frequent_base = 0;
    const u64* palette = nullptr;
    u64 inline_shift = 0;
    static u64 directory_bytes(const RtHeader& h) { return h.palette_bytes ? ((h.raw_ids + 63) / 64 + 1) * 8 : 0; }
    static u64 dictionary_bytes(const RtHeader& h) { return h.dict_slots * 32 + (h.dict_slots ? HOT * 32 : 0); }
    static u64 data_at(const RtHeader& h) { return dictionary_bytes(h) + directory_bytes(h); }
    static u64 raw_bytes(const RtHeader& h) { return h.palette_bytes ? h.palette_bytes : (h.raw_ids * h.w + 7) / 8; }
    // Each descriptor holds byte offset, packed width, low bits and high-prefix
    // count. Zero prefixes means literal IDs. Segments need not respect blocks.
    inline void packet_copy(u64 ref, u32 pos, u32 size, u32* out) const {
        const u8* high = E + (ref & M40);
        const u32 width = (u8)(ref >> 40), low = (u8)(ref >> 48), count = (u8)(ref >> 56);
        const u8* p = high + 2 * count;
        if (size == 1) {
            u64 word;
            const u32 offset = width * pos;
            memcpy(&word, p + (offset >> 3), 8);
            u32 code = (u32)_bzhi_u64(word >> (offset & 7), width);
            if (count) {
                uint16_t top;
                memcpy(&top, high + 2 * (code >> low), 2);
                code = (u32)top << low | _bzhi_u32(code, low);
            }
            *out = code;
        } else if (count) {
            const auto prefixes =
                _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)high)), low);
            const auto mask = _mm512_set1_epi32((1u << low) - 1);
            for (u32 i = 0; i < size; i += 16) {
                const auto packed = unpack16(p, (i + pos) * width, width);
                const auto head = _mm512_permutexvar_epi32(_mm512_srli_epi32(packed, low), prefixes);
                const auto result = _mm512_or_si512(head, _mm512_and_si512(mask, packed));
                _mm512_mask_storeu_epi32(out + i, (1u << std::min(16u, size - i)) - 1, result);
            }
        } else {
            for (u32 i = 0; i < size; i += 16)
                _mm512_mask_storeu_epi32(out + i, (1u << std::min(16u, size - i)) - 1,
                                         unpack16(p, (pos + i) * width, width));
        }
    }
    [[gnu::noinline]] void copy_palette(u64 e, u32 n, u32* out) const {
        while (n) {
            const u32 pos = e & 63, size = std::min(n, 64 - pos);
            packet_copy(palette[e >> 6], pos, size, out);
            e += size;
            n -= size;
            out += size;
        }
    }
    void set_slots(const u8* p) {
        split = h->ndocs;
        cw = bits(h->ndocs + h->dict_slots);
        dict = (const u32*)p;
        frequent_base = split + h->dict_slots;
        if (h->palette_bytes) {
            palette = (const u64*)(p + dictionary_bytes(*h));
            inline_shift = (h->raw_ids * h->w + 7) / 8 - h->palette_bytes;
        }
    }
    static u64 start(u64 base) { return base & COLD ? base << 9 : base; }
    static u64 address(u64 e) { return (e >> 9) & (COLD - 1); }
    void event_range(u64 e, u32 n, const u8*& a, const u8*& z) const {
        if (e & INLINE) {
            const u64 at = address(e) - inline_shift, max = h->event_bytes - data_at(*h);
            a = E + at;
            z = E + std::min(max, at + 14 + ((e & 511) + n + 63) / 64 * (8 + 8 * cw));
        } else if (palette) {
            const u64 x = palette[e >> 6], y = palette[(e + n - 1) >> 6];
            a = E + (x & M40) + 2 * (u8)(x >> 56) + ((e & 63) * (u8)(x >> 40) >> 3);
            z = E + (y & M40) + 2 * (u8)(y >> 56) + (((1 + ((e + n - 1) & 63)) * (u8)(y >> 40)) >> 3);
            __builtin_prefetch(E + (x & M40));
            if (g_on_disk)
                a = E + (x & M40);
        } else {
            a = E + (e * w >> 3);
            z = E + ((e + n) * w >> 3);
        }
    }
    // Each packet begins with the mask of code starts. The preceding
    // starts count codes, and distance from the last start is the offset
    // within a tuple. A literal code repeats until the next start.
    // A tuple has at most eight IDs, a repeat at most sixteen. Thus 31
    // mask bits always cover a result vector and its preceding start.
    [[gnu::noinline]] void copy_slots(u64 e, u32 n, u32* out) const {
        const auto low = _mm512_set1_epi32(split);
        const auto lane = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        const u8* line = E + (address(e) - inline_shift);
        while (n) {
            const u32 j = e & 63;
            uint16_t loc;
            memcpy(&loc, line + 2 * ((e >> 6) & 7), 2);
            const u8* p = line + (loc & 0x7fff);
            u64 starts;
            memcpy(&starts, p, 8);
            p += 8;
            const u64 preceding = _bzhi_u64(starts, j + 1);
            const u32 pos = 63 - __builtin_clzll(preceding);
            const u32 b = __builtin_popcountll(preceding) - 1;
            const u8* cold = p;
            u64 hotmask = 0;
            // The high bit of the packet offset signals a bit per
            // code, followed by two packed streams. Counts of one and
            // zero bits before an ordinal locate its value.
            if (loc & 0x8000) {
                const u32 count = __builtin_popcountll(starts);
                memcpy(&hotmask, p, 8);
                hotmask = _bzhi_u64(hotmask, count);
                p += (count + 7) / 8;
                cold = p + (__builtin_popcountll(hotmask) * HW + 7) / 8;
            }
            if (n == 1) {
                const u32 nh = __builtin_popcountll(_bzhi_u64(hotmask, b));
                const bool frequent = (hotmask >> b) & 1;
                const u32 at = frequent ? nh * HW : (b - nh) * cw;
                u64 x;
                memcpy(&x, (frequent ? p : cold) + (at >> 3), 8);
                u32 code = _bzhi_u64(x >> (at & 7), frequent ? HW : cw);
                if (frequent)
                    code += frequent_base;
                *out = code < split ? code : dict[8 * (code - split) + ((j - pos) & 7)];
                return;
            }
            const u32 k = std::min(n, 64 - j);
            const u64 bits = starts >> pos;
            for (u32 q = 0; q < k; q += 16) {
                const u32 m = std::min(16u, k - q), x = q + j - pos;
                const __mmask16 on = (1u << m) - 1;
                const u64 before = _bzhi_u64(bits, x + 1);
                const u32 t = 63 - __builtin_clzll(before);
                const u32 at = b + __builtin_popcountll(before) - 1;
                const __m512i offset = _mm512_add_epi32(lane, _mm512_set1_epi32(x - t));
                const __m512i prefix = _mm512_sllv_epi32(_mm512_set1_epi32(-2), offset);
                const __m512i masks = _mm512_andnot_si512(prefix, _mm512_set1_epi32((u32)(bits >> t)));
                const __m512i ranks = _mm512_sub_epi32(_mm512_popcnt_epi32(masks), _mm512_set1_epi32(1));
                const __m512i sub =
                    _mm512_sub_epi32(_mm512_add_epi32(offset, _mm512_lzcnt_epi32(masks)), _mm512_set1_epi32(31));
                auto next = [&] {
                    if (!hotmask)
                        return unpack16(cold, at * cw, cw);
                    const u32 nh = __builtin_popcountll(_bzhi_u64(hotmask, at));
                    const __mmask16 hot = hotmask >> at;
                    const auto hcodes = unpack16(p, nh * HW, HW);
                    const auto values = _mm512_add_epi32(hcodes, _mm512_set1_epi32(frequent_base));
                    const auto rare = unpack16(cold, (at - nh) * cw, cw);
                    return _mm512_mask_expand_epi32(_mm512_maskz_expand_epi32(hot, values), ~hot, rare);
                };
                const auto codes = _mm512_permutexvar_epi32(ranks, next());

                const __m512i index = _mm512_add_epi32(_mm512_slli_epi32(_mm512_sub_epi32(codes, low), 3),
                                                       _mm512_and_si512(sub, _mm512_set1_epi32(7)));
                const __mmask16 ref = on & _mm512_cmpge_epu32_mask(codes, low);
                const __m512i values = _mm512_mask_i32gather_epi32(codes, ref, index, dict, 4);
                _mm512_mask_storeu_epi32(out + q, on, values);
            }
            out += k;
            n -= k;
            e += k;
        }
    }
    void set(const u8* p) {
        palette = nullptr;
        inline_shift = 0;
        h = (const RtHeader*)p;
        positions = (const u64*)(p + sizeof(RtHeader));
        packed = p + at_lines(*h);
        O = (const RtBits*)(p + at_maps(*h));
        P = p + at_p(*h);
        E = p + at_e(*h);
        if (h->dict_slots) {
            set_slots(E);
            E += data_at(*h);
        }
        w = (u32)h->w;
        pw = bits(h->dict_slots ? h->raw_ids : h->ne);
        pm = (1ULL << pw) - 1;
    }
    void open(const std::string& f, bool ram, u64 n, u64 ndocs) {
        if (access(f.c_str(), F_OK))
            return;
        r.open_file(f, ram);
        const RtHeader* x = (const RtHeader*)r.p;
        if (r.n < sizeof(RtHeader) || x->magic != RT_MAGIC || x->n != n || x->ndocs != ndocs || r.n < bytes(*x))
            throw std::runtime_error(Region::unfit(f));
        if (n > ROW_MASK || x->lines != (n + LR - 1) / LR || x->np > n || x->over > x->lines || (x->packed_size & 7) ||
            x->packed_size > 64 * x->lines || x->ne > n || x->w != bits(ndocs) || x->dict_slots > (1ull << 22) ||
            x->raw_ids > x->ne ||
            (x->dict_slots && (x->w > 30 || x->event_bytes >= COLD || x->palette_bytes > (x->raw_ids * x->w + 7) / 8 ||
                               x->event_bytes < data_at(*x) + raw_bytes(*x))))
            throw std::runtime_error(Region::unfit(f));
        set(r.p);
        h = (const RtHeader*)r.held(0, sizeof(RtHeader));
        if (h->dict_slots)
            set_slots(r.held(at_e(*h), data_at(*h)));  // palette and dictionary stay resident
        positions = (const u64*)r.held(sizeof(RtHeader), (h->lines / 8 + 1) * 8);
    }
    explicit operator bool() const { return h; }
    u64 piece(u64 i) const {
        u64 v;
        memcpy(&v, P + (i * pw >> 3), 8);
        return v >> (i * pw & 7) & pm;
    }
    void pf(u64 e, u32 n) const {
        const u8 *a, *z;
        event_range(e, n, a, z);
        if (g_on_disk)
            hint_pages(a, z - a + 64);  // copy reads whole vectors
        for (; a < z; a += 64)
            __builtin_prefetch(a);
        __builtin_prefetch(z);
    }
    // Sixteen 1..31-bit IDs fit in a 64-byte load even at bit 7.
    // Widths over 25 may need a fifth byte for an unaligned ID.
    static inline __m512i unpack16(const u8* base, u64 b, u32 w, u64 valid = ~0ull) {
        const __m512i lanes = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        const __m512i pos = _mm512_add_epi32(_mm512_mullo_epi32(lanes, _mm512_set1_epi32(w)), _mm512_set1_epi32(b & 7));
        const __m512i permute = _mm512_add_epi8(
            _mm512_shuffle_epi8(_mm512_srli_epi32(pos, 3), _mm512_set4_epi32(0x0c0c0c0c, 0x08080808, 0x04040404, 0)),
            _mm512_set1_epi32(0x03020100));
        const __m512i source = _mm512_maskz_loadu_epi8(valid, base + (b >> 3));
        const __m512i shifted =
            _mm512_srlv_epi32(_mm512_permutexvar_epi8(permute, source), _mm512_and_si512(pos, _mm512_set1_epi32(7)));
        if (w <= 25)
            return _mm512_and_si512(shifted, _mm512_set1_epi32((1u << w) - 1));
        const auto high = _mm512_permutexvar_epi8(_mm512_add_epi8(permute, _mm512_set1_epi8(4)), source);
        const auto left = _mm512_sub_epi32(_mm512_set1_epi32(32), _mm512_and_si512(pos, _mm512_set1_epi32(7)));
        const auto word = _mm512_or_si512(shifted, _mm512_sllv_epi32(high, left));
        return _mm512_and_si512(word, _mm512_set1_epi32((1u << w) - 1));
    }
    // entries [e, e + n) to o (which has room for 7 more)
    void copy(u64 e, u32 n, u32* o) const {
        if (e & INLINE)
            return copy_slots(e, n, o);
        if (palette)
            return copy_palette(e, n, o);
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
    size_t direct_handle_segs(u64 v, u32 a, u32 b, Seg* s) const {
        const u64 base = v & ROW_MASK;
        if (v != direct_handle(base) || base + b > (h->dict_slots ? h->raw_ids : h->ne))
            throw std::runtime_error("invalid direct row handle");
        s[0] = {base + a, b - a, 1};
        return 1;
    }
    // Alias targets cannot be omitted and cannot be aliases, even across line boundaries.
    size_t terminal_segs(u64 i, u32 a, u32 b, Seg* s) const {
        const auto* x = line(i);
        if (!x)
            throw std::runtime_error("missing row alias target");
        check_ends(x, (const u8*)x + 63);
        if (tagged(*x))
            return direct_handle_segs(handle(*x), a, b, s);
        if (x->k == 255) {
            const u64 j = get5(x->at);
            if (j >= h->over)
                throw std::runtime_error("invalid row alias bitmap");
            check_ends(O + j, (const u8*)(O + j + 1) - 1);
        } else if (!x->k || x->k > RT_K)
            throw std::runtime_error("invalid row alias target");
        return direct_segs(*x, a, b, s);
    }
    size_t mapped_segs(u64 y, u64 end, Seg* s) const {
        size_t n = 0;
        while (y < end) {
            const u64 i = y / LR, z = std::min(end, (i + 1) * LR);
            n += terminal_segs(i, y - i * LR, z - i * LR, s + n);
            y = z;
        }
        return n;
    }

    // Select occurrences [a,b) of byte c in the successor interval. Split every
    // selected run at line boundaries. At most b-a nonempty pieces can result.
    [[gnu::noinline]] size_t gapped_segs(u64 p, u64 end, u8 c, u32 a, u32 b, Seg* s) const {
        if (!bw.supers)
            throw std::runtime_error("missing BWT for row alias");
        struct Run {
            uint16_t a, b;
        };
        Run runs[LR];
        u32 total = 0;
        u64 rank = 0;
        const auto emit = [&](u64 y, u64 z) {
            const u64 lo = std::max<u64>(a, rank), hi = std::min<u64>(b, rank + (z - y));
            for (u64 x = y + (lo - rank); x < y + (hi - rank);) {
                const u64 next = std::min(y + (hi - rank), (x / LR + 1) * LR);
                runs[total++] = {(uint16_t)(x - p), (uint16_t)(next - p)};
                x = next;
            }
            rank += z - y;
        };
        const u64 block = bw.block_rows;
        for (u64 base = p & ~(block - 1); base < end && rank < b; base += block) {
            const u64 first = std::max(base, p), last = std::min(end, base + block);
            const u8* data = bw.block_runs(base);
            const u32 num = RunLengthBwt::runs_of(data);
            const u8* head = data + 4 + 2 * ((const uint16_t*)data)[1];
            if (num == 0xffff) {
                for (u64 y = first; y < last && rank < b;) {
                    if (head[y - base] != c) {
                        y++;
                        continue;
                    }
                    const u64 start = y++;
                    while (y < last && head[y - base] == c)
                        y++;
                    emit(start, y);
                }
            } else {
                RunLengthBwt::Lengths tmp;
                const u8* len = tmp.get(data, head, num);
                u32 off = 0;
                u32 j = RunLengthBwt::find_run(len, num, (u32)(first - base), off);
                for (u64 y = base + off; y < last && j < num && rank < b; j++) {
                    const u64 z = std::min(last, y + len[j] + 1);
                    if (head[j] == c)
                        emit(std::max(y, first), z);
                    y = z;
                }
            }
        }
        if (rank < b)
            throw std::runtime_error("short row alias range");

        // Decode each touched line once, then intersect its event segments with the
        // selected runs. A piece stores its within-piece offset in the upper bits.
        Seg row[LR];
        size_t n = 0;
        for (u32 j = 0; j < total;) {
            const u64 first = p + runs[j].a, k = first / LR;
            u32 last = j + 1;
            while (last < total && p + runs[last].a < (k + 1) * LR)
                last++;
            const u64 stop = p + runs[last - 1].b;
            if (last == j + 1) {
                n += terminal_segs(k, first - k * LR, stop - k * LR, s + n);
                j = last;
                continue;
            }
            const size_t m = terminal_segs(k, first - k * LR, stop - k * LR, row);
            u64 off = first;
            for (size_t i = 0; i < m; i++) {
                const Seg t = row[i];
                const u64 next = off + t.n;
                while (j < last && p + runs[j].a < next) {
                    const u64 lo = std::max(off, p + runs[j].a), hi = std::min(next, p + runs[j].b);
                    const u64 address = t.at + ((lo - off) << (t.own ? 0 : 40));
                    s[n++] = {address, (u32)(hi - lo), t.own};
                    if (p + runs[j].b > next)
                        break;
                    j++;
                }
                off = next;
            }
            if (j != last)
                throw std::runtime_error("incomplete row alias");
        }
        return n;
    }
    // Stretches of rows [a,b) of a line. A segment refers either to consecutive
    // own entries or to a piece (piece number plus the within-piece offset << 40).
    size_t segs(const RtLine& x, u32 a, u32 b, Seg* s) const {
        if (!tagged(x))
            return direct_segs(x, a, b, s);
        const u64 v = handle(x);
        if (v & DIRECT)
            return direct_handle_segs(v, a, b, s);
        const Alias ref = alias(v);
        if (!ref.gap)
            return mapped_segs(ref.row + a, ref.row + b, s);
        if (ref.info < BREAK)
            return gapped_segs(ref.row, ref.row + LR + ref.gap, (u8)ref.info, a, b, s);
        const u32 split = ref.info - BREAK;
        const u64 p = ref.row, q = p + ref.gap;
        size_t n = 0;
        if (a < split)
            n = mapped_segs(p + a, p + std::min(b, split), s);
        if (b > split)
            n += mapped_segs(q + std::max(a, split), q + b, s + n);
        return n;
    }
    size_t direct_segs(const RtLine& x, u32 a, u32 b, Seg* s) const {
        if (x.k == 255)
            return segs(O[get5(x.at)], start(get5(x.e)), get5(x.p), a, b, s);
        size_t n = 0;
        u64 e = start(get5(x.e)), p = get5(x.p), own = 0;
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
                    hint_ends(x, (const u8*)x + 63);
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
                        check_ends(p, (const u8*)p + 63);
                        if (tagged(*p)) {
                            const u64 v = handle(*p);
                            if (!(v & DIRECT)) {
                                const Alias ref = alias(v);
                                const u64 end = ref.row + LR + ref.gap - 1;
                                if (ref.gap && ref.info < BREAK && bw.supers) {
                                    bw.fetch_block(ref.row);
                                    if ((ref.row >> bw.block_shift) != (end >> bw.block_shift))
                                        bw.fetch_block(end);
                                }
                                for (u64 a = ref.row / LR; a <= end / LR; a++)
                                    if (const auto* src = line(a)) {
                                        hint_ends(src, (const u8*)src + 63);
                                    }
                            }
                        } else if (p->k == 255) {
                            const RtBits* o = O + get5(p->at);
                            hint_ends(o, (const u8*)(o + 1) - 1);
                            __builtin_prefetch((const u8*)o + 64);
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
                    if (G > 16 && x && !tagged(*x) && x->k == 255) {
                        const RtBits* o = O + get5(x->at);
                        check_ends(o, (const u8*)(o + 1) - 1);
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
                        else if (s[y].own) {
                            if (palette && !(s[y].at & INLINE))
                                __builtin_prefetch(palette + (s[y].at >> 6));
                            else
                                pf(s[y].at, s[y].n);
                        }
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
                    const u8* ptr = P + ((s[y].at & M40) * pw >> 3);
                    check_ends(ptr, ptr + 7);
                    s[y].at = piece(s[y].at & M40) + (s[y].at >> 40);
                    if (palette)
                        __builtin_prefetch(palette + (s[y].at >> 6));
                    else
                        pf(s[y].at, s[y].n);
                }
            // Within a single packet, retain its descriptor and offset
            // in the segment until all data requests have been issued.
            if (palette)
                for (size_t y = 0; y < k; y++) {
                    auto& x = s[y];
                    if (x.own == 2 || (x.at & INLINE))
                        continue;
                    const u32 pos = x.at & 63;
                    if (pos + x.n > 64) {
                        pf(x.at, x.n);
                        continue;
                    }
                    x.own = 4 + pos;
                    x.at = palette[x.at >> 6];
                    const u8* const p = E + (x.at & M40);
                    const u32 bytes = 2 * (u8)(x.at >> 56) + ((pos + x.n) * (u8)(x.at >> 40) >> 3);
                    if (g_on_disk)
                        hint_pages(p, bytes + 64);
                    __builtin_prefetch(p);
                    __builtin_prefetch(p + bytes);
                }
            all_asked();
            for (size_t y = 0; y < k; y++) {
                if (s[y].own == 2) {
                    recover(s[y].at, s[y].n, out, depth);
                    out += s[y].n;
                    continue;
                }
                if (s[y].own >= 4) {
                    const u32 pos = s[y].own - 4;
                    const u64 ref = s[y].at;
                    if (G > 16) {
                        const u8* const p = E + (ref & M40);
                        check_ends(p, p + 2 * (u8)(ref >> 56) + ((pos + s[y].n) * (u8)(ref >> 40) >> 3));
                    }
                    packet_copy(ref, pos, s[y].n, out);
                    out += s[y].n;
                    continue;
                }
                if (G > 16 && s[y].n) {  // the numbers of events that are not there would be used as places
                    const u8 *a, *z;
                    event_range(s[y].at, s[y].n, a, z);
                    check_ends(a, z);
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
        const auto A = bw.all_prefixes(a), B = bw.all_prefixes(z);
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
