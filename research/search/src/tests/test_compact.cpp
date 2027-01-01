// Independent suffix-order and BWT rank checks. Run with the test_compact.mk target.
#include "rows_table.hpp"
#include "libsais.h"
#include <random>
#include <cassert>

using namespace ilogs_search;

static void check_rows() {
    omp_set_num_threads(4);
    std::mt19937_64 r(127);
    uint64_t lines = 0, total = 0, queries = 0;
    const char letters[] = "e ror: error\n0123456789/abCdEf";
    for (int style = 0; style < 6; style++) {
        const u64 n = style == 0 ? 131072 : style == 1 ? 196608 : 441927 + style;
        std::vector<u8> text(n + 8);
        std::vector<u32> event(n);
        u32 docs = 0;
        for (u64 p = 0; p + 1 < n;) {
            event[p] = docs;
            text[p++] = 0xff;
            u64 len = style == 5 ? r() % 8 : 100 + r() % 800;
            for (u64 j = 0; j < len && p + 1 < n; j++) {
                event[p] = docs;
                u8 c = 0;
                if (style == 0)
                    c = "e8"[j % 2];
                if (style == 1)
                    c = "1a2b3c4d___"[r() % 11];
                if (style == 2)
                    c = (u8)(r() % 240);
                if (style == 3)
                    c = letters[r() % (sizeof(letters) - 1)];
                if (style == 4)
                    c = (j % 130 == 0) ? r() % 175 : "a0A0e9T1 "[j % 9];
                if (style == 5)
                    c = "0a_1.B"[r() % 6];
                text[p++] = c;
            }
            ++docs;
        }
        text[n - 1] = 0xfa;
        event[n - 1] = docs - 1;
        std::vector<int32_t> sa(n);
        assert(!libsais(text.data(), sa.data(), (int)n, 0, nullptr));
        std::vector<u8> data(n + 128, 0);
        std::vector<u32> ids(n + 16, 0);
        u8* b = data.data() + 64;
        for (u64 i = 0; i < n; i++) {
            b[i] = text[sa[i] ? sa[i] - 1 : n - 1];
            ids[i] = event[sa[i]];
        }
        std::vector<Line> marks((n + LB - 1) / LB);
        for (u64 i = 0; i < n; i += 1024)
            marks[i / LB].w[(i % LB) >> 6] |= 1ULL << (i % 64);
        RunLengths runs(n);
        RunLengths::Room room(runs);
        KeptEvents kept(n, docs);
        Memory::Part part(kept.memory);
        RowOptions opt;
        for (u64 k = 0; k < runs.ns; k++) {
            u64 m = std::min(n - k * RSB, RSB);
            u64 few[RSB / 64] = {};
            runs.block(k, b + k * RSB, m, marks.data(), opt.short_run, few, room);
            if (!m)
                continue;
            for (u64 i = 0; i < m; i++) {
                u32 q = 0;
                memcpy(&q, text.data() + sa[k * RSB + i], 4);
                if ((q & 255) >= 0xFA || opt.chosen(q))
                    few[i / 64] |= 1ULL << (i % 64);
            }
            kept.add(k, m, ids.data() + k * RSB, few, part);
        }
        Shard s;
        s.h.n = n;
        s.h.ndocs = docs;
        u64 size;
        u8* p = runs.join(s.h, 1, size);
        s.bwt.init(p, n, s.h.nlines);
        s.bwt.marks = true;
        RowsBuilder write(s, kept);
        write.make();
        assert(!write.wrong_blocks());
        RowTab read;
        read.set(write.file);
        read.bind(s.bwt, s.h.C);
        u64 omitted = 0;
        std::vector<u32> tmp(n + 8);
        read.docs(0, n, tmp.data());
        assert(std::equal(tmp.begin(), tmp.begin() + n, ids.begin()));
        const auto check_bag = [&](const std::vector<std::pair<u64, u64>>& ranges) {
            std::vector<int> counts(docs, 0);
            u64 len = 0;
            for (auto [a, z] : ranges) {
                for (u64 i = a; i < z; i++)
                    counts[ids[i]]++;
                len += z - a;
            }
            std::vector<u32> output(len + 8, ~0u);
            read.bag(ranges.data(), ranges.size(), output.data());
            for (u64 j = 0; j < len; j++) {
                assert(output[j] < docs);
                assert(--counts[output[j]] >= 0);
            }
            assert(std::all_of(counts.begin(), counts.end(), [](int k) { return !k; }));
        };
        check_bag({{0, n}});
        for (u64 length : {1, 5, 95, 96, 384, 1023, 2048, 2049, 6144, 8192, 65536}) {
            std::vector<std::pair<u64, u64>> many;
            for (int i = 0; i < 18; i++) {
                const u64 x = r() % n;
                many.push_back({x, std::min(n, x + length)});
                if (i % 3 == 0)
                    many.push_back(many.back());
            }
            check_bag(many);
        }
        for (u64 i = 0; i < read.h->lines; i++)
            if (!read.line(i)) {
                ++omitted;
                const u64 a = i * RowTab::LR;
                for (int len : {1, 2, 3, 4, 5, 6, 7, 64, 199, 383, 384, 385, 1024}) {
                    u64 lo = a + (r() % 384), hi = std::min(n, lo + len);
                    read.docs(lo, hi, tmp.data());
                    assert(std::equal(tmp.begin(), tmp.begin() + hi - lo, ids.begin() + lo));
                    ++queries;
                }
            }
        lines += omitted;
        total += n;
        printf("synthetic style=%d n=%llu skipped=%llu\n", style, (unsigned long long)n, (unsigned long long)omitted);
        write.drop();
        big_free(p, size);
    }
    assert(lines > 0);
    printf("PASS: %llu rows, %llu omitted lines, %llu skipped-interval queries\n", (unsigned long long)total,
           (unsigned long long)lines, (unsigned long long)queries);
}

static void check_bwt() {
    std::mt19937_64 rng(44);
    u64 trials = 0, cases = 0;
    for (int n0 :
         {1, 2, 4, 63, 64, 65, 127, 255, 256, 257, 1023, 1024, 1025, 1032, 2048, 65535, 65536, 65537, 131072, 135007})
        for (int mode = 0; mode < 7; mode++) {
            const u64 n = n0;
            std::vector<u8> data(n + 128);
            u8* b = data.data() + 64;
            std::vector<Line> mk((n + LB - 1) / LB);
            for (u64 i = 0; i < n; i++) {
                switch (mode) {
                case 0:
                    b[i] = 1;
                    break;
                case 1:
                    b[i] = i % 255;
                    break;
                case 2:
                    b[i] = rng() % 67;
                    break;
                case 3:
                    b[i] = i < 254 ? i : 254;
                    break;
                case 4:
                    b[i] = i % 550 < 349 ? 240 : 0;
                    break;
                case 5:
                    b[i] = rng() % 3 ? (i ? b[i - 1] : 0) : rng() % 181;
                    break;
                case 6:
                    b[i] = rng() % 257 ? (i ? b[i - 1] : 0) : rng() % 255;
                    break;
                }
                if ((rng() & 15) == 0 || mode == 4)
                    mk[i / LB].w[(i % LB) >> 6] |= 1ULL << (i % 64);
            }
            RunLengths r(n);
            RunLengths::Room room(r);
            for (u64 k = 0; k < r.ns; k++) {
                u64 few[RSB / 64] = {};
                u64 m = std::min(RSB, n - k * RSB);
                r.block(k, b + k * RSB, m, mk.data(), 3, few, room);
                for (u64 a = 0, j; a < m; a = j) {
                    for (j = a + 1; j < m && b[k * RSB + a] == b[k * RSB + j]; ++j) {
                    }
                    bool expect = j - a < 3 || b[k * RSB + a] >= 0xfa;
                    for (u64 z = a; z < j; z++)
                        assert(((few[z / 64] >> (z & 63)) & 1) == expect);
                }
            }
            Header h{};
            u64 bytes;
            u8* p = r.join(h, 1, bytes);
            RunLengthBwt reader;
            reader.init(p, n, h.nlines);
            reader.marks = true;
            u64 counts[256] = {};
            for (u64 i = 0; i <= n; i++) {
                if (i % 1024 == 0 || i == n || i < 256 || (i % 1093 == 0)) {
                    for (u32 c = 0; c < 256; c++) {
                        assert(reader.rank(c, i) == counts[c]);
                        ++trials;
                    }
                }
                if (i == n)
                    break;
                u64 local;
                u8 c = reader.sym_in(i, local);
                assert(c == b[i] && reader.sym(i) == c);
                assert(local + reader.head(c, i) == counts[c]);
                assert(reader.rank(c, i) == counts[c]);
                ++trials;
                for (u64 sym : {u64(c), (i * 1911 + 117) % 256}) {
                    u64 a = i - std::min(i, (i * 47) % 1024), b = i, keep = a;
                    reader.rank_pair((u8)sym, a, b);
                    assert(a == reader.rank((u8)sym, keep) && b == counts[sym]);
                }
                ++counts[c];
            }
            for (int c = 0; c < 256; c++)
                assert(h.C[c + 1] - h.C[c] == counts[c]);
            big_free(p, bytes);
            ++cases;
        }
    printf("PASS: %llu trials, %llu cases covering runs, raw data, empty tails, full supers and marks.\n",
           (unsigned long long)trials, (unsigned long long)cases);
}

static void check_upper_bounds() {
    std::mt19937_64 rng(78322);
    for (u32 last : {0u, 5u, 17u, 4096u, 67890u, 13423144u, 39137751u, 0xfffffffeu}) {
        constexpr u64 n = 16384;
        std::vector<MxCode> values(n);
        MxValues v{values.data(), last};
        u32 previous = 0;
        for (u32 x = 0; x <= v.code(0); x++) {
            const u32 upper = v.bound((MxCode)x);
            assert(upper <= last);
            if (x)
                assert(upper < previous);
            assert(v.code(upper) == x);
            previous = upper;
        }
        for (u64 i = 0; i < n; i++) {
            const u32 id = i < n / 2 && i <= last ? last - i : rng() % (1ull + last);
            values[i] = v.code(id);
            assert(v[i] >= id && v[i] <= last);
            if (v[i] >= v.certain_begin())
                assert(id == v[i]);
        }
        for (u64 i = 0; i < n; i += 16) {
            u32 x[16];
            _mm512_storeu_si512(x, v.get(i));
            for (u32 j = 0; j < 16; j++)
                assert(x[j] == v[i + j]);
        }
    }
    puts("PASS: upper bounds, monotonicity, exact tail, scalar and vector retrieval.");
}

static void check_packing() {
    check_upper_bounds();
    std::mt19937_64 rng(321);
    for (u64 w = 1; w <= 32; ++w) {
        KeptEvents keep(65536, 1ULL << w);
        Memory::Part part(keep.memory);
        std::vector<u32> d(65536 + 16);
        std::vector<u64> bits(1024);
        for (u64 n : {1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 67, 1023, 32770, 65536}) {
            for (u32 i = 0; i < n; ++i)
                d[i] = rng() & ((1ULL << w) - 1);
            for (u32 pass = 0; pass < 4; ++pass) {
                for (auto& b : bits)
                    b = pass == 0 ? 0 : pass == 1 ? ~0ULL : pass == 2 ? rng() : rng() & rng() & rng();
                keep.add(0, n, d.data(), bits.data(), part);
                std::vector<u32> selected;
                for (u64 i = 0; i < n; ++i)
                    if (bits[i / 64] >> (i % 64) & 1) {
                        assert(keep.has(i) && keep.at(i) == d[i]);
                        selected.push_back(d[i]);
                    }
                std::vector<u8> ref((selected.size() + 128) * 4 + 16), test(ref.size());
                u64 off = rng() % 8;
                BitWriter r(ref.data(), off), t(test.data(), off);
                for (u64 i = 0; i < selected.size();) {
                    u64 m = std::min<u64>(selected.size() - i, 1 + rng() % 512);
                    if (rng() % 5 == 0) {
                        t.put(selected[i], w);
                        r.put(selected[i], w);
                        ++i;
                        continue;
                    }
                    t.copy_bits(keep.blocks[0].e, i * w, m * w);
                    for (u64 j = 0; j < m; ++j)
                        r.put(selected[i + j], w);
                    i += m;
                }
                r.end();
                t.end();
                assert(test == ref);
            }
        }
    }
    puts("PASS: 32 entry widths, 19 lengths, 4 selection modes, packed slices and insertions.");
}

// Verify every partial vector width, both types of escaped byte and the
// switch from raw to packed runs on high-entropy blocks. Check the two
// rank endpoints against independently accumulated counts.
static void check_joint_runs() {
    RunLengths r(65536);
    RunLengths::Room room(r);
    u64 tails = 0, packed = 0, dense = 0, raw = 0, sparse = 0, checks = 0;
    u64 palette_tails = 0, palette_blocks = 0, literals = 0;
    for (u32 m = 1; m <= 1024; m++)
        for (u32 mode = 0; mode < 7; mode++) {
            u8 bytes[1152] = {};
            u8* text = bytes + 64;
            u32 at = 0;
            for (u32 j = 0; at < m; j++) {
                u32 n = 1;
                u8 c = 'a' + j % 24;
                switch (mode) {
                case 0:
                    c = j % 241;
                    break;
                case 1:
                    n = 1 + (j % 2);
                    break;
                case 2:
                    n = 1 + ((j * 11 + m) % 5);
                    if (j % 9 == 1)
                        c = 0;
                    if (j % 11 == 3)
                        c = 128 + (j + m) % 128;
                    break;
                case 3:
                    c = (j % 2) ? 'Z' : 1;
                    n = 31;
                    break;
                case 5:
                    c = '0' + j % 10;
                    n = j % 11 ? 1 : 2;
                    break;
                case 6:
                    c = 'a' + j % 4;
                    if (j % 13 == 0)
                        c = 128 + (j + m) % 128;
                    if (j % 17 == 1)
                        c = 0;
                    n = j % 31 == 3 ? 14 : 1 + j % 2;
                    break;
                case 4:
                    n = j % 47 == 13 ? 255 : 1 + (j % 3 == 0);
                    if (j % 8 == 1)
                        c = 'Q';
                    if (j % 11 == 4)
                        c = 255;
                    break;
                }
                const u32 end = std::min(m, at + n);
                memset(text + at, c, end - at);
                at = end;
            }
            Line marks[(1024 + LB - 1) / LB] = {};
            u64 few[RSB / 64] = {};
            r.block(0, text, m, marks, 3, few, room);
            const u8* block = room.o.data() + RunLengthBwt::Marks::bytes(0);
            const u32 field = ((const uint16_t*)block)[0], nr = RunLengthBwt::runs_of(block);
            const u8* p = block + 4 + 2 * ((const uint16_t*)block)[1];
            const u32 physical = RunLengthBwt::run_bytes(field, m, p);
            assert(physical <= m);
            const bool encoded = field != 0xffff && (field & 0x8000);
            if (encoded) {
                packed++;
                if (p[3] & 128) {
                    palette_tails |= 1ULL << (nr % 64);
                    palette_blocks++;
                    const u32 ns = p[4] + 256u * p[5], nl = p[2] + 256u * (p[3] & 127);
                    u32 literal = 22 + (nr + 1) / 2, sym = ns, len = nl, at = 0;
                    assert(22 < physical && literal <= ns && ns <= nl && nl <= physical);
                    for (u32 j = 0; j < nr; j++) {
                        const u8 idx = p[22 + j / 2] >> (4 * (j % 2)) & 15;
                        if (idx == 15) {
                            assert(literal < ns);
                            literals++;
                        }
                        const u8 code = idx == 15 ? p[literal++] : p[6 + idx];
                        u8 c;
                        if (code == 97 || code == 195) {
                            assert(sym < nl);
                            c = p[sym++];
                        } else
                            c = RunLengthBwt::alphabet[code];
                        u32 n = 1;
                        if (code >= 196)
                            n = 2;
                        else if (code >= 98) {
                            assert(len < physical);
                            n += p[len++];
                        }
                        for (u32 x = 0; x < n; x++)
                            assert(at < m && text[at++] == c);
                    }
                    assert(at == m && literal == ns && sym == nl && len == physical);
                }
                tails |= 1ULL << (nr % 64);
                dense += 2 * nr >= m;
            } else if (field == 0xffff)
                raw++;
            else
                sparse++;
            RunLengthBwt::Lengths temp;
            const u8* h = p;
            const u8* lens = temp.get(block, h, nr);
            u32 n = 0;
            if (nr == 0xffff) {
                assert(!lens && !memcmp(text, h, m));
            } else {
                for (u32 j = 0; j < nr; j++)
                    for (u32 k = 0; k <= lens[j]; k++)
                        assert(n < m && text[n++] == h[j]);
                assert(n == m);
            }
            u32 counts[256] = {};
            for (u32 i = 0; i <= m; i++) {
                const u8 c = i == m ? text[m - 1] : text[i];
                assert(RunLengthBwt::scan(block, i, c) == counts[c]);
                if (encoded) {
                    const u32 left = i > 13 ? i - 13 : 0;
                    u32 first = 0;
                    assert(RunLengthBwt::coupled<true>(p, nr, i, c, left, first) == counts[c]);
                    u32 actual = first;
                    for (u32 k = left; k < i; k++)
                        actual += text[k] == c;
                    assert(actual == counts[c]);
                }
                if (i < m)
                    counts[c]++;
                ++checks;
            }
        }
    assert(packed && dense && raw && sparse && tails == ~0ULL);
    printf("Palettes %lu, cases with escape %lu, tail widths %u\n", (unsigned long)palette_blocks,
           (unsigned long)literals, __builtin_popcountll(palette_tails));
    assert(palette_tails == ~0ULL && literals);
    printf("PASS: %llu joint rank cases in %llu coded blocks including %llu dense, all 64 tail widths.\n",
           (unsigned long long)checks, (unsigned long long)packed, (unsigned long long)dense);
}

static void check_markbits() {
    u64 trials = 0;
    for (unsigned n = 0; n <= 1024; n++)
        for (unsigned shift = 0; shift < 1024; shift += 19) {
            alignas(16) u8 p[1088];
            memset(p, 0xa5, sizeof(p));
            uint16_t q[4];
            unsigned used = 0;
            for (unsigned i = 0; i < 1024; i++) {
                if (((i - shift) & 1023) < n)
                    p[6 + used++] = (u8)i;
                if ((i & 255) == 255)
                    q[i >> 8] = (uint16_t)used;
            }
            const uint32_t origin = 0xfffffffeu - 1024;
            const uint32_t bytes = RunLengthBwt::Marks::seal(p, origin, q);
            auto* h = (const RunLengthBwt::Marks*)p;
            assert(used == n && bytes == RunLengthBwt::Marks::bytes(n));
            assert(bytes == h->size() && !(bytes & 1) && p[bytes] == 0xa5);
            for (unsigned j = 0, before = 0; j < 4; ++j) {
                uint32_t at, k;
                const u8* lo = h->find(j, at, k);
                assert(at == origin + before);
                unsigned c = 0;
                for (unsigned a = 0; a < 256; a++)
                    if ((((j * 256 + a) - shift) & 1023) < n)
                        assert(c < k && lo[c++] == a);
                assert(c == k);
                before += c;
            }
            trials++;
        }
    printf("PASS: %llu sample headers and quartiles.\n", (unsigned long long)trials);
}

static void check_carries() {
    u64 checks = 0;
    for (unsigned blocks : {1, 2, 15, 31, 32, 33, 63, 64, 65, 127, 128, 129}) {
        const u64 n = (u64)blocks * RSB - 1;
        RunLengths r(n);
        for (unsigned c = 0; c < 256; c++) {
            u64 x = (1ULL << 39) - 100 * c;
            for (unsigned k = 0; k < blocks; k++) {
                const bool absent = (c + k) % 37 == 1;
                const u32 width = (c + k) % 16;
                const u32 offset = (c * 13 + k * 11) % 2304;
                const u32 tag = absent ? 255 : ((offset << 12) | (width << 8) | (c % 255));
                r.st[k * 256 + c] = (x << 24) | tag;
                x += absent ? 0 : c % 7 == 0 ? RSB : c % 11 == 0 ? 0 : (37 * c * 89 + 73 * k + 5331) % 65536;
            }
        }
        std::vector<u8> p(rl_super_bytes(n) + rl_blocks(n, 1024) * 4 + 128, 0x5a);
        r.pack_supers(p.data(), 4);
        RunLengthBwt v;
        v.init(p.data(), n, 1024);
        assert((const u8*)v.pointers == p.data() + rl_super_bytes(n));
        assert(*v.pointers == 0x5a5a5a5a);
        for (unsigned k = 0; k < blocks; k++) {
            auto page = v.all_prefixes(k * RSB);
            for (unsigned c = 0; c < 256; c++) {
                const u64 raw = r.st[k * 256 + c];
                const u64 expected = (raw & 255) == 255 ? raw : raw & ~255ULL;
                assert(expected == page[c]);
                assert(expected == v.descriptor(k * RSB + 23, c));
                checks++;
            }
        }
    }
    printf("PASS: %llu carry transitions with 40-bit prefixes.\n", (unsigned long long)checks);
}
int main() {
    check_carries();
    check_markbits();
    check_joint_runs();
    check_packing();
    omp_set_num_threads(4);
    check_bwt();
    check_rows();
}
