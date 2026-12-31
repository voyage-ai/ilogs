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

static void check_packing() {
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

int main() {
    check_packing();
    omp_set_num_threads(4);
    check_bwt();
    check_rows();
}
