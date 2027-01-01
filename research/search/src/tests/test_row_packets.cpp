// Compare row retrieval with independently sorted suffixes. No corpus
// or index is required. Run with the test-row-packets Makefile target.
#include "rows_table.hpp"
#include "libsais.h"
#include <cassert>
#include <random>
#ifdef NDEBUG
#error "Compile the row packet test with assertions enabled."
#endif
using namespace ilogs_search;
using Range = std::pair<u64, u64>;

static void reject_malformed() {
    RtHeader h;
    h.n = h.ne = 2 * RT_LR;
    h.lines = 2;
    h.packed_size = 16;
    // Two eight-byte handles followed by padding for vector reads.
    u64 positions = 0x11ull << 32, packed[16] = {};
    RowTab r;
    r.h = &h;
    r.positions = &positions;
    r.packed = (const u8*)packed;
    RowTab::Seg seg[RT_LR];
    const auto rejected = [&](u64 code) {
        RtLine x = {};
        memcpy(&x, &code, 8);
        try {
            r.segs(x, 0, RT_LR, seg);
        } catch (const std::runtime_error&) {
            return;
        }
        assert(false && "accepted malformed row handle");
    };
    rejected(RowTab::direct_handle(h.ne - RT_LR + 1));
    rejected(RowTab::direct_handle(0) | (1ull << 36));
    rejected(RowTab::direct_handle(0) | (1ull << 60));
    rejected(RowTab::alias_handle(h.n - RT_LR + 1));
    rejected(RowTab::alias_handle(0, 0, 1));
    rejected(RowTab::alias_handle(0, 1, 250));
    rejected(RowTab::alias_handle(0, 1, RowTab::BREAK));
    rejected(RowTab::alias_handle(0, 1, RowTab::BREAK + RT_LR));
    rejected(RowTab::alias_handle(0, 1, 'a'));  // BWT absent
    packed[0] = RowTab::alias_handle(0);
    rejected(RowTab::alias_handle(0));  // chain
    packed[0] = RowTab::direct_handle(0);
    packed[1] = RowTab::alias_handle(0);
    rejected(RowTab::alias_handle(1));  // invalid second line
    positions = 1ull << 32;
    rejected(RowTab::alias_handle(1));  // missing second line
    positions = (1ull << 32) | 2;
    rejected(RowTab::alias_handle(0));  // offset outside the packed region
    positions = 15ull << 32;
    rejected(RowTab::alias_handle(0));  // invalid length
}

int main() {
    reject_malformed();
    omp_set_num_threads(4);
    // Fix the builder options that decide whether a line needs a packet.
    setenv("ROWS_SHORT", "10", 1);
    setenv("ROWS_EVERY", "32", 1);
    u32 tested = 0;
    u64 direct = 0, exact = 0, gap = 0, split = 0, sliced = 0;
    std::mt19937_64 rng(231);
    u64 palette_ids = 0, total = 0, pack = 0, skipped = 0, plain = 0, over = 0, piece = 0, discard = 0, checked = 0;

    for (u32 width : {14, 15, 16, 24, 25, 26, 27, 30, 31, 32})
        for (u32 pattern = 0; pattern < 4; pattern++) {
            if (pattern == 3 && width != 24)
                continue;
            const u64 n = 3 * RowsBuilder::ROWS + (width % 2 ? (pattern ? 383 : 1) : (pattern ? 0 : 1024));
            const u64 ndocs = (1ull << width) - (pattern == 1 ? 37 : (1ull << (width - 3)));
            std::vector<u8> data(n + 8), buf(n + 128);
            auto* b = buf.data() + 64;
            std::vector<u32> event(n), ids(n + 16);
            // The labels are sparse by design. No allocation depends on ndocs.
            // Pattern 0 partitions the leading bytes of suffixes. One half
            // compresses inline, the other retains raw IDs with four prefixes.
            // Pattern 1 creates pieces and omitted lines. Pattern 2 favors runs.
            u32 doc = 0;
            for (u64 x = 0; x + 1 < n; doc++) {
                const bool force = !pattern && width >= 18 && width <= 30;
                const u32 id = force
                                   ? ((doc & 1) ? 0 : (((doc % 8) >> 1) << (width - 3)) | (rng() % (1u << (width - 8))))
                               : pattern == 0 ? rng() % ndocs
                               : pattern == 1 ? ((doc % 401) << 1) | (((doc % 401) % 4) << (width - 3))
                                              : (doc % 9 == 0 ? rng() % ndocs : (doc % 8 == 0 ? ndocs - 1 : 0));
                data[x] = 255;
                event[x++] = id;
                // Most documents share a prefix. A rare interruption gives
                // a range with a single gap and an explicit split point.
                if (pattern == 3) {
                    char digits[16];
                    snprintf(digits, sizeof digits, "%07u", doc);
                    const auto add = [&](u8 c) {
                        if (x + 1 < n) {
                            data[x] = c;
                            event[x++] = id;
                        }
                    };
                    add(doc % 409 == 0 ? '3' : '2');
                    for (u8 c : {'2', '4'}) {
                        add(c);
                        add('a');
                        for (u32 j = 0; j < 7; j++)
                            add(digits[j]);
                        add('|');
                    }
                    continue;
                }
                const u32 length = pattern == 0 ? 2 + rng() % 28 : pattern == 1 ? 19 + rng() % 350 : 1 + rng() % 58;
                for (u32 k = 0; k < length && x + 1 < n; k++) {
                    if (force)
                        data[x] = (doc & 1) * 120 + rng() % 120;
                    else if (!pattern)
                        data[x] = rng() % 247;
                    else if (pattern == 1)
                        data[x] = k % 19 ? "X9-A_ /012345"[k % 13] : rng() % 29;
                    else
                        data[x] = (k % 9 == 0) ? rng() % 11 : "ae./_A90"[rng() % 8];
                    event[x++] = id;
                }
            }
            data[n - 1] = 250;
            event[n - 1] = event[n - 2];
            std::vector<int32_t> sa(n);
            assert(!libsais(data.data(), sa.data(), (int)n, 0, nullptr));
            for (u64 j = 0; j < n; j++) {
                ids[j] = event[sa[j]];
                b[j] = data[sa[j] ? sa[j] - 1 : n - 1];
            }
            std::vector<Line> marks((n + LB - 1) / LB);
            for (u64 j = 0; j < n; j++)
                if ((j % 1024) < (j / 1024) % 23)
                    marks[j / LB].w[(j % LB) >> 6] |= 1ull << (j % 64);
            RunLengths r(n);
            KeptEvents kept(n, ndocs);
            RowOptions opt;

#pragma omp parallel
            {
                RunLengths::Room room(r);
                Memory::Part mem(kept.memory);
#pragma omp for schedule(dynamic, 1)
                for (u64 k = 0; k < r.ns; k++) {
                    u64 few[RSB / 64] = {};
                    const u64 m = std::min(RSB, n - k * RSB);
                    r.block(k, b + k * RSB, m, marks.data(), opt.short_run, few, room);
                    if (!m)
                        continue;
                    for (u64 i = 0; i < m; i++) {
                        u32 q;
                        memcpy(&q, data.data() + sa[k * RSB + i], 4);
                        if ((q & 255) >= 250 || opt.chosen(q))
                            few[i / 64] |= 1ull << (i % 64);
                    }
                    kept.add(k, m, ids.data() + k * RSB, few, mem);
                }
            }
            Shard s;
            s.h.n = n;
            s.h.ndocs = ndocs;
            u64 bytes;
            u8* t = r.join(s.h, 4, bytes);
            s.bwt.init(t, n, s.h.nlines);
            s.bwt.marks = true;
            auto ptr = s.bwt.pointer_lines(n);
            assert(!ptr.empty());
            s.bwt.lines = ptr.data();
            RowsBuilder w(s, kept);
            w.make();
            assert(w.h.w == width && !w.wrong_blocks());
            RowTab R;
            R.set(w.file);
            R.bind(s.bwt, s.h.C);
            const bool expected =
                (width >= 24 && width <= 30 && !pattern) || (width >= 25 && width <= 30 && pattern == 1);
            if (expected) {
                assert(R.palette && w.h.palette_bytes);
                ++tested;
            }
            if (w.h.palette_bytes) {
                // Exercise the disk-sized batch as well as the usual resident
                // reader. All buffers in this test are memory-resident.
                palette_ids += w.h.raw_ids;
                std::vector<RowTab::Seg> S(1024 * (RowTab::LR + 1));
                std::vector<u32> dst(n + 8);
                Range range{0, n};
                R.docs<1024>(&range, 1, dst.data(), S.data());
                assert(std::equal(dst.begin(), dst.begin() + n, ids.begin()));
            }

            u64 inline_n = 0, omit = 0;
            for (u64 l = 0; l < R.h->lines; l++) {
                const auto* line = R.line(l);
                if (!line)
                    omit++;
                else if (RowTab::tagged(*line)) {
                    const u64 code = RowTab::handle(*line);
                    if (code & RowTab::DIRECT) {
                        direct++;
                        continue;
                    }
                    const auto ref = R.alias(code);
                    if (!ref.gap)
                        exact++;
                    else if (ref.info >= RowTab::BREAK)
                        split++;
                    else
                        gap++;
                    // Probe each endpoint and a strict interior slice of every alias.
                    for (auto [a, z] : {Range{0, 1}, Range{181, 381}, Range{RT_LR - 1, RT_LR}}) {
                        const u64 row = l * RT_LR;
                        assert(row + z <= n);
                        u32 q[208];
                        R.docs(row + a, row + z, q);
                        assert(std::equal(q, q + z - a, ids.begin() + row + a));
                        sliced += z - a;
                    }
                } else if (R.get5(line->e) & RowTab::COLD)
                    inline_n++;
            }
            std::vector<u32> answer(n + 8);
            if (expected && !pattern) {
                // One-row intervals force the cached-descriptor shortcut.
                // Include all 64 starting offsets of a paletted raw packet.
                u64 first = 0;
                bool found = false;
                for (u64 i = 0; i + 1 < w.h.lines; i++) {
                    const RtLine* line = R.line(i);
                    if (!line)
                        continue;
                    RowTab::Seg seg[RT_LR];
                    if (R.segs(*line, 0, RT_LR, seg) != 1 || !seg[0].own || (seg[0].at & RowTab::INLINE))
                        continue;
                    const u64 base = seg[0].at;
                    const u64 pad = (-base) & 63;
                    const u64 descriptor = R.palette[(base + pad) >> 6];
                    if (!(descriptor >> 56))
                        continue;
                    first = i * RT_LR + pad;
                    found = true;
                    break;
                }
                assert(found);
                Range singles[64];
                for (u32 j = 0; j < 64; j++)
                    singles[j] = {first + j, first + j + 1};
                R.docs(singles, 64, answer.data());
                assert(std::equal(ids.begin() + first, ids.begin() + first + 64, answer.begin()));
            }
            R.docs(0, n, answer.data());
            assert(std::equal(ids.begin(), ids.begin() + n, answer.begin()));
            for (u32 q = 0; q < 13; q++) {
                std::vector<Range> sel;
                std::vector<u32> ref;
                for (u32 j = 0; j < 40; j++) {
                    u64 a = j % 4 == 0 ? (j % 3 + 1) * RowsBuilder::ROWS - 70 + rng() % 71 : rng() % n;
                    const u64 len = j % 3 == 0 ? 1 : rng() % 9700;
                    const u64 z = std::min(n, a + len);
                    sel.push_back({a, z});
                    ref.insert(ref.end(), ids.begin() + a, ids.begin() + z);
                }
                R.docs(sel.data(), sel.size(), answer.data());
                assert(std::equal(ref.begin(), ref.end(), answer.begin()));
                R.bag(sel.data(), sel.size(), answer.data());
                std::sort(ref.begin(), ref.end());
                std::sort(answer.begin(), answer.begin() + ref.size());
                assert(std::equal(ref.begin(), ref.end(), answer.begin()));
                checked += 2 * ref.size();
            }
            skipped += omit;
            pack += inline_n;
            plain += w.h.lines - inline_n - omit;
            discard += width >= 15 && width <= 30 && !w.h.dict_slots && w.h.ne >= 65536;
            total += n;
            piece += w.h.np;
            over += w.h.over;
            w.drop();
            big_free(t, bytes);
        }
    assert(tested == 9 && palette_ids > 0);
    assert(pack && skipped && plain && over && piece && discard);
    assert(direct && exact && gap && split && sliced);
    printf("PASS: %llu direct handles, %llu contiguous aliases, %llu gapped, %llu split, %llu clipped IDs.\n",
           (unsigned long long)direct, (unsigned long long)exact, (unsigned long long)gap, (unsigned long long)split,
           (unsigned long long)sliced);
    printf("PASS: %u required palette cases, %llu raw IDs on paletted shards, %llu rows, %llu sliced or bagged IDs.\n",
           tested, (unsigned long long)palette_ids, (unsigned long long)total, (unsigned long long)checked);
}
