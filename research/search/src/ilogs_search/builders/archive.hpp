// Build an independent event archive under temporary names. It becomes
// visible only after every user of the raw text has finished.
#include <future>

static void archive_events(const std::string& dir, const Shard& s, int threads) {
    const auto& src = s.text;
    const u64 n = src.end(), m = s.h.ndocs, *d = s.doc_start;
    if (!m || m > UINT32_MAX || n != s.h.n - 1 || n >= (1ULL << ArchivedEvents::OFFSET) || !n || !d || d[0] ||
        src.parts.size() != 1 || src.z)
        throw std::runtime_error("event archive requires continuous text");
    const u8* text = src.addr(0);
    const auto length = [&](u64 i) {
        return (i + 1 < m ? d[i + 1] : n) - d[i];
    };
    constexpr u64 percentage = 30, window = 4096;
    std::vector<u32> crc(Sums::pages(n)), canon(m);
    std::vector<u64> hash(m), entries(m);
    const double t1 = now();
#pragma omp parallel for num_threads(threads) schedule(static)
    for (u64 i = 0; i < crc.size(); i++)
        crc[i] = page_sum(text + i * SUM_PAGE, std::min(SUM_PAGE, n - i * SUM_PAGE));
    EventHeader header;
    header.n = n;
    header.m = m;
    header.raw_sum = Sums::of_many(crc.data(), 4 * crc.size());
    std::vector<u32>().swap(crc);
    const double t2 = now();
    u64 skipped = 0;
    {
        // Partition by hash. Each partition is fed in original order, so
        // references always point backwards and scheduling cannot change the file.
        constexpr u32 PARTS = 1024;
        std::vector<std::vector<std::vector<u32>>> parts(threads, std::vector<std::vector<u32>>(PARTS));
#pragma omp parallel for num_threads(threads) schedule(static, 1)
        for (int t = 0; t < threads; t++)
            for (u64 i = m * t / threads; i < m * (t + 1) / threads; i++) {
                const u64 len = length(i);
                u64 h = page_sum(text + d[i], len) + len * 0x9e3779b97f4a7c15ULL;
                h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
                hash[i] = h ^ (h >> 27);
                parts[t][hash[i] >> 54].push_back(i);
            }
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1) reduction(+ : skipped)
        for (u32 k = 0; k < PARTS; k++) {
            u64 count = 0;
            for (auto& v : parts)
                count += v[k].size();
            u64 cap = 32;
            while (cap < count * 2 && cap < (1ULL << 20))
                cap *= 2;
            std::vector<u32> slots(cap, UINT32_MAX);
            for (const auto& v : parts)
                for (u32 i : v[k]) {
                    u64 a = hash[i] & (cap - 1);
                    const u64 len = length(i);
                    // An overfull bucket is safe. Unmatched records retain a
                    // separate exact copy, at worst reducing the savings.
                    canon[i] = i;
                    for (u32 r = 0; r < 128; ++r, a = (a + 1) & (cap - 1)) {
                        if (slots[a] == UINT32_MAX) {
                            slots[a] = i;
                            break;
                        }
                        const u64 j = slots[a];
                        if (hash[j] == hash[i] && length(j) == len && !memcmp(text + d[j], text + d[i], len)) {
                            canon[i] = (u32)j;
                            break;
                        }
                    }
                    if (canon[i] != i) {
                        skipped += len;
                    }
                }
        }
    }
    std::vector<u64>().swap(hash);
    const double t3 = now();
    FilePieces out(dir + "/packed.ev", 0);
    // A bounded pair of output buffers. Work in bytes, so a run of very
    // large events cannot allocate another copy of the segment.
    constexpr u64 TARGET = 1 << 21, BATCH = 64;
    static_assert(ArchivedEvents::MAX_EVENT <= TARGET);
    std::vector<u32> boundary(1, 0);
    for (u64 i = 1; i < m; ++i) {
        const u64 next = i + 1 < m ? d[i + 1] : n;
        if (next - d[boundary.back()] > TARGET)
            boundary.push_back((u32)i);
    }
    boundary.push_back((u32)m);
    struct Block {
        std::string buf;
        const u8* direct = nullptr;
        u64 size = 0;
    };
    std::vector<Block> buf[2];
    std::future<void> writer;
    u64 bytes = 0;
    for (u64 group = 0; group + 1 < boundary.size(); group += BATCH) {
        auto& blocks = buf[(group / BATCH) & 1];
        blocks.resize(std::min<u64>(BATCH, boundary.size() - 1 - group));
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
        for (u64 r = 0; r < blocks.size(); r++) {
            auto& block = blocks[r];
            auto& b = block.buf;
            b.clear();
            block.direct = nullptr;
            const u64 start = boundary[r + group], end = boundary[r + group + 1];
            if (end == start + 1 && length(start) > TARGET && canon[start] == start) {
                block.direct = text + d[start];
                block.size = length(start);
                entries[start] = 0;
                continue;
            }
            const u64 stop = end < m ? d[end] : n;
            b.reserve(std::min(TARGET, stop - d[start]));
            constexpr u32 N = 4096;
            struct Past {
                u32 at, left, right;
            };
            std::vector<Past> recent(1 << 17);
            const auto fingerprint = [](const u8* p) {
                u64 v;
                memcpy(&v, p, 8);
                return (u32)_mm_crc32_u64(0, v);
            };
            u32 from[N], to[N], middle[N], tail[N];
            memset(from, 0xff, sizeof(from));
            memset(to, 0xff, sizeof(to));
            memset(middle, 0xff, sizeof(middle));
            memset(tail, 0xff, sizeof(tail));
            const auto score = [](const u8* p, u64 n) {
                return (u32)page_sum(p, n) & (N - 1);
            };
            for (u64 i = start; i < end; i++) {
                if (canon[i] != i)
                    continue;
                const u64 len = length(i), off = b.size();
                u64 z = 0;
                // The four most recent raw events with a matching short
                // prefix or suffix. Fingerprints only nominate candidates.
                // Copy lengths always come from direct byte comparisons.
                if (len >= 48 && len <= window) {
                    const u8* a = text + d[i];
                    u32 &q = from[score(a, 16)], &r = to[score(a + len - 16, 16)];
                    u32 &u = middle[score(a, 48)], &v = tail[score(a + len - 48, 48)];
                    u64 best = 0, A = 0, B = 0, idx = 0;
                    for (u32 c : {q, r, u, v}) {
                        if (c == UINT32_MAX)
                            continue;
                        const u8* base = text + d[c];
                        u64 m = length(c), n = std::min(len, m), left = 0, right = 0;
                        while (left + 8 <= n && !memcmp(a + left, base + left, 8))
                            left += 8;
                        while (left < n && a[left] == base[left])
                            ++left;
                        while (left + right + 8 <= n && !memcmp(a + len - right - 8, base + m - right - 8, 8))
                            right += 8;
                        while (left + right < n && a[len - right - 1] == base[m - right - 1])
                            ++right;
                        if (left + right > best) {
                            best = left + right;
                            A = left;
                            B = right;
                            idx = c;
                        }
                    }
                    if (best >= 48 && 100 * (best - 10) >= percentage * len) {
                        // Ten bytes before the literal middle. Relative physical
                        // distance to the raw template, its length and the two
                        // copy lengths. No chains. References stay in one block.
                        const u32 dist = (u32)(off - entries[idx]);
                        const uint16_t run[] = {(uint16_t)length(idx), (uint16_t)A, (uint16_t)B};
                        b.resize(off);
                        b.append((const char*)&dist, 4);
                        b.append((const char*)run, 6);
                        b.append((const char*)a + A, len - best);
                        z = 10 + len - best;
                    }
                }
                if (!z && len >= 128 && len <= ArchivedEvents::MAX_EVENT) {
                    struct Copy {
                        u32 pos, back, bytes;
                    };
                    static_assert(sizeof(Copy) == 12);
                    Copy spans[8];
                    u32 used = 0, saved = 0, cursor = 0;
                    const u8* a = text + d[i];
                    for (u32 j = 0; j + 8 <= len && used < 8; ++j) {
                        const u32 h = fingerprint(a + j);
                        if (h & 15)
                            continue;
                        const Past prev = recent[(h >> 4) & (recent.size() - 1)];
                        if (!prev.right)
                            continue;
                        const u8* source = (const u8*)b.data() + prev.at;
                        if (memcmp(a + j, source, 8))
                            continue;
                        const u32 bound = std::min<u32>(len - j, prev.right);
                        const u32 start = std::min<u32>(j - cursor, prev.left);
                        u32 left = 0, right = 8;
                        while (right + 8 <= bound && !memcmp(a + j + right, source + right, 8))
                            right += 8;
                        while (right < bound && a[j + right] == source[right])
                            ++right;
                        while (left + 8 <= start && !memcmp(a + j - left - 8, source - left - 8, 8))
                            left += 8;
                        while (left < start && a[j - left - 1] == *(source - left - 1))
                            ++left;
                        if (left + right < 64)
                            continue;
                        spans[used++] = {j - left, (u32)(off - prev.at + left), left + right};
                        saved += left + right - 12;
                        cursor = j + right;
                        j = cursor - 1;
                    }
                    if (saved > 8 && (saved - 8) * 100 >= percentage * len) {
                        const u32 header[2] = {0, used};
                        b.append((const char*)header, 8);
                        b.append((const char*)spans, used * 12);
                        cursor = 0;
                        for (u32 x = 0; x < used; x++) {
                            b.append((const char*)a + cursor, spans[x].pos - cursor);
                            cursor = spans[x].pos + spans[x].bytes;
                        }
                        b.append((const char*)a + cursor, len - cursor);
                        z = b.size() - off;
                    } else {
                        for (u32 j = 0; j + 8 <= len; j++) {
                            const u32 h = fingerprint(a + j);
                            if (!(h & 15))
                                recent[(h >> 4) & (recent.size() - 1)] = {(u32)off + j, j, (u32)len - j};
                        }
                    }
                }
                if (!z && len >= 48 && len <= window) {
                    const u8* a = text + d[i];
                    from[score(a, 16)] = to[score(a + len - 16, 16)] = middle[score(a, 48)] =
                        tail[score(a + len - 48, 48)] = (u32)i;
                }
                if (!z)
                    b.append((const char*)text + d[i], len);
                entries[i] = off | (z << ArchivedEvents::OFFSET);
            }
            block.size = b.size();
        }
        const u64 first = bytes;
        for (u64 r = 0; r < blocks.size(); r++) {
            for (u64 i = boundary[r + group]; i < boundary[r + group + 1]; ++i)
                if (canon[i] == i)
                    entries[i] += bytes;
            bytes += blocks[r].size;
        }
        if (writer.valid())
            writer.get();
        writer = std::async(std::launch::async, [&out, &blocks, first] {
            u64 at = first;
            for (auto& x : blocks) {
                out.put(x.direct ? x.direct : (const u8*)x.buf.data(), x.size, at);
                at += x.size;
            }
        });
    }
    writer.get();
    out.close();
#pragma omp parallel for num_threads(threads) schedule(static)
    for (u64 i = 0; i < m; ++i)
        if (canon[i] != i)
            entries[i] = entries[canon[i]];
    header.bytes = bytes;
    FilePieces ix(dir + "/packed.eix", sizeof header + 8 * m);
    ix.put(&header, sizeof header, 0);
    ix.put(entries.data(), 8 * m, sizeof header);
    ix.close();
    printf("archive %lu -> %lu + %lu aliases %lu secs %.3f %.3f %.3f\n", n, bytes, 8 * m + sizeof header, skipped,
           t2 - t1, t3 - t2, now() - t3);
}
