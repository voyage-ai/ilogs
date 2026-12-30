// listed.bin (index/listed.hpp) from the nodes with many rows, which ilogs_heavy has, and those with fewer, which
// ilogs_build2 left (prefixes.hpp)
#pragma once
#include "prefixes.hpp"
#include "index/listed.hpp"
#include "starts_file.hpp"
#include <functional>

namespace ilogs_search {

// The number of events of each of these nodes: v[0, n) in the order of their rows, a node before those inside it; none
// has 256 rows. An event that a node has several times was seen last in the innermost node that has both places
struct FewEvents {
    static constexpr u32 ROWS = Listing::MANY, ROOM = 4 * ROWS;
    struct Open {
        u32 hi, again, node;
        u32 lo;
    };
    u32 event[ROOM], last[ROOM], turn[ROOM] = {}, now = 0;
    std::vector<u32> rows;
    std::vector<Shard::Span> spans;
    std::vector<size_t> first;

    void count(const RowTab& of_rows, const SmallNode* v, size_t n, u32* docs) {
        constexpr size_t AT_ONCE = 64;
        for (size_t i = 0; i < n;) {
            spans.clear();
            first.clear();
            u64 all = 0;
            while (i < n && spans.size() < AT_ONCE) {  // the outermost ones
                const u64 lo = v[i].lo(), hi = lo + v[i].rows();
                spans.push_back({lo, hi});
                first.push_back(i);
                all += hi - lo;
                while (i < n && v[i].lo() < hi)
                    i++;
            }
            first.push_back(i);
            rows.resize(all + 8);
            of_rows.docs(spans.data(), spans.size(), rows.data());
            const u32* e = rows.data();
            for (size_t k = 0; k < spans.size(); k++) {
                one(v, first[k], first[k + 1], spans[k], e, docs);
                e += spans[k].second - spans[k].first;
            }
        }
    }

private:
    void one(const SmallNode* v, size_t a, size_t e, const Shard::Span& x, const u32* d, u32* docs) {
        Open open[Listing::SHORT + 2];
        int k = 0;
        now++;
        const u32 m = (u32)(x.second - x.first);
        const auto close = [&] {
            const Open& o = open[--k];
            docs[o.node] = o.hi - o.lo - o.again;
            if (k)
                open[k - 1].again += o.again;
        };
        for (u32 i = 0; i < m; i++) {
            while (k && open[k - 1].hi <= i)
                close();
            for (; a < e && v[a].lo() - x.first == i; a++)
                open[k++] = {i + (u32)v[a].rows(), 0, (u32)a, i};
            u32 y = d[i] * 2654435761u >> 22;
            static_assert(ROOM == 1 << 10);
            while (turn[y] == now && event[y] != d[i])
                y = (y + 1) % ROOM;
            if (turn[y] == now) {
                int j = k - 1;
                while (open[j].lo > last[y])
                    j--;
                open[j].again++;
            }
            turn[y] = now;
            event[y] = d[i];
            last[y] = i;
        }
        while (k)
            close();
    }
};

// The codes of the bytes: the bytes are split where both sides are about equally frequent, again and again
static void make_codes(const u64* C, ListingHeader& h) {
    u64 w[257] = {1};  // [0] is for a code of zeros only, which no byte gets
    for (int i = 0; i < 256; i++)
        w[i + 1] = C[i + 1] - C[i] + 1;
    const std::function<void(int, int, u32, u32)> split = [&](int a, int b, u32 code, u32 n) {
        if (b - a == 1) {
            if (a) {
                h.code[a - 1] = code << (32 - n);
                h.bits[a - 1] = (u8)n;
            }
            return;
        }
        int m = (a + b) / 2;
        if (n < 14) {
            u64 all = 0, left = 0, best = ~0ULL;
            for (int i = a; i < b; i++)
                all += w[i];
            for (int i = a; i + 1 < b; i++) {
                left += w[i];
                const u64 d = left > all - left ? 2 * left - all : all - 2 * left;
                if (d < best) {
                    best = d;
                    m = i + 1;
                }
            }
        }
        split(a, m, code << 1, n + 1);
        split(m, b, code << 1 | 1, n + 1);
    };
    split(0, 257, 0, 0);
}

// Pages of strings that follow each other
struct ListingPages {
    struct Text {
        u8 s[Listing::LONG + 1];
        u32 n = 0;
    };
    struct About {
        Text first, last;
        u64 lo, last_lo, last_hi;  // first row of the first string; the rows of the last one
    };
    struct Node {
        u64 lo, hi;
        u32 length;
    };
    const ListingHeader* header = nullptr;  // the codes
    std::vector<u8> bytes;
    std::vector<About> about;
    std::vector<Node> open;  // the listed nodes that hold the current rows, the outermost first
    u64 strings = 0;

    static u32 common(const Text& a, const Text& b) {
        u32 k = 0;
        while (k < a.n && k < b.n && a.s[k] == b.s[k])
            k++;
        return k;
    }
    // a node that starts before all that are added and holds the first of their rows; the outermost comes first
    void around(const Text& t, u64 lo, u64 rows) {
        if (common(last, t) < t.n) {
            open.push_back({lo, lo + rows, t.n});
            last = t;
        }
    }
    // pos: a place in the text
    void add(const Text& t, u64 lo, u64 rows, u32 docs, u32 record, u64 pos) {
        const u32 shared = common(last, t);
        if (shared == t.n)
            return;  // cut to the string of a node around it
        while (!open.empty() && open.back().hi <= lo)
            open.pop_back();
        const Item x{t, lo, rows, pos, (u32)(rows - docs), record};
        for (int i = 0; i < 2; i++) {
            if (page.empty()) {
                nodes.clear();
                for (auto& y : open) {
                    nodes.push_back((u8)y.length);
                    Listing::put(y.lo, nodes);
                    Listing::put(y.hi - y.lo, nodes);
                }
                done = sizeof(Listing::PageHead) + nodes.size();
            }
            const bool next = page.size() % Listing::BLOCK == 0;
            Size y = next ? Size() : size;
            if (next)
                y.lo = lo;
            y.text += string_bytes(x, next ? 0 : shared);
            y.records += rows >= Listing::MANY;
            y.n++;
            y.w0 = std::max(y.w0, width(lo - y.lo));
            y.w1 = std::max(y.w1, width(rows));
            y.w2 = std::max(y.w2, width(x.again));
            const u64 before = next && !page.empty() ? done + size.all() : done;
            // all strings of the page start with the same bytes, which are there once and not in the first of every
            // block
            const u64 same = std::min((page.empty() ? t : page[0].t).n - 1, common((page.empty() ? t : page[0].t), t));
            const u64 blocks = page.size() / Listing::BLOCK + 1;
            if (before + y.all() + same > Listing::PAGE + blocks * same) {
                end();
                continue;
            }
            done = before;
            size = y;
            break;
        }
        page.push_back(x);
        last = t;
        open.push_back({lo, lo + rows, t.n});
        strings++;
    }
    void end() {
        if (page.empty())
            return;
        about.push_back({page[0].t, page.back().t, page[0].lo, page.back().lo, page.back().lo + page.back().rows});
        const u64 at = bytes.size();
        bytes.resize(at + Listing::PAGE);
        write(&bytes[at]);
        page.clear();
    }
    static u64 code(const ListingHeader& h, const Text& t, u32 n, u32 from) {
        return Listing::Coded(h, t.s, n).get(from);
    }
    static u32 code_bits(const ListingHeader& h, const Text& t, u32 n) {
        u32 k = 0;
        for (u32 i = 0; i < n; i++)
            k += h.bits[t.s[i]];
        return k;
    }

private:
    struct Item {
        Text t;
        u64 lo, rows, pos;
        u32 again, record;
    };
    struct Size {  // of a block
        u32 text = 0, records = 0, n = 0, w0 = 0, w1 = 0, w2 = 0;
        u64 lo = 0;
        u64 all() const {
            return 6 + 8 + text + 9 * records + 4 * (records > 0) + (n * (w0 + w1 + w2) + 7) / 8;
        }  // with its key and end
    };
    std::vector<Item> page;
    std::vector<u8> nodes;
    Text last;
    Size size;     // of the last block
    u64 done = 0;  // bytes of the page without it

    static u32 width(u64 x) { return x ? 64 - __builtin_clzll(x) : 0; }
    static u32 string_bytes(const Item& x, u32 same) { return x.t.n - same + (x.t.n - same > 3 ? 2 : 1); }

    void write(u8* p) const {
        Listing::PageHead h = {};
        const u32 blocks = (u32)(page.size() + Listing::BLOCK - 1) / Listing::BLOCK;
        h.blocks = (u8)blocks;
        h.same = (u8)std::min(common(page[0].t, page.back().t), page[0].t.n - 1);  // each string has a byte more
        h.skip = (u16)code_bits(*header, page[0].t, h.same);
        const u64 first = sizeof h + h.same + 6 * blocks + nodes.size();
        h.first = (u16)first;
        memcpy(p, &h, sizeof h);
        memcpy(p + sizeof h, page[0].t.s, h.same);
        u8* const keys = p + sizeof h + h.same;
        std::copy(nodes.begin(), nodes.end(), keys + 6 * blocks);
        std::vector<u8> o;
        u64 at = first;
        for (u32 b = 0; b < blocks; b++) {
            const Item* const v = &page[b * Listing::BLOCK];
            const u32 n = (u32)std::min<u64>(Listing::BLOCK, page.size() - b * Listing::BLOCK);
            u32 key = 0;
            if (b) {
                const u32 bytes = common(v[-1].t, v[0].t) + 1;
                key = Listing::second(code(*header, v[0].t, bytes, h.skip),
                                      code_bits(*header, v[0].t, bytes) > h.skip + 31u);
            }
            memcpy(keys + 4 * b, &key, 4);
            o.clear();
            u32 w0 = 0, w1 = 0, w2 = 0;
            for (u32 i = 0; i < n; i++) {
                const u32 same = i ? common(v[i - 1].t, v[i].t) : h.same;
                o.push_back((u8)(same | std::min(v[i].t.n - same - 1, 3u) << 6));
                w0 = std::max(w0, width(v[i].lo - v[0].lo));
                w1 = std::max(w1, width(v[i].rows));
                w2 = std::max(w2, width(v[i].again));
            }
            for (int bytes = 0; bytes < 3; bytes++)
                for (u32 i = 0; i < n; i++) {
                    const u32 at = (o[i] & 63) + 1, more = v[i].t.n - at;
                    if (!bytes)
                        o.push_back(v[i].t.s[at - 1]);
                    else if (bytes == 2)
                        o.insert(o.end(), v[i].t.s + at, v[i].t.s + v[i].t.n);
                    else if (more >= 3)
                        o.push_back((u8)(more - 3));
                }
            u32 has = 0;
            const auto four = [&](u32 x) {
                o.insert(o.end(), (const u8*)&x, (const u8*)&x + 4);
            };
            for (u32 i = n; i-- > 0;)
                if (v[i].rows >= Listing::MANY)
                    o.insert(o.end(), (const u8*)&v[i].pos, (const u8*)&v[i].pos + 5);
            for (u32 i = n; i-- > 0;)
                if (v[i].rows >= Listing::MANY) {
                    four(v[i].record);
                    has |= 1u << i;
                }
            if (has)
                four(has);
            const u64 z = o.size() * 8, w = w0 + w1 + w2;
            o.resize(o.size() + (n * w + 7) / 8);
            const auto put = [&](u64 x, u64 to, u32 bits) {
                for (u32 i = 0; i < bits; i++)
                    o[(to + i) / 8] |= (u8)((x >> i & 1) << (to + i) % 8);
            };
            for (u32 i = 0; i < n; i++) {
                put(v[i].lo - v[0].lo, z + i * w, w0);
                put(v[i].rows, z + i * w + w0, w1);
                put(v[i].again, z + i * w + w0 + w1, w2);
            }
            const u64 head = Listing::BlockHead::make(v[0].lo, w0, w1, w2, n);
            memcpy(p + at, &head, 8);
            std::copy(o.begin(), o.end(), p + at + 8);
            at += 8 + o.size();
            const u16 e = (u16)at;
            memcpy(keys + 4 * blocks + 2 * b, &e, 2);
        }
        if (at > Listing::PAGE)
            throw std::runtime_error("listed.bin: a page is too long");
    }
};

// The file from its pages in parts that follow each other, and starts.bin
static u64 write_listing(const std::string& f, const std::string& starts, ListingHeader h,
                         std::vector<ListingPages>& part, int threads) {
    const u64 parts = part.size();
    std::vector<u64> first(parts + 1, 0);
    for (u64 p = 0; p < parts; p++) {
        first[p + 1] = first[p] + part[p].about.size();
        h.strings += part[p].strings;
    }
    h.pages = first[parts];
    if (!h.pages)
        return 0;
    const u64 key_bytes = Listing::key_bytes(h.pages);  // of the numbers
    // what a page needs to know of the ones beside it, and its key
    u64 size[ListingHeader::LEVELS];
    const u32 levels = Listing::plan(h.pages, size);
    BigArray<u8> keys(key_bytes);
    std::vector<u64*> level;
    u8* at = &keys[0];
    for (u32 k = 0; k < levels; k++) {
        level.push_back((u64*)at);
        std::fill(level[k] + size[k], level[k] + Listing::padded(size[k]), ~0ULL);
        at += Listing::padded(size[k]) * 8;
    }
    u32* const more = (u32*)at;
    std::vector<Listing::Key> longer;
    std::vector<u32> longer_before;
    const auto five = [](u8* p, u64 x) {
        memcpy(p, &x, 5);
    };
    const ListingPages::About* before = nullptr;
    Listing::PageHead* head_before = nullptr;
    for (u64 p = 0; p < parts; p++)
        for (size_t i = 0; i < part[p].about.size(); i++) {
            const auto& x = part[p].about[i];
            Listing::PageHead* const head = (Listing::PageHead*)&part[p].bytes[i * Listing::PAGE];
            const u64 k = first[p] + i;
            if (k % Listing::STEP == 0)
                longer_before.push_back((u32)longer.size());
            if (before) {
                const u32 same = ListingPages::common(before->last, x.first);
                if (same == x.first.n)
                    throw std::runtime_error("listed.bin: strings out of order");
                head->key = (u8)(same + 1);
                level[0][k] = ListingPages::code(h, x.first, same + 1, 0);
                more[k] = Listing::second(ListingPages::code(h, x.first, same + 1, 64),
                                          ListingPages::code_bits(h, x.first, same + 1) > 64 + 31);
                if (more[k] & 1) {
                    longer.push_back({head->key, {}});
                    memcpy(longer.back().s, x.first.s, head->key);
                }
                five(head->before, before->last_hi > x.lo ? before->last_lo : before->last_hi);
                five(head_before->after, x.lo);
            }
            before = &x;
            head_before = head;
        }
    if (head_before)
        five(head_before->after, h.n);
    for (u32 k = 1; k < levels; k++)
        for (u64 i = 0; i < size[k]; i++)
            level[k][i] = level[k - 1][i * Listing::FAN];
    h.longer = longer.size();
    h.key_bytes = key_bytes + Listing::longer_bytes(h.pages, h.longer);
    const u64 end = Listing::PAGE * (1 + h.pages), bytes = end + h.key_bytes;
    FilePieces to(f, bytes);
    to.put(&h, sizeof h, 0);
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads)
    for (u64 p = 0; p < parts; p++)
        if (!part[p].bytes.empty())
            to.put(part[p].bytes.data(), part[p].bytes.size(), Listing::PAGE * (1 + first[p]));
    to.put(&keys[0], key_bytes, end);
    to.put(longer_before.data(), longer_before.size() * 4, end + key_bytes);
    if (h.longer)
        to.put(longer.data(), h.longer * sizeof(Listing::Key), bytes - h.longer * sizeof(Listing::Key));
    to.close();
    printf("{\"listed\": %lu, \"pages\": %lu, \"keys_mb\": %.1f}\n", h.strings, h.pages, h.key_bytes / 1e6);
    std::vector<const u8*> page(h.pages);
    for (u64 p = 0; p < parts; p++)
        for (u64 i = first[p]; i < first[p + 1]; i++)
            page[i] = part[p].bytes.data() + (i - first[p]) * Listing::PAGE;
    return bytes + write_starts(starts, h.n, h.pages, [&](u64 i) { return page[i]; }, threads);
}

// the nodes with fewer than MANY rows, by their rows
struct SortedFew {
    static constexpr u64 STEP = 1 << 22;
    const u64 parts;
    std::vector<u64> at;  // where those that start in each STEP rows are
    Items<SmallNode> sorted;
    SortedFew(Items<SmallNode> few, u64 n, int threads) : parts(n / STEP + 1), at(parts + 1, 0), sorted(few.size()) {
        const u64 C = few.size() / threads + 1;
        std::vector<std::vector<u32>> k(threads, std::vector<u32>(parts, 0));
#pragma omp parallel for schedule(static, 1) num_threads(threads)
        for (int t = 0; t < threads; t++)
            for (u64 i = C * t; i < std::min<u64>(few.size(), C * (t + 1)); i++)
                k[t][few[i].lo() / STEP]++;
        std::vector<std::vector<u64>> to(threads, std::vector<u64>(parts));
        u64 a = 0;
        for (u64 p = 0; p < parts; p++) {
            at[p] = a;
            for (int t = 0; t < threads; t++) {
                to[t][p] = a;
                a += k[t][p];
            }
        }
        at[parts] = a;
#pragma omp parallel for schedule(static, 1) num_threads(threads)
        for (int t = 0; t < threads; t++)
            for (u64 i = C * t; i < std::min<u64>(few.size(), C * (t + 1)); i++)
                sorted[to[t][few[i].lo() / STEP]++] = few[i];
        Items<SmallNode>().swap(few);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u64 p = 0; p < parts; p++)
            std::sort(sorted.data() + at[p], sorted.data() + at[p + 1], [](const SmallNode& x, const SmallNode& y) {
                return x.lo() != y.lo() ? x.lo() < y.lo() : x.rows() > y.rows();
            });
    }
};

// v, parent: the nodes with MANY rows or more and the innermost around each; record: per node the number of its record;
// events_of(number): of a record; records: how many ev.bin has; few: the others
template <class Events>
static u64 write_listed(const std::string& f, const std::string& starts, const Shard& s, const Items<HeavyNode>& v,
                        const std::vector<u32>& parent, const std::vector<u32>& record, Events events_of, u64 records,
                        const SortedFew& few, int threads) {
    constexpr u64 STEP = SortedFew::STEP;
    const u64 n = s.h.n, parts = few.parts;
    const std::vector<u64>& at = few.at;
    const Items<SmallNode>& sorted = few.sorted;
    ListingHeader h;
    h.n = n;
    make_codes(s.h.C, h);
    std::vector<ListingPages> part(parts);
#pragma omp parallel num_threads(threads)
    {
        FewEvents events;
        std::vector<u32> docs;
        std::string text;
#pragma omp for schedule(dynamic, 1)
        for (u64 p = 0; p < parts; p++) {
            const SmallNode *const a = sorted.data() + at[p], *const e = sorted.data() + at[p + 1];
            docs.resize(e - a);
            events.count(s.row_events, a, e - a, docs.data());
            ListingPages& to = part[p];
            to.header = &h;
            const auto from = [&](u64 row) {
                return std::lower_bound(v.begin(), v.end(), row, [](const HeavyNode& x, u64 r) { return x.lo < r; }) -
                       v.begin();
            };
            const u64 b0 = from(p * STEP), b1 = from((p + 1) * STEP);
            const auto string = [&](u64 pos, u32 d) {
                ListingPages::Text t;
                d = std::min(d, Listing::LONG);
                text.clear();
                s.text.copy(pos, std::min<u64>(d, s.text.end() - pos), text);
                while (t.n < text.size() && (u8)text[t.n] != 0xFF && (u8)text[t.n] != 0xFA) {
                    t.s[t.n] = (u8)text[t.n];
                    t.n++;
                }
                return t;
            };
            std::vector<u32> over;
            for (u32 x = b0 ? (u32)b0 - 1 : ~0u; x != ~0u; x = parent[x])
                if (v[x].hi > p * STEP)
                    over.push_back(x);
            for (size_t i = over.size(); i-- > 0;)
                to.around(string(v[over[i]].pos, v[over[i]].d), v[over[i]].lo, v[over[i]].hi - v[over[i]].lo);
            const SmallNode* x = a;
            while (x > sorted.data() && x[-1].lo() + Listing::MANY > p * STEP)
                x--;
            for (; x < a; x++)
                if (x->lo() + x->rows() > p * STEP)
                    to.around(string(x->pos(), x->depth()), x->lo(), x->rows());
            u64 b = b0;
            while (x < e || b < b1) {
                if (x + 32 < e)
                    s.text.fetch(x[32].pos());
                if (b + 8 < b1)
                    s.text.fetch(v[b + 8].pos);
                if (x == e || (b < b1 && v[b].lo <= x->lo())) {
                    const HeavyNode& y = v[b];
                    if (y.pos + y.d <= s.text.end())
                        to.add(string(y.pos, y.d), y.lo, y.hi - y.lo, events_of(record[b]), record[b], y.pos);
                    b++;
                } else {
                    to.add(string(x->pos(), x->depth()), x->lo(), x->rows(), docs[x - a], Listing::NO_RECORD, 0);
                    x++;
                }
            }
            to.end();
        }
    }
    h.records = records;
    return write_listing(f, starts, h, part, threads);
}

}  // namespace ilogs_search
