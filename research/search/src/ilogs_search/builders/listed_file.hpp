// listed.bin (index/listed.hpp) from the nodes with many rows, which ilogs_heavy has, and those with fewer, which
// ilogs_build2 left (prefixes.hpp)
#pragma once
#include "prefixes.hpp"
#include "index/listed.hpp"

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
    void add(const Text& t, u64 lo, u64 rows, u32 docs, u32 record) {
        const u32 shared = common(last, t);
        if (shared == t.n)
            return;  // cut to the string of a node around it
        while (!open.empty() && open.back().hi <= lo)
            open.pop_back();
        while (true) {
            const u32 same = count ? shared : 0;
            item.clear();
            Listing::put(t.s, t.n, same, item);
            Listing::put(lo - (count ? last_lo : 0), item);
            Listing::put(rows, item);
            Listing::put(rows - docs, item);
            if (rows >= Listing::MANY)
                for (int i = 0; i < 4; i++)
                    item.push_back((u8)(record >> 8 * i));
            if (count && page.size() + item.size() > Listing::PAGE) {
                end();
                continue;
            }
            break;
        }
        if (!count) {
            page.assign(Listing::HEAD, 0);
            page[Listing::HEAD - 1] = (u8)open.size();
            for (auto& x : open) {
                page.push_back((u8)x.length);
                Listing::put(x.lo, page);
                Listing::put(x.hi - x.lo, page);
            }
            about.push_back({t, t, lo, lo, lo + rows});
        }
        page.insert(page.end(), item.begin(), item.end());
        about.back().last = last = t;
        about.back().last_lo = last_lo = lo;
        about.back().last_hi = lo + rows;
        open.push_back({lo, lo + rows, t.n});
        count++;
        strings++;
    }
    void end() {
        if (!count)
            return;
        page[0] = (u8)count;
        page[1] = (u8)(count >> 8);
        page.resize(Listing::PAGE, 0);
        bytes.insert(bytes.end(), page.begin(), page.end());
        count = 0;
    }

private:
    std::vector<u8> page, item;
    Text last;
    u64 last_lo = 0;
    u32 count = 0;
};

// v, parent: the nodes with MANY rows or more and the innermost around each; record: per node the number of its record
// (NO_RECORD: a string over the end of the text, not listed); events_of(number): of a record; records: how many ev.bin
// has; few: the other nodes in any order
template <class Events>
static u64 write_listed(const std::string& f, const Shard& s, const Items<HeavyNode>& v, const std::vector<u32>& parent,
                        const std::vector<u32>& record, Events events_of, u64 records, Items<SmallNode> few,
                        int threads) {
    constexpr u64 STEP = 1 << 22;
    const u64 n = s.h.n, parts = n / STEP + 1;
    // few by stretches of rows
    std::vector<u64> at(parts + 1, 0);
    Items<SmallNode> sorted(few.size());
    {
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
    }
    std::vector<ListingPages> part(parts);
#pragma omp parallel num_threads(threads)
    {
        FewEvents events;
        std::vector<u32> docs;
        std::string text;
#pragma omp for schedule(dynamic, 1)
        for (u64 p = 0; p < parts; p++)
            std::sort(sorted.data() + at[p], sorted.data() + at[p + 1], [](const SmallNode& x, const SmallNode& y) {
                return x.lo() != y.lo() ? x.lo() < y.lo() : x.rows() > y.rows();
            });
#pragma omp for schedule(dynamic, 1)
        for (u64 p = 0; p < parts; p++) {
            const SmallNode *const a = sorted.data() + at[p], *const e = sorted.data() + at[p + 1];
            docs.resize(e - a);
            events.count(s.row_events, a, e - a, docs.data());
            ListingPages& to = part[p];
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
                    if (record[b] != Listing::NO_RECORD)
                        to.add(string(y.pos, y.d), y.lo, y.hi - y.lo, events_of(record[b]), record[b]);
                    b++;
                } else {
                    to.add(string(x->pos(), x->depth()), x->lo(), x->rows(), docs[x - a], Listing::NO_RECORD);
                    x++;
                }
            }
            to.end();
        }
    }
    // what a page needs to know of the ones beside it
    ListingHeader h;
    h.n = n;
    std::vector<u32> key_at;
    ListingPages::Text key;  // the last one
    std::vector<u8> keys;
    std::vector<u64> first(parts + 1, 0);
    const ListingPages::About* before = nullptr;
    u8* page_before = nullptr;
    const auto five = [](u8* p, u64 x) {
        memcpy(p, &x, 5);
    };
    for (u64 p = 0; p < parts; p++) {
        first[p] = h.pages;
        for (size_t i = 0; i < part[p].about.size(); i++) {
            const auto& x = part[p].about[i];
            u8* const page = &part[p].bytes[i * Listing::PAGE];
            ListingPages::Text now;
            if (before) {
                const u32 same = ListingPages::common(before->last, x.first);
                if (same == x.first.n)
                    throw std::runtime_error("listed.bin: strings out of order");
                now = x.first;
                now.n = same + 1;
                five(page + 2, before->last_hi > x.lo ? before->last_lo : before->last_hi);
                five(page_before + 7, x.lo);
            }
            const bool first_of_group = (h.pages + i) % Listing::GROUP == 0;
            if (first_of_group)
                key_at.push_back((u32)keys.size());
            Listing::put(now.s, now.n, first_of_group ? 0 : ListingPages::common(key, now), keys);
            key = now;
            before = &x;
            page_before = page;
        }
        h.pages += part[p].about.size();
        h.strings += part[p].strings;
    }
    first[parts] = h.pages;
    if (!h.pages)
        return 0;
    five(page_before + 7, n);
    h.records = records;
    h.key_bytes = keys.size();
    const u64 end = Listing::PAGE * (1 + h.pages), bytes = end + key_at.size() * 4 + keys.size();
    FilePieces to(f, bytes);
    to.put(&h, sizeof h, 0);
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads)
    for (u64 p = 0; p < parts; p++)
        if (!part[p].bytes.empty())
            to.put(part[p].bytes.data(), part[p].bytes.size(), Listing::PAGE * (1 + first[p]));
    to.put(key_at.data(), key_at.size() * 4, end);
    to.put(keys.data(), keys.size(), end + key_at.size() * 4);
    to.close();
    printf("{\"listed\": %lu, \"pages\": %lu, \"keys_mb\": %.1f}\n", h.strings, h.pages,
           (keys.size() + 4 * key_at.size()) / 1e6);
    return bytes;
}

}  // namespace ilogs_search
