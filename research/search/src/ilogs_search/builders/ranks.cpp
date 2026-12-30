// ilogs_ranks OUT THREADS FILE..   puts the ranks.bin of segments that follow each other, or files made by this,
// into one
// (index/ranks.hpp)
#include "index/ranks.hpp"
#include "builders.hpp"
using namespace ilogs_search;

// the words of a file from one place on, in the order of their hashes
struct Reader {
    const Ranks& r;
    const u32 first;  // number of its first segment in the new file
    u64 start, end;   // of the hashes
    const u8* p;
    u64 hash = 0;
    Ranks::List list;
    bool more = true;
    Reader(const Ranks& r, u32 first, u64 from, u64 to) : r(r), first(first), start(from), end(to), p(at(from)) {
        next();
    }
    const u8* at(u64 s) const { return r.words + r.starts[s]; }
    void next() {
        while (start < end && p >= at(start + 1))
            start++;
        if (!(more = start < end))
            return;
        r.each(start, p, at(start + 1), [&](u64 x, const Ranks::List& l) {
            hash = x;
            list = l;
            return false;
        });
        const bool out = r.h->segments > 1 && p[r.h->rest] == Ranks::LONG;
        p = out ? p + r.h->rest + 11 : list.e;
    }
};

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "ilogs_ranks OUT THREADS FILE..\n");
        return 1;
    }
    try {
        const int T = std::max(1, atoi(argv[2]));
        std::vector<Ranks> in(argc - 3);
        std::vector<RankedSegment> seg;
        std::vector<u32> first;
        RanksHeader h;
        for (size_t i = 0; i < in.size(); i++) {
            if (!in[i].open(argv[3 + i], true))
                throw std::runtime_error(std::string("no words of segments in ") + argv[3 + i]);
            first.push_back((u32)seg.size());
            seg.insert(seg.end(), in[i].seg, in[i].seg + in[i].h->segments);
            h.keys += in[i].h->keys;
        }
        h.segments = seg.size();
        h.bits = Ranks::bits_for(h.keys);
        h.rest = (64 - h.bits + 7) / 8;
        // every range of hashes on its own: the words and the long lists of a range, in the order of the ranges
        constexpr u64 RANGE_BITS = 12, RANGES = 1 << RANGE_BITS;
        struct Made {
            std::vector<u8> words, lists;
            std::vector<u32> at;  // per start: where it is in words
            u64 keys = 0;
        };
        std::vector<Made> made(RANGES);
        const u64 per = 1ULL << (h.bits - RANGE_BITS);
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
        for (u64 g = 0; g < RANGES; g++) {
            Made& m = made[g];
            std::vector<Reader> v;
            for (size_t i = 0; i < in.size(); i++) {
                const u64 n = 1ULL << (in[i].h->bits - RANGE_BITS);
                v.emplace_back(in[i], first[i], g * n, (g + 1) * n);
            }
            std::vector<std::pair<u64, u32>> next;  // a heap: the hash that each file is at, the lowest first
            const std::greater<std::pair<u64, u32>> later;
            for (u32 i = 0; i < v.size(); i++)
                if (v[i].more)
                    next.push_back({v[i].hash, i});
            std::make_heap(next.begin(), next.end(), later);
            std::vector<u8> o;
            while (!next.empty()) {
                const u64 x = next[0].first;
                o.clear();
                u32 last = 0;
                while (!next.empty() && next[0].first == x) {
                    Reader& r = v[next[0].second];
                    Ranks::List& l = r.list;
                    while (l.p < l.e) {  // the segment is counted anew, the rest stays
                        if (!l.one)
                            l.last += (u32)Ranks::number(l.p);
                        Ranked y;
                        const u8* const e = Ranks::read(l.p, y);
                        Ranks::put_number(o, r.first + l.last - last);
                        last = r.first + l.last;
                        o.insert(o.end(), l.p, e);
                        l.p = e;
                    }
                    std::pop_heap(next.begin(), next.end(), later);
                    r.next();
                    if (r.more) {
                        next.back().first = r.hash;
                        std::push_heap(next.begin(), next.end(), later);
                    } else
                        next.pop_back();
                }
                const u64 s = (x >> (64 - h.bits)) - g * per;
                while (m.at.size() <= s)
                    m.at.push_back((u32)m.words.size());
                m.words.insert(m.words.end(), (const u8*)&x, (const u8*)&x + h.rest);
                m.keys++;
                if (o.size() <= Ranks::SHORT) {
                    m.words.push_back((u8)o.size());
                    m.words.insert(m.words.end(), o.begin(), o.end());
                    continue;
                }
                const u64 at = m.lists.size();  // in this range: the lists before it are added below
                const u32 n = (u32)o.size();
                m.words.push_back(Ranks::LONG);
                m.words.insert(m.words.end(), (const u8*)&at, (const u8*)&at + 6);
                m.words.insert(m.words.end(), (const u8*)&n, (const u8*)&n + 4);
                m.lists.insert(m.lists.end(), o.begin(), o.end());
            }
            while (m.at.size() < per)
                m.at.push_back((u32)m.words.size());
        }
        std::vector<u64> words{0}, lists{0};
        h.keys = 0;
        for (auto& m : made) {
            words.push_back(words.back() + m.words.size());
            lists.push_back(lists.back() + m.lists.size());
            h.keys += m.keys;
        }
        h.starts = sizeof h + seg.size() * sizeof seg[0];
        h.words = h.starts + ((1ULL << h.bits) + 1) * 8;
        h.lists = h.words + words.back() + 8;  // 8 bytes are read at a time
        h.bytes = h.lists + lists.back() + 64;
        const FilePieces f(argv[1], h.bytes);
        f.put(&h, sizeof h, 0);
        f.put(seg.data(), seg.size() * sizeof seg[0], sizeof h);
        f.put(&words.back(), 8, h.starts + (8ULL << h.bits));
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
        for (u64 g = 0; g < RANGES; g++) {
            Made& m = made[g];
            std::vector<u64> at(per);
            for (u64 i = 0; i < per; i++)
                at[i] = words[g] + m.at[i];
            for (u64 i = 0; i < m.words.size();) {  // the places of the long lists
                u8* const p = &m.words[i + h.rest];
                if (*p != Ranks::LONG) {
                    i += h.rest + 1 + *p;
                    continue;
                }
                u64 x = 0;
                memcpy(&x, p + 1, 6);
                x += lists[g];
                memcpy(p + 1, &x, 6);
                i += h.rest + 11;
            }
            f.put(at.data(), per * 8, h.starts + g * per * 8);
            f.put(m.words.data(), m.words.size(), h.words + words[g]);
            f.put(m.lists.data(), m.lists.size(), h.lists + lists[g]);
        }
        f.close();
        printf("%s: %lu segments, %lu words, %.1f MB\n", argv[1], (unsigned long)h.segments, (unsigned long)h.keys,
               h.bytes / 1e6);
    } catch (const std::exception& e) {
        fprintf(stderr, "ilogs_ranks: %s\n", e.what());
        return 1;
    }
}
