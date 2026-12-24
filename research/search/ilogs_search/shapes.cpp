// ilogs_shapes SHARD THREADS [LEAST [OUT]]: writes shapes.bin (shapes.hpp) from the text, into OUT if given. Shapes
// that fewer than LEAST events have (16) are joined into shorter ones.
#include "index/shapes.hpp"
#include "builders.hpp"
#include <map>
#include <unordered_map>
#include <parallel/algorithm>
using namespace ilogs_search;

static u64 hash_of(const char* p, size_t n) {
    const auto mix = [](u64 a, u64 b) {
        const __uint128_t m = (__uint128_t)a * b;
        return (u64)m ^ (u64)(m >> 64);
    };
    u64 h = 0x9E3779B97F4A7C15ULL ^ n;
    for (; n;) {
        u64 x = 0;
        const size_t k = std::min<size_t>(n, 8);
        memcpy(&x, p, k);
        h = mix(h ^ x, 0xff51afd7ed558ccdULL) + 0x2545F4914F6CDD1DULL;
        p += k;
        n -= k;
    }
    return mix(h, 0xc4ceb9fe1a85ec53ULL);
}

constexpr u32 PARTS = 512;  // the shapes are split by the hash of their first word: what is joined stays in one part

// event d has the shape with hash g
#pragma pack(push, 4)
struct Rec {
    u64 g;
    u32 d;
};
#pragma pack(pop)
// what one thread read, per part: the records and the shape of every hash
struct Own {
    std::vector<std::vector<Rec>> r;
    std::vector<std::unordered_map<u64, std::string>> name;
    Own() : r(PARTS), name(PARTS) {}
};
// a shape as it is stored: its bytes, the number of its events and their list
struct Item {
    std::string x;
    u32 n;
    std::string v;
};
typedef std::pair<std::string, std::vector<u32>> Listed;                      // a shape and its events
typedef std::vector<std::unordered_map<std::string, std::vector<u32>>> Join;  // by the number of words: shape -> events

struct ShapeBuilder {
    const Shard& s;
    const int P;
    const u32 least;
    const u64 n;  // events
    std::vector<Own> own;
    std::atomic<bool> bad{false};           // two shapes with the same hash
    std::vector<std::vector<Item>> out;     // per part, then per group of `rest`
    std::vector<std::vector<Listed>> rest;  // per part: shapes of one word whose word itself has to become another
    std::atomic<u64> kinds{0}, posts{0}, kept{0};

    ShapeBuilder(const Shard& s, int threads, u32 least)
        : s(s), P(threads), least(least), n(s.h.ndocs), own(threads), out(PARTS), rest(PARTS) {}

    // every event once: one record per different shape in it
    void read_events() {
        std::atomic<u64> next{0};
#pragma omp parallel num_threads(P)
        {
            Own& o = own[omp_get_thread_num()];
            std::vector<Shape::W> w;
            std::string all, sh, t;
            std::vector<std::pair<u64, u32>> seen;
            std::vector<u64> last(1 << 20, 0);  // hashes whose shape was just looked up
            for (u64 a; (a = next.fetch_add(2048)) < n;)
                for (u64 d = a; d < std::min(n, a + 2048); d++) {
                    const u64 b = s.doc_start[d] + 1, e = (d + 1 < n ? s.doc_start[d + 1] : s.h.n - 1);
                    t.clear();
                    if (e > b)
                        s.text.copy(b, e - b, t);
                    seen.clear();
                    Shape::each((const u8*)t.data(), t.size(), w, all, sh, [&](const std::string& x) {
                        const u32 part = hash_of(x.data(), Shape::first(x)) % PARTS;
                        const u64 g = hash_of(x.data(), x.size());
                        seen.push_back({g, part});
                        u64& was = last[g >> 44];
                        if (was != g) {
                            was = g;
                            auto it = o.name[part].find(g);
                            if (it == o.name[part].end())
                                o.name[part].emplace(g, x);
                            else if (it->second != x)
                                bad = true;
                        }
                    });
                    std::sort(seen.begin(), seen.end());
                    seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
                    for (auto& x : seen)
                        o.r[x.second].push_back({x.first, (u32)d});
                }
        }
    }

    // a shape that stays, with the list of its events, to `to`
    void keep(const std::string& x, std::vector<u32>& v, std::vector<Item>& to) {
        Item i{x, (u32)v.size(), {}};
        Shapes::write(v.data(), i.n, n, i.v);
        kept += i.n;
        to.push_back(std::move(i));
    }

    // By the number of words, the longest first: the shapes of too few events become shorter ones, the others go to
    // `to`. others: gets those whose first word would change, as they may belong to another part
    void settle(Join& join, std::vector<Item>& to, std::vector<Listed>* others) {
        for (u32 w = Shape::WORDS; w; w--)
            while (!join[w].empty()) {
                std::unordered_map<std::string, std::vector<u32>> now;
                now.swap(join[w]);
                for (auto& [x, v] : now) {
                    std::sort(v.begin(), v.end());
                    v.erase(std::unique(v.begin(), v.end()), v.end());
                    const std::string y = v.size() >= least ? "" : Shape::shorter(x);
                    if (y.empty()) {
                        keep(x, v, to);
                        continue;
                    }
                    if (others && y.compare(0, Shape::first(y), x, 0, Shape::first(x))) {
                        others->push_back({x, std::move(v)});
                        continue;
                    }
                    auto& longer = join[Shape::words(y)][y];
                    longer.insert(longer.end(), v.begin(), v.end());
                }
            }
    }

    // part k: the records of all threads by shape; shapes of enough events stay, the others are joined
    void settle_part(u32 k) {
        std::unordered_map<u64, std::string> name;
        std::vector<Rec> r;
        for (auto& o : own) {
            for (auto& x : o.name[k]) {
                auto it = name.emplace(x.first, x.second);
                if (!it.second && it.first->second != x.second)
                    bad = true;
            }
            std::unordered_map<u64, std::string>().swap(o.name[k]);
            r.insert(r.end(), o.r[k].begin(), o.r[k].end());
            std::vector<Rec>().swap(o.r[k]);
        }
        std::sort(r.begin(), r.end(), [](const Rec& a, const Rec& b) { return a.g != b.g ? a.g < b.g : a.d < b.d; });
        kinds += name.size();
        posts += r.size();
        Join join(Shape::WORDS + 1);
        for (size_t a = 0; a < r.size();) {
            size_t e = a;
            std::vector<u32> v;
            for (; e < r.size() && r[e].g == r[a].g; e++)
                v.push_back(r[e].d);
            const std::string& x = name[r[a].g];
            if (v.size() >= least)
                keep(x, v, out[k]);
            else {
                auto& y = join[Shape::words(x)][x];
                y.insert(y.end(), v.begin(), v.end());
            }
            a = e;
        }
        settle(join, out[k], &rest[k]);
    }

    // shapes of one word whose word itself has to become another one: grouped by what stands before the word and
    // about its length, which a shorter shape keeps, and each group settled on its own
    void settle_rest() {
        std::map<std::string, std::vector<Listed*>> by;
        for (auto& r : rest)
            for (auto& x : r)
                by[std::string(1, x.first[0]) + (char)((u8)x.first[1] == 'W' && (u8)x.first[2] >= 128
                                                           ? (u8)x.first[2]
                                                           : Shape::about((u32)Shape::length(x.first)))]
                    .push_back(&x);
        std::vector<std::vector<Listed*>*> todo;
        for (auto& x : by)
            todo.push_back(&x.second);
        out.resize(PARTS + todo.size());
#pragma omp parallel for schedule(dynamic, 1) num_threads(P)
        for (size_t i = 0; i < todo.size(); i++) {
            Join join(Shape::WORDS + 1);
            for (auto* x : *todo[i]) {
                auto& y = join[1][x->first];
                y.insert(y.end(), x->second.begin(), x->second.end());
            }
            settle(join, out[PARTS + i], nullptr);
        }
    }

    // shapes.bin: header, then per shape (sorted) the bytes it shares with the one before, its other bytes, the number
    // of its events and where their list is, then the lists. Returns the header
    ShHeader write(const std::string& f) {
        std::vector<Item*> v;
        for (auto& o : out)
            for (auto& x : o)
                v.push_back(&x);
        __gnu_parallel::sort(
            v.begin(), v.end(), [](const Item* a, const Item* b) { return a->x < b->x; },
            __gnu_parallel::default_parallel_tag(P));
        ShHeader h{};
        h.magic = SH_MAGIC;
        h.n = s.h.n;
        h.ndocs = n;
        h.count = v.size();
        h.least = least;
        const u64 m = v.size() + 1;
        std::vector<u8> same(m, 0);
        std::vector<u32> off(m), docs(m, 0);
        std::vector<u64> at(m);
        std::string str;
        u64 z = 0;
        for (size_t i = 0; i < v.size(); i++) {
            const std::string& x = v[i]->x;
            size_t c = 0;
            if (i % Shapes::FULL) {
                const std::string& y = v[i - 1]->x;
                while (c < x.size() && c < y.size() && x[c] == y[c])
                    c++;
            }
            same[i] = (u8)c;
            off[i] = (u32)str.size();
            str.append(x, c, std::string::npos);
            docs[i] = v[i]->n;
            at[i] = z;
            z += v[i]->v.size();
        }
        off[v.size()] = (u32)str.size();
        at[v.size()] = z;
        const auto up = [](u64 x) {
            return (x + 63) / 64 * 64;
        };
        h.at_same = up(sizeof h);
        h.at_off = up(h.at_same + m);
        h.at_str = up(h.at_off + 4 * m);
        h.at_docs = up(h.at_str + str.size());
        h.at_list = up(h.at_docs + 4 * m);
        h.at_data = up(h.at_list + 8 * m);
        h.bytes = h.at_data + z + 64;
        u8* o = big_alloc(h.bytes);
        memset(o + h.at_data + z, 0, 64);
        memcpy(o, &h, sizeof h);
        memcpy(o + h.at_same, same.data(), m);
        memcpy(o + h.at_off, off.data(), 4 * m);
        memcpy(o + h.at_str, str.data(), str.size());
        memcpy(o + h.at_docs, docs.data(), 4 * m);
        memcpy(o + h.at_list, at.data(), 8 * m);
#pragma omp parallel for schedule(dynamic, 256) num_threads(P)
        for (size_t i = 0; i < v.size(); i++)
            memcpy(o + h.at_data + at[i], v[i]->v.data(), v[i]->v.size());
        pwrite_all(f + ".tmp", o, h.bytes, std::min(P, 32));
        rename((f + ".tmp").c_str(), f.c_str());
        return h;
    }
};

int main(int argc, char** argv) {
    if (argc < 3)
        return 1;
    const std::string dir = argv[1];
    const int threads = atoi(argv[2]);
    const u32 least = argc > 3 ? atoi(argv[3]) : 16;
    Shard s;
    s.open(dir, false);
    const double t0 = now();
    ShapeBuilder b(s, threads, least);
    b.read_events();
    const double t1 = now();
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (u32 k = 0; k < PARTS; k++)
        b.settle_part(k);
    b.settle_rest();
    if (b.bad)
        throw std::runtime_error("shapes: two with the same hash");
    const ShHeader h = b.write((argc > 4 ? std::string(argv[4]) : dir) + "/shapes.bin");
    printf(
        "shapes.bin %.2f GB (%.1f MB of names): %.2f M shapes in the text, %.1f per event; %.2f M kept, %.1f per event; read in %.1f s, all %.1f s\n",
        h.bytes / 1e9, h.at_data / 1e6, b.kinds / 1e6, (double)b.posts / b.n, h.count / 1e6, (double)b.kept / b.n,
        t1 - t0, now() - t0);
}
