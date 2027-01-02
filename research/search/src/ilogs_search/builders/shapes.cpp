// ilogs_shapes SHARD THREADS [LEAST [OUT]]: writes shapes.bin (shapes.hpp) from the text, into OUT if given. Shapes
// that fewer than LEAST events have (16) are joined into shorter ones. Also writes longest.bin (longest.hpp).
#include "index/shapes.hpp"
#include "builders.hpp"
#include <map>
#include <tuple>
#include <parallel/algorithm>
using namespace ilogs_search;

static u64 hash_of(const char* p, size_t n) {
    const auto mix = [](u64 a, u64 b) {
        const __uint128_t m = (__uint128_t)a * b;
        return (u64)m ^ (u64)(m >> 64);
    };
    u64 h = 0x9E3779B97F4A7C15ULL ^ n;
    const auto add = [&](u64 x) {
        h = mix(h ^ x, 0xff51afd7ed558ccdULL) + 0x2545F4914F6CDD1DULL;
    };
    u64 x = 0;
    if (n < 8) {
        for (size_t i = 0; i < n; i++)
            x = x << 8 | (u8)p[i];
        add(x);
    } else {
        for (size_t i = 0; i + 8 < n; i += 8) {
            memcpy(&x, p + i, 8);
            add(x);
        }
        memcpy(&x, p + n - 8, 8);
        add(x);
    }
    return mix(h, 0xc4ceb9fe1a85ec53ULL);
}

constexpr size_t AHEAD = 16;  // places in a table of hashes are fetched so many early
constexpr u32 PARTS = 512;    // the shapes are split by the hash of their first word: what is joined stays in one part

// event d has a shape, by its number among those that the thread found in the part
struct Rec {
    u32 shape, d;
};
// numbers 0, 1, .. for hashes, in the order in which they come
struct Numbers {
    std::vector<std::pair<u64, u32>> slot;
    u32 n = 0;
    Numbers() : slot(1 << 10, {0, ~0u}) {}
    void clear() {
        std::fill(slot.begin(), slot.end(), std::pair<u64, u32>(0, ~0u));
        n = 0;
    }
    void fetch(u64 g) const { __builtin_prefetch(&slot[g & (slot.size() - 1)]); }
    u32 of(u64 g) {
        for (size_t i = g & (slot.size() - 1);; i = (i + 1) & (slot.size() - 1)) {
            if (slot[i].second == ~0u) {
                slot[i] = {g, n++};
                if (2 * (u64)n > slot.size())
                    grow();
                return n - 1;
            }
            if (slot[i].first == g)
                return slot[i].second;
        }
    }
    void grow() {
        std::vector<std::pair<u64, u32>> old(2 * slot.size(), {0, ~0u});
        old.swap(slot);
        for (auto& x : old)
            if (x.second != ~0u) {
                size_t i = x.first & (slot.size() - 1);
                while (slot[i].second != ~0u)
                    i = (i + 1) & (slot.size() - 1);
                slot[i] = x;
            }
    }
};
// the shapes that a thread has seen, by their hashes: their numbers in their parts, and a second hash of name and part.
// Two shapes with the same hash end the build: threads compare the names of theirs, a thread its own by both hashes
struct Known {
    struct Slot {
        u64 g;
        u32 shape = ~0u, check;
    };
    std::vector<Slot> slot = std::vector<Slot>(1 << 12);
    u64 n = 0;
    void fetch(u64 g) const { __builtin_prefetch(&slot[g & (slot.size() - 1)]); }
    // is_new: the caller sets the number and the check
    Slot& of(u64 g, bool& is_new) {
        if (2 * (n + 1) > slot.size()) {
            std::vector<Slot> old(4 * slot.size());
            old.swap(slot);
            for (const Slot& x : old)
                if (x.shape != ~0u)
                    place(x.g) = x;
        }
        Slot& x = place(g);
        is_new = x.shape == ~0u;
        if (is_new) {
            x.g = g;
            n++;
        }
        return x;
    }
    Slot& place(u64 g) {
        size_t i = g & (slot.size() - 1);
        while (slot[i].shape != ~0u && slot[i].g != g)
            i = (i + 1) & (slot.size() - 1);
        return slot[i];
    }
};
// strings in one piece of memory
struct Names {
    std::string all;
    std::vector<u64> at{0};
    size_t size() const { return at.size() - 1; }
    void add(std::string_view x) {
        all += x;
        at.push_back(all.size());
    }
    std::string_view operator[](size_t i) const { return {all.data() + at[i], at[i + 1] - at[i]}; }
};
// what one thread read, per part: the records, and the hash and name of every shape
struct Own {
    std::vector<Chain<Rec, 1 << 14>> r;
    std::vector<std::vector<u64>> hash;
    std::vector<Names> name;
    Own() : r(PARTS), hash(PARTS), name(PARTS) {}
};
// a shape as it is stored: its bytes, the number of its events and their list
struct Item {
    std::string x;
    u32 n;
    std::string v;
};
typedef std::pair<std::string, std::vector<u32>> Listed;  // a shape and its events

// shapes of too few events, by their number of words, with their events; several with the same name are one
struct Join {
    struct Some {
        u64 docs;
        u32 n, next;  // next: another one with the same name, ~0: none
    };
    struct Level {
        Names name;
        std::vector<Some> some;
        std::vector<u32> docs;
    };
    Level level[Shape::WORDS + 1];
    void add(std::string_view x, u32 words, const u32* v, size_t n) {
        Level& l = level[words];
        l.name.add(x);
        l.some.push_back({l.docs.size(), (u32)n, ~0u});
        l.docs.insert(l.docs.end(), v, v + n);
    }
};

struct ShapeBuilder {
    const Shard& s;
    const int P;
    const u32 least;
    const u64 n;    // events
    Memory memory;  // the records
    std::vector<Own> own;
    std::atomic<bool> bad{false};           // two shapes with the same hash
    std::vector<std::vector<Item>> out;     // per part, then per group of `rest`
    std::vector<std::vector<Listed>> rest;  // per part: shapes of one word whose word itself has to become another
    std::atomic<u64> kinds{0}, posts{0}, kept{0};

    ShapeBuilder(const Shard& s, int threads, u32 least)
        : s(s), P(threads), least(least), n(s.h.ndocs), own(threads), out(PARTS), rest(PARTS) {}

    // every event once: a record per different shape in it (a few twice)
    void read_events() {
#pragma omp parallel num_threads(P)
        {
            Own& o = own[omp_get_thread_num()];
            Memory::Part mine(memory);
            Shape::Cutter cut;
            std::string sh, t;
            Known known;
            struct Last {
                u64 g;
                u32 d, shape;
            };
            std::vector<Last> last(1 << 17, {0, ~0u, 0});  // hashes that just came, with their events and numbers
            struct Other {
                u64 g;
                u32 part, check;
                size_t name;  // where it ends in `names`
            };
            std::vector<Other> others;  // the shapes of an event that are not in `last`: looked up when all are fetched
            std::string names;
            const u64 tid = omp_get_thread_num(), nt = omp_get_num_threads();
            const auto split = [&](u64 i) {
                if (!i || i == nt)
                    return i ? n : 0;
                // Boundaries by cumulative text and fixed work per event.
                constexpr u64 per = 128;
                const u64 goal = (s.h.n + n * per) * i / nt;
                u64 lo = 0, hi = n;
                while (lo < hi) {
                    const u64 m = (lo + hi) / 2;
                    if (s.doc_start[m] + per * m < goal)
                        lo = m + 1;
                    else
                        hi = m;
                }
                return lo;
            };
            for (u64 d = split(tid), stop = split(tid + 1); d < stop; d++) {
                const u64 a = s.doc_start[d] + 1, e = (d + 1 < n ? s.doc_start[d + 1] : s.h.n - 1);
                const u64 len = e > a ? e - a : 0;
                const u8* ptr = nullptr;
                if (!s.text.z && e >= a) {
                    const auto& v = s.text.base;
                    const auto y = std::upper_bound(v.begin(), v.end(), a);
                    if (y != v.end() && e + 64 <= *y)
                        ptr = s.text.addr(a);
                }
                if (!ptr) {
                    t.clear();
                    if (len)
                        s.text.copy(a, len, t);
                    t.append(64, '\0');
                    ptr = (const u8*)t.data();
                }
                Shape::each(ptr, len, cut, [&](u64 g, u64 first, auto shape) {
                    Last& was = last[g >> 47];
                    if (was.g == g && was.d == d)
                        return;
                    const u32 part = first % PARTS;
                    if (was.g == g && was.d != ~0u) {
                        was.d = (u32)d;
                        o.r[part].push({was.shape, (u32)d}, mine);
                        return;
                    }
                    shape(sh);
                    names += sh;
                    known.fetch(g);
                    others.push_back({g, part, (u32)hash_of(sh.data(), sh.size()) ^ part, names.size()});
                });
                size_t from = 0;
                for (const Other& x : others) {
                    bool is_new;
                    Known::Slot& k = known.of(x.g, is_new);
                    if (is_new) {
                        k.shape = (u32)o.name[x.part].size();
                        k.check = x.check;
                        o.hash[x.part].push_back(x.g);
                        o.name[x.part].add({names.data() + from, x.name - from});
                    } else if (k.check != x.check)
                        bad = true;
                    from = x.name;
                    last[x.g >> 47] = {x.g, (u32)d, k.shape};
                    o.r[x.part].push({k.shape, (u32)d}, mine);
                }
                others.clear();
                names.clear();
            }
        }
    }

    // a shape that stays, with the list of its events, to `to`
    void keep(std::string_view x, const u32* v, u32 m, std::vector<Item>& to) {
        Item i{std::string(x), m, {}};
        Shapes::write(v, m, n, i.v);
        kept += i.n;
        to.push_back(std::move(i));
    }

    // By the number of words, the longest first: the shapes of too few events become shorter ones, the others go to
    // `to`. others: gets those whose first word would change, as they may belong to another part
    void settle(Join& join, std::vector<Item>& to, std::vector<Listed>* others) {
        std::vector<u32> v, head;  // head: the first shape of every name
        std::vector<u64> hash;
        std::string y;
        Numbers number;
        for (u32 w = Shape::WORDS; w; w--)
            while (join.level[w].some.size()) {
                Join::Level now;
                std::swap(now, join.level[w]);
                number.clear();
                head.clear();
                hash.resize(now.some.size());
                for (u32 i = 0; i < now.some.size(); i++)
                    hash[i] = hash_of(now.name[i].data(), now.name[i].size());
                for (u32 i = 0; i < now.some.size(); i++) {
                    const std::string_view x = now.name[i];
                    if (i + AHEAD < hash.size())
                        number.fetch(hash[i + AHEAD]);
                    for (u64 g = hash[i];; g++) {  // the next hash if another name has it
                        const u32 k = number.of(g);
                        if (k == head.size())
                            head.push_back(i);
                        else if (now.name[head[k]] != x)
                            continue;
                        else {
                            now.some[i].next = now.some[head[k]].next;
                            now.some[head[k]].next = i;
                        }
                        break;
                    }
                }
                for (const u32 h : head) {
                    v.clear();
                    for (u32 i = h; i != ~0u; i = now.some[i].next)
                        v.insert(v.end(), &now.docs[now.some[i].docs], &now.docs[now.some[i].docs] + now.some[i].n);
                    if (now.some[h].next != ~0u) {
                        std::sort(v.begin(), v.end());
                        v.erase(std::unique(v.begin(), v.end()), v.end());
                    }
                    const std::string_view x = now.name[h];
                    y.clear();
                    if (v.size() < least)
                        Shape::shorter(x, y);
                    if (y.empty())
                        keep(x, v.data(), (u32)v.size(), to);
                    else if (others && y.compare(0, Shape::first(y), x, 0, Shape::first(x)))
                        others->push_back({std::string(x), v});
                    else
                        join.add(y, Shape::words(y), v.data(), v.size());
                }
            }
    }

    // part k: the records of all threads by shape; shapes of enough events stay, the others are joined
    void settle_part(u32 k) {
        Numbers number;
        std::vector<std::string_view> name;
        std::vector<std::vector<u32>> in_all(own.size());  // per thread: the numbers of its shapes among those of all
        for (size_t t = 0; t < own.size(); t++)
            for (size_t i = 0; i < own[t].hash[k].size(); i++) {
                const Own& o = own[t];
                if (i + AHEAD < o.hash[k].size())
                    number.fetch(o.hash[k][i + AHEAD]);
                const u32 x = number.of(o.hash[k][i]);
                in_all[t].push_back(x);
                if (x == name.size())
                    name.push_back(o.name[k][i]);
                else if (name[x] != o.name[k][i])
                    bad = true;
            }
        // the records by the number of their shape, in the order of the events
        std::vector<u32> at(name.size() + 1, 0), last(name.size(), ~0u), num, d;
        u64 all = 0;
        for (auto& o : own)
            all += o.r[k].n;
        num.reserve(all);
        // Each worker read one contiguous range, ordered by its thread number.
        const auto each = [&](auto f) {
            for (size_t t = 0; t < own.size(); t++)
                own[t].r[k].each([&](const Rec* r, u64 size) {
                    for (u64 i = 0; i < size; i++)
                        f(in_all[t][r[i].shape], r[i].d);
                });
        };
        each([&](u32 x, u32 d) {
            const bool again = last[x] == d;
            last[x] = d;
            num.push_back(again ? ~0u : x);
            at[x + 1] += !again;
        });
        for (size_t x = 0; x < name.size(); x++)
            at[x + 1] += at[x];
        d.resize(at.back());
        size_t i = 0;
        std::vector<u32> to(at.begin(), at.end() - 1);
        each([&](u32, u32 event) {
            if (num[i] != ~0u)
                d[to[num[i]]++] = event;
            i++;
        });
        kinds += name.size();
        posts += d.size();
        Join join;
        for (size_t x = 0; x < name.size(); x++) {
            const u32* v = &d[at[x]];
            const u32 m = at[x + 1] - at[x];
            if (m >= least)
                keep(name[x], v, m, out[k]);
            else
                join.add(name[x], Shape::words(name[x]), v, m);
        }
        for (auto& o : own) {
            Names().all.swap(o.name[k].all);
            std::vector<u64>().swap(o.name[k].at);
            std::vector<u64>().swap(o.hash[k]);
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
            Join join;
            for (auto* x : *todo[i])
                join.add(x->first, 1, x->second.data(), x->second.size());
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
        // a few names come from two parts: by their events then, so that the file does not depend on the threads
        __gnu_parallel::sort(
            v.begin(), v.end(),
            [](const Item* a, const Item* b) { return std::tie(a->x, a->v) < std::tie(b->x, b->v); },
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
        if (rename((f + ".tmp").c_str(), f.c_str()))
            throw std::runtime_error("cannot write " + f);
        return h;
    }
};

// longest.bin (longest.hpp)
static u64 write_longest(const Shard& s, const std::string& file, int threads) {
    const std::vector<Longest::Kind> kinds = Longest::usual();
    const Longest::Counter count(kinds);
    const u64 n = s.h.ndocs, K = kinds.size();
    const u64 Z = (n + Longest::ZONE - 1) / Longest::ZONE;
    const LoHeader h = {LO_MAGIC, s.h.n, n, K, Longest::data_at(K, Z), Z};
    std::vector<std::string> zones(K * Z);
#pragma omp parallel num_threads(threads)
    {
        std::string own;
#pragma omp for schedule(dynamic, 1)
        for (u64 z = 0; z < Z; z++) {
            u64 has[16][Longest::WORDS] = {};
            std::string lengths[16];
            for (u64 d = z * Longest::ZONE; d < std::min(n, (z + 1) * Longest::ZONE); d++) {
                const u64 a = s.doc_start[d] + 1,
                          e = d + 1 < n ? s.doc_start[d + 1] : s.text.end() - (s.text.end() == s.h.n ? 1 : 0);
                const u8* p = nullptr;
                if (!s.text.z) {
                    const auto& B = s.text.base;
                    const auto next = std::upper_bound(B.begin(), B.end(), a);  // none: an empty event at the end
                    if (next != B.end() && e <= *next)
                        p = s.text.addr(a);
                }
                if (!p) {
                    own.clear();
                    s.text.copy(a, e - a, own);
                    p = (const u8*)own.data();
                }
                alignas(16) u8 most[16];
                _mm_store_si128((__m128i*)most, count.longest(p, e - a));
                for (u64 k = 0; k < K; k++)
                    if (most[k] >= Longest::LEAST) {
                        has[k][d % Longest::ZONE / 64] |= 1ULL << (d % 64);
                        lengths[k].push_back((char)most[k]);
                    }
            }
            for (u64 k = 0; k < K; k++)
                if (!lengths[k].empty())
                    zones[k * Z + z] = std::string((const char*)has[k], sizeof has[k]) + lengths[k];
        }
    }
    std::string head((const char*)&h, sizeof h);
    head.append((const char*)kinds.data(), K * sizeof(Longest::Kind));
    std::vector<u64> starts(K * Z + 1, h.at_data);
    for (u64 i = 0; i < K * Z; i++)
        starts[i + 1] = starts[i] + zones[i].size();
    head.append((const char*)starts.data(), starts.size() * 8);
    const u64 end = starts.back(), C = 1 << 12;
    const FilePieces f(file, end + 64);  // 64: a whole vector can be read
    f.put(head.data(), head.size(), 0);
    for (u64 i = 0; i < K * Z; i += C) {
        std::string piece;
        for (u64 j = i; j < std::min(K * Z, i + C); j++)
            piece += zones[j];
        f.put(piece.data(), piece.size(), starts[i]);
    }
    f.put(std::string(64, 0).data(), 64, end);
    f.close();
    return end + 64;
}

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
    const std::string out = argc > 4 ? argv[4] : dir;
    const double t2 = now();
    const u64 bytes = write_longest(s, out + "/longest.bin", threads);
    printf("longest.bin %.3f GB, %.1f s\n", bytes / 1e9, now() - t2);
    text_read(s);
    if (b.bad)
        throw std::runtime_error("shapes: two with the same hash");
    const ShHeader h = b.write(out + "/shapes.bin");
    printf(
        "shapes.bin %.2f GB (%.1f MB of names): %.2f M shapes in the text, %.1f per event; %.2f M kept, %.1f per event; read in %.1f s, all %.1f s\n",
        h.bytes / 1e9, h.at_data / 1e6, b.kinds / 1e6, (double)b.posts / b.n, h.count / 1e6, (double)b.kept / b.n,
        t1 - t0, now() - t0);
}
