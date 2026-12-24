// ilogs_counts SHARD THREADS: writes counts.bin (counts.hpp) from the events of the rows (rows.bin), ht.bin and
// cols.bin. Options: COUNT_ROWS (strings with at least so many rows get their numbers stored, 4096)
#include "query.hpp"
#include "builders.hpp"
#include <fcntl.h>
using namespace ilogs_search;

struct Options {
    u64 min_rows = option("COUNT_ROWS", 4096);
};

static const u32 NONE = ~0u;

// a counted string with its rows [lo, hi); id: its place in the order of the text
struct Str4k {
    u64 lo, hi;
    u32 id;
};
// a slot of ht.bin that belongs to a counted string; key: where the string is in the text and its length
struct Slot {
    u64 key, slot;
};
// numbers per class of which most stay zero: only the touched ones are listed and cleared
struct Acc {
    std::vector<long long> v;
    std::vector<u32> on;
    std::vector<u8> is;
    void ensure(u32 classes) {
        if (v.empty()) {
            v.assign(classes, 0);
            is.assign(classes, 0);
        }
    }
    void add(u32 c, long long x) {
        if (!is[c]) {
            is[c] = 1;
            on.push_back(c);
        }
        v[c] += x;
    }
    void clear() {
        for (u32 c : on) {
            v[c] = 0;
            is[c] = 0;
        }
        on.clear();
    }
};
typedef std::vector<std::pair<u32, long long>> List;  // (class, events), as one string has them
// a written list: its two hashes, where it is (bytes [at, at + n) of buffer `who`) and the string it belongs to
struct Rec {
    u64 h, h2, at;
    u32 node, n, who;
};
// per event within one stretch of rows: its last row there (+ 1, 0 = none yet) and its class
struct Last {
    u32 row, cls;
};

static void put_num(u64 x, std::vector<u8>& o) {
    for (; x > 127; x >>= 7)
        o.push_back((u8)(x | 128));
    o.push_back((u8)x);
}

// Events with the same values in the five fields (and the same further tools) are one class: a string then needs
// one number per class, and every filter on these fields is a sum over classes.
struct Classes {
    std::vector<u32> of_event;
    std::vector<CtClass> list;  // the class with the most events first
    std::vector<u32> extra;     // the further tools of the classes that have some
    std::vector<u64> events;    // per class
};

// event -> its further tools, for the events that have some
static std::map<u32, std::vector<u32>> further_tools(const Cols& C) {
    std::map<u32, std::vector<u32>> ex;
    for (auto& [t, l] : C.extra)
        for (u32 d : l) {
            auto& v = ex[d];
            if (std::find(v.begin(), v.end(), t) == v.end())
                v.push_back(t);
        }
    return ex;
}

// Classes::list in its order and the class of every event renumbered to it: the largest class first, so that the
// lists store small numbers for the classes that are in most of them
static void order_classes(Classes& out, const std::vector<std::vector<u32>>& key) {
    std::vector<u32>& cls = out.of_event;
    std::vector<u64>& tot = out.events;
    std::vector<u32> o(key.size()), to(key.size());
    for (u32 i = 0; i < o.size(); i++)
        o[i] = i;
    std::sort(o.begin(), o.end(), [&](u32 a, u32 b) { return tot[a] != tot[b] ? tot[a] > tot[b] : a < b; });
    std::vector<u64> t2;
    for (u32 i = 0; i < o.size(); i++) {
        to[o[i]] = i;
        const auto& k = key[o[i]];
        t2.push_back(tot[o[i]]);
        CtClass x;
        for (int j = 0; j < 5; j++)
            x.code[j] = k[j];
        x.from = (u32)out.extra.size();
        x.n = (u32)k.size() - 5;
        out.extra.insert(out.extra.end(), k.begin() + 5, k.end());
        out.list.push_back(x);
    }
    tot = t2;
#pragma omp parallel for schedule(static)
    for (u64 d = 0; d < cls.size(); d++)
        cls[d] = to[cls[d]];
}

static Classes event_classes(const Cols& C, u64 N) {
    Classes out;
    out.of_event.resize(N);
    std::vector<u32>& cls = out.of_event;
    std::vector<u64>& tot = out.events;
    const std::map<u32, std::vector<u32>> ex = further_tools(C);
    const Col* c[5];
    for (int i = 0; i < 5; i++)
        c[i] = &C.c.at(Counts::FIELDS[i]);
    // classes are numbered as they appear; `quick` finds the class of an event without further tools by hash
    std::map<std::vector<u32>, u32> id;
    std::vector<std::vector<u32>> key;
    std::unordered_map<u64, std::vector<u32>> quick;
    for (u64 d = 0; d < N; d++) {
        std::vector<u32> k(5);
        u64 h = 0;
        for (int i = 0; i < 5; i++)
            h = ht_mix(h, k[i] = c[i]->at(d));
        const auto e = ex.find((u32)d);
        if (e != ex.end())
            k.insert(k.end(), e->second.begin(), e->second.end());
        else {
            auto& q = quick[h];
            bool hit = false;
            for (u32 x : q)
                if (key[x] == k) {
                    cls[d] = x;
                    hit = true;
                }
            if (hit) {
                tot[cls[d]]++;
                continue;
            }
        }
        const auto [it, fresh] = id.emplace(k, (u32)key.size());
        if (fresh) {
            key.push_back(k);
            tot.push_back(0);
        }
        if (e == ex.end())
            quick[h].push_back(it->second);
        cls[d] = it->second;
        tot[cls[d]]++;
    }
    order_classes(out, key);
    return out;
}

// The strings of ht.bin with at least min_rows rows. A string has one or two slots there; the row ranges of two
// strings are apart or one is inside the other, so they form a forest.
struct Strings {
    std::vector<Slot> slots;  // by string: string i of the text order has slots [first[i], first[i + 1])
    std::vector<u64> first;
    std::vector<Str4k> v;     // by rows, a string before those inside it
    std::vector<u32> parent;  // the smallest string around it, in v; NONE at the top
    size_t size() const { return v.size(); }
    // the first string that starts at row a or later
    u32 after(u64 a) const {
        return (u32)(std::lower_bound(v.begin(), v.end(), a, [](const Str4k& x, u64 a) { return x.lo < a; }) -
                     v.begin());
    }
    // the strings that hold row a and start before it, the most frequent first
    std::vector<u32> chain(u64 a) const {
        std::vector<u32> st;
        const u32 k = after(a);
        if (k)
            for (u32 x = k - 1; x != NONE; x = parent[x])
                if (v[x].hi > a)
                    st.push_back(x);
        std::reverse(st.begin(), st.end());
        return st;
    }
};

static Strings counted_strings(const Shard& s, u64 min_rows) {
    Strings out;
    std::vector<Slot>& sl = out.slots;
    const u64 ns = s.tree.header->nslots;
#pragma omp parallel
    {
        std::vector<Slot> v;
#pragma omp for schedule(static)
        for (u64 i = 0; i < ns; i++) {
            const HtSlot& z = s.tree.slots[i];
            if (z.a && (((z.a & 255) << 28) | (z.b >> 36)) >= min_rows)
                v.push_back({(z.b & ((1ULL << 36) - 1)) << 13 | ((z.a >> 21) & 8191), i});
        }
#pragma omp critical
        sl.insert(sl.end(), v.begin(), v.end());
    }
    __gnu_parallel::sort(sl.begin(), sl.end(),
                         [](const Slot& a, const Slot& b) { return a.key != b.key ? a.key < b.key : a.slot < b.slot; });
    std::vector<u64>& first = out.first;
    for (u64 i = 0; i < sl.size(); i++)
        if (!i || sl[i].key != sl[i - 1].key)
            first.push_back(i);
    const size_t m = first.size();
    first.push_back(sl.size());
    // the rows of every string, by backward search of its text
    std::vector<Str4k>& v = out.v;
    v.resize(m);
#pragma omp parallel for schedule(dynamic, 256)
    for (size_t i = 0; i < m; i++) {
        static thread_local std::string t;
        t.clear();
        const u64 k = sl[first[i]].key;
        s.text.copy(k >> 13, k & 8191, t);
        u64 lo = 0, hi = s.h.n;
        for (size_t j = t.size(); j-- > 0 && lo < hi;)
            s.bstep((u8)t[j], lo, hi);
        v[i] = {lo, hi, (u32)i};
    }
    __gnu_parallel::sort(v.begin(), v.end(),
                         [](const Str4k& a, const Str4k& b) { return a.lo != b.lo ? a.lo < b.lo : a.hi > b.hi; });
    out.parent.assign(m, NONE);
    std::vector<u32> st;
    for (u32 i = 0; i < m; i++) {
        while (!st.empty() && v[st.back()].hi <= v[i].lo)
            st.pop_back();
        if (!st.empty())
            out.parent[i] = st.back();
        st.push_back(i);
    }
    return out;
}

// The events of every string per class. Events of a string = its rows without those whose event had an earlier row in
// it. The earlier row and this one meet in one string, the smallest range with both: it and those around it count one
// less. The rows are cut into stretches that are counted at the same time; a string that crosses a border gets the
// sum of its parts, less the events that two parts both counted (join_stretches).
struct EventCounter {
    const Shard& s;
    const Classes& classes;
    const Strings& strs;
    const u64 n, N;
    const u32 nc;
    const int K;                                          // stretches
    std::vector<std::vector<Last>> last;                  // per stretch, per event
    std::vector<std::vector<std::pair<u32, u32>>> begin;  // per stretch: (event, its first row there)
    std::vector<std::vector<std::pair<u32, List>>> part;  // per stretch: the strings that cross its borders
    std::vector<std::vector<u8>> buf;                     // the written lists; the last one is of join_stretches
    std::vector<std::vector<Rec>> recs;

    EventCounter(const Shard& s, const Classes& classes, const Strings& strs, int threads)
        : s(s), classes(classes), strs(strs), n(s.h.n), N(s.h.ndocs), nc((u32)classes.list.size()),
          K((int)std::max<u64>(threads, (n >> 31) + 1)), last(K), begin(K), part(K), buf(K + 1), recs(K + 1) {}

    u64 from(int c) const { return c >= K ? n : n / K * c; }

    // list l of string `node` as bytes into buffer c, with its hashes (equal lists are stored once)
    void emit(u32 node, List& l, int c) {
        std::sort(l.begin(), l.end());
        auto& b = buf[c];
        const u64 at = b.size();
        u64 k = 0;
        for (auto& x : l)
            k += x.second != 0;
        put_num(k, b);
        u32 p = 0;
        for (auto& x : l)
            if (x.second) {
                put_num(x.first - p, b);
                put_num((u64)x.second, b);
                p = x.first;
            }
        u64 h = 1, h2 = 7;
        for (u64 i = at; i < b.size(); i += 8) {
            u64 w = 0;
            memcpy(&w, &b[i], std::min<u64>(8, b.size() - i));
            h = ht_mix(h, w);
            h2 = ht_mix(h2 ^ 0x9E3779B97F4A7C15ULL, w);
        }
        recs[c].push_back({h, h2, at, node, (u32)(b.size() - at), (u32)c});
    }

    // the strings that hold the current row, the most frequent first, each with its first row and its numbers so far
    struct Open {
        std::vector<u32> st;
        std::vector<u64> lo;
        std::vector<Acc> acc;
        void grow(u32 classes) {
            while (acc.size() < st.size()) {
                acc.emplace_back();
                acc.back().v.assign(classes, 0);
                acc.back().is.assign(classes, 0);
            }
        }
    };

    // the innermost open string ends: its list is written if all its rows are in stretch c = [A, B), else kept for
    // join_stretches; its numbers also count for the string around it
    void close(Open& open, List& l, int c, u64 A, u64 B) {
        const u32 x = open.st.back();
        Acc& a = open.acc[open.st.size() - 1];
        l.clear();
        for (u32 k : a.on)
            if (a.v[k])
                l.push_back({k, a.v[k]});
        if (strs.v[x].lo >= A && strs.v[x].hi <= B)
            emit(x, l, c);
        else
            part[c].push_back({x, l});
        if (open.st.size() > 1) {
            Acc& p = open.acc[open.st.size() - 2];
            for (auto& y : l)
                p.add(y.first, y.second);
        }
        a.clear();
        open.st.pop_back();
        open.lo.pop_back();
    }

    // the rows of stretch c in order, as if no event had a row before the stretch
    void count_stretch(int c) {
        const u64 A = from(c), B = from(c + 1);
        const std::vector<Str4k>& v = strs.v;
        const size_t m = v.size();
        auto& L = last[c];
        L.resize(N);
        for (u64 d = 0; d < N; d++)
            L[d] = {0, classes.of_event[d]};
        Open open;
        std::vector<u32>& st = open.st;
        std::vector<u64>& lo = open.lo;
        std::vector<Acc>& acc = open.acc;
        st = strs.chain(A);
        for (u32 x : st)
            lo.push_back(v[x].lo);
        open.grow(nc);
        u32 nx = strs.after(A);
        List l;
        std::vector<u32> docs;
        for (u64 a = A; a < B; a += 16384) {
            const u64 e = std::min(B, a + 16384);
            s.docs_of(a, e, docs);
            for (u64 r = a; r < e; r++) {
                if (r + 24 < e)
                    __builtin_prefetch(&L[docs[r + 24 - a]], 1);
                while (!st.empty() && v[st.back()].hi <= r)
                    close(open, l, c, A, B);
                while (nx < m && v[nx].lo == r) {
                    lo.push_back(v[nx].lo);
                    st.push_back(nx++);
                    open.grow(nc);
                }
                Last& x = L[docs[r - a]];
                if (!st.empty()) {
                    // the event's earlier row p is outside the innermost string: one more there, and one less in the
                    // smallest string that holds both rows
                    const size_t top = st.size();
                    const u64 p = x.row ? A + x.row - 1 : 0;
                    if (!x.row)
                        acc[top - 1].add(x.cls, 1);
                    else if (lo[top - 1] > p) {
                        acc[top - 1].add(x.cls, 1);
                        size_t i = std::upper_bound(lo.begin(), lo.end() - 1, p) - lo.begin();
                        if (i)
                            acc[i - 1].add(x.cls, -1);
                    }
                }
                if (!x.row)
                    begin[c].push_back({docs[r - a], (u32)(r - A)});
                x.row = (u32)(r - A + 1);
            }
        }
        while (!st.empty())
            close(open, l, c, A, B);
    }

    // per string over the border where stretch c starts: the events that stretch c counted as new although an
    // earlier stretch has a row of them in the same string (counted for the smallest such string)
    std::map<u32, std::map<u32, long long>> counted_twice(int c) const {
        const std::vector<Str4k>& v = strs.v;
        const u64 A = from(c);
        const std::vector<u32> st = strs.chain(A);
        std::map<u32, std::map<u32, long long>> own;
        if (st.empty())
            return own;
        for (auto& [d, r0] : begin[c]) {
            const u64 r = A + r0;
            u64 p = ~0ULL;
            for (int q = c; q-- > 0;)
                if (last[q][d].row) {
                    p = from(q) + last[q][d].row - 1;
                    break;
                }
            if (p == ~0ULL)
                continue;
            size_t lo = 0, hi = st.size();
            while (lo < hi) {
                const size_t q = (lo + hi) / 2;
                if (v[st[q]].lo <= p && v[st[q]].hi > r)
                    lo = q + 1;
                else
                    hi = q;
            }
            if (lo)
                own[st[lo - 1]][classes.of_event[d]]++;
        }
        return own;
    }

    // strings over the borders: the same event in two stretches
    void join_stretches(int threads) {
        std::map<u32, Acc> all;  // string -> the sum of its parts
        for (auto& p : part)
            for (auto& x : p) {
                Acc& a = all[x.first];
                a.ensure(nc);
                for (auto& y : x.second)
                    a.add(y.first, y.second);
            }
        std::map<u32, Acc> less;  // string -> what it counted twice
        std::mutex mu;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (int c = 1; c < K; c++) {
            const std::map<u32, std::map<u32, long long>> own = counted_twice(c);
            std::lock_guard<std::mutex> g(mu);
            for (auto& [x, l] : own) {
                Acc& a = less[x];
                a.ensure(nc);
                for (auto& [k, y] : l)
                    a.add(k, y);
            }
        }
        // from the inside out: what a string counted twice, the strings around it counted twice too
        std::vector<u32> ids;
        for (auto& x : all)
            ids.push_back(x.first);
        for (size_t i = ids.size(); i-- > 0;) {
            const u32 x = ids[i];
            Acc& a = all[x];
            auto e = less.find(x);
            if (e != less.end()) {
                for (u32 k : e->second.on)
                    a.add(k, -e->second.v[k]);
                if (strs.parent[x] != NONE) {
                    Acc& p = less[strs.parent[x]];
                    p.ensure(nc);
                    for (u32 k : e->second.on)
                        p.add(k, e->second.v[k]);
                }
            }
            List l;
            for (u32 k : a.on)
                if (a.v[k])
                    l.push_back({k, a.v[k]});
            emit(x, l, K);
        }
    }
};

// The lists as they are stored: equal lists once, each at a multiple of 1 << shift so that 32 bits address it.
struct Packed {
    std::vector<u8> data;
    std::vector<u32> at;  // per string (in Strings::v): where its list starts, in units of 1 << shift
    u64 shift = 0, bytes = 0, lists = 0;
};

static Packed pack_lists(EventCounter& counter, size_t m) {
    const auto& buf = counter.buf;
    std::vector<Rec> all;
    for (auto& x : counter.recs) {
        all.insert(all.end(), x.begin(), x.end());
        std::vector<Rec>().swap(x);
    }
    if (all.size() != m)
        throw std::runtime_error(std::to_string(all.size()) + " lists for " + std::to_string(m) + " strings");
    __gnu_parallel::sort(all.begin(), all.end(), [](const Rec& a, const Rec& b) {
        return a.h != b.h ? a.h < b.h : a.h2 != b.h2 ? a.h2 < b.h2 : a.node < b.node;
    });
    Packed out;
    u64& bytes = out.bytes;
    u64& shift = out.shift;
    const auto same = [&](const Rec& a, const Rec& b) {
        return a.h == b.h && a.h2 == b.h2 && a.n == b.n && !memcmp(&buf[a.who][a.at], &buf[b.who][b.at], a.n);
    };
    u64 raw = 0;
    for (u64 i = 0; i < m; i++)
        if (!i || !same(all[i], all[i - 1]))
            raw += all[i].n + 3;
    while (raw + (m << shift) >> shift >> 32)
        shift++;
    out.at.resize(m);
    std::vector<u64> to(m);
    for (u64 i = 0; i < m; i++) {
        if (i && same(all[i], all[i - 1]))
            to[i] = to[i - 1];
        else {
            bytes = (bytes + (1ULL << shift) - 1) >> shift << shift;
            to[i] = bytes;
            bytes += all[i].n;
            out.lists++;
        }
        out.at[all[i].node] = (u32)(to[i] >> shift);
    }
    out.data.assign(bytes + 64, 0);
#pragma omp parallel for schedule(static)
    for (u64 i = 0; i < m; i++)
        if (!i || to[i] != to[i - 1])
            memcpy(&out.data[to[i]], &buf[all[i].who][all[i].at], all[i].n);
    return out;
}

// Which slots of ht.bin have a list (a bit each, with the number of bits before every 64) and where it is.
struct SlotMarks {
    std::vector<u64> bits;
    std::vector<u32> rank, ptr;
};

static SlotMarks mark_slots(const Shard& s, const Strings& strs, const Packed& packed) {
    const size_t m = strs.size();
    const u64 ns = s.tree.header->nslots;
    const auto& sl = strs.slots;
    const auto& first = strs.first;
    std::vector<u32> node_of(m);
    for (u32 i = 0; i < m; i++)
        node_of[strs.v[i].id] = i;
    SlotMarks out;
    out.bits.assign(ns / 64 + 1, 0);
    out.rank.assign(ns / 64 + 1, 0);
    std::vector<std::pair<u64, u32>> by(sl.size());
    u64 bad = 0;
#pragma omp parallel for schedule(static) reduction(+ : bad)
    for (size_t i = 0; i < m; i++) {
        const u32 x = node_of[i];
        for (u64 j = first[i]; j < first[i + 1]; j++)
            by[j] = {sl[j].slot, packed.at[x]};
        // where ht.bin has the number of all events of the string, the list must add up to it
        if (const EvRec* r = s.record(&s.tree.slots[sl[first[i]].slot])) {
            u64 c = 0;
            Counts::each(&packed.data[(u64)packed.at[x] << packed.shift], [&](u32, u64 k) { c += k; });
            bad += c != r->docs;
        }
    }
    if (bad)
        throw std::runtime_error(std::to_string(bad) + " lists do not add up");
    __gnu_parallel::sort(by.begin(), by.end());
    for (auto& x : by) {
        out.bits[x.first >> 6] |= 1ULL << (x.first & 63);
        out.ptr.push_back(x.second);
    }
    u32 k = 0;
    for (size_t i = 0; i < out.bits.size(); i++) {
        out.rank[i] = k;
        k += (u32)__builtin_popcountll(out.bits[i]);
    }
    return out;
}

// counts.bin: header, classes, events per class, marks, lists; every part starts at a multiple of 64 bytes
static u64 write_counts(const std::string& out, const Shard& s, u64 min_rows, const Classes& classes,
                        const SlotMarks& marks, const Packed& packed) {
    const u32 nc = (u32)classes.list.size();
    CtHeader h{};
    h.magic = CT_MAGIC;
    h.n = s.h.n;
    h.ndocs = s.h.ndocs;
    h.nslots = s.tree.header->nslots;
    h.rows = min_rows;
    h.nclass = nc;
    h.nextra = classes.extra.size();
    h.nmark = marks.ptr.size();
    h.shift = packed.shift;
    const auto line = [](u64 x) {
        return (x + 63) / 64 * 64;
    };
    h.at_total = line(sizeof h + nc * sizeof(CtClass) + classes.extra.size() * 4);
    h.at_bits = line(h.at_total + nc * 8);
    h.at_rank = line(h.at_bits + marks.bits.size() * 8);
    h.at_ptr = line(h.at_rank + marks.rank.size() * 4);
    h.at_data = line(h.at_ptr + marks.ptr.size() * 4);
    h.bytes = h.at_data + packed.data.size();
    const int fd = open((out + ".tmp").c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0)
        throw std::runtime_error("cannot write " + out);
    const auto put = [&](const void* p, u64 k, u64 o) {
        while (k) {
            const ssize_t w = pwrite(fd, p, std::min<u64>(k, 1 << 30), o);
            if (w <= 0) {
                perror("write");
                exit(1);
            }
            p = (const u8*)p + w;
            k -= w;
            o += w;
        }
    };
    put(classes.list.data(), nc * sizeof(CtClass), sizeof h);
    put(classes.extra.data(), classes.extra.size() * 4, sizeof h + nc * sizeof(CtClass));
    put(classes.events.data(), nc * 8, h.at_total);
    put(marks.bits.data(), marks.bits.size() * 8, h.at_bits);
    put(marks.rank.data(), marks.rank.size() * 4, h.at_rank);
    put(marks.ptr.data(), marks.ptr.size() * 4, h.at_ptr);
    put(packed.data.data(), packed.data.size(), h.at_data);
    put(&h, sizeof h, 0);
    if (close(fd) || rename((out + ".tmp").c_str(), out.c_str())) {
        perror("rename");
        exit(1);
    }
    return h.bytes;
}

int main(int argc, char** argv) {
    if (argc < 3)
        return 1;
    const std::string dir = argv[1];
    const int threads = atoi(argv[2]);
    const Options opt;
    omp_set_num_threads(threads);
    const double t0 = now();
    Shard s;
    s.open(dir, false);
    Cols cols;
    cols.read(dir, false, s.h.ndocs);
    if (!s.tree.header || !cols.c.count("tool")) {
        fprintf(stderr, "needs ht.bin and cols.bin\n");
        return 1;
    }
    try {
        const Classes classes = event_classes(cols, s.h.ndocs);
        const double t1 = now();
        const Strings strs = counted_strings(s, opt.min_rows);
        const double t2 = now();

        EventCounter counter(s, classes, strs, threads);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (int c = 0; c < counter.K; c++)
            counter.count_stretch(c);
        counter.join_stretches(threads);
        std::vector<std::vector<Last>>().swap(counter.last);
        const double t3 = now();

        const Packed packed = pack_lists(counter, strs.size());
        const SlotMarks marks = mark_slots(s, strs, packed);
        const u64 bytes = write_counts(dir + "/counts.bin", s, opt.min_rows, classes, marks, packed);
        printf(
            "{\"count_bytes\": %lu, \"classes\": %u, \"strings\": %zu, \"lists\": %lu, \"list_bytes\": %lu, \"classes_s\": %.1f, \"strings_s\": %.1f, \"count_s\": %.1f, \"seconds\": %.1f}\n",
            bytes, (u32)classes.list.size(), strs.size(), packed.lists, packed.bytes, t1 - t0, t2 - t1, t3 - t2,
            now() - t0);
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
