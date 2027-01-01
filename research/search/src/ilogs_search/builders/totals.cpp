// ilogs_totals OUT THREADS SEGMENT..            writes the table OUT (query/totals.hpp) for these segments, oldest
// first ilogs_totals OUT THREADS --add OLD SEGMENT..  the table OLD with these segments after its own; reads only them
// The strings of a new table: those with at least TOTALS_ROWS rows per segment (1024) on the average, up to
// TOTALS_LENGTH bytes (256). One of the segments then has them as often, so its listed.bin and ht.bin name them (from
// 512 rows on). With --add the strings stay those of OLD.
//
// A node of the tree of one segment is a string and all it starts with, down to its parent. It is looked up in every
// segment, along its bytes: where the rows of one of them change, the node is cut, so that every piece stands for
// strings with the same events in all segments and has one record, the sum over the segments. A piece that several
// segments have as a frequent string is written for the first of them only.
#include "query.hpp"
#include "builders.hpp"
#include "query/event_classes.hpp"
#include "query/totals.hpp"
#include "query/regex/looks.hpp"
using namespace ilogs_search;

struct Options {
    u64 rows = option("TOTALS_ROWS", 1024);
    u32 length = (u32)std::min<u64>(HT_MAXD, option("TOTALS_LENGTH", 256));
};

typedef std::vector<std::pair<u32, u64>> List;  // (class or day, events)

// sorts a list and adds up the entries with the same number
static void add_up(List& l) {
    std::sort(l.begin(), l.end());
    size_t k = 0;
    for (size_t i = 0; i < l.size(); i++)
        if (k && l[k - 1].first == l[i].first)
            l[k - 1].second += l[i].second;
        else
            l[k++] = l[i];
    l.resize(k);
}

// One numbering of the classes of all segments, by the names of their values
struct ClassNames {
    std::vector<std::string> names[5];
    std::unordered_map<std::string, u32> code[5];
    std::map<std::vector<u32>, u32> id;
    std::vector<CtClass> list;
    std::vector<u32> extra;
    u32 value(int field, const std::string& x) {
        const auto [i, fresh] = code[field].emplace(x, (u32)names[field].size());
        if (fresh)
            names[field].push_back(x);
        return i->second;
    }
    u32 number(const std::vector<u32>& key) {  // the five values, then the further tools
        const auto [i, fresh] = id.emplace(key, (u32)list.size());
        if (fresh) {
            CtClass x;
            std::copy(key.begin(), key.begin() + 5, x.code);
            x.from = (u32)extra.size();
            x.n = (u32)key.size() - 5;
            extra.insert(extra.end(), key.begin() + 5, key.end());
            list.push_back(x);
        }
        return i->second;
    }
};

// lengths of a string from the last step to `to`: they have the same rows in a segment. record: its number
// in ev.bin; or NO_RECORD: their events are the first n of Walk::few
struct Step {
    u32 to;
    u64 rows;
    u32 record;
};
struct Walk {
    std::vector<Step> steps;
    std::vector<std::pair<u32, u32>> few;  // how many bytes a place has of the string, its event; the longest first
    u32 rare = 0;  // from this length on the string has no record and is still to be looked up (walk_few); 0: nothing
    u64 rows(u32 m) const {
        for (auto& x : steps)
            if (x.to >= m)
                return x.rows;
        return 0;
    }
};

static inline u32 same_bytes(const u8* a, const u8* b, u32 from, u32 to) {
    while (from < to && a[from] == b[from])
        from++;
    return from;
}

struct Segment {
    Shard s;
    std::shared_ptr<Cols> C = std::make_shared<Cols>();
    Sets E;
    std::vector<u32> of_event, of_list;  // class of every event; of the classes of counts.bin
    const Col* time = nullptr;
    u64 day = 0;  // the day of all events, when it is one
    bool one_day = false;
    u64 mark = 0;

    void open(const std::string& dir) {
        s.open(dir, true);
        C->open(dir, true, s.h.ndocs);
        // (no listed.bin: none of its strings is frequent)
        if (!s.tree.record_of || !s.row_events || s.text.z || s.text.parts.size() != 1 || !C->c.count("tool"))
            throw std::runtime_error(dir + ": needs ht.bin, ev.bin, rows.bin, cols.bin and text.bin");
        E.open(dir, true, s);
        C->counts = std::make_shared<Counts>();
        C->counts->open(s);
        C->runs = std::make_shared<Runs>();
        C->runs->open(*C, s.doc_start, s.h.n - 1);
        time = &C->c.at("time");
        u64 lo = ~0ULL, hi = 0;
        for (auto& z : C->zone.at("time")) {
            lo = std::min(lo, z.first);
            hi = std::max(hi, z.second);
        }
        day = lo / Totals::DAY;
        one_day = day == hi / Totals::DAY;
        mark = segment_mark(s, *C);
    }
    // its classes in the numbering of all segments
    void classes(ClassNames& all) {
        std::vector<u32> to[5];
        for (int f = 0; f < 5; f++)
            for (const std::string_view x : C->c.at(Counts::FIELDS[f]).values)
                to[f].push_back(all.value(f, std::string(x)));
        const auto number = [&](const CtClass& c, const u32* extra) {
            std::vector<u32> key;
            for (int f = 0; f < 5; f++)
                key.push_back(to[f][c.code[f]]);
            for (u32 j = 0; j < c.n; j++)
                key.push_back(to[4][extra[c.from + j]]);
            return all.number(key);
        };
        Classes k = event_classes(*C, s.h.ndocs);
        std::vector<u32> own;
        for (auto& c : k.list)
            own.push_back(number(c, k.extra.data()));
        of_event = std::move(k.of_event);
#pragma omp parallel for schedule(static)
        for (u64 d = 0; d < of_event.size(); d++)
            of_event[d] = own[of_event[d]];
        if (C->counts->h)
            for (u64 i = 0; i < C->counts->h->nclass; i++)
                of_list.push_back(number(C->counts->cl[i], C->counts->extra));
    }

    // the strings w[0, m), pd < m <= d, as far as they have a record
    void walk(const u8* w, u32 pd, u32 d, Walk& o) const {
        o.steps.clear();
        o.few.clear();
        o.rare = 0;
        for (u32 m = pd; m < d;) {
            u64 rows, pos;
            u32 record = Listing::NO_RECORD, e = 0;
            u8 room[Listing::LONG];
            const u8* x = room;  // the longest string with the same rows, of e bytes
            if (m < Listing::LONG && !s.listed) {
            } else if (m < Listing::LONG) {
                const Listing::Coded c(*s.listed.h, w, m + 1);
                Listing::End v(c, 0);
                if (s.listed.look(v)) {
                    record = v.hit.record;
                    rows = v.hit.hi - v.hit.lo;
                    e = Listing::string(v.page, v.at, room);
                }
            } else if (const auto z = s.ht_find(w, m + 1, rows, pos)) {
                record = s.tree.record_of[z.index];
                x = s.text.addr(pos);
                e = (u32)(z->a >> 21) & 8191;
            }
            if (record == Listing::NO_RECORD) {
                o.rare = m + 1;
                return;
            }
            e = std::min(d, e);
            m = same_bytes(x, w, m + 1, e);
            if (!o.steps.empty() && o.steps.back().rows == rows && o.steps.back().record == record)
                o.steps.back().to = m;  // the rest of a node, longer than the strings of listed.bin
            else
                o.steps.push_back({m, rows, record});
            if (m < e)
                return;  // all rows go on with another byte
        }
    }
    // the other lengths, with fewer rows than strings with a record have: from their places
    void walk_few(const u8* w, u32 d, Walk& o) const {
        const u32 m = o.rare;
        static thread_local std::vector<u64> pos;
        Shard::Hits H = s.search(w, m);
        if (H.direct)
            pos.swap(H.pos);
        else
            s.places(w, m, H.lo, H.hi, pos);
        for (u64 p : pos)
            o.few.push_back(
                {same_bytes(s.text.addr(p), w, m, (u32)std::min<u64>(d, s.text.end() - p)), (u32)s.doc_of(p)});
        std::sort(o.few.rbegin(), o.few.rend());
        for (size_t i = o.few.size(); i-- > 0;)
            if (i + 1 == o.few.size() || o.few[i].first != o.few[i + 1].first)
                o.steps.push_back({o.few[i].first, i + 1, Listing::NO_RECORD});
    }

    // adds the events of a step per class and per day; w[0, m) is one of its strings
    void count(const u8* w, u32 m, const Step& x, const Walk& o, List& classes, List& days) const {
        static thread_local std::vector<u32> d;
        d.clear();
        EvRec local;
        const u8* l = x.record != Listing::NO_RECORD ? C->counts->list(s.tree.direct(x.record)) : nullptr;
        if (l) {
            Counts::each(l, [&](u32 c, u64 e) { classes.push_back({of_list[c], e}); });
            if (!one_day) {
                Query q;
                q.all = {{std::string((const char*)w, m)}};
                q.count = true;
                q.k = 0;
                q.T = 1;
                q.group = "time";
                q.per = Totals::DAY;
                q.f.finish(s.h.ndocs);
                Out a;
                Runner(s, *C, q, nullptr, &E).by_sets(a, time, 0);
                for (auto& [day, e] : a.groups)
                    days.push_back({(u32)day, e});
            }
        } else {
            if (x.record != Listing::NO_RECORD) {
                const auto [lo, hi] = s.find(w, m);
                s.docs_of(lo, hi, d);
            } else
                for (size_t i = 0; i < x.rows; i++)
                    d.push_back(o.few[i].second);
            std::sort(d.begin(), d.end());
            d.erase(std::unique(d.begin(), d.end()), d.end());
            for (u32 e : d) {
                classes.push_back({of_event[e], 1});
                if (!one_day)
                    days.push_back({(u32)(time->at(e) / Totals::DAY), 1});
            }
        }
        if (one_day)
            days.push_back({(u32)day, x.record != Listing::NO_RECORD ? s.tree.at(x.record, local)->docs : d.size()});
    }
    // are there events of the first day of 1970? 0 stands for no time
    bool early() const {
        for (u64 d = 0; d < s.h.ndocs; d++)
            if (time->at(d) && time->at(d) < Totals::DAY)
                return true;
        return false;
    }
    void count_all(List& classes, List& days) const {
        std::unordered_map<u32, u64> a, b;
        for (u64 d = 0; d < s.h.ndocs; d++) {
            a[of_event[d]]++;
            b[(u32)(time->at(d) / Totals::DAY)]++;
        }
        classes.insert(classes.end(), a.begin(), a.end());
        days.insert(days.end(), b.begin(), b.end());
    }
};

static void put_num(u64 x, std::vector<u8>& o) {
    for (; x > 127; x >>= 7)
        o.push_back((u8)(x | 128));
    o.push_back((u8)x);
}
static void put_list(const List& l, std::vector<u8>& o) {
    put_num(l.size(), o);
    u32 p = 0;
    for (auto& x : l) {
        put_num(x.first - p, o);
        put_num(x.second, o);
        p = x.first;
    }
}
static void put_record(List& classes, List& days, std::vector<u8>& o) {
    add_up(classes);
    add_up(days);
    u64 n = 0, m = 0;
    for (auto& x : classes)
        n += x.second;
    for (auto& x : days)
        m += x.second;
    if (n != m)
        throw std::runtime_error("the numbers per class and per day do not add up");
    put_num(n, o);
    put_list(classes, o);
    put_list(days, o);
}

// a node of the table while it is made: the text of its string and its record in the buffers of a thread
struct Piece {
    u64 text, rec;
    u32 n, pd, d, who;  // n: bytes of the record
};
struct Buffers {
    std::vector<u8> text, rec;
    std::vector<Piece> v;
};

struct Builder {
    std::vector<std::unique_ptr<Segment>> segs;
    std::unique_ptr<Totals> old;
    ClassNames all;
    Options opt;
    std::vector<Buffers> own;
    std::vector<u8> root;

    // string w[0, d) with the parent w[0, pd). from: the segment it is frequent in; or base: its record in the old
    // table
    void node(const u8* w, u32 pd, u32 d, size_t from, const u8* base, Buffers& o, int who) const {
        static thread_local std::vector<Walk> walks;
        static thread_local std::vector<u32> cuts;
        static thread_local List classes, days;
        walks.resize(segs.size());
        cuts.assign(1, d);
        const u64 least = base ? 0 : opt.rows * segs.size();
        u32 done = pd;  // strings up to here belong to an older segment
        u64 most = 0;   // rows of the shortest string, at most
        for (size_t j = 0; j < segs.size(); j++) {
            segs[j]->walk(w, pd, d, walks[j]);
            for (auto& x : walks[j].steps)
                if (j < from && !base && x.rows >= opt.rows)
                    done = std::max(done, x.to);
            if (done == d)
                return;
            most += walks[j].rare == pd + 1 ? segs[j]->s.tree.header->T : walks[j].rows(pd + 1);
        }
        if (most < least)
            return;
        for (size_t j = 0; j < segs.size(); j++) {
            if (walks[j].rare)
                segs[j]->walk_few(w, d, walks[j]);
            for (auto& x : walks[j].steps)
                cuts.push_back(x.to);
        }
        std::sort(cuts.begin(), cuts.end());
        cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
        const u64 text = o.text.size();
        o.text.insert(o.text.end(), w, w + d);
        u32 a = pd;
        for (u32 b : cuts) {
            if (b <= done) {
                a = std::max(a, b);
                continue;
            }
            u64 rows = 0;
            for (auto& x : walks)
                rows += x.rows(b);
            if (rows < least)
                break;
            classes.clear();
            days.clear();
            if (base)
                Totals::each(
                    base, [&](u32 c, u64 e) { classes.push_back({c, e}); },
                    [&](u32 c, u64 e) { days.push_back({c, e}); });
            for (size_t j = 0; j < segs.size(); j++)
                for (auto& x : walks[j].steps)
                    if (x.to >= b) {
                        segs[j]->count(w, b, x, walks[j], classes, days);
                        break;
                    }
            const u64 at = o.rec.size();
            put_record(classes, days, o.rec);
            o.v.push_back({text, at, (u32)(o.rec.size() - at), a, b, (u32)who});
            a = b;
        }
    }

    // every node of a tree once: a node with two slots is taken at that of the shorter prefix. f(text, pd, d, slot)
    template <class F> void nodes(const HeavyTree& t, const u8* text, u64 bytes, int threads, F f) const {
        std::string error;
#pragma omp parallel for schedule(dynamic, 1024) num_threads(threads)
        for (u64 i = 0; i < t.header->nslots; i++) {
            if (t.slim && !(t.slim[i].ctrl & 4096))
                continue;
            const HtSlot z = t.slim ? t.get(i).node : t.slots[i];
            if (!z.a)
                continue;
            const u32 pd = (z.a >> 8) & 8191;
            u32 d = std::min<u32>(opt.length, (z.a >> 21) & 8191);
            const u64 pos = z.b & ((1ULL << 36) - 1);
            if (pd >= d || pos + d > bytes)
                continue;
            const u8* w = text + pos;
            if (!t.slim && z.a >> 34 != t.fingerprint(ht_hash(w, pd + 1)))
                continue;
            for (u32 k = 0; k < d; k++)
                if (w[k] == 0xFF || w[k] == 0xFA)
                    d = k;  // strings within an event
            if (d <= pd)
                continue;
            try {
                f(w, pd, d, z, omp_get_thread_num());
            } catch (const std::exception& e) {
#pragma omp critical
                error = e.what();
            }
        }
        if (!error.empty())
            throw std::runtime_error(error);
    }

    void run(int threads) {
        own.resize(threads);
        if (old)
            nodes(old->tree, old->r.p + old->h->at_text, old->h->at_rec - old->h->at_text, threads,
                  [&](const u8* w, u32 pd, u32 d, const HtSlot& z, int who) {
                      const u64 at = (z.a & 255) << 28 | z.b >> 36;
                      node(w, pd, d, 0, old->r.p + old->h->at_rec + at, own[who], who);
                  });
        else
            for (size_t i = 0; i < segs.size(); i++) {
                const Shard& s = segs[i]->s;
                nodes(s.tree, s.text.addr(0), s.text.end(), threads,
                      [&](const u8* w, u32 pd, u32 d, const HtSlot& z, int who) {
                          if (((z.a & 255) << 28 | z.b >> 36) >= std::max(opt.rows, s.tree.header->T))
                              node(w, pd, d, i, nullptr, own[who], who);
                      });
                std::string error;
#pragma omp parallel for schedule(dynamic, 64) num_threads(threads)
                for (u64 p = 0; p < (s.listed ? s.listed.h->pages : 0); p++)  // the shorter ones
                    try {
                        Listing::each(s.listed.page(p), [&](const u8* w, u32 pd, u32 d, u64 rows) {
                            const int who = omp_get_thread_num();
                            if (rows >= std::max(opt.rows, s.tree.header->T) && pd < opt.length)
                                node(w, pd, std::min(d, opt.length), i, nullptr, own[who], who);
                        });
                    } catch (const std::exception& e) {
#pragma omp critical
                        error = e.what();
                    }
                if (!error.empty())
                    throw std::runtime_error(error);
            }
        List classes, days;
        if (old)
            Totals::each(
                old->find(""), [&](u32 c, u64 e) { classes.push_back({c, e}); },
                [&](u32 c, u64 e) { days.push_back({c, e}); });
        for (auto& s : segs)
            s->count_all(classes, days);
        put_record(classes, days, root);
    }
};

// Where every string is in one text that holds each only once: a string is at the end or the start of a longer one
// wherever it can be. at: per piece, the place of its string
struct Texts {
    std::vector<u8> data;
    std::vector<u64> at;
};
static Texts pack_texts(const std::vector<Buffers>& own, const std::vector<Piece>& v) {
    static constexpr u64 P = (1ULL << 61) - 1, B = 0x1234567890ABCDEULL;
    const auto mul = [](u64 a, u64 b) {
        const unsigned __int128 x = (unsigned __int128)a * b;
        const u64 y = (u64)(x & P) + (u64)(x >> 61);
        return y >= P ? y - P : y;
    };
    std::vector<u64> pw(HT_MAXD + 1, 1);
    for (size_t i = 1; i < pw.size(); i++)
        pw[i] = mul(pw[i - 1], B);
    std::vector<u64> tail(HT_MAXD + 1);  // of the string at hand: hash of w[k, d)
    const auto tails = [&](const u8* w, u32 d) {
        tail[d] = 0;
        for (u32 k = d; k-- > 0;) {
            tail[k] = mul(tail[k + 1], B) + w[k] + 1;
            tail[k] = tail[k] >= P ? tail[k] - P : tail[k];
        }
    };
    const auto head = [&](u32 m) {  // of w[0, m)
        const u64 x = mul(tail[m], pw[m]);
        return tail[0] >= x ? tail[0] - x : tail[0] + P - x;
    };
    const auto text = [&](u32 i) {
        return own[v[i].who].text.data() + v[i].text;
    };
    std::vector<u32> o(v.size());
    for (u32 i = 0; i < o.size(); i++)
        o[i] = i;
    __gnu_parallel::stable_sort(o.begin(), o.end(), [&](u32 a, u32 b) { return v[a].d > v[b].d; });
    Texts t;
    t.at.assign(v.size(), ~0ULL);
    std::unordered_map<u64, u32> of;
    of.reserve(v.size() * 2);
    for (u32 i : o) {
        tails(text(i), v[i].d);
        of.emplace(tail[0], i);
    }
    const auto place = [&](u64 hash, const u8* w, u32 m, u64 at) {
        const auto x = of.find(hash);
        if (x != of.end() && t.at[x->second] == ~0ULL && v[x->second].d == m && !memcmp(text(x->second), w, m))
            t.at[x->second] = at;
    };
    for (u32 i : o) {
        const u8* w = text(i);
        const u32 d = v[i].d;
        tails(w, d);
        if (t.at[i] == ~0ULL) {
            t.at[i] = t.data.size();
            t.data.insert(t.data.end(), w, w + d);
            for (u32 k = 1; k < d; k++)
                place(tail[k], w + k, d - k, t.at[i] + k);
        }
        if (v[i].pd)
            place(head(v[i].pd), w, v[i].pd, t.at[i]);
    }
    return t;
}

// equal records once. at: per piece, the place of its record
static std::vector<u8> pack_records(const std::vector<Buffers>& own, const std::vector<Piece>& v,
                                    std::vector<u64>& at) {
    std::vector<std::pair<u64, u32>> o(v.size());
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < v.size(); i++) {
        const u8* p = &own[v[i].who].rec[v[i].rec];
        u64 h = v[i].n;
        for (u32 k = 0; k < v[i].n; k += 8) {
            u64 w = 0;
            memcpy(&w, p + k, std::min<u32>(8, v[i].n - k));
            h = ht_mix(h, w);
        }
        o[i] = {h, (u32)i};
    }
    __gnu_parallel::sort(o.begin(), o.end());
    std::vector<u8> out;
    at.resize(v.size());
    for (size_t i = 0; i < o.size(); i++) {
        const Piece& x = v[o[i].second];
        const u8* p = &own[x.who].rec[x.rec];
        if (i && o[i].first == o[i - 1].first) {
            const Piece& y = v[o[i - 1].second];
            if (x.n == y.n && !memcmp(p, &own[y.who].rec[y.rec], x.n)) {
                at[o[i].second] = at[o[i - 1].second];
                continue;
            }
        }
        at[o[i].second] = out.size();
        out.insert(out.end(), p, p + x.n);
    }
    return out;
}

static u64 write_table(const std::string& out, Builder& b, u64& strings, u64& records) {
    std::vector<Piece> v;
    for (auto& x : b.own)
        v.insert(v.end(), x.v.begin(), x.v.end());
    strings = v.size();
    const Texts texts = pack_texts(b.own, v);
    std::vector<u64> at;
    std::vector<u8> rec = pack_records(b.own, v, at);
    TtHeader h{};
    h.root = rec.size();
    rec.insert(rec.end(), b.root.begin(), b.root.end());
    records = rec.size();
    rec.resize(rec.size() + 16);
    if (rec.size() >> 36 || texts.data.size() >> 36)
        throw std::runtime_error("table over 2^36 bytes");

    u64 keys = 0;
    for (auto& x : v)
        keys += x.pd + 1 == fattest(x.pd, x.d) ? 1 : 2;
    HtHeader t;
    t.nslots = std::max<u64>(1024, keys + keys / 3);
    t.nnodes = v.size();
    t.T = b.opt.rows;
    t.maxd = b.opt.length;
    t.any_size = 1;
    std::vector<HtSlot> slots(t.nslots);
    for (size_t i = 0; i < v.size(); i++) {
        const Piece& x = v[i];
        const u8* w = b.own[x.who].text.data() + x.text;
        const u32 f1 = x.pd + 1, f2 = fattest(x.pd, x.d);
        for (int k = 0; k < (f1 == f2 ? 1 : 2); k++) {
            const u64 g = ht_hash(w, k ? f2 : f1);
            u64 y = reduce(g, t.nslots);
            while (slots[y].a)
                y = y + 1 == t.nslots ? 0 : y + 1;
            slots[y] = {(g & ((1ULL << 30) - 1)) << 34 | (u64)x.d << 21 | (u64)x.pd << 8 | at[i] >> 28,
                        (at[i] & ((1ULL << 28) - 1)) << 36 | texts.at[i]};
        }
    }

    std::vector<u64> marks;
    h.tmin = ~0ULL;
    if (b.old) {
        marks.assign(b.old->seg, b.old->seg + b.old->h->nseg);
        h.tmin = b.old->h->tmin;
        h.tmax = b.old->h->tmax;
    }
    for (auto& s : b.segs) {
        marks.push_back(s->mark);
        for (auto& z : s->C->zone.at("time")) {
            h.tmin = std::min(h.tmin, z.first);
            h.tmax = std::max(h.tmax, z.second);
        }
    }
    std::vector<u8> names;
    const auto number = [&](u32 x) {
        names.insert(names.end(), (u8*)&x, (u8*)&x + 4);
    };
    for (auto& f : b.all.names) {
        number((u32)f.size());
        for (auto& x : f) {
            number((u32)x.size());
            names.insert(names.end(), x.begin(), x.end());
        }
    }
    h.magic = TT_MAGIC;
    h.early = b.old ? b.old->h->early : 0;
    for (auto& s : b.segs)
        h.early |= s->early();
    h.rows = b.opt.rows;
    h.nseg = marks.size();
    h.nclass = b.all.list.size();
    h.nextra = b.all.extra.size();
    const auto line = [](u64 x) {
        return (x + 63) / 64 * 64;
    };
    h.at_seg = line(sizeof h);
    h.at_class = line(h.at_seg + marks.size() * 8);
    h.at_names = line(h.at_class + h.nclass * sizeof(CtClass) + h.nextra * 4);
    h.at_tree = line(h.at_names + names.size());
    h.at_text = line(h.at_tree + sizeof t + slots.size() * sizeof(HtSlot));
    h.at_rec = line(h.at_text + texts.data.size());
    h.bytes = h.at_rec + rec.size();
    FILE* f = fopen((out + ".tmp").c_str(), "wb");
    bool ok = f;
    const auto put = [&](u64 at, const void* p, u64 n) {
        ok = ok && !fseeko(f, (off_t)at, SEEK_SET) && fwrite(p, 1, n, f) == n;
    };
    put(0, &h, sizeof h);
    put(h.at_seg, marks.data(), marks.size() * 8);
    put(h.at_class, b.all.list.data(), h.nclass * sizeof(CtClass));
    put(h.at_class + h.nclass * sizeof(CtClass), b.all.extra.data(), h.nextra * 4);
    put(h.at_names, names.data(), names.size());
    put(h.at_tree, &t, sizeof t);
    put(h.at_tree + sizeof t, slots.data(), slots.size() * sizeof(HtSlot));
    put(h.at_text, texts.data.data(), texts.data.size());
    put(h.at_rec, rec.data(), rec.size());
    ok = f && fclose(f) == 0 && ok;
    if (!ok || rename((out + ".tmp").c_str(), out.c_str()))
        throw std::runtime_error("cannot write " + out);
    printf("{\"slot_bytes\": %lu, \"text_bytes\": %lu, \"record_bytes\": %lu, ", slots.size() * sizeof(HtSlot),
           texts.data.size(), rec.size());
    return h.bytes;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: ilogs_totals OUT THREADS [--add OLD] SEGMENT..\n");
        return 1;
    }
    const std::string out = argv[1];
    const int threads = atoi(argv[2]);
    g_disk.wanted = true;
    omp_set_num_threads(threads);
    const double t0 = now();
    try {
        Builder b;
        int i = 3;
        if (!strcmp(argv[i], "--add") && argc > 5) {
            b.old.reset(new Totals());
            b.old->open(argv[4], true);
            i = 5;
            for (int f = 0; f < 5; f++)
                for (auto& x : b.old->names[f])
                    b.all.value(f, x);
            for (u64 c = 0; c < b.old->h->nclass; c++) {
                const CtClass& x = b.old->cl[c];
                std::vector<u32> key(x.code, x.code + 5);
                key.insert(key.end(), b.old->extra + x.from, b.old->extra + x.from + x.n);
                b.all.number(key);
            }
            b.opt.rows = b.old->h->rows;
            b.opt.length = (u32)b.old->tree.header->maxd;
        }
        for (; i < argc; i++) {
            b.segs.emplace_back(new Segment());
            b.segs.back()->open(argv[i]);
            b.segs.back()->classes(b.all);
        }
        const double t1 = now();
        b.run(threads);
        const double t2 = now();
        u64 strings, records;
        const u64 bytes = write_table(out, b, strings, records);
        printf(
            "\"bytes\": %lu, \"strings\": %lu, \"classes\": %zu, \"open_s\": %.1f, \"count_s\": %.1f, \"write_s\": %.1f, \"seconds\": %.1f}\n",
            bytes, strings, b.all.list.size(), t1 - t0, t2 - t1, now() - t2, now() - t0);
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
