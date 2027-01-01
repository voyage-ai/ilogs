// The fields of the events (cols.bin, fields.py): one Col per field, Cols for a segment with what is derived from
// the fields when it is opened.
#pragma once
#include "core/switches.hpp"
#include <utility>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <parallel/algorithm>
#include "core/crew.hpp"
#include "index/names.hpp"
#include "index/column_file.hpp"
#include "index/near.hpp"
#include "index/shelf.hpp"
#include "index/strings.hpp"
#include "index/swarm.hpp"
#include "index/typos.hpp"

namespace ilogs_search {

struct Col {
    std::string type;
    const u8* p = nullptr;
    Names values;
    Array<u64> count;
    int w = 0;
    Nested<u64> bm;
    Nested<u32> ls;  // the events of every value (fields with names, without sessions): a bitmap, or
                     // a list for values of less than 1/256 of the events in fields with many
    mutable std::shared_ptr<void>
        names;      // of the values, as objects of Python (py.cpp), made for the first query that counts per value
    u32 peaks = 0;  // where peaks.bin has this field (index/peaks.hpp), 0: nowhere
    std::vector<NearCol> near;  // of a value: the newest event in every 1024 rows of the text index (near.hpp), or null
    u32 at(u64 d) const { return w == 1 ? p[d] : w == 2 ? ((const uint16_t*)p)[d] : ((const uint32_t*)p)[d]; }
};
struct Best;
struct Counts;
struct Runs;
struct SessionFiles;
struct Peaks;
// The events of every session of a segment, for logs in which many agents write at the same time and the events of a
// session are far apart. Made when it is first asked for, 4 bytes per event
struct SessionEvents {
    std::vector<u32> start, events;  // those of session number k: events[start[k] .. start[k + 1]), ascending
    SessionEvents(const Col& s, u64 n) : start(s.values.size() + 1, 0), events(n) {
        const size_t values = s.values.size();
        const int pieces = (int)std::max<u64>(1, std::min<u64>(8, n / (4 * values + 100000)));
        std::vector<std::vector<u32>> at(pieces);
        const auto from = [&](int p) {
            return n * p / pieces;
        };
#pragma omp parallel for schedule(static, 1) num_threads(pieces)
        for (int p = 0; p < pieces; p++) {
            at[p].assign(values, 0);
            for (u64 d = from(p); d < from(p + 1); d++)
                at[p][s.at(d)]++;
        }
        u32 sum = 0;
        for (size_t k = 0; k < values; k++) {
            start[k] = sum;
            for (auto& x : at)
                sum += std::exchange(x[k], sum);
        }
        start[values] = sum;
#pragma omp parallel for schedule(static, 1) num_threads(pieces)
        for (int p = 0; p < pieces; p++)
            for (u64 d = from(p); d < from(p + 1); d++)
                events[at[p][s.at(d)]++] = (u32)d;
    }
};
struct Cols {
    // another number for every segment that this process opens: what was read from one is known again by it
    const u64 serial = [] {
        static std::atomic<u64> last{0};
        return ++last;
    }();
    std::vector<std::string> scored;       /* fields of scores.bin */
    Region r, r2, r3, names, swarm_names;  // the last two: the names of the values
    Shelf shelf;                           // not open: make() and Runs::open make what it would hold
    std::vector<std::shared_ptr<SwarmColumn>> swarm;
    const NearHeader* nh = nullptr;
    std::map<std::string, Col> c;
    u64 n = 0;
    Array<u32> tiny;                 // of open.bin, for python/index.hpp
    Array<std::pair<u32, u32>> ses;  // first and last + 1 document of every session number
    // whether events of other sessions lie between those of a session
    bool sessions_mixed() const {
        std::call_once(mixed_once, [&] {
            const auto x = c.find("session");
            for (size_t k = 1; x != c.end() && !mixed && k < ses.size(); k++)
                mixed = ses[k].first < ses[k].second && ses[k].second - ses[k].first != x->second.count[k];
        });
        return mixed;
    }
    const SessionEvents& session_events() const {
        std::call_once(events_once, [&] { events = std::make_unique<SessionEvents>(c.at("session"), n); });
        return *events;
    }
    mutable std::once_flag mixed_once, events_once;
    mutable bool mixed = false;
    mutable std::unique_ptr<const SessionEvents> events;
    std::map<u32, std::vector<u32>> extra;  // tool code -> events that call it after another one
    static constexpr u64 Z = 4096;
    std::map<std::string, Array<std::pair<u64, u64>>> zone;
    std::map<std::string, Array<u32>> some,
        by;  // some: values of a number field at 65536 places, sorted; by: the events in the order of their values
             // (then of their numbers)
    double share(const std::string& f, u64 lo, u64 hi) const {
        const auto i = some.find(f);
        if (i == some.end() || i->second.empty())
            return 1;
        const auto& v = i->second;
        if (lo > hi)
            return 0.5 / v.size();
        const auto a = std::lower_bound(v.begin(), v.end(), lo), b = std::upper_bound(a, v.end(), hi);
        return std::max(0.5, (double)(b - a)) / v.size();
    }
    // per 4096 documents: which codes occur (code mod 64), or least and greatest number
    std::shared_ptr<Best> tops;
    std::shared_ptr<Peaks> peaks;
    std::shared_ptr<Counts> counts;
    std::shared_ptr<Runs> runs;
    std::shared_ptr<Typos> typos;
    std::shared_ptr<SessionFiles> session_files;
    std::map<std::string, Array<u32>>
        best;  // the most() events with the highest score of each classifier, newest first among equals
    // (of few and long events, a sixteenth: most of them, for every classifier, were more than the text)
    u64 most() const { return std::min(std::max<u64>(65536, n / 512), std::max<u64>(1024, n / 16)); }
    void find_best(const std::string& dir) {
        std::vector<std::pair<const Col*, Array<u32>*>> v;
        for (auto& [nm, k] : c)
            if (k.w == 1 && k.values.empty())
                v.push_back({&k, &best[nm]});
        // as many as best.bin has lists of, if it is there: the rule may have been another one (its second number:
        // the events of all classifiers, see GrHeader)
        u64 BEST = most(), head[2] = {};
        std::ifstream lists(dir + "/best.bin", std::ios::binary);
        if (!v.empty() && lists.read((char*)head, sizeof head) && head[1])
            BEST = head[1] / v.size();
#pragma omp parallel for schedule(dynamic, 1) num_threads(16)
        for (size_t i = 0; i < v.size(); i++) {
            const u8* p = v[i].first->p;
            u64 h[256] = {};
            for (u64 d = 0; d < n; d++)
                h[p[d]]++;
            u64 at[256], t = 0;
            int lo = 256;
            while (lo > 0 && t < BEST) {
                lo--;
                at[lo] = t;
                t += h[lo];
            }
            std::vector<u32> o;
            o.resize(std::min(t, BEST));
            for (u64 d = n; d-- > 0;)
                if (p[d] >= lo && at[p[d]] < o.size())
                    o[at[p[d]]++] = (u32)d;
            *v[i].second = std::move(o);
        }
    }
    void open(const std::string& dir, bool ram, u64 ndocs, bool columns_only = false) {
        read(dir, ram, ndocs, columns_only);
        if (shelf)
            return;
        const double t = now();
        find_best(dir);
        if (getenv("ILOGS_OPEN_TIMES"))
            fprintf(stderr, "  fields best: %.3f s\n", now() - t);
    }
    // the names of nv values from place `a` of the file on; with open.bin made() says where each starts
    u64 name_values(Col& k, const Region& file, u64 a, u64 nv) const {
        if (!shelf)
            return k.values.read(file.p, file.n, a, nv);
        k.values.p = file.p;
        return 0;
    }
    // columns run, agent, .. (swarm.hpp), absent if the logs name none
    void read_swarm(const std::string& dir, bool ram, u64 ndocs) {
        std::ifstream f(dir + "/swarm.txt");
        if (!f)
            return;
        swarm_names.open_whole(dir + "/swarm.vals", ram);
        Region file;  // needed only while the columns are made
        if (!shelf)
            file.open_whole(dir + "/swarm.bin", false);
        std::string name, type;
        u64 off, cnt, nv, to = 0;
        while (f >> name >> type >> off >> cnt >> nv) {
            Col k;
            k.type = "uint" + type.substr(std::min<size_t>(6, type.size()));  // as if it came from cols.bin
            k.w = type == "blocks8" ? 1 : type == "blocks16" ? 2 : type == "blocks32" ? 4 : 0;
            if (cnt != ndocs || !k.w || (!shelf && off > file.n))
                throw std::runtime_error("swarm.bin does not belong to the index " + dir);
            if (shelf) {
                Array<u8> all;
                shelf.take(all);
                swarm.push_back(std::make_shared<SwarmColumn>(all.p));
            } else
                swarm.push_back(std::make_shared<SwarmColumn>(file.p + off, file.p + file.n, ndocs, k.w));
            k.p = swarm.back()->p;
            to = name_values(k, swarm_names, to, nv);
            c.emplace(name, std::move(k));
        }
    }
    void read(const std::string& dir, bool ram, u64 ndocs, bool columns_only = false) {
        double took_t = now();
#define ILOGS_TOOK(what)                                                                                               \
    if (getenv("ILOGS_OPEN_TIMES"))                                                                                    \
        fprintf(stderr, "  fields %s: %.3f s\n", what, now() - took_t);                                                \
    took_t = now();
        shelf.open(dir, ram, Shelf::FIELDS, files(dir));
        {
            std::ifstream f(dir + "/scores.txt");
            std::string nm, ty;
            u64 off, cnt, nv;
            if (f)
                ColumnFile::read(dir + "/scores", r2, ram);  // classifier scores (scores.py)
            if (!shelf)
                hint_pages(r2.p, r2.n);  // read whole when an index is opened without open.bin
            while (f >> nm >> ty >> off >> cnt >> nv) {
                if (cnt != ndocs)
                    throw std::runtime_error("scores.bin does not belong to the index " + dir);
                Col k;
                k.type = ty;
                k.p = r2.p + off;
                k.w = 1;
                c.emplace(nm, std::move(k));
                scored.push_back(nm);
                n = ndocs;
            }
        }
        std::ifstream f(dir + "/cols.txt");
        if (!f && !n)
            return;  // name type offset n nvalues
        if (f)
            ColumnFile::read(dir + "/cols", r, ram);
        if (!shelf)
            hint_pages(r.p, r.n);
        n = ndocs;
        if (f)
            names.open_whole(dir + "/cols.vals", ram);
        std::string name, type;
        u64 off, cnt, nv, to = 0;
        const u32 *xt = nullptr, *xo = nullptr, *xd = nullptr;
        u64 nx = 0;
        while (f >> name >> type >> off >> cnt >> nv) {
            Col k;
            k.type = type;
            k.p = r.p + off;
            k.w = type == "uint8" ? 1 : type == "uint16" ? 2 : 4;
            to = name_values(k, names, to, nv);
            if (name == "extra_tool") {
                xt = (const u32*)k.p;
                nx = cnt;
                continue;
            }
            if (name == "extra_off") {
                xo = (const u32*)k.p;
                continue;
            }
            if (name == "extra_doc") {
                xd = (const u32*)k.p;
                continue;
            }
            if (cnt != ndocs)
                throw std::runtime_error("cols.bin does not belong to the index " + dir);
            c.emplace(name, std::move(k));
        }
        ILOGS_TOOK("values");
        read_swarm(dir, ram, ndocs);
        for (u64 i = 0; i < nx; i++)
            extra[xt[i]] = std::vector<u32>(xd + xo[i], xd + xo[i + 1]);
        ILOGS_TOOK("swarm");
        // The route and best-list builders need the columns and extra tool
        // values but none of the query-time sort orders, bitmaps or zone bounds.
        // Existing shelves carry value names and ranked events as well.
        if (shelf)
            made(shelf);
        else if (columns_only)
            return;
        else
            make();
        if (!columns_only)
            read_near(dir, ram);
    }
    // the files that open.bin has the arrays of
    static std::vector<const char*> files(const std::string& dir) {
        return {"/hdr.bin",
                "/doff.bin",
                "/cols.txt",
                "/cols.vals",
                ColumnFile::packed(dir + "/cols") ? "/cols.zcol" : "/cols.bin",
                "/swarm.txt",
                "/swarm.bin",
                "/swarm.vals",
                "/scores.txt",
                ColumnFile::packed(dir + "/scores") ? "/scores.zcol" : "/scores.bin"};
    }
    // reads from open.bin (index/shelf.hpp) or writes to it what make() and find_best() make
    template <class S> void made(S& s) {
        for (auto& [nm, k] : c) {
            k.values.take(s);
            s.take(k.count);
            s.take(zone[nm]);
            if (k.values.empty()) {
                if (k.w == 4) {
                    s.take(some[nm]);
                    s.take(by[nm]);
                } else if (k.w == 1)
                    s.take(best[nm]);
            } else if (k.values.size() <= 65536) {
                s.take(k.bm);
                s.take(k.ls);
            }
        }
        s.take(ses);
    }
    void make() {
        double took_t = now();
        std::map<std::string, std::vector<std::pair<u64, u64>>> zone;
        std::map<Col*, std::vector<std::vector<u64>>> bitmaps;
        std::map<Col*, std::vector<std::vector<u32>>> lists;
        for (auto& [nm, k] : c) {
            auto& z = zone[nm];
            z.assign((n + Z - 1) / Z, {0, 0});
            const bool num = k.values.empty();
            std::vector<u64> count(k.values.size(), 0);
#pragma omp parallel num_threads(16)
            {
                std::vector<u64> cnt(count.size());
#pragma omp for schedule(static)
                for (u64 b = 0; b < z.size(); b++) {
                    u64 m = 0, lo = ~0ULL, hi = 0;
                    for (u64 d = b * Z; d < std::min(n, (b + 1) * Z); d++) {
                        const u32 x = k.at(d);
                        if (num) {
                            lo = std::min<u64>(lo, x);
                            hi = std::max<u64>(hi, x);
                        } else {
                            m |= 1ULL << (x & 63);
                            cnt[x]++;
                        }
                    }
                    z[b] = num ? std::make_pair(lo, hi) : std::make_pair(m, (u64)0);
                }
#pragma omp critical
                for (size_t i = 0; i < cnt.size(); i++)
                    count[i] += cnt[i];
            }
            k.count = std::move(count);
            if (num && k.w == 4) {
                std::vector<u32> v;
                for (u64 d = 0; d < n; d += n / 65536 + 1)
                    v.push_back(k.at(d));
                std::sort(v.begin(), v.end());
                some[nm] = std::move(v);
                std::vector<u64> o(n);
                std::vector<u32> w(n);
#pragma omp parallel for schedule(static) num_threads(16)
                for (u64 d = 0; d < n; d++)
                    o[d] = (u64)k.at(d) << 32 | d;
                if (!std::is_sorted(o.begin(), o.end()))
                    __gnu_parallel::sort(o.begin(), o.end(), __gnu_parallel::default_parallel_tag(16));
#pragma omp parallel for schedule(static) num_threads(16)
                for (u64 d = 0; d < n; d++)
                    w[d] = (u32)o[d];
                by[nm] = std::move(w);
            }
        }
        ILOGS_TOOK("zones");
        std::vector<std::pair<Col*, u32>> todo;
        for (auto& [nm, k] : c)
            if (!k.values.empty() && k.values.size() <= 65536) {
                auto& bm = bitmaps[&k];
                auto& ls = lists[&k];
                bm.resize(k.values.size());
                ls.resize(k.values.size());
                for (u32 i = 0; i < k.values.size(); i++)
                    if (k.count[i] >= n / 256 + 1 || k.values.size() <= 32)
                        bm[i].assign(n / 64 + 2, 0);
                    else
                        ls[i].reserve(k.count[i]);
                todo.push_back({&k, 0});
            }
        ILOGS_TOOK("alloc");
        // The events of every value: a bitmap for the frequent values, a list for the others. The events are cut
        // into PIECES stretches that threads take; a first pass counts where the events of each stretch go in the
        // lists, so that a second one can write them in parallel and in ascending order.
        constexpr int PIECES = 16;
        const u64 per_piece = ((n + PIECES - 1) / PIECES + 65535) / 65536 * 65536;  // whole words of the bitmaps
        for (auto& [k, _] : todo) {
            const Col& x = *k;
            auto& bm = bitmaps[k];
            auto& ls = lists[k];
            const size_t values = x.values.size();
            std::vector<std::vector<u64>> start(PIECES, std::vector<u64>(values, 0));
#pragma omp parallel for schedule(static, 1) num_threads(PIECES)
            for (int piece = 0; piece < PIECES; piece++) {
                for (u64 d = piece * per_piece; d < std::min(n, (piece + 1) * per_piece); d++) {
                    const u32 y = x.at(d);
                    if (bm[y].empty())
                        start[piece][y]++;
                }
            }
            for (size_t y = 0; y < values; y++) {
                u64 at = 0;
                for (int piece = 0; piece < PIECES; piece++) {
                    const u64 here = start[piece][y];
                    start[piece][y] = at;
                    at += here;
                }
                if (bm[y].empty())
                    ls[y].resize(at);
            }
#pragma omp parallel for schedule(static, 1) num_threads(PIECES)
            for (int piece = 0; piece < PIECES; piece++) {
                for (u64 d = piece * per_piece; d < std::min(n, (piece + 1) * per_piece); d++) {
                    const u32 y = x.at(d);
                    if (!bm[y].empty())
                        bm[y][d >> 6] |= 1ULL << (d & 63);
                    else
                        ls[y][start[piece][y]++] = (u32)d;
                }
            }
        }
        ILOGS_TOOK("bits");
        if (c.count("session")) {
            const Col& s = c.at("session");
            const size_t values = s.values.size();
            std::vector<std::vector<std::pair<u32, u32>>> part(PIECES);
#pragma omp parallel for schedule(static, 1) num_threads(PIECES)
            for (int piece = 0; piece < PIECES; piece++) {
                part[piece].assign(values, {~0u, 0});
                for (u64 d = piece * per_piece; d < std::min(n, (piece + 1) * per_piece); d++) {
                    auto& x = part[piece][s.at(d)];
                    x.first = std::min(x.first, (u32)d);
                    x.second = (u32)d + 1;
                }
            }
            std::vector<std::pair<u32, u32>> ses(values, {~0u, 0});
            for (int piece = 0; piece < PIECES; piece++) {
                for (size_t y = 0; y < values; y++) {
                    ses[y].first = std::min(ses[y].first, part[piece][y].first);
                    ses[y].second = std::max(ses[y].second, part[piece][y].second);
                }
            }
            this->ses = std::move(ses);
        }
        ILOGS_TOOK("ses");
        for (auto& [t, l] : extra) {
            Col& x = c.at("tool");
            if (!bitmaps.count(&x))
                break;
            if (auto& bm = bitmaps[&x][t]; !bm.empty())
                for (u32 d : l)
                    bm[d >> 6] |= 1ULL << (d & 63);
            else {
                auto& y = lists[&x][t];
                y.insert(y.end(), l.begin(), l.end());
                std::sort(y.begin(), y.end());
                y.erase(std::unique(y.begin(), y.end()), y.end());
            }
        }
        for (auto& [t, l] : extra)
            for (u32 d : l)
                zone["tool"][d / Z].first |= 1ULL << (t & 63);
        for (auto& [nm, z] : zone)
            this->zone[nm] = std::move(z);
        for (auto& [k, v] : bitmaps) {
            k->bm = v;
            v = {};
        }
        for (auto& [k, v] : lists)
            k->ls = v;
    }
    void read_near(const std::string& dir, bool ram) {
        if (std::ifstream(dir + "/near.bin").good() && !switches().no_near) {
            r3.open_file(dir + "/near.bin", ram);
            nh = (const NearHeader*)r3.p;
            if (r3.n < sizeof(NearHeader) || nh->magic != NearHeader::MAGIC || nh->ndocs != n ||
                r3.n < Near::at_tops(*nh) || r3.n != Near::bytes(*nh, Near::starts(*nh)[nh->m])) {
                nh = nullptr;
                return;
            }
            const NearValue* v = (const NearValue*)(nh + 1);
            for (u64 i = 0; i < nh->m; i++) {
                const auto x = c.find(v[i].field);
                if (x == c.end())
                    continue;
                Col& k = x->second;
                if (v[i].code >= k.bm.size() || k.bm[v[i].code].empty() ||
                    (!shelf && Near::hash(k.bm[v[i].code], n) != v[i].hash))
                    continue;
                k.near.resize(k.bm.size());
                k.near[v[i].code] = Near::col(*nh, i);
            }
        }
    }
};

}  // namespace ilogs_search
