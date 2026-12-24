// ilogs_words SHARD THREADS [MIN [ZONES]]: writes words.bin (words.hpp). MIN: words in fewer events are stored as rare
// (64). ZONES, for tests: events from which on a word has a record per zone.
// Options: WD_MEAN (mean length of an event; that of the first segment, so that the scores of all segments can be
// compared)
#include "index/words.hpp"
#include <parallel/algorithm>
using namespace ilogs_search;

// one word (or pair of words) in one event; fac: its part of the score there
struct __attribute__((packed)) Entry {
    u64 h;
    u32 doc;
    u8 fac;
    u8 pair;
    bool operator<(const Entry& o) const { return h != o.h ? h < o.h : doc < o.doc; }
};
// a rare word: its hash and where its list starts in the bucket
struct Rare {
    u64 h, at;
};
// The words whose hashes start with the same bits, as they go to the file: every bucket is made and written by one
// thread.
struct Bucket {
    std::vector<WdWord> w;    // frequent words
    std::vector<u32> ex;      // per frequent word: a short event with it, for its text (bit 31: a pair)
    std::vector<WdBlock> b;   // blocks of the words without zone records
    std::vector<u8> d, l, z;  // lists of frequent words, lists of rare words, zone records
    std::vector<Rare> r;
    std::vector<Entry> one;  // words in one event only
    std::string t;           // texts of the frequent words
    u64 post = 0, all = 0;   // entries stored, entries read
};
// where the parts of a bucket start, counted in all buckets before it
struct At {
    u64 w, t, b, p, l, d, o;
};

// The lists grow in half a million small arrays: keep freed memory instead of returning it page by page (129 s ->
// 28 s on 50 GB). malloc reads these at start, so the program starts itself again.
static void keep_freed_memory(char** argv) {
    if (getenv("MALLOC_ARENA_MAX"))
        return;
    setenv("MALLOC_ARENA_MAX", "512", 1);
    setenv("MALLOC_MMAP_THRESHOLD_", "17179869184", 1);
    setenv("MALLOC_TRIM_THRESHOLD_", "17179869184", 1);
    setenv("MALLOC_TOP_PAD_", "67108864", 1);
    execv("/proc/self/exe", argv);
}

struct WordsBuilder {
    const Shard& s;
    const int T;
    const u32 MIN;  // a word in fewer events is rare
    const u64 N, nz, tsize;
    const u64 zf;  // a word in at least so many events has a record per zone
    const double mean;
    int lb = 4;  // buckets by the high lb bits of the hash
    int B;
    std::vector<std::vector<std::vector<Entry>>> part;  // per thread, per bucket: what the thread read
    std::vector<Bucket> out;
    WdHeader h;
    std::vector<At> at;
    std::vector<u32> wf, of;  // first frequent word, first word in one event, per start of the hash
    std::vector<u64> rf;      // first rare list per start of the hash
    u64 post = 0, all = 0, end = 0;

    WordsBuilder(const Shard& s, int argc, char** argv)
        : s(s), T(atoi(argv[2])), MIN(argc > 3 ? std::max(2, std::min(256, atoi(argv[3]))) : 64), N(s.h.ndocs),
          nz(Words::zones(N)), tsize(Words::top_bytes(nz)), zf(argc > 4 ? atoll(argv[4]) : nz),
          mean(getenv("WD_MEAN") && atof(getenv("WD_MEAN")) > 0 ? atof(getenv("WD_MEAN")) : (double)s.h.n / N) {
        while (lb < 12 && (2048ULL << lb) < N)
            lb++;
        B = 1 << lb;
    }

    // every event is cut into words and pairs; one entry per different word of an event
    void read_events() {
        part.assign(T, std::vector<std::vector<Entry>>(B));
        std::atomic<u64> nx{0};
#pragma omp parallel num_threads(T)
        {
            auto& me = part[omp_get_thread_num()];
            std::string own;
            std::vector<u64> v, v2;
            u8 low[64];
            for (u64 g; (g = nx.fetch_add(4096)) < N;)
                for (u64 d = g; d < std::min(N, g + 4096); d++) {
                    const u64 a = s.doc_start[d] + 1, e = d + 1 < N ? s.doc_start[d + 1] : s.h.n - 1;
                    own.clear();
                    s.text.copy(a, e - a, own);
                    const u8* p = (const u8*)own.data();
                    v.clear();
                    v2.clear();
                    const std::function<void(u64, u32)> word = [&](u64 o, u32 n) {
                        for (u32 i = 0; i < n; i++)
                            low[i] = p[o + i] >= 'A' && p[o + i] <= 'Z' ? p[o + i] | 32 : p[o + i];
                        v.push_back(whash(low, n));
                    };
                    const std::function<void(u64, u32)> pair = [&](u64 o, u32 n) {
                        v2.push_back(whash(p + o, n));
                    };
                    each_word_pair(p, e - a, word, pair);
                    for (auto* z : {&v, &v2}) {
                        std::sort(z->begin(), z->end());
                        for (size_t i = 0; i < z->size();) {
                            size_t j = i;
                            while (j < z->size() && (*z)[j] == (*z)[i])
                                j++;
                            me[(*z)[i] >> (64 - lb)].push_back(
                                {(*z)[i], (u32)d, wfactor(j - i, e - a, mean), z == &v2});
                            i = j;
                        }
                    }
                }
        }
    }

    // the shortest of the first 32 events of a word: its text is read from there
    u32 short_event(const std::vector<Entry>& v, size_t i, size_t j) const {
        u32 e = v[i].doc;
        u64 len = ~0ULL;
        for (size_t x = i; x < std::min(j, i + 32); x++) {
            const u64 d = v[x].doc, n = (d + 1 < N ? s.doc_start[d + 1] : s.h.n) - s.doc_start[d];
            if (n < len) {
                len = n;
                e = (u32)d;
            }
        }
        return e;
    }

    // a very frequent word v[i, j): per zone its largest factor and where its events start, then the events by zone
    void put_zones(Bucket& o, const std::vector<Entry>& v, size_t i, size_t j) const {
        const size_t top = o.z.size(), d0 = o.d.size();
        o.z.resize(top + tsize, 0);
        u32 doc[WZ];
        u8 fac[WZ];
        for (size_t a = i; a < j;) {
            const u64 z = v[a].doc / WZ;
            u32 m = 0;
            u8 f = 0;
            for (; a < j && v[a].doc / WZ == z; a++, m++) {
                doc[m] = v[a].doc;
                f = std::max(f, fac[m] = v[a].fac);
            }
            if (o.d.size() - d0 > ~0u) {
                fprintf(stderr, "a word too large\n");
                exit(1);
            }
            o.z[top + z] = f;
            const u32 at = (u32)(o.d.size() - d0);
            memcpy(&o.z[top + (nz + 63) / 64 * 64 + 4 * z], &at, 4);
            Words::write_zone(o.d, doc, fac, m, z * WZ);
        }
    }

    // a frequent word v[i, j) in blocks of WBLK events: the gaps between events with the bits of the largest gap,
    // then a factor per event
    void put_blocks(Bucket& o, const std::vector<Entry>& v, size_t i, size_t j) const {
        for (size_t a = i; a < j; a += WBLK) {
            const u32 n = (u32)std::min<size_t>(WBLK, j - a);
            u32 m = 0, f = 0;
            for (u32 x = 1; x < n; x++)
                m = std::max(m, v[a + x].doc - v[a + x - 1].doc - 1);
            for (u32 x = 0; x < n; x++)
                f = std::max<u32>(f, v[a + x].fac);
            const u32 z = m ? 32 - __builtin_clz(m) : 0;
            WdBlock b{};  // the 8 bits that no field uses are written too
            b.first = v[a].doc;
            b.last = v[a + n - 1].doc;
            b.at = o.d.size();
            b.bits = z;
            b.most = f;
            o.b.push_back(b);
            const size_t at = o.d.size(), nb = ((u64)(n - 1) * z + 7) / 8;
            o.d.resize(at + nb + n + 8, 0);
            for (u32 x = 1; x < n; x++) {
                const u64 bit = (u64)(x - 1) * z;
                u64 y;
                memcpy(&y, &o.d[at + (bit >> 3)], 8);
                y |= (u64)(v[a + x].doc - v[a + x - 1].doc - 1) << (bit & 7);
                memcpy(&o.d[at + (bit >> 3)], &y, 8);
            }
            std::fill(o.d.begin() + at + nb, o.d.end(), 0);
            for (u32 x = 0; x < n; x++)
                o.d[at + nb + x] = v[a + x].fac;
            o.d.resize(at + nb + n);
        }
    }

    // bucket k: its entries of all threads sorted by word, then every word by its number of events: in one event,
    // rare, in blocks, or in zones. Pairs in very many events are dropped.
    void fill_bucket(int k) {
        std::vector<Entry> v;
        {
            size_t n = 0;
            for (auto& p : part)
                n += p[k].size();
            v.reserve(n);
            for (auto& p : part) {
                v.insert(v.end(), p[k].begin(), p[k].end());
                std::vector<Entry>().swap(p[k]);
            }
        }
        std::sort(v.begin(), v.end());
        Bucket& o = out[k];
        o.all = v.size();
        for (size_t i = 0, j; i < v.size(); i = j) {
            j = i;
            while (j < v.size() && v[j].h == v[i].h)
                j++;
            const size_t n = j - i;
            if (n < 2)
                o.one.push_back(v[i]);
            if (n < 2 || (v[i].pair && n >= MAXP))
                continue;
            o.post += n;
            if (n < MIN) {
                o.r.push_back({v[i].h, o.l.size()});
                Words::write_rare(
                    o.l, v[i].h, n, [&](size_t x) { return v[i + x].doc; }, [&](size_t x) { return v[i + x].fac; });
                continue;
            }
            o.w.push_back(
                {v[i].h, n >= zf ? o.d.size() : o.b.size(), (u32)n, 0, n >= zf ? (u32)(o.z.size() / tsize + 1) : 0, 0});
            o.ex.push_back(short_event(v, i, j) | (v[i].pair ? 1u << 31 : 0));
            if (n >= zf)
                put_zones(o, v, i, j);
            else
                put_blocks(o, v, i, j);
        }
    }

    // the text of each frequent word of a bucket, from one of its events
    void read_texts(Bucket& o) const {
        std::string own, x;
        for (size_t i = 0; i < o.w.size(); i++) {
            const bool two = o.ex[i] >> 31;
            const u64 d = o.ex[i] & 0x7FFFFFFF, a = s.doc_start[d] + 1, e = d + 1 < N ? s.doc_start[d + 1] : s.h.n - 1;
            own.clear();
            x.clear();
            s.text.copy(a, e - a, own);
            std::string y;  // cut into words before the letters are made lower case: \\N is no escape
            const std::function<void(u64, u32)> f = [&](u64 at, u32 n) {
                if (!x.empty())
                    return;
                y.assign(own, at, n);
                if (!two)
                    for (char& c : y)
                        if (c >= 'A' && c <= 'Z')
                            c |= 32;
                if (whash((const u8*)y.data(), n) == o.w[i].h)
                    x = y;
            };
            const std::function<void(u64, u32)> no = [](u64, u32) {
            };
            if (two)
                each_word_pair((const u8*)own.data(), own.size(), no, f);
            else
                each_word((const u8*)own.data(), own.size(), f);
            if (x.empty()) {
                fprintf(stderr, "a word without its text\n");
                exit(1);
            }
            o.w[i].text = (u32)o.t.size();
            o.t += (char)x.size();
            o.t += x;
        }
    }

    // the sizes of all parts and where each bucket starts in them; then, per start of a hash, the first frequent word,
    // rare list and word in one event with it (the buckets are in the order of the hashes)
    void lay_out() {
        h.mean = mean;
        h.min = MIN;
        h.ndocs = N;
        at.resize(B + 1);
        for (int k = 0; k <= B; k++) {
            at[k] = {h.nwords, h.texts, h.nblocks, h.ntops, h.lists, h.data, h.nones};
            if (k == B)
                break;
            Bucket& o = out[k];
            h.ntops += o.z.size() / tsize;
            h.nwords += o.w.size();
            h.texts += o.t.size();
            h.nblocks += o.b.size();
            h.lists += o.l.size();
            h.data += o.d.size();
            h.nrare += o.r.size();
            h.nones += o.one.size();
            post += o.post;
            all += o.all;
        }
        const auto bits = [](u64 n, u64 per) {
            u64 b = 1;
            while (b < 32 && (per << b) < n)
                b++;
            return b;
        };
        h.wbits = bits(h.nwords, 4);
        h.rbits = bits(h.nrare, 6);
        h.obits = bits(h.nones, 12);
        wf.assign((1ULL << h.wbits) + 1, 0);
        of.assign((1ULL << h.obits) + 1, 0);
        rf.assign((1ULL << h.rbits) + 1, 0);
        for (auto& o : out)
            for (auto& x : o.w)
                wf[(x.h >> (64 - h.wbits)) + 1]++;
        for (size_t i = 1; i < wf.size(); i++)
            wf[i] += wf[i - 1];
        u64 g = 0;
        for (int k = 0; k < B; k++)
            for (auto& x : out[k].r) {
                const u64 y = x.h >> (64 - h.rbits);
                while (g <= y)
                    rf[g++] = at[k].l + x.at;
            }
        while (g < rf.size())
            rf[g++] = h.lists;
        g = 0;
        for (int k = 0; k < B; k++)
            for (size_t i = 0; i < out[k].one.size(); i++) {
                const u64 y = out[k].one[i].h >> (64 - h.obits);
                while (g <= y)
                    of[g++] = (u32)(at[k].o + i);
            }
        while (g < of.size())
            of[g++] = (u32)h.nones;
    }

    // words.bin: every bucket has its place in each part of the file, so the buckets are written at the same time;
    // what a bucket counted from its own start now counts from the start of the part
    bool write(const std::string& fn) {
        const int fd = ::open((fn + ".tmp").c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
        std::atomic<bool> ok{fd >= 0};
        const auto put = [&](const void* p, u64 n, u64 to) {
            const u8* x = (const u8*)p;
            while (n && ok) {
                const ssize_t c = pwrite(fd, x, std::min<u64>(n, 1 << 30), to);
                if (c <= 0) {
                    ok = false;
                    break;
                }
                x += c;
                to += c;
                n -= c;
            }
        };
        end = sizeof(WdHeader);
        const auto place = [&](u64 n) {
            const u64 a = end;
            end += (n + 63) / 64 * 64;
            return a;
        };
        const u64 aw = place(h.nwords * sizeof(WdWord)), af = place(wf.size() * 4), ax = place(h.texts),
                  ab = place(h.nblocks * sizeof(WdBlock)), ap = place(h.ntops * tsize), ar = place(rf.size() * 8),
                  al = place(h.lists + 8), aof = place(of.size() * 4), ao = place(h.nones * sizeof(WdOne)),
                  ad = place(h.data + 64);
        ok = ok && !ftruncate(fd, end);
        put(&h, sizeof h, 0);
        put(wf.data(), wf.size() * 4, af);
        put(rf.data(), rf.size() * 8, ar);
        put(of.data(), of.size() * 4, aof);
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
        for (int k = 0; k < B; k++) {
            Bucket& o = out[k];
            const At& a = at[k];
            put(o.t.data(), o.t.size(), ax + a.t);
            for (auto& x : o.r) {
                const u64 f = (x.h << h.rbits) >> 24;
                memcpy(&o.l[x.at], &f, 5);
            }
            put(o.l.data(), o.l.size(), al + a.l);
            {
                std::vector<WdOne> x;
                x.reserve(o.one.size());
                for (auto& y : o.one)
                    x.push_back({(u8)((y.h << h.obits) >> 56), y.doc});
                put(x.data(), x.size() * sizeof(WdOne), ao + a.o * sizeof(WdOne));
            }
            put(o.d.data(), o.d.size(), ad + a.d);
            o.d.resize(o.d.size() + 64);
            put(o.z.data(), o.z.size(), ap + a.p * tsize);
            for (auto& b : o.b)
                b.at += a.d;
            put(o.b.data(), o.b.size() * sizeof(WdBlock), ab + a.b * sizeof(WdBlock));
            for (auto& x : o.w) {
                if (x.top)
                    x.top += (u32)a.p;
                x.block += x.top ? a.d : a.b;
                x.text += (u32)a.t;
            }
            put(o.w.data(), o.w.size() * sizeof(WdWord), aw + a.w * sizeof(WdWord));
        }
        if (fd < 0 || ::close(fd) || !ok)
            return false;
        rename((fn + ".tmp").c_str(), fn.c_str());
        return true;
    }
};

int main(int argc, char** argv) {
    if (argc < 3)
        return 1;
    keep_freed_memory(argv);
    const std::string dir = argv[1];
    omp_set_num_threads(atoi(argv[2]));
    const double t0 = now();
    Shard s;
    s.open(dir, false);
    WordsBuilder b(s, argc, argv);
    b.read_events();
    const double t1 = now();
    b.out.resize(b.B);
#pragma omp parallel for schedule(dynamic, 1) num_threads(b.T)
    for (int k = 0; k < b.B; k++)
        b.fill_bucket(k);
    const double t2 = now();
#pragma omp parallel for schedule(dynamic, 1) num_threads(b.T)
    for (int k = 0; k < b.B; k++)
        b.read_texts(b.out[k]);
    const double t3 = now();
    b.lay_out();
    if (!b.write(dir + "/words.bin")) {
        fprintf(stderr, "write failed\n");
        return 1;
    }
    const WdHeader& h = b.h;
    const auto U = [](u64 x) {
        return (unsigned long long)x;
    };
    printf(
        "{\"words\": %llu, \"rare\": %llu, \"in_one\": %llu, \"events_of_words\": %llu, \"events_of_all_words\": %llu, \"bytes\": %llu, \"bytes_blocks\": %llu, \"bytes_rare\": %llu, \"bytes_data\": %llu, \"bytes_zones\": %llu, \"read_s\": %.1f, \"lists_s\": %.1f, \"texts_s\": %.1f, \"seconds\": %.1f}\n",
        U(h.nwords), U(h.nrare), U(h.nones), U(b.post), U(b.all), U(b.end), U(h.nblocks * sizeof(WdBlock)), U(h.lists),
        U(h.data), U(h.ntops * b.tsize), t1 - t0, t2 - t1, t3 - t2, now() - t0);
}
