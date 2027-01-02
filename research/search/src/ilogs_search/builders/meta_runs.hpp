// Makes meta.run (index/meta.hpp) and the records that go to meta.zst
struct RunMaker {
    // The numbers that count on in a run, each by its place in the line without the digits of those before it
    std::vector<u32> on;
    std::vector<u32> places;      // the same in its first line, with those digits
    const char* begin = nullptr;  // its first line
    u64 bytes = 0;
    bool set = false;  // a second event has said which numbers count on

    static u64 same(const char* a, const char* b, u64 n) {
        u64 i = 0, x, y;
        for (; i + 8 <= n; i += 8) {
            memcpy(&x, a + i, 8);
            memcpy(&y, b + i, 8);
            if (x != y)
                return i + (__builtin_ctzll(x ^ y) >> 3);
        }
        while (i < n && a[i] == b[i])
            i++;
        return i;
    }
    static const char* number(const char* p, const char* e, u64& v) {  // null: not one that to_string writes
        const char* q = p;
        v = 0;
        while (q < e && MetaRuns::digit(*q) && q - p <= MetaRuns::DIGITS)
            v = 10 * v + (u64)(*q++ - '0');
        return q == p || q - p > MetaRuns::DIGITS || (*p == '0' && q - p > 1) ? nullptr : q;
    }
    void start(const char* p, u64 n) {
        on.clear();
        places.clear();
        begin = p;
        bytes = n;
        set = false;
    }
    // Does line c go on after line p of this run? The same bytes but for numbers that are larger by one
    bool next(const char* p, u64 n, const char* c, u64 m) {
        const char *const pe = p + n, *const ce = c + m, *const first = p;
        u64 digits = 0;
        size_t k = 0;
        for (;;) {
            const u64 i = same(p, c, std::min(pe - p, ce - c));
            if (p + i == pe && c + i == ce)
                break;
            const char *a = p + i, *b = c + i;
            while (a > p && MetaRuns::digit(a[-1]))
                a--, b--;
            u64 x, y;
            const char *const u = number(a, pe, x), *const v = number(b, ce, y);
            if (!u || !v || y != x + 1)
                return false;
            const u32 at = (u32)(a - first - digits);
            if (set && (k >= on.size() || on[k] != at))
                return false;
            if (!set) {  // p is the first line
                on.push_back(at);
                places.push_back((u32)(a - first));
            }
            k++;
            digits += u - a;
            p = u;
            c = v;
        }
        return set ? k == on.size() : set = true;
    }
};

// The records of the runs in `lines`, or nothing where the lines do not go on from event to event
static bool meta_runs(const std::string& dir, const Shard& s, std::string& lines, int threads) {
    constexpr u64 PART = 1 << 20;  // events; a run ends where a part does, so that the file does not depend on threads
    const u64 n = s.h.ndocs, *const at = s.meta_start.plain;
    if (!n || !at || n > UINT32_MAX)
        return false;
    struct Part {
        std::string lines;
        std::vector<u32> first;
        std::vector<u64> at;
    };
    std::vector<Part> part((n + PART - 1) / PART);
    std::atomic<u64> runs{0};
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (u64 k = 0; k < part.size(); k++) {
        auto& x = part[k];
        RunMaker run;
        const auto end = [&] {
            if (!run.begin)
                return;
            x.at.push_back(x.lines.size());
            const u32 k = run.set ? (u32)run.places.size() : 0;
            x.lines.append((const char*)&k, 4);
            x.lines.append((const char*)run.places.data(), 4 * k);
            x.lines.append(run.begin, run.bytes);
        };
        const char* before = nullptr;
        u64 len = 0;
        for (u64 d = k * PART; d < std::min(n, (k + 1) * PART); d++) {
            const u64 m = at[d + 1] - at[d];
            const char* const p = (const char*)s.meta.addr(at[d]);
            if (!before || !run.next(before, len, p, m)) {
                end();
                run.start(p, m);
                x.first.push_back((u32)d);
                if (++runs * MetaRuns::EVENTS > n)
                    break;  // too many already
            }
            before = p;
            len = m;
        }
        end();
    }
    if (runs * MetaRuns::EVENTS > n)
        return false;
    MetaRuns::Head h;
    std::vector<u32> first;
    std::vector<u64> start;
    for (auto& x : part) {
        for (u64 a : x.at)
            start.push_back(lines.size() + a);
        first.insert(first.end(), x.first.begin(), x.first.end());
        lines += x.lines;
        x = {};
    }
    start.push_back(lines.size());
    h.events = n;
    h.runs = first.size();
    h.bytes = lines.size();
    const FilePieces f(dir + MetaRuns::name(), 0);
    f.put(&h, sizeof h, 0);
    f.put(start.data(), 8 * start.size(), sizeof h);
    f.put(first.data(), 4 * first.size(), sizeof h + 8 * start.size());
    f.close();
    return true;
}
