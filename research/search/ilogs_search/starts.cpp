// ilogs_starts SHARD THREADS: writes starts.bin (starts.hpp) from the index alone.
// Options: STARTS_T (strings with at least so many rows are listed, 32), STARTS_LENS (their lengths, with commas)
#include "prefixes.hpp"
using namespace ilogs_search;

struct Options {
    u64 min_rows = option("STARTS_T", 32);
    std::vector<u32> lengths{4, 6, 8, 10, 12, 16, 20, 24, 32};
    Options() {
        if (const char* x = getenv("STARTS_LENS")) {
            lengths.clear();
            for (; *x; x += *x == ',')
                lengths.push_back((u32)strtoul(x, (char**)&x, 10));
        }
    }
};

// a string with its rows [lo, hi); its k bytes are at the end of t
struct Prefix {
    u64 lo, hi;
    u32 k;
    u8 t[32];
};

// x with every byte before it that leaves at least min_rows rows, to out
static void extend(const Shard& s, u64 min_rows, const Prefix& x, std::vector<Prefix>& out) {
    const auto put = [&](u8 c) {
        Prefix y;
        y.lo = x.lo;
        y.hi = x.hi;
        s.bstep(c, y.lo, y.hi);
        if (y.hi - y.lo < min_rows)
            return;
        y.k = x.k + 1;
        memcpy(y.t + 32 - x.k, x.t + 32 - x.k, x.k);
        y.t[31 - x.k] = c;
        out.push_back(y);
    };
    if (x.hi - x.lo > 4096) {
        for (int c = 0; c < 256; c++)
            if (s.h.code_len[c])
                put((u8)c);
        return;
    }
    bool seen[256] = {};  // few rows: only the bytes that the BWT has in them
    for (u64 a = x.lo; a < x.hi;) {
        const u64 B = a / s.bwt.block_rows * s.bwt.block_rows, e = std::min(x.hi, B + s.bwt.block_rows);
        const u8* b = s.bwt.block_runs(a);
        const u32 nr = ((const uint16_t*)b)[0];
        const u8* H = b + 4 + 2 * ((const uint16_t*)b)[1];
        if (nr == 0xFFFF)
            for (u64 i = a; i < e; i++)
                seen[H[i - B]] = true;
        else {
            u32 at, k = RunLengthBwt::find_run(H + nr, nr, (u32)(a - B), at);
            for (; k < nr && B + at < e; k++) {
                seen[H[k]] = true;
                at += H[nr + k] + 1u;
            }
        }
        a = e;
    }
    for (int c = 0; c < 256; c++)
        if (seen[c])
            put((u8)c);
}

// Every string of a listed length with at least min_rows rows, as entries per thread: all strings from the empty one
// on, longer by one byte before them at a time (three levels together, then each of those on its own)
static std::vector<std::vector<Entry>> frequent_strings(const Shard& s, const Options& opt, const SbHeader& h,
                                                        int threads) {
    const u32 longest = opt.lengths.back();
    std::vector<std::vector<Entry>> all(threads);
    const auto keep = [&](const Prefix& x, std::vector<Prefix>& kept) {
        if (x.k <= 32 && h.lens >> x.k & 1 && x.hi - x.lo < Starts::MOST)
            kept.push_back(x);
    };
    // the kept strings with a place in the text each, as entries
    const auto flush = [&](std::vector<Prefix>& kept, std::vector<Entry>& out) {
        std::vector<u64> rows, places;
        for (auto& x : kept)
            rows.push_back(x.lo);
        s.locate_rows(rows, places);
        for (size_t i = 0; i < kept.size(); i++) {
            const Prefix& x = kept[i];
            const u64 g = Starts::hash(x.t + 32 - x.k, x.k);
            out.push_back({g, (x.hi - x.lo) << 36 | x.lo, places[i]});
        }
        kept.clear();
    };
    std::vector<Prefix> top(1);
    top[0].lo = 0;
    top[0].hi = s.h.n;
    top[0].k = 0;
    std::vector<Prefix> kept0;
    for (int d = 0; d < 3 && d < (int)longest; d++) {
        std::vector<Prefix> next;
#pragma omp parallel num_threads(threads)
        {
            std::vector<Prefix> o;
#pragma omp for schedule(dynamic, 16)
            for (size_t i = 0; i < top.size(); i++)
                extend(s, opt.min_rows, top[i], o);
#pragma omp critical
            next.insert(next.end(), o.begin(), o.end());
        }
        top.swap(next);
        for (auto& x : top)
            keep(x, kept0);
    }
    flush(kept0, all[0]);
#pragma omp parallel num_threads(threads)
    {
        std::vector<Prefix> stack, kept;
        auto& out = all[omp_get_thread_num()];
#pragma omp for schedule(dynamic, 4)
        for (size_t i = 0; i < top.size(); i++) {
            stack.push_back(top[i]);
            while (!stack.empty()) {
                const Prefix x = stack.back();
                stack.pop_back();
                const size_t a = stack.size();
                extend(s, opt.min_rows, x, stack);
                for (size_t j = a; j < stack.size();) {
                    keep(stack[j], kept);
                    if (stack[j].k >= longest) {
                        stack[j] = stack.back();
                        stack.pop_back();
                    } else
                        j++;
                }
                if (kept.size() >= 512)
                    flush(kept, out);
            }
        }
        flush(kept, out);
    }
    return all;
}

// Every entry into the first free slot from its line on (the slots end up 0.82 full); one with MANY rows or more
// needs the slot after it too, and where that is taken the free slot is filled with a second slot of nothing. Each
// thread fills its own stretch of lines; the entries that would leave it are put in at the end
static void fill_table(const std::vector<std::vector<Entry>>& all, const SbHeader& h, u8* S, int threads) {
    const u64 lines = h.lines, slots = Starts::PER * lines;
    const auto taken = [&](u64 x) {
        return Starts::taken(S + 64 * (x / Starts::PER), (u32)(x % Starts::PER));
    };
    const auto put = [&](u64 x, u64 g, u64 lo, u64 n, u64 at, bool second) {
        Starts::put(S + 64 * (x / Starts::PER), (u32)(x % Starts::PER), g, lo, n, at, second);
    };
    // false: it would need a slot from `end` on (the stretch of another thread; after the last slot comes the first)
    const auto insert = [&](const Entry& e, u64 end) {
        const bool many = e.rows() >= Starts::MANY;
        for (u64 x = Starts::PER * reduce(e.hash, lines);; x++) {
            if (x == end)
                return false;
            if (x == slots)
                x = 0;
            if (taken(x))
                continue;
            if (!many) {
                put(x, e.hash, e.lo(), e.rows(), e.at, false);
                return true;
            }
            if (x + 1 == end)
                return false;
            const u64 x2 = x + 1 == slots ? 0 : x + 1;
            if (taken(x2)) {
                put(x, 0, 0, Starts::MANY, 0, true);
                continue;
            }
            put(x, e.hash, e.lo(), Starts::MANY, e.at, false);
            put(x2, 0, e.rows(), Starts::MANY, 0, true);
            return true;
        }
    };
    std::vector<std::vector<Entry>> late(threads);
#pragma omp parallel for schedule(static, 1) num_threads(threads)
    for (int t = 0; t < threads; t++) {
        const u64 from = lines * t / threads, to = lines * (t + 1) / threads;
        for (auto& v : all)
            for (auto& e : v) {
                const u64 y = reduce(e.hash, lines);
                if (y >= from && y < to && !insert(e, Starts::PER * to))
                    late[t].push_back(e);
            }
    }
    for (auto& v : late)
        for (auto& e : v)
            insert(e, ~0ULL);
}

// every entry is looked up again as a search does; returns how many are missing
static u64 missing_entries(const std::vector<std::vector<Entry>>& all, const SbHeader& h, const u8* S, int threads) {
    u64 bad = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) reduction(+ : bad)
    for (int t = 0; t < threads; t++)
        for (size_t i = 0; i < all[t].size(); i++) {
            const Entry& e = all[t][i];
            Starts::Hit o;
            bad += !Starts::probe(S, h.lines, e.hash, reduce(e.hash, h.lines), o, [&](const Starts::Hit& x) {
                return x.lo == e.lo() && x.n == e.rows() && x.at == e.at;
            });
        }
    return bad;
}

int main(int argc, char** argv) {
    if (argc < 3)
        return 1;
    const std::string dir = argv[1];
    const int threads = atoi(argv[2]);
    const Options opt;
    unlink((dir + "/starts.bin").c_str());  // an older one, of any format, is not read
    Shard s;
    s.open(dir, false, list_left(dir, "starts"));
    for (auto* r : {&s.wt, &s.samp})
        if (r->p)
            madvise(r->p, r->n, MADV_NORMAL);
    if (s.h.n >> 36)
        throw std::runtime_error("starts: needs a text of fewer than 2^36 bytes");
    const double t0 = now();
    SbHeader h;
    h.n = s.h.n;
    h.T = opt.min_rows;
    for (u32 L : opt.lengths)
        h.lens |= 1ULL << L;

    std::vector<std::vector<Entry>> all(threads);
    {  // left by ilogs_build2, else searched for in the index
        const std::vector<Entry> v = take_list<Entry>(list_name(dir, "starts"), h.n, h.T, h.lens, threads);
#pragma omp parallel for schedule(static, 1) num_threads(threads)
        for (int t = 0; t < threads; t++)
            all[t].assign(v.begin() + v.size() * t / threads, v.begin() + v.size() * (t + 1) / threads);
        if (v.empty() && s.wt.p)
            all = frequent_strings(s, opt, h, threads);
    }
    u64 many = 0;
    for (auto& v : all) {
        h.ent += v.size();
        for (auto& e : v)
            many += e.rows() >= Starts::MANY;
    }
    h.lines = (h.ent + many) * 8 / 33 + 2;
    const double t1 = now();

    const u64 bytes = 64 + h.lines * 64;
    u8* file = big_alloc(bytes);
    memcpy(file, &h, 64);
    u8* slots = file + 64;
    fill_table(all, h, slots, threads);
    const double t2 = now();
    if (missing_entries(all, h, slots, threads))
        throw std::runtime_error("starts: entries missing");

    const std::string f = dir + "/starts.bin";
    pwrite_all(f + ".tmp", file, bytes, std::min(threads, 32));
    rename((f + ".tmp").c_str(), f.c_str());
    printf(
        "starts.bin %.2f GB: %.1fM strings with %llu matches or more; found in %.1f s, table %.1f s, written %.1f s\n",
        bytes / 1e9, h.ent / 1e6, (long long unsigned)opt.min_rows, t1 - t0, t2 - t1, now() - t2);
}
