// ilogs_qtab INDEX THREADS
// Writes q3.bin and q8.bin (tables.hpp) into every segment of an index (INDEX = a segment or a folder of shard_*).
// q3.bin: the rows of every string of 2 and 3 bytes, with one step back per 2-byte string that occurs and one per byte
// before it; a search then starts 3 bytes in, past its widest and most expensive steps. 268 MB per segment.
// q8.bin: the rows of every string of 4 to 8 bytes with at least ILOGS_Q8_T rows (65536; 0: no q8.bin).
// Prints one JSON line per segment: seconds and entries.
#include "builders.hpp"
#include <dirent.h>

using namespace ilogs_search;

constexpr u64 N2 = 65536, N3 = 1ull << 24;  // strings of 2 and of 3 bytes

static std::vector<std::string> segments_of(const std::string& index) {
    std::vector<std::string> dirs;
    if (access((index + "/hdr.bin").c_str(), F_OK) == 0)
        dirs.push_back(index);
    else {
        DIR* d = opendir(index.c_str());
        for (dirent* e; (e = readdir(d));)
            if (!strncmp(e->d_name, "shard_", 6))
                dirs.push_back(index + "/" + e->d_name);
        closedir(d);
        std::sort(dirs.begin(), dirs.end());
    }
    return dirs;
}

// the rows [lo, hi) of every string of 2 bytes, then of 3; returns how many strings of 3 bytes occur
static u64 short_strings(const Shard& s, int threads, std::vector<u64>& table) {
    table.assign((N2 + N3) * 2, 0);
    u64* two = table.data();
    u64* three = two + 2 * N2;
    u64 occur = 0;
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads) reduction(+ : occur)
    for (u64 g = 0; g < N2; g++) {  // g = (y << 8) | z: the string y z
        const u8 y = g >> 8, z = g & 255;
        u64 lo = s.h.C[z], hi = s.h.C[z + 1];
        if (lo >= hi)
            continue;
        s.bstep(y, lo, hi);
        if (lo >= hi)
            continue;
        two[2 * g] = lo;
        two[2 * g + 1] = hi;
        for (int x = 0; x < 256; x++) {
            u64 a = lo, b = hi;
            s.bstep((u8)x, a, b);
            if (a < b) {
                const u64 g3 = ((u64)x << 16) | g;
                three[2 * g3] = a;
                three[2 * g3 + 1] = b;
                occur++;
            }
        }
    }
    return occur;
}

struct Longer {
    u64 key;
    uint32_t len;
    u64 lo, hi;
};
// the strings of 4 to 8 bytes with at least min_rows rows: every such string of 3 bytes, longer by a byte before it
static std::vector<std::vector<Longer>> longer_strings(const Shard& s, const u64* three, u64 min_rows, int threads) {
    std::vector<std::vector<Longer>> per(threads);
#pragma omp parallel for schedule(dynamic, 64) num_threads(threads)
    for (u64 g3 = 0; g3 < N3; g3++) {
        if (three[2 * g3 + 1] - three[2 * g3] < min_rows)
            continue;
        auto& out = per[omp_get_thread_num()];
        struct Str {
            u8 b[8];  // the string, at the end
            uint32_t len;
            u64 lo, hi;
        };
        std::vector<Str> stack;
        Str first{};
        first.b[5] = (u8)(g3 >> 16);
        first.b[6] = (u8)(g3 >> 8);
        first.b[7] = (u8)g3;
        first.len = 3;
        first.lo = three[2 * g3];
        first.hi = three[2 * g3 + 1];
        stack.push_back(first);
        while (!stack.empty()) {
            Str c = stack.back();
            stack.pop_back();
            if (c.len == 8)
                continue;
            for (int x = 0; x < 256; x++) {
                u64 a = c.lo, b = c.hi;
                s.bstep((u8)x, a, b);
                if (b - a < min_rows)
                    continue;
                Str d = c;
                d.len++;
                d.b[8 - d.len] = (u8)x;
                d.lo = a;
                d.hi = b;
                out.push_back({q8_key(d.b + 8 - d.len, d.len), d.len, a, b});
                stack.push_back(d);
            }
        }
    }
    return per;
}

// q8.bin: a hash table of the strings, 0.75 full; returns how many
static u64 write_q8(const std::string& dir, const std::vector<std::vector<Longer>>& per, u64 min_rows) {
    u64 entries = 0;
    for (auto& v : per)
        entries += v.size();
    const u64 slots = std::max<u64>(1024, entries + entries / 3);
    std::vector<u8> buf(sizeof(Q8Header) + slots * sizeof(Q8Slot), 0);
    Q8Header* h = (Q8Header*)buf.data();
    *h = Q8Header{};
    h->magic = Q8_MAGIC2;
    h->nslots = slots;
    h->nent = entries;
    h->thresh = min_rows;
    Q8Slot* slot = (Q8Slot*)(buf.data() + sizeof(Q8Header));
    for (auto& v : per)
        for (auto& e : v) {
            u64 x = reduce(q8_hash(e.key, e.len), slots);
            while (slot[x].len)
                x = x + 1 == slots ? 0 : x + 1;
            slot[x] = Q8Slot{e.key, e.len, 0, e.lo, e.hi};
        }
    const std::string tmp = dir + "/q8.bin.tmp";
    FILE* f = fopen(tmp.c_str(), "wb");
    fwrite(buf.data(), 1, buf.size(), f);
    fclose(f);
    rename(tmp.c_str(), (dir + "/q8.bin").c_str());
    return entries;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: ilogs_qtab INDEX THREADS\n");
        return 1;
    }
    const int threads = atoi(argv[2]);
    const u64 min_rows_q8 = option("ILOGS_Q8_T", 65536);
    for (auto& dir : segments_of(argv[1])) {
        unlink((dir + "/q3.bin").c_str());  // the segment must open without them
        unlink((dir + "/q8.bin").c_str());
        const double t0 = now();
        Shard s;
        s.open(dir, false);
        std::vector<u64> table;
        const u64 occur3 = short_strings(s, threads, table);
        const std::string tmp = dir + "/q3.bin.tmp";
        FILE* f = fopen(tmp.c_str(), "wb");
        fwrite(table.data(), 8, table.size(), f);
        fclose(f);
        rename(tmp.c_str(), (dir + "/q3.bin").c_str());

        const double t8 = now();
        u64 entries8 = 0;
        if (min_rows_q8)
            entries8 = write_q8(dir, longer_strings(s, table.data() + 2 * N2, min_rows_q8, threads), min_rows_q8);
        printf("{\"shard\": \"%s\", \"seconds\": %.2f, \"nonempty3\": %llu, \"q8_entries\": %llu, \"q8_s\": %.2f}\n",
               dir.c_str(), now() - t0, (unsigned long long)occur3, (unsigned long long)entries8, now() - t8);
        fflush(stdout);
    }
    return 0;
}
