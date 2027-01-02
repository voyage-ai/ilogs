// ilogs_patterns SEGMENT THREADS [OUT]: writes patterns.bin (index/patterns.hpp) from the text of the events, the
// session column (cols.bin) and the names of agents (swarm columns, if any). OUT: another folder for the file (tests).
// Options: PATTERN_MIN (a pattern needs so many events, 3; below that an event takes its next coarser pattern)
// One pass over the text makes the four patterns of every event as numbers; the rest is sorting and counting.
#include "index/pattern_text.hpp"
#include "index/patterns.hpp"
#include "builders.hpp"
#include "again.hpp"
#include <parallel/algorithm>
using namespace ilogs_search;

static constexpr u32 NONE = ~0u;

// The text of the events of a segment, without the rest of the text index.
struct EventText {
    Shard shard;
    u64 events = 0;
    explicit EventText(const std::string& dir) {
        shard.dir = dir;
        shard.read_header(dir);
        shard.read_docs(false, false);
        shard.open_text(false);
        events = shard.h.ndocs;
    }
    // own: where the text is copied to if it is stored compressed
    std::string_view of(u64 event, std::string& own) const {
        const u64 from = shard.doc_start[event] + 1;
        const u64 to = event + 1 < events ? shard.doc_start[event + 1] : shard.h.n - 1;
        if (!shard.text.z)
            return {(const char*)shard.text.addr(from), to - from};
        own.clear();
        shard.text.copy(from, to - from, own);
        return own;
    }
};

// The session number of every event, from cols.bin.
struct SessionColumn {
    Region file;
    const u32* code = nullptr;
    u64 values = 0;  // session numbers, with 0 for "no session"
    SessionColumn(const std::string& dir, u64 events) {
        FILE* f = fopen((dir + "/cols.txt").c_str(), "r");
        if (!f)
            throw std::runtime_error("patterns: " + dir + " has no cols.txt (fields.py makes it)");
        char name[64];
        char type[64];
        unsigned long long offset, n, count;
        while (fscanf(f, "%63s %63s %llu %llu %llu", name, type, &offset, &n, &count) == 5) {
            if (strcmp(name, "session"))
                continue;
            if (strcmp(type, "uint32") || n != events)
                throw std::runtime_error("patterns: the session column is not one uint32 per event");
            if (ColumnFile::packed(dir + "/cols"))
                ColumnFile::read(dir + "/cols", file, false);
            else
                file.open_file(dir + "/cols.bin", false);
            code = (const u32*)(file.p + offset);
            values = count;
        }
        fclose(f);
        if (!code)
            throw std::runtime_error("patterns: no session column in " + dir);
    }
    u64 stamp(u64 events) const {
        Col column;
        column.p = (const u8*)code;
        column.w = 4;
        return Arrays::stamp_of(column, events);
    }
};

// A set of pattern numbers with a slot for each: open addressing, filled before it is read.
class Slots {
public:
    explicit Slots(const std::vector<u64>& keys) {
        size_t size = 16;
        while (size < keys.size() * 2)
            size *= 2;
        mask_ = size - 1;
        key_.assign(size, 0);
        slot_.assign(size, NONE);
        for (size_t i = 0; i < keys.size(); i++) {
            size_t at = keys[i] & mask_;
            while (slot_[at] != NONE)
                at = (at + 1) & mask_;
            key_[at] = keys[i];
            slot_[at] = (u32)i;
        }
    }
    u32 find(u64 key) const {
        for (size_t at = key & mask_; slot_[at] != NONE; at = (at + 1) & mask_) {
            if (key_[at] == key)
                return slot_[at];
        }
        return NONE;
    }

private:
    std::vector<u64> key_;
    std::vector<u32> slot_;
    size_t mask_ = 0;
};

// (number, events) of every different number of one level, ascending by number
static std::vector<std::pair<u64, u32>> counted(const std::vector<u64>& hashes, int threads) {
    std::vector<u64> sorted(hashes);
    omp_set_num_threads(threads);
    __gnu_parallel::sort(sorted.begin(), sorted.end());
    std::vector<std::pair<u64, u32>> out;
    for (size_t i = 0; i < sorted.size();) {
        size_t j = i;
        while (j < sorted.size() && sorted[j] == sorted[i])
            j++;
        out.push_back({sorted[i], (u32)(j - i)});
        i = j;
    }
    return out;
}

static std::vector<std::pair<u64, u32>> grouped(const std::vector<u64>& hashes, int threads) {
    if (hashes.size() < 65536)
        return counted(hashes, threads);
    using Pair = std::pair<u64, u32>;
    const u32 groups = 512;
    const u32 chunks = std::min(threads * 2, 128);
    std::vector<u64> dest(hashes.size());
    std::vector<u64> count((size_t)groups * chunks), base(groups + 1);
#pragma omp parallel for schedule(static) num_threads(threads)
    for (u32 i = 0; i < chunks; i++) {
        auto* n = count.data() + i * groups;
        for (size_t j = hashes.size() * i / chunks; j < hashes.size() * (i + 1) / chunks; j++)
            n[hashes[j] >> 55]++;
    }
    for (u32 g = 0; g < groups; g++) {
        size_t cur = base[g];
        for (u32 i = 0; i < chunks; i++) {
            auto& v = count[i * groups + g];
            const auto stop = cur + v;
            v = cur;
            cur = stop;
        }
        base[g + 1] = cur;
    }
#pragma omp parallel for schedule(static) num_threads(threads)
    for (u32 i = 0; i < chunks; i++) {
        auto* n = count.data() + i * groups;
        for (size_t j = hashes.size() * i / chunks; j < hashes.size() * (i + 1) / chunks; j++)
            dest[n[hashes[j] >> 55]++] = hashes[j];
    }
    std::vector<std::vector<Pair>> per(groups);
#pragma omp parallel num_threads(threads)
    {
        std::vector<Pair> table(4096);
        std::vector<u32> used;
        auto put = [&](u64 h, u32 n) {
            size_t k = h & (table.size() - 1);
            while (table[k].second && table[k].first != h)
                k = (k + 1) & (table.size() - 1);
            if (!table[k].second) {
                used.push_back(k);
                table[k] = {h, n};
            } else
                table[k].second += n;
        };
#pragma omp for schedule(dynamic, 1)
        for (u32 g = 0; g < groups; g++) {
            for (u64 j = base[g]; j < base[g + 1]; j++) {
                if (used.size() * 2 >= table.size()) {
                    std::vector<Pair> tmp(table.size() * 2);
                    tmp.swap(table);
                    used.clear();
                    for (const auto& r : tmp)
                        if (r.second)
                            put(r.first, r.second);
                }
                put(dest[j], 1);
            }
            for (auto k : used) {
                per[g].push_back(table[k]);
                table[k].second = 0;
            }
            used.clear();
        }
    }
    std::vector<Pair> out;
    size_t total = 0;
    for (auto& v : per)
        total += v.size();
    out.reserve(total);
    for (auto& v : per)
        out.insert(out.end(), v.begin(), v.end());
    return out;
}

static void lower(std::atomic<u32>& cell, u32 value) {
    u32 seen = cell.load(std::memory_order_relaxed);
    while (value < seen && !cell.compare_exchange_weak(seen, value, std::memory_order_relaxed)) {
    }
}
static void raise(std::atomic<u32>& cell, u32 value) {
    u32 seen = cell.load(std::memory_order_relaxed);
    while ((seen == NONE || value > seen) && !cell.compare_exchange_weak(seen, value, std::memory_order_relaxed)) {
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: ilogs_patterns SEGMENT THREADS [OUT]\n");
        return 2;
    }
    const std::string dir = argv[1];
    const int threads = atoi(argv[2]);
    const std::string out_dir = argc > 3 ? argv[3] : dir;
    const u32 least = (u32)option("PATTERN_MIN", 3);
    Timer timer;
    const double start = now();
    const EventText text(dir);
    const u64 events = text.events;
    const SessionColumn session(dir, events);
    Vocabulary vocabulary;
    vocabulary.read_names(dir);
    PatternOptions options;
    options.vocabulary = &vocabulary;

    // 1. the four numbers of every event
    std::vector<u64> hashes[PATTERN_LEVELS];
    for (auto& level : hashes)
        level.resize(events);
#pragma omp parallel num_threads(threads)
    {
        PatternMaker maker(options);
        EventPatterns made;
        std::string own;
        typedef std::array<u64, PATTERN_LEVELS> Four;
        Again<Four> again;
#pragma omp for schedule(dynamic, 2048)
        for (u64 event = 0; event < events; event++) {
            const std::string_view x = text.of(event, own);
            bool known = false;
            Four one, *four = &one;
            if (x.size() <= again.MOST)
                four = &again.of((const u8*)x.data(), x.size(), known).found;
            if (!known) {
                maker.make(x, made);
                for (int level = 0; level < PATTERN_LEVELS; level++)
                    (*four)[level] = made.hash[level];
            }
            for (int level = 0; level < PATTERN_LEVELS; level++)
                hashes[level][event] = (*four)[level];
        }
    }
    timer.step("patterns of the events");

    // 2. the patterns that stay: those that enough events have at the level where they first occur. A number can
    // occur at several levels (an event without a line has its frame at all four); the coarsest has the most events.
    struct Kept {
        u64 hash;
        u32 total;
        u8 level;
    };
    std::vector<Kept> kept;
    {
        std::vector<Kept> all;
        for (int level = 0; level < PATTERN_LEVELS; level++) {
            for (const auto& [hash, count] : grouped(hashes[level], threads)) {
                if (count >= least)
                    all.push_back({hash, count, (u8)level});
            }
        }
        std::sort(all.begin(), all.end(),
                  [](const Kept& a, const Kept& b) { return a.hash != b.hash ? a.hash < b.hash : a.level < b.level; });
        for (const Kept& k : all) {
            if (kept.empty() || kept.back().hash != k.hash)
                kept.push_back(k);
        }
        // the most frequent first: a small number is a common pattern
        std::sort(kept.begin(), kept.end(), [](const Kept& a, const Kept& b) {
            return a.total != b.total ? a.total > b.total : a.hash < b.hash;
        });
    }
    const u32 other = (u32)kept.size();  // "(other)": events whose frame is too rare; kept only if there are any
    std::vector<u64> keys(kept.size());
    for (size_t i = 0; i < kept.size(); i++)
        keys[i] = kept[i].hash;
    const Slots slots(keys);
    timer.step("counted");

    // 3. every event gets its finest pattern that stays; the tree and the first and last events come along
    const size_t P1 = kept.size() + 1;
    std::vector<u32> pattern(events);
    std::vector<std::atomic<u32>> first(P1), last(P1), example(P1), parent(P1);
    for (size_t i = 0; i < P1; i++) {
        first[i] = NONE;
        last[i] = NONE;
        example[i] = NONE;
        parent[i] = NONE;
    }
#pragma omp parallel for schedule(static) num_threads(threads)
    for (u64 event = 0; event < events; event++) {
        u32 finest = NONE;
        u32 finer = NONE;  // the pattern found at the level above this one
        for (int level = PATTERN_LEVELS - 1; level >= 0; level--) {
            if (level + 1 < PATTERN_LEVELS && hashes[level][event] == hashes[level + 1][event])
                continue;
            const u32 id = slots.find(hashes[level][event]);
            if (id == NONE)
                continue;
            if (finest == NONE)
                finest = id;
            if (finer != NONE && parent[finer].load(std::memory_order_relaxed) == NONE)
                parent[finer].store(id, std::memory_order_relaxed);
            finer = id;
            lower(first[id], (u32)event);
            raise(last[id], (u32)event);
        }
        if (finest == NONE) {
            finest = other;
            lower(first[other], (u32)event);
            raise(last[other], (u32)event);
        }
        pattern[event] = finest;
        lower(example[finest], (u32)event);
    }
    const size_t P = first[other] == NONE ? kept.size() : P1;
    for (auto& level : hashes)
        std::vector<u64>().swap(level);
    timer.step("assigned");

    // 4. the events of exactly each pattern
    std::vector<u32> own(P, 0);
    for (u64 event = 0; event < events; event++)
        own[pattern[event]]++;
    timer.step("numbers");

    // 5. the table of patterns; a text is made again from the first event that has it
    std::vector<u32> total(P), first_out(P), last_out(P), example_out(P), parent_out(P), frame(P);
    std::vector<u8> level(P);
    std::vector<u64> hash(P);
    std::vector<std::string> texts(P);
#pragma omp parallel num_threads(threads)
    {
        PatternMaker maker(options);
        EventPatterns made;
        std::string own_text;
#pragma omp for schedule(dynamic, 256)
        for (size_t id = 0; id < P; id++) {
            first_out[id] = first[id];
            last_out[id] = last[id];
            example_out[id] = example[id] == NONE ? first[id].load() : example[id].load();
            parent_out[id] = parent[id];
            if (id == other) {
                total[id] = own[id];
                level[id] = 0;
                hash[id] = 0;
                texts[id] = "(other)";
                continue;
            }
            total[id] = kept[id].total;
            level[id] = kept[id].level;
            hash[id] = kept[id].hash;
            maker.make(text.of(first_out[id], own_text), made);
            texts[id] = made.text[level[id]];
        }
    }
    for (size_t id = 0; id < P; id++) {
        u32 top = (u32)id;
        while (parent_out[top] != NONE)
            top = parent_out[top];
        frame[id] = top;
    }
    std::vector<u64> text_start(P + 1, 0);
    std::string all_text;
    for (size_t id = 0; id < P; id++) {
        all_text += texts[id];
        text_start[id + 1] = all_text.size();
    }
    timer.step("table");

    ArrayWriter writer;
    writer.add("pattern", pattern);
    writer.add("total", total);
    writer.add("events", own);
    writer.add("first", first_out);
    writer.add("last", last_out);
    writer.add("example", example_out);
    writer.add("parent", parent_out);
    writer.add("frame", frame);
    writer.add("level", level);
    writer.add("hash", hash);
    writer.add("text_start", text_start);
    writer.add_bytes("text", all_text);
    const u64 bytes = writer.write(out_dir + "/patterns.bin", events, session.stamp(events));
    timer.step("written");

    u64 per_level[PATTERN_LEVELS] = {}, events_per_level[PATTERN_LEVELS] = {}, top = 0, few = 0;
    for (size_t id = 0; id < P; id++) {
        per_level[level[id]]++;
        events_per_level[level[id]] += own[id];
        top += id < 1000 ? own[id] : 0;
        few += own[id] <= 5 ? own[id] : 0;
    }
    std::vector<u32> by_own(own);
    std::sort(by_own.begin(), by_own.end(), std::greater<u32>());
    u64 top_own = 0;
    for (size_t i = 0; i < std::min<size_t>(1000, P); i++)
        top_own += by_own[i];
    printf("{\"events\": %llu, \"patterns\": %zu, \"least\": %u, \"names\": %zu, \"bytes\": %llu, \"text_bytes\": %zu, "
           "\"patterns_per_level\": [%llu, %llu, %llu, %llu], "
           "\"events_per_level\": [%llu, %llu, %llu, %llu], \"other\": %u, \"top1000_events\": %llu, "
           "\"events_in_patterns_of_5_or_less\": %llu, \"seconds\": %.1f, \"threads\": %d}\n",
           (unsigned long long)events, P, least, vocabulary.names.size(), (unsigned long long)bytes, all_text.size(),
           (unsigned long long)per_level[0], (unsigned long long)per_level[1], (unsigned long long)per_level[2],
           (unsigned long long)per_level[3], (unsigned long long)events_per_level[0],
           (unsigned long long)events_per_level[1], (unsigned long long)events_per_level[2],
           (unsigned long long)events_per_level[3], P == P1 ? own[other] : 0, (unsigned long long)top_own,
           (unsigned long long)few, now() - start, threads);
    return 0;
}
