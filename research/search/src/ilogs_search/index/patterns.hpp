// patterns.bin: the pattern of every event of a segment (index/pattern_text.hpp says what a pattern is), made by
// ilogs_patterns (patterns.cpp). Optional: without the file an index opens and answers as before.
//
// Every event has one pattern: the finest of its four (frame, + 3 words, + line, + last line) that at least
// PATTERN_MIN events of the segment share. So a routine event keeps its whole masked line and a sentence that nobody
// wrote twice falls back to its first words or to its frame. The patterns form a tree: `parent` is the next coarser
// one. Numbers are those of events and sessions of the segment; NONE = 0xFFFFFFFF.
//
// The file is one of named arrays (the container of calls.bin, LAYOUT.md), P patterns:
//   pattern        u32 per event     its pattern; patterns are numbered by `total`, the most frequent first
//   total          u32 [P]           events with this pattern or one below it in the tree
//   events         u32 [P]           events with exactly this pattern
//   first, last    u32 [P]           first and last event with this pattern or one below it
//   example        u32 [P]           the first event with exactly this pattern (if none: `first`)
//   parent         u32 [P]           the next coarser pattern, NONE for a frame
//   frame          u32 [P]           its frame (itself for a frame)
//   level          u8  [P]           0 frame, 1 + 3 words, 2 + line, 3 + last line
//   hash           u64 [P]           the number of its text chain: the same in every segment
//   text_start     u64 [P + 1]       where its text starts in `text`
//   text           u8                the texts, one after another
// A frame that fewer than PATTERN_MIN events have is the pattern "(other)".
#pragma once
#include "index/sessions.hpp"
namespace ilogs_search {

// Writes a file of named arrays, whole or not at all (as arrays.py does).
class ArrayWriter {
public:
    template <class T> void add(const char* name, const std::vector<T>& values) {
        arrays_.push_back({name, (const u8*)values.data(), sizeof(T), values.size()});
    }
    void add_bytes(const char* name, const std::string& bytes) {
        arrays_.push_back({name, (const u8*)bytes.data(), 1, bytes.size()});
    }
    // returns the bytes of the file
    u64 write(const std::string& path, u64 ndocs, u64 stamp) const {
        struct Entry {
            char name[24];
            u64 width, offset, n;
        };
        std::vector<Entry> table(arrays_.size());
        u64 at = HEADER + sizeof(Entry) * arrays_.size();
        for (size_t i = 0; i < arrays_.size(); i++) {
            at += (64 - at % 64) % 64;
            memset(table[i].name, 0, sizeof table[i].name);
            strncpy(table[i].name, arrays_[i].name, sizeof table[i].name - 1);
            table[i].width = arrays_[i].width;
            table[i].offset = at;
            table[i].n = arrays_[i].n;
            at += arrays_[i].width * arrays_[i].n;
        }
        const u64 head[8] = {MAGIC, ndocs, arrays_.size(), at, stamp, 0, 0, 0};
        const std::string tmp = path + ".tmp";
        FILE* f = fopen(tmp.c_str(), "wb");
        if (!f)
            throw std::runtime_error("cannot write " + tmp);
        bool ok = fwrite(head, 8, 8, f) == 8;
        ok = ok && fwrite(table.data(), sizeof(Entry), table.size(), f) == table.size();
        u64 written = HEADER + sizeof(Entry) * arrays_.size();
        static const char zeros[64] = {};
        for (size_t i = 0; i < arrays_.size() && ok; i++) {
            ok = fwrite(zeros, 1, table[i].offset - written, f) == table[i].offset - written;
            const u64 bytes = arrays_[i].width * arrays_[i].n;
            ok = ok && fwrite(arrays_[i].data, 1, bytes, f) == bytes;
            written = table[i].offset + bytes;
        }
        if (fclose(f) || !ok || rename(tmp.c_str(), path.c_str()))
            throw std::runtime_error("cannot write " + path);
        return at;
    }

private:
    static constexpr u64 MAGIC = 0x3259415252414C49ULL, HEADER = 64;
    struct Array {
        const char* name;
        const u8* data;
        u64 width, n;
    };
    std::vector<Array> arrays_;
};

// The reader of patterns.bin.
struct PatternFile {
    u64 events = 0;    // of the segment
    u64 patterns = 0;  // P
    const u32* pattern = nullptr;
    const u32 *total = nullptr, *own = nullptr, *first = nullptr, *last = nullptr;
    const u32 *example = nullptr, *parent = nullptr, *frame = nullptr;
    const u8* level = nullptr;
    const u64* hash = nullptr;
    const u64* text_start = nullptr;
    const char* text = nullptr;

    void open(const std::string& dir, bool ram, u64 ndocs, u64 stamp) {
        if (!file_.open(dir + "/patterns.bin", ram, ndocs, stamp))
            return;
        events = ndocs;
        patterns = file_.size("total");
        pattern = file_.get<u32>("pattern", ndocs);
        total = file_.get<u32>("total", patterns);
        own = file_.get<u32>("events", patterns);
        first = file_.get<u32>("first", patterns);
        last = file_.get<u32>("last", patterns);
        example = file_.get<u32>("example", patterns);
        parent = file_.get<u32>("parent", patterns);
        frame = file_.get<u32>("frame", patterns);
        level = file_.get<u8>("level", patterns);
        hash = file_.get<u64>("hash", patterns);
        text_start = file_.get<u64>("text_start", patterns + 1);
        text = (const char*)file_.get<u8>("text", file_.size("text"));
        ok_ = pattern && total && own && first && last && example && parent && frame && level && hash && text_start &&
              text;
    }
    explicit operator bool() const { return ok_; }
    std::string_view text_of(u32 id) const { return {text + text_start[id], text_start[id + 1] - text_start[id]}; }
    // the pattern of the tree above `id` (or `id` itself) that is at `level` or coarser
    u32 at_level(u32 id, int wanted) const {
        while (level[id] > wanted && parent[id] != NO_EVENT)
            id = parent[id];
        return id;
    }

private:
    Arrays file_;
    bool ok_ = false;
};

}  // namespace ilogs_search
