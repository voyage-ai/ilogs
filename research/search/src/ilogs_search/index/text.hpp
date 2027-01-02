// The bytes of the text and of the metadata of a segment.
//   TextStore  one file (text.bin, meta.bin), or the prepared parts that parts.txt names ("text_base meta_base
//              PREFIX" per line: PREFIX.text and PREFIX.meta, no copy at build time), or zstd blocks
//   ZBlocks    NAME.zst = one zstd frame per block of B raw bytes, NAME.zix = u64 header {B, n, number of blocks,
//              dictionary bytes} and the offsets of the frames, NAME.zdict = an optional zstd dictionary (ilogs_ztext).
//              A read decompresses only the blocks it touches; each thread keeps its last 8 blocks.
#pragma once
#include "core/files.hpp"
#include <sstream>
#include "zstd.h"
#include "event.hpp"

namespace ilogs_search {

struct ZBlocks {
    Region data, idx;
    std::unique_ptr<ArchivedEvents> events;
    u64 B = 0, n = 0, nb = 0;
    const u64* off = nullptr;
    ZSTD_DDict* dd = nullptr;
    std::vector<std::string> paths;
    // The threads keep blocks by this number, not by the address: another file is soon at the address of a closed one
    static inline std::atomic<u64> made{0};
    const u64 id = ++made;
    void open(const std::string& name, bool ram) {
        idx.open_whole(name + ".zix", ram);
        data.open_file(name + ".zst", ram);
        const u64* hd = (const u64*)idx.p;
        B = hd[0];
        n = hd[1];
        nb = hd[2];
        off = hd + 4;
        paths = {name + ".zix", name + ".zst"};
        if (hd[3]) {
            Region d;
            d.open_file(name + ".zdict", true);
            dd = ZSTD_createDDict(d.p, d.n);
            paths.push_back(name + ".zdict");
        }
    }
    ~ZBlocks() {
        if (dd)
            ZSTD_freeDDict(dd);
    }
    // raw bytes of block b (thread-local cache)
    const std::string& block(u64 b) const {
        struct Ent {
            u64 id = 0, b = 0;  // id 0: nothing
            std::string buf;
        };
        thread_local Ent cache[8];
        thread_local unsigned next = 0;
        thread_local ZSTD_DCtx* dc = ZSTD_createDCtx();
        for (auto& e : cache)
            if (e.id == id && e.b == b)
                return e.buf;
        Ent& e = cache[next++ % 8];
        e.id = 0;  // until it is whole: an error may end this
        u64 raw = std::min(B, n - b * B);
        e.buf.resize(raw);
        hint_pages(data.p + off[b], off[b + 1] - off[b]);
        size_t r = dd ? ZSTD_decompress_usingDDict(dc, e.buf.data(), raw, data.p + off[b], off[b + 1] - off[b], dd)
                      : ZSTD_decompressDCtx(dc, e.buf.data(), raw, data.p + off[b], off[b + 1] - off[b]);
        if (ZSTD_isError(r) || r != raw)
            throw std::runtime_error(paths[1] + " is damaged: its block " + std::to_string(b));
        g_disk.settle();  // before other searches get it from here
        e.id = id;
        e.b = b;
        return e.buf;
    }
    void copy(u64 pos, u64 len, std::string& out) const {
        if (events)
            return events->copy(pos, len, out);
        u64 e = std::min(n, pos + len);
        while (pos < e) {
            const std::string& blk = block(pos / B);
            u64 o = pos % B, take = std::min<u64>(e - pos, blk.size() - o);
            out.append(blk.data() + o, take);
            pos += take;
        }
    }
};

// The text of a segment while text.bin is not whole yet: pieces of SIZE bytes in memory that a process (add.py) holds
// open, "PID FD FD ..", so that all builders read one copy. In one file the threads that write it would wait for each
// other. When text.bin is there the pieces are replaced by empty ones
struct TextPieces {
    static constexpr u64 SIZE = 1 << 28;
    std::vector<int> fd;
    u64 n = 0;
    TextPieces() {}
    TextPieces(const TextPieces&) = delete;
    ~TextPieces() {
        for (int f : fd)
            ::close(f);
    }
    // false: these are not the pieces of `bytes` bytes (any more)
    bool open(const char* name, u64 bytes, bool fresh) {
        std::istringstream in(name);
        std::string pid, x;
        in >> pid;
        n = bytes;
        for (u64 a = 0; a < n; a += SIZE) {
            const u64 size = std::min(SIZE, n - a);
            struct stat s;
            if (!(in >> x))
                return false;
            fd.push_back(::open(("/proc/" + pid + "/fd/" + x).c_str(), fresh ? O_RDWR : O_RDONLY));
            if (fd.back() < 0 || (fresh && ftruncate(fd.back(), size)) || fstat(fd.back(), &s) ||
                (u64)s.st_size != size)
                return false;
        }
        return true;
    }
    bool write(const u8* p, u64 m, u64 at) const {
        while (m) {
            const ssize_t r = pwrite(fd[at / SIZE], p, std::min(m, SIZE - at % SIZE), at % SIZE);
            if (r <= 0)
                return false;
            p += r;
            at += r;
            m -= r;
        }
        return true;
    }
    // the first `bytes` bytes, whole pages or all, follow each other at p
    void map(u8* p, u64 bytes) const {
        for (u64 a = 0; a < bytes; a += SIZE) {
            const u64 k = std::min(SIZE, bytes - a);
            if (mmap(p + a, k, PROT_READ, MAP_SHARED | MAP_FIXED, fd[a / SIZE], 0) == MAP_FAILED)
                throw std::runtime_error("cannot map the text in memory");
        }
        constexpr u64 C = 1 << 24;
#pragma omp parallel for schedule(dynamic, 1) num_threads(16)
        for (u64 a = 0; a < bytes; a += C)
            madvise(p + a, std::min(C, bytes - a), 22 /* MADV_POPULATE_READ */);
    }
};

// pos is the offset in the whole text (or metadata); the parts follow each other
struct TextStore {
    ZBlocks* z = nullptr;
    std::vector<Region*> parts;
    std::vector<u64> base;  // parts.size() + 1 entries
    std::vector<std::string> paths;
    void add(const std::string& path, u64 b, bool ram) {
        Region* r = new Region();
        r->open_file(path, ram);
        parts.push_back(r);
        paths.push_back(path);
        if (base.empty())
            base.push_back(b);
        base.push_back(b + r->n);
    }
    // the parts in one piece of memory: a place in the text is then an address without a search for its part
    void add_all(const std::vector<std::pair<u64, std::string>>& v, bool ram) {
        u64 at = v.empty() ? 0 : v[0].first;
        bool next = ram && v.size() > 1;
        for (auto& x : v) {
            next = next && x.first == at;
            at = x.first + file_size(x.second);
        }
        if (!next) {
            for (auto& x : v)
                add(x.second, x.first, ram);
            return;
        }
        Region* r = new Region();
        r->n = at - v[0].first;
        r->p = big_alloc(r->n);
        parts.push_back(r);
        base = {v[0].first, at};
#pragma omp parallel for schedule(dynamic, 1) num_threads(32)
        for (size_t i = 0; i < v.size(); i++)
            pread_all(v[i].second, r->p + (v[i].first - base[0]), file_size(v[i].second), 1);
        for (auto& x : v)
            paths.push_back(x.second);
    }
    bool add_pieces(const char* name, u64 bytes) {
        TextPieces x;
        if (!bytes || !x.open(name, bytes, false))
            return false;
        Region* r = new Region();
        r->n = bytes;
        r->p = (u8*)mmap(nullptr, bytes + Region::BEHIND, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (r->p == MAP_FAILED)
            throw std::runtime_error("mmap text");
        r->mapped = true;
        x.map(r->p, bytes);
        parts.push_back(r);
        paths.push_back(name);
        base = {0, bytes};
        return true;
    }
    void add_z(const std::string& name, bool ram) {
        z = new ZBlocks();
        z->open(name, ram);
        paths = z->paths;
    }
    u64 add_events(const std::string& name, bool ram, const u64* docs, u64 count, u64 bytes, bool packed) {
        z = new ZBlocks();
        z->events = std::make_unique<ArchivedEvents>();
        auto& x = *z->events;
        x.open(name, ram, docs, count, bytes, packed);
        z->n = bytes;
        const u64 sum = x.h->raw_sum;
        paths = {name + ".eix", name + ".ev"};
        // In packed mode open_file has already read and verified both physical
        // files. Retain the shared mappings and resolve template edits on use.
        if (ram && !packed) {
            auto r = std::make_unique<Region>();
            r->n = bytes;
            r->p = big_alloc(bytes);
            std::atomic<bool> failed{false};
#pragma omp parallel for num_threads(24) schedule(dynamic, 256)
            for (u64 d = 0; d < count; d++)
                try {
                    x.expand(d, r->p + docs[d], x.place(d));
                } catch (...) {
                    failed = true;
                }
            if (failed)
                throw std::runtime_error("bad event text archive");
            std::vector<u32> crc(Sums::pages(bytes));
#pragma omp parallel for num_threads(24)
            for (u64 i = 0; i < crc.size(); ++i)
                crc[i] = page_sum(r->p + i * SUM_PAGE, std::min(SUM_PAGE, bytes - i * SUM_PAGE));
            if (Sums::of_many(crc.data(), crc.size() * 4) != sum)
                throw std::runtime_error("wrong decoded event text checksum");
            base = {0, bytes};
            parts.push_back(r.release());
            delete z;
            z = nullptr;
        }
        return sum;
    }
    ~TextStore() {
        for (auto* r : parts)
            delete r;
        delete z;
    }
    u64 end() const { return z ? z->n : base.empty() ? 0 : base.back(); }
    // The part with byte pos; the last one also for the end of the text, where an empty last event is
    size_t part_of(u64 pos) const {
        return parts.size() < 2 ? 0 : std::upper_bound(base.begin() + 1, base.end() - 1, pos) - (base.begin() + 1);
    }
    // bytes [pos, pos + len) clipped to the stored range, across parts
    void copy(u64 pos, u64 len, std::string& out) const {
        if (z) {
            z->copy(pos, len, out);
            return;
        }
        u64 e = std::min(end(), pos + len);
        while (pos < e) {
            size_t j = part_of(pos);
            u64 take = std::min(e, base[j + 1]) - pos;
            hint_pages(parts[j]->p + (pos - base[j]), take);
            out.append((const char*)parts[j]->p + (pos - base[j]), take);
            pos += take;
        }
    }
    // address of byte pos (not for zstd text)
    const u8* addr(u64 pos) const {
        if (parts.size() == 1)
            return parts[0]->p + (pos - base[0]);
        size_t j = part_of(pos);
        return parts[j]->p + (pos - base[j]);
    }
    // fetch ahead what a comparison at pos reads first
    inline void fetch(u64 pos) const {
        if (!z)
            hint(addr(pos));
    }
    // on a disk: asks for the pages of [pos, pos + len) in the part that has pos
    void ask(u64 pos, u64 len) const {
        if (z) {
            if (z->events)
                z->events->ask(pos, len);
            return;
        }
        const size_t j = part_of(pos);
        hint_pages(parts[j]->p + (pos - base[j]), std::min(len, base[j + 1] - pos));
    }
    bool eq(u64 pos, const u8* q, u64 k) const {
        if (pos + k > end())
            return false;
        if (z) {
            if (z->events)
                return z->events->eq(pos, q, k);
            std::string t;
            z->copy(pos, k, t);
            return memcmp(t.data(), q, k) == 0;
        }
        if (parts.size() == 1) {
            const u8* const p = parts[0]->p + (pos - base[0]);
            hint(p);
            hint(p + k - 1);
            all_asked();
            return memcmp(p, q, k) == 0;
        }
        size_t j = part_of(pos);
        if (pos + k <= base[j + 1])
            return memcmp(parts[j]->p + (pos - base[j]), q, k) == 0;
        std::string t;
        copy(pos, k, t);
        return memcmp(t.data(), q, k) == 0;
    }
};

}  // namespace ilogs_search
