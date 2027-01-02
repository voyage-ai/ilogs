// ilogs_open SEGMENT THREADS: writes open.bin (index/shelf.hpp), the last file of a segment: it is made from the others
#include "query.hpp"
#include "query/totals.hpp"
using namespace ilogs_search;
// Build only a smaller representation, in a separate file. add.py
// publishes it after every builder reading the raw offsets exits.
static bool pack_columns(const std::string& path, const Region& input) {
    constexpr u64 BLOCK = ColumnFile::BLOCK, TEAM = 8, BATCH = 64;
    if (input.n < (4 << 20))
        return false;
    const std::string tmp = path + ".tmp";
    std::ofstream f(tmp, std::ios::binary);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    std::vector<std::vector<u8>> coded(BATCH);
    for (auto& v : coded)
        v.resize(ZSTD_compressBound(BLOCK));
    u64 bytes = 0;
    const int threads = std::min<int>(omp_get_max_threads(), TEAM);
    for (u64 a = 0; a < input.n; a += BATCH * BLOCK) {
        const u64 m = std::min(BATCH, (input.n - a + BLOCK - 1) / BLOCK);
        size_t written[BATCH];
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (u64 j = 0; j < m; ++j) {
            const u64 at = a + BLOCK * j;
            written[j] =
                ZSTD_compress(coded[j].data(), coded[j].size(), input.p + at, std::min(BLOCK, input.n - at), 1);
        }
        for (u64 j = 0; j < m; ++j) {
            if (ZSTD_isError(written[j]))
                throw std::runtime_error("failed to pack " + path);
            bytes += written[j];
            f.write((const char*)coded[j].data(), written[j]);
        }
    }
    f.close();
    if (bytes * 8 > input.n * 7) {
        if (unlink(tmp.c_str()))
            throw std::runtime_error("cannot discard " + tmp);
        return false;
    }
    if (rename(tmp.c_str(), path.c_str()))
        throw std::runtime_error("cannot publish " + path);
    return true;
}

static bool pack_offsets(const std::string& path, const u64* in, u64 count) {
    using V = OffsetView;
    const u64 groups = V::groups(count);
    if (count < 64 || V::length(count, 0) >= count * 8 || in[count - 1] >= V::WIDE)
        return false;
    Region buffer;
    buffer.n = V::length(count, groups);
    buffer.p = big_alloc(buffer.n);
    auto* head = (V::Head*)buffer.p;
    *head = V::Head{};
    head->count = count;
    head->maximum = in[count - 1];
    auto* blocks = (V::Block*)(head + 1);
    u64 bad = 0;
#pragma omp parallel for schedule(static) reduction(+ : bad)
    for (u64 k = 0; k < groups; k++) {
        auto& b = blocks[k];
        const u64 from = k * V::GROUP, n = std::min<u64>(V::GROUP, count - from);
        u64 carries = 0, wide = 0;
        b.low[0] = in[from];
        if (from)
            bad += in[from] < in[from - 1];
        for (u64 j = 1; j < n; j++) {
            const u64 x = in[from + j], y = in[from + j - 1];
            bad += x < y;
            const u64 d = (x >> 16) - (y >> 16);
            wide |= d > 1;
            carries |= (d & 1) << (j - 1);
            b.low[j] = x;
        }
        b.base = wide ? V::WIDE : (in[from] & ~65535ULL);
        b.carries = carries;
    }
    if (bad || in[0])
        throw std::runtime_error("nonmonotone event offsets");
    u64* extra = (u64*)(blocks + groups);
    for (u64 k = 0; k < groups; k++)
        if (blocks[k].base & V::WIDE) {
            const u64 from = k * V::GROUP, n = std::min<u64>(V::GROUP, count - from);
            memcpy(extra + head->wide * V::GROUP, in + from, n * sizeof(u64));
            blocks[k].base = V::WIDE | head->wide++;
        }
    const u64 bytes = V::length(count, head->wide);
    if (bytes >= count * sizeof(u64))
        return false;
    // Preserve the logical checksum used to recognize copies.
    head->raw_sum = V::checksum(in, count);
    pwrite_all(path, buffer.p, bytes, omp_get_max_threads());
    return true;
}

// The event lists and the prefix tree can still be in flight after [rows].
// Open just the files the shelf will consume. Row lookup needs no tree.
static void open_for_shelf(Shard& s, const std::string& dir) {
    s.dir = dir;
    s.read_header(dir);
    s.read_docs(false);
    s.open_text(false);
    s.read_meta(false);
    hint_pages(s.doff.p, s.doff.n);
    s.make_doc_hint();
    s.wt.open_file(dir + "/wt.bin", false);
    s.bwt.init(s.wt.p, s.h.n, s.h.nlines);
    auto& b = s.bwt;
    b.pointers = (const uint32_t*)s.wt.held((const u8*)b.pointers - s.wt.p, rl_blocks(s.h.n, b.block_rows) * 4);
    b.marks = s.h.rl_marks == 1;
    s.row_events.bind(b, s.h.C);
    s.row_events.open(dir + "/rows.bin", false, s.h.n, s.h.ndocs);
    if (!s.row_events)
        throw std::runtime_error("missing row index after build");
}

int main(int argc, char** argv) {
    if (argc == 4 && !strcmp(argv[1], "unpack-column")) {
        if (strcmp(argv[3], "cols") && strcmp(argv[3], "scores"))
            return 1;
        const std::string base = std::string(argv[2]) + "/" + argv[3];
        if (!ColumnFile::packed(base))
            return 1;
        Region data;
        ColumnFile::read(base, data, false);
        if (fwrite(data.p, 1, data.n, stdout) != data.n || fflush(stdout))
            return 1;
        return 0;
    }
    if (argc == 4 && !strcmp(argv[1], "offsets")) {
        Shard s;
        s.dir = argv[2];
        s.read_header(s.dir);
        s.read_docs(true);
        const int fd = open(argv[3], O_CREAT | O_EXCL | O_WRONLY, 0600);
        if (fd < 0)
            throw std::runtime_error("cannot create offsets output");
        u64 n = 0;
        while (n < s.doff.n) {
            const ssize_t done = write(fd, s.doff.p + n, std::min<u64>(64 << 20, s.doff.n - n));
            if (done <= 0) {
                close(fd);
                unlink(argv[3]);
                throw std::runtime_error("failed offsets output");
            }
            n += done;
        }
        if (close(fd)) {
            unlink(argv[3]);
            throw std::runtime_error("failed offsets close");
        }
        return 0;
    }
    if (argc < 3)
        return 1;
    const std::string dir = argv[1];
    omp_set_num_threads(atoi(argv[2]));
    unlink((dir + Shelf::name()).c_str());
    Shard s;
    const bool early = argc == 4 && !strcmp(argv[3], "early");
    if (early)
        open_for_shelf(s, dir);
    else
        s.open(dir, false);
    bool doff = false;
    if (early || (argc == 4 && !strcmp(argv[3], "pack-offsets"))) {
        if (s.logical_doff.size || s.logical_moff.size || (!s.meta_runs && !s.meta_start.plain) || s.sums)
            throw std::runtime_error("offset packing needs unfinalized raw files");
        doff = pack_offsets(dir + "/doff.packed", s.doc_start, s.h.ndocs);
        if (!s.meta_runs)
            pack_offsets(dir + "/moff.packed", s.meta_start.plain, s.h.ndocs + 1);
    }
    // The shelf must match the final bytes, after publication.
    const auto mark = [&](std::vector<const char*> files) {
        if (doff)
            for (auto& name : files)
                if (!strcmp(name, "/doff.bin"))
                    name = "/doff.packed";
        return Shelf::mark(dir, files);
    };
    ShelfWriter w;
    w.begin(Shelf::ROWS, mark(Shard::files()));
    w.take(s.doc_hint);
    w.take(Array<RunLengthBwt::PointerLine>(s.bwt.pointer_lines(s.h.n)));
    if (!s.row_events)
        s.row_events.open(dir + "/rows.bin", false, s.h.n, s.h.ndocs);
    w.take(s.row_events ? s.row_events.first_pieces() : Array<u64>());
    Cols c;
    c.open(dir, false, s.h.ndocs);
    auto fields = Cols::files(dir);
    if (early || (argc == 4 && !strcmp(argv[3], "pack-offsets"))) {
        for (auto& name : fields) {
            if (!strcmp(name, "/cols.bin") && pack_columns(dir + "/cols.cstage", c.r))
                name = "/cols.cstage";
            if (!strcmp(name, "/scores.bin") && pack_columns(dir + "/scores.cstage", c.r2))
                name = "/scores.cstage";
        }
    }
    w.begin(Shelf::FIELDS, mark(fields));
    for (auto& x : c.swarm)
        w.take(Array<u8>(x->p, x->bytes));
    c.made(w);
    Runs r;
    r.open(c, s.doc_start, s.h.n - 1);
    r.made(w, c);
    bool many;
    std::vector<u32> tiny = s.odd_events(true, many);
    tiny.insert(tiny.begin(), many);
    w.take(Array<u32>(std::move(tiny)));
    w.take(Array<u64>(std::vector<u64>{segment_mark(s, c)}));
    w.write(dir);
    return 0;
}
