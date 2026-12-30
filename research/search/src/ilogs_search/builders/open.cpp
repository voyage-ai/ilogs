// ilogs_open SEGMENT THREADS: writes open.bin (index/shelf.hpp), the last file of a segment: it is made from the others
#include "query.hpp"
#include "query/totals.hpp"
using namespace ilogs_search;
int main(int argc, char** argv) {
    if (argc < 3)
        return 1;
    const std::string dir = argv[1];
    omp_set_num_threads(atoi(argv[2]));
    unlink((dir + Shelf::name()).c_str());
    Shard s;
    s.open(dir, false);
    ShelfWriter w;
    w.begin(Shelf::ROWS, Shelf::mark(dir, Shard::files()));
    w.take(s.doc_hint);
    w.take(Array<RunLengthBwt::PointerLine>(s.bwt.pointer_lines(s.h.n)));
    if (!s.row_events)
        s.row_events.open(dir + "/rows.bin", false, s.h.n, s.h.ndocs);
    w.take(s.row_events ? s.row_events.first_pieces() : Array<u64>());
    w.begin(Shelf::FIELDS, Shelf::mark(dir, Cols::files()));
    Cols c;
    c.open(dir, false, s.h.ndocs);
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
