// ilogs_evunique SHARD THREADS: rewrites an ev.bin with one record per node so that each different record is stored
// once (new indexes are written that way by ilogs_heavy)
#include "builders.hpp"
#include <parallel/algorithm>
#include "events.hpp"
using namespace ilogs_search;
int main(int argc, char** argv) {
    if (argc < 3)
        return 1;
    const std::string fn = std::string(argv[1]) + "/ev.bin";
    const int T = atoi(argv[2]);
    omp_set_num_threads(T);
    const double t0 = now();
    Region r;
    r.open_file(fn, true);
    const EvHeader* h = (const EvHeader*)r.p;
    if (h->magic != EV_MAGIC || h->records) {
        fprintf(stderr, "nothing to do\n");
        return 1;
    }
    const uint32_t* a = (const uint32_t*)(r.p + sizeof(EvHeader));
    const EvRec* e = (const EvRec*)(a + (h->nslots + 1) / 2 * 2);
    std::vector<uint32_t> slot(a, a + h->nslots);
    std::vector<EvRec> rec(e, e + h->nnodes);
    const u64 n = h->nnodes;
    unique_records(rec, slot, T);
    if (!write_events(fn, n, rec, slot)) {
        fprintf(stderr, "write failed\n");
        return 1;
    }
    printf("{\"records\": %llu, \"different\": %llu, \"seconds\": %.1f}\n", (unsigned long long)n,
           (unsigned long long)rec.size(), now() - t0);
}
