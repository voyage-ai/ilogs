// fsx_newest SHARD THREADS: writes mx.bin (the newest document of every 64 rows) for an index built without it
#include "fsx.hpp"
#include "events.hpp"
int main(int argc, char** argv) {
    if (argc < 3) return 1;
    setenv("FSX_RAW_TEXT", "1", 1);
    const double t0 = fsx::now(); fsx::Shard s; s.open(argv[1], false); const int T = atoi(argv[2]);
    const fsx::u64 b = fsx::write_newest(s, fsx::row_docs(s, T), T);
    printf("{\"newest_bytes\": %llu, \"seconds\": %.1f}\n", (unsigned long long)b, fsx::now() - t0);
}
