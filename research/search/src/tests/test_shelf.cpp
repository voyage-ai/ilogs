// In src/, build with g++ -O2 -march=native -std=c++17 -fopenmp -Iilogs_search -I$ZSTD tests/test_shelf.cpp
// $ZSTD/libzstd.a -o /tmp/test_shelf Run /tmp/test_shelf NEW_EMPTY_DIR. No checksums in this synthetic file. The
// ordinary damage tests check sums.bin.
#include "index/shelf.hpp"
#include <fstream>
#include <filesystem>
#include <cassert>
using namespace ilogs_search;
using namespace std;
static vector<u8> read_bytes(const string& file) {
    ifstream stream(file, ios::binary);
    assert(stream);
    return vector<u8>(istreambuf_iterator<char>(stream), {});
}
static void write_bytes(const string& file, const vector<u8>& data) {
    ofstream stream(file, ios::binary | ios::trunc);
    stream.write((const char*)data.data(), data.size());
    stream.close();
    assert(stream);
}
int main(int argc, char** argv) {
    assert(argc == 2);
    const string dir = argv[1], file = dir + Shelf::name();
    if (!filesystem::create_directory(dir))
        return 2;
    const u64 mark = Shelf::mark(dir, {});
    for (u64 n : {0, 1, 64, 1023, 65535, 65536, 65537, 160003, 1048599}) {
        ShelfWriter w;
        vector<vector<u8>> items;
        for (Shelf::Kind k : {Shelf::ROWS, Shelf::FIELDS}) {
            w.begin(k, mark);
            for (u64 i = 0; i < 4; i++) {
                auto& a = items.emplace_back(i == 3 ? n : n % 257);
                if (k == Shelf::FIELDS || i != 3)
                    for (u64 j = 0; j < a.size(); j++)
                        a[j] = (u8)((j >> 2) * 123 + i + k);
                w.take(Array<u8>(a.data(), a.size()));
            }
        }
        w.write(dir);
        auto packed = read_bytes(file);
        const u64 directory = sizeof(Shelf::Head) + items.size() * sizeof(Shelf::Part);
        Shelf::Head h;
        memcpy(&h, packed.data(), sizeof(h));
        assert(h.magic == Shelf::PACKED);
        auto same = [&] {
            for (bool ram : {false, true}) {
                u64 idx = 0;
                for (Shelf::Kind k : {Shelf::ROWS, Shelf::FIELDS}) {
                    Shelf r;
                    assert(r.open(dir, ram, k, {}));
                    for (u64 i = 0; i < 4; i++) {
                        Array<u8> x;
                        if (i % 2)
                            r.take_held(x);
                        else
                            r.take(x);
                        auto& a = items[idx++];
                        assert(x.n == a.size() && equal(x.begin(), x.end(), a.begin()));
                        if (i == 3 && k == Shelf::FIELDS)
                            for (u64 j = 0; j < 64; j++)
                                assert(x.p[x.n + j] == 0);
                    }
                }
            }
        };
        same();
        // Make a legacy file from the same layout, including zero-sized parts.
        vector<u8> legacy(packed.begin(), packed.begin() + directory);
        h.magic = Shelf::MAGIC;
        memcpy(legacy.data(), &h, sizeof(h));
        for (u64 i = 0; i < items.size(); i++) {
            Shelf::Part p;
            memcpy(&p, packed.data() + sizeof(h) + i * sizeof(p), sizeof(p));
            assert(p.bytes == items[i].size() && p.at >= legacy.size() && p.at % 64 == 0);
            legacy.resize(p.at);
            legacy.insert(legacy.end(), items[i].begin(), items[i].end());
        }
        legacy.resize(legacy.size() + 64);
        write_bytes(file, legacy);
        same();
        // Damage independently the first part, second frame offset, and final frame.
        if (n > 65536) {
            for (u64 pos : {(u64)sizeof(h), directory + 8, (u64)packed.size() - 1}) {
                auto damaged = packed;
                if (pos + 1 == packed.size())
                    damaged.pop_back();
                else
                    memset(damaged.data() + pos, 0xff, 8);
                write_bytes(file, damaged);
                for (bool ram : {false, true}) {
                    Shelf r;
                    bool rejected = false;
                    try {
                        r.open(dir, ram, Shelf::FIELDS, {});
                    } catch (const runtime_error&) {
                        rejected = true;
                    }
                    assert(rejected);
                }
            }
        }
    }
    puts("shelf: packed and raw agree on all arrays, malformed directories and truncations rejected");
}
