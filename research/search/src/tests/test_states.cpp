// RxDfa alone, for tests/test_states.py
#include "query/regex/exact.hpp"
#include "query/regex/automata.hpp"
#include <thread>
using namespace ilogs_search;
// so many automata at once, each over the text: returns how many of them give `right`; most: the bytes of all, at most
extern "C" int states_many(const char* prog, size_t m, const u8* p, size_t n, int threads, long right, u64* most) {
    u64 C[257];
    for (int i = 0; i < 257; i++)
        C[i] = i;
    Rx x(std::string(prog, m), C, true);
    std::atomic<int> good{0};
    std::vector<std::unique_ptr<RxDfa>> D;
    std::vector<std::thread> v;
    for (int i = 0; i < threads; i++)
        D.emplace_back(new RxDfa(*x.fw));
    for (int i = 0; i < threads; i++)
        v.emplace_back([&, i] {
            const u64 r = D[i]->find(p, 0, n, n);
            good += (r == ~0ULL ? -1 : (long)r) == right;
        });
    for (auto& t : v)
        t.join();
    *most = 0;
    for (auto& d : D)
        *most += 8 * d->pool.capacity() + 4 * d->tr.capacity() + 160 * d->co.capacity();
    return good;
}
extern "C" long states_find(const char* prog, size_t m, const u8* p, size_t n, u64* bytes, u64* states) {
    u64 C[257];
    for (int i = 0; i < 257; i++)
        C[i] = i;
    Rx x(std::string(prog, m), C, true);
    if (!x.ok || !x.fw)
        return -2;
    RxDfa D(*x.fw);
    const u64 r = D.find(p, 0, n, n);
    *bytes = 4 * (D.tr.capacity() + D.pool.capacity()) + D.co.capacity() * sizeof(RxDfa::Core);
    *states = D.st.size();
    return D.hard ? -3 : r == ~0ULL ? -1 : (long)r;
}
