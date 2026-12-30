// exact.hpp alone, for tests/test_exact.py: does a text hold a match, and where?
#include "query/regex/exact.hpp"
using namespace ilogs_search;
extern "C" {
void* exact_open(const char* prog, size_t n) {
    RxExact* x = new RxExact();
    x->open(std::string(prog, n));
    if (x->ok)
        return x;
    delete x;
    return nullptr;
}
void* exact_walk(void* x) {
    return new RxExact::Walk(*(RxExact*)x);
}
// with states kept from the start and only late, which must agree (-2: they do not)
int exact_match(void* w, const u8* p, size_t n, u64 limit, u64* steps, size_t* at) {
    RxExact::Walk& x = *(RxExact::Walk*)w;
    size_t late[2] = {0, 0};
    x.keep = 32;
    const int a = x.match(p, n, limit, *steps, at ? late : nullptr);
    x.keep = 0;
    const int b = x.match(p, n, limit, *steps, at);
    return a < 0 || b < 0 ? b : a != b || (at && b && (at[0] != late[0] || at[1] != late[1])) ? -2 : b;
}
void exact_close(void* x, void* w) {
    delete (RxExact::Walk*)w;
    delete (RxExact*)x;
}
}
