// for test_counted.py: the loop for counted repeats (query/regex/gaps.hpp) and the automaton on the same text
#include "query/regex/exact.hpp"
#include "query/regex/automata.hpp"
using namespace ilogs_search;
struct Counted {
    std::unique_ptr<Rx> x;
    std::unique_ptr<RxDfa> D;
    RxGaps g, h;  // h: backwards
    std::unique_ptr<RxNfa> bw;
    std::unique_ptr<RxDfa> B;
    RxGaps::Run r;
    u64 C[257];
};
extern "C" void* counted_open(const char* prog, size_t m) {
    auto o = std::make_unique<Counted>();
    for (int i = 0; i < 257; i++)
        o->C[i] = i;
    o->x.reset(new Rx(std::string(prog, m), o->C, true));
    if (!o->x->ok || !o->x->fw)
        return nullptr;
    o->g.open(o->x->T);
    if (!o->g.on)
        return nullptr;
    o->D.reset(new RxDfa(*o->x->fw));
    const RxTree& T = o->x->T;
    if (!T.holds(T.root, RxTree::BEHIND) && !T.holds(T.root, RxTree::AHEAD))
        o->h.open(T, true);
    if (o->h.on) {
        o->bw = Rx::backward(T, o->C);
        o->B.reset(new RxDfa(*o->bw));
    }
    return o.release();
}
extern "C" void counted_close(void* v) {
    delete (Counted*)v;
}
// the end of the first match to end that begins in [a, e) and ends before z, or -1. far: none begins before it
extern "C" long counted_find(void* v, int loop, const u8* p, size_t a, size_t e, size_t n, size_t z, u64* far) {
    auto& o = *(Counted*)v;
    u64 r = ~0ULL;
#ifdef __AVX512VBMI__
    if (loop) {
        r = o.g.find(o.r, p, a, e, n, z);
        *far = o.r.far;
        return r == ~0ULL ? -1 : (long)r;
    }
#endif
    r = o.D->find(p, a, e, n, z);
    *far = o.D->far;
    return r == ~0ULL ? -1 : (long)r;
}
// where the shortest match that ends at e begins (hits.hpp, Find::back), or e; -1: not for this expression
extern "C" long counted_back(void* v, int loop, const u8* p, size_t e, size_t n) {
    auto& o = *(Counted*)v;
    if (!o.h.on)
        return -1;
    if (loop)
        return (long)o.h.start(o.r, p, e, n);
    RxDfa& d = *o.B;
    const RxNfa& N = d.N;
    u32 s = d.first(e < n ? N.kind(p[e]) : RxNfa::EDGE) & ~RxDfa::FAST;
    for (size_t i = e;; i--) {
        const u32 t = d.to(s, i ? N.cls[p[i - 1]] : N.W);
        if (t == RxDfa::MATCH)
            return (long)i;
        if (t == RxDfa::NO || !i)
            return (long)e;
        s = t & ~RxDfa::FAST;
    }
}
