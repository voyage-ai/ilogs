// The test of whole events for the automaton of a segment: where it lets more through than the expression (a back
// reference, an atomic group) or needs too many states, Regex decides
#pragma once
#include <mutex>
#include "query/regex/again.hpp"
#include "query/regex/pcre.hpp"
namespace ilogs_search {
// for one thread. An automaton that is copied for another thread (Shared<RxDfa>) copies its test: the copy starts with
// nothing of its own, since what PCRE2 writes cannot be shared
struct RxLocalTest {
    struct Once {
        std::once_flag read;
        RxAgain again;
    };
    std::shared_ptr<Regex> r;
    std::shared_ptr<Once> o;
    const u64* C;
    std::unique_ptr<Regex::Th> t;
    RxLocalTest(const std::shared_ptr<Regex>& r, const std::shared_ptr<Once>& o, const u64* C) : r(r), o(o), C(C) {}
    RxLocalTest(const RxLocalTest& x) : r(x.r), o(x.o), C(x.C) {}
    bool operator()(const u8* p, u64 n) {
        if (!t) {
            t.reset(new Regex::Th(*r));
            std::call_once(o->read, [&] { o->again.open(*r, C); });
        }
        return !(switches().rx_exact == 1 && o->again.on && !o->again.may(p, n)) && r->test(p, n, *t);
    }
    // makes a test of whole events, one per thread (C: the numbers of the segment's bytes)
    static std::function<std::function<bool(const u8*, u64)>()> tests(const std::shared_ptr<Regex>& r, const u64* C) {
        const auto o = std::make_shared<Once>();
        return [r, o, C] {
            return RxLocalTest(r, o, C);
        };
    }
};
}  // namespace ilogs_search
