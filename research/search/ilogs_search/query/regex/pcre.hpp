// Regular expressions on one event (included by query.hpp)
#pragma once
#include "core/switches.hpp"
#include <immintrin.h>
#include <dlfcn.h>
#include <mutex>
#include <functional>
#include <memory>
#include "core/types.hpp"
#include "query/regex/exact.hpp"
namespace ilogs_search {
// ---- PCRE2 (the system's libpcre2-8, loaded when first used)
struct Pcre {
    void* (*compile)(const u8*, size_t, uint32_t, int*, size_t*, void*) = nullptr;
    int (*jit)(void*, uint32_t) = nullptr;
    void* (*mdata)(const void*, void*) = nullptr;
    void* (*mctx)(void*) = nullptr;
    int (*limit)(void*, uint32_t) = nullptr;
    int (*offset)(void*, size_t) = nullptr;
    int (*callout)(void*, int (*)(void*, void*), void*) = nullptr;
    int (*match)(const void*, const u8*, size_t, size_t, uint32_t, void*, void*) = nullptr;
    size_t* (*ends)(void*) = nullptr;
    int (*msg)(int, u8*, size_t) = nullptr;
    void (*code_free)(void*) = nullptr;
    void (*md_free)(void*) = nullptr;
    void (*mc_free)(void*) = nullptr;
    static const Pcre& get() {
        static const Pcre p = [] {
            Pcre x;
            const char* e = switches().pcre2;
            void* h = e ? dlopen(e, RTLD_NOW) : nullptr;
            if (!h)
                h = dlopen("libpcre2-8.so.0", RTLD_NOW);
            if (!h)
                throw std::runtime_error("regular expressions need libpcre2-8.so.0");
            auto f = [&](auto& t, const char* n) {
                *(void**)&t = dlsym(h, n);
                if (!t)
                    throw std::runtime_error(std::string("libpcre2-8 lacks ") + n);
            };
            f(x.compile, "pcre2_compile_8");
            f(x.jit, "pcre2_jit_compile_8");
            f(x.mdata, "pcre2_match_data_create_from_pattern_8");
            f(x.mctx, "pcre2_match_context_create_8");
            f(x.limit, "pcre2_set_match_limit_8");
            f(x.match, "pcre2_match_8");
            f(x.offset, "pcre2_set_offset_limit_8");
            f(x.callout, "pcre2_set_callout_8");
            f(x.ends, "pcre2_get_ovector_pointer_8");
            f(x.msg, "pcre2_get_error_message_8");
            f(x.code_free, "pcre2_code_free_8");
            f(x.md_free, "pcre2_match_data_free_8");
            f(x.mc_free, "pcre2_match_context_free_8");
            return x;
        }();
        return p;
    }
};
// One expression that the automata cannot decide alone. An event gets a first attempt of PCRE2 with few steps, which is
// enough for most and quicker, except for some expressions (RxExact::best); then exact.hpp
// decides, or, when it cannot run the expression (exact().ok), PCRE2 with a call of
// tick() before each item. Both count steps, never time: what is decided does not depend on how busy the machine is.
// An event that takes more than a billion of them (and a thousand per byte) stays undecided and counts in gave_up, the
// same on every run. A search whose events take more than `most` steps together ends with an error.
struct Regex {
    std::string text, prog;  // prog: the expression for automata.hpp (empty: only PCRE2 can run it)
    uint32_t flags;
    void* code = nullptr;
    mutable void* sliced = nullptr;  // the same, for a match that begins before a given place
    mutable void* slow = nullptr;    // and with a call of tick() before each item
    mutable std::once_flag jit, jit_sliced, jit_slow, once;
    mutable RxExact exact_;
    mutable std::atomic<u64> gave_up{0};  // events that could not be decided, treated as no match
    mutable std::atomic<u64> steps{0};
    u64 most = ~0ULL;
    static constexpr uint32_t ICASE = 8, AUTO_CALLOUT = 4, OFFSET_LIMIT = 0x800000, NO_JIT = 0x2000;
    // no start optimization: with it the compiled code of PCRE2 10.39 misses matches of [a-z.]+@[a-z.]+\.[a-z]{2,}
    static constexpr uint32_t FLAGS = 0x400 /* multiline */ | 0x10000;
    static constexpr int NOTHING = -1, STOPPED = -37, STACK = -46, LIMIT = -47;  // results of PCRE2
    // The match limit of PCRE2 bounds little: compiled code starts it anew at every byte where a match may begin, and
    // one step may read the whole event. So the first attempt gets fewer steps for longer events: NEAR in all where
    // steps are short (what exact.hpp knows, without the best), else FIRST, and none above LONG bytes
    static constexpr size_t NEAR = 200000000, FIRST = 10000000000, LONG = 30000;
    static constexpr u64 TICK = 8;  // a call of tick() takes as long as so many steps

    static void* compiled(const std::string& s, uint32_t flags) {
        const Pcre& P = Pcre::get();
        int err;
        size_t at;
        void* c = P.compile((const u8*)s.data(), s.size(), flags, &err, &at, nullptr);
        if (c)
            return c;
        u8 b[256] = {};
        P.msg(err, b, 256);
        throw std::runtime_error("regular expression: " + std::string((char*)b) + " at " + std::to_string(at));
    }
    Regex(const std::string& s, bool icase, const std::string& prog = "")
        : text(s), prog(prog), flags(FLAGS | (icase ? ICASE : 0)), code(compiled(s, flags)) {}
    Regex(const Regex&) = delete;
    ~Regex() {
        Pcre::get().code_free(code);
        if (sliced)
            Pcre::get().code_free(sliced);
        if (slow)
            Pcre::get().code_free(slow);
    }

    const RxExact& exact() const {
        std::call_once(once, [&] {
            if (!prog.empty() && switches().rx_exact)
                exact_.open(prog);
        });
        return exact_;
    }
    void prepare(void*& c, std::once_flag& once, uint32_t more) const {
        std::call_once(once, [&] {
            c = compiled(text, flags | more);
            Pcre::get().jit(c, 1);
        });
    }

    // what one thread needs. far: for the attempt that counts
    struct Th {
        void *md, *mc, *far = nullptr;
        size_t limit = 0;
        std::unique_ptr<RxExact::Walk> walk;
        u64 steps = 0;  // not yet added to those of all threads
        u64 left = 0;   // of the event, for tick()
        size_t at = 0;  // the place in the event, for tick()
        Th(const Regex& r) {
            const Pcre& P = Pcre::get();
            std::call_once(r.jit, [&] { P.jit(r.code, 1); });
            md = P.mdata(r.code, nullptr);
            mc = P.mctx(nullptr);
        }
        Th(const Th&) = delete;
        ~Th() {
            const Pcre& P = Pcre::get();
            if (far)
                P.mc_free(far);
            P.md_free(md);
            P.mc_free(mc);
        }
    };
    struct Callout {  // pcre2_callout_block
        uint32_t version, number, top, last;
        size_t* groups;
        const u8 *mark, *subject;
        size_t length, start, current;
    };
    static int tick(void* block, void* th) {
        Th& t = *(Th*)th;
        const size_t at = ((const Callout*)block)->current;
        const u64 cost = 1 + (at > t.at ? at - t.at : t.at - at) / 256;  // (an item may read far)
        t.at = at;
        if (t.left < cost)
            return STOPPED;
        t.left -= cost;
        return 0;
    }

    // place: from where to where the match is that PCRE2 finds first
    bool test(const u8* p, size_t n, Th& t, size_t* place = nullptr) const {
        const Pcre& P = Pcre::get();
        const RxExact& own = exact();
        int r = LIMIT;
        if (n <= (own.ok ? 100 * LONG : LONG) && !(own.ok && (own.best || switches().rx_exact == 2))) {
            const size_t limit =
                1 + (own.ok ? std::min<size_t>(2000, NEAR / (n + 1)) : std::min<size_t>(20000, FIRST / (n * n + 1)));
            if (limit != t.limit)
                P.limit(t.mc, (uint32_t)(t.limit = limit));
            r = P.match(code, p, n, 0, 0, t.md, t.mc);
            t.steps += r < NOTHING ? limit : 0;
        }
        const u64 limit = switches().regex_steps ? switches().regex_steps : 1000000000 + 1000 * n;
        const bool by_own = r < NOTHING && own.ok;
        if (by_own) {
            if (!t.walk)
                t.walk.reset(new RxExact::Walk(own));
            const int x = t.walk->match(p, n, limit, t.steps, place);
            r = x < 0 ? STOPPED : x - 1;
        } else if (r < NOTHING)
            r = counted(p, n, t, limit / TICK);
        if (t.steps > 1000000) {
            if ((steps += t.steps) > most)
                throw std::runtime_error(
                    "the regular expression takes too much work on these logs: search for less at a time (where) or "
                    "add a string that the events hold (text)");
            t.steps = 0;
        }
        if (r < NOTHING)
            gave_up++;
        if (r >= 0 && place && !by_own) {
            const size_t* o = P.ends(t.md);
            place[0] = o[0];
            place[1] = std::max(o[0], o[1]);
        }
        return r >= 0;
    }
    int counted(const u8* p, size_t n, Th& t, u64 limit) const {
        const Pcre& P = Pcre::get();
        prepare(slow, jit_slow, AUTO_CALLOUT);
        if (!t.far) {
            t.far = P.mctx(nullptr);
            P.limit(t.far, ~0u);
            P.callout(t.far, tick, &t);
        }
        t.left = limit;
        t.at = 0;
        int r = P.match(slow, p, n, 0, 0, t.md, t.far);
        if (r == STACK)
            r = P.match(slow, p, n, 0, NO_JIT, t.md, t.far);  // the stack of the compiled code is full
        t.steps += TICK * (limit - t.left);
        return r;
    }
};
}  // namespace ilogs_search
