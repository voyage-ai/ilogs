// Regular expressions on one event (included by query.hpp)
#pragma once
#include "core/switches.hpp"
#include <immintrin.h>
#include <dlfcn.h>
#include <chrono>
#include <mutex>
#include <functional>
#include <memory>
#include "core/types.hpp"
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
            f(x.msg, "pcre2_get_error_message_8");
            f(x.code_free, "pcre2_code_free_8");
            f(x.md_free, "pcre2_match_data_free_8");
            f(x.mc_free, "pcre2_match_context_free_8");
            return x;
        }();
        return p;
    }
};
// One expression in PCRE2, with a bound on the time of all its events together. The match limit of PCRE2 is no such
// bound: compiled code starts it anew at every byte where a match may begin, and one step may read the whole event.
// So an event gets a first attempt with few steps, then parts(), a few places at a time with a look at the clock
// after each, then timed(), with a clock inside. What parts() takes beyond 10 ms and all of timed() come from a
// budget for the query, ILOGS_REGEX_SECONDS (default 2; threads that do this at the same time share the cost), of
// which one event gets half of what is left. The rest may take 50 ns per byte of text and a few seconds more. Events
// that stay undecided count in gave_up.
struct Regex {
    std::string text, prog;  // prog: the expression for rx.hpp (empty: only PCRE2 can run it)
    uint32_t flags;
    void* code = nullptr;
    mutable void* sliced = nullptr;  // the same for parts()
    mutable void* slow = nullptr;    // and with a call of tick() before each item
    mutable std::once_flag jit, jit_sliced, jit_slow;
    mutable std::atomic<u64> gave_up{0};    // events that could not be decided, treated as no match
    mutable std::atomic<int64_t> spent{0};  // of the budget, nanoseconds
    mutable std::atomic<int> busy{0};       // threads in parts() or timed(): they pay together
    mutable std::atomic<int64_t> over{0};   // what the rest took beyond 50 ns per byte
    static constexpr uint32_t ICASE = 8, AUTO_CALLOUT = 4, OFFSET_LIMIT = 0x800000, NO_JIT = 0x2000;
    // no start optimization: with it the compiled code of PCRE2 10.39 misses matches of [a-z.]+@[a-z.]+\.[a-z]{2,}
    static constexpr uint32_t FLAGS = 0x400 /* multiline */ | 0x10000;
    static constexpr int NOTHING = -1, STOPPED = -37, STACK = -46, LIMIT = -47;  // results of PCRE2
    // FIRST and WORK bound the bytes that a call without a clock can read: places * steps * length (few steps read that
    // far). An event of more than LONG bytes begins with parts()
    static constexpr size_t FIRST = 10000000000, WORK = 1000000000, LONG = 30000;

    static int64_t budget() {
        static const int64_t v = [] {
            return (int64_t)(1e9 * std::max(0.0, switches().regex_seconds));
        }();
        return v;
    }
    static int64_t clock() {
        const auto t = std::chrono::steady_clock::now().time_since_epoch();
        return std::chrono::duration_cast<std::chrono::nanoseconds>(t).count();
    }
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

    void prepare(void*& c, std::once_flag& once, uint32_t more) const {
        std::call_once(once, [&] {
            c = compiled(text, flags | more);
            Pcre::get().jit(c, 1);
        });
    }

    // what one thread needs. part, far: for the attempts with a clock
    struct Th {
        void *md, *mc, *part = nullptr, *far = nullptr;
        size_t steps = 0;
        int64_t over = 0;
        const Regex* r = nullptr;
        int64_t last = 0, end = 0;
        u32 calls = 0;
        Th(const Regex& r) {
            const Pcre& P = Pcre::get();
            std::call_once(r.jit, [&] { P.jit(r.code, 1); });
            md = P.mdata(r.code, nullptr);
            mc = P.mctx(nullptr);
        }
        Th(const Th&) = delete;
        ~Th() {
            const Pcre& P = Pcre::get();
            if (part)
                P.mc_free(part);
            if (far)
                P.mc_free(far);
            P.md_free(md);
            P.mc_free(mc);
        }
    };
    static int tick(void*, void* th) {
        Th& t = *(Th*)th;
        if (++t.calls & 63)
            return 0;
        const int64_t now = clock();
        t.r->spent += (now - t.last) / t.r->busy;
        t.last = now;
        return now < t.end ? 0 : STOPPED;
    }

    bool test(const u8* p, size_t n, Th& t) const {
        const Pcre& P = Pcre::get();
        if (over > 1000000000 + 3 * budget())
            return gave_up++, false;  // even the first attempts take too long
        const u64 t0 = __rdtsc();
        int r = LIMIT;
        if (n <= LONG) {
            const size_t steps = n * n <= FIRST / 20000 ? 20000 : FIRST / n / n + 1;
            if (steps != t.steps)
                P.limit(t.mc, (uint32_t)(t.steps = steps));
            r = P.match(code, p, n, 0, 0, t.md, t.mc);
        }
        int64_t paid = 0;
        const bool again = r < NOTHING;
        if (again) {
            busy++;
            r = parts(p, n, t, paid);
        }
        t.over += (int64_t)(__rdtsc() - t0) / 3 - paid - (int64_t)(1000 + 50 * n);  // in about nanoseconds
        if (std::abs(t.over) > 1000000) {
            over += t.over;
            t.over = 0;
        }
        if (r < NOTHING && r != STOPPED)
            r = timed(p, n, t);
        if (again)
            busy--;
        if (r < NOTHING)
            gave_up++;
        return r >= 0;
    }
    int parts(const u8* p, size_t n, Th& t, int64_t& paid) const {
        const Pcre& P = Pcre::get();
        prepare(sliced, jit_sliced, OFFSET_LIMIT);
        if (!t.part)
            t.part = P.mctx(nullptr);
        const size_t few = std::clamp<size_t>(WORK / 2 / (n + 1) / (n + 1), 1, 64);
        size_t places = few;
        P.limit(t.part, (uint32_t)std::min<size_t>(1000000, WORK / few / (n + 1) + 1));
        const int64_t start = clock(), free = 10000000, most = std::max<int64_t>(0, budget() - spent) / 2;
        int64_t now = start;
        int r = NOTHING;
        for (size_t from = 0; from <= n && r == NOTHING;) {
            P.offset(t.part, from + places - 1);
            r = P.match(sliced, p, n, from, 0, t.md, t.part);
            from += places;
            const int64_t last = now;
            now = clock();
            if (now - start > free + most && r == NOTHING && from <= n)
                r = STOPPED;
            places = now - last < 10000 ? std::min<size_t>(2 * places, 64) : few;
        }
        paid = std::clamp<int64_t>(now - start - free, 0, most);
        if (paid)
            spent += paid / busy;
        return r;
    }
    int timed(const u8* p, size_t n, Th& t) const {
        const Pcre& P = Pcre::get();
        const int64_t left = budget() - spent;
        if (left <= 0)
            return STOPPED;
        prepare(slow, jit_slow, AUTO_CALLOUT);
        if (!t.far) {
            t.far = P.mctx(nullptr);
            P.limit(t.far, ~0u);
            P.callout(t.far, tick, &t);
        }
        t.r = this;
        t.last = clock();
        t.end = t.last + left / 2;
        int r = P.match(slow, p, n, 0, 0, t.md, t.far);
        if (r == STACK)
            r = P.match(slow, p, n, 0, NO_JIT, t.md, t.far);  // the stack of the compiled code is full
        spent += (clock() - t.last) / busy;
        return r;
    }
    // for rx.hpp: makes a test of whole events, one per thread
    static std::function<std::function<bool(const u8*, u64)>()> tests(const std::shared_ptr<Regex>& r) {
        return [r] {
            auto t = std::make_shared<Th>(*r);
            return [r, t](const u8* p, u64 n) {
                return r->test(p, n, *t);
            };
        };
    }
};
}  // namespace ilogs_search
