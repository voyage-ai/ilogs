// Regular expressions on one event (included by query.hpp)
#pragma once
#include <mutex>
namespace fsx {
// ---- PCRE2 (the system's libpcre2-8, loaded when first used)
struct Pcre {
    void* (*compile)(const u8*, size_t, uint32_t, int*, size_t*, void*) = nullptr; int (*jit)(void*, uint32_t) = nullptr; void* (*mdata)(const void*, void*) = nullptr; void* (*mctx)(void*) = nullptr; int (*limit)(void*, uint32_t) = nullptr;
    int (*match)(const void*, const u8*, size_t, size_t, uint32_t, void*, void*) = nullptr; int (*msg)(int, u8*, size_t) = nullptr; void (*code_free)(void*) = nullptr; void (*md_free)(void*) = nullptr; void (*mc_free)(void*) = nullptr;
    static const Pcre& get() {
        static const Pcre p = [] { Pcre x; const char* e = getenv("ILOGS_PCRE2"); void* h = e ? dlopen(e, RTLD_NOW) : nullptr; if (!h) h = dlopen("libpcre2-8.so.0", RTLD_NOW); if (!h) throw std::runtime_error("regular expressions need libpcre2-8.so.0");
            auto f = [&](auto& t, const char* n) { *(void**)&t = dlsym(h, n); if (!t) throw std::runtime_error(std::string("libpcre2-8 lacks ") + n); };
            f(x.compile, "pcre2_compile_8"); f(x.jit, "pcre2_jit_compile_8"); f(x.mdata, "pcre2_match_data_create_from_pattern_8"); f(x.mctx, "pcre2_match_context_create_8"); f(x.limit, "pcre2_set_match_limit_8"); f(x.match, "pcre2_match_8");
            f(x.msg, "pcre2_get_error_message_8"); f(x.code_free, "pcre2_code_free_8"); f(x.md_free, "pcre2_match_data_free_8"); f(x.mc_free, "pcre2_match_context_free_8"); return x; }();
        return p;
    }
};
struct Regex {
    std::string prog; mutable std::once_flag jit;  // prog: the expression for rx.hpp (empty: only PCRE2 can run it)
    void* code = nullptr; mutable std::atomic<u64> gave_up{0};  // events on which the step limit was reached (treated as no match)
    Regex(const std::string& s, bool icase, const std::string& prog = "") : prog(prog) { const Pcre& P = Pcre::get(); int err; size_t at; code = P.compile((const u8*)s.data(), s.size(), (icase ? 8u : 0u) | 0x400u /* multiline */ | 0x10000u /* no start optimization: with it the compiled code of PCRE2 10.39 misses matches of [a-z.]+@[a-z.]+\.[a-z]{2,} */, &err, &at, nullptr);
        if (!code) { u8 b[256] = {}; P.msg(err, b, 256); throw std::runtime_error("regular expression: " + std::string((char*)b) + " at " + std::to_string(at)); } }
    ~Regex() { if (code) Pcre::get().code_free(code); }
    struct Th { void *md, *mc; Th(const Regex& r) { std::call_once(r.jit, [&] { Pcre::get().jit(r.code, 1); }); md = Pcre::get().mdata(r.code, nullptr); mc = Pcre::get().mctx(nullptr); Pcre::get().limit(mc, 2000000); } ~Th() { Pcre::get().md_free(md); Pcre::get().mc_free(mc); } };
    bool test(const u8* p, size_t n, Th& t) const { int r = Pcre::get().match(code, p, n, 0, 0, t.md, t.mc); if (r == -46) r = Pcre::get().match(code, p, n, 0, 0x2000u, t.md, t.mc);  /* the stack of the compiled code is full: without it */ if (r >= 0) return true; if (r != -1) gave_up++; return false; }
};
}  // namespace fsx
