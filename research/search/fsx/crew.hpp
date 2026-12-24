// Threads that wait for short work, in place of an OpenMP region inside a query. parallel(T, f): f(0) runs on the calling thread and f(1), f(2), .. on up to T - 1 others at the same time; every f
// takes pieces of work from a shared counter until none is left. The caller never waits for a helper to wake up: one that comes late finds the work taken, so more threads cannot
// make short work much slower. One set of helpers for the whole process: several queries at once share it instead of starting T threads each
#pragma once
#include <linux/futex.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <atomic>
#include <algorithm>
#include <chrono>
#include <exception>
#include <functional>
#include <immintrin.h>
#include <mutex>
#include <omp.h>
#include <thread>
#include <vector>
namespace fsx {
struct Crew {
    struct Job { const std::function<void(int)>* f; int cpu = -1; std::atomic<int> want, busy{0}, id{0}; std::atomic<bool> bad{false}; std::exception_ptr err; };
    struct alignas(64) Slot { std::atomic<Job*> j{nullptr}; std::atomic<int> in{0}; }; static constexpr int SLOTS = 16, WAKE = 4;  // in: helpers that look at the job, busy: that work on it: it stays until they are gone. WAKE: everyone who wakes up wakes so many others
    Slot slot[SLOTS]; alignas(64) std::atomic<int> epoch{0}; alignas(64) std::atomic<int> asleep{0}; std::mutex m; std::atomic<int> threads{0}; const pid_t pid = getpid();  // epoch: goes up with every job
    static Crew& get() { static std::atomic<Crew*> c{new Crew}; Crew* x = c.load(); if (x->pid != getpid()) { Crew* y = new Crew; if (c.compare_exchange_strong(x, y)) x = y; else delete y; } return *x; }  // a forked process has none of the threads: a new crew
    // the cores that the calling thread may use. OMP_PROC_BIND ties it to one of them: then those of all OpenMP places
    static const cpu_set_t* places() { static const auto p = [] { std::pair<bool, cpu_set_t> r; CPU_ZERO(&r.second); r.first = omp_get_proc_bind() != omp_proc_bind_false && omp_get_num_places() > 0; for (int i = 0; r.first && i < omp_get_num_places(); i++) { std::vector<int> v(omp_get_place_num_procs(i)); omp_get_place_proc_ids(i, v.data()); for (int x : v) CPU_SET(x, &r.second); } return r; }(); return p.first ? &p.second : nullptr; }
    static int cores() { if (const cpu_set_t* p = places()) return std::max(1, CPU_COUNT(p)); cpu_set_t s; return sched_getaffinity(0, sizeof s, &s) ? 1 << 10 : std::max(1, CPU_COUNT(&s)); }
    static double sec() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    void wake(int k) { k = std::min(k, asleep.load()); if (k > 0) syscall(SYS_futex, (int*)&epoch, FUTEX_WAKE_PRIVATE, k, nullptr, nullptr, 0); }
    // away: a caller runs on the core of this thread, which leaves it alone
    bool help(bool& away) { bool any = false; away = false; const int me = sched_getcpu(); for (auto& s : slot) { if (!s.j.load(std::memory_order_relaxed)) continue; s.in++; Job* j = s.j.load(); int w = 0; if (j && j->cpu == me) away = true; else if (j && j->want.load() > 0 && (w = j->want.fetch_sub(1)) > 0) j->busy++; s.in--; if (w > 0) { any = true; if (w > 1) wake(std::min(w - 1, WAKE)); try { (*j->f)(++j->id); } catch (...) { if (!j->bad.exchange(true)) j->err = std::current_exception(); } j->busy--; } } return any; }
    inline static const double SPIN = getenv("ILOGS_SPIN") ? atof(getenv("ILOGS_SPIN")) : 5e-3;  // how long a thread waits awake for more work, as long as those of OpenMP do: with 50 us, counts that need several steps took up to twice as long
    void work() { for (;;) { const int e = epoch.load(); bool away; if (help(away)) continue; bool go = false; for (const double t = away ? 0 : sec() + SPIN; !go && sec() < t;) for (int i = 0; i < 16 && !go; i++) { _mm_pause(); go = epoch.load(std::memory_order_relaxed) != e; }  // the next work of a query often follows at once
            if (!go) { asleep++; syscall(SYS_futex, (int*)&epoch, FUTEX_WAIT_PRIVATE, e, nullptr, nullptr, 0); asleep--; } } }
    void run(int T, const std::function<void(int)>& f) {
        if (T > 1) T = std::min({T, cores(), 256}); if (T <= 1) { f(0); return; } if (threads.load() < T - 1) { std::lock_guard<std::mutex> l(m); for (; threads < T - 1; threads++) { static const int pin = getenv("ILOGS_PIN") ? atoi(getenv("ILOGS_PIN")) : 1; cpu_set_t all; if (const cpu_set_t* p = places()) all = *p; else sched_getaffinity(0, sizeof all, &all); if (pin) { std::vector<int> c; int me = 0; const int now = sched_getcpu(); for (int i = 0; i < CPU_SETSIZE; i++) if (CPU_ISSET(i, &all)) { if (i == now) me = (int)c.size(); c.push_back(i); } const int x = c[(me + 1 + threads) % c.size()]; CPU_ZERO(&all); CPU_SET(x, &all); } std::thread([this, all] { sched_setaffinity(0, sizeof all, &all); work(); }).detach(); } }
        Job j; j.f = &f; j.cpu = sched_getcpu(); j.want = T - 1; Slot* s = nullptr; for (auto& x : slot) { Job* no = nullptr; if (!x.j.load(std::memory_order_relaxed) && x.j.compare_exchange_strong(no, &j)) { s = &x; break; } } if (!s) { f(0); return; }  // as many jobs already: no thread is free
        epoch++; wake(std::min(T - 1, WAKE)); std::exception_ptr err; try { f(0); } catch (...) { err = std::current_exception(); }
        s->j = nullptr; for (int i = 0; s->in.load() || j.busy.load(); i++) if (i < 2000) _mm_pause(); else std::this_thread::yield();
        if (!err && j.bad) err = j.err; if (err) std::rethrow_exception(err); }
};
inline void parallel(int T, const std::function<void(int)>& f) { Crew::get().run(T, f); }
// f(a, e, id) for stretches [a, e) of `step` numbers below n, id < T: which thread. As omp parallel for schedule(dynamic)
template <class F> void parallel_for(int T, size_t n, size_t step, F f) { std::atomic<size_t> nx{0}; parallel((int)std::min<size_t>(T, (n + step - 1) / step), [&](int id) { for (size_t a; (a = nx.fetch_add(step)) < n;) f(a, std::min(n, a + step), id); }); }
}  // namespace fsx
