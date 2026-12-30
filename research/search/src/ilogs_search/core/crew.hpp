// Threads that wait for short work, in place of an OpenMP region inside a query. parallel(T, f): f(0) runs on the
// calling thread and f(1), f(2), .. on up to T - 1 others at the same time; every f takes pieces of work from a shared
// counter until none is left. The caller never waits for a helper to wake up: one that comes late finds the work taken,
// so more threads cannot make short work much slower. One set of helpers for the whole process, one per core and tied
// to it: several queries at once share it. Who else computes on these cores can stop a helper for milliseconds in the
// middle of a piece, so
// - a caller that has nothing left to do and waits for a helper that does not run moves it to its own core and sleeps
// until it is done
// - a helper leaves the core on which a caller runs, gives way to anyone while it waits, and is left out for a while
// when others took its core
#pragma once
#include <linux/futex.h>
#include "core/disk.hpp"
#include "core/switches.hpp"
#include <sched.h>
#include <sys/syscall.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#include <atomic>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <functional>
#include <immintrin.h>
#include <mutex>
#include <system_error>
#include <omp.h>
#include <thread>
#include <vector>
namespace ilogs_search {
struct Crew {
    struct Helper;
    struct Job {
        const std::function<void(int)>* f;
        const cpu_set_t* may;
        const std::vector<int>* order;
        std::atomic<int> want, sleepy{0}, next{0}, id{0}, busy{0};
        std::atomic<bool> done{false}, bad{false};
        std::exception_ptr err;
    };  // sleepy: so many are still to be woken up, next: where in order to look for them. done: a thread found no work
        // left
    struct alignas(64) Slot {
        std::atomic<Job*> j{nullptr};
        std::atomic<int> in{0};
    };
    static constexpr int SLOTS =
        16;  // in: helpers that look at the job, busy: that work on it: it stays until they are gone
    struct alignas(128) Helper {
        std::atomic<Slot*> on{nullptr};
        std::atomic<int> asleep{0}, waited{0};
        std::atomic<bool> moved{false};
        std::atomic<double> shy{0};
        int cpu = 0;
        pid_t tid = 0;
        clockid_t clock = 0;
    };
    struct alignas(64) Core {
        std::atomic<double> caller{0};
        std::atomic<Helper*> h{nullptr};
        std::atomic<std::vector<int>*> near{nullptr};
    };  // caller: when a caller was last seen on it
    Slot slot[SLOTS];
    alignas(128) std::atomic<int> epoch{0};
    alignas(128) std::atomic<int> idle{0};
    alignas(128) std::atomic<int> awake{0};
    std::atomic<int> callers{0};
    alignas(128) Core core[CPU_SETSIZE];
    std::mutex m;
    const pid_t pid = getpid();  // epoch: goes up with every job. idle: helpers that are awake and work on nothing
    static Crew& get() {
        static std::atomic<Crew*> c{new Crew};
        Crew* x = c.load();
        if (x->pid != getpid()) {
            Crew* y = new Crew;
            if (c.compare_exchange_strong(x, y))
                x = y;
            else
                delete y;
        }
        return *x;
    }  // a forked process has none of the threads: a new crew
    static constexpr int WAKE = 4;
    static constexpr double SHY = 0.01, LOST = 3e-4;
    inline static const double SPIN =
        switches().spin;  // WAKE: everyone who starts wakes so many others. SPIN: how long a thread waits awake for
                          // more work, as the next step of a query often follows at once; 5 ms cost others their cores
                          // and brought nothing. A thread that saw no time pass for LOST was stopped; SHY: how long it
                          // is left out then, twice as long each time (at most 1 s) while others stop it in every job
    static long stops() {
        rusage r;
        return getrusage(RUSAGE_THREAD, &r) ? 0 : r.ru_nivcsw;
    }  // how often others took the core of the calling thread
    static double sec() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    static void pin(pid_t t, int cpu) {
        cpu_set_t s;
        CPU_ZERO(&s);
        CPU_SET(cpu, &s);
        sched_setaffinity(t, sizeof s, &s);
    }
    template <class A> static void futex(A& a, int op, int v, const timespec* t = nullptr) {
        syscall(SYS_futex, (int*)&a, op, v, t, nullptr, 0);
    }
    static bool& mine() {
        static thread_local bool b = false;
        return b;
    }  // a thread of the crew
    // the cores that the calling thread may use. OMP_PROC_BIND ties it to one of them: then those of all OpenMP places
    static const cpu_set_t* places() {
        static const auto p = [] {
            std::pair<bool, cpu_set_t> r;
            CPU_ZERO(&r.second);
            r.first = omp_get_proc_bind() != omp_proc_bind_false && omp_get_num_places() > 0;
            for (int i = 0; r.first && i < omp_get_num_places(); i++) {
                std::vector<int> v(omp_get_place_num_procs(i));
                omp_get_place_proc_ids(i, v.data());
                for (int x : v)
                    CPU_SET(x, &r.second);
            }
            return r;
        }();
        return p.first ? &p.second : nullptr;
    }
    // socket and physical core of every core; read when the library is loaded, as it takes 2 ms
    inline static const std::vector<std::pair<int, int>> topo = [] {
        const auto num = [](int c, const char* f) {
            char p[96];
            snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/topology/%s", c, f);
            int x = -1;
            if (FILE* h = fopen(p, "r")) {
                if (fscanf(h, "%d", &x) != 1)
                    x = -1;
                fclose(h);
            }
            return x;
        };
        std::vector<std::pair<int, int>> t;
        for (int c = 0, k = (int)sysconf(_SC_NPROCESSORS_CONF); c < std::min(k, CPU_SETSIZE); c++)
            t.push_back({num(c, "physical_package_id"), num(c, "core_id")});
        return t;
    }();
    static int cores() {
        cpu_set_t own;
        const cpu_set_t* may = places();
        if (!may) {
            if (sched_getaffinity(0, sizeof own, &own))
                return 1;
            may = &own;
        }
        return CPU_COUNT(may);
    }
    // the other cores, best first: one thread of each physical core of the same socket, their second threads, the other
    // sockets
    const std::vector<int>& order(int cpu) {
        auto& near = core[cpu].near;
        std::vector<int>* o = near.load();
        if (o)
            return *o;
        std::lock_guard<std::mutex> l(m);
        if ((o = near.load()))
            return *o;
        const int n = (int)topo.size();
        std::vector<std::pair<int, int>> v;
        for (int i = 1; i < n; i++) {
            const int c = (cpu + i) % n;
            int second = topo[c] == topo[cpu];
            for (int k = 1; k < i; k++)
                second += topo[(cpu + k) % n] == topo[c];
            v.push_back({second + 100 * (topo[c].first != topo[cpu].first), c});
        }
        std::stable_sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.first < b.first; });
        o = new std::vector<int>;
        for (auto& x : v)
            o->push_back(x.second);
        near = o;
        return *o;
    }
    Helper* helper(int cpu) {
        auto& a = core[cpu].h;
        Helper* h = a.load();
        if (h)
            return h;
        std::lock_guard<std::mutex> l(m);
        if ((h = a.load()))
            return h;
        h = new Helper;
        h->cpu = cpu;
        h->asleep = 1;
        try {
            std::thread([this, h] {
                h->tid = (pid_t)syscall(SYS_gettid);
                pthread_getcpuclockid(pthread_self(), &h->clock);
                mine() = true;
                pin(0, h->cpu);
                work(*h);
            }).detach();
        } catch (const std::system_error&) {
            delete h;
            return nullptr;
        }
        a = h;
        return h;
    }
    void wake(Job& j) {
        const int n = (int)j.order->size();
        double now = 0;
        for (int k = 0;
             k < WAKE && !j.done.load(std::memory_order_relaxed) && j.sleepy.load(std::memory_order_relaxed) > 0;) {
            const int i = j.next++;
            if (i >= n)
                return;
            const int c = (*j.order)[i];
            if (!CPU_ISSET(c, j.may))
                continue;
            if (!now)
                now = sec();
            if (now - core[c].caller.load(std::memory_order_relaxed) < 1e-3)
                continue;
            Helper* h = helper(c);
            int one = 1;
            if (!h)
                return;
            if (h->shy.load(std::memory_order_relaxed) > now || !h->asleep.load(std::memory_order_relaxed))
                continue;
            if (j.sleepy.fetch_sub(1) <= 0)
                return;
            if (h->asleep.compare_exchange_strong(one, 0)) {
                awake++;
                futex(h->asleep, FUTEX_WAKE_PRIVATE, 1);
                k++;
            }
        }
    }
    bool help(Helper& h) {
        bool any = false;
        for (auto& s : slot) {
            Job* j = s.j.load(std::memory_order_relaxed);
            if (!j)
                continue;
            h.on = &s;
            s.in++;
            j = s.j.load();
            const bool go = j && CPU_ISSET(h.cpu, j->may) && j->want.load(std::memory_order_relaxed) > 0 &&
                            j->want.fetch_sub(1) > 0;
            if (go) {
                j->busy++;
                idle--;
            }
            s.in--;
            if (go) {
                any = true;
                if (j->sleepy.load(std::memory_order_relaxed) > 0)
                    wake(*j);
                try {
                    (*j->f)(++j->id);
                    g_disk.settle();
                } catch (...) {
                    if (!j->bad.exchange(true))
                        j->err = std::current_exception();
                }
                j->done = true;
                idle++;
                j->busy--;
            }
            h.on = nullptr;
            if (h.waited.load())
                futex(h.on, FUTEX_WAKE_PRIVATE, 1);
        }
        return any;
    }
    void work(Helper& h) {
        while (h.asleep.load() == 1)
            futex(h.asleep, FUTEX_WAIT_PRIVATE, 1);
        idle++;
        double last = sec(), end = last + SPIN, rest = 0, away = SHY;
        long stopped = stops();
        for (int e = epoch.load() - 1;;) {
            const auto called = [&](double t) {
                return t - core[h.cpu].caller.load(std::memory_order_relaxed) < 1e-3;
            };
            const int x = epoch.load();
            double t;
            if (x != e) {
                e = x;
                if (help(h)) {
                    last = sec();
                    end = last + SPIN;
                    e--;
                    if (const long n = stops(); n != stopped) {
                        stopped = n;
                        h.shy = last + away;
                        away = std::min(away * 2, 1.0);
                    } else
                        away = SHY;
                    if (!h.moved.load(std::memory_order_relaxed))
                        continue;
                }
            }
            t = sec();
            if (h.moved.load(std::memory_order_relaxed)) {
                h.moved = false;
                h.shy = t + SHY;
                pin(0, h.cpu);
            }
            if (t - last > LOST)
                h.shy = t + SHY;
            last = t;
            if (t < end && h.shy.load(std::memory_order_relaxed) < t && !called(t)) {
                for (int i = 0; i < 16 && epoch.load(std::memory_order_relaxed) == e; i++)
                    _mm_pause();
                if (t > rest) {
                    rest = t + 5e-5;
                    sched_yield();
                }
                continue;
            }  // who waits for this core gets it
            idle--;
            awake--;
            h.asleep = 1;
            int one = 1;
            if (epoch.load() != e && !called(t) && h.shy.load(std::memory_order_relaxed) < t &&
                h.asleep.compare_exchange_strong(one, 0)) {
                awake++;
                idle++;
                continue;
            }
            while (h.asleep.load() == 1)
                futex(h.asleep, FUTEX_WAIT_PRIVATE, 1);
            idle++;
            e = epoch.load() - 1;
            last = sec();
            end = last + SPIN;
        }
    }
    static double used(const Helper& h) {
        timespec t;
        return clock_gettime(h.clock, &t) ? -1 : t.tv_sec + t.tv_nsec * 1e-9;
    }
    // until nobody looks at the job or works on it
    void wait(Slot& s, Job& j) {
        const auto over = [&] {
            return !s.in.load() && !j.busy.load();
        };
        for (int i = 0; i < 100; i++) {
            if (over())
                return;
            _mm_pause();
        }
        double cpu[CPU_SETSIZE], at = 0;
        std::fill(cpu, cpu + topo.size(), -1.0);
        while (!over()) {
            const double t = sec();
            const bool again = t - at < 1;
            at = t;
            for (int c = 0; c < (int)topo.size() && !over(); c++) {
                Helper* h = core[c].h.load();
                if (!h)
                    continue;
                if (h->on.load() != &s) {
                    cpu[c] = -1;
                    continue;
                }
                const double u = used(*h);
                if (again && u >= 0 && u == cpu[c]) {  // it does not run: here it can
                    h->waited++;
                    h->moved = true;
                    pin(h->tid, sched_getcpu());
                    const timespec ms{0, 1000000};
                    for (int i = 0; i < 20 && h->on.load() == &s; i++)
                        futex(h->on, FUTEX_WAIT_PRIVATE, (int)(uintptr_t)&s, &ms);
                    h->waited--;
                }
                cpu[c] = u;
            }
            for (int i = 0; i < 100 && !over(); i++)
                _mm_pause();
        }
    }
    void run(int T, const std::function<void(int)>& f) {
        if (T <= 1) {
            f(0);
            return;
        }
        cpu_set_t own;
        const cpu_set_t* may = places();
        if (!may) {
            if (sched_getaffinity(0, sizeof own, &own)) {
                f(0);
                return;
            }
            may = &own;
        }
        T = std::min({T, CPU_COUNT(may), 256});
        if (T <= 1) {
            f(0);
            return;
        }
        const int me = sched_getcpu();
        if (me < 0 || me >= (int)topo.size()) {
            f(0);
            return;
        }
        const bool user = !mine();
        if (user)
            core[me].caller.store(sec(), std::memory_order_relaxed);
        Job j;
        j.f = &f;
        j.may = may;
        j.order = &order(me);
        j.want = T - 1;
        const int cs = ++callers;
        const int need = std::min(T - 1 - idle.load(), CPU_COUNT(may) - cs - awake.load());
        j.sleepy = need;
        Slot* s = nullptr;
        for (auto& x : slot) {
            Job* no = nullptr;
            if (!x.j.load(std::memory_order_relaxed) && x.j.compare_exchange_strong(no, &j)) {
                s = &x;
                break;
            }
        }
        if (!s) {
            callers--;
            f(0);
            return;
        }  // as many jobs already: no thread is free
        epoch++;
        if (need > 0)
            wake(j);
        std::exception_ptr err;
        try {
            f(0);
        } catch (...) {
            err = std::current_exception();
        }
        j.done = true;
        s->j = nullptr;
        wait(*s, j);
        callers--;
        if (user)
            core[me].caller.store(sec(), std::memory_order_relaxed);
        if (!err && j.bad)
            err = j.err;
        if (err)
            std::rethrow_exception(err);
    }
};
inline void parallel(int T, const std::function<void(int)>& f) {
    Crew::get().run(T, f);
}
// f(a, e, id) for stretches [a, e) of `step` numbers below n, id < T: which thread. As omp parallel for
// schedule(dynamic)
template <class F> void parallel_for(int T, size_t n, size_t step, F f) {
    std::atomic<size_t> nx{0};
    parallel((int)std::min<size_t>(T, (n + step - 1) / step), [&](int id) {
        for (size_t a; (a = nx.fetch_add(step)) < n;)
            f(a, std::min(n, a + step), id);
    });
}
// par(T, n, f): f(i, who) for all i < n on at most T threads, who < T: which of them
template <class F> static inline void par(int T, size_t n, F f) {
    if (T < 2 || n < 2) {
        for (size_t i = 0; i < n; i++)
            f(i, 0);
        return;
    }
    std::atomic<size_t> nx{0};
    parallel((int)std::min<size_t>(T, n), [&](int who) {
        for (size_t i; (i = nx.fetch_add(1)) < n;)
            f(i, who);
    });
}
}  // namespace ilogs_search
