// A lock that outlives a query, as that of a cache or a pool. A forked process has only the thread that forked: a lock
// that another thread held at that moment would stay locked in it forever. So all of these locks know each other, and
// the thread that forks holds them all meanwhile (py.cpp). It costs a query nothing. For a lock that belongs to one
// query, whose memory a forked process never uses again, std::mutex is enough
#pragma once
#include <mutex>
#include <thread>
namespace ilogs_search {
class Lock {
    std::mutex m;
    Lock *before = nullptr, *after = nullptr;
    struct All {
        std::mutex m;
        Lock* first = nullptr;
    };
    static All& all() {
        static All* const a = new All;  // never destroyed: locks may be, at the end of the program
        return *a;
    }

public:
    Lock() {
        All& a = all();
        const std::lock_guard<std::mutex> g(a.m);
        after = a.first;
        if (after)
            after->before = this;
        a.first = this;
    }
    ~Lock() {
        All& a = all();
        const std::lock_guard<std::mutex> g(a.m);
        (before ? before->after : a.first) = after;
        if (after)
            after->before = before;
    }
    Lock(const Lock&) = delete;
    void lock() { m.lock(); }
    void unlock() { m.unlock(); }

    // Threads take several of them in any order, so the one that forks never waits for one while it holds others: it
    // gives them all back and tries again
    static void hold_all() {
        for (All& a = all();; std::this_thread::yield()) {
            a.m.lock();
            Lock* x = a.first;
            while (x && x->m.try_lock())
                x = x->after;
            if (!x)
                return;
            for (Lock* y = a.first; y != x; y = y->after)
                y->m.unlock();
            a.m.unlock();
        }
    }
    static void give_back_all() {
        All& a = all();
        for (Lock* x = a.first; x; x = x->after)
            x->m.unlock();
        a.m.unlock();
    }
};
}  // namespace ilogs_search
