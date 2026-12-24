// Memory that queries use again. New memory comes in pages of 4 KB: the first touch of each stops in the kernel, and
// there all threads of the process wait for one lock (also for every growth of the heap of a thread), so a count that
// needs 5 MB on 16 threads took 15 ms instead of 2 the first time. So when an index is opened, every helper thread, the
// calling thread and the pool of event sets get their memory at once, and it is not given back to the system between
// queries
#pragma once
#include <malloc.h>
#include <memory>
#include "index/sets.hpp"
namespace ilogs_search {
struct Scratch {
    static void touch(size_t k) {
        std::vector<std::unique_ptr<char[]>> v;
        for (; k; k -= std::min<size_t>(k, 16 << 20)) {
            const size_t m = std::min<size_t>(k, 16 << 20);
            v.emplace_back(new char[m]);
            for (size_t i = 0; i < m; i += 4096)
                ((volatile char*)v.back().get())[i] = 0;
        }
    }  // in pieces below the size that malloc maps on its own
    static void warm(u64 docs, int T = 16) {
        if (!switches().warm)
            return;
        static std::mutex m;
        std::lock_guard<std::mutex> g(m);
        static int have = 0;
        static u64 most = 0;
        if (docs <= most)
            return;
        {
            most = docs;
            std::vector<EvSet::P> v;
            for (int i = 0; i < 8; i++)
                v.push_back(EvSet::get(docs));
        }  // resized: written, so mapped
        T = std::min(T, Crew::cores());
        if (!have) {
            mallopt(M_MMAP_THRESHOLD, 32 << 20);
            mallopt(M_TRIM_THRESHOLD, 512 << 20);
        }
        have = T;
        const size_t k = std::min<size_t>(docs / 8, 16 << 20);  // 5 MB for 39 M events, 40 MB for the caller
        std::atomic<int> in{0};
        const double end = now() + .2;
        parallel(T, [&](int) {
            in++;
            while (in.load() < T && now() < end)
                std::this_thread::yield();
            touch(k);
        });
        touch(std::min<size_t>(8 * k, 128 << 20));  // each waits for the others, so that no thread is left out
    }
};
// Automata of one expression for the threads of a query. Each one grows while it reads, so a thread needs its own, but
// not from nothing: the first one that comes back stays as it is and the others start as copies of it, which takes less
// time than to find its states again; a much larger one takes its place. One thread alone gets the same one back
template <class D> struct Shared {
    std::mutex m;
    std::vector<std::unique_ptr<D>> v;
    std::shared_ptr<const D> first;
    struct Back {
        std::shared_ptr<Shared> p;
        void operator()(D* d) const {
            std::unique_ptr<D> x(d);
            std::lock_guard<std::mutex> g(p->m);
            if (p->first && x->tr.size() > p->first->tr.size() * 3 / 2)
                p->first = std::move(x);
            else
                p->v.push_back(std::move(x));
        }
    };
    typedef std::unique_ptr<D, Back> P;
    template <class N> static P take(const std::shared_ptr<Shared>& s, int T, const N& n) {
        std::shared_ptr<const D> f;
        {
            std::lock_guard<std::mutex> g(s->m);
            auto& v = s->v;
            if (T > 1 && !s->first && !v.empty()) {
                s->first = std::move(v.back());
                v.pop_back();
            }
            if (!v.empty()) {
                D* d = v.back().release();
                v.pop_back();
                return P(d, Back{s});
            }
            f = s->first;
        }
        return P(f ? new D(*f) : new D(n), Back{s});
    }
};
// threads for work that takes so many seconds on one: waking the others takes longer than a little work. ILOGS_SMALL=1:
// always all
static inline int threads_for(double sec, int T) {
    return sec < cost::ONE_THREAD_S && !switches().small ? 1 : T;
}
}  // namespace ilogs_search
