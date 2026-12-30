// The workers that search for a server (serve.hpp): as many as the CPUs and the disk can use, whatever the number of
// segments, as each has all pieces of the machine open. They are threads of a few processes (python/work.hpp), which
// are forked from one that has opened the pieces (serve.py) and share its memory. That one tells the server about the
// workers on a socket (control), and makes a new process for each that dies. One worker is a process of its own: it
// gets the searches of which workers have died twice, so that a search that ends its process does not end others again
// and again. The threads of the server share them: a task goes to any idle one, or waits in one queue. The answer is
// read by the thread that the task is of, so only that one looks at a worker's socket (epoll, once for every task).
#pragma once
#include <sys/epoll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <atomic>
#include <cerrno>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>
#include "core/types.hpp"

namespace ilogs_search::serve {

static inline u64 clock_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000000000ULL + t.tv_nsec;
}

// Why a piece is missing; of several machines that have it, what the one with the best prospects says
enum Why : u8 {  // WHY of serve.py
    READY = 0,
    NO_CONNECTION,
    ENDED,
    NO_REPLY,
    NO_TIME,
    LOADING,
    CHANGED,  // its folder does not have the number of events that the plan says
    LATER = 9  // only from a worker: its time was over before it came to this piece
};

struct Task {
    u32 thread;
    u64 key;
    std::string frame;
    std::atomic<bool> off{false};  // nobody waits for it any more
    bool alone = false;            // workers have died of it
    bool waits = false;            // it will mostly wait for the disk: it may be done besides those that use the CPUs
};

class Workers {
public:
    // Short searches are done sooner by as many processes as there are CPUs in turn than by more at once; those that
    // take longer than SLOW (they wait for a disk) must not hold them up, so then more join in
    static constexpr u64 SLOW = 5000000;
    static constexpr u64 MARK = 1ULL << 63;  // in the data of an epoll event: a worker

    Workers(size_t pieces, size_t cpus) : state(pieces), cpus(cpus) {
        for (auto& x : state)
            x = LOADING;
    }

    // why a piece of this machine cannot be searched (Why); 0: it can
    u8 why(u32 piece) const {
        const u8 x = state[piece].load(std::memory_order_relaxed);
        return !nursed && (x == LOADING || (x == READY && !alive)) ? (u8)ENDED : x;
    }
    void all_ready() {  // the simulation has no processes
        for (auto& x : state)
            x = READY;
    }
    // how many more tasks would be begun at once. waits: as in Task
    size_t spare(bool waits) {
        std::lock_guard<std::mutex> l(mu);
        const size_t waiting = kinds[0].queue.size(), idle = kinds[0].idle.size();
        if (waits)
            return idle - std::min(idle, waiting);
        const size_t n = busy();
        return n + waiting < cpus ? std::min(cpus - n - waiting, idle) : 0;
    }
    void join(int epoll) { epolls.push_back(epoll); }

    // Reads what came on the control socket: 'L' age pieces.. (the workers of this age have these pieces), 'F' pieces..
    // (they cannot be opened), 'C' pieces.. (they are not those of the plan), 'W' id age alone with a socket and a bell,
    // 'D' id (it died). False: nothing more
    bool control(int fd) {
        std::vector<u32> b(1 << 16);
        alignas(cmsghdr) char c[CMSG_SPACE(2 * sizeof(int))];
        iovec v{b.data(), b.size() * 4};
        msghdr m{};
        m.msg_iov = &v;
        m.msg_iovlen = 1;
        m.msg_control = c;
        m.msg_controllen = sizeof c;
        const ssize_t n = recvmsg(fd, &m, MSG_DONTWAIT | MSG_CMSG_CLOEXEC);
        if (n < 0 && errno == EINTR)
            return true;
        if (n <= 0) {
            if (!n) {
                epoll_ctl(epolls[0], EPOLL_CTL_DEL, fd, nullptr);
                nursed = false;
            }
            return false;
        }
        std::lock_guard<std::mutex> l(mu);
        if (b[0] == 'L') {
            pieces[b[1]].assign(b.begin() + 2, b.begin() + n / 4);
        } else if (b[0] == 'F' || b[0] == 'C') {
            for (ssize_t i = 1; i < n / 4; i++)
                state.at(b[i]) = b[0] == 'F' ? ENDED : CHANGED;
        } else if (b[0] == 'W') {
            const cmsghdr* h = CMSG_FIRSTHDR(&m);
            if (!h || h->cmsg_type != SCM_RIGHTS)
                return true;
            auto w = std::make_unique<Worker>();
            memcpy(&w->fd, CMSG_DATA(h), sizeof(int));
            memcpy(&w->bell, CMSG_DATA(h) + sizeof(int), sizeof(int));
            w->id = b[1];
            w->age = b[2];
            w->alone = b[3];
            if (w->age > age) {  // it has more pieces than those before it: they end
                age = w->age;
                for (u32 p : pieces[age])
                    state.at(p) = READY;
                for (auto& k : kinds) {
                    for (u32 i : k.idle)
                        drop(i);
                    k.idle.clear();
                }
            }
            if (w->age < age) {
                w->close();
                return true;
            }
            kinds[w->alone].idle.push_back(w->id);
            all[w->id] = std::move(w);
            alive++;
        } else if (b[0] == 'D') {
            for (auto& k : kinds) {
                const auto i = std::find(k.idle.begin(), k.idle.end(), b[1]);
                if (i != k.idle.end()) {  // else the thread that waits for its answer sees it
                    k.idle.erase(i);
                    drop(b[1]);
                    break;
                }
            }
        }
        return true;
    }

    void add(std::shared_ptr<Task> t) {
        std::lock_guard<std::mutex> l(mu);
        auto& q = kinds[t->alone].queue;
        q.push_back(std::move(t));
    }
    // Gives tasks to idle workers. Returns when to call it again (0: a worker that gets ready does so)
    u64 next() {
        for (;;) {
            std::shared_ptr<Task> t;
            Worker* w = nullptr;
            {
                std::lock_guard<std::mutex> l(mu);
                u64 again = 0;
                for (auto& [queue, idle] : kinds) {
                    while (!queue.empty() && queue.front()->off)
                        queue.pop_front();
                    if (t || queue.empty() || idle.empty())
                        continue;
                    if (!queue.front()->waits && busy() >= cpus) {
                        again = first + SLOW;
                        continue;
                    }
                    t = std::move(queue.front());
                    queue.pop_front();
                    w = all.at(idle.back()).get();
                    idle.pop_back();
                }
                if (!t)
                    return again;
                w->since = clock_ns();
                w->waits = t->waits;
                w->task = t;
                working.push_back(w);
            }
            // from here on until its answer is read the worker is of one thread at a time: this one, then that of the
            // task
            const u32 n = t->frame.size();
            iovec v[2] = {{(void*)&n, 4}, {(void*)t->frame.data(), n}};
            msghdr m{};
            m.msg_iov = v;
            m.msg_iovlen = 2;
            const ssize_t sent = sendmsg(w->fd, &m, MSG_NOSIGNAL | MSG_DONTWAIT);
            if (sent < 0 && (errno == EPIPE || errno == ECONNRESET)) {  // it was dead already: not the task's fault
                std::lock_guard<std::mutex> l(mu);
                working.erase(std::find(working.begin(), working.end(), w));
                drop(w->id);
                kinds[t->alone].queue.push_front(std::move(t));
                continue;
            }
            const u64 one = 1;
            if (write(w->bell, &one, 8) < 0) {  // it cannot be full
            }
            // the rest of a long query: there is room for more when the worker, which now knows of it, has read some
            for (size_t a = std::max<ssize_t>(sent, 0); a < n + 4ULL;) {
                const ssize_t x = a < 4 ? send(w->fd, (const char*)&n + a, 4 - a, MSG_NOSIGNAL)
                                        : send(w->fd, t->frame.data() + a - 4, n + 4 - a, MSG_NOSIGNAL);
                if (x < 0 && errno != EINTR)
                    break;  // it has died: the thread of the task sees it
                a += std::max<ssize_t>(x, 0);
            }
            listen(*w, epolls[t->thread]);
        }
    }
    // What came from worker `id`. 1: its whole answer, 0: only a part of it, -1: it has died, 2: it has died before it
    // read the task, which waits again, -2: not known. The worker is free (or gone) after 1, 2 and -1
    int read(u64 id, std::shared_ptr<Task>& t, std::string& answer) {
        Worker* w;
        {
            std::lock_guard<std::mutex> l(mu);
            const auto i = all.find((u32)id);
            if (i == all.end())
                return -2;
            w = i->second.get();
        }
        char b[1 << 16];
        for (;;) {
            const ssize_t n = recv(w->fd, b, sizeof b, MSG_DONTWAIT);
            const bool unread = n < 0 && errno == ECONNRESET;  // Linux says so when the other end closed with data left
            if (n < 0 && errno == EINTR)
                continue;
            if (n < 0 && errno == EAGAIN) {
                listen(*w, epolls[w->task->thread]);
                return 0;
            }
            if (n > 0)
                w->in.append(b, n);
            u32 len = 0;
            if (w->in.size() >= 4)
                memcpy(&len, w->in.data(), 4);
            const bool whole = n > 0 && w->in.size() >= 4 && w->in.size() - 4 >= len;
            if (n > 0 && !whole)
                continue;
            t = std::move(w->task);
            if (unread) {
                std::lock_guard<std::mutex> l(mu);
                working.erase(std::find(working.begin(), working.end(), w));
                drop(w->id);
                kinds[t->alone].queue.push_front(std::move(t));
                return 2;
            }
            if (whole)
                answer.assign(w->in, 4, len);
            w->in.clear();
            std::lock_guard<std::mutex> l(mu);
            working.erase(std::find(working.begin(), working.end(), w));
            if (whole && w->age == age)
                kinds[w->alone].idle.push_back(w->id);
            else
                drop(w->id);
            return whole ? 1 : -1;
        }
    }

private:
    struct Worker {
        int fd;
        // An eventfd that says that there is a task. When data comes to a socket Linux takes it that the sender is
        // about to sleep and wakes the reader on the same CPU: of 60 workers that got a task at the same time most
        // waited there for each other. After an eventfd each one goes on where it was
        int bell;
        u32 id, age;
        bool alone;
        std::shared_ptr<Task> task;
        u64 since = 0;
        bool waits = false;  // as its task, which is of another thread
        std::string in;
        std::vector<int> heard;  // the epolls that know it
        void close() const {
            ::close(fd);
            ::close(bell);
        }
    };
    std::mutex mu;
    std::unordered_map<u32, std::unique_ptr<Worker>> all;
    struct Kind {
        std::deque<std::shared_ptr<Task>> queue;
        std::vector<u32> idle;
    } kinds[2];  // 1: the worker that is a process of its own
    std::vector<Worker*> working;
    std::unordered_map<u32, std::vector<u32>> pieces;  // by age
    std::vector<std::atomic<u8>> state;                // of the pieces
    std::atomic<u32> alive{0};
    std::atomic<bool> nursed{true};  // there is a process that makes new ones
    std::vector<int> epolls;         // of each thread
    const size_t cpus;
    u32 age = 0;
    u64 first = 0;  // when the oldest young search began

    // searches younger than SLOW that use a CPU
    size_t busy() {
        size_t n = 0;
        if (working.size() < cpus)
            return working.size();
        const u64 now = clock_ns();
        first = now;
        for (auto* w : working)
            if (!w->waits && now < w->since + SLOW) {
                n++;
                first = std::min(first, w->since);
            }
        return n;
    }
    void drop(u32 id) {
        all.at(id)->close();
        all.erase(id);
        alive--;
    }
    static void listen(Worker& w, int epoll) {
        epoll_event e{EPOLLIN | EPOLLONESHOT, {}};
        e.data.u64 = MARK | w.id;
        const bool known = std::find(w.heard.begin(), w.heard.end(), epoll) != w.heard.end();
        if (!known)
            w.heard.push_back(epoll);
        epoll_ctl(epoll, known ? EPOLL_CTL_MOD : EPOLL_CTL_ADD, w.fd, &e);
    }
};

}  // namespace ilogs_search::serve
