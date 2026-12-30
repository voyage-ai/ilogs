// The workers that search for a server (serve.hpp): as many as the CPUs and the disk can use, whatever the number of
// segments, as each has all pieces of the machine open. They are threads of a few processes (python/work.hpp), which
// are forked from one that has opened the pieces (serve.py) and share its memory. That one tells the server about the
// processes on a socket (control), and makes a new one for each that dies. One worker is a process of its own: it
// gets the searches of which workers have died twice, so that a search that ends its process does not end others again
// and again. The threads of the server share them: a task is put on the board (board.hpp), where the next idle worker
// takes it. The answer is read there by the thread that the task is of. Each process has a socket that says nothing:
// its end tells either side that the other one has ended.
#pragma once
#include <sys/epoll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>
#include "board.hpp"
#include "core/types.hpp"

namespace ilogs_search::serve {

// Why a piece is missing; of several machines that have it, what the one with the best prospects says
enum Why : u8 {  // WHY of serve.py
    READY = 0,
    DAMAGED,  // its files there are not those that were written, or cannot be opened: no use to ask again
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
    bool off = false;    // nobody waits for it any more
    int slot = -1;       // of the board, while it is there
    bool alone = false;  // workers have died of it
    bool later = false;  // not the first one of a search
    u64 used = 0;        // then: ns that workers have spent on its search,
    u64 order = 0;       // and when that began, as much later as they have: one that takes a minute is not the oldest
    u64 took = 0;        // ns of its worker
    bool waits = false;  // it will mostly wait for the disk: it may be done besides those that use the CPUs
};

class Workers {
public:
    // Short searches are done sooner by as many processes as there are CPUs in turn than by more at once; those that
    // take longer than SLOW (they wait for a disk) must not hold them up, so then more join in
    static constexpr u64 SLOW = 5000000;
    static constexpr u64 MARK = 1ULL << 63;  // in the data of an epoll event: the socket of a process

    Workers(size_t pieces, size_t cpus, Board& board) : board(board), state(pieces), cpus(cpus) {
        for (auto& x : state)
            x = LOADING;
        for (u32 i = Board::SLOTS; i-- > 0;)
            if (const u32 t = i / board.each; t < Board::THREADS)
                threads[t].free.push_back(i);
    }
    Board& board;

    // why a piece of this machine cannot be searched (Why); 0: it can
    u8 why(u32 piece) const {
        const u8 x = state[piece].load(std::memory_order_relaxed);
        if (board.is_damaged(piece))
            return x == CHANGED ? CHANGED : DAMAGED;
        return !nursed && (x == LOADING || (x == READY && !alive)) ? (u8)ENDED : x;
    }
    void all_ready() {  // the simulation has no processes
        for (auto& x : state)
            x = READY;
    }
    // how many more tasks would be begun at once. waits, used: as in Task
    size_t spare(bool waits, u64 used) {
        std::lock_guard<std::mutex> l(mu);
        size_t waiting = 0;
        for (auto& t : threads)
            waiting += t.left;
        const Board::Group g = used > Board::LONG ? Board::REST : Board::SHORT;
        const size_t idle = board.idle(g);
        size_t n = idle - std::min(idle, waiting + board.waiting(g));
        if (!waits && alive > cpus) {
            const size_t m = busy() + waiting;
            n = m < cpus ? std::min(cpus - m, n) : 0;
        }
        return n;
    }
    // the epoll of the thread that also has the control socket
    void join(int epoll) {
        if (ep < 0)
            ep = epoll;
    }

    // Reads what came on the control socket: 'L' age pieces.. (the workers of this age have these pieces), 'C' pieces..
    // (they are not those of the plan), 'W' age kind workers.. with a socket: a process. False: nothing more
    bool control(int fd) {
        std::vector<u32> b(1 << 16);
        alignas(cmsghdr) char c[CMSG_SPACE(sizeof(int))];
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
                epoll_ctl(ep, EPOLL_CTL_DEL, fd, nullptr);
                nursed = false;
            }
            return false;
        }
        std::lock_guard<std::mutex> l(mu);
        if (b[0] == 'L') {
            pieces[b[1]].assign(b.begin() + 2, b.begin() + n / 4);
        } else if (b[0] == 'C') {
            for (ssize_t i = 1; i < n / 4; i++)
                state.at(b[i]) = CHANGED;
        } else if (b[0] == 'W') {
            const cmsghdr* h = CMSG_FIRSTHDR(&m);
            if (!h || h->cmsg_type != SCM_RIGHTS)
                return true;
            Process p;
            memcpy(&p.fd, CMSG_DATA(h), sizeof(int));
            p.age = b[1];
            p.kind = b[2];
            p.workers.assign(b.begin() + 3, b.begin() + n / 4);
            if (p.age > age) {  // it has more pieces than those before it: they end
                age = p.age;
                alive = 0;
                for (u32 x : pieces[age]) {
                    state.at(x) = READY;
                    board.repaired(x, age);
                }
                for (auto& x : processes)
                    shutdown(x.fd, SHUT_WR);
            }
            if (p.age == age)
                alive += p.kind != Board::ANY ? 0 : p.workers.size();
            else
                shutdown(p.fd, SHUT_WR);
            epoll_event e{EPOLLIN, {}};
            e.data.u64 = MARK | (u64)p.fd;
            epoll_ctl(ep, EPOLL_CTL_ADD, p.fd, &e);
            processes.push_back(std::move(p));
        }
        return true;
    }
    // The process with this socket has ended. What it was doing goes back to the threads of the tasks (read)
    void ended(int fd) {
        std::lock_guard<std::mutex> l(mu);
        const auto p = std::find_if(processes.begin(), processes.end(), [&](const Process& x) { return x.fd == fd; });
        if (p == processes.end())
            return;
        for (u32 w : p->workers)
            board.ended(w);
        if (p->age == age && p->kind == Board::ANY)
            alive -= p->workers.size();
        ::close(fd);
        processes.erase(p);
    }

    // These are for the thread that the task is of, and need no lock: a server passes on some 100,000 tasks a second
    void add(std::shared_ptr<Task> t) {
        auto& q = threads[t->thread].queue[t->alone ? Board::ALONE : t->later ? Board::LATER : Board::NOW];
        const auto at = !t->later || t->alone ? q.end() : std::upper_bound(q.begin(), q.end(), t, [](auto& a, auto& b) {
            return a->order < b->order;
        });
        q.insert(at, std::move(t));
    }
    // Puts the tasks of a thread on the board. Returns when to call it again (0: when an answer comes)
    u64 next(u32 thread) {
        Thread& m = threads[thread];
        u64 again = 0;
        for (Board::Line line : {Board::ALONE, Board::NOW, Board::LATER})
            for (auto& q = m.queue[line]; !q.empty(); q.pop_front()) {
                Task& t = *q.front();
                if (t.off)
                    continue;
                if (m.free.size() <= (line == Board::LATER ? board.each / 8 : 0))  // some are left for first tasks
                    break;
                if (!t.alone && !t.waits && alive > cpus) {
                    std::lock_guard<std::mutex> l(mu);
                    if (busy() >= cpus) {
                        again = first + SLOW;
                        break;
                    }
                }
                const u32 i = t.slot = m.free.back();
                m.free.pop_back();
                Board::Slot& x = board.slot(i);
                x.off = false;
                x.took = 0;
                x.waits = t.waits;
                x.age = age.load();
                x.size = x.most = t.frame.size();
                memcpy(board.room(i), t.frame.data(), x.size);
                tasks[i] = q.front();
                board.put(i, line, t.order, t.used);
            }
        if (const u32 n = m.queue[Board::NOW].size() + m.queue[Board::LATER].size(); n != m.left)
            m.left = n;
        return again;
    }
    void cancel(Task& t) {
        t.off = true;
        if (t.slot >= 0)
            board.slot(t.slot).off = true;
    }
    // Calls f(task, answer, its bytes) for what came for this thread. No answer: the worker has died
    template <class F> void read(u32 thread, F f) {
        bool some = false;
        board.done(thread, [&](u32 i) {
            Board::Slot& x = board.slot(i);
            const std::shared_ptr<Task> t = std::move(tasks[i]);
            t->slot = -1;
            t->took = x.took;
            if (!t->off)
                f(*t, (x.state & 7) == Board::DONE ? board.room(i) : nullptr, x.size);
            board.free(i);
            threads[thread].free.push_back(i);
            some = true;
        });
        if (some && alive > cpus)  // there is room for one more, maybe of another thread
            for (u32 t = 0; t < Board::THREADS; t++)
                if (t != thread && threads[t].left)
                    board.call(t);
    }

private:
    struct Process {
        int fd = -1;
        u32 age = 0;
        u32 kind = 0;  // Board::Kind
        std::vector<u32> workers;
    };
    std::mutex mu;
    std::vector<Process> processes;
    struct alignas(64) Thread {
        std::vector<u32> free;                       // slots
        std::deque<std::shared_ptr<Task>> queue[3];  // that are not on the board, by Board::Line
        std::atomic<u32> left{0};                    // but those of ALONE
    };
    Thread threads[Board::THREADS];
    std::shared_ptr<Task> tasks[Board::SLOTS];         // each is of one thread
    std::unordered_map<u32, std::vector<u32>> pieces;  // by age
    std::vector<std::atomic<u8>> state;                // of the pieces
    std::atomic<u32> alive{0};                         // workers of the last age, without that which is alone
    std::atomic<bool> nursed{true};                    // there is a process that makes new ones
    int ep = -1;
    const size_t cpus;
    std::atomic<u32> age{0};
    u64 first = 0;  // when the oldest young search began

    // searches younger than SLOW that use a CPU
    size_t busy() {
        size_t n = board.waiting(Board::SHORT) + board.waiting(Board::REST);
        const u64 now = clock_ns();
        first = now;
        for (auto& p : processes)
            for (u32 w : p.workers)
                if (const auto [since, waits] = board.since(w); since && !waits && now < since + SLOW) {
                    n++;
                    first = std::min(first, since);
                }
        return n;
    }
};

}  // namespace ilogs_search::serve
