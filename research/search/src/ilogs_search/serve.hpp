// One search over the segments of many machines. The segments are cut into pieces, runs of segments in the order of
// time that one folder of segments holds; a piece is on one or more machines. Every machine runs the same Server:
// asked for some pieces, it asks its own workers or other machines, merges the answers and says which pieces it could
// not reach.
//   waves     Without a count only the newest k events are wanted: the newest pieces are asked first, then ever more
//             older ones, until k are found. What an older piece says cannot change them.
//   machines  A machine is asked with one request for all pieces that it is to search, and merges what it finds.
//   workers   The same goes for a worker: the first task of a search has all pieces of this machine. Most searches are
//             done with them in less than the time that a second message takes. After 0.3 ms a worker begins no other
//             piece, and as many workers as are idle do the rest, in tasks of 2 ms.
//   tree      Of more than `fan` machines, `fan` are asked for all pieces and ask the others.
//   best k    With scores the k-th best so far goes along as the value to beat.
//   replicas  Of the machines that have a piece the one that was fastest of late is asked. When it takes longer than
//             95% of the answers it gets a rival: another one is asked too, and the first whole answer counts. A
//             closed connection does so at once. Who does not answer a PING either is avoided, then given up.
//   damage    A machine whose files of a piece are damaged says so instead of an answer: another one is asked.
//   missing   A piece that no machine answered for is named in the answer, with the reason (Why). Never is one left out
//             in silence. A server answers PINGs while its pieces are still loading, and says so when asked for one.
//   highest   For the best k the highest score that each piece can give may come along: pieces that cannot change the
//             answer any more are not asked, and those with the highest are asked first.
// Each thread of a server has its own connections, queries and epoll, and shares only the workers (workers.hpp) with
// the others; what is written to one connection in one round of the loop goes out in one call. The searches are done by
// other processes, so a slow one never holds up the merging. One that ends its process ends those of
// the same process with it: they are done again (died).
#pragma once
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/epoll.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cerrno>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <thread>
#include <unordered_map>
#include "workers.hpp"

namespace ilogs_search::serve {

// A frame: its length (u32, without itself), then a type and the rest. Numbers as x86 stores them.
enum : u8 { ASK = 1, ANSWER, CANCEL, PING, PONG, STATS };
#pragma pack(push, 1)
struct AskHead {
    u8 type = ASK;
    u64 id = 0;    // chosen by who asks; the answer carries it
    u8 all = 0;    // every piece is needed (counts, groups, scores); 0: only the newest k events
    u8 hop = 0;    // machines passed on the way here
    u16 fan = 16;  // at most so many requests at once from one machine; 0 or 1: no tree
    u16 wave = 1;  // pieces of the first wave; 0: all at once. For a worker: after so many 0.1 ms it begins no piece
    u32 k = 10;
    u32 left_us = 5000000;  // time for the answer
    u64 least = 0;          // events with a lower score are of no use
    u32 lo = 0, hi = 0;     // pieces [lo, hi), or
    u32 listed = 0;         // so many numbers of pieces, ascending, after this head
    u8 highest = 0;         // 1: then as many u64, the highest score of each
    size_t size() const {   // the query, for a worker, comes next
        return sizeof *this + (highest ? 12 : 4) * (size_t)listed;
    }
};
struct Gone {
    u32 piece;
    u8 why;
};
struct AnswerHead {
    u8 type = ANSWER;
    u64 id = 0;
    long long events = 0;                             // -1: not known
    u64 gave_up = 0;                                  // events that an expression could not decide
    u32 asked = 0, sent = 0, rivals = 0;              // searches of a piece, messages between machines, second requests
    u8 as_text = 0;                                   // the expression was searched: 1 as plain text, 2 as grep reads it
    u8 no_field = 0;                                  // no piece has the field to rank or group by; the error says so
    u32 missing = 0, top = 0, groups = 0, error = 0;  // how many follow: Gones, Hits, groups, bytes
    u8 waited = 0;                                    // only from a worker: it mostly waited for the disk
};
struct Hit {  // newer events are higher at the same score
    u64 score;
    u32 piece;
    u64 event;
};
#pragma pack(pop)
static inline bool operator>(const Hit& a, const Hit& b) {
    return a.score != b.score ? a.score > b.score : a.piece != b.piece ? a.piece > b.piece : a.event > b.event;
}
struct Answer {
    AnswerHead h;
    std::vector<Gone> missing;
    std::vector<Hit> top;
    std::unordered_map<std::string, u64> groups;  // on the wire: u32 length, u64 number, the bytes of the value
    std::string error;

    void read(const char* p, size_t n) {
        const char* end = p + n;
        const auto take = [&](void* to, size_t m) {
            if ((size_t)(end - p) < m)
                throw std::runtime_error("an answer is cut off");
            if (m)
                memcpy(to, p, m);
            p += m;
        };
        take(&h, sizeof h);
        if (h.missing > n || h.top > n || h.groups > n || h.error > n)
            throw std::runtime_error("an answer is broken");
        missing.resize(h.missing);
        take(missing.data(), sizeof(Gone) * missing.size());
        top.resize(h.top);
        take(top.data(), sizeof(Hit) * top.size());
        for (u32 i = 0; i < h.groups; i++) {
            u32 m;
            u64 c;
            take(&m, 4);
            take(&c, 8);
            if ((size_t)(end - p) < m)
                throw std::runtime_error("an answer is cut off");
            groups[std::string(p, m)] += c;
            p += m;
        }
        error.resize(h.error);
        take(&error[0], error.size());
    }
    std::string write() {
        h.missing = missing.size();
        h.top = top.size();
        h.groups = groups.size();
        h.error = error.size();
        std::string s((const char*)&h, sizeof h);
        s.append((const char*)missing.data(), sizeof(Gone) * missing.size());
        s.append((const char*)top.data(), sizeof(Hit) * top.size());
        for (auto& [v, c] : groups) {
            const u32 m = v.size();
            s.append((const char*)&m, 4).append((const char*)&c, 8).append(v);
        }
        return s + error;
    }
    // adds the answer of other pieces
    void add(Answer& x, size_t k) {
        h.events = h.events < 0 || x.h.events < 0 ? -1 : h.events + x.h.events;
        h.gave_up += x.h.gave_up;
        h.as_text |= x.h.as_text;
        missing.insert(missing.end(), x.missing.begin(), x.missing.end());
        if (h.no_field && !x.h.no_field) {  // pieces without the field are left out where another one has it
            h.no_field = 0;
            error = x.error;
        } else if (error.empty() && h.no_field == x.h.no_field)
            error = x.error;
        const size_t m = top.size();
        top.insert(top.end(), x.top.begin(), x.top.end());
        std::inplace_merge(top.begin(), top.begin() + m, top.end(), std::greater<Hit>());
        if (top.size() > k)
            top.resize(k);
        if (groups.empty())
            groups.swap(x.groups);
        else
            for (auto& [v, c] : x.groups)
                groups[v] += c;
    }
};

// What the threads of a server share: the plan and the workers
struct Plan {
    std::vector<std::vector<u32>> owners;  // of every piece, the machines that have it
    std::vector<std::vector<u32>> sets;    // the different ones among these
    std::vector<u32> set_of;               // of every piece
    Plan(std::vector<std::vector<u32>> o, size_t machines) : owners(std::move(o)) {
        std::map<std::vector<u32>, u32> number;
        for (auto& v : owners) {
            for (u32 m : v)
                if (m >= machines)
                    throw std::runtime_error("a piece is on a machine without an address");
            const auto [i, fresh] = number.emplace(v, (u32)sets.size());
            if (fresh)
                sets.push_back(v);
            set_of.push_back(i->second);
        }
    }
    bool has(u32 machine, u32 piece) const {
        const auto& v = owners[piece];
        return std::find(v.begin(), v.end(), machine) != v.end();
    }
};

class Server {
public:
    static constexpr u64 MS = 1000000, LATE = 20 * MS, LOST = 1000 * MS;  // how long a machine owes a PONG
    static constexpr size_t LARGEST = 1 << 28;                            // bytes of a frame
    // 0.1 ms: how long a worker may begin new pieces, for the first task of a search and for those after it
    static constexpr u16 FIRST = 3, THEN = 20;
    static constexpr u32 DEATHS = 24;  // of workers, for one search
    static constexpr size_t FEW = 8;   // so few pieces are asked at once
    static constexpr double RIVALS = .05;       // of all requests may be second ones to machines that are only slow,
    static constexpr double MOST_RIVALS = 100;  // and so many at once after a time with fewer
    static constexpr u64 SPOILED = 10000 * MS;  // so long a machine is not asked for a piece that it said is damaged

    // me: the number of this machine; where: the address of every machine; listening: a socket, control: that of
    // workers.hpp (-1: another thread has them); threads: all of this server, this one too
    Server(u32 me, const std::vector<sockaddr_in>& where, const Plan& plan, std::string token, Workers& workers,
           std::vector<Server*>& threads, int listening, int control)
        : me(me), machines(where.size()), plan(plan), token(std::move(token)), workers(workers), threads(threads),
          thread(threads.size()), listening(listening), control(control), group_of(where.size(), -1) {
        for (size_t i = 0; i < where.size(); i++)
            machines[i].at = where[i];
        ep = epoll_create1(EPOLL_CLOEXEC);
        inbox = workers.board.bell(thread);
        if (listening >= 0)
            fcntl(listening, F_SETFL, O_NONBLOCK);
        for (int fd : {listening, control, inbox})
            if (fd >= 0)
                watch(fd);
        threads.push_back(this);
        workers.join(ep);
    }
    virtual ~Server() = default;

    // T threads that pass the messages on; cpus: so many short searches at the same time. Does not return
    static void serve(u32 me, const std::vector<sockaddr_in>& where, std::vector<std::vector<u32>> owners,
                      const std::string& token, int listening, int control, int T, size_t cpus, Board& board) {
        const Plan plan(std::move(owners), where.size());
        Workers workers(plan.owners.size(), cpus, board);
        std::vector<Server*> threads;
        std::vector<std::unique_ptr<Server>> all;
        for (int i = 0; i < std::max(1, T); i++)
            all.emplace_back(
                new Server(me, where, plan, token, workers, threads, i ? -1 : listening, i ? -1 : control));
        for (size_t i = 1; i < all.size(); i++)
            std::thread([&s = *all[i]] { s.run(); }).detach();
        all[0]->run();
    }

    void run() {
        std::vector<epoll_event> ev(4096);
        std::vector<int> came;
        for (;;) {
            timespec t{1, 0};
            if (!timers.empty()) {
                const u64 n = clock_ns(), at = timers.begin()->first, d = at > n ? std::min(at - n, 1000 * MS) : 0;
                t = {(time_t)(d / 1000000000), (long)(d % 1000000000)};
            }
            const u64 before = clock_ns();
            if (!workers.board.sleep(thread))
                t = {0, 0};
            const int n = epoll_pwait2(ep, ev.data(), (int)ev.size(), &t, nullptr);
            workers.board.awake(thread);
            const bool all = n >= 0 && n < (int)ev.size();  // else more is waiting, or a signal came first
            for (int i = 0; i < n; i++) {
                if (ev[i].data.u64 & Workers::MARK) {
                    workers.ended((int)(ev[i].data.u64 & ~Workers::MARK));
                    continue;
                }
                const int fd = (int)ev[i].data.u64;
                if (fd == listening)
                    welcome();
                else if (fd == control) {
                    while (workers.control(fd)) {
                    }
                    work();
                } else if (fd == inbox) {
                    u64 x;
                    if (::read(inbox, &x, 8) == 8) {
                        std::lock_guard<std::mutex> l(mu);
                        came.swap(arrivals);
                    }
                    for (int c : came)
                        greet(c);
                    came.clear();
                } else if (fd < (int)conns.size() && conns[fd]) {
                    if (ev[i].events & (EPOLLIN | EPOLLHUP | EPOLLERR))
                        receive(fd);
                    if (conns[fd] && ev[i].events & EPOLLOUT)
                        flush(fd);
                }
            }
            from_workers();
            if (all)
                polled = before;  // not sooner: reading them can already lead to a judgement
            // what is late is judged only when all that came in has been read: this process may have been held up
            // itself
            for (u64 now = clock_ns(); all && !timers.empty() && timers.begin()->first <= now;) {
                auto f = std::move(timers.begin()->second);
                timers.erase(timers.begin());
                f();
            }
            for (size_t i = 0; i < unsent.size(); i++)  // grows when a connection breaks
                if (conns[unsent[i]])
                    flush(unsent[i]);
            unsent.clear();
            for (u32 m : pings)  // the time counts from when the PING is out
                if (machines[m].pinged)
                    machines[m].pinged = clock_ns();
            pings.clear();
        }
    }

protected:
    struct Conn {
        u64 serial;          // file numbers are used again: this tells an old connection from a new one
        bool known = false;  // has shown the token, or is ours
        int machine = -1;    // the other end, if it is a machine that we ask; else who asks us
        std::string in, out;
        size_t sent = 0;
        bool waiting = false, full = false;  // in unsent; the socket takes no more for now
    };
    struct Machine {
        sockaddr_in at;
        int fd = -1;
        u32 open = 0;        // requests without an answer
        double took = 0;     // ns for a request, per piece (WITH more), a mean of the last ones
        u64 pinged = 0;      // since when it owes a PONG
        bool lost = false;   // has owed it for too long, on this connection or the one before
        bool again = false;  // connected anew because it was lost
        u64 closed = 0;      // until when no new connection is tried
    };
    static constexpr double WITH = 8;
    struct Part {  // pieces asked for with one request, without an answer so far
        std::vector<u32> pieces;
        std::vector<u32> tried;
        std::vector<u64> open;  // keys of `sent`
        bool rival = false;
        bool direct = true;               // the machine has all the pieces; else it asks others, and what is missing is
                                          // missing
        bool alone = false;               // for the worker that is a process of its own
        u8 why = 0;                       // it has no answer yet
        std::unique_ptr<Answer> partial;  // with missing pieces, while a rival is still out
        std::vector<std::pair<u32, std::vector<u32>>> said;  // who has answered, and which pieces it did not search
    };
    typedef std::map<u32, Part, std::greater<u32>> Parts;  // by their newest piece, newest first
    typedef std::multimap<u64, std::function<void()>> Timers;
    struct Job {
        int fd;
        u64 serial, start, end, waved;
        AskHead h;
        std::string query;
        std::vector<u32> pieces;                // ascending; those of the waves so far are cut off
        std::vector<std::pair<u64, u32>> best;  // or these: (highest score, piece), ascending
        Parts parts;
        size_t wave = 0, size = 0, seen = 0;  // parts and pieces of this wave; pieces so far
        u32 deaths = 0;
        u64 used = 0;          // ns of the workers of this machine so far
        Timers::iterator due;  // the timer of its end; timers.end(): it is over
        bool hurry = false;    // the few last parts of the wave have got their timer
        // another server wants only pieces of ours: they are searched here, and rivals are its business
        bool here = false;
        Answer a;
    };
    struct Sent {
        u64 job = 0;
        u32 part = 0;
        u32 machine = 0;  // this one: a worker of ours
        u64 at = 0;
        std::shared_ptr<Task> task;
    };

    const u32 me;
    std::vector<Machine> machines;
    const Plan& plan;
    const std::string token;
    Workers& workers;
    std::vector<Server*>& threads;
    const size_t thread;
    const int listening, control;
    int ep, inbox;
    std::mutex mu;  // of arrivals: connections that another thread has accepted for this one
    std::vector<int> arrivals;
    size_t accepted = 0;
    std::vector<std::unique_ptr<Conn>> conns;  // by file number
    std::vector<int> unsent;
    std::vector<u32> pings;  // machines that get a PING in this round
    std::unordered_map<u64, std::unique_ptr<Job>> jobs;
    std::map<std::pair<int, u64>, u64> asked;  // (connection, id of who asks) -> job
    std::unordered_map<u64, Sent> sent;
    Timers timers;
    std::vector<int> group_of;  // of a machine, while place() works
    u64 serial = 0, turn = 0;
    u64 polled = 0;        // what came in before this time has been read. This process may have been held up since
    bool working = false;  // work() will be called
    double usual[2] = {5e6, 20e6};  // 95% of the answers for one piece, for several, come within so many ns
    double budget = 10;             // rivals that may be sent, so that they never pile up
    std::unordered_map<u32, std::vector<std::pair<u32, u64>>> spoiled;  // piece: (machine, until when)

    Timers::iterator at(u64 t, std::function<void()> f) { return timers.emplace(t, std::move(f)); }
    static bool in(const std::vector<u32>& v, u32 x) { return std::find(v.begin(), v.end(), x) != v.end(); }

    // ---- connections
    void watch(int fd) {
        epoll_event e{EPOLLIN, {}};
        e.data.u64 = fd;
        epoll_ctl(ep, EPOLL_CTL_ADD, fd, &e);
    }
    Conn& open(int fd) {
        fcntl(fd, F_SETFL, O_NONBLOCK);
        if (fd >= (int)conns.size())
            conns.resize(fd + 1);
        conns[fd].reset(new Conn());
        conns[fd]->serial = ++serial;
        watch(fd);
        return *conns[fd];
    }
    // Who does not show the token soon is sent away: silent strangers would use up the file numbers
    void greet(int fd) {
        const u64 was = open(fd).serial;
        at(clock_ns() + 5000 * MS, [this, fd, was] {
            if (conns[fd] && conns[fd]->serial == was && !conns[fd]->known)
                close(fd);
        });
    }
    void welcome() {  // the threads take the connections in turn
        for (int fd; (fd = accept4(listening, nullptr, nullptr, SOCK_CLOEXEC)) >= 0;) {
            const int one = 1;
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
            Server& s = *threads[accepted++ % threads.size()];
            if (&s == this) {
                greet(fd);
                continue;
            }
            std::lock_guard<std::mutex> l(s.mu);
            s.arrivals.push_back(fd);
            const u64 x = 1;
            if (::write(s.inbox, &x, 8) < 0) {  // it is full: the thread wakes up anyway
            }
        }
    }
    void write(int fd, const void* p, size_t n, const void* q = nullptr, size_t m = 0) {
        Conn& c = *conns[fd];
        const u32 len = n + m;
        c.out.append((const char*)&len, 4).append((const char*)p, n);
        if (m)
            c.out.append((const char*)q, m);
        if (!c.waiting && !c.full) {
            c.waiting = true;
            unsent.push_back(fd);
        }
    }
    void flush(int fd) {
        Conn& c = *conns[fd];
        c.waiting = false;
        while (c.sent < c.out.size()) {
            const ssize_t n = send(fd, c.out.data() + c.sent, c.out.size() - c.sent, MSG_NOSIGNAL);
            if (n < 0 && errno == EINTR)
                continue;
            if (n < 0 && errno != EAGAIN && errno != ENOTCONN)
                return close(fd);
            if (n < 0)
                break;
            c.sent += n;
        }
        const bool full = c.sent < c.out.size();
        if (!full) {
            c.out.clear();
            c.sent = 0;
        }
        if (full != c.full) {
            c.full = full;
            epoll_event e{EPOLLIN | (full ? EPOLLOUT : 0u), {}};
            e.data.fd = fd;
            epoll_ctl(ep, EPOLL_CTL_MOD, fd, &e);
        }
    }
    void close(int fd) {
        const std::unique_ptr<Conn> c = std::move(conns[fd]);
        ::close(fd);
        if (c->machine >= 0) {
            Machine& m = machines[c->machine];
            m.fd = -1;
            m.pinged = 0;
            m.lost = m.again = false;
            m.closed = clock_ns() + 500 * MS;
            std::vector<u64> lost;
            for (auto& [key, s] : sent)
                if ((int)s.machine == c->machine)
                    lost.push_back(key);
            for (u64 key : lost)
                fail(key, NO_CONNECTION);
            return;
        }
        std::vector<u64> gone;  // nobody waits for these any more
        for (auto i = asked.lower_bound({fd, 0}); i != asked.end() && i->first.first == fd; ++i)
            gone.push_back(i->second);
        for (u64 j : gone)
            end(j, false);
    }
    void receive(int fd) {
        char b[1 << 16];
        const u64 was = conns[fd]->serial;
        for (;;) {
            const ssize_t n = recv(fd, b, sizeof b, 0);
            if (n < 0 && errno == EINTR)
                continue;
            if (n < 0 && errno == EAGAIN)
                return;
            if (n <= 0)
                return close(fd);
            if (const int m = conns[fd]->machine; m >= 0) {  // it lives
                machines[m].pinged = 0;
                machines[m].lost = false;
            }
            conns[fd]->in.append(b, n);
            std::string in = std::move(conns[fd]->in);
            conns[fd]->in.clear();
            size_t p = 0;
            while (in.size() - p >= 4) {
                u32 len;
                memcpy(&len, &in[p], 4);
                if (len > (conns[fd]->known ? LARGEST : 256) || !len)
                    return close(fd);
                if (in.size() - p - 4 < len)
                    break;
                try {
                    frame(fd, in.data() + p + 4, len);
                } catch (const std::exception&) {  // not of this protocol
                    if (conns[fd] && conns[fd]->serial == was)
                        close(fd);
                    return;
                }
                if (!conns[fd] || conns[fd]->serial != was)
                    return;
                p += 4 + len;
            }
            conns[fd]->in.assign(in, p, std::string::npos);
            if (n < (ssize_t)sizeof b)
                return;
        }
    }
    void frame(int fd, const char* p, size_t n) {
        Conn& c = *conns[fd];
        if (!c.known) {  // the first frame of a connection is the token
            u8 other = n != token.size();
            for (size_t i = 0; i < n && i < token.size(); i++)
                other |= p[i] ^ token[i];
            if (other)
                return close(fd);
            c.known = true;
            return;
        }
        u64 id = 0;
        if (n >= 9)
            memcpy(&id, p + 1, 8);
        if (*p == ASK || *p == CANCEL)
            arrived(fd, std::string(p, n));
        else if (*p == ANSWER)
            take(id, p, n);
        else if (*p == PING) {
            const u8 t = PONG;
            write(fd, &t, 1);
        } else if (*p == STATS) {
            rusage r;
            getrusage(RUSAGE_SELF, &r);
            struct {
                u8 type = STATS;
                double cpu;
            } __attribute__((packed)) x;
            x.cpu = r.ru_utime.tv_sec + r.ru_stime.tv_sec + 1e-6 * (r.ru_utime.tv_usec + r.ru_stime.tv_usec);
            write(fd, &x, sizeof x);
        }
    }
    // a connection to machine m, or -1
    int reach(u32 m) {
        Machine& x = machines[m];
        if (x.fd >= 0 || clock_ns() < x.closed)
            return x.fd;
        const int fd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0), one = 1;
        if (fd < 0)
            return -1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);  // its own port never keeps a server from starting
        sockaddr_in own{};
        socklen_t size = sizeof own;
        // Where nobody listens the system can give this socket the very port that it asks: it would talk to itself
        if ((connect(fd, (const sockaddr*)&x.at, sizeof x.at) && errno != EINPROGRESS) ||
            (!getsockname(fd, (sockaddr*)&own, &size) && own.sin_port == x.at.sin_port &&
             own.sin_addr.s_addr == x.at.sin_addr.s_addr)) {
            ::close(fd);
            x.closed = clock_ns() + 500 * MS;
            return -1;
        }
        Conn& c = open(fd);
        c.known = true;
        c.machine = m;
        x.fd = fd;
        write(fd, token.data(), token.size());
        return fd;
    }
    // 0: as far as known well, 1: late with its PONG, 2: lost
    int health(u32 m) {
        Machine& x = machines[m];
        const u64 now = clock_ns(), owes = x.pinged && polled > x.pinged ? polled - x.pinged : 0;
        x.lost |= owes > LOST;
        if (owes > 5 * LOST)  // the machine may be back, but not this connection: a new one, lost until its PONG comes
            at(now, [this, m, fd = x.fd] {
                Machine& x = machines[m];
                if (x.fd != fd || !x.lost)
                    return;
                close(fd);
                x.closed = 0;
                x.lost = x.again = reach(m) >= 0;
                ping(m);
            });
        return (x.fd < 0 && now < x.closed) || x.lost ? 2 : owes > LATE;
    }
    // why nothing comes from a lost machine
    u8 silence(u32 m) const {
        tcp_info t{};
        socklen_t n = sizeof t;
        const int fd = machines[m].fd;
        const bool open = fd >= 0 && !getsockopt(fd, IPPROTO_TCP, TCP_INFO, &t, &n) &&
                          (t.tcpi_state != TCP_SYN_SENT || machines[m].again);
        return open ? NO_REPLY : NO_CONNECTION;
    }
    void ping(u32 m) {
        const u8 t = PING;
        if (machines[m].fd < 0 || machines[m].pinged)
            return;
        machines[m].pinged = clock_ns();
        pings.push_back(m);
        write(machines[m].fd, &t, 1);
    }

    // ---- a query
    virtual void arrived(int fd, std::string s) { start(fd, s); }  // the simulation adds the time of a network
    void start(int fd, const std::string& s) {
        if (s[0] == CANCEL) {
            u64 x = 0;
            memcpy(&x, &s[1], std::min<size_t>(8, s.size() - 1));
            const auto i = asked.find({fd, x});
            if (i != asked.end())
                end(i->second, false);
            return;
        }
        std::unique_ptr<Job> j(new Job());
        if (s.size() < sizeof j->h)
            throw std::runtime_error("a request is cut off");
        memcpy(&j->h, s.data(), sizeof j->h);
        const size_t lists = j->h.size();
        if (s.size() < lists || (j->h.highest && !j->h.listed))  // scores go with a list only
            throw std::runtime_error("a request is cut off");
        if (j->h.listed) {
            j->pieces.resize(j->h.listed);
            memcpy(j->pieces.data(), &s[sizeof j->h], 4 * j->pieces.size());
        } else
            for (u32 i = j->h.lo; i < j->h.hi && i < plan.owners.size(); i++)
                j->pieces.push_back(i);
        for (size_t i = 0; i < j->pieces.size(); i++)
            if (j->pieces[i] >= plan.owners.size() || (i && j->pieces[i] <= j->pieces[i - 1]))
                throw std::runtime_error("no such pieces");
        if (j->h.highest) {
            for (size_t i = 0; i < j->pieces.size(); i++) {
                u64 x;
                memcpy(&x, &s[sizeof j->h + 4 * j->pieces.size() + 8 * i], 8);
                j->best.push_back({x, j->pieces[i]});
            }
            std::sort(j->best.begin(), j->best.end());
            j->pieces.clear();
        }
        j->query = s.substr(lists);
        j->here = j->h.hop && std::all_of(j->pieces.begin(), j->pieces.end(), [&](u32 p) { return plan.has(me, p); });
        j->fd = fd;
        j->serial = conns[fd]->serial;
        j->start = clock_ns();
        j->end = j->start + j->h.left_us * 1000ULL;
        j->a.h.no_field = 1;
        const u64 id = ++serial;
        asked[{fd, j->h.id}] = id;
        Job& x = *(jobs[id] = std::move(j));
        x.due = at(x.end, [this, id] {
            jobs.at(id)->due = timers.end();
            end(id, true);
        });
        wave(id, x);
    }
    // asks the next pieces: the newest first, or those with the highest scores
    void wave(u64 id, Job& j) {
        const size_t k = j.h.k, found = j.a.top.size();
        if (k && found == k)  // what is left out can only give worse ones
            j.best.erase(j.best.begin(), std::lower_bound(j.best.begin(), j.best.end(),
                                                          std::make_pair(j.a.top[k - 1].score, j.a.top[k - 1].piece)));
        const size_t rest = j.pieces.size() + j.best.size();
        if (!rest)
            return end(id, true);
        size_t n = rest;
        int first = -1;
        if (j.h.wave && !j.seen) {
            n = std::min<size_t>(j.h.wave, rest);
            if (!j.h.all && !j.h.highest && rest <= FEW && rest < plan.owners.size())
                n = rest;  // the bits of the segments left only these: a rare string, so the others will be asked too
            if (!j.h.all && !j.h.highest && n < rest) {
                // The machine that gets the newest piece also gets those before it that it has: it searches them one
                // after the other until k events are found, so it costs nothing to name them
                u8 why = 0;
                first = choose(plan.owners[j.pieces.back()], {}, false, why);
                while (first >= 0 && n < rest && n < 4096 && plan.has(first, j.pieces[rest - n - 1]))
                    n++;
            }
        } else if (j.h.wave && j.h.highest)
            n = 4 * j.size;
        else if (j.h.wave && !j.h.all)  // twice what should hold the others, by what the pieces so far held
            n = std::max(4 * j.size, std::min(32 * j.size, 2 * j.seen * (k - found) / std::max<size_t>(found, 1)));
        n = std::min(n, rest);
        std::vector<u32> now;
        if (j.h.highest) {
            for (size_t i = rest - n; i < rest; i++)
                now.push_back(j.best[i].second);
            std::sort(now.begin(), now.end());
            j.best.resize(rest - n);
        } else {
            now.assign(j.pieces.end() - n, j.pieces.end());
            j.pieces.resize(rest - n);
        }
        j.size = n;
        j.seen += n;
        j.waved = clock_ns();
        j.hurry = false;
        j.wave = 0;
        place(id, j, now, {}, 0, first);
        at(j.waved + (u64)usual[n > j.wave], [this, id] { check(id); });
        settle(id);
    }
    // Of these machines the one to ask: the healthiest, then by the time that a piece should take; -1: none is left.
    // why: the best prospects of those that cannot be asked
    int choose(const std::vector<u32>& of, const std::vector<u32>& tried, bool not_me, u8& why) {
        int best = -1;
        std::pair<int, double> least{2, 0};
        for (size_t i = 0, first = ++serial; i < of.size(); i++) {
            const u32 m = of[(i + first) % of.size()];
            if (m == me && not_me)
                continue;
            Machine& x = machines[m];
            // a machine that gets other pieces of the same search anyway saves a message
            const std::pair<int, double> y{health(m), x.took * (1 + x.open) * (group_of[m] >= 0 ? .5 : 1)};
            if (y.first == 2)
                why = std::max(why, silence(m));
            else if (m != me && x.fd < 0 && in(tried, m))  // its connection ended a while ago: no longer `closed`
                why = std::max<u8>(why, NO_CONNECTION);
            if (y.first == 2 || in(tried, m))
                continue;
            if (best >= 0)  // who is passed over is slowly forgiven, and so tried again
                machines[y < least ? best : m].took *= .98;
            if (best < 0 || y < least) {
                best = m;
                least = y;
            }
        }
        return best;
    }
    // Adds the machines that said a short time ago that their copy of this piece is damaged; are there any?
    bool avoid(u32 piece, std::vector<u32>& to) {
        const auto i = spoiled.find(piece);
        if (i == spoiled.end())
            return false;
        auto& v = i->second;
        const u64 now = clock_ns();
        v.erase(std::remove_if(v.begin(), v.end(), [&](auto& x) { return x.second <= now; }), v.end());
        for (auto& x : v)
            to.push_back(x.first);
        if (!v.empty())
            return true;
        spoiled.erase(i);
        return false;
    }
    // Asks for these pieces: one request for each machine that is chosen for some of them. A piece without a machine
    // that is not in `tried` is missing. first: take this machine where it has the piece
    void place(u64 id, Job& j, const std::vector<u32>& pieces, const std::vector<u32>& tried, u8 why, int first = -1) {
        if (clock_ns() >= j.end || j.h.hop > 32) {
            for (u32 p : pieces)
                j.a.missing.push_back({p, std::max<u8>(why, j.h.hop > 32 ? NO_CONNECTION : NO_TIME)});
            return;
        }
        struct Choice {
            int machine = -2;  // not made yet
            u8 why = 0;
        };
        std::unordered_map<u64, Choice> chosen;  // by owners << 1 | not this machine
        std::vector<std::pair<u32, std::vector<u32>>> groups;
        u64 last = ~0ULL;
        Choice c;
        for (u32 p : pieces) {
            const auto& of = plan.owners[p];
            u8 no = 0;  // why not this machine
            if (plan.has(me, p))
                no = workers.why(p);
            if (j.here) {
                if (no || in(tried, me)) {
                    j.a.missing.push_back({p, std::max(why, no)});
                    continue;
                }
                c.machine = me;
                last = ~0ULL;
            } else if (std::vector<u32> t; !spoiled.empty() && avoid(p, t = tried)) {
                c.why = 0;
                c.machine = first >= 0 && in(of, first) && !(no && first == (int)me) && !in(t, first)
                                ? first
                                : choose(of, t, no, c.why);
                if (c.machine < 0)  // no other one is left: it may have been repaired
                    c.machine = choose(of, tried, no, c.why);
                last = ~0ULL;
            } else if (const u64 key = (u64)plan.set_of[p] << 1 | (no != 0); key != last) {
                last = key;
                Choice& x = chosen[key];
                if (x.machine == -2)
                    x.machine =
                        first >= 0 && in(of, first) && !(no && first == (int)me) ? first : choose(of, tried, no, x.why);
                c = x;
            }
            if (c.machine < 0) {
                // `why` may be what was wrong with a machine that was asked for this piece and others, and that has
                // only the others: what is wrong with those that have it is known better
                const bool silent = why == NO_CONNECTION || why == NO_REPLY;
                const u8 w = std::max({silent && c.why ? (u8)0 : why, no, c.why});
                j.a.missing.push_back({p, w ? w : (u8)NO_CONNECTION});
                continue;
            }
            int& g = group_of[c.machine];
            if (g < 0) {
                g = groups.size();
                groups.push_back({(u32)c.machine, {}});
            }
            groups[g].second.push_back(p);
        }
        for (auto& g : groups)
            group_of[g.first] = -1;
        // more machines than `fan`: some of them ask the others
        const auto mine = std::stable_partition(groups.begin(), groups.end(), [&](auto& g) { return g.first == me; });
        const size_t own = mine - groups.begin(), others = groups.size() - own;
        const bool tree = j.h.fan > 1 && others > j.h.fan;
        if (tree) {
            turn++;
            for (size_t f = 0; f < j.h.fan; f++) {
                const size_t a = own + others * f / j.h.fan, e = own + others * (f + 1) / j.h.fan, n = e - a;
                // One of four in turn: they keep their connections to the others, and the same few do not merge the
                // answers of all searches. The next one that is well
                size_t h = 0;
                while (h + 1 < n && health(groups[a + (n - 1 - turn % 4 % n + h) % n].first))
                    h++;
                std::swap(groups[a], groups[a + (n - 1 - turn % 4 % n + h) % n]);
                auto& to = groups[a];
                for (size_t g = a + 1; g < e; g++)
                    to.second.insert(to.second.end(), groups[g].second.begin(), groups[g].second.end());
                std::sort(to.second.begin(), to.second.end());
                if (&to != &groups[own + f])
                    groups[own + f] = std::move(to);
            }
            groups.resize(own + j.h.fan);
        }
        for (auto& [m, v] : groups) {
            Part p;
            p.pieces = std::move(v);
            p.tried = tried;
            p.why = why;
            // as it sees it itself (Job::here): then it asks no other one either
            p.direct = !tree || m == me ||
                       std::all_of(p.pieces.begin(), p.pieces.end(), [&, m = m](u32 x) { return plan.has(m, x); });
            if (m != me && reach(m) < 0) {
                p.tried.push_back(m);
                place(id, j, p.pieces, p.tried, std::max(why, silence(m)));
                continue;
            }
            const u32 newest = p.pieces.back();
            j.wave++;
            ask(id, j, newest, j.parts[newest] = std::move(p), m, FIRST);
            budget = std::min(budget + RIVALS * (m != me), MOST_RIVALS);
        }
    }
    // sends the request for a part to a machine, or to a worker of this one
    void ask(u64 id, Job& j, u32 newest, Part& p, u32 m, u16 slice, bool waits = false) {
        const u64 now = clock_ns(), key = ++serial;
        p.open.push_back(key);
        machines[m].open++;
        Sent& s = sent[key] = {id, newest, m, now, nullptr};
        const std::string h = request(j, p, key, now, m == me ? slice : 0);
        if (m == me) {
            s.task = std::make_shared<Task>();
            s.task->thread = thread;
            s.task->key = key;
            s.task->waits = waits;
            s.task->later = slice == THEN;
            s.task->used = j.used;
            s.task->order = j.start + j.used + (j.wave << 8);  // the newest pieces of a search first
            s.task->alone = p.alone;
            s.task->frame = h + j.query;
            if (s.task->frame.size() > workers.board.room()) {
                Answer no;
                no.error = "the query is too large";
                at(now, [this, key, b = no.write()] { take(key, b.data(), b.size()); });
                return;
            }
            return work(s.task);
        }
        if (!in(p.tried, m))
            p.tried.push_back(m);
        j.a.h.sent++;
        write(machines[m].fd, h.data(), h.size(), j.query.data(), j.query.size());
    }
    std::string request(const Job& j, const Part& p, u64 key, u64 now, u16 slice) const {
        AskHead h = j.h;
        h.id = key;
        h.hop++;
        h.wave = slice;
        h.highest = 0;
        h.left_us = (std::max(j.end, now) - now) / 1000 * 7 / 8;  // so that it can still say what is missing
        const auto& top = j.a.top;
        if (!h.all)  // those that are newer than the pieces are in the answer already
            h.k -= std::min<size_t>(h.k, std::partition_point(top.begin(), top.end(), [&](const Hit& x) {
                                             return x.piece > p.pieces.back();
                                         }) - top.begin());
        else if (h.k && top.size() == h.k)  // at the same score only a newer event is better
            h.least = std::max(h.least, top.back().score + (top.back().piece > p.pieces.back()));
        h.lo = p.pieces[0];
        h.hi = p.pieces.back() + 1;
        h.listed = h.hi - h.lo == p.pieces.size() ? 0 : p.pieces.size();
        return std::string((const char*)&h, sizeof h).append((const char*)p.pieces.data(), 4 * h.listed);
    }
    virtual void work(std::shared_ptr<Task> t) {  // a task for a worker of this machine
        workers.add(std::move(t));
        work();
    }
    void work() {
        const u64 again = workers.next(thread);
        if (again && !working) {
            working = true;
            at(again, [this] {
                working = false;
                work();
            });
        }
    }
    // these pieces to workers of this machine, in n tasks
    void split(u64 id, Job& j, const std::vector<u32>& pieces, size_t n, const Part& of, bool alone = false,
               bool waits = false) {
        n = std::max<size_t>(1, std::min(n, pieces.size()));
        for (size_t i = n; i-- > 0;) {  // the newest first
            Part p;
            p.pieces.assign(pieces.begin() + pieces.size() * i / n, pieces.begin() + pieces.size() * (i + 1) / n);
            p.tried = of.tried;
            p.why = of.why;
            p.alone = alone;
            const u32 newest = p.pieces.back();
            j.wave++;
            ask(id, j, newest, j.parts[newest] = std::move(p), me, THEN, waits);
        }
    }
    void from_workers() {
        workers.read(thread, [&](const Task& t, const char* answer, size_t n) {
            if (answer)
                take(t.key, answer, n);
            else
                died(t.key);
        });
        work();
    }
    // A worker died. The search may be what ends them, or another one of the same process: it is tried again with fewer
    // pieces each time, then alone, so that only those are lost that it cannot be done on, and then on another machine
    void died(u64 key) {
        Sent s;
        Part* p = forget(key, s);
        if (!p || !p->open.empty())
            return;
        Job& j = *jobs.at(s.job);
        if (p->partial) {
            finish(s.job, j, s.part);
            return settle(s.job);
        }
        Part was = std::move(*p);
        j.parts.erase(s.part);
        std::vector<u32> tried = was.tried;
        tried.push_back(me);
        const auto bad = std::stable_partition(was.pieces.begin(), was.pieces.end(),
                                               [&](u32 x) { return workers.why(x) != DAMAGED; });
        if (bad != was.pieces.end()) {  // it has said which files it died of
            place(s.job, j, {bad, was.pieces.end()}, tried, std::max<u8>(was.why, DAMAGED));
            was.pieces.erase(bad, was.pieces.end());
        }
        if (was.pieces.empty()) {
        } else if (++j.deaths < DEATHS && (was.pieces.size() > 1 || !was.alone))
            split(s.job, j, was.pieces, 8, was, was.alone || j.deaths > 1);
        else
            place(s.job, j, was.pieces, tried, std::max<u8>(was.why, ENDED));
        settle(s.job);
    }
    // The machines not to ask for a piece of this part any more. One that has answered without a word on this piece has a
    // good copy, also if the answer of another one was taken, which had fewer or other pieces missing
    std::vector<u32> tried_for(const Part& p, u32 piece) const {
        std::vector<u32> v = p.tried;
        for (auto& [m, lacks] : p.said)
            if (plan.has(m, piece) && !in(lacks, piece))
                v.erase(std::remove(v.begin(), v.end(), m), v.end());
        return v;
    }
    // forgets a request; the part it was for, or null when nobody waits for it any more
    Part* forget(u64 key, Sent& s) {
        const auto i = sent.find(key);
        if (i == sent.end())
            return nullptr;
        s = std::move(i->second);
        sent.erase(i);
        machines[s.machine].open--;
        Part& p = jobs.at(s.job)->parts.at(s.part);
        p.open.erase(std::find(p.open.begin(), p.open.end(), key));
        return &p;
    }
    void cancel(u64 key) {
        Sent s;
        const Part* p = forget(key, s);
        if (s.task) {
            workers.cancel(*s.task);
            return;
        }
        Machine& m = machines[s.machine];
        const double took = (clock_ns() - s.at) / (WITH + p->pieces.size());
        // At least so long. When a rival was faster nobody knows how long: twice as long as thought, so that a slow
        // machine is asked ever less
        const double seems = p->rival ? std::max(took, 2 * std::min(m.took, (double)LOST)) : .2 * took + .8 * m.took;
        m.took = std::max(m.took, seems);
        if (m.fd < 0)
            return;
        char b[9] = {CANCEL};
        memcpy(b + 1, &key, 8);
        write(m.fd, b, sizeof b);
        jobs.at(s.job)->a.h.sent++;
    }
    void take(u64 key, const char* b, size_t n) {
        Sent s;
        std::unique_ptr<Answer> x(new Answer());
        x->read(b, n);
        Part* p = forget(key, s);
        if (!p)
            return;
        Job& j = *jobs.at(s.job);
        const double took = clock_ns() - s.at;
        if (s.task)
            j.used += s.task->took;
        Machine& m = machines[s.machine];
        m.took += .2 * (took / (WITH + p->pieces.size()) - m.took);
        double& u = usual[p->pieces.size() > 1];
        u = std::max(u + (.05 * u + 1000) * (took > u ? .95 : -.05), 20000.);
        j.a.h.sent += x->h.sent + (s.machine != me);
        j.a.h.asked += x->h.asked;
        j.a.h.rivals += x->h.rivals;
        for (auto& g : x->missing)
            if (g.why == DAMAGED && s.machine != me && plan.has(s.machine, g.piece)) {
                std::vector<u32> known;
                if (!avoid(g.piece, known) || !in(known, s.machine))
                    spoiled[g.piece].push_back({s.machine, clock_ns() + SPOILED});
            }
        std::vector<u32> lacks;
        for (auto& g : x->missing)
            lacks.push_back(g.piece);
        p->said.push_back({s.machine, std::move(lacks)});
        // A rival that is still out may have good copies of what is damaged here: finish() would end it, and as it is in
        // `tried` nobody would ask it again
        const bool wait = !p->open.empty() && std::any_of(x->missing.begin(), x->missing.end(),
                                                          [](const Gone& g) { return g.why == DAMAGED; });
        const bool worse = p->partial && p->partial->missing.size() <= x->missing.size();  // than that of a rival
        if (s.machine == me && !x->missing.empty() && !wait && !worse) {
            // Its time was over, or it has found that pieces are damaged, and then searched none. Others that are idle
            // do the rest, each about as much as this one has done, and other machines what is damaged here
            const size_t each = std::max<size_t>(1, x->h.asked);
            const bool waited = x->h.waited;
            std::vector<u32> later, bad;
            for (auto& g : x->missing)
                (g.why == DAMAGED ? bad : later).push_back(g.piece);
            std::sort(later.begin(), later.end());
            std::sort(bad.begin(), bad.end());
            x->missing.clear();
            const u8 why = p->why;
            p->partial = std::move(x);
            const Part was = finish(s.job, j, s.part);
            const auto matters = [&](const std::vector<u32>& v) {
                return !v.empty() && (j.h.all || j.a.top.size() < j.h.k || j.a.top.back().piece < v.back());
            };
            if (matters(later))
                split(s.job, j, later, std::min(workers.spare(waited, j.used), later.size() / each + 1), was, false,
                      waited);
            if (matters(bad)) {
                std::map<std::vector<u32>, std::vector<u32>> by_tried;
                for (u32 b : bad)
                    by_tried[tried_for(was, b)].push_back(b);
                for (auto& [t, v] : by_tried) {
                    std::vector<u32> tried = t;
                    tried.push_back(me);
                    place(s.job, j, v, tried, std::max<u8>(why, DAMAGED));
                }
            }
            return settle(s.job);
        }
        if (!p->partial || x->missing.size() < p->partial->missing.size())
            p->partial = std::move(x);
        if (p->partial->missing.empty() || p->open.empty())
            finish(s.job, j, s.part);
        settle(s.job);
    }
    // The end of a part: its answer goes into that of the query. Pieces that the machine has but could not search are
    // asked for elsewhere, unless this is the end of the query too
    Part finish(u64 id, Job& j, u32 newest, bool last = false) {
        const auto i = j.parts.find(newest);
        if (!i->second.open.empty() || !i->second.why)
            i->second.why = std::max<u8>(i->second.why, clock_ns() >= j.end ? NO_TIME : NO_CONNECTION);
        const u8 why = i->second.why;
        while (!i->second.open.empty())
            cancel(i->second.open.back());
        Part p = std::move(i->second);
        j.parts.erase(i);
        if (!p.partial) {  // nobody answered
            for (u32 x : p.pieces)
                j.a.missing.push_back({x, why});
            return p;
        }
        std::vector<Gone> missing;
        if (p.direct && !last)
            missing.swap(p.partial->missing);
        j.a.add(*p.partial, j.h.k);
        p.partial.reset();
        std::map<std::pair<u8, std::vector<u32>>, std::vector<u32>> by_reason;  // and by the machines not to ask
        for (auto& g : missing)
            by_reason[{g.why, tried_for(p, g.piece)}].push_back(g.piece);
        for (auto& [w, v] : by_reason) {
            std::sort(v.begin(), v.end());
            place(id, j, v, w.second, w.first);
        }
        return p;
    }
    // a request will get no answer
    void fail(u64 key, u8 why) {
        Sent s;
        Part* p = forget(key, s);
        if (!p)
            return;
        p->why = std::max(p->why, why);
        if (!p->open.empty())
            return;
        Job& j = *jobs.at(s.job);
        if (p->partial)
            finish(s.job, j, s.part);
        else {
            const Part was = std::move(*p);
            j.parts.erase(s.part);
            place(s.job, j, was.pieces, was.tried, was.why);
        }
        settle(s.job);
    }
    // after a part is done: the end of the query, the next wave, or a timer for the last few
    void settle(u64 id) {
        const auto i = jobs.find(id);
        if (i == jobs.end())
            return;
        Job& j = *i->second;
        const auto& top = j.a.top;
        // the newest k are found when all parts that are out are older than these
        if (!j.h.all && top.size() >= j.h.k &&
            (!j.h.k || j.parts.empty() || j.parts.begin()->first < top[j.h.k - 1].piece))
            return end(id, true);
        if (j.parts.empty())
            return j.pieces.empty() && j.best.empty() ? end(id, true) : wave(id, j);
        if (!j.hurry && j.wave >= 3 && few_left(j)) {
            j.hurry = true;  // the others took `took`: twice that, or three times when they were only a few
            const u64 now = clock_ns(), took = std::max<u64>(now - j.waved, 50000);
            at(now + (j.wave < 10 ? 2 : 1) * took, [this, id] { check(id); });
        }
    }
    // the parts that are not done are few, or all with one machine while others have answered: that one is slow
    bool few_left(const Job& j) const {
        const size_t left = j.parts.size();
        if (left <= std::max<size_t>(1, j.wave / 10))
            return true;
        if (left > 16 || left == j.wave)
            return false;
        int slow = -1;
        for (auto& [newest, p] : j.parts)
            if (!p.rival)
                for (u64 key : p.open) {
                    const int m = sent.at(key).machine;
                    if (slow >= 0 && slow != m)
                        return false;
                    slow = m;
                }
        return true;
    }
    // parts that are late: another machine is asked as well when they are few (many: the query itself is slow) or when
    // theirs does not answer a PING
    void check(u64 id) {
        const auto i = jobs.find(id);
        if (i == jobs.end())
            return;
        Job& j = *i->second;
        // Those that are only a little late do not use up what is needed when a machine is really slow
        const u64 now = clock_ns();
        const bool a_little = now < j.waved + 2 * (u64)usual[j.size > j.wave];
        const bool few = few_left(j) && budget >= (a_little ? MOST_RIVALS / 2 : 1);
        std::vector<u64> gone;
        for (auto& [newest, p] : j.parts) {
            bool late = false;
            for (u64 key : p.open) {
                const u32 m = sent.at(key).machine;
                if (m == me)
                    continue;
                const int h = health(m);
                late |= h > 0;
                if (h == 2)
                    gone.push_back(key);
                else
                    ping(m);
            }
            if (!p.rival && !j.here && (late || few) && rival(id, j, newest, p)) {
                p.rival = true;
                j.a.h.rivals++;
                budget -= !late;
            }
        }
        at(now + std::min(std::max<u64>(now - j.waved, 50000), 100 * MS), [this, id] { check(id); });
        for (u64 key : gone)
            if (sent.count(key))
                fail(key, silence(sent.at(key).machine));
    }
    // asks a second machine for a part, one that has some of the pieces and can ask others for the rest
    bool rival(u64 id, Job& j, u32 newest, Part& p) {
        std::vector<u32> tried = p.tried;
        for (u64 key : p.open)
            tried.push_back(sent.at(key).machine);
        for (size_t i = 0; i < std::min<size_t>(p.pieces.size(), 8); i++) {
            const u32 x = p.pieces[p.pieces.size() * i / std::min<size_t>(p.pieces.size(), 8)];
            u8 why = 0;
            const bool not_me = !std::all_of(p.pieces.begin(), p.pieces.end(),
                                             [&](u32 y) { return plan.has(me, y) && !workers.why(y); });
            const int m = choose(plan.owners[x], tried, not_me, why);
            if (p.pieces.size() == 1)  // else it is the reason of this one, not of all
                p.why = std::max(p.why, why);
            if (m < 0 || (m != (int)me && reach(m) < 0))
                continue;
            // one that has all of them asks nobody (Job::here), so what it does not find has to be asked for from here
            p.direct |= std::all_of(p.pieces.begin(), p.pieces.end(), [&](u32 y) { return plan.has(m, y); });
            ask(id, j, newest, p, m, FIRST);
            return true;
        }
        return false;
    }
    // the end of a query, with an answer or without one (cancelled)
    void end(u64 id, bool reply) {
        const auto i = jobs.find(id);
        if (i == jobs.end())
            return;
        Job& j = *i->second;
        const bool whole = j.parts.empty() && j.pieces.empty();  // those left of `best` when all parts are done do not
                                                                 // matter
        while (!j.parts.empty())
            finish(id, j, j.parts.begin()->first, true);
        asked.erase({j.fd, j.h.id});
        if (j.due != timers.end())  // else those of the last 5 s would be kept, a million of them
            timers.erase(j.due);
        if (reply && conns[j.fd] && conns[j.fd]->serial == j.serial) {
            Answer& a = j.a;
            for (u32 x : j.pieces)
                a.missing.push_back({x, NO_TIME});
            for (auto& x : j.best)
                a.missing.push_back({x.second, NO_TIME});
            const auto older = [](const Gone& x, const Gone& y) {
                return x.piece < y.piece;
            };
            std::sort(a.missing.begin(), a.missing.end(), older);
            if (!j.h.all && a.top.size() >= j.h.k) {  // pieces older than the last event cannot change the answer
                const u32 last = j.h.k ? a.top.back().piece : ~0u;
                a.missing.erase(a.missing.begin(),
                                std::lower_bound(a.missing.begin(), a.missing.end(), Gone{last, 0}, older));
            }
            if (!whole || !a.missing.empty())
                a.h.events = j.h.all ? a.h.events : -1;
            a.h.id = j.h.id;
            const std::string s = a.write();
            write(j.fd, s.data(), s.size());
        }
        jobs.erase(i);
    }
};

}  // namespace ilogs_search::serve
