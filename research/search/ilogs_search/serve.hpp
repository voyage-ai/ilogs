// One search over the segments of many machines. The segments are cut into pieces, runs of segments in the order of
// time that one folder of segments holds; a piece is on one or more machines. Every machine runs the same Server:
// asked for some pieces, it asks its own workers or other machines, merges the answers and says which pieces it could
// not reach.
//   waves     Without a count only the newest k events are wanted: the newest pieces are asked first, then ever more
//             older ones, until k are found. What an older piece says cannot change them.
//   tree      More than `fan` pieces at once are cut into `fan` groups; one machine of each group is asked for the
//             whole group and does the same again.
//   best k    With scores the k-th best so far goes along as the value to beat.
//   replicas  Of the machines that have a piece the one that was fastest of late is asked. When it is late it gets a
//             rival: another one is asked too, and the first whole answer counts. A
//             closed connection does so at once. Who does not answer a PING either is avoided, then given up.
//   missing   A piece that no machine answered for is named in the answer, with the reason (Why). Never is one left out
//             in silence. A server answers PINGs while its pieces are still loading, and says so when asked for one.
//   highest   For the best k the highest score that each piece can give may come along: pieces that cannot change the
//             answer any more are not asked, and those with the highest are asked first.
// One thread and epoll; what is written to one connection in one round of the loop goes out in one call. The searches
// are done by other processes (workers), so a slow one never holds up the merging.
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
#include <unordered_map>
#include "core/types.hpp"

namespace ilogs_search::serve {

// A frame: its length (u32, without itself), then a type and the rest. Numbers as x86 stores them.
enum : u8 { ASK = 1, ANSWER, CANCEL, PING, PONG, STATS, READY };  // READY: a worker has loaded its piece
// Why a piece is missing; of several machines that have it, what the one with the best prospects says
enum Why : u8 { NO_CONNECTION = 1, ENDED, NO_REPLY, NO_TIME, LOADING };  // WHY of serve.py
#pragma pack(push, 1)
struct AskHead {
    u8 type = ASK;
    u64 id = 0;    // chosen by who asks; the answer carries it
    u8 all = 0;    // every piece is needed (counts, groups, scores); 0: only the newest k events
    u8 hop = 0;    // machines passed on the way here
    u16 fan = 16;  // at most so many requests at once from one machine; 0 or 1: no tree
    u16 wave = 1;  // pieces of the first wave; 0: all at once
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
    u8 as_text = 0;                                   // the expression was searched as plain text
    u8 no_field = 0;                                  // no piece has the field to rank or group by; the error says so
    u32 missing = 0, top = 0, groups = 0, error = 0;  // how many follow: Gones, Hits, groups, bytes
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

static inline u64 clock_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000000000ULL + t.tv_nsec;
}

class Server {
public:
    static constexpr u64 MS = 1000000, LATE = 20 * MS, LOST = 1000 * MS;  // how long a machine owes a PONG
    static constexpr size_t FEW =
        8;  // workers of a piece that search at the same time, but for those with a slow search
    static constexpr u64 SLOW = 5 * MS;
    static constexpr size_t LARGEST = 1 << 28;  // bytes of a frame

    // me: the number of this machine; where: the address of every machine; owners: of every piece, the machines that
    // have it; workers: (piece, socket) of the processes that search the pieces of this machine; listening: a socket
    Server(u32 me, std::vector<sockaddr_in> where, std::vector<std::vector<u32>> owners, std::string token,
           const std::vector<std::pair<u32, int>>& workers, int listening)
        : me(me), machines(where.size()), owners(std::move(owners)), token(std::move(token)), listening(listening) {
        for (size_t i = 0; i < where.size(); i++)
            machines[i].at = where[i];
        for (auto& v : this->owners)
            for (u32 m : v)
                if (m >= machines.size())
                    throw std::runtime_error("a piece is on a machine without an address");
        ep = epoll_create1(EPOLL_CLOEXEC);
        fcntl(listening, F_SETFL, O_NONBLOCK);
        epoll_event e{EPOLLIN, {}};
        e.data.fd = listening;
        epoll_ctl(ep, EPOLL_CTL_ADD, listening, &e);
        for (auto [piece, fd] : workers) {
            Conn& c = open(fd);
            c.known = true;
            c.piece = piece;
            own[piece].workers++;
        }
    }
    virtual ~Server() = default;

    void run() {
        std::vector<epoll_event> ev(4096);
        for (;;) {
            timespec t{1, 0};
            if (!timers.empty()) {
                const u64 n = clock_ns(), at = timers.begin()->first, d = at > n ? std::min(at - n, 1000 * MS) : 0;
                t = {(time_t)(d / 1000000000), (long)(d % 1000000000)};
            }
            const u64 before = clock_ns();
            const int n = epoll_pwait2(ep, ev.data(), (int)ev.size(), &t, nullptr);
            const bool all = n >= 0 && n < (int)ev.size();  // else more is waiting, or a signal came first
            for (int i = 0; i < n; i++) {
                const int fd = ev[i].data.fd;
                if (fd == listening)
                    welcome();
                else if (fd < (int)conns.size() && conns[fd]) {
                    if (ev[i].events & (EPOLLIN | EPOLLHUP | EPOLLERR))
                        receive(fd);
                    if (conns[fd] && ev[i].events & EPOLLOUT)
                        flush(fd);
                }
            }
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
        u64 serial;                    // file numbers are used again: this tells an old connection from a new one
        bool known = false;            // has shown the token, or is ours
        int machine = -1, piece = -1;  // the other end: a machine that we ask, a worker, or (neither) who asks us
        std::string in, out;
        size_t sent = 0;
        bool waiting = false, full = false;  // in unsent; the socket takes no more for now
        bool ready = false;                  // a worker that has loaded its piece
        u64 job = 0;                         // what a worker does: a key of `sent`
        std::string doing;                   // its request, for another worker if it dies
    };
    struct Machine {
        sockaddr_in at;
        int fd = -1;
        u32 open = 0;        // requests without an answer
        double took = 0;     // ns for the search of a piece, a mean of the last ones
        u64 pinged = 0;      // since when it owes a PONG
        bool lost = false;   // has owed it for too long, on this connection or the one before
        bool again = false;  // connected anew because it was lost
        u64 closed = 0;      // until when no new connection is tried
    };
    struct Own {  // a piece of this machine
        std::vector<int> idle;
        std::vector<std::pair<int, u64>> busy;  // since when
        bool timer = false;                     // next() will be called
        u32 workers = 0, ready = 0;
        std::deque<std::pair<u64, std::string>> queue;  // key of `sent`, frame
        void rest(int fd) {
            for (auto& x : busy)
                if (x.first == fd) {
                    x = busy.back();
                    busy.pop_back();
                    break;
                }
        }
    };
    struct Part {  // pieces asked for with one request
        std::vector<u32> pieces;
        std::vector<u32> tried;
        std::vector<u64> open;  // keys of `sent`
        bool done = false, rival = false;
        u8 why = 0;  // it has no answer yet
        u32 found = 0;
        std::unique_ptr<Answer> partial;  // with missing pieces, while a rival is still out
    };
    struct Job {
        int fd;
        u64 serial, start, end, waved;
        AskHead h;
        std::string query;
        std::vector<u32> pieces;                        // ascending; those of the waves so far are cut off
        std::vector<std::pair<u64, u32>> best;          // or these: (highest score, piece), ascending
        std::map<u32, Part, std::greater<u32>> parts;   // by their newest piece, newest first
        size_t left = 0, wave = 0, size = 0, seen = 0;  // parts not done; parts and pieces of this wave; pieces so far
        u32 front = 0;                                  // the newest part that is not done, and
        size_t sure = 0;                                // the events that the parts before it found
        bool hurry = false;                             // the few last parts of the wave have got their timer
        bool here = false;  // another server wants one piece of ours: it is searched here, and rivals are its business
        Answer a;
    };
    struct Sent {
        u64 job = 0;
        u32 part = 0;
        u32 machine = 0;  // this one: a worker of ours
        u64 at = 0;
        bool again = false;  // its first worker died
    };

    u32 me;
    std::vector<Machine> machines;
    std::vector<std::vector<u32>> owners;
    std::string token;
    int listening, ep;
    std::vector<std::unique_ptr<Conn>> conns;  // by file number
    std::vector<int> unsent;
    std::vector<u32> pings;  // machines that get a PING in this round
    std::map<u32, Own> own;
    std::unordered_map<u64, std::unique_ptr<Job>> jobs;
    std::map<std::pair<int, u64>, u64> asked;  // (connection, id of who asks) -> job
    std::unordered_map<u64, Sent> sent;
    std::multimap<u64, std::function<void()>> timers;
    u64 serial = 0;
    u64 polled = 0;  // what came in before this time has been read. This process may have been held up since
    double usual[2] = {5e6, 20e6};  // 95% of the answers for one piece, for a group, come within so many ns
    double budget = 10;             // rivals that may be sent: a tenth of all requests, so that they never pile up

    void at(u64 t, std::function<void()> f) { timers.emplace(t, std::move(f)); }

    // ---- connections
    Conn& open(int fd) {
        fcntl(fd, F_SETFL, O_NONBLOCK);
        if (fd >= (int)conns.size())
            conns.resize(fd + 1);
        conns[fd].reset(new Conn());
        conns[fd]->serial = ++serial;
        epoll_event e{EPOLLIN, {}};
        e.data.fd = fd;
        epoll_ctl(ep, EPOLL_CTL_ADD, fd, &e);
        return *conns[fd];
    }
    void welcome() {
        for (int fd; (fd = accept4(listening, nullptr, nullptr, SOCK_CLOEXEC)) >= 0;) {
            const int one = 1;
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
            open(fd);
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
        if (c->piece >= 0) {  // a worker died: its search goes to another one, here or on another machine
            Own& o = own[c->piece];
            o.idle.erase(std::remove(o.idle.begin(), o.idle.end(), fd), o.idle.end());
            o.rest(fd);
            std::vector<u64> lost;
            o.ready -= c->ready;
            if (const auto i = sent.find(c->job); i != sent.end()) {
                if (o.ready && !i->second.again) {  // only once: the search itself may be what ends them
                    i->second.again = true;
                    o.queue.emplace_front(c->job, std::move(c->doing));
                } else
                    lost.push_back(c->job);
            }
            if (!--o.workers)
                for (auto& x : o.queue)
                    lost.push_back(x.first);
            const u32 piece = c->piece;
            for (u64 key : lost)
                fail(key, ENDED);
            next(piece);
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
            answered(fd, id, p, n);
        else if (*p == READY && c.piece >= 0 && !c.ready) {
            Own& o = own[c.piece];
            c.ready = true;
            o.ready++;
            o.idle.push_back(fd);
            next(c.piece);
        } else if (*p == PING) {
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
        if (connect(fd, (const sockaddr*)&x.at, sizeof x.at) && errno != EINPROGRESS) {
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
        if (s.size() < lists)
            throw std::runtime_error("a request is cut off");
        if (j->h.listed) {
            j->pieces.resize(j->h.listed);
            memcpy(j->pieces.data(), &s[sizeof j->h], 4 * j->pieces.size());
        } else
            for (u32 i = j->h.lo; i < j->h.hi && i < owners.size(); i++)
                j->pieces.push_back(i);
        for (size_t i = 0; i < j->pieces.size(); i++)
            if (j->pieces[i] >= owners.size() || (i && j->pieces[i] <= j->pieces[i - 1]))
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
        j->here = j->h.hop && j->pieces.size() == 1 && own.count(j->pieces[0]);
        j->fd = fd;
        j->serial = conns[fd]->serial;
        j->start = clock_ns();
        j->end = j->start + j->h.left_us * 1000ULL;
        j->a.h.no_field = 1;
        const u64 id = ++serial;
        asked[{fd, j->h.id}] = id;
        Job& x = *(jobs[id] = std::move(j));
        at(x.end, [this, id] { end(id, true); });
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
        if (j.h.wave && !j.seen)
            n = j.h.wave;
        else if (j.h.wave && j.h.highest)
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
        j.wave = j.h.fan > 1 && n > j.h.fan ? j.h.fan : n;
        j.left = j.wave;
        j.front = now.back();
        for (size_t g = 0; g < j.wave; g++) {
            Part p;
            p.pieces.assign(now.begin() + n * g / j.wave, now.begin() + n * (g + 1) / j.wave);
            const u32 newest = p.pieces.back();
            Part& q = j.parts[newest] = std::move(p);
            if (!ask(id, j, newest, q))
                give_up(id, j, newest);
        }
        at(j.waved + (u64)usual[n > j.wave], [this, id] { check(id); });
        settle(id);
    }
    // sends the request for a part to a machine that has not had it; false: there is none
    bool ask(u64 id, Job& j, u32 newest, Part& p) {
        const u64 now = clock_ns();
        if (now >= j.end || j.h.hop > 32)
            return false;
        const bool one = p.pieces.size() == 1;
        if (!one && p.tried.size() == 2)
            return false;
        const auto fresh = [&](u32 m) {
            return std::find(p.tried.begin(), p.tried.end(), m) == p.tried.end();
        };
        int best = -1;
        std::pair<int, double> least{2, 0};  // the healthiest, then by the time that the piece should take
        const auto offer = [&](u32 m) {
            Machine& x = machines[m];
            if (m == me && (!one || !own.count(newest) || !own[newest].ready)) {
                if (one)
                    p.why = std::max<u8>(p.why, own.count(newest) && own[newest].workers ? LOADING : ENDED);
                return;
            }
            const std::pair<int, double> y{health(m), x.took * (1 + x.open)};
            if (y.first == 2)
                p.why = std::max(p.why, silence(m));
            if (y.first == 2 || !fresh(m))
                return;
            if (best >= 0)  // who is passed over is slowly forgiven, and so tried again
                machines[y < least ? best : m].took *= .98;
            if (best < 0 || y < least) {
                best = m;
                least = y;
            }
        };
        const u64 key = ++serial;
        if (one) {
            const auto& v = owners[newest];
            for (size_t i = 0; i < v.size(); i++) {
                const u32 m = v[(i + key) % v.size()];
                if (!j.here || m == me)
                    offer(m);
            }
        } else {  // any machine that has some of the pieces can ask for all; one of the same four as long as they are
                  // well
            const size_t n = p.pieces.size();
            for (size_t i = 0; i < n && least.first; i++)
                for (u32 m : owners[p.pieces[(n - 1 - key % 4 % n + i) % n]])
                    offer(m);
        }
        if (best < 0)
            return false;
        p.tried.push_back(best);
        const int fd = best == (int)me ? -1 : reach(best);
        if (fd < 0 && best != (int)me)
            return ask(id, j, newest, p);
        p.open.push_back(key);
        sent[key] = {id, newest, (u32)best, now};
        machines[best].open++;
        if (fd < 0) {
            work(newest, key, request(j, p, key, now) + j.query);
            return true;
        }
        j.a.h.sent++;
        budget = std::min(budget + .1, 100.);
        const std::string h = request(j, p, key, now);
        write(fd, h.data(), h.size(), j.query.data(), j.query.size());
        return true;
    }
    std::string request(const Job& j, const Part& p, u64 key, u64 now) const {
        AskHead h = j.h;
        h.id = key;
        h.hop++;
        h.wave = 0;
        h.highest = 0;
        h.left_us = (j.end - now) / 1000 * 7 / 8;  // so that it can still say what is missing
        const auto& top = j.a.top;
        if (!h.all)
            h.k -= std::min<size_t>(h.k, j.sure);
        else if (h.k && top.size() == h.k)  // at the same score only a newer event is better
            h.least = std::max(h.least, top.back().score + (top.back().piece > p.pieces.back()));
        h.lo = p.pieces[0];
        h.hi = p.pieces.back() + 1;
        h.listed = h.hi - h.lo == p.pieces.size() ? 0 : p.pieces.size();
        return std::string((const char*)&h, sizeof h).append((const char*)p.pieces.data(), 4 * h.listed);
    }
    // a search for a worker of this machine
    virtual void work(u32 piece, u64 key, std::string s) {
        own[piece].queue.emplace_back(key, std::move(s));
        next(piece);
    }
    void next(u32 piece) {
        Own& o = own[piece];
        while (!o.idle.empty() && !o.queue.empty()) {
            // short searches are done sooner by a few workers in turn than by all at once; slow ones must not hold them
            // up
            if (o.busy.size() >= FEW) {
                const u64 now = clock_ns();
                u64 first = now;
                size_t n = 0;
                for (auto& x : o.busy)
                    if (now < x.second + SLOW) {
                        n++;
                        first = std::min(first, x.second);
                    }
                if (n >= FEW) {
                    if (!o.timer)
                        at(first + SLOW, [this, piece] {
                            own[piece].timer = false;
                            next(piece);
                        });
                    o.timer = true;
                    break;
                }
            }
            auto [key, s] = std::move(o.queue.front());
            o.queue.pop_front();
            if (!sent.count(key))
                continue;  // cancelled
            const int fd = o.idle.back();
            o.idle.pop_back();
            o.busy.push_back({fd, clock_ns()});
            conns[fd]->job = key;
            write(fd, s.data(), s.size());
            conns[fd]->doing = std::move(s);
        }
    }
    void answered(int fd, u64 key, const char* p, size_t n) {
        Conn& c = *conns[fd];
        if (c.piece >= 0) {
            c.job = 0;
            own[c.piece].idle.push_back(fd);
            own[c.piece].rest(fd);
        }
        take(key, p, n);
        if (conns[fd] && conns[fd]->piece >= 0)
            next(conns[fd]->piece);
    }
    // forgets a request; the part it was for, or null when nobody waits for it any more
    Part* forget(u64 key, Sent& s) {
        const auto i = sent.find(key);
        if (i == sent.end())
            return nullptr;
        s = i->second;
        sent.erase(i);
        machines[s.machine].open--;
        Part& p = jobs.at(s.job)->parts.at(s.part);
        p.open.erase(std::find(p.open.begin(), p.open.end(), key));
        return &p;
    }
    void cancel(u64 key) {
        Sent s;
        forget(key, s);
        Machine& m = machines[s.machine];
        m.took = std::max(m.took, .2 * (clock_ns() - s.at) + .8 * m.took);  // at least so long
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
        const bool one = p->pieces.size() == 1;
        if (one && !x->missing.empty()) {  // that machine has it, but cannot search it: another one may
            p->why = std::max(p->why, x->missing[0].why);
            machines[s.machine].took = std::max<double>(machines[s.machine].took, LATE);
            if (p->open.empty() && !ask(s.job, j, s.part, *p))
                finish(j, *p);
            return settle(s.job);
        }
        if (one)
            machines[s.machine].took += .2 * (took - machines[s.machine].took);
        double& u = usual[!one];
        u = std::max(u + (.05 * u + 1000) * (took > u ? .95 : -.05), 20000.);
        j.a.h.sent += x->h.sent + (s.machine != me);
        j.a.h.asked += x->h.asked;
        j.a.h.rivals += x->h.rivals;
        if (!p->partial || x->missing.size() < p->partial->missing.size())
            p->partial = std::move(x);
        if (p->partial->missing.empty() || p->open.empty())
            finish(j, *p);
        settle(s.job);
    }
    void finish(Job& j, Part& p) {
        if (!p.open.empty() || !p.why)
            p.why = std::max<u8>(p.why, clock_ns() >= j.end ? NO_TIME : NO_CONNECTION);
        while (!p.open.empty())
            cancel(p.open.back());
        p.done = true;
        j.left--;
        if (!p.partial)  // nobody answered
            for (u32 x : p.pieces)
                j.a.missing.push_back({x, p.why});
        else {
            p.found = p.partial->top.size();
            j.a.add(*p.partial, j.h.k);
            p.partial.reset();
        }
    }
    // no machine is left to ask: a group is asked for piece by piece, a piece is missing
    void give_up(u64 id, Job& j, u32 newest) {
        Part& p = j.parts.at(newest);
        if (p.pieces.size() == 1 || clock_ns() >= j.end)
            return finish(j, p);
        const std::vector<u32> v = std::move(p.pieces);
        j.parts.erase(newest);
        j.left += v.size() - 1;
        for (u32 x : v)
            j.parts[x].pieces = {x};
        for (u32 x : v)
            if (!ask(id, j, x, j.parts.at(x)))
                finish(j, j.parts.at(x));
    }
    // a request will get no answer
    void fail(u64 key, u8 why) {
        Sent s;
        Part* p = forget(key, s);
        if (!p || p->done)
            return;
        p->why = std::max(p->why, why);
        if (!p->open.empty())
            return;
        Job& j = *jobs.at(s.job);
        if (p->partial)
            finish(j, j.parts.at(s.part));
        else if (!ask(s.job, j, s.part, j.parts.at(s.part)))
            give_up(s.job, j, s.part);
        settle(s.job);
    }
    // after a part is done: the end of the query, the next wave, or a timer for the last few
    void settle(u64 id) {
        const auto i = jobs.find(id);
        if (i == jobs.end())
            return;
        Job& j = *i->second;
        if (!j.h.all)
            for (auto p = j.parts.find(j.front); p != j.parts.end(); ++p) {
                j.front = p->first;
                if (!p->second.done)
                    break;
                j.sure += p->second.found;
                p->second.found = 0;
                if (j.sure >= j.h.k)
                    return end(id, true);
            }
        if (!j.left)
            return j.pieces.empty() && j.best.empty() ? end(id, true) : wave(id, j);
        if (!j.hurry && j.wave >= 3 && few_left(j)) {
            j.hurry = true;  // the others took `took`: twice that, or three times when they were only a few
            const u64 now = clock_ns(), took = std::max<u64>(now - j.waved, 50000);
            at(now + (j.wave < 10 ? 2 : 1) * took, [this, id] { check(id); });
        }
    }
    // the parts that are not done are few, or all with one machine while others have answered: that one is slow
    bool few_left(const Job& j) const {
        if (j.left <= std::max<size_t>(1, j.wave / 10))
            return true;
        if (j.left > 16 || j.left == j.wave)
            return false;
        int slow = -1;
        for (auto& [newest, p] : j.parts)
            if (!p.done && !p.rival)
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
        const bool few = few_left(j);
        std::vector<u64> gone;
        for (auto& [newest, p] : j.parts) {
            if (p.done)
                continue;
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
            if (!p.rival && !j.here && (late || (few && budget >= 1)) && ask(id, j, newest, p)) {
                p.rival = true;
                j.a.h.rivals++;
                budget -= !late;
            }
        }
        const u64 now = clock_ns();
        at(now + std::min(std::max<u64>(now - j.waved, 50000), 100 * MS), [this, id] { check(id); });
        for (u64 key : gone)
            if (sent.count(key))
                fail(key, silence(sent.at(key).machine));
    }
    // the end of a query, with an answer or without one (cancelled)
    void end(u64 id, bool reply) {
        const auto i = jobs.find(id);
        if (i == jobs.end())
            return;
        Job& j = *i->second;
        const bool whole = !j.left && j.pieces.empty();  // those left of `best` when all parts are done do not matter
        for (auto& [newest, p] : j.parts)
            if (!p.done)
                finish(j, p);
        asked.erase({j.fd, j.h.id});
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
