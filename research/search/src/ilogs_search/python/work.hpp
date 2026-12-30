// The threads of a process that searches for a server (serve.py makes it, workers.hpp gives it tasks). All threads of a
// process share its page tables: a page of an index that one has read costs the others nothing. Before, with one search
// per process, each had to ask the system for every page again, which took a third of the CPU time.
// Plain searches (strings, ignoring case, counts, and filters that were compiled before) are read, done and answered
// here without Python. Python is asked for all others.
#pragma once
#include <signal.h>
#include <sys/resource.h>
#include <unistd.h>
#include <thread>
#include "core/ends.hpp"
#include "python/results.hpp"
#include "serve.hpp"

namespace ilogs_search {

// What json.dumps writes for a query
struct QueryReader {
    const char *p, *e;
    bool is(char c) {
        while (p < e && *p == ' ')
            p++;
        if (p == e || *p != c)
            return false;
        p++;
        return true;
    }
    bool word(const char* w) {
        const size_t n = strlen(w);
        if ((size_t)(e - p) < n || memcmp(p, w, n))
            return false;
        p += n;
        return true;
    }
    bool four(u32& x) {
        x = 0;
        for (int i = 0; i < 4; i++, p++) {
            const char c = p < e ? *p : 0;
            if (!isxdigit((u8)c))
                return false;
            x = x << 4 | (c <= '9' ? c - '0' : (c | 32) - 'a' + 10);
        }
        return true;
    }
    // bytes: \udc80 to \udcff stand for the bytes from 128 on that are not UTF-8 (surrogateescape)
    bool string(std::string& s, bool bytes) {
        s.clear();
        if (!is('"'))
            return false;
        while (p < e && *p != '"') {
            if (*p != '\\') {
                s += *p++;
                continue;
            }
            if (++p == e)
                return false;
            const char c = *p++;
            static const char FROM[] = "\"\\/bfnrt", TO[] = "\"\\/\b\f\n\r\t";
            if (c != 'u') {
                const char* i = strchr(FROM, c);
                if (!c || !i)
                    return false;
                s += TO[i - FROM];
                continue;
            }
            u32 x, y;
            if (!four(x))
                return false;
            if (x >= 0xD800 && x < 0xDC00) {
                if (!word("\\u") || !four(y) || y < 0xDC00 || y > 0xDFFF)
                    return false;
                x = 0x10000 + ((x - 0xD800) << 10) + (y - 0xDC00);
            } else if (x >= 0xDC80 && x <= 0xDCFF && bytes) {
                s += (char)(x - 0xDC00);
                continue;
            } else if (x >= 0xD800 && x < 0xE000)
                return false;
            const int more = x < 0x80 ? 0 : x < 0x800 ? 1 : x < 0x10000 ? 2 : 3;  // bytes of UTF-8 after the first
            static const u8 FIRST[] = {0, 0xC0, 0xE0, 0xF0};
            s += (char)(FIRST[more] | x >> 6 * more);
            for (int i = more; i-- > 0;)
                s += (char)(0x80 | (x >> 6 * i & 63));
        }
        return is('"');
    }
    bool boolean(bool& x) {
        is(' ');
        x = word("true");
        return x || word("false");
    }
    // a string or a list of them. The separators of events are in none: search.py says so
    bool strings(Strs& v) {
        std::string s;
        const auto one = [&] {
            if (!string(s, true) || s.find('\xff') != s.npos || s.find('\xfa') != s.npos)
                return false;
            v.push_back(s);
            return true;
        };
        if (!is('['))
            return one();
        while (!is(']'))
            if ((!v.empty() && !is(',')) || !one())
                return false;
        return true;
    }
    // key_of (args.hpp) of a filter
    bool key(std::string& k, int depth = 0) {
        const auto num = [&](char t, const void* x) {
            k += t;
            k.append((const char*)x, 8);
        };
        while (p < e && *p == ' ')
            p++;
        if (p == e || k.size() > 4096 || depth > 32)
            return false;
        if (*p == '"') {
            std::string s;
            if (!string(s, false))
                return false;
            const u64 n = s.size();
            num('s', &n);
            k += s;
            return true;
        }
        if (is('[')) {
            const size_t at = k.size() + 1;
            u64 n = 0;
            num('l', &n);
            for (; !is(']'); n++)
                if ((n && !is(',')) || !key(k, depth + 1))
                    return false;
            memcpy(&k[at], &n, 8);
            return true;
        }
        const char* a = p;
        bool whole = true;
        for (; p < e && (isdigit((u8)*p) || strchr("+-.eE", *p)); p++)
            whole &= isdigit((u8)*p) || *p == '-';
        const std::string s(a, p);
        char* end;
        errno = 0;
        if (whole) {
            const long long x = strtoll(s.c_str(), &end, 10);
            num('i', &x);
        } else {
            const double x = strtod(s.c_str(), &end);
            num('f', &x);
        }
        return !s.empty() && !*end && !errno;
    }
};

// The pieces of a server (_Pieces of serve.py)
struct Held {
    // pieces that follow each other in one index
    struct Unit {
        std::shared_ptr<Index> ix;
        std::vector<u32> pieces, first, of;  // of: the piece of every segment, from 0; empty: each has one
        std::vector<u64> base;               // first event of each piece
    };
    std::vector<Unit> units;                // the newest first
    std::vector<std::pair<u32, u32>> unit;  // of every piece: (its unit, its place there)
    void add(std::shared_ptr<Index> ix, std::vector<u32> pieces, std::vector<u32> first, std::vector<u64> base,
             std::vector<u32> of) {
        for (size_t j = 0; j < pieces.size(); j++) {
            if (unit.size() <= pieces[j])
                unit.resize(pieces[j] + 1, {~0u, 0});
            unit[pieces[j]] = {(u32)units.size(), (u32)j};
        }
        units.push_back({std::move(ix), std::move(pieces), std::move(first), std::move(of), std::move(base)});
    }

    // Reads a query; false: Python has to do it
    static bool read(const char* p, const char* e, Args& r) {
        QueryReader j{p, e};
        std::string name;
        Strs any;
        Ask& a = r.a;
        if (!j.is('[') || !j.string(name, false) || name != "raw" || !j.is(',') || !j.is('{'))
            return false;
        for (bool more = false; !j.is('}'); more = true) {
            if ((more && !j.is(',')) || !j.string(name, false) || !j.is(':'))
                return false;
            bool ok = false;
            if (name == "text") {
                Strs v;
                ok = j.strings(v);
                for (auto& s : v)
                    a.all.push_back({s});
            } else if (name == "any")
                ok = j.strings(any);
            else if (name == "none")
                ok = j.strings(a.none);
            else if (name == "count")
                ok = j.boolean(a.count);
            else if (name == "ignore_case")
                ok = j.boolean(a.icase);
            else if (name == "where")
                ok = j.key(a.key);
            if (!ok)
                return false;
        }
        r.one = a.all.size() == 1 && any.empty() && a.none.empty() && !a.icase && a.key.empty();
        if (!any.empty())
            a.all.push_back(std::move(any));
        return j.is(']');
    }

    // The answer to a request; false: Python has to do it, also where a piece is not here (it was found damaged)
    bool answer(const serve::AskHead& h, const char* f, size_t n, serve::Answer& out) const {
        const double end = now() + h.wave * 1e-4;
        Args r;
        if (h.least || !read(f + h.size(), f + n, r))
            return false;
        Ask& a = r.a;
        thread_local Share share;
        size_t found = 0;
        for (size_t u = 0; u < units.size(); u++) {
            const Unit& x = units[u];
            if (a.count && !x.ix->covered.empty())
                return false;
            share = Share{std::move(share.mine), 1e300, {}, 0, std::move(share.begun), {}};
            share.mine.assign(x.first.back(), 0);
            share.begun.clear();
            size_t some = 0;
            const auto take = [&](size_t j) {
                some++;
                for (u32 i = x.first[j]; i < x.first[j + 1]; i++)
                    share.mine[i] = 1;
            };
            if (h.listed)
                for (u32 i = 0, p; i < h.listed; i++) {
                    memcpy(&p, f + sizeof h + 4 * i, 4);
                    if (unit.at(p).first == u)
                        take(unit[p].second);
                }
            else
                for (size_t j = std::lower_bound(x.pieces.begin(), x.pieces.end(), h.lo) - x.pieces.begin();
                     j < x.pieces.size() && x.pieces[j] < h.hi; j++)
                    take(j);
            found += some;
            if (!some || (out.h.asked && !h.all && out.top.size() >= h.k))
                continue;
            const auto later = [&](size_t j) {
                out.missing.push_back({x.pieces[j], serve::LATER});
            };
            if (out.h.asked && now() >= end) {
                for (size_t j = 0; j < x.pieces.size(); j++)
                    if (share.mine[x.first[j]])
                        later(j);
                continue;
            }
            share.until = end;
            share.piece = x.of;
            a.share = x.pieces.size() > 1 ? &share : nullptr;
            a.k = h.all ? h.k : h.k - out.top.size();
            if (!a.key.empty()) {
                a.filt = x.ix->filters.take(a.key);
                bool made = (bool)a.filt;
                for (size_t i = 0; made && i < share.mine.size(); i++)
                    made = !share.mine[i] || a.filt->made[i];
                if (!made) {
                    x.ix->filters.give(a.key, std::move(a.filt));
                    return false;
                }
            }
            Answer got;
            ilogs_search::answer(*x.ix, r, got, nullptr, 0);
            if (a.filt)
                x.ix->filters.give(a.key, std::move(a.filt));
            serve::Answer y;
            y.h.events = got.docs;
            for (u64 d : got.top) {
                const size_t j = std::upper_bound(x.base.begin(), x.base.end(), d) - x.base.begin() - 1;
                y.top.push_back({0, x.pieces[j], d - x.base[j]});
            }
            size_t left = 0;
            if (a.share) {
                for (size_t i = share.left.size(), last = ~0ULL; i-- > 0;)
                    if (const size_t j = share.of(share.left[i]); j != last) {
                        later(last = j);
                        left++;
                    }
            }
            out.h.asked += some - left;
            out.add(y, h.k);
        }
        return found == (h.listed ? h.listed : h.hi - h.lo);
    }
};

struct Work {
    std::mutex mu;
    std::shared_ptr<const Held> pieces;                         // those that are searched now
    static inline std::vector<std::pair<std::string, u32>> folders;  // of all pieces, each with a / at the end
    static inline serve::Board* shared = nullptr;
    static inline u32 my_age = 0;

    void set(std::shared_ptr<Held> p) {
        const std::lock_guard<std::mutex> g(mu);
        pieces = std::move(p);
    }
    std::shared_ptr<const Held> now() {
        const std::lock_guard<std::mutex> g(mu);
        return pieces;
    }
    // Damaged files can end a process before their bytes are compared: the offsets in them lead anywhere, or the file is
    // shorter now. This puts the piece on the board first, so that no other search dies of it, nor other processes
    static void crash(int signal, siginfo_t* info, void*) {
        ::signal(SIGALRM, SIG_DFL);
        alarm(2);  // if a lock is held that this needs
        const auto tell = [](const char* path) {
            const auto say = [](const char* s) { [[maybe_unused]] const ssize_t n = write(2, s, strlen(s)); };
            for (auto& [folder, piece] : folders)
                if (!strncmp(path, folder.c_str(), folder.size()) && shared->damaged(piece, my_age)) {
                    say("ilogs: ");
                    say(path);
                    say(" is damaged, and has ended a process that searches\n");
                }
        };
        char line[4400];
        if (signal != SIGBUS)
            g_disk.damaged_now(tell);
        else if (const char* path = file_at(info->si_addr, line))
            tell(path);
        raise(signal);  // as without this, when the handler returns (SA_RESETHAND)
    }
    static void explain_crashes(serve::Board& board, u32 age) {
        shared = &board;
        my_age = age;
        struct sigaction a = {};
        a.sa_sigaction = crash;
        a.sa_flags = SA_SIGINFO | SA_RESETHAND;
        for (int s : {SIGBUS, SIGSEGV, SIGFPE, SIGILL, SIGABRT})
            sigaction(s, &a, nullptr);
    }

    // Does the tasks on the board until it is told to end. worker, age, kind: as the server knows it. python(None):
    // more pieces are damaged now, and are to be left out
    void run(serve::Board& board, u32 worker, u32 age, u32 kind, const std::atomic<bool>& quit,
             const py::function& python) {
        std::string out;
        std::shared_ptr<const Held> searched;
        u32 changes = 0;
        for (int i; (i = board.next(worker, age, kind, quit)) >= 0;) {
            serve::Board::Slot& x = board.slot(i);
            const char* const in = board.room(i);
            const size_t n = x.size;
            if (x.off) {
                board.finish(worker, i);
                continue;
            }
            board.begin(worker, serve::clock_ns(), x.waits);
            if (const u32 c = board.changes(); !searched || c != changes) {
                if (c != changes) {
                    py::gil_scoped_acquire g;
                    python(py::none());
                }
                searched = now();
                changes = c;
            }
            serve::AskHead h;
            memcpy(&h, in, sizeof h);
            rusage was, is;
            if (g_on_disk)
                getrusage(RUSAGE_THREAD, &was);
            serve::Answer a;
            bool done = false;
            try {
                done = searched->answer(h, in, n, a);
            } catch (const std::exception&) {  // the same comes from Python, which knows which errors are none
            }
            u8 waited = 0;
            if (g_on_disk) {
                getrusage(RUSAGE_THREAD, &is);
                const auto us = [](const timeval& t) {
                    return t.tv_sec * 1000000LL + t.tv_usec;
                };
                // a page from a disk takes about 0.1 ms
                waited = (is.ru_majflt - was.ru_majflt) * 100 >
                         us(is.ru_utime) + us(is.ru_stime) - us(was.ru_utime) - us(was.ru_stime);
            }
            if (done) {
                a.h.id = h.id;
                a.h.waited = waited;
                out = a.write();
            } else {
                py::gil_scoped_acquire g;
                out = python(py::bytes(in, n)).cast<std::string>();
                out[offsetof(serve::AnswerHead, waited)] = (char)waited;
            }
            if (out.size() > board.room()) {
                serve::Answer large;
                large.h.id = h.id;
                large.error = "the answer is too large";
                out = large.write();
            }
            x.most = std::max(x.most, out.size());  // first: this process may end while it writes
            memcpy(board.room(i), out.data(), out.size());
            x.size = out.size();
            board.finish(worker, i);
        }
    }
    // One thread for each of (worker, its CPU or -1), until the other end of the socket is closed: then the server has
    // ended, or has workers with more pieces. Where each has a CPU of its own Linux cannot wake two on one CPU while
    // others are idle: under load a quarter more searches per second
    void serve(serve::Board& board, int fd, u32 age, u32 kind, const std::vector<std::pair<u32, int>>& workers,
               const py::function& python) {
        py::gil_scoped_release g;
        explain_crashes(board, age);
        std::atomic<bool> quit{false};
        std::vector<std::thread> t;
        for (auto [worker, cpu] : workers)
            t.emplace_back([&, worker = worker, cpu = cpu] {
                cpu_set_t one;
                CPU_ZERO(&one);
                if (cpu >= 0) {
                    CPU_SET(cpu, &one);
                    sched_setaffinity(0, sizeof one, &one);
                }
                py::gil_scoped_acquire a;  // Python knows the thread from here on
                py::gil_scoped_release r;
                run(board, worker, age, kind, quit, python);
            });
        char c;
        while (::read(fd, &c, 1) < 0 && errno == EINTR) {
        }
        quit = true;
        for (auto& x : workers)
            board.ring(x.first);
        for (auto& x : t)
            x.join();
    }
};

static void bind_work(py::module_& m) {
    py::class_<serve::Board>(m, "Board")
        .def(py::init<u32>(), "threads"_a)
        .def("damaged", &serve::Board::damaged, "piece"_a, "age"_a = ~0u)
        .def("is_damaged", &serve::Board::is_damaged, "piece"_a);
    py::class_<Held, std::shared_ptr<Held>>(m, "Held")
        .def(py::init<>())
        .def("add", &Held::add, "index"_a, "pieces"_a, "first"_a, "base"_a, "of"_a);
    py::class_<Work>(m, "Work")
        .def(py::init<>())
        .def("set", &Work::set, "pieces"_a)
        .def_readwrite_static("folders", &Work::folders)
        .def("serve", &Work::serve, "board"_a, "socket"_a, "age"_a, "kind"_a, "workers"_a, "python"_a);
}

}  // namespace ilogs_search
