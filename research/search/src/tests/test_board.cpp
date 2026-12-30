// board.hpp with workers that end at any moment, for tests/test_board.py: each task is done once, or is DIED and is
// given again; an answer that was half written is never read as a whole one, and its memory is given back. test_board
// SEED [N]
#include <signal.h>
#include <sys/wait.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <map>
#include <random>
#include <string>
#include <vector>
#define private public  // first_task() stops a put() halfway
#include "board.hpp"
#undef private
using namespace ilogs_search;
using serve::Board;

static void die(const char* what) {
    printf("WRONG %s\n", what);
    exit(1);
}
struct Ask {
    u64 id;
    u32 bytes, how;  // how: 1: the worker ends before it writes, 2: when half is written, 3: before it says so
};
static char byte(u64 id, size_t i) {
    return (char)(id * 31 + i * 7 + i / 4096);
}

// The first task of a queue whose place is taken but not yet written, when a worker looks: it is still there afterwards
static void first_task() {
    for (const auto line : {Board::NOW, Board::ALONE}) {
        Board b(2);
        const u32 i = b.each;  // not slot 0, which an empty place names
        auto& q = b.s->queue[line];
        const u64 at = q.tail++;
        if (b.take(line, 1, 1) >= 0)
            die("a task that is not there yet");
        b.slot(i).state = at << 5 | line << 3 | Board::QUEUED;
        q.slot[at % Board::SLOTS] = at << 16 | i;
        if (b.take(line, 1, 1) != (int)i)
            die("the first task of a queue is lost");
    }
}

static void worker(Board& b, u32 me, bool alone) {
    const std::atomic<bool> quit{false};
    for (int i; (i = b.next(me, 1, alone, quit)) >= 0;) {
        Ask a;
        memcpy(&a, b.room(i), sizeof a);
        b.begin(me, serve::clock_ns(), false);
        Board::Slot& x = b.slot(i);
        if (a.how == 1)
            raise(SIGKILL);
        x.most = a.bytes;
        for (size_t j = 0; j < a.bytes; j++) {
            if (a.how == 2 && j == a.bytes / 2)
                raise(SIGKILL);
            b.room(i)[j] = byte(a.id, j);
        }
        x.size = a.bytes;
        if (a.how == 3)
            raise(SIGKILL);
        b.finish(me, i);
    }
    _exit(0);
}

int main(int argc, char** argv) {
    std::mt19937_64 r(argc > 1 ? atoi(argv[1]) : 1);
    const u64 N = argc > 2 ? atoi(argv[2]) : 20000;
    first_task();
    {  // of LATER one in FAIR is that which has used least, the others by order, whatever the order of coming
        Board b(1);
        std::vector<u32> at(300), used(300);
        for (u32 i = 0; i < at.size(); i++)
            at[i] = used[i] = i;
        std::shuffle(at.begin(), at.end(), r);
        std::shuffle(used.begin(), used.end(), r);
        for (u32 i = 0; i < at.size(); i++)
            b.put(i, Board::LATER, (1000 + at[i]) * 256, used[i]);
        if ((b.waiting(Board::SHORT) + b.waiting(Board::REST)) != at.size())
            die("number of tasks that wait");
        const std::atomic<bool> quit{false};
        std::vector<bool> gone(at.size());
        for (u32 n = 0; n < at.size(); n++) {
            const auto& by = n % Board::FAIR ? at : used;
            int want = -1;
            for (u32 i = 0; i < at.size(); i++)
                if (!gone[i] && (want < 0 || by[i] < by[want]))
                    want = i;
            if (b.next(1, 1, false, quit) != want)
                die("order");
            gone[want] = true;
        }
        if ((b.waiting(Board::SHORT) + b.waiting(Board::REST)))
            die("tasks are left");
    }
    {  // one worker alone, with tasks of 0.2 ms in both: a quarter of its time for LATER while there are others
        Board b(1);
        const std::atomic<bool> quit{false};
        u32 later = 0, slot = 0;
        for (; slot < 400; slot++)
            b.put(slot, slot % 2 ? Board::LATER : Board::NOW, 1000 + slot);
        for (u32 n = 0; n < 200; n++) {
            const int i = b.next(1, 1, false, quit);
            b.begin(1, serve::clock_ns() - 200000, false);
            b.finish(1, i);
            later += i % 2;
        }
        if (later < 40 || later > 60)
            die("share of LATER");
    }
    Board b(1);
    std::map<pid_t, std::pair<u32, bool>> pids;
    u32 made = 0;
    const auto make = [&](bool alone) {
        const u32 me = made++;
        const pid_t p = fork();
        if (!p)
            worker(b, me, alone);
        pids[p] = {me, alone};
    };
    for (int i = 0; i < 9; i++)
        make(!i);
    std::vector<u32> free;
    for (u32 i = 0; i < 200; i++)
        free.push_back(i);
    std::vector<Ask> of(b.each);
    std::vector<Ask> again;
    u64 given = 0, done = 0, died = 0, killed = 0;
    const u64 start = serve::clock_ns();
    while (done < N) {
        while (!free.empty() && (given < N || !again.empty())) {
            const u32 i = free.back();
            free.pop_back();
            Ask a;
            if (!again.empty()) {
                a = again.back();
                again.pop_back();
            } else
                a = {given++, (u32)(r() % 8 ? r() % 3000 : r() % 3000000), r() % 40 ? 0 : (u32)(1 + r() % 3)};
            of[i] = a;
            Board::Slot& x = b.slot(i);
            x.off = false;
            x.age = 1;
            x.size = x.most = sizeof a;
            memcpy(b.room(i), &a, sizeof a);
            b.put(i, Board::Line(r() % 3), serve::clock_ns() + r() % 1000000);
        }
        if (r() % 200 == 0) {  // one that is anywhere
            auto p = pids.begin();
            std::advance(p, r() % pids.size());
            kill(p->first, SIGKILL);
            killed++;
        }
        for (pid_t p; (p = waitpid(-1, nullptr, WNOHANG)) > 0;) {
            const auto [me, alone] = pids.at(p);
            pids.erase(p);
            b.ended(me);
            make(alone);
        }
        b.done(0, [&](u32 i) {
            const Board::Slot& x = b.slot(i);
            Ask a = of[i];
            if ((x.state & 7) == Board::DONE) {
                if (x.size != a.bytes)
                    die("size of an answer");
                for (size_t j = 0; j < a.bytes; j++)
                    if (b.room(i)[j] != byte(a.id, j))
                        die("an answer");
                done++;
            } else {
                died++;
                a.how = 0;
                again.push_back(a);
            }
            b.free(i);
            free.push_back(i);
        });
        if (serve::clock_ns() - start > 300e9)
            die("a task is lost");
    }
    for (auto& [p, w] : pids)
        kill(p, SIGKILL);
    while (wait(nullptr) > 0) {
    }
    const size_t n = 4000000 - Board::KEPT;
    std::vector<unsigned char> in(n / 4096);
    for (u32 i = 0; i < 200; i++) {
        mincore(b.room(i) + Board::KEPT, in.size() * 4096, in.data());
        for (unsigned char x : in)
            if (x & 1)
                die("memory that is not given back");
    }
    printf("ok %lu tasks, %lu given again, %u workers, %lu of them killed from outside\n", done, died, made, killed);
}
