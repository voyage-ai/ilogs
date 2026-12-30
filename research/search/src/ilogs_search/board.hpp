// The memory that a server (workers.hpp) shares with the processes that search for it (python/work.hpp): tasks, their
// answers, and who sleeps. It is made before those are forked. A task that is put here is taken by the next worker that
// is done with its last one, without a message, and its answer is left in the same place. Only who sleeps has to be
// woken by a call of the system, so the busier a server is the fewer of them each search needs: with a socket for each
// worker it needed about seven.
//   A process may end at any moment. What it was doing is known then: one step (take) makes a task that of a worker
//   and says of which, and everything else that it might leave half done is done by the next one or by the server.
#pragma once
#include <linux/futex.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <new>
#include <stdexcept>
#include <utility>
#include "core/types.hpp"

namespace ilogs_search::serve {

static inline u64 clock_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000000000ULL + t.tv_nsec;
}

class Board {
public:
    static constexpr u32 SLOTS = 4096;          // tasks here at the same time; the others wait in the server
    static constexpr u32 SEATS = 2048;          // workers at the same time
    static constexpr u32 THREADS = SLOTS / 64;  // of the server, at most
    static constexpr u64 SOON = 20000;          // ns until one that was woken takes a task, if nothing is wrong
    static constexpr size_t ROOM = 1ULL << 28;  // bytes of a request or an answer. Only what is used takes memory
    static constexpr size_t KEPT = 1ULL << 16;  // so many of them stay in memory
    // Of the time of each worker 1 / FAIR is for LATER while NOW has tasks too, and of its tasks from LATER one in FAIR
    // is that whose search has used least, not that with the lowest order. The oldest go first so that none waits long;
    // but where hundreds of long searches wait, one that needs only a little more would wait for all of them
    static constexpr long long FAIR = 4;
    static constexpr long long SLICE = 2000000;  // ns of a task of LATER, about. What a worker owes is never more
    // The queues. NOW: the first task of a search, which most searches are done with. LATER: the rest of longer ones,
    // so that these do not hold up the others (FAIR). ALONE: for the worker that is a process of its own
    enum Line : u8 { NOW, LATER, ALONE };
    // A search that has used workers for longer is long, and so is what a worker does for longer. Long ones have at
    // most 7 of 8 workers: with every worker busy on a few of them each short search waited until one of their parts
    // ended. What the others leave of their CPUs goes to long searches too: as many more workers (LOW) do only these,
    // with a priority so low that they run only where a CPU has nothing else to do
    static constexpr u64 LONG = 20000000;  // ns
    static constexpr size_t SPARED = 8;    // serve.py has the same number
    enum Kind : u32 { ANY, SOLO, LOW };    // of workers. SOLO: the one that is a process of its own
    enum Group : u8 { SHORT, ONE, REST };  // of tasks, by who is woken: ANY; SOLO; for long ones ANY, else LOW
    enum : u64 { FREE, QUEUED, TAKEN, DONE, DIED };  // the state of a slot, in its lowest bits

    struct alignas(64) Slot {
        // the worker << 5; with QUEUED: its place in the queue (LATER: its key) << 5 | the queue << 3
        std::atomic<u64> state{FREE};
        std::atomic<u32> age{0};       // only workers from this age on have its pieces
        std::atomic<bool> off{false};  // nobody waits for it any more
        bool waits = false;            // as in Task
        size_t size = 0;               // of the request, then of the answer
        size_t most = 0;               // of both
        u64 took = 0;                  // ns of the worker
        u32 turn = 0;                  // makes the keys of LATER differ
    };

    // each thread of the server has `each` slots, those of thread t from t * each on
    explicit Board(u32 threads) : each(SLOTS / 64 / threads * 64) {
        if (!each)
            throw std::invalid_argument("too many threads");
        // Where addresses are limited (ulimit -v) or all of them count as memory (vm.overcommit_memory = 2) there is
        // less room, so that three times as much is left for all else
        void* p = MAP_FAILED;
        for (; room_ >= 1 << 16; room_ /= 2) {
            const size_t n = HEAD + SLOTS * room_;
            const auto map = [](size_t n) {
                return mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            };
            if ((p = map(4 * n)) == MAP_FAILED)
                continue;
            munmap((char*)p + n, 3 * n);
            break;
        }
        if (p == MAP_FAILED)
            throw std::runtime_error("no memory to share with the workers");
        if (room_ < ROOM)
            fprintf(stderr, "ilogs: addresses are limited here, so a query or an answer may have %zu KB at most\n",
                    room_ >> 10);
        madvise(p, HEAD + SLOTS * room_, MADV_DONTDUMP);
        s = new (p) Shared();
        for (u32 i = 0; i < threads; i++)
            s->thread[i].wake = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    }
    Board(const Board&) = delete;
    const u32 each;

    Slot& slot(u32 i) { return s->slot[i]; }
    char* room(u32 i) { return (char*)s + HEAD + i * room_; }
    size_t room() const { return room_; }  // bytes of each

    // ---- damaged files. A piece is named here once by whoever finds it (a worker, also while it ends of it, the process
    // that opens the pieces, or the one that checks them), and from then on the server asks nobody here for it, and all
    // processes leave it out of their index: searches read some files of segments that they are not to search. When its
    // files are whole again other workers open them: what those before them (by age) still say about it does not count
    static constexpr u32 PIECES = 1 << 20;
    // true: it is new. Nothing in this may be more than a signal handler can do
    bool damaged(u32 piece, u32 age = ~0u) {
        if (piece >= PIECES || age < s->since[piece] || s->damaged[piece].exchange(1))
            return false;
        s->changes++;
        return true;
    }
    bool is_damaged(u32 piece) const {
        return piece < PIECES && s->damaged[piece].load(std::memory_order_relaxed);
    }
    void repaired(u32 piece, u32 age) {
        if (is_damaged(piece)) {
            s->since[piece] = age;
            s->damaged[piece] = 0;
            s->changes++;
        }
    }
    u32 changes() const { return s->changes.load(std::memory_order_acquire); }

    // ---- the server
    // a task that is in its slot. order, used: only of LATER (as in Task)
    void put(u32 i, Line line, u64 order = 0, u64 used = 0) {
        if (line == LATER) {
            // never the same as the one before in this slot, which a worker may still hold in its hand
            const u64 key = (order >> 8 << 8 | (++s->slot[i].turn & 255)) << 5 >> 5;
            s->slot[i].state = key << 5 | LATER << 3 | QUEUED;
            s->later.used[i] = used;
            s->later.key[i] = key;
            s->later.some |= 1ULL << i / 64;
        } else {
            Queue& q = s->queue[line];
            const u64 at = q.tail++;
            s->slot[i].state = at << 5 | line << 3 | QUEUED;
            q.slot[at % SLOTS] = at << 16 | i;
        }
        wake(line == ALONE ? ONE : line == LATER && used > LONG ? REST : SHORT);
    }
    // Wakes a worker that sleeps, unless one has just been woken that has not taken a task yet: that one wakes the next
    // if more tasks wait, so that of many tasks that come together the server pays for one call
    void wake(Group g) {
        std::atomic<u64>& woken = s->woken[g];
        const u64 now = clock_ns(), last = woken;
        if (last && now < last + SOON)
            return;
        // again: one may have gone to sleep, and a thread that put a task then have seen that another one is woken
        do {
            woken = now;  // before it can know that it was woken: it sets this back
            if (((g != REST || room_for_long()) && ring_one(s->crew[g == ONE])) ||
                (g == REST && ring_one(s->crew[LOW])))
                return;
            woken = 0;
        } while (waiting(g) && idle(g));
    }
    size_t waiting(Group g) const {
        const auto in = [&](Line x) {
            const u64 head = s->queue[x].head;  // first: the other one only grows
            return s->queue[x].tail - head;
        };
        if (g == ONE)
            return in(ALONE);
        size_t n = g == SHORT ? in(NOW) : 0;
        for (u64 x = s->later.some; x; x &= x - 1)
            for (u32 i = 0, a = 64 * __builtin_ctzll(x); i < 64; i++)
                n += s->later.key[a + i] && (s->later.used[a + i] > LONG) == (g == REST);
        return n;
    }
    size_t idle(Group g) const {
        const auto in = [&](Kind k) {
            size_t n = 0;
            for (auto& x : s->crew[k].idle)
                n += __builtin_popcountll(x);
            return n;
        };
        return g == REST ? std::min(in(ANY), room_for_long()) + in(LOW) : in(g == ONE ? SOLO : ANY);
    }
    // how many more workers may take a long one. The first part of a search may turn out to be long too
    size_t room_for_long() const {
        const u64 now = clock_ns();
        size_t all = 0, are = 0;
        for (u32 w = 0; w < SEATS / 64; w++)
            for (u64 x = s->any[w]; x; x &= x - 1) {
                const Seat& y = s->seat[w * 64 + __builtin_ctzll(x)];
                const u64 since = y.since;
                all++;
                are += since && (y.is_long || now >= since + LONG);
            }
        const size_t most = std::max<size_t>(1, all - (all + SPARED - 1) / SPARED);
        return most - std::min(most, are);
    }
    // since when a worker does its task (0: it has none), and whether that waits for the disk
    std::pair<u64, bool> since(u32 worker) const {
        const Seat& x = s->seat[worker % SEATS];
        return {x.since, x.waits};
    }
    // A process has ended with this worker: its task is DIED, if it had one that is not DONE
    void ended(u32 worker) {
        for (auto& q : s->crew)
            q.idle[worker % SEATS / 64] &= ~(1ULL << worker % 64);
        s->any[worker % SEATS / 64] &= ~(1ULL << worker % 64);
        s->seat[worker % SEATS].since = 0;
        for (u32 i = 0; i < SLOTS; i++) {
            u64 x = (u64)worker << 5 | TAKEN;
            if (s->slot[i].state.compare_exchange_strong(x, (u64)worker << 5 | DIED) || x == ((u64)worker << 5 | DONE))
                tell(i);  // of one that is DONE too: it may have ended before it said so
        }
        nudge();
    }
    // others are woken for the tasks that wait: who was woken for them may have ended
    void nudge() {
        for (Group g : {SHORT, ONE, REST})
            pass_on(g);
    }
    int bell(u32 thread) const { return s->thread[thread].wake; }
    void call(u32 thread) {
        const u64 one = 1;
        if (write(s->thread[thread].wake, &one, 8) < 0) {  // it is full: the thread wakes up anyway
        }
    }
    // before a thread of the server sleeps; false: there are answers
    bool sleep(u32 thread) {
        Thread& t = s->thread[thread];
        t.asleep = true;
        for (u32 i = 0; i < each / 64; i++)
            if (t.done[i])
                return false;
        return true;
    }
    void awake(u32 thread) { s->thread[thread].asleep = false; }
    // calls f(slot) for each task of this thread that is DONE or DIED
    template <class F> void done(u32 thread, F f) {
        for (u32 w = 0; w < each / 64; w++) {
            auto& x = s->thread[thread].done[w];
            for (u64 bits = x ? x.exchange(0) : 0; bits; bits &= bits - 1) {
                const u32 i = thread * each + w * 64 + __builtin_ctzll(bits);
                const u64 kind = s->slot[i].state & 7;
                if (kind == DONE || kind == DIED)  // else it was told twice
                    f(i);
            }
        }
    }
    void free(u32 i) {
        Slot& x = s->slot[i];
        if (x.most > KEPT)
            madvise(room(i) + KEPT, x.most - KEPT, MADV_REMOVE);
        x.most = 0;
        x.state = FREE;
    }

    // ---- a worker
    // The next task, or -1 when it has to end. kind: as Kind
    int next(u32 worker, u32 age, u32 kind, const std::atomic<bool>& quit) {
        Seat& me = s->seat[worker % SEATS];
        std::atomic<u64>& idle = s->crew[kind].idle[worker % SEATS / 64];
        const u64 bit = 1ULL << worker % 64;
        if (kind == ANY && !(s->any[worker % SEATS / 64] & bit))
            s->any[worker % SEATS / 64] |= bit;
        const auto wanted = [&] {
            return kind == SOLO  ? waiting(ONE)
                   : kind == LOW ? waiting(REST)
                                 : waiting(SHORT) || (waiting(REST) && room_for_long());
        };
        bool woken = false;
        for (;;) {
            if (quit) {
                nudge();  // it may have been woken for a task
                return -1;
            }
            const Line first = kind == SOLO ? ALONE : kind == LOW || me.owes > 0 ? LATER : NOW;
            int i = take(first, worker, age, kind == LOW);
            if (i < 0 && kind == ANY)
                i = take(first == NOW ? LATER : NOW, worker, age);
            if (woken) {
                woken = false;
                if (kind != LOW)
                    pass_on(kind == SOLO ? ONE : SHORT);
                if (kind != SOLO)
                    pass_on(REST);
            }
            if (i >= 0)
                return i;
            idle |= bit;
            if (!wanted() && !quit)
                futex(me.bell, FUTEX_WAIT, 0);
            else
                __builtin_ia32_pause();
            woken = !(idle.fetch_and(~bit) & bit);  // who takes the bit away wakes it
            me.bell = 0;
        }
    }
    void begin(u32 worker, u64 now, bool waits) {
        s->seat[worker % SEATS].waits = waits;
        s->seat[worker % SEATS].since = now;
    }
    // the answer is in the slot
    void finish(u32 worker, u32 i) {
        Seat& me = s->seat[worker % SEATS];
        const u64 took = s->slot[i].took = me.since ? clock_ns() - me.since : 0;
        me.owes = std::clamp(me.owes + (long long)took / FAIR - (me.later ? (long long)took : 0), -SLICE, SLICE);
        me.since = 0;
        s->slot[i].state = (u64)worker << 5 | DONE;
        tell(i);
    }
    void ring(u32 worker) {
        s->seat[worker % SEATS].bell = 1;
        futex(s->seat[worker % SEATS].bell, FUTEX_WAKE, 1);
    }

private:
    struct alignas(64) Queue {
        alignas(64) std::atomic<u64> head{1};
        alignas(64) std::atomic<u64> tail{1};
        std::atomic<u64> slot[SLOTS];  // by place: place << 16 | slot
    };
    // The tasks of LATER, by slot. No list has to be kept in order, which a worker might leave half done when it ends
    struct alignas(64) Later {
        std::atomic<u64> some{0};                      // a bit for each 64 slots of which one may have a key
        alignas(64) std::atomic<u64> key[SLOTS] = {};  // 0: none. The lowest is that with the lowest order
        std::atomic<u64> used[SLOTS] = {};
    };
    struct alignas(64) Crew {
        std::atomic<u64> idle[SEATS / 64];  // a bit for each worker that sleeps or is about to
    };
    struct alignas(64) Seat {
        std::atomic<u32> bell{0};
        std::atomic<bool> waits{false};
        std::atomic<bool> is_long{false};  // its task is of a search known as long
        std::atomic<u64> since{0};
        // only its worker uses these
        long long owes = 0;  // ns to LATER
        u32 turn = 0;        // tasks from there
        bool later = false;  // its last one was from there
    };
    struct alignas(64) Thread {
        std::atomic<bool> asleep{false};
        int wake = -1;                                  // an eventfd, which all processes have by the same number
        alignas(64) std::atomic<u64> done[SLOTS / 64];  // a bit for each of its slots with an answer
    };
    struct Shared {
        Queue queue[3];  // by Line; that of LATER is not used
        Later later;
        Crew crew[3];                             // by Kind
        std::atomic<u64> any[SEATS / 64];         // a bit for each worker that is ANY
        alignas(64) std::atomic<u64> woken[3]{};  // by Group: when the last one was woken; 0: it has taken a task
        Slot slot[SLOTS];
        Seat seat[SEATS];
        Thread thread[THREADS];
        alignas(64) std::atomic<u32> changes{0};  // of these
        std::atomic<u8> damaged[PIECES];  // the memory is 0 at first
        std::atomic<u32> since[PIECES];   // the first age of the workers that opened its files after a repair
    };
    static constexpr size_t HEAD = (sizeof(Shared) + 4095) / 4096 * 4096;
    Shared* s;
    size_t room_ = ROOM;

    // who was woken for these has come: if more tasks wait it wakes the next one
    void pass_on(Group g) {
        s->woken[g] = 0;
        if (waiting(g))
            wake(g);
    }
    // Wakes one that sleeps; false: there is none. Numbers that follow each other are of one process, whose threads
    // wait for each other when they ask the system for memory: so every eighth first
    bool ring_one(Crew& q) {
        for (u64 some = 0x0101010101010101; some; some = some << 1 & ~0x0101010101010101)
            for (u32 w = 0; w < SEATS / 64; w++)
                for (u64 x = q.idle[w] & some; x; x &= x - 1) {
                    const u64 bit = x & -x;
                    if (q.idle[w].fetch_and(~bit) & bit) {
                        ring(w * 64 + __builtin_ctzll(bit));
                        return true;
                    }
                }
        return false;
    }
    static void futex(std::atomic<u32>& x, int what, u32 n) { syscall(SYS_futex, &x, what, n, nullptr, nullptr, 0); }
    // The first of the queue. The one step that counts is that the slot gets the name of the worker; the head of the
    // queue is moved by whoever comes next, if this one ends before it does so
    int take(Line line, u32 worker, u32 age, bool only_long = false) {
        Seat& me = s->seat[worker % SEATS];
        if ((me.later = line == LATER)) {
            const int i = take_later(worker, age, me.turn % FAIR == 0, only_long);
            me.turn += i >= 0;
            me.is_long = i >= 0 && s->later.used[i] > LONG;
            return i;
        }
        me.is_long = false;
        Queue& q = s->queue[line];
        for (;;) {
            u64 at = q.head;
            if (at == q.tail)
                return -1;
            const u64 e = q.slot[at % SLOTS];
            const u32 i = e & (SLOTS - 1);
            Slot& x = s->slot[i];
            if (e >> 16 != at || x.age > age) {
                if (q.head == at)
                    return -1;  // it is not there yet, or this worker has not all pieces and is about to be told to end
                continue;
            }
            u64 was = at << 5 | line << 3 | QUEUED;
            const bool mine = x.state.compare_exchange_strong(was, (u64)worker << 5 | TAKEN);
            q.head.compare_exchange_strong(at, at + 1);
            if (mine)
                return (int)i;
        }
    }
    // The one with the lowest key, or (least) of the search that has used least. As above: the state of the slot is
    // what counts, and its key is taken away by whoever finds it next, if this one ends before it does so
    // only_long: no others; else long ones only while there is room
    int take_later(u32 worker, u32 age, bool least, bool only_long) {
        Later& q = s->later;
        const bool longs = only_long || (q.some && room_for_long());
        for (;;) {
            u64 low = ~0ULL, key = 0;
            u32 i = 0;
            for (u64 x = q.some; x; x &= x - 1) {
                const u32 w = __builtin_ctzll(x);
                const auto any = [&] {
                    bool some = false;
                    for (u32 j = 64 * w; j < 64 * w + 64; j++)
                        if (const u64 k = q.key[j]) {
                            some = true;
                            const u64 used = q.used[j], x = least ? used : k;
                            if (used > LONG ? !longs : only_long)
                                continue;
                            if (x < low || (x == low && k < key)) {
                                low = x;
                                key = k;
                                i = j;
                            }
                        }
                    return some;
                };
                if (!any()) {
                    q.some &= ~(1ULL << w);
                    if (any())  // it came in between
                        q.some |= 1ULL << w;
                }
            }
            if (!key || s->slot[i].age > age)
                return -1;
            u64 was = key << 5 | LATER << 3 | QUEUED;
            const bool mine = s->slot[i].state.compare_exchange_strong(was, (u64)worker << 5 | TAKEN);
            q.key[i].compare_exchange_strong(key, 0);
            if (mine)
                return (int)i;
        }
    }
    void tell(u32 i) {
        Thread& t = s->thread[i / each];
        t.done[i % each / 64] |= 1ULL << i % 64;
        if (t.asleep && t.asleep.exchange(false))
            call(i / each);
    }
};

}  // namespace ilogs_search::serve
