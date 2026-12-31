// Readers of the files for auditing agents (LAYOUT.md, made by sessions.py): calls.bin, the tool calls of a segment,
// and sess.bin, one row per session. All of them are optional: without a file, a reader is false and an index opens as
// ever.
#pragma once
#include "index/fields.hpp"
namespace ilogs_search {
constexpr u32 NO_EVENT = ~0u;

// A file of named arrays
class Arrays {
public:
    // stamp: of the session column. A file that is missing, cut off or made for other events is not used
    bool open(const std::string& path, bool ram, u64 ndocs, u64 stamp) {
        if (access(path.c_str(), F_OK))
            return false;
        file.open_whole(path, ram);
        const u64* head = (const u64*)file.p;
        if (file.n < HEADER || head[0] != MAGIC || head[1] != ndocs || head[3] != file.n || head[4] != stamp) {
            Region::left_aside(path);
            return false;
        }
        if (head[2] > (file.n - HEADER) / sizeof(Entry))
            return false;
        entries = (const Entry*)(file.p + HEADER);
        count = head[2];
        for (u64 i = 0; i < count; i++) {
            const Entry& e = entries[i];
            if (e.width > 8 || e.offset > file.n || (e.width && e.n > (file.n - e.offset) / e.width)) {
                count = 0;
                return false;
            }
        }
        return true;
    }
    // null: no array of this name, type and length
    template <class T> const T* get(const char* name, u64 n) const {
        const Entry* e = find(name);
        return e && e->width == sizeof(T) && e->n == n ? (const T*)(file.p + e->offset) : nullptr;
    }
    u64 size(const char* name) const {
        const Entry* e = find(name);
        return e ? e->n : 0;
    }

    // of the session numbers of all events, at up to 1024 places. As stamp_of in arrays.py
    static u64 stamp_of(const Col& session, u64 n) {
        u64 x = n;
        for (u64 d = 0; d < n; d += n / 1024 + 1) {
            x = (x ^ session.at(d)) * 0x9E3779B97F4A7C15ULL;
            x ^= x >> 29;
        }
        return x;
    }

private:
    static constexpr u64 MAGIC = 0x3259415252414C49ULL, HEADER = 64;
    struct Entry {
        char name[24];
        u64 width, offset, n;
    };
    const Entry* find(const char* name) const {
        for (u64 i = 0; i < count; i++)
            if (!strncmp(entries[i].name, name, sizeof entries[i].name))
                return entries + i;
        return nullptr;
    }
    Region file;
    const Entry* entries = nullptr;
    u64 count = 0;
};

// The tool calls: the hash of name and arguments, the event with the result, whether that is an error
class CallTable {
public:
    struct Call {
        u32 event = NO_EVENT;
        u64 hash = 0;           // 0: the event makes no call
        u32 result = NO_EVENT;  // NO_EVENT: not in the log
        bool failed = false;
        u32 mark = 0;  // 31 bits of its id, 0: none (and in files of older versions)
    };
    // The open ends of the sessions that have a name, by session: calls without a result here, and results without a
    // call before them (sessions.py, _ends). A segment of an older version does not have them
    struct Ends {
        const u32 *open_event = nullptr, *open_wait = nullptr, *late_event = nullptr;
        const u64 *open_id = nullptr, *late_id = nullptr;
        const u8* late_failed = nullptr;
        u64 open = 0, late = 0;
        explicit operator bool() const {
            return open_event && open_wait && open_id && late_event && late_id && late_failed;
        }
    };
    void open(const std::string& dir, bool ram, u64 ndocs, u64 stamp) {
        if (!file.open(dir + "/calls.bin", ram, ndocs, stamp))
            return;
        n = file.size("event");
        nmore = file.size("more_event");
        nlinks = file.size("child");
        has = file.get<u64>("has", ndocs / 64 + 1);
        rank = file.get<u32>("rank", ndocs / 512 + 1);
        first = {file.get<u32>("event", n), file.get<u64>("hash", n), file.get<u32>("result", n),
                 file.get<u8>("failed", n), file.get<u32>("mark", n)};
        more = {file.get<u32>("more_event", nmore), file.get<u64>("more_hash", nmore),
                file.get<u32>("more_result", nmore), file.get<u8>("more_failed", nmore),
                file.get<u32>("more_mark", nmore)};
        ends.open = file.size("open_event");
        ends.late = file.size("late_event");
        ends.open_event = file.get<u32>("open_event", ends.open);
        ends.open_wait = file.get<u32>("open_wait", ends.open);
        ends.open_id = file.get<u64>("open_id", ends.open);
        ends.late_event = file.get<u32>("late_event", ends.late);
        ends.late_id = file.get<u64>("late_id", ends.late);
        ends.late_failed = file.get<u8>("late_failed", ends.late);
        child = file.get<u32>("child", nlinks);
        parent = file.get<u32>("parent", nlinks);
        follows = file.get<u64>("follows", ndocs / 64 + 1);
        up = file.get<u32>("up", nlinks);
        down = file.get<u32>("down", nlinks);
        events = ndocs;
        nfar = file.size("answer");
        answer = file.get<u32>("answer", nfar);
        answered = file.get<u32>("answered", nfar);
        ok = has && rank && first.whole() && more.whole() && child && parent && follows && up && down && answer &&
             answered;
    }
    explicit operator bool() const { return ok; }

    // the first call of an event; hash 0: none
    u64 hash(u64 d) const { return calls(d) ? first.hash[index(d)] : 0; }
    Call at(u64 d) const { return calls(d) ? first.at(index(d)) : Call{}; }
    bool calls(u64 d) const { return has[d >> 6] >> (d & 63) & 1; }

    // f(Call) for all calls of the events from a to b - 1, in order, those of one event one after another
    template <class F> void each(u64 a, u64 b, F f) const {
        u64 j = std::lower_bound(more.event, more.event + nmore, (u32)a) - more.event;
        for (u64 i = index(a); i < n && first.event[i] < b; i++) {
            f(first.at(i));
            while (j < nmore && more.event[j] < first.event[i])
                j++;
            for (; j < nmore && more.event[j] == first.event[i]; j++)
                f(more.at(j));
        }
    }

    // the parent that the event names, if it is not the event before; else NO_EVENT
    u32 far_parent(u64 d) const {
        const u32* x = std::lower_bound(child, child + nlinks, (u32)d);
        return x < child + nlinks && *x == d ? parent[x - child] : NO_EVENT;
    }
    // the parent that the event names, else NO_EVENT
    u32 parent_of(u64 d) const { return names_previous(d) ? (u32)(d - 1) : far_parent(d); }
    // f(event) for the events that name event d as their parent, ascending
    template <class F> void children_of(u64 d, F f) const {
        const u32 next = d + 1 < events && names_previous(d + 1) ? (u32)(d + 1) : NO_EVENT;
        bool told = next == NO_EVENT;
        for (const u32* x = std::lower_bound(up, up + nlinks, (u32)d); x < up + nlinks && *x == d; x++) {
            const u32 child = down[x - up];
            if (!told && child > next) {
                f(next);
                told = true;
            }
            f(child);
        }
        if (!told)
            f(next);
    }
    // f(event) for the events whose calls have their result in event d, ascending. Mostly it is the event before
    template <class F> void calls_of_result(u64 d, F f) const {
        for (const u32* x = std::lower_bound(answer, answer + nfar, (u32)d); x < answer + nfar && *x == d; x++)
            f(answered[x - answer]);
        if (!d)
            return;
        bool before = false;
        each(d - 1, d, [&](const Call& c) { before |= c.result == d; });
        if (before)
            f((u32)(d - 1));
    }
    u64 size() const { return n + nmore; }
    Ends ends;

private:
    struct Columns {
        const u32* event = nullptr;
        const u64* hash = nullptr;
        const u32* result = nullptr;
        const u8* failed = nullptr;
        const u32* mark = nullptr;
        bool whole() const { return event && hash && result && failed; }
        Call at(u64 i) const { return {event[i], hash[i], result[i], failed[i] != 0, mark ? mark[i] : 0}; }
    };
    bool names_previous(u64 d) const { return follows[d >> 6] >> (d & 63) & 1; }
    // events with calls before event d
    u64 index(u64 d) const {
        u64 k = rank[d >> 9];
        for (u64 w = d >> 9 << 3; w < d >> 6; w++)
            k += __builtin_popcountll(has[w]);
        return k + __builtin_popcountll(has[d >> 6] & ((1ULL << (d & 63)) - 1));
    }
    Arrays file;
    bool ok = false;
    u64 n = 0, nmore = 0, nlinks = 0, nfar = 0;
    u64 events = 0;  // of the segment
    const u64 *has = nullptr, *follows = nullptr;
    const u32 *up = nullptr, *down = nullptr;
    const u32 *rank = nullptr, *child = nullptr, *parent = nullptr, *answer = nullptr, *answered = nullptr;
    Columns first, more;
};

// What is known of one session, in one segment or in all of them. Events are numbers of the whole index
struct SessionRow {
    static constexpr u64 NONE = ~0ULL;
    u64 first = NONE, events = 0, bytes = 0, calls = 0, failed = 0, open = 0, errors = 0, last_error = NONE, user = 0,
        assistant = 0;
    u64 distinct = 0, top_same = 0, top_hash = 0;
    u64 max_repeat = 0, repeat_event = NONE, max_failed = 0, failed_event = NONE;
    u64 head = 0, head_hash = 0, head_failed = 0;
    u64 tail = 0, tail_hash = 0, tail_event = NONE, tail_failed = 0, tail_failed_event = NONE;
    u64 time_first = 0, time_last = 0, max_gap = 0, agents = 0, spawn_event = NONE;

    // the row of the same session in the next segment
    void join(const SessionRow& next) {
        if (!next.events)
            return;
        if (!events) {
            *this = next;
            return;
        }
        join_calls(next);
        events += next.events;
        bytes += next.bytes;
        calls += next.calls;
        failed += next.failed;
        open += next.open;
        errors += next.errors;
        user += next.user;
        assistant += next.assistant;
        distinct += next.distinct;
        if (next.last_error != NONE)
            last_error = next.last_error;
        if (next.top_same > top_same) {
            top_same = next.top_same;
            top_hash = next.top_hash;
        }
        if (next.time_first) {
            if (time_last && next.time_first > time_last)
                max_gap = std::max(max_gap, next.time_first - time_last);
            time_first = time_first ? std::min(time_first, next.time_first) : next.time_first;
            time_last = std::max(time_last, next.time_last);
        }
        max_gap = std::max(max_gap, next.max_gap);
        agents = std::max(agents, next.agents);
        if (spawn_event == NONE)
            spawn_event = next.spawn_event;
    }

private:
    // Rows of the same call: the last one here and the first one there are one row if their calls are equal
    void join_calls(const SessionRow& next) {
        if (!next.calls)
            return;
        if (!calls) {
            take_calls(next);
            return;
        }
        const bool same = tail_hash == next.head_hash;
        const u64 row = same ? tail + next.head : 0,
                  bad = same && next.head_failed ? tail_failed + next.head_failed : 0;
        const bool one_here = head == calls, one_there = next.head == next.calls;
        // of equally long rows the first one counts, as in one segment: the row over the border is before those inside
        // `next`
        if (row > max_repeat)
            max_repeat = row, repeat_event = tail_event;
        if (next.max_repeat > max_repeat)
            max_repeat = next.max_repeat, repeat_event = next.repeat_event;
        if (bad > max_failed)
            max_failed = bad, failed_event = tail_failed ? tail_failed_event : next.failed_event;
        if (next.max_failed > max_failed)
            max_failed = next.max_failed, failed_event = next.failed_event;
        if (one_here && same) {
            if (head_failed == calls)
                head_failed += next.head_failed;
            head += next.head;
        }
        if (one_there && same) {
            const bool all = next.tail_failed == next.calls;
            if (all && !tail_failed)
                tail_failed_event = next.tail_failed_event;
            tail_failed = all ? tail_failed + next.tail_failed : next.tail_failed;
            if (!all)
                tail_failed_event = next.tail_failed_event;
            tail += next.tail;
            return;
        }
        tail = next.tail, tail_hash = next.tail_hash, tail_event = next.tail_event;
        tail_failed = next.tail_failed, tail_failed_event = next.tail_failed_event;
    }
    void take_calls(const SessionRow& x) {
        max_repeat = x.max_repeat, repeat_event = x.repeat_event, max_failed = x.max_failed,
        failed_event = x.failed_event;
        head = x.head, head_hash = x.head_hash, head_failed = x.head_failed;
        tail = x.tail, tail_hash = x.tail_hash, tail_event = x.tail_event;
        tail_failed = x.tail_failed, tail_failed_event = x.tail_failed_event;
        top_same = x.top_same, top_hash = x.top_hash;
    }
};

// sess.bin of a segment: a row for every code of the column "session"
class SessionTable {
public:
    void open(const std::string& dir, bool ram, u64 ndocs, u64 stamp, u64 sessions) {
        n = sessions;
        ok = file.open(dir + "/sess.bin", ram, ndocs, stamp) && file.get<u32>("events", n);
        for (size_t i = 0; ok && i < FIELDS.size(); i++) {
            narrow[i] = file.get<u32>(FIELDS[i].name, n);
            wide[i] = file.get<u64>(FIELDS[i].name, n);
            ok = narrow[i] || wide[i];
        }
        if (!ok)
            return;
        agents = file.get<u32>("agents", n);
        spawn_event = file.get<u32>("spawn_event", n);
        for (size_t f = 0; f < WHO.size(); f++)
            who[f] = file.get<u32>(WHO[f], n);
    }
    explicit operator bool() const { return ok; }
    u64 size() const { return n; }

    struct Field {
        const char* name;
        u64 SessionRow::* member;
        bool event;  // an event number, which gets the first event of the segment added
    };
    using R = SessionRow;
    static constexpr std::array<Field, 28> FIELDS = {{{"first", &R::first, true},
                                                      {"events", &R::events, false},
                                                      {"bytes", &R::bytes, false},
                                                      {"calls", &R::calls, false},
                                                      {"failed", &R::failed, false},
                                                      {"open", &R::open, false},
                                                      {"errors", &R::errors, false},
                                                      {"last_error", &R::last_error, true},
                                                      {"user", &R::user, false},
                                                      {"assistant", &R::assistant, false},
                                                      {"distinct", &R::distinct, false},
                                                      {"top_same", &R::top_same, false},
                                                      {"top_hash", &R::top_hash, false},
                                                      {"max_repeat", &R::max_repeat, false},
                                                      {"repeat_event", &R::repeat_event, true},
                                                      {"max_failed", &R::max_failed, false},
                                                      {"failed_event", &R::failed_event, true},
                                                      {"head", &R::head, false},
                                                      {"head_hash", &R::head_hash, false},
                                                      {"head_failed", &R::head_failed, false},
                                                      {"tail", &R::tail, false},
                                                      {"tail_hash", &R::tail_hash, false},
                                                      {"tail_event", &R::tail_event, true},
                                                      {"tail_failed", &R::tail_failed, false},
                                                      {"tail_failed_event", &R::tail_failed_event, true},
                                                      {"time_first", &R::time_first, false},
                                                      {"time_last", &R::time_last, false},
                                                      {"max_gap", &R::max_gap, false}}};
    // code: of the session in this segment; base: the first event of the segment in the index
    SessionRow row(u32 code, u64 base) const {
        SessionRow r;
        for (size_t i = 0; i < FIELDS.size(); i++) {
            const u64 x = narrow[i] ? narrow[i][code] : wide[i][code];
            r.*FIELDS[i].member = !FIELDS[i].event ? x : x == NO_EVENT ? SessionRow::NONE : base + x;
        }
        if (agents)
            r.agents = agents[code];
        if (spawn_event && spawn_event[code] != NO_EVENT)
            r.spawn_event = base + spawn_event[code];
        return r;
    }
    static constexpr std::array<const char*, 4> WHO = {"run", "agent", "parent_agent", "spawn_call"};
    // the code of the session in the swarm column WHO[f], 0: not known
    u32 code_of(size_t f, u32 session) const { return who[f] ? who[f][session] : 0; }

private:
    Arrays file;
    bool ok = false;
    u64 n = 0;
    std::array<const u32*, 28> narrow{};
    std::array<const u64*, 28> wide{};
    const u32 *agents = nullptr, *spawn_event = nullptr;
    std::array<const u32*, 4> who{};
};

// Both files of a segment
struct SessionFiles {
    CallTable calls;
    SessionTable sessions;
    void open(const std::string& dir, bool ram, const Cols& fields) {
        const auto s = fields.c.find("session");
        if (s == fields.c.end())
            return;
        const u64 stamp = Arrays::stamp_of(s->second, fields.n);
        calls.open(dir, ram, fields.n, stamp);
        sessions.open(dir, ram, fields.n, stamp, s->second.values.size());
    }
};

// Memory that a vector does not fill with empty rows first; the real ones are written by several threads
template <class T> struct Unfilled : std::allocator<T> {
    template <class U> struct rebind {
        using other = Unfilled<U>;
    };
    template <class U> void construct(U*) {}
    template <class U, class... A> void construct(U* p, A&&... a) { new (p) U(std::forward<A>(a)...); }
};

// The sessions of all segments, those with the same name as one: first the codes of the first segment, then new names
struct AllSessions {
    static constexpr auto& WHO = SessionTable::WHO;
    std::vector<std::string_view> names;  // of the index, which must stay open
    std::vector<SessionRow, Unfilled<SessionRow>> rows;
    std::array<std::vector<u32>, 4> who;                 // per session a number in who_values, 0: not known
    std::array<std::vector<std::string>, 4> who_values;  // number 0: ""

    AllSessions() {
        for (auto& v : who_values)
            v.assign(1, "");
    }
    // the next segment. false: it has no table
    bool add(const Cols& fields, u64 base) {
        if (!fields.session_files || !fields.session_files->sessions)
            return false;
        const SessionTable& table = fields.session_files->sessions;
        const Names& here = fields.c.at("session").values;
        const bool alone = names.empty();  // names are looked up only from the second segment on
        if (!alone && number.empty())
            for (u32 k = 0; k < names.size(); k++)
                number.emplace(names[k], k);
        std::vector<u32> place(here.size());
        if (alone)
            fill(here, table, base, place);
        for (u32 i = 0; !alone && i < here.size(); i++) {
            const u32 k = number.emplace(here[i], (u32)names.size()).first->second;
            place[i] = k;
            if (k == names.size()) {
                names.push_back(here[i]);
                rows.push_back(table.row(i, base));
                for (auto& w : who)
                    w.push_back(0);
            } else {
                rows[k].join(table.row(i, base));
            }
        }
        for (size_t f = 0; f < WHO.size(); f++)
            add_who(f, fields, table, place);
        return true;
    }

private:
    // the first segment: a row per code, nothing to join
    void fill(const Names& here, const SessionTable& table, u64 base, std::vector<u32>& place) {
        const size_t n = here.size();
        names.resize(n);
        rows.resize(n);
        for (auto& w : who)
            w.resize(n);
#pragma omp parallel for schedule(static) num_threads(n < 4096 ? 1 : 8)
        for (size_t i = 0; i < n; i++) {
            names[i] = here[i];
            place[i] = (u32)i;
            rows[i] = table.row((u32)i, base);
        }
    }
    void add_who(size_t f, const Cols& fields, const SessionTable& table, const std::vector<u32>& place) {
        const auto c = fields.c.find(WHO[f]);
        if (c == fields.c.end())
            return;
        const Names& values = c->second.values;
        std::vector<u32> number_of(values.size());  // of a code of this segment, 0: not looked up yet
        for (u32 i = 0; i < place.size(); i++) {
            const u32 code = table.code_of(f, i);
            if (!code || who[f][place[i]])
                continue;
            u32& k = number_of.at(code);
            if (!k) {
                const auto [at, fresh] = value_number[f].emplace(values[code], (u32)who_values[f].size());
                if (fresh)
                    who_values[f].emplace_back(values[code]);
                k = at->second;
            }
            who[f][place[i]] = k;
        }
    }
    std::unordered_map<std::string_view, u32> number;
    std::array<std::unordered_map<std::string, u32>, 4> value_number;
};
}  // namespace ilogs_search
