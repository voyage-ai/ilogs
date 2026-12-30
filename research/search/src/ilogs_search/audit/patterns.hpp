// The patterns of the events (index/patterns.hpp, index/pattern_text.hpp) as the audit tools use them: the patterns of
// a set of events with their numbers, the events of a pattern, what sibling sessions share and who lacks it, and rules
// on the order of patterns inside a session, checked for all sessions at once. Everything is a pass over small arrays
// (4 bytes per event); no text is read.
//
// Every segment has its own patterns.bin with its own numbers. The view joins them by the hash of a pattern, which
// is the same in every segment, into one numbering for the index. It is made at the first call that needs it, so an
// index opens as fast as without the files.
//
// An event whose labels fewer than 3 events of its segment share is "(other)" there: common in a small segment. Its own
// text is read when the view is made. If the index knows one of its patterns from another segment, it has that one;
// else it gets a pattern of its own, numbered from `patterns` on, which a condition on the text of a pattern finds as
// every other. Counts per pattern still have it under "(other)", its parent.
#pragma once
#include "audit/events.hpp"
#include "index/pattern_text.hpp"
#include "index/patterns.hpp"
#include "python/index.hpp"
#include <mutex>
#include <unordered_map>
namespace ilogs_search::audit {
constexpr u32 NO_PATTERN = 0xFFFFFFFF;

// A set of patterns, one bit each
struct PatternBits {
    std::vector<u64> words;
    explicit PatternBits(u64 patterns = 0) : words(patterns / 64 + 1, 0) {}
    void set(u32 id) { words[id >> 6] |= 1ULL << (id & 63); }
    bool has(u32 id) const { return words[id >> 6] >> (id & 63) & 1; }
};

struct PatternCount {
    u32 id = 0;
    u32 events = 0;
    u64 first = NONE;
    u64 last = 0;
};

// One side of a rule: events whose pattern is in the set, with conditions on the event itself
struct RuleSide {
    std::shared_ptr<PatternBits> patterns;  // null: any pattern
    int failed = -1;                        // 1: only events that failed, 0: only those that did not, -1: both
    bool calls = false;                     // only events that make a tool call
};

struct RuleHit {
    u64 a;
    u64 b;  // the event of B that the rule names (the failed one), or NONE
};

// A pattern that most sessions of a set have and some lack, or that only few have
struct SharedPattern {
    u32 id;
    u32 have;    // sessions with it
    u32 of;      // sessions of the set
    u32 events;  // of the pattern in the set
    u64 event;   // have < share: the first event of a session without it; else the first event with it
    bool lacking;
};

// Counts the events of every key (a pattern, or a session and a pattern) with the first and last of them, in a table
// that is as large as the keys that occur and not as the patterns of the index: a run has few of the patterns.
class EventTally {
public:
    struct Row {
        u64 key;
        u32 events;
        u64 first, last;
    };
    explicit EventTally(u64 expected) {
        size_t size = 64;
        while (size < expected * 2)
            size *= 2;
        slot_.assign(size, EMPTY);
    }
    void add(u64 key, u64 event) {
        size_t at = (key * 0x9E3779B97F4A7C15ULL) >> 20 & (slot_.size() - 1);
        while (slot_[at] != EMPTY && rows[slot_[at]].key != key)
            at = (at + 1) & (slot_.size() - 1);
        if (slot_[at] == EMPTY) {
            slot_[at] = (u32)rows.size();
            rows.push_back({key, 1, event, event});
            if (rows.size() * 2 > slot_.size())
                grow();
            return;
        }
        Row& row = rows[slot_[at]];
        row.events++;
        row.first = std::min(row.first, event);
        row.last = std::max(row.last, event);
    }
    std::vector<Row> rows;  // in the order in which the keys came; the caller sorts

private:
    static constexpr u32 EMPTY = 0xFFFFFFFF;
    void grow() {
        slot_.assign(slot_.size() * 2, EMPTY);
        for (u32 i = 0; i < rows.size(); i++) {
            size_t at = (rows[i].key * 0x9E3779B97F4A7C15ULL) >> 20 & (slot_.size() - 1);
            while (slot_[at] != EMPTY)
                at = (at + 1) & (slot_.size() - 1);
            slot_[at] = i;
        }
    }
    std::vector<u32> slot_;
};

class PatternView {
public:
    std::vector<std::shared_ptr<Shard>> made_for;  // the segments, kept open while the view lives
    std::vector<std::shared_ptr<PatternFile>> files;
    std::vector<std::vector<u32>> to_index;  // per segment: its pattern numbers as numbers of the index
    std::vector<std::vector<u32>> session;   // per segment: its session codes as session numbers of the index
    u64 sessions = 0;
    u64 patterns = 0;
    std::vector<u32> total, own, parent, frame;
    std::vector<u8> level;
    std::vector<u64> first, last, example, hash;
    std::vector<std::pair<u32, u32>> text_at;  // (segment, number there) of the text of a pattern
    std::vector<std::string> own_text;         // of the patterns from number `patterns` on
    u64 numbers() const { return patterns + own_text.size(); }

    // The view of an index; null if a segment has no patterns.bin (or one made for other events)
    static std::shared_ptr<PatternView> of(const Index& ix) {
        static Lock lock;
        std::lock_guard<Lock> guard(lock);
        auto view = std::static_pointer_cast<PatternView>(ix.pattern_view.get());
        if (view && view->made_for == ix.own)
            return view->patterns ? view : nullptr;
        view = std::make_shared<PatternView>();
        view->made_for = ix.own;
        view->make(ix);
        ix.pattern_view.set(view);
        return view->patterns ? view : nullptr;
    }

    std::string_view text_of(u32 id) const {
        return id >= patterns ? own_text[id - patterns] : files[text_at[id].first]->text_of(text_at[id].second);
    }

    // the pattern of event d of segment i
    u32 at(size_t i, u64 d) const {
        const u32 local = files[i]->pattern[d];
        return local == others_[i].local ? others_[i].of.find((u32)d)->second : to_index[i][local];
    }

    // for every pattern the one of the tree above it that is at `wanted` or coarser (the finest level: itself)
    const std::vector<u32>& level_map(int wanted) const {
        wanted = std::max(0, std::min(wanted, PATTERN_LEVELS - 1));
        std::lock_guard<Lock> guard(lazy_);
        std::vector<u32>& map = level_maps_[wanted];
        if (map.empty()) {
            map.resize(numbers());
            for (u32 id = 0; id < map.size(); id++) {
                u32 up = id < patterns ? id : parent[id];
                while (level[up] > wanted && parent[up] != NO_PATTERN)
                    up = parent[up];
                map[id] = up;
            }
        }
        return map;
    }

    // The set of `ids`, with `finer` also every pattern below one of them in the tree
    std::shared_ptr<PatternBits> bits(const std::vector<u32>& ids, bool finer) const {
        PatternBits wanted(numbers());
        for (u32 id : ids) {
            if (id >= numbers())
                throw std::runtime_error("no such pattern: p" + std::to_string(id));
            wanted.set(id);
        }
        auto out = std::make_shared<PatternBits>(wanted);
        if (!finer)
            return out;
        for (u32 id = 0; id < numbers(); id++) {
            for (u32 up = parent[id]; up != NO_PATTERN && !out->has(id); up = parent[up]) {
                if (wanted.has(up))
                    out->set(id);
            }
        }
        return out;
    }

    // The patterns whose text holds every one of `pieces`, ascending
    std::vector<u32> with_text(const std::vector<std::string>& pieces) const {
        std::vector<u8> hit(numbers(), 0);
#pragma omp parallel for schedule(static) num_threads(8)
        for (u32 id = 0; id < hit.size(); id++) {
            const std::string_view text = text_of(id);
            bool all = true;
            for (const std::string& piece : pieces)
                all = all && text.find(piece) != std::string_view::npos;
            hit[id] = all;
        }
        std::vector<u32> out;
        for (u32 id = 0; id < hit.size(); id++) {
            if (hit[id])
                out.push_back(id);
        }
        return out;
    }

    u32 pattern_of(const Segments& segments, u64 event) const {
        const size_t i = segments.index_of(event);
        return at(i, event - segments.list[i].base);
    }

    // Which events failed, one bit each: a tool call whose result is an error (calls.bin), or an event that says it
    // is an error (the field `error`). Made at the first call that asks.
    const std::vector<u64>& failed(const Segments& segments) const {
        std::lock_guard<Lock> guard(lazy_);
        if (!failed_.empty())
            return failed_;
        failed_.assign(segments.size / 64 + 2, 0);
        for (const Segment& s : segments.list) {
            if (s.error && s.error_yes != ~0u) {
                const u64 words = s.size / 64 + 1;
                std::vector<u64> mine(words, 0);
#pragma omp parallel for schedule(static) num_threads(8)
                for (u64 word = 0; word < words; word++) {
                    u64 bits = 0;
                    for (u64 d = word * 64; d < std::min(s.size, word * 64 + 64); d++)
                        bits |= (u64)(s.error->at(d) == s.error_yes) << (d & 63);
                    mine[word] = bits;
                }
                for (u64 d = 0; d < s.size; d++) {  // the segment does not start at a multiple of 64 as a rule
                    if (!mine[d >> 6])
                        d |= 63;
                    else if (mine[d >> 6] >> (d & 63) & 1)
                        failed_[(s.base + d) >> 6] |= 1ULL << ((s.base + d) & 63);
                }
            }
            if (s.calls) {
                s.calls->each(0, s.size, [&](const CallTable::Call& call) {
                    if (call.failed)
                        failed_[(s.base + call.event) >> 6] |= 1ULL << ((s.base + call.event) & 63);
                });
            }
        }
        return failed_;
    }
    static bool bit(const std::vector<u64>& bits, u64 event) { return bits[event >> 6] >> (event & 63) & 1; }

    // The patterns of the events of `set` (null: all events of the index), at `wanted` level, with their numbers
    // there, first and last event; ascending by pattern. only_failed: count only the events that failed.
    std::vector<PatternCount> counts(const Segments& segments, const EventSet* set, int wanted, bool only_failed,
                                     int threads) const {
        const std::vector<u32>& map = level_map(wanted);
        const std::vector<u64>* bad = only_failed ? &failed(segments) : nullptr;
        const std::vector<Piece> pieces = pieces_of(segments, set);
        const u64 events = set ? set->ids.size() : segments.size;
        if (events < patterns / 4) {
            EventTally tally(1024);
            for (const Piece& piece : pieces) {
                each(segments, piece, [&](u32 id, u64 event) {
                    if (!bad || bit(*bad, event))
                        tally.add(map[id], event);
                });
            }
            std::sort(tally.rows.begin(), tally.rows.end(),
                      [](const EventTally::Row& x, const EventTally::Row& y) { return x.key < y.key; });
            std::vector<PatternCount> out;
            for (const EventTally::Row& row : tally.rows)
                out.push_back({(u32)row.key, row.events, row.first, row.last});
            return out;
        }
        std::vector<PatternCount> all(patterns);
#pragma omp parallel num_threads(threads)
        {
            std::vector<PatternCount> mine(patterns);
#pragma omp for schedule(dynamic, 4) nowait
            for (size_t p = 0; p < pieces.size(); p++) {
                each(segments, pieces[p], [&](u32 id, u64 event) {
                    if (bad && !bit(*bad, event))
                        return;
                    PatternCount& c = mine[map[id]];
                    c.events++;
                    c.first = std::min(c.first, event);
                    c.last = std::max(c.last, event);
                });
            }
#pragma omp critical(pattern_counts)
            for (u32 id = 0; id < patterns; id++) {
                if (!mine[id].events)
                    continue;
                all[id].events += mine[id].events;
                all[id].first = std::min(all[id].first, mine[id].first);
                all[id].last = std::max(all[id].last, mine[id].last);
            }
        }
        std::vector<PatternCount> out;
        for (u32 id = 0; id < patterns; id++) {
            if (all[id].events) {
                all[id].id = id;
                out.push_back(all[id]);
            }
        }
        return out;
    }

    // The events of `set` (null: of the index) whose pattern is in `wanted`, as a set that every tool takes
    std::shared_ptr<EventSet> events_of(const Segments& segments, const PatternBits& wanted, const EventSet* set,
                                        int threads) const {
        const std::vector<Piece> pieces = pieces_of(segments, set);
        std::vector<std::vector<u64>> found(pieces.size());
#pragma omp parallel for schedule(dynamic, 4) num_threads(threads)
        for (size_t p = 0; p < pieces.size(); p++) {
            each(segments, pieces[p], [&](u32 id, u64 event) {
                if (wanted.has(id))
                    found[p].push_back(event);
            });
        }
        auto out = std::make_shared<EventSet>();
        size_t size = 0;
        for (const auto& part : found)
            size += part.size();
        out->ids.reserve(size);
        for (const auto& part : found)
            out->ids.insert(out->ids.end(), part.begin(), part.end());
        out->total = out->ids.size();
        out->plan = "pattern";
        return out;
    }

    // What the sessions of `set` share (null: all sessions of the index as one group, which is rarely meant: give
    // the events of one run). Returned are the patterns at `wanted` level that at least `share` of the sessions have
    // but not all (some session lacks what its siblings have), and those that at most `few` sessions have (the odd
    // one out; 0: none). With fewer than `least` sessions nothing is returned.
    std::vector<SharedPattern> shared(const Segments& segments, const EventSet* set, int wanted, double share, u32 few,
                                      u32 least, u32& of) const {
        const std::vector<u32>& map = level_map(wanted);
        struct Entry {
            u32 id, session, events;
            u64 event;  // the first of the pattern in the session
        };
        EventTally tally(1024);  // per session and pattern
        for (const Piece& piece : pieces_of(segments, set)) {
            const Segment& s = segments.list[piece.segment];
            const std::vector<u32>& number = session[piece.segment];
            each(segments, piece, [&](u32 id, u64 event) {
                const u32 code = s.session_of(event - s.base);
                if (code)
                    tally.add((u64)number[code] << 32 | map[id], event);
            });
        }
        std::vector<Entry> entries;
        for (const EventTally::Row& row : tally.rows)
            entries.push_back({(u32)row.key, (u32)(row.key >> 32), row.events, row.first});
        std::vector<std::pair<u32, u64>> members;  // every session with its first event, ascending
        std::sort(entries.begin(), entries.end(), [](const Entry& x, const Entry& y) {
            return x.session != y.session ? x.session < y.session : x.event < y.event;
        });
        for (size_t i = 0; i < entries.size(); i++) {
            if (!i || entries[i].session != entries[i - 1].session)
                members.push_back({entries[i].session, entries[i].event});
        }
        of = (u32)members.size();
        std::vector<SharedPattern> out;
        if (of < least)
            return out;
        std::sort(entries.begin(), entries.end(), [](const Entry& x, const Entry& y) {
            return x.id != y.id ? x.id < y.id : x.session != y.session ? x.session < y.session : x.event < y.event;
        });
        for (size_t i = 0; i < entries.size();) {
            size_t j = i;
            u32 have = 0;
            u32 events = 0;
            u64 without = NONE;  // the first event of the first session that does not have the pattern
            size_t member = 0;
            for (; j < entries.size() && entries[j].id == entries[i].id; j++) {
                events += entries[j].events;
                have++;
                // members and entries are both ascending by session: a member passed over lacks the pattern
                while (members[member].first < entries[j].session) {
                    if (without == NONE)
                        without = members[member].second;
                    member++;
                }
                member++;
            }
            if (without == NONE && member < members.size())
                without = members[member].second;
            if (have < of && have >= share * of)
                out.push_back({entries[i].id, have, of, events, without, true});
            else if (few && have <= few)
                out.push_back({entries[i].id, have, of, events, entries[i].event, false});
            i = j;
        }
        return out;
    }

    enum class Rule {
        NO_AFTER,  // an event of A with no event of B after it in the session (within `within` events, 0: to the end)
        AFTER_FAILED,  // an event of A although the last event of B before it in the session failed
    };

    // All hits of a rule, ascending by the event of A; `sessions_hit`: in how many sessions. The events looked at are
    // those of `set` (null: all of the index), each session on its own in the order of its events; events without a
    // session are left out. At most `limit` hits are kept, `total` says how many there are.
    std::vector<RuleHit> rule(const Segments& segments, Rule kind, const RuleSide& a, const RuleSide& b, u64 within,
                              const EventSet* set, u64 limit, u64& total, u64& sessions_hit, int threads) const {
        const std::vector<u64>& bad = failed(segments);
        if (a.calls || b.calls) {
            for (const Segment& s : segments.list) {
                if (!s.calls)
                    throw std::runtime_error(
                        "a segment has no calls.bin: python ilogs_search/builders/sessions.py SEGMENT makes it");
            }
        }
        struct Seen {
            u64 event;
            u8 is_a, is_b;
        };
        const auto on = [&](const RuleSide& side, const Segment& s, u32 id, u64 event) {
            if (side.patterns && !side.patterns->has(id))
                return false;
            if (side.failed >= 0 && (int)bit(bad, event) != side.failed)
                return false;
            return !side.calls || s.call_of(event - s.base) != 0;
        };
        // one session: `events` are those of A or B, ascending, `place` their position among all events of the
        // session that were looked at
        const auto check = [&](const std::vector<Seen>& events, const std::vector<u64>& place,
                               std::vector<RuleHit>& hits) {
            if (kind == Rule::NO_AFTER) {
                size_t next_b = events.size();
                const size_t before = hits.size();
                for (size_t i = events.size(); i-- > 0;) {
                    const bool answered = next_b < events.size() && (!within || place[next_b] - place[i] <= within);
                    if (events[i].is_a && !answered)
                        hits.push_back({events[i].event, NONE});
                    if (events[i].is_b)
                        next_b = i;
                }
                std::reverse(hits.begin() + before, hits.end());
                return;
            }
            u64 last_b = NONE;
            for (const Seen& e : events) {
                if (e.is_a && last_b != NONE && bit(bad, last_b))
                    hits.push_back({e.event, last_b});
                if (e.is_b)
                    last_b = e.event;
            }
        };
        std::vector<std::vector<RuleHit>> found;
        if (!set) {
            // every session of the index: its stretches in the segments, in their order
            std::vector<std::vector<std::pair<u32, u32>>> where(sessions);  // (segment, code)
            for (u32 i = 0; i < segments.list.size(); i++) {
                for (u32 code = 1; code < session[i].size(); code++)
                    where[session[i][code]].push_back({i, code});
            }
            found.resize(sessions);
#pragma omp parallel num_threads(threads)
            {
                std::vector<Seen> events;
                std::vector<u64> place;
#pragma omp for schedule(dynamic, 64)
                for (u64 number = 0; number < sessions; number++) {
                    events.clear();
                    place.clear();
                    u64 looked_at = 0;
                    for (const auto& [i, code] : where[number]) {
                        const Segment& s = segments.list[i];
                        const auto [from, to] = s.cols->ses[code];
                        for (u64 d = from; d < to; d++) {
                            if (s.session->at(d) != code || s.deleted(d))
                                continue;  // the events of a session are consecutive as a rule, not always
                            const u32 id = this->at(i, d);
                            const bool is_a = on(a, s, id, s.base + d), is_b = on(b, s, id, s.base + d);
                            if (is_a || is_b) {
                                events.push_back({s.base + d, is_a, is_b});
                                place.push_back(looked_at);
                            }
                            looked_at++;
                        }
                    }
                    check(events, place, found[number]);
                }
            }
        } else {
            // the events of the set by session; inside a session they stay in their order
            std::vector<std::pair<u32, u64>> by_session;
            by_session.reserve(set->ids.size());
            for (const Piece& piece : pieces_of(segments, set)) {
                const Segment& s = segments.list[piece.segment];
                for (u64 i = piece.begin; i < piece.end; i++) {
                    const u32 code = s.session_of(piece.ids[i] - s.base);
                    if (code)
                        by_session.push_back({session[piece.segment][code], piece.ids[i]});
                }
            }
            std::sort(by_session.begin(), by_session.end());
            std::vector<size_t> starts;
            for (size_t i = 0; i < by_session.size(); i++) {
                if (!i || by_session[i].first != by_session[i - 1].first)
                    starts.push_back(i);
            }
            starts.push_back(by_session.size());
            const size_t groups = starts.size() - 1;
            found.resize(groups);
#pragma omp parallel num_threads(threads)
            {
                std::vector<Seen> events;
                std::vector<u64> place;
#pragma omp for schedule(dynamic, 16)
                for (size_t g = 0; g < groups; g++) {
                    events.clear();
                    place.clear();
                    for (size_t i = starts[g]; i < starts[g + 1]; i++) {
                        const u64 event = by_session[i].second;
                        const size_t at = segments.index_of(event);
                        const Segment& s = segments.list[at];
                        const u32 id = this->at(at, event - s.base);
                        const bool is_a = on(a, s, id, event), is_b = on(b, s, id, event);
                        if (is_a || is_b) {
                            events.push_back({event, is_a, is_b});
                            place.push_back(i - starts[g]);
                        }
                    }
                    check(events, place, found[g]);
                }
            }
        }
        std::vector<RuleHit> out;
        total = 0;
        sessions_hit = 0;
        for (const auto& hits : found) {
            total += hits.size();
            sessions_hit += !hits.empty();
            out.insert(out.end(), hits.begin(), hits.end());
        }
        std::sort(out.begin(), out.end(), [](const RuleHit& x, const RuleHit& y) { return x.a < y.a; });
        if (out.size() > limit)
            out.resize(limit);
        return out;
    }

private:
    static constexpr u64 PIECE = 1 << 16;  // events that one thread takes at a time

    // A stretch of events of one segment: numbers `begin` .. `end` - 1 in the segment, or with `ids` the events
    // ids[begin] .. ids[end - 1] of a set
    struct Piece {
        u32 segment;
        u64 begin, end;
        const u64* ids;
    };
    static std::vector<Piece> pieces_of(const Segments& segments, const EventSet* set) {
        std::vector<Piece> pieces;
        if (set) {
            for_each_segment(segments, set->ids, [&](const Segment& s, size_t first, size_t last) {
                const u32 i = (u32)(&s - segments.list.data());
                for (u64 a = first; a < last; a += PIECE)
                    pieces.push_back({i, a, std::min<u64>(last, a + PIECE), set->ids.data()});
            });
            return pieces;
        }
        for (u32 i = 0; i < segments.list.size(); i++) {
            for (u64 a = 0; a < segments.list[i].size; a += PIECE)
                pieces.push_back({i, a, std::min(segments.list[i].size, a + PIECE), nullptr});
        }
        return pieces;
    }
    // f(pattern number of the index, event) for the events of a piece that are not deleted
    template <class F> void each(const Segments& segments, const Piece& piece, F&& f) const {
        const Segment& s = segments.list[piece.segment];
        const u32* const pattern = files[piece.segment]->pattern;
        const u32* const number = to_index[piece.segment].data();
        const u32 other = others_[piece.segment].local;
        const auto at = [&, pattern, number, other](u64 d) {
            const u32 local = pattern[d];
            return local == other ? this->at(piece.segment, d) : number[local];
        };
        if (piece.ids) {
            for (u64 i = piece.begin; i < piece.end; i++)
                f(at(piece.ids[i] - s.base), piece.ids[i]);
            return;
        }
        for (u64 d = piece.begin; d < piece.end; d++) {
            if (!s.deleted(d))
                f(at(d), s.base + d);
        }
    }

    void make(const Index& ix) {
        std::unordered_map<u64, u32> by_hash;
        std::unordered_map<std::string_view, u32> by_name;
        for (size_t i = 0; i < ix.shards.size(); i++) {
            const Cols& fields = *ix.cols[i];
            const auto column = fields.c.find("session");
            auto file = std::make_shared<PatternFile>();
            if (column != fields.c.end())
                file->open(ix.shards[i]->dir, false, fields.n, Arrays::stamp_of(column->second, fields.n));
            if (!*file) {
                patterns = 0;  // one segment without the file: no view
                return;
            }
            files.push_back(file);
            const u64 base = ix.doc_base[i];
            const PatternFile& f = *file;
            std::vector<u32> number(f.patterns);
            if (i == 1) {
                for (u32 id = 0; id < patterns; id++)
                    by_hash.emplace(hash[id], id);
            }
            for (u32 local = 0; local < f.patterns; local++) {
                const auto known = i ? by_hash.find(f.hash[local]) : by_hash.end();
                if (known != by_hash.end()) {
                    const u32 id = number[local] = known->second;
                    total[id] += f.total[local];
                    own[id] += f.own[local];
                    last[id] = base + f.last[local];
                    continue;
                }
                const u32 id = number[local] = (u32)patterns++;
                if (i)
                    by_hash.emplace(f.hash[local], id);
                total.push_back(f.total[local]);
                own.push_back(f.own[local]);
                level.push_back(f.level[local]);
                hash.push_back(f.hash[local]);
                first.push_back(base + f.first[local]);
                last.push_back(base + f.last[local]);
                example.push_back(base + f.example[local]);
                parent.push_back(NO_PATTERN);
                text_at.push_back({(u32)i, local});
            }
            // the tree: a segment in which a pattern has a finer parent knows more about it
            for (u32 local = 0; local < f.patterns; local++) {
                if (f.parent[local] == NO_EVENT)
                    continue;
                const u32 id = number[local], up = number[f.parent[local]];
                if (parent[id] == NO_PATTERN || level[up] > level[parent[id]])
                    parent[id] = up;
            }
            to_index.push_back(std::move(number));
            // sessions with the same name are one, numbered as AllSessions numbers them (index/sessions.hpp)
            const Names& names = column->second.values;
            std::vector<u32> codes(names.size());
            if (i == 1) {
                const Names& before = ix.cols[0]->c.at("session").values;
                for (u32 code = 0; code < before.size(); code++)
                    by_name.emplace(before[code], code);
            }
            for (u32 code = 0; code < names.size(); code++) {
                codes[code] = i ? by_name.emplace(names[code], (u32)sessions).first->second : code;
                sessions = std::max<u64>(sessions, (u64)codes[code] + 1);
            }
            session.push_back(std::move(codes));
        }
        find_others(ix, by_hash);
        frame.resize(numbers());
        for (u32 id = 0; id < numbers(); id++) {
            u32 top = id;
            while (parent[top] != NO_PATTERN)
                top = parent[top];
            frame[id] = top;
        }
    }

    // The events that are "(other)" in their segment
    struct Others {
        u32 local = NO_PATTERN;           // the number of "(other)" there; NO_PATTERN: it has none
        std::unordered_map<u32, u32> of;  // event of the segment -> number of its pattern
    };
    std::vector<Others> others_;

    void find_others(const Index& ix, std::unordered_map<u64, u32>& by_hash) {
        others_.resize(files.size());
        std::unordered_map<u64, u32> own_number;  // of the finest text
        for (size_t i = 0; i < files.size(); i++) {
            const PatternFile& f = *files[i];
            for (u32 local = 0; local < f.patterns; local++)
                if (!f.hash[local])
                    others_[i].local = local;
            if (others_[i].local == NO_PATTERN)
                continue;
            const u32 local = others_[i].local, other = to_index[i][local];
            const Shard& shard = *ix.shards[i];
            std::vector<u32> events;
            for (u64 d = f.first[local]; d <= f.last[local]; d++)
                if (f.pattern[d] == local)
                    events.push_back((u32)d);
            Vocabulary vocabulary;
            vocabulary.read_names(shard.dir);
            PatternOptions options;
            options.vocabulary = &vocabulary;
            struct Made {
                u64 hash[PATTERN_LEVELS];
                std::string text;
            };
            std::vector<Made> made(events.size());
#pragma omp parallel num_threads((int)std::min<size_t>(8, events.size() / 256 + 1))
            {
                PatternMaker maker(options);
                EventPatterns patterns_of;
                std::string own;
#pragma omp for schedule(dynamic, 64)
                for (size_t k = 0; k < events.size(); k++) {
                    u64 length = 0;
                    const u8* const p = event_text(shard, events[k], length, own);
                    maker.make({(const char*)p, (size_t)length}, patterns_of);
                    std::copy_n(patterns_of.hash, PATTERN_LEVELS, made[k].hash);
                    made[k].text = std::move(patterns_of.text[PATTERN_LEVELS - 1]);
                }
            }
            for (size_t k = 0; k < events.size(); k++) {
                const u64 event = ix.doc_base[i] + events[k];
                const u64* const h = made[k].hash;
                u32 id = NO_PATTERN;
                for (int l = PATTERN_LEVELS - 1; l >= 0 && id == NO_PATTERN && files.size() > 1; l--)
                    if (const auto known = by_hash.find(h[l]); known != by_hash.end())
                        id = known->second;
                if (id != NO_PATTERN) {
                    own[id]++;
                    own[other]--;
                    total[other]--;
                    for (u32 up = id; up != NO_PATTERN; up = parent[up]) {
                        total[up]++;
                        first[up] = std::min(first[up], event);
                        last[up] = std::max(last[up], event);
                    }
                } else {
                    const auto [x, fresh] = own_number.emplace(h[PATTERN_LEVELS - 1], (u32)numbers());
                    id = x->second;
                    if (fresh) {
                        own_text.push_back(std::move(made[k].text));
                        total.push_back(0);
                        own.push_back(0);
                        level.push_back(1);
                        hash.push_back(h[PATTERN_LEVELS - 1]);
                        first.push_back(event);
                        last.push_back(event);
                        example.push_back(event);
                        parent.push_back(other);
                    }
                    total[id]++;
                    own[id]++;
                    last[id] = event;
                }
                others_[i].of.emplace(events[k], id);
            }
        }
    }

    mutable Lock lazy_;
    mutable std::vector<u32> level_maps_[PATTERN_LEVELS];
    mutable std::vector<u64> failed_;
};

}  // namespace ilogs_search::audit
