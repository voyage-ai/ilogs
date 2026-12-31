// The segments of an open index as the audit tools see them: where an event lives, its fields, its neighbors.
// Nothing here changes how searches run; the tools read the same columns and text that searches read.
#pragma once
#include "query.hpp"
#include "python/hits.hpp"
#include "index/sessions.hpp"
namespace ilogs_search::audit {
constexpr u64 NONE = ~0ULL;  // "no event" in results

// One segment. Event numbers of the index are `base` + the number inside the segment.
struct Segment {
    const Shard* shard = nullptr;
    const Cols* cols = nullptr;
    const Dead* dead = nullptr;  // null: nothing deleted
    u64 base = 0;
    u64 size = 0;
    const Col* session = nullptr;  // null: the segment has no such field
    const Col* role = nullptr;
    const Col* tool = nullptr;
    const Col* error = nullptr;
    const Col* time = nullptr;
    const Col* source = nullptr;
    const CallTable* calls = nullptr;  // the tool calls of the events (optional file calls.bin), null: not there
    u32 role_assistant = ~0u;          // codes of the values the tools test for; ~0u: the value does not occur
    u32 role_tool = ~0u;
    u32 role_user = ~0u;
    u32 error_yes = ~0u;

    u64 call_of(u64 d) const { return calls ? calls->hash(d) : 0; }  // hash of the call an event makes, 0: none
    bool deleted(u64 d) const { return dead && dead->has(d); }
    u32 session_of(u64 d) const { return session ? session->at(d) : 0; }
    u64 time_of(u64 d) const { return time ? time->at(d) : 0; }
    bool is_error(u64 d) const { return error && error->at(d) == error_yes; }
    // Neighbors are events of the same named session. Events without a session have none.
    bool same_session(u64 a, u64 b) const {
        const u32 s = session_of(a);
        return s != 0 && s == session_of(b);
    }
    u64 bytes_of(u64 d) const {
        const u64 end =
            d + 1 < size ? shard->doc_start[d + 1] : shard->text.end() - (shard->text.end() == shard->h.n ? 1 : 0);
        return end - shard->doc_start[d] - 1;
    }
};

inline const Col* column(const Cols& cols, const char* name) {
    const auto it = cols.c.find(name);
    return it == cols.c.end() ? nullptr : &it->second;
}

inline u32 code_of(const Col* col, std::string_view value) {  // a name may have a byte 0
    return col ? col->values.find(value) : Names::NONE;
}

inline Segment make_segment(const Shard& shard, const Cols& cols, const Dead* dead, u64 base) {
    Segment s;
    s.shard = &shard;
    s.cols = &cols;
    s.dead = dead;
    s.base = base;
    s.size = shard.h.ndocs;
    s.session = column(cols, "session");
    s.role = column(cols, "role");
    s.tool = column(cols, "tool");
    s.error = column(cols, "error");
    s.time = column(cols, "time");
    s.source = column(cols, "source");
    if (cols.session_files && cols.session_files->calls)
        s.calls = &cols.session_files->calls;
    s.role_assistant = code_of(s.role, "assistant");
    s.role_tool = code_of(s.role, "tool");
    s.role_user = code_of(s.role, "user");
    s.error_yes = code_of(s.error, "error");
    return s;
}

struct Segments {
    std::vector<Segment> list;
    u64 size = 0;  // events of the whole index

    size_t index_of(u64 event) const {
        if (event >= size)
            throw std::runtime_error("no such event: e" + std::to_string(event));
        if (list.back().base <= event)
            return list.size() - 1;  // the newest events are asked for most
        const auto after = [](u64 e, const Segment& s) {
            return e < s.base;
        };
        return std::upper_bound(list.begin(), list.end(), event, after) - list.begin() - 1;
    }
    const Segment& of(u64 event) const { return list[index_of(event)]; }
};

// The text of an event; `own` holds it when it had to be copied (compressed text).
inline std::string_view text_of(const Segment& s, u64 d, std::string& own) {
    u64 length = 0;
    const u8* p = event_text(*s.shard, d, length, own);
    return {(const char*)p, (size_t)length};
}
}  // namespace ilogs_search::audit
