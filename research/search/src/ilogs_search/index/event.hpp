// One absolute physical offset per logical event. A nonzero high field is
// a template record length. Exact copies share a physical extent. Offsets are
// independent of event order. Whole-file identity uses the original bytes.
#pragma once
#include "core/files.hpp"

namespace ilogs_search {

constexpr u64 EVTXT_MAGIC = 0x3454585456456c69ULL;
struct EventHeader {
    u64 magic = EVTXT_MAGIC, n = 0, m = 0, bytes = 0, raw_sum = 0;
};
struct ArchivedEvents {
    static constexpr u32 OFFSET = 40, MAX_EVENT = 32768, NEAR = 10;
    Region index, data;
    const EventHeader* h = nullptr;
    const u64* off = nullptr;
    const u64* start = nullptr;
    std::vector<u32> near;
    static inline std::atomic<u64> made{0};
    const u64 id = ++made;

    struct Place {
        u64 encoded;
        u64 physical() const { return encoded & ((1ULL << OFFSET) - 1); }
        u64 coded() const { return encoded >> OFFSET; }
    };
    Place place(u64 i) const {
        if (i >= h->m)
            throw std::runtime_error("event outside text.eix");
        if (index.on_disk)
            also_read(off + i);
        const Place p{off[i]};
        const u64 z = p.coded(), at = p.physical(), len = length(i);
        if (start[i] >= h->n || after(i) <= start[i] || after(i) > h->n ||
            (z && (z < 10 || z >= len || len > MAX_EVENT)) || at >= data.n || (z ? z : len) > data.n - at)
            throw std::runtime_error("bad event text span");
        return p;
    }
    u64 after(u64 i) const { return i + 1 < h->m ? start[i + 1] : h->n; }
    u64 length(u64 i) const { return after(i) - start[i]; }
    u64 owner(u64 pos) const {
        u64 i = near[pos >> NEAR];
        while (i + 1 < h->m && start[i + 1] <= pos)
            ++i;
        return i;
    }

    void open(const std::string& name, bool ram, const u64* docs, u64 m, u64 n, bool packed) {
        index.open_whole(name + ".eix", ram);
        data.open_file(name + ".ev", ram);
        if (index.n < sizeof(EventHeader))
            throw std::runtime_error("truncated event text directory");
        h = (const EventHeader*)index.held(0, sizeof(EventHeader));
        if (!docs || !m || m > UINT32_MAX || !n || n >= (1ULL << OFFSET) || index.n != sizeof(EventHeader) + m * 8 ||
            h->magic != EVTXT_MAGIC || h->n != n || h->m != m || h->bytes != data.n || !h->bytes ||
            h->raw_sum > UINT32_MAX || docs[0])
            throw std::runtime_error("bad event text directory");
        start = docs;
        off = (const u64*)(index.p + sizeof(EventHeader));
        if (!ram || packed) {
            near.resize((n + (1u << NEAR) - 1) >> NEAR);
            u64 j = 0;
            for (u64 i = 0; i < near.size(); i++) {
                while (j + 1 < m && docs[j + 1] <= (i << NEAR))
                    j++;
                near[i] = (u32)j;
            }
        }
    }
    void ask_event(u64 d, u64 len) const {
        const auto at = place(d);
        hint_pages(data.p + at.physical(), at.coded() ? at.coded() : std::min(len, length(d)));
    }
    // Used by the 6-event lookahead in the regex walker. A thread-local
    // cache entry can be evicted by a later lookahead, so the pipeline
    // owns a separate buffer for each in-flight decompressed event.
    const u8* ahead(u64 d, std::string& retained) const {
        const auto at = place(d);
        const u8* p = data.p + at.physical();
        if (!at.coded()) {
            hint_pages(p, length(d));
            return p + 1;
        }
        hint_pages(p, at.coded());
        retained.resize(length(d));
        expand(d, (u8*)retained.data(), at);
        return (const u8*)retained.data() + 1;
    }
    void ask(u64 pos, u64 len) const {
        if (!len || pos >= h->n)
            return;
        const u64 d = owner(pos);
        const Place at = place(d);
        const u64 z = at.coded();
        const u8* p = data.p + at.physical();
        if (z)
            hint_pages(p, z);
        else
            hint_pages(p + (pos - start[d]), std::min(len, after(d) - pos));
    }
    void expand(u64 d, u8* out, Place at) const {
        const u8* p = data.p + at.physical();
        const u64 z = at.coded(), len = length(d);
        if (!z)
            memcpy(out, p, len);
        else {
            u32 dist;
            uint16_t run[3];
            if (data.on_disk) {
                also_read(p);
                also_read(p + 9);
            }
            memcpy(&dist, p, 4);
            if (!dist) {
                u32 count;
                memcpy(&count, p + 4, 4);
                if (!count || count > 8 || 8 + 12 * count > z)
                    throw std::runtime_error("bad copy record");
                hint_pages(p, z);
                u64 cursor = 0, literal = 8 + 12 * count;
                for (u32 i = 0; i < count; ++i) {
                    u32 fields[3];
                    memcpy(fields, p + 8 + 12 * i, 12);
                    const u64 pos = fields[0], back = fields[1], n = fields[2];
                    if (pos < cursor || pos + n > len || !n || back < n || back > at.physical() ||
                        literal + pos - cursor > z)
                        throw std::runtime_error("bad copy bounds");
                    memcpy(out + cursor, p + literal, pos - cursor);
                    literal += pos - cursor;
                    hint_pages(p - back, n);
                    memcpy(out + pos, p - back, n);
                    cursor = pos + n;
                }
                if (literal + len - cursor != z)
                    throw std::runtime_error("bad literal length");
                memcpy(out + cursor, p + literal, len - cursor);
                return;
            }
            memcpy(run, p + 4, 6);
            u64 n = run[0], left = run[1], right = run[2];
            if (!dist || dist > at.physical() || dist < n || left + right > n || left + right + z - 10 != len)
                throw std::runtime_error("damaged template in text.ev");
            const u8* raw = p - dist;
            if (data.on_disk) {
                hint_pages(raw, left);
                hint_pages(raw + n - right, right);
            }
            memcpy(out, raw, left);
            memcpy(out + left, p + 10, z - 10);
            memcpy(out + len - right, raw + n - right, right);
        }
    }
    // Borrowed until a cache slot is reused. Consumers retaining a pointer
    // past the next lookup must copy it into their own workspace.
    const u8* event(u64 d, Place at) const {
        const u64 z = at.coded();
        const u8* p = data.p + at.physical();
        if (!z)
            return p;
        struct Slot {
            u64 file = 0, at = 0;
            std::string text;
        };
        static thread_local Slot cache[32];
        auto& x = cache[(at.physical() * 11400714819323198485ULL) >> 59];
        if (x.file != id || x.at != at.encoded || x.text.size() != length(d)) {
            x.file = 0;
            hint_pages(p, z);
            x.text.resize(length(d));
            expand(d, (u8*)x.text.data(), at);
            g_disk.settle();
            x.at = at.encoded;
            x.file = id;
        }
        return (const u8*)x.text.data();
    }
    void copy(u64 pos, u64 len, std::string& out) const {
        if (!len || pos >= h->n)
            return;
        const u64 end = pos + std::min(h->n - pos, len);
        for (u64 d = owner(pos); pos < end; d++) {
            const Place at = place(d);
            const u64 take = std::min(end, after(d)) - pos;
            const u8* p = event(d, at) + (pos - start[d]);
            if (!at.coded())
                hint_pages(p, take);
            out.append((const char*)p, take);
            pos += take;
        }
    }
    // Compare only intersecting fragments. Short mismatches or equalities
    // need not touch the rest of an event spanning many physical extents.
    bool same(Place at, u64 d, u64 skip, const u8* q, u64 n) const {
        const u8* p = data.p + at.physical();
        const u64 len = length(d), z = at.coded();
        also_read(p);
        also_read(p + 9);
        u32 head[2];
        memcpy(head, p, 8);
        auto test = [&](const u8* src, u64 a, u64 b) {
            const u64 x = std::max(skip, a), y = std::min(skip + n, b);
            if (x >= y)
                return true;
            const u8* f = src + (x - a);
            hint_pages(f, y - x);
            return !memcmp(f, q + (x - skip), y - x);
        };
        if (head[0]) {
            uint16_t fields[3];
            memcpy(fields, p + 4, 6);
            const u64 back = head[0], raw = fields[0], left = fields[1], right = fields[2];
            if (back > at.physical() || back < raw || left + right > raw || left + right + z - 10 != len)
                throw std::runtime_error("damaged template in text.ev");
            const u8* src = p - back;
            return test(src, 0, left) && test(p + 10, left, len - right) && test(src + (raw - right), len - right, len);
        }
        const u32 count = head[1];
        if (!count || count > 8 || 8 + 12 * count > z)
            throw std::runtime_error("bad copy directory");
        u64 cursor = 0, lit = 8 + 12 * count;
        also_read(p + lit - 1);
        for (u32 i = 0; i < count; i++) {
            u32 t[3];
            memcpy(t, p + 8 + 12 * i, 12);
            const u64 a = t[0], b = t[1], c = t[2];
            if (a < cursor || a + c > len || !c || b < c || b > at.physical() || lit + a - cursor > z)
                throw std::runtime_error("bad span bounds");
            if (!test(p + lit, cursor, a) || !test(p - b, a, a + c))
                return false;
            lit += a - cursor;
            cursor = a + c;
            if (cursor >= skip + n)
                return true;
        }
        if (lit + len - cursor != z)
            throw std::runtime_error("bad span length");
        return test(p + lit, cursor, len);
    }
    bool eq(u64 pos, const u8* q, u64 len) const {
        if (pos > h->n || len > h->n - pos)
            return false;
        if (!len)
            return true;
        for (u64 d = owner(pos); len; ++d) {
            const Place at = place(d);
            const u64 take = std::min(len, after(d) - pos);
            if (at.coded()) {
                if (!same(at, d, pos - start[d], q, take))
                    return false;
            } else {
                const u8* p = data.p + at.physical() + (pos - start[d]);
                hint_pages(p, take);
                all_asked();
                if (memcmp(p, q, take))
                    return false;
            }
            q += take;
            len -= take;
            pos += take;
        }
        return true;
    }
};
}  // namespace ilogs_search
