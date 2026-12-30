// The frequent strings in alphabetical order, each with its rows and its number of events (listed.bin, optional), for
// an index on a disk: the first bytes of a string tell the one page that has all of this, where the hash tables
// (starts.bin, ht.bin) need several pages, the text and further pages one after the other.
//
// Listing are the nodes of the suffix tree (tree.hpp) with FEW rows or more, those with MANY or more up to a length of
// LONG bytes, the others up to SHORT; a longer one is cut there, and none has a separator. A string q with that many
// rows starts exactly one node that comes first among those that are not before q, and has the same rows and events.
// If that node does not start with q, then q has fewer rows, and they lie between those of its neighbors.
//
// File: header | pages of 4096 bytes | per GROUP keys the start of the first (u32) | the keys. The key of a page is the
// shortest string that is after the last string of the page before and not after its own first string, so that q can
// only be in the last page whose key is not after q. The keys stay in memory, written like the strings of a page
// (below; the first of a group shares nothing with the one before). A page: how many strings (u16); the rows
// [a, b) that a string has whose place is before the first one or after the last one (2 x 5 bytes); how many nodes are
// around the first string (u8), for each, the outermost first, its length (u8), first row and number of rows; then the
// strings. A string: how many bytes it shares with the one before (6 bits) and how many more it has (2 bits, 3: a byte
// with the number less 3 follows), these bytes, its first row less that of the one before, its rows, how many rows it
// has more than events, and with MANY rows or more the number of its record in ev.bin (u32). Numbers without a size
// have 7 bits per byte.
#pragma once
#include "core/files.hpp"

namespace ilogs_search {
constexpr u64 LS_MAGIC = 0x316474736c676c69ULL;  // "ilglstd1"
struct ListingHeader {
    u64 magic = LS_MAGIC, n = 0, pages = 0, strings = 0, records = 0, key_bytes = 0, pad[2] = {};
};
struct Listing {
    static constexpr u64 PAGE = 4096, FEW = 32, MANY = 256, GROUP = 16;
    static constexpr u32 SHORT = 32, LONG = 47, HEAD = 13, NO_RECORD = ~0u;
    struct Hit {
        u64 lo = 0, hi = 0;  // its rows, or without `found` the rows that it can only be in
        u32 docs = 0, record = NO_RECORD;
        bool found = false;
    };
    Region r;
    const ListingHeader* h = nullptr;
    const u8 *pages = nullptr, *keys = nullptr;
    const u32* key_at = nullptr;

    void open(const std::string& f, bool ram, u64 n) {
        if (ram || access(f.c_str(), F_OK))
            return;  // in memory the hash tables are faster
        r.open_file(f, ram);
        const ListingHeader* const x = (const ListingHeader*)r.p;
        if (r.n < PAGE || x->magic != LS_MAGIC || x->n != n ||
            r.n < PAGE + x->pages * PAGE + groups(x->pages) * 4 + x->key_bytes)
            throw std::runtime_error("bad " + f);
        const u64 at = PAGE + x->pages * PAGE;
        key_at = (const u32*)r.held(at, groups(x->pages) * 4 + x->key_bytes);
        keys = (const u8*)(key_at + groups(x->pages));
        pages = r.p + PAGE;
        h = (const ListingHeader*)r.held(0, sizeof(ListingHeader));
    }
    explicit operator bool() const { return h; }

    static void put(u64 x, std::vector<u8>& o) {
        for (; x > 127; x >>= 7)
            o.push_back((u8)(x | 128));
        o.push_back((u8)x);
    }
    static u64 num(const u8*& p) {
        u64 v = *p++;
        if (v < 128)
            return v;
        v &= 127;
        for (int s = 7;; s += 7) {
            const u64 b = *p++;
            v |= (b & 127) << s;
            if (b < 128)
                return v;
        }
    }
    // the start of string t, which follows one that shares `same` bytes with it
    static void put(const u8* t, u32 n, u32 same, std::vector<u8>& o) {
        const u32 more = n - same;
        o.push_back((u8)(same | std::min(more, 3u) << 6));
        if (more >= 3)
            o.push_back((u8)(more - 3));
        o.insert(o.end(), t + same, t + n);
    }
    static u64 groups(u64 pages) { return (pages + GROUP - 1) / GROUP; }
    struct Key {
        u8 s[LONG + 1];
        // reads the next one at p, and says whether it is after q[0, m)
        bool after(const u8*& p, const u8* q, size_t m) {
            const u32 same = *p & 63;
            u32 more = *p++ >> 6;
            if (more == 3)
                more += *p++;
            memcpy(s + same, p, more);
            p += more;
            const size_t n = same + more;
            const int c = memcmp(s, q, std::min(n, m));
            return c > 0 || (!c && n > m);
        }
    };
    // the only page that can have q; asks for it if it is on a disk
    const u8* page_of(const u8* q, size_t m) const {
        Key key;
        u64 a = 0;  // the first key is empty
        for (u64 k = groups(h->pages); k > 1; k -= k / 2)
            if (const u8* p = keys + key_at[a + k / 2]; !key.after(p, q, m))
                a += k / 2;
        const u8* p = keys + key_at[a];
        a *= GROUP;
        const u64 e = std::min(h->pages, a + GROUP);
        key.after(p, q, m);
        while (a + 1 < e && !key.after(p, q, m))
            a++;
        hint(pages + a * PAGE);
        return pages + a * PAGE;
    }
    // strings that can be looked up; the shorter ones with FEW rows or more are all listed
    static bool fits(const u8* q, size_t m) { return m && m <= LONG && !memchr(q, 0xFF, m) && !memchr(q, 0xFA, m); }

    static Hit find(const u8* p, const u8* q, u32 m) {
        Hit o;
        u32 k = p[0] | p[1] << 8;
        u64 out[2];
        for (int i = 0; i < 2; i++) {
            memcpy(&out[i], p + 2 + 5 * i, 8);
            out[i] &= (1ULL << 40) - 1;
        }
        const u32 around = p[12];
        p += HEAD;
        u8 str[LONG + 1];  // the last string
        // the nodes around the first string whose strings q starts with give a range each, the last the smallest
        u64 over[LONG + 1][3];
        for (u32 i = 0; i < around; i++) {
            over[i][0] = *p++;
            over[i][1] = num(p);
            over[i][2] = num(p);
        }
        u32 have = 0;  // q and the last string, which is before q, share so many bytes
        u64 lo = 0;
        for (bool first = true; k--; first = false) {
            const u32 same = *p & 63;
            u32 more = *p++ >> 6;
            if (more == 3)
                more += *p++;
            const u8* const s = p;
            p += more;
            lo += num(p);
            const u64 rows = num(p), docs = rows - num(p);
            u32 rec = NO_RECORD;
            if (rows >= MANY) {
                memcpy(&rec, p, 4);
                p += 4;
            }
            if (first) {
                memcpy(str, s, more);
                u32 j = 0;
                while (j < std::min(m, more) && str[j] == q[j])
                    j++;
                for (u32 i = 0; i < around && over[i][0] <= j; i++) {
                    out[0] = std::max(out[0], over[i][1]);
                    out[1] = std::min(out[1], over[i][1] + over[i][2]);
                }
            }
            if (same > have) {  // before q as the last one was
                out[0] = std::max(out[0], lo + rows);
                continue;
            }
            u32 j = same;
            if (same == have)
                while (j < m && j - same < more && s[j - same] == q[j])
                    j++;
            if (j == m) {
                o.lo = lo;
                o.hi = lo + rows;
                o.docs = (u32)docs;
                o.record = rec;
                o.found = true;
                return o;
            }
            if (same < have || (j - same < more && s[j - same] > q[j])) {  // after q
                out[1] = std::min(out[1], lo);
                break;
            }
            have = j;
            if (j - same == more) {  // q starts with it
                out[0] = std::max(out[0], lo);
                out[1] = std::min(out[1], lo + rows);
            } else
                out[0] = std::max(out[0], lo + rows);
        }
        o.lo = out[0];
        o.hi = std::max(out[0], out[1]);
        return o;
    }
    Hit find(const u8* q, size_t m) const { return find(page_of(q, m), q, (u32)m); }
};
}  // namespace ilogs_search
