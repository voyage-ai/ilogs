// The words and pairs of neighboring words that say most about some events (Index::terms; included by query.hpp)
#pragma once
#include <deque>
#include <string_view>
#include "core/types.hpp"
#include "index/tree.hpp"
#include "index/words.hpp"
namespace ilogs_search {
struct Term {
    std::string_view x;
    bool two = false;
    double tf = 0;
    u32 own = 0, now = 0, ev = ~0u;
};  // own: events with it, of those given; now: times in event number ev
// Words here: 3 to 40 ASCII letters, digits, _, the first no digit; pairs: two of them with 1 or 2 bytes between, no
// backslash, as they are written. The first bytes of every event count.
struct Terms {
    std::deque<std::string> texts;
    std::vector<Term> v;
    std::vector<u32> slot;
    std::vector<u32> seen;  // slot: 1 + number in v
    Terms() : slot(4096, 0) {}
    void add(std::string_view x, bool two) {
        size_t i = ht_hash((const u8*)x.data(), (u32)x.size()) & (slot.size() - 1);
        while (slot[i] && v[slot[i] - 1].x != x)
            i = (i + 1) & (slot.size() - 1);
        const u32 e = (u32)texts.size();
        if (!slot[i]) {
            v.push_back({x, two});
            slot[i] = (u32)v.size();
        }
        Term& t = v[slot[i] - 1];
        if (t.ev != e) {
            t.ev = e;
            t.now = 0;
            seen.push_back(slot[i] - 1);
        }
        t.now++;
        if (v.size() * 2 > slot.size()) {
            slot.assign(slot.size() * 4, 0);
            for (u32 y = 0; y < v.size(); y++) {
                size_t j = ht_hash((const u8*)v[y].x.data(), (u32)v[y].x.size()) & (slot.size() - 1);
                while (slot[j])
                    j = (j + 1) & (slot.size() - 1);
                slot[j] = y + 1;
            }
        }
    }
    static bool in(u8 c) { return isalnum(c) || c == '_'; }
    void event(const u8* p, u64 n) {
        n = std::min<u64>(n, 200000);
        std::string t((const char*)p, n), low;
        for (u64 i = 0; i < n;) {
            const u32 e = p[i] == '\\' ? escape_len(p + i, n - i) : 1;
            if (e > 1)
                memset(&t[i], '\\', e);
            i += e;
        }
        low = t;
        for (char& c : low)
            if (c >= 'A' && c <= 'Z')
                c |= 32;
        texts.push_back(std::move(t));
        texts.push_back(std::move(low));
        const std::string &a = texts[texts.size() - 2], &b = texts.back();
        u64 last = 0, end = 0;
        bool have = false;
        seen.clear();
        for (u64 i = 0; i < n;) {
            if (!in((u8)a[i]) || isdigit((u8)a[i])) {
                i++;
                continue;
            }
            u64 j = i + 1;
            while (j < n && j - i < 40 && in((u8)a[j]))
                j++;
            if (j - i < 3) {
                i++;
                continue;
            }
            add({&b[i], j - i}, false);
            if (have && i > end && i - end <= 2 && a[end] != '\\' && a[i - 1] != '\\') {
                const std::string_view x(&a[last], j - last);
                // two pieces of one long word are a word, but the lists of all segments (ranks.hpp) have none of over 64
                const bool two = !std::all_of(x.begin(), x.end(), [](char c) { return in((u8)c); });
                if (two || x.size() <= 64)
                    add(x, two);
            }
            have = true;
            last = i;
            end = j;
            i = j;
        }
        for (u32 i : seen) {
            Term& x = v[i];
            x.tf += x.now / (x.now + 1.2);
            x.own++;
        }
    }
    // the k with the highest tf, equal ones by their bytes
    void keep(size_t k) {
        const auto o = [](const Term& a, const Term& b) {
            return a.tf != b.tf ? a.tf > b.tf : a.x < b.x;
        };
        if (v.size() > k) {
            std::nth_element(v.begin(), v.begin() + k, v.end(), o);
            v.resize(k);
        }
        slot.clear();
    }
};
}  // namespace ilogs_search
