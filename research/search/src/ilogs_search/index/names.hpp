// The names of the values of a field, by their codes, as they lie in the file (cols.vals, swarm.vals): for each its
// length in 4 bytes, then its text. A segment may have millions of sessions: a string for each of them and a table by
// name took 200 bytes and 0.6 us per session whenever a segment was opened. Where they start and the table are
// arrays that open.bin keeps.
#pragma once
#include <mutex>
#include <string_view>
#include "index/shelf.hpp"
#include "index/tree.hpp"

namespace ilogs_search {

struct Names {
    static constexpr u32 NONE = ~0u;
    const u8* p = nullptr;  // the file
    Array<u64> at;          // where the text of each starts

    size_t size() const { return at.size(); }
    bool empty() const { return at.empty(); }
    std::string_view operator[](size_t i) const {
        u32 n;
        memcpy(&n, p + at[i] - 4, 4);
        return {(const char*)p + at[i], n};
    }
    struct Iterator {
        const Names* of;
        size_t i;
        std::string_view operator*() const { return (*of)[i]; }
        Iterator& operator++() {
            i++;
            return *this;
        }
        bool operator!=(const Iterator& o) const { return i != o.i; }
    };
    Iterator begin() const { return {this, 0}; }
    Iterator end() const { return {this, size()}; }

    // `n` names from place `a` of the file, which has `bytes`; returns the place after them
    u64 read(const u8* file, u64 bytes, u64 a, u64 n) {
        std::vector<u64> v(n);
        for (u64 i = 0; i < n; i++) {
            u32 l;
            if (a + 4 > bytes || (memcpy(&l, file + a, 4), a + 4 + l > bytes))
                throw std::runtime_error("the names of the values are cut off");
            v[i] = a + 4;
            a += 4 + l;
        }
        p = file;
        at = Array<u64>(std::move(v));
        return a;
    }
    // the code of a name, or NONE
    u32 find(std::string_view name) const {
        const Array<u32>& t = by_name();
        if (t.empty())
            return NONE;
        if (g_on_disk) {  // the names that are compared below, all at once
            std::vector<u32> v;
            for (u64 i = first(name, t.size()); t[i]; i = i + 1 == t.size() ? 0 : i + 1)
                v.push_back(t[i] - 1);
            for (u32 k : v)
                hint(&at[k]);
            for (u32 k : v)
                hint_pages(p + at[k] - 4, 4 + name.size());
        }
        for (u64 i = first(name, t.size());; i = i + 1 == t.size() ? 0 : i + 1) {
            if (!t[i])
                return NONE;
            if ((*this)[t[i] - 1] == name)
                return t[i] - 1;
        }
    }
    void take(Shelf& s) {  // from open.bin
        s.take(at);
        std::call_once(table->made, [&] { s.take(table->slot); });
    }
    void take(ShelfWriter& s) const {
        s.take(at);
        s.take(by_name());
    }

private:
    struct Table {
        std::once_flag made;
        Array<u32> slot;  // code + 1, or 0; at least a third is empty
    };
    std::shared_ptr<Table> table = std::make_shared<Table>();
    static u64 first(std::string_view x, u64 slots) {
        return reduce(ht_hash((const u8*)x.data(), (u32)x.size()), slots);
    }
    Array<u32>& by_name() const {  // made when a name is looked up for the first time
        std::call_once(table->made, [&] {
            if (empty())
                return;
            std::vector<u32> t(size() + size() / 2 + 1, 0);
            for (size_t i = 0; i < size(); i++) {
                const std::string_view x = (*this)[i];
                u64 k = first(x, t.size());
                while (t[k] && (*this)[t[k] - 1] != x)
                    k = k + 1 == t.size() ? 0 : k + 1;
                if (!t[k])
                    t[k] = (u32)i + 1;
            }
            table->slot = Array<u32>(std::move(t));
        });
        return table->slot;
    }
};

}  // namespace ilogs_search
