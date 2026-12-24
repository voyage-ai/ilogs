// Compiled forms kept between queries (filters: compiling one reads up to 1024 zones). An entry is taken out while a
// query uses it, so that nothing is copied: a second query with the same key at the same time compiles its own. Never
// answers. A copy (an index with other segments or deleted events) starts empty. ILOGS_CACHE=0: keeps nothing, for
// measurements
#pragma once
#include <memory>
#include "core/switches.hpp"
#include <mutex>
#include <string>
#include <unordered_map>
namespace ilogs_search {
template <class V> struct Kept {
    static constexpr size_t MOST = 256;
    mutable std::mutex m;
    mutable std::unordered_map<std::string, std::unique_ptr<V>> at;
    static bool on() { return switches().cache; }
    Kept() {}
    Kept(const Kept&) {}
    Kept& operator=(const Kept&) {
        at.clear();
        return *this;
    }
    std::unique_ptr<V> take(const std::string& k) const {
        if (k.empty() || !on())
            return nullptr;
        std::lock_guard<std::mutex> l(m);
        const auto i = at.find(k);
        if (i == at.end())
            return nullptr;
        auto v = std::move(i->second);
        at.erase(i);
        return v;
    }
    void give(const std::string& k, std::unique_ptr<V> v) const {
        if (k.empty() || !v || !on())
            return;
        std::lock_guard<std::mutex> l(m);
        if (at.size() >= MOST)
            at.clear();
        at[k] = std::move(v);
    }
};
}  // namespace ilogs_search
