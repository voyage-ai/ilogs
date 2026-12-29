// Array: a list that is only read, in memory that it holds or in a mapped file (index/shelf.hpp). Copies share it.
#pragma once
#include <memory>
#include "core/types.hpp"

namespace ilogs_search {

template <class T> struct Array {
    const T* p = nullptr;
    size_t n = 0;
    std::shared_ptr<const void> own;  // null: of a file, or of someone who keeps it for longer
    Array() = default;
    Array(const T* p, size_t n) : p(p), n(n) {}
    Array(std::vector<T>&& v) {  // takes it over
        auto x = std::make_shared<std::vector<T>>(std::move(v));
        p = x->data();
        n = x->size();
        own = std::move(x);
    }
    const T* data() const { return p; }
    size_t size() const { return n; }
    bool empty() const { return !n; }
    const T* begin() const { return p; }
    const T* end() const { return p + n; }
    const T& operator[](size_t i) const { return p[i]; }
    const T& back() const { return p[n - 1]; }
};

// Many lists, one after the other in one array
template <class T> struct Nested {
    Array<T> all;
    Array<u64> at;  // where each starts, and the end
    bool empty() const { return at.empty(); }
    size_t size() const { return at.empty() ? 0 : at.size() - 1; }
    Array<T> operator[](size_t i) const { return {all.p + at[i], (size_t)(at[i + 1] - at[i])}; }
    Nested() = default;
    Nested(const std::vector<std::vector<T>>& v) {
        std::vector<u64> a{0};
        for (auto& x : v)
            a.push_back(a.back() + x.size());
        std::vector<T> o;
        o.reserve(a.back());
        for (auto& x : v)
            o.insert(o.end(), x.begin(), x.end());
        all = std::move(o);
        at = std::move(a);
    }
};

}  // namespace ilogs_search
