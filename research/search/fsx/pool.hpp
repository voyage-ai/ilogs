// par(T, n, f): f(i, who) for all i < n on at most T threads, who < T: which of them. On the threads of crew.hpp
#pragma once
#include <memory>
#include <mutex>
#include <vector>
#include <atomic>
#include "crew.hpp"
namespace fsx {
template <class F> static inline void par(int T, size_t n, F f) {
    if (T < 2 || n < 2) { for (size_t i = 0; i < n; i++) f(i, 0); return; }
    std::atomic<size_t> nx{0}; parallel((int)std::min<size_t>(T, n), [&](int who) { for (size_t i; (i = nx.fetch_add(1)) < n;) f(i, who); }); }
}  // namespace fsx
