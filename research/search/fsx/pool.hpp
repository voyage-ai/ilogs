// par(T, n, f): f(i, who) for all i < n on at most T threads, who < T: which of them. The team has always T threads: one of another size than the last costs new threads (libgomp)
#pragma once
#include <memory>
#include <mutex>
#include <vector>
#include <omp.h>
namespace fsx {
template <class F> static inline void par(int T, size_t n, F f) {
    if (T < 2 || n < 2) { for (size_t i = 0; i < n; i++) f(i, 0); return; }
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
    for (size_t i = 0; i < n; i++) f(i, omp_get_thread_num()); }
}  // namespace fsx
