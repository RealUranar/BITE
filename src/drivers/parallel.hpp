// Parallel task loop and task planner shared by the whole-tensor drivers (internal header).
//
// parallel_tasks(n, nthreads, f): tasks 0..n-1 are handed out dynamically (one atomic counter) to an
// OpenMP team of nthreads threads (<= 0: omp_get_max_threads(); never more threads than tasks); every
// thread owns one ThreadState (kernel workspace + scratch vectors) for the whole loop. The library never
// changes global OpenMP state. Exceptions thrown by a task stop the loop and are rethrown in the caller.
// Without OpenMP the loop runs serially.
//
// plan_tasks(...): splits "rows" of items (a bra pair and its ket pairs / auxiliary shells, ...) into
// contiguous item ranges of roughly equal estimated cost and returns them largest first, so that a
// dynamic schedule keeps fast and slow cores (hybrid P/E CPUs) busy until the very end. The planning
// itself runs in parallel. Tasks only decide WHO computes a block, never HOW: every output element is
// produced by one kernel call whose arguments do not depend on the plan, so results are bit-identical
// for every thread count.
#pragma once

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <utility>
#include <vector>

#include "gtoint/config.hpp"
#include "integrals/workspace.hpp"

#if GTOINT_HAVE_OPENMP
#include <omp.h>
#endif

namespace gtoint::drv {

struct ThreadState {
  int tid = 0;  ///< 0 .. team size - 1, unique within one parallel_tasks call
  kernel::Workspace ws;
  std::vector<double> blk, tmp, buf;
  std::vector<std::uint32_t> ibuf;
};

/// Threads of the team for an ExecOptions::nthreads value (>= 1; 1 without OpenMP).
inline int resolve_threads(int nthreads) {
#if GTOINT_HAVE_OPENMP
  int nt = nthreads > 0 ? nthreads : omp_get_max_threads();
#else
  (void)nthreads;
  int nt = 1;
#endif
  return nt < 1 ? 1 : nt;
}

template <class F>
void parallel_tasks(std::size_t ntasks, int nthreads, F&& f) {
  if (ntasks == 0) return;
  int nt = resolve_threads(nthreads);
  if (static_cast<std::size_t>(nt) > ntasks) nt = static_cast<int>(std::min<std::size_t>(ntasks, INT_MAX));

  std::atomic<std::size_t> next{0};
  std::atomic<int> next_tid{0};
  std::atomic<bool> failed{false};
  std::exception_ptr err;
  std::mutex err_mutex;
  auto work = [&]() {
    try {
      ThreadState st;
      st.tid = next_tid.fetch_add(1, std::memory_order_relaxed);
      while (!failed.load(std::memory_order_relaxed)) {
        const std::size_t t = next.fetch_add(1, std::memory_order_relaxed);
        if (t >= ntasks) break;
        f(t, st);
      }
    } catch (...) {
      std::lock_guard<std::mutex> lk(err_mutex);
      if (!err) err = std::current_exception();
      failed.store(true);
    }
  };
#if GTOINT_HAVE_OPENMP
  if (nt > 1) {
#pragma omp parallel num_threads(nt)
    work();
  } else {
    work();
  }
#else
  work();
#endif
  if (err) std::rethrow_exception(err);
}

/// f(i, st) for i in [0, n): blocks of consecutive indices as dynamic tasks (cheap per-item work).
template <class F>
void parallel_for(std::size_t n, int nthreads, F&& f) {
  if (n == 0) return;
  const std::size_t nt = static_cast<std::size_t>(resolve_threads(nthreads));
  const std::size_t nblk = std::min(n, nt == 1 ? std::size_t{1} : 16 * nt);
  const std::size_t bs = (n + nblk - 1) / nblk;
  parallel_tasks((n + bs - 1) / bs, nthreads, [&](std::size_t t, ThreadState& st) {
    const std::size_t e = std::min(n, (t + 1) * bs);
    for (std::size_t i = t * bs; i < e; ++i) f(i, st);
  });
}

struct Task {
  std::uint32_t row;
  std::uint32_t begin, end;  ///< item range [begin, end) of the row
  double cost;
};

/// range(r) -> std::pair<size_t, size_t> item range of row r; cost(r, i) -> estimated cost of item i
/// of row r (> 0 also for items that are only zero-filled). Rows are cut into tasks of about
/// total / (tasks_per_thread * nthreads); sort_by_cost: the list is sorted by decreasing cost
/// (stable), else it stays in row order.
template <class Range, class Cost>
std::vector<Task> plan_tasks(std::size_t nrows, int nthreads, Range&& range, Cost&& cost, bool sort_by_cost = true,
                             std::size_t tasks_per_thread = 16) {
  std::vector<Task> tasks;
  if (nrows == 0) return tasks;
  const int nt = resolve_threads(nthreads);
  std::vector<double> rowcost(nrows, 0.0);
  parallel_for(nrows, nt, [&](std::size_t r, ThreadState&) {
    const auto [b, e] = range(r);
    double c = 0.0;
    for (std::size_t i = b; i < e; ++i) c += cost(r, i);
    rowcost[r] = c;
  });
  double total = 0.0;
  for (double c : rowcost) total += c;
  const double target = nt == 1 ? total : total / static_cast<double>(tasks_per_thread * static_cast<std::size_t>(nt));
  // walk(r, emit): cuts row r; emit(begin, end, cost) per task
  auto walk = [&](std::size_t r, auto&& emit) {
    const auto [b, e] = range(r);
    if (b >= e) return;
    if (rowcost[r] <= target) {
      emit(b, e, rowcost[r]);
      return;
    }
    std::size_t s = b;
    double acc = 0.0;
    for (std::size_t i = b; i < e; ++i) {
      acc += cost(r, i);
      if (acc >= target || i + 1 == e) {
        emit(s, i + 1, acc);
        s = i + 1;
        acc = 0.0;
      }
    }
  };
  std::vector<std::size_t> first(nrows + 1, 0);
  parallel_for(nrows, nt, [&](std::size_t r, ThreadState&) {
    std::size_t c = 0;
    walk(r, [&](std::size_t, std::size_t, double) { ++c; });
    first[r + 1] = c;
  });
  for (std::size_t r = 0; r < nrows; ++r) first[r + 1] += first[r];
  tasks.resize(first[nrows]);
  parallel_for(nrows, nt, [&](std::size_t r, ThreadState&) {
    std::size_t k = first[r];
    walk(r, [&](std::size_t b, std::size_t e, double c) {
      tasks[k++] = {static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(e), c};
    });
  });
  if (sort_by_cost)
    std::stable_sort(tasks.begin(), tasks.end(), [](const Task& x, const Task& y) { return x.cost > y.cost; });
  return tasks;
}

}  // namespace gtoint::drv
