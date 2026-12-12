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
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "bite/basis.hpp"
#include "bite/config.hpp"
#include "drivers/options_check.hpp"
#include "integrals/workspace.hpp"

#if BITE_HAVE_OPENMP
#include <omp.h>
#endif

namespace bite::drv {

/// Per-thread scratch of one source file (ecp.cpp, ao_grid.cpp), kept in the ThreadState so that
/// release_memory() frees it and retained_bytes() counts it.
struct Retained {
  virtual ~Retained() = default;
  virtual std::size_t doubles() const noexcept = 0;
};

struct ThreadState {
  int tid = 0;  ///< 0 .. team size - 1, unique within one parallel_tasks call
  kernel::Workspace ws, pair_ws;
  std::vector<double> blk, tmp, buf, w;
  std::vector<std::uint32_t> ibuf;
  std::unique_ptr<Retained> ecp, ao;  ///< scratch of ecp.cpp and of ao_grid.cpp; freed with the state

  /// held() plus the scratch of ecp.cpp and ao_grid.cpp. Not what decides whether a state is kept after a
  /// call: the ECP angular cache alone may reach kKeepDoubles.
  std::size_t retained() const noexcept { return held() + (ecp ? ecp->doubles() : 0) + (ao ? ao->doubles() : 0); }

  /// doubles held (workspaces + vectors)
  std::size_t held() const noexcept {
    return ws.capacity() + pair_ws.capacity() + blk.capacity() + tmp.capacity() + buf.capacity() + w.capacity() +
           ibuf.capacity() / 2;
  }
};

namespace detail {
// One ThreadState per OS thread is kept between parallel_tasks calls (OpenMP keeps its threads), so that
// workspaces and block buffers are not allocated -- and their fresh pages not faulted in, which serialises
// in the OS when many threads do it at once -- in every driver call. A state is lent to one parallel_tasks
// call at a time (a nested call on the same thread gets a fresh one); states holding more than kKeepDoubles
// after a call are released. Every slot is registered process-wide so that release_thread_states() (from
// bite::release_memory, any thread) can free the states of all threads; the busy flag is taken atomically
// by both sides, so a state is never freed while a driver uses it (a lease that finds its slot taken by a
// concurrent release just uses a fresh state).
inline constexpr std::size_t kKeepDoubles = std::size_t{1} << 23;  // 64 MiB per thread
struct StateSlot;
struct SlotRegistry {
  std::mutex m;
  std::vector<StateSlot*> slots;
};
/// Never destroyed (thread-local slots of threads that exit late unregister themselves from it).
inline SlotRegistry& slot_registry() {
  static SlotRegistry* r = new SlotRegistry;
  return *r;
}
struct StateSlot {
  std::unique_ptr<ThreadState> st;
  std::atomic<bool> busy{false};
  StateSlot() {
    SlotRegistry& r = slot_registry();
    std::lock_guard<std::mutex> lk(r.m);
    r.slots.push_back(this);
  }
  ~StateSlot() {
    SlotRegistry& r = slot_registry();
    std::lock_guard<std::mutex> lk(r.m);
    r.slots.erase(std::remove(r.slots.begin(), r.slots.end(), this), r.slots.end());
  }
  StateSlot(const StateSlot&) = delete;
  StateSlot& operator=(const StateSlot&) = delete;
};
inline StateSlot& state_slot() {
  thread_local StateSlot slot;
  return slot;
}
class StateLease {
 public:
  StateLease() {
    StateSlot& s = state_slot();
    if (!s.busy.exchange(true, std::memory_order_acquire)) {
      if (!s.st) s.st = std::make_unique<ThreadState>();
      pooled_ = true;
      p_ = s.st.get();
    } else {
      own_ = std::make_unique<ThreadState>();
      p_ = own_.get();
    }
  }
  ~StateLease() {
    if (!pooled_) return;
    StateSlot& s = state_slot();
    if (p_->held() > kKeepDoubles) s.st.reset();
    s.busy.store(false, std::memory_order_release);
  }
  StateLease(const StateLease&) = delete;
  StateLease& operator=(const StateLease&) = delete;
  ThreadState& get() noexcept { return *p_; }

 private:
  ThreadState* p_ = nullptr;
  std::unique_ptr<ThreadState> own_;
  bool pooled_ = false;
};

// Arenas of the per-call shell-pair / one-centre tables (their data must live for a whole driver call, across
// several parallel regions) are recycled between calls through a process-wide pool, for the same reason as
// the thread states (no fresh pages per call). At most kPoolDoubles are kept.
inline constexpr std::size_t kPoolDoubles = std::size_t{1} << 25;  // 256 MiB
class ArenaPool {
 public:
  static ArenaPool& get() {
    static ArenaPool pool;
    return pool;
  }
  std::unique_ptr<kernel::Workspace> acquire() {
    {
      std::lock_guard<std::mutex> lk(m_);
      if (!free_.empty()) {
        std::unique_ptr<kernel::Workspace> w = std::move(free_.back());
        free_.pop_back();
        held_ -= w->capacity();
        return w;
      }
    }
    return std::make_unique<kernel::Workspace>();
  }
  /// Never throws (it runs in ~PooledArena, also while a std::bad_alloc unwinds): an arena the pool cannot take
  /// -- the pool is full, or its list cannot grow (after clear() it has no capacity, so the first arena returned
  /// allocates) -- is dropped, i.e. freed outside the lock by w's destructor.
  void release(std::unique_ptr<kernel::Workspace> w) noexcept {
    if (!w) return;
    w->release(kernel::Workspace::Mark{});
    const std::size_t c = w->capacity();
    std::lock_guard<std::mutex> lk(m_);
    if (held_ + c > kPoolDoubles) return;  // dropped
    try {
      free_.push_back(std::move(w));
    } catch (...) {  // std::bad_alloc growing free_: push_back had no effect, w still owns the arena (dropped)
      return;
    }
    held_ += c;
  }
  /// Frees every pooled arena (arenas in use stay with their owners and return later).
  void clear() {
    std::vector<std::unique_ptr<kernel::Workspace>> drop;
    {
      std::lock_guard<std::mutex> lk(m_);
      drop.swap(free_);
      held_ = 0;
    }
  }
  /// doubles held by the pool
  std::size_t held() {
    std::lock_guard<std::mutex> lk(m_);
    return held_;
  }

 private:
  std::mutex m_;
  std::vector<std::unique_ptr<kernel::Workspace>> free_;
  std::size_t held_ = 0;
};
/// Frees the kept ThreadState of every thread whose state is not in use; returns nothing.
inline void release_thread_states() {
  SlotRegistry& r = slot_registry();
  std::lock_guard<std::mutex> lk(r.m);
  for (StateSlot* s : r.slots) {
    bool expected = false;
    if (s->busy.compare_exchange_strong(expected, true, std::memory_order_acquire)) {
      s->st.reset();
      s->busy.store(false, std::memory_order_release);
    }
  }
}

/// Doubles held by the kept ThreadStates of all threads (states in use included; approximate while drivers run).
inline std::size_t thread_states_held() {
  SlotRegistry& r = slot_registry();
  std::lock_guard<std::mutex> lk(r.m);
  std::size_t n = 0;
  for (StateSlot* s : r.slots) {
    bool expected = false;
    if (s->busy.compare_exchange_strong(expected, true, std::memory_order_acquire)) {
      if (s->st) n += s->st->retained();
      s->busy.store(false, std::memory_order_release);
    }
  }
  return n;
}
}  // namespace detail

/// Bytes of memory the drivers keep between calls (thread workspaces, arena pool, 4c scratch buffer);
/// defined in drivers.cpp (for tests).
std::size_t retained_bytes();
/// Test hook (drivers.cpp): coulomb_4c behaves as if its packed scratch buffer could not be allocated and
/// takes the direct-scatter fallback. Not for production use.
void force_4c_fallback(bool on);
/// Test hook (point_potential.cpp): pair-data doubles per chunk of the point-potential drivers; 0 restores the
/// default (256 MiB). Small values force many chunks on small bases. GLOBAL, process-wide setting read at the
/// start of every point-potential call (affects calls on all threads): test-only, not for production use.
void set_point_potential_chunk_doubles(std::size_t doubles);

/// A Workspace taken from (and returned to) detail::ArenaPool.
class PooledArena {
 public:
  PooledArena() : w_(detail::ArenaPool::get().acquire()) {}
  ~PooledArena() { detail::ArenaPool::get().release(std::move(w_)); }  // release() is noexcept
  PooledArena(PooledArena&& o) noexcept = default;
  PooledArena& operator=(PooledArena&&) = delete;
  PooledArena(const PooledArena&) = delete;
  PooledArena& operator=(const PooledArena&) = delete;
  kernel::Workspace& operator*() noexcept { return *w_; }

 private:
  std::unique_ptr<kernel::Workspace> w_;
};

/// Relative cost weight of a shell for task planning: the cost of a shell tuple (pair, triple, quartet) is
/// estimated as the product of its shells' weights. Fitted to measured times of the Hermite kernels (one
/// shell pair against a whole auxiliary basis): time ~ 1.7^(sum of l) x (product of primitives + overhead).
inline double shell_cost(const ShellView& s) {
  double w = static_cast<double>(s.nprim) + 0.5 * static_cast<double>(s.ncontr);
  for (int l = 0; l < s.l; ++l) w *= 1.7;
  return w;
}

/// Threads of the team for an ExecOptions::nthreads value (>= 1; 1 without OpenMP). Every thread count of the
/// drivers passes here, so a value above bite::max_nthreads is rejected (std::invalid_argument, in every build)
/// before a team is started; entry points that validate their options up front (check_exec) report it earlier.
inline int resolve_threads(int nthreads) {
  check_nthreads(nthreads, "bite");
#if BITE_HAVE_OPENMP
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
      detail::StateLease lease;
      ThreadState& st = lease.get();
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
#if BITE_HAVE_OPENMP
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

}  // namespace bite::drv
